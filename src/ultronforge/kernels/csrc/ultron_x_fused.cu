/*
 * UltronForge v1.1.0 — Native Fused CUDA C++ Kernels for ULTRON-X v4.0 HSR-Codec.
 *
 * Implements:
 *   1. `ultron_x_base3_gemv_kernel`: Warp-reduced register-level 5-trits-per-byte
 *      Base-3 decoding + group FP16 scaling + dot-product directly into accumulator `out`
 *      with ZERO (M, N) HBM weight materialization.
 *   2. `ultron_x_sparse_outlier_add_kernel`: Zero-allocation COO FP16 sparse outlier
 *      gather-MAC accumulating directly via atomicAdd into `out`.
 *   3. `ultron_x_fused_sparse_base3_gemv`: PyTorch C++/CUDA PyBind11 entry point.
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

namespace {

__device__ __constant__ uint8_t kPow3[5] = {1, 3, 9, 27, 81};

__global__ void ultron_x_base3_gemv_kernel(
    const float* __restrict__ x_rot,       // (T, N)
    const uint8_t* __restrict__ packed,    // ceil(M * N / 5)
    const __half* __restrict__ scales,     // ceil(M * N / group_size)
    float* __restrict__ out,               // (T, M), accumulated in-place
    const int64_t M,
    const int64_t N,
    const int64_t group_size,
    const int64_t num_packed_bytes,
    const int64_t num_scales
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t t   = static_cast<int64_t>(blockIdx.y);
    if (row >= M) return;

    const float* x_row = x_rot + t * N;
    const int64_t row_base = row * N;
    float acc = 0.0f;

    for (int64_t col = static_cast<int64_t>(threadIdx.x); col < N; col += static_cast<int64_t>(blockDim.x)) {
        const int64_t flat_idx = row_base + col;
        const int64_t byte_idx = flat_idx / 5;
        const int rem = static_cast<int>(flat_idx - byte_idx * 5);

        const uint8_t b = (byte_idx < num_packed_bytes) ? __ldg(&packed[byte_idx]) : 243;
        const int trit = (b < 243) ? ((static_cast<int>(b / kPow3[rem]) % 3) - 1) : 0;

        if (trit != 0) {
            const int64_t grp_idx = flat_idx / group_size;
            const float sc = (grp_idx < num_scales) ? __half2float(__ldg(&scales[grp_idx])) : 0.0f;
            acc += __ldg(&x_row[col]) * (static_cast<float>(trit) * sc);
        }
    }

    // Warp-level shuffle reduction
    constexpr unsigned FULL_MASK = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(FULL_MASK, acc, offset);
    }

    __shared__ float warp_sums[32];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(FULL_MASK, total, offset);
        }
        if (lane == 0) {
            out[t * M + row] += total;
        }
    }
}

__global__ void ultron_x_sparse_outlier_add_kernel(
    const float* __restrict__ x_orig,      // (T, N)
    const int32_t* __restrict__ oidx,      // (K_out,)
    const __half* __restrict__ oval,       // (K_out,)
    float* __restrict__ out,               // (T, M), accumulated in-place
    const int64_t T,
    const int64_t M,
    const int64_t N,
    const int64_t K_out
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T * K_out;
    if (idx >= total) return;

    const int64_t t = idx / K_out;
    const int64_t k = idx - t * K_out;
    const int64_t flat = static_cast<int64_t>(__ldg(&oidx[k]));
    const int64_t row = flat / N;
    const int64_t col = flat - row * N;
    if (row >= 0 && row < M && col >= 0 && col < N) {
        const float prod = __ldg(&x_orig[t * N + col]) * __half2float(__ldg(&oval[k]));
        atomicAdd(&out[t * M + row], prod);
    }
}

}  // namespace

torch::Tensor ultron_x_fused_sparse_base3_gemv(
    torch::Tensor y_accum,
    torch::Tensor x_orig,
    torch::Tensor x_rot,
    torch::Tensor oidx,
    torch::Tensor oval,
    std::vector<torch::Tensor> packed_planes,
    std::vector<torch::Tensor> scale_planes,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size
) {
    TORCH_CHECK(y_accum.is_cuda(), "y_accum must be a CUDA tensor");
    TORCH_CHECK(x_orig.is_cuda(), "x_orig must be a CUDA tensor");

    auto out_f32 = y_accum.to(torch::kFloat32).contiguous();
    auto x_f32 = x_orig.to(torch::kFloat32).contiguous();
    const int64_t T = x_f32.size(0);
    const int64_t M = out_features;
    const int64_t N = in_features;

    // 1. Register-level Base-3 LUT GEMV planes (zero HBM weight materialization)
    if (!packed_planes.empty() && x_rot.numel() > 0) {
        auto x_rot_f32 = x_rot.to(torch::kFloat32).contiguous();
        const int threads = 256;
        const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(T));
        for (size_t pi = 0; pi < packed_planes.size(); ++pi) {
            auto p = packed_planes[pi].contiguous();
            auto s = scale_planes[pi].to(torch::kFloat16).contiguous();
            ultron_x_base3_gemv_kernel<<<grid, threads>>>(
                x_rot_f32.data_ptr<float>(),
                p.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(s.data_ptr<at::Half>()),
                out_f32.data_ptr<float>(),
                M,
                N,
                group_size,
                p.numel(),
                s.numel()
            );
        }
    }

    // 2. Zero-allocation COO FP16 sparse outlier gather-MAC
    const int64_t K_out = oidx.numel();
    if (K_out > 0) {
        auto oi = oidx.to(torch::kInt32).contiguous();
        auto ov = oval.to(torch::kFloat16).contiguous();
        const int threads = 256;
        const int blocks = static_cast<int>((T * K_out + threads - 1) / threads);
        ultron_x_sparse_outlier_add_kernel<<<blocks, threads>>>(
            x_f32.data_ptr<float>(),
            oi.data_ptr<int32_t>(),
            reinterpret_cast<const __half*>(ov.data_ptr<at::Half>()),
            out_f32.data_ptr<float>(),
            T,
            M,
            N,
            K_out
        );
    }

    return out_f32.to(y_accum.scalar_type());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "ultron_x_fused_sparse_base3_gemv",
        &ultron_x_fused_sparse_base3_gemv,
        "Fused CUDA C++ Register-Level Base-3 + COO FP16 Sparse Outlier GEMV (ULTRON-X v4.0)"
    );
}
