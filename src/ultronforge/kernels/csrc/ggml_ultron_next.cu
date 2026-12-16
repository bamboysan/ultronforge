// HYPERION-GGUF Fase 5 (GGUF-Next) — Native Register-Level CUDA C++ Kernels
//
// Implements high-throughput warp-parallel GPU kernels matching `ggml_ultron_next.h` bit-for-bit:
//   1. `qtip_2b_gemv_cuda_kernel`:
//      - 1 warp (32 threads) per output row, 8 warps per block
//      - 32-way full warp-parallel O(1) sliding-window L=12 trellis decode PURELY in GPU registers
//      - ZERO global LUT reads, ZERO shared-memory bank conflicts, warp-shuffle reduction!
//   2. `deltamoe_svq_1b_nibble_gemv_add_kernel`:
//      - Loads the entire 16-centroid 4D codebook (128 bytes FP16 -> 256 bytes FP32) + x_rot into L0 Shared Memory
//      - Unpacks 1 nibble = 4 weights (1.0 bpw) with zero integer divisions and fuses directly with `y_base`!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "ggml_ultron_next.h"

namespace {

// ---------------------------------------------------------------------------
// 1. `GGML_TYPE_QTIP_2B` Compute-in-Register Warp-Parallel GEMV (ZERO LUT!)
//    Grid: (cdiv(M, 8), B), Block: 256 (8 warps = 1 warp/output row)
//    Shared Memory: s_x[N] floats reused across all 8 rows in the block!
// ---------------------------------------------------------------------------
__global__ void qtip_2b_gemv_cuda_kernel(
    const float* __restrict__ x,          // (B, N)
    const uint8_t* __restrict__ qtip_raw, // (M * (N / 256) * 66) raw block_qtip_2b bytes
    float* __restrict__ y_out,            // (B, M)
    int B,
    int M,
    int N,
    bool cache_x_in_smem
) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp_id;

    extern __shared__ float s_x[];
    const float* x_row = x + (int64_t)b * N;
    if (cache_x_in_smem) {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            s_x[j] = x_row[j];
        }
        __syncthreads();
    }
    if (m >= M) return;

    const int nb_row = N >> 8;  // N / 256
    const block_qtip_2b* row_blks = reinterpret_cast<const block_qtip_2b*>(qtip_raw) + (int64_t)m * nb_row;

    float acc = 0.0f;
    for (int ib = 0; ib < nb_row; ++ib) {
        const block_qtip_2b* blk = row_blks + ib;
        const float d = __half2float(*reinterpret_cast<const __half*>(&blk->d));
        const int base_col = ib << 8;

        // Each of the 32 lanes handles 8 weights per 256-weight super-block in full O(1) parallel!
        float blk_acc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = (u << 5) + lane_id;  // 0..255 coalesced across warp
            const uint32_t st = qtip_2b_extract_state_o1(blk->qs, t);
            const float w_unit = qtip_2b_state_to_float(st);
            const float xv = cache_x_in_smem ? s_x[base_col + t] : x_row[base_col + t];
            blk_acc = fmaf(w_unit, xv, blk_acc);
        }
        acc = fmaf(d, blk_acc, acc);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane_id == 0) {
        y_out[(int64_t)b * M + m] = acc;
    }
}

// ---------------------------------------------------------------------------
// 2. `GGML_TYPE_DELTAMOE_SVQ_1B` (16-Centroid 4D Nibble, 1.0 bpw) Fused GEMV + `y_base`!
//    Grid: (cdiv(M, 8), K), Block: 256 (8 warps = 1 warp/row)
//    Shared Memory: s_cb[64 floats = 256B!] + s_x[N]
// ---------------------------------------------------------------------------
__global__ void deltamoe_svq_1b_nibble_gemv_add_kernel(
    const float* __restrict__ x_rot,         // (1, N) if shared_x else (K, N)
    const float* __restrict__ y_base,        // (K, M) or nullptr
    const uint8_t* __restrict__ nib_bank,    // packed global nibble stream across all E experts
    const at::Half* __restrict__ sc_bank,    // (E, M*N / G) FP16 scales
    const at::Half* __restrict__ cb_16x4,    // (16, 4) FP16 codebook (128 bytes!)
    const int64_t* __restrict__ expert_ids,  // (K,)
    float* __restrict__ y_out,               // (K, M)
    int K,
    int M,
    int N,
    int group_size,
    int group_shift,
    bool shared_x,
    bool has_y_base,
    bool cache_x_in_smem
) {
    const int k = blockIdx.y;
    if (k >= K) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp_id;

    extern __shared__ float smem[];
    float* s_cb = smem;          // 64 floats (16 x 4)
    float* s_x = smem + 64;      // N floats

    if (threadIdx.x < 64) {
        s_cb[threadIdx.x] = __half2float(*reinterpret_cast<const __half*>(cb_16x4 + threadIdx.x));
    }
    const float* x_row = x_rot + (shared_x ? 0 : (int64_t)k * N);
    if (cache_x_in_smem) {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            s_x[j] = x_row[j];
        }
    }
    __syncthreads();

    if (m >= M) return;

    const int64_t e = expert_ids[k];
    const int64_t elems_per_e = (int64_t)M * N;
    const int64_t sc_stride = elems_per_e / group_size;
    const at::Half* s_row = sc_bank + e * sc_stride;

    const int64_t elem_row_start = e * elems_per_e + (int64_t)m * N;
    const int64_t vec_row_start = elem_row_start >> 2;
    const int n_vecs = N >> 2;

    float acc = 0.0f;
    for (int v = lane_id; v < n_vecs; v += 32) {
        const int64_t gv = vec_row_start + v;
        const uint8_t packed = nib_bank[gv >> 1];
        const int code = (gv & 1) ? (packed >> 4) : (packed & 0x0F);
        const float* cv = s_cb + (code << 2);
        const int col = v << 2;
        const int64_t local_el = (int64_t)m * N + col;
        const int g_idx = (group_shift >= 0) ? (int)(local_el >> group_shift) : (int)(local_el / group_size);
        const float sc = __half2float(*reinterpret_cast<const __half*>(s_row + g_idx));
        const float x0 = cache_x_in_smem ? s_x[col + 0] : x_row[col + 0];
        const float x1 = cache_x_in_smem ? s_x[col + 1] : x_row[col + 1];
        const float x2 = cache_x_in_smem ? s_x[col + 2] : x_row[col + 2];
        const float x3 = cache_x_in_smem ? s_x[col + 3] : x_row[col + 3];
        const float dot4 = fmaf(x0, cv[0], fmaf(x1, cv[1], fmaf(x2, cv[2], x3 * cv[3])));
        acc = fmaf(dot4, sc, acc);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane_id == 0) {
        const float base = has_y_base ? y_base[(int64_t)k * M + m] : 0.0f;
        y_out[(int64_t)k * M + m] = base + acc;
    }
}

}  // namespace

torch::Tensor qtip_2b_gemv_cuda(torch::Tensor x, torch::Tensor qtip_raw, int64_t M, int64_t N) {
    TORCH_CHECK(x.is_cuda() && qtip_raw.is_cuda(), "qtip_2b_gemv_cuda requires CUDA tensors");
    auto xf = x.to(torch::kFloat32).contiguous();
    auto raw_c = qtip_raw.to(torch::kUInt8).contiguous();
    int64_t B = xf.size(0);
    auto out = torch::empty({B, M}, xf.options());

    bool cache_x = (N <= 8192);
    size_t smem = cache_x ? ((size_t)N * sizeof(float)) : 0;
    dim3 grid((unsigned)((M + 7) / 8), (unsigned)B);
    dim3 block(256);
    qtip_2b_gemv_cuda_kernel<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
        xf.data_ptr<float>(),
        raw_c.data_ptr<uint8_t>(),
        out.data_ptr<float>(),
        (int)B,
        (int)M,
        (int)N,
        cache_x
    );
    return out;
}

torch::Tensor deltamoe_svq_1b_gemv_cuda(
    torch::Tensor x_rot,
    c10::optional<torch::Tensor> y_base,
    torch::Tensor nib_bank,
    torch::Tensor sc_bank,
    torch::Tensor cb_16x4,
    torch::Tensor expert_ids,
    int64_t M,
    int64_t N,
    int64_t group_size
) {
    TORCH_CHECK(x_rot.is_cuda() && nib_bank.is_cuda(), "deltamoe_svq_1b_gemv_cuda requires CUDA tensors");
    auto xf = x_rot.to(torch::kFloat32).contiguous();
    auto nib_c = nib_bank.to(torch::kUInt8).contiguous();
    auto sc_c = sc_bank.to(torch::kHalf).contiguous();
    auto cb_c = cb_16x4.to(torch::kHalf).contiguous();
    auto eid_c = expert_ids.to(torch::kInt64).contiguous();
    int64_t K = eid_c.size(0);
    bool shared_x = (xf.size(0) == 1 && K > 1);
    bool has_yb = y_base.has_value();
    torch::Tensor yb_c = has_yb ? y_base.value().to(torch::kFloat32).contiguous() : torch::Tensor();
    auto out = torch::empty({K, M}, xf.options());

    int g_shift = -1;
    if ((group_size & (group_size - 1)) == 0 && group_size > 0) {
        g_shift = 0;
        int64_t tmp = group_size;
        while (tmp > 1) { tmp >>= 1; g_shift++; }
    }
    bool cache_x = (N <= 8192);
    size_t smem = (64 + (cache_x ? (size_t)N : 0)) * sizeof(float);
    dim3 grid((unsigned)((M + 7) / 8), (unsigned)K);
    dim3 block(256);
    deltamoe_svq_1b_nibble_gemv_add_kernel<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
        xf.data_ptr<float>(),
        has_yb ? yb_c.data_ptr<float>() : nullptr,
        nib_c.data_ptr<uint8_t>(),
        sc_c.data_ptr<at::Half>(),
        cb_c.data_ptr<at::Half>(),
        eid_c.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        (int)K,
        (int)M,
        (int)N,
        (int)group_size,
        g_shift,
        shared_x,
        has_yb,
        cache_x
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qtip_2b_gemv_cuda", &qtip_2b_gemv_cuda, "GGML_TYPE_QTIP_2B zero-LUT register warp-parallel GEMV (CUDA)");
    m.def("deltamoe_svq_1b_gemv_cuda", &deltamoe_svq_1b_gemv_cuda, "GGML_TYPE_DELTAMOE_SVQ 1.0-bpw nibble fused GEMV (CUDA)");
}
