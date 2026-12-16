// HYPERION-GGUF Fase 5 (GGUF-Next) — Upstream-Ready C/C++ Reference Header for `ggml` / `llama.cpp`
//
// Defines exact binary layouts & zero-LUT register-level reference kernels for:
//   1. GGML_TYPE_QTIP_2B      (id = 40): QK = 256, 66 bytes/block (2.0625 bpw), L = 12 shift-register trellis
//   2. GGML_TYPE_DELTAMOE_SVQ (id = 41): 32-byte aligned 3D MoE Shared-Subspace + Byte/Nibble-Aligned SVQ
//
// Zero external dependencies beyond `<stdint.h>` and `<stddef.h>` — drop-in compatible with `ggml-common.h`
// and `ggml-quants.c` as well as CUDA device compilation (`__host__ __device__`).

#ifndef GGML_ULTRON_NEXT_H
#define GGML_ULTRON_NEXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define GGML_UN_HD __host__ __device__ __forceinline__
#else
#define GGML_UN_HD static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Proposed upstream `ggml_type` enum IDs (experimental range >= 40)
#define GGML_TYPE_QTIP_2B_ID       40
#define GGML_TYPE_DELTAMOE_SVQ_ID  41

#define QK_QTIP_2B                 256
#define QTIP_2B_STATE_BITS         12
#define QTIP_2B_STATE_MASK         0x0FFFu
#define QTIP_2B_INV_STD_F32        0.07669649888473704f  // 1.0f / sqrtf(170.0f)

#define DELTAMOE_RESID_CORE_ONLY   0
#define DELTAMOE_RESID_SVQ_4D_1B   1
#define DELTAMOE_RESID_SVQ_4D_2B   2
#define DELTAMOE_RESID_QTIP_2B     3

// Exact IEEE-754 FP16 -> FP32 software helper for standalone CPU reference portability
GGML_UN_HD float ggml_un_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

// ---------------------------------------------------------------------------
// 1. `GGML_TYPE_QTIP_2B` (id = 40): 66 bytes / 256 weights = 2.0625 bpw!
//    Strictly 1-homogeneous in `d` (offset 0..2) -> 100% compatible with HYPERION-JSD-CG!
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
typedef struct {
    uint16_t d;       // IEEE-754 FP16 super-block scale (offset 0..2)
    uint8_t  qs[64];  // 256 x 2-bit LSB-packed shift-register trellis stream (512 bits)
} block_qtip_2b;
#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(block_qtip_2b) == 66, "block_qtip_2b must be exactly 66 bytes (2.0625 bpw)");
#endif

// Exact O(1) random-access L=12-bit trellis state extraction for weight index `t in [0..255]`.
// ZERO sequential dependency, ZERO bit-reversals, ZERO out-of-bounds reads!
GGML_UN_HD uint32_t qtip_2b_extract_state_o1(const uint8_t qs[64], int t) {
    if (t < 5) {
        // Window overlaps implicit zero prefix (S_{-1} = 0): shift left by 2*(5 - t)
        uint32_t w0 = (uint32_t)qs[0] | ((uint32_t)qs[1] << 8);
        return (w0 << (2 * (5 - t))) & QTIP_2B_STATE_MASK;
    }
    const int bit_lo = 2 * (t - 5);
    const int byte_lo = bit_lo >> 3;
    const int rem = bit_lo & 7;
    uint32_t raw24 = (uint32_t)qs[byte_lo] | ((uint32_t)qs[byte_lo + 1] << 8);
    if (byte_lo + 2 < 64) {
        raw24 |= ((uint32_t)qs[byte_lo + 2] << 16);
    }
    return (raw24 >> rem) & QTIP_2B_STATE_MASK;
}

// Pure 11-ALU-op compute-in-register Gaussian mapper (0 LUT bytes, 0 shared memory, 0 transcendental ops!).
// Exact SplitMix/Murmur3 32-bit bijective mixer + Irwin-Hall-8 unit-variance Gaussian (kurtosis 2.85).
GGML_UN_HD float qtip_2b_state_to_float(uint32_t s) {
    uint32_t h = s * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;

    uint32_t sm = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
    sm = (sm & 0x00FF00FFu) + ((sm >> 8) & 0x00FF00FFu);
    sm = (sm & 0x0000FFFFu) + (sm >> 16);
    return ((float)sm - 60.0f) * QTIP_2B_INV_STD_F32;
}

// Bit-exact CPU dequantizer matching `llama.cpp` `dequantize_row_*` signature
GGML_UN_HD void dequantize_row_qtip_2b(const block_qtip_2b* x, float* y, int64_t k) {
    const int64_t nb = k / QK_QTIP_2B;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d = ggml_un_fp16_to_fp32(x[ib].d);
        float* dst = y + ib * QK_QTIP_2B;
        for (int t = 0; t < QK_QTIP_2B; ++t) {
            const uint32_t st = qtip_2b_extract_state_o1(x[ib].qs, t);
            dst[t] = d * qtip_2b_state_to_float(st);
        }
    }
}

// Bit-exact zero-LUT CPU fused dot product `dot(qtip_2b_row, f32_vec)` (no dequant buffer allocation!)
GGML_UN_HD void ggml_vec_dot_qtip_2b_f32(int n, float* s, const block_qtip_2b* vx, const float* vy) {
    const int nb = n / QK_QTIP_2B;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float d = ggml_un_fp16_to_fp32(vx[ib].d);
        const float* yp = vy + ib * QK_QTIP_2B;
        float blk_acc = 0.0f;
        for (int t = 0; t < QK_QTIP_2B; ++t) {
            const uint32_t st = qtip_2b_extract_state_o1(vx[ib].qs, t);
            blk_acc += qtip_2b_state_to_float(st) * yp[t];
        }
        sumf += d * blk_acc;
    }
    *s = sumf;
}

// ---------------------------------------------------------------------------
// 2. `GGML_TYPE_DELTAMOE_SVQ` (id = 41): 32-Byte Self-Contained 3D MoE Header
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
typedef struct {
    char     magic[4];        // "DMSV"
    uint16_t version;         // 1
    uint8_t  resid_mode;      // 0=CORE_ONLY, 1=SVQ_4D_1B (1.0 bpw), 2=SVQ_4D_2B (2.0 bpw), 3=QTIP_2B
    uint8_t  reserved;        // 0
    uint32_t num_experts;     // E
    uint32_t out_dim;         // M
    uint32_t in_dim;          // N
    uint16_t rank_u;          // R_u
    uint16_t rank_v;          // R_v
    uint16_t group_size;      // e.g. 128
    uint16_t hadamard_block;  // e.g. 256
    uint32_t flags;           // bit 0: Hadamard applied along N
} deltamoe_svq_header_t;
#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(deltamoe_svq_header_t) == 32, "deltamoe_svq_header_t must be exactly 32 bytes");
#endif

// CPU reference fused dot product for 1 row of a `DELTAMOE_SVQ_1B` (16-centroid 4D nibble) expert residual
GGML_UN_HD float ggml_deltamoe_svq_1b_row_dot_f32(
    const uint8_t* nib_stream,  // expert-local nibble stream (2 vecs/byte -> 8 weights/byte!)
    const uint16_t* scales_f16, // expert-local FP16 group scales
    const float* cb_16x4,       // 16 x 4 float32 codebook (64 floats = 256 bytes, L1-resident!)
    const float* x_rot,         // Hadamard-rotated input vector (N,)
    int64_t row_idx,
    int N,
    int group_size
) {
    const int64_t elem0 = row_idx * (int64_t)N;
    const int64_t vec0 = elem0 >> 2;
    const int n_vecs = N >> 2;
    float acc = 0.0f;
    for (int v = 0; v < n_vecs; ++v) {
        const int64_t gv = vec0 + v;
        const uint8_t packed = nib_stream[gv >> 1];
        const int code = (gv & 1) ? (packed >> 4) : (packed & 0x0F);
        const float* cv = cb_16x4 + (code << 2);
        const int col = v << 2;
        const float sc = ggml_un_fp16_to_fp32(scales_f16[(elem0 + col) / group_size]);
        const float dot4 = x_rot[col] * cv[0] + x_rot[col + 1] * cv[1] + x_rot[col + 2] * cv[2] + x_rot[col + 3] * cv[3];
        acc += dot4 * sc;
    }
    return acc;
}

#ifdef __cplusplus
}
#endif

#endif // GGML_ULTRON_NEXT_H
