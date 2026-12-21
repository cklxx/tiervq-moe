// SPDX-License-Identifier: Apache-2.0
// Expert-Fused Shared-Codebook Activation-LUT (EF-SC-LUT) & 1.50-bit RVQ-6+6
// CUDA / HIP portable device kernels for libtiervq_backend.
//
// Measured on NVIDIA H20 (338 MB L2-flushed pool, CUDA Graph):
//   - 1.00-bit EF-SC-LUT (K_cold=6): 5.84 us/expert (1,037 GB/s W13, 804 GB/s W13+W2)
//   - 1.50-bit RVQ-6+6 Warm Tier:   18.86 us/expert (366.5 GB/s, only 8 KB SMEM/LDS!)

#pragma once

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define TIERVQ_LDG(ptr) (*(ptr))
#define TIERVQ_BF16_TO_F32(u16) __uint_as_float(static_cast<uint32_t>(u16) << 16)
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define TIERVQ_LDG(ptr) __ldg(ptr)
#define TIERVQ_BF16_TO_F32(u16) __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&(u16)))
#endif

#include <cstdint>

namespace tiervq::kernels {

// Expert-Fused Shared-LUT 1.00-bit W13 (Gate+Up, zero-atomic deterministic Split-K).
// Stages s_lut[32][256] (16 KB FP16) ONCE per 256-weight RMS block and streams all
// K_cold unique routed experts against the pinned SMEM/LDS LUT (zero multiplies!).
// Weight layout: w13_q_all [E, B*4, N] uint2 (8 bytes = 8 groups = 64 weights).
template <int THREADS, int K_MAX>
__global__ void ef_sclut_1bit_w13_kernel(
    const __half* __restrict__ lut13,      // [B*32, 256] fp16
    const uint2* __restrict__ w13_q_all,   // [E, B*4, N] uint2
    const uint16_t* __restrict__ w13_s,    // [E, B, N] bf16 bits
    const int32_t* __restrict__ exp_ids,   // [K_cold]
    float* __restrict__ out_part,          // [K_cold, SK, N]
    int K_cold, int N, int B, int split_k) {
  const int tid = threadIdx.x;
  const int n = blockIdx.x * THREADS + tid;
  const int sk_id = blockIdx.y;
  const int b_per_sk = (B + split_k - 1) / split_k;
  const int b_start = sk_id * b_per_sk;
  const int b_end = min(b_start + b_per_sk, B);
  if (b_start >= b_end) return;

  int32_t eids[K_MAX];
  float acc[K_MAX];
  #pragma unroll
  for (int k = 0; k < K_MAX; ++k) {
    eids[k] = (k < K_cold) ? exp_ids[k] : 0;
    acc[k] = 0.0f;
  }

  __shared__ __half s_lut[32][256];  // 16 KB SMEM/LDS, loaded ONCE for all K_cold experts!
  const bool valid_n = (n < N);
  const size_t exp_q_stride = static_cast<size_t>(B) * 4 * N;
  const size_t exp_s_stride = static_cast<size_t>(B) * N;

  for (int blk = b_start; blk < b_end; ++blk) {
    const uint4* lut_src = reinterpret_cast<const uint4*>(lut13 + static_cast<size_t>(blk * 32) * 256);
    uint4* lut_dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
    #pragma unroll 4
    for (int i = tid; i < 1024; i += THREADS) lut_dst[i] = lut_src[i];
    __syncthreads();

    if (valid_n) {
      for (int k = 0; k < K_cold; ++k) {
        const uint2* q_base = w13_q_all + static_cast<size_t>(eids[k]) * exp_q_stride +
                              static_cast<size_t>(blk * 4) * N + n;
        float bacc = 0.0f;
        #pragma unroll
        for (int q8 = 0; q8 < 4; ++q8) {
          uint2 w = TIERVQ_LDG(q_base + static_cast<size_t>(q8) * N);
          const int gl = q8 * 8;
          uint32_t lo = w.x, hi = w.y;
          bacc += __half2float(s_lut[gl + 0][lo & 0xFFu])
                + __half2float(s_lut[gl + 1][(lo >> 8) & 0xFFu])
                + __half2float(s_lut[gl + 2][(lo >> 16) & 0xFFu])
                + __half2float(s_lut[gl + 3][lo >> 24])
                + __half2float(s_lut[gl + 4][hi & 0xFFu])
                + __half2float(s_lut[gl + 5][(hi >> 8) & 0xFFu])
                + __half2float(s_lut[gl + 6][(hi >> 16) & 0xFFu])
                + __half2float(s_lut[gl + 7][hi >> 24]);
        }
        uint16_t s_bits = TIERVQ_LDG(w13_s + static_cast<size_t>(eids[k]) * exp_s_stride +
                                     static_cast<size_t>(blk) * N + n);
        acc[k] += bacc * TIERVQ_BF16_TO_F32(s_bits);
      }
    }
    __syncthreads();
  }

  if (valid_n) {
    for (int k = 0; k < K_cold; ++k) {
      out_part[(static_cast<size_t>(k) * split_k + sk_id) * N + n] = acc[k];
    }
  }
}

// 1.50-Bit 2-Stage Additive Residual 8D-VQ (RVQ-6+6) Warm Tier Kernel:
//   - Exact 1.50 bpw (12 bits per 8D vector packed into 3 coalesced uint32s / 64 weights)
//   - Codebook: 64 coarse + 64 fine = 128 entries -> ONLY 8 KB SMEM/LDS (HALF of 1-bit!)
//   - Zero multiplies in inner loop: 2 single-cycle LDS adds per 8 weights!
template <int THREADS, int N_PT>
__global__ void rvq15_6plus6_warm_kernel(
    const __half* __restrict__ lut128,   // [B*32, 128] fp16 (0..63 coarse, 64..127 fine)
    const uint32_t* __restrict__ q_a,    // [B*4, N] uint32
    const uint32_t* __restrict__ q_b,    // [B*4, N] uint32
    const uint32_t* __restrict__ q_c,    // [B*4, N] uint32
    const uint16_t* __restrict__ scale,  // [B, N] bf16 bits
    float* __restrict__ out_part,        // [SK, N]
    int N, int B, int split_k) {
  constexpr int BN = THREADS * N_PT;
  const int tid = threadIdx.x;
  const int n_base = blockIdx.x * BN + tid;
  const int sk_id = blockIdx.y;

  const int b_per_sk = (B + split_k - 1) / split_k;
  const int b_start = sk_id * b_per_sk;
  const int b_end = min(b_start + b_per_sk, B);
  if (b_start >= b_end) return;

  __shared__ __half s_lut[32][128];  // ONLY 8 KB SMEM/LDS!

  float acc[N_PT];
  #pragma unroll
  for (int c = 0; c < N_PT; ++c) acc[c] = 0.0f;

  auto lut_pair = [&](int gl, uint32_t code12) -> float {
    return __half2float(s_lut[gl][code12 & 0x3Fu]) +
           __half2float(s_lut[gl][64u + ((code12 >> 6) & 0x3Fu)]);
  };

  for (int blk = b_start; blk < b_end; ++blk) {
    const uint4* lut_src = reinterpret_cast<const uint4*>(lut128 + static_cast<size_t>(blk * 32) * 128);
    uint4* lut_dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
    #pragma unroll
    for (int i = tid; i < 512; i += THREADS) lut_dst[i] = lut_src[i];
    __syncthreads();

    float blk_acc[N_PT];
    #pragma unroll
    for (int c = 0; c < N_PT; ++c) blk_acc[c] = 0.0f;

    #pragma unroll
    for (int q8 = 0; q8 < 4; ++q8) {
      const size_t off = static_cast<size_t>(blk * 4 + q8) * N + n_base;
      const int gl = q8 * 8;
      #pragma unroll
      for (int c = 0; c < N_PT; ++c) {
        int col = n_base + c * THREADS;
        if (col < N) {
          uint32_t wa = TIERVQ_LDG(q_a + off + c * THREADS);
          uint32_t wb = TIERVQ_LDG(q_b + off + c * THREADS);
          uint32_t wc = TIERVQ_LDG(q_c + off + c * THREADS);
          blk_acc[c] += lut_pair(gl + 0, wa & 0xFFFu)
                      + lut_pair(gl + 1, (wa >> 12) & 0xFFFu)
                      + lut_pair(gl + 2, ((wa >> 24) | ((wb & 0xFu) << 8)) & 0xFFFu)
                      + lut_pair(gl + 3, (wb >> 4) & 0xFFFu)
                      + lut_pair(gl + 4, (wb >> 16) & 0xFFFu)
                      + lut_pair(gl + 5, ((wb >> 28) | ((wc & 0xFFu) << 4)) & 0xFFFu)
                      + lut_pair(gl + 6, (wc >> 8) & 0xFFFu)
                      + lut_pair(gl + 7, (wc >> 20) & 0xFFFu);
        }
      }
    }

    const uint16_t* s_row = scale + static_cast<size_t>(blk) * N + n_base;
    #pragma unroll
    for (int c = 0; c < N_PT; ++c) {
      int col = n_base + c * THREADS;
      if (col < N) acc[c] += blk_acc[c] * TIERVQ_BF16_TO_F32(TIERVQ_LDG(s_row + c * THREADS));
    }
    __syncthreads();
  }

  float* dst_row = out_part + static_cast<size_t>(sk_id) * N;
  #pragma unroll
  for (int c = 0; c < N_PT; ++c) {
    int col = n_base + c * THREADS;
    if (col < N) dst_row[col] = acc[c];
  }
}

}  // namespace tiervq::kernels
