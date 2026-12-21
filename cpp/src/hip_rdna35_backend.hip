// SPDX-License-Identifier: Apache-2.0
// Production AMD ROCm / HIP Backend for libtiervq_backend
// Target: AMD Ryzen AI Max+ 395 (Strix Halo, RDNA 3.5 gfx1151, 40 CUs,
//         Wave32, 64 KB LDS/CU, 128 GiB Unified LPDDR5X @ 256 GB/s)
//         and CDNA (gfx942 MI300X, Wave64).
//
// Key RDNA 3.5 optimizations:
//   - Native Wave32 in-register FWHT-256 via __shfl_xor (0 LDS, 128-bit load)
//   - 16 KB LDS SC-LUT-VQ tile (fits 4x inside RDNA 3.5's 64 KB LDS -> 4 waves/CU!)
//   - Coalesced [E, G4, N] uint32 loads (32 lanes * 4B = 128B exact cache line!)
//   - Zero-copy Unified Memory (UMA): CPU io_uring promotes Hot MXFP4 experts
//     directly into unified RAM without PCIe DMA copies!

#include "tiervq/backend.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace tiervq {
namespace {

constexpr int kMaxSpecM = 8;
constexpr int kTopK = 6;
constexpr int kMaxUnion = kMaxSpecM * kTopK;

struct ColdExpertUnion {
  int num_unique;
  int exp_ids[kMaxUnion];
  int tok_cnt[kMaxUnion];
  int tok_ids[kMaxUnion][kMaxSpecM];
  float tok_w[kMaxUnion][kMaxSpecM];
};

// Native RDNA 3.5 Wave32 (and CDNA Wave64 sub-wave32) in-register FWHT-256!
__device__ __forceinline__ void wave32_fwht256_inplace(float v[8]) {
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float a = v[i], b = v[i + 1];
    v[i] = a + b; v[i + 1] = a - b;
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
    v[i] = a0 + b0; v[i + 2] = a0 - b0;
    v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float a = v[i], b = v[i + 4];
    v[i] = a + b; v[i + 4] = a - b;
  }
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float partner = __shfl_xor(v[i], mask, 32);
      v[i] = (lane & mask) ? (partner - v[i]) : (v[i] + partner);
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

__device__ __forceinline__ float hip_bf16_bits_to_f32(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  return __uint_as_float(u);
}

__global__ void build_cold_expert_union_hip(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const int16_t* __restrict__ hot_slot,
    ColdExpertUnion* __restrict__ u_out,
    int M, int K_top) {
  if (threadIdx.x != 0) return;
  int nu = 0;
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K_top; ++k) {
      int eid = topk_ids[m * K_top + k];
      if (hot_slot[eid] >= 0) continue;
      float rw = topk_w[m * K_top + k];
      int found = -1;
      for (int u = 0; u < nu; ++u) {
        if (u_out->exp_ids[u] == eid) { found = u; break; }
      }
      if (found < 0) {
        found = nu++;
        u_out->exp_ids[found] = eid;
        u_out->tok_cnt[found] = 0;
      }
      int pos = u_out->tok_cnt[found]++;
      u_out->tok_ids[found][pos] = m;
      u_out->tok_w[found][pos] = rw;
    }
  }
  u_out->num_unique = nu;
}

__global__ void fused_fwht256_build_lut_hip(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ cb,
    __half* __restrict__ lut_out,
    int M, int K) {
  const int blk256 = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  __shared__ float sx[256];
  if (tid < 32) {
    const int base = (m * K) + blk256 * 256 + tid * 8;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = hip_bf16_bits_to_f32(x_bf16[base + i]);
    wave32_fwht256_inplace(v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) sx[tid * 8 + i] = v[i];
  }
  __syncthreads();
  const float4 c0 = *reinterpret_cast<const float4*>(cb + tid * 8);
  const float4 c1 = *reinterpret_cast<const float4*>(cb + tid * 8 + 4);
  const int G = K >> 3, g_base = blk256 * 32;
  #pragma unroll 4
  for (int gl = 0; gl < 32; ++gl) {
    const float* xg = sx + gl * 8;
    float dot = xg[0]*c0.x + xg[1]*c0.y + xg[2]*c0.z + xg[3]*c0.w +
                xg[4]*c1.x + xg[5]*c1.y + xg[6]*c1.z + xg[7]*c1.w;
    lut_out[((size_t)m * G + (g_base + gl)) * 256 + tid] = __float2half(dot);
  }
}

// RDNA 3.5 LDS-tuned SC-LUT-VQ W13: uses __half LDS (16 KB for 8 tokens x 4 groups!)
// Fits 4x simultaneously inside RDNA 3.5's 64 KB LDS per CU for maximum LPDDR5X occupancy!
template <int THREADS, int N_PT>
__global__ void grouped_union_w13_rms256_hip(
    const __half* __restrict__ lut13,
    const uint32_t* __restrict__ w13_q_all,
    const uint16_t* __restrict__ w13_s_all,
    const ColdExpertUnion* __restrict__ u_info,
    float* __restrict__ gate_up_out,
    int N13, int B13, int split_k) {
  const int u_idx = blockIdx.z;
  if (u_idx >= u_info->num_unique) return;
  constexpr int BN = THREADS * N_PT;
  const int eid = u_info->exp_ids[u_idx];
  const int tc = u_info->tok_cnt[u_idx];
  const int tid = threadIdx.x;
  const int n_base = blockIdx.x * BN + tid;
  const int sk_id = blockIdx.y;

  const int b_per_sk = (B13 + split_k - 1) / split_k;
  const int b_start = sk_id * b_per_sk;
  const int b_end = min(b_start + b_per_sk, B13);
  if (b_start >= b_end) return;

  const int G13 = B13 * 32, G4_13 = B13 * 8;
  const uint32_t* q_ptr = w13_q_all + (size_t)eid * G4_13 * N13;
  const uint16_t* s_ptr = w13_s_all + (size_t)eid * B13 * N13;

  int tids[kMaxSpecM];
  float acc[kMaxSpecM][N_PT];
  #pragma unroll
  for (int t = 0; t < kMaxSpecM; ++t) {
    tids[t] = (t < tc) ? u_info->tok_ids[u_idx][t] : 0;
    #pragma unroll
    for (int c = 0; c < N_PT; ++c) acc[t][c] = 0.0f;
  }

  // 8 * 4 * 256 * 2B = 16 KB LDS (fits 4 workgroups/CU on RDNA 3.5!)
  __shared__ __half s_lut[kMaxSpecM][4][256];

  for (int blk = b_start; blk < b_end; ++blk) {
    float blk_acc[kMaxSpecM][N_PT];
    #pragma unroll
    for (int t = 0; t < kMaxSpecM; ++t)
      #pragma unroll
      for (int c = 0; c < N_PT; ++c) blk_acc[t][c] = 0.0f;

    for (int sub = 0; sub < 8; ++sub) {
      const int g4 = blk * 8 + sub;
      for (int t = 0; t < tc; ++t) {
        const uint4* src = reinterpret_cast<const uint4*>(
            lut13 + ((size_t)tids[t] * G13 + g4 * 4) * 256);
        uint4* dst = reinterpret_cast<uint4*>(&s_lut[t][0][0]);
        for (int i = tid; i < 128; i += THREADS) dst[i] = src[i];
      }
      __syncthreads();

      const uint32_t* row = q_ptr + (size_t)g4 * N13 + n_base;
      uint32_t w[N_PT];
      #pragma unroll
      for (int c = 0; c < N_PT; ++c) {
        int col = n_base + c * THREADS;
        w[c] = (col < N13) ? row[c * THREADS] : 0u;
      }
      for (int t = 0; t < tc; ++t) {
        #pragma unroll
        for (int c = 0; c < N_PT; ++c) {
          blk_acc[t][c] += __half2float(s_lut[t][0][w[c] & 0xFFu])
                         + __half2float(s_lut[t][1][(w[c] >> 8) & 0xFFu])
                         + __half2float(s_lut[t][2][(w[c] >> 16) & 0xFFu])
                         + __half2float(s_lut[t][3][w[c] >> 24]);
        }
      }
      __syncthreads();
    }

    const uint16_t* s_row = s_ptr + (size_t)blk * N13 + n_base;
    #pragma unroll
    for (int c = 0; c < N_PT; ++c) {
      int col = n_base + c * THREADS;
      if (col < N13) {
        float sc = hip_bf16_bits_to_f32(s_row[c * THREADS]);
        for (int t = 0; t < tc; ++t) acc[t][c] += blk_acc[t][c] * sc;
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < N_PT; ++c) {
    int col = n_base + c * THREADS;
    if (col < N13) {
      for (int t = 0; t < tc; ++t) {
        float* dst = gate_up_out + ((size_t)u_idx * kMaxSpecM + t) * N13 + col;
        if (split_k == 1) *dst = acc[t][c];
        else atomicAdd(dst, acc[t][c]);
      }
    }
  }
}

__global__ void fused_swiglu_fwht256_lut2_hip(
    const float* __restrict__ gate_up, const float* __restrict__ cb2,
    const ColdExpertUnion* __restrict__ u_info, __half* __restrict__ lut2_out,
    int I, float swiglu_limit) {
  const int blk256 = blockIdx.x, t = blockIdx.y, u_idx = blockIdx.z;
  if (u_idx >= u_info->num_unique || t >= u_info->tok_cnt[u_idx]) return;
  const int tid = threadIdx.x;
  const float rw = u_info->tok_w[u_idx][t];
  const float* gu = gate_up + ((size_t)u_idx * kMaxSpecM + t) * (2 * I);
  __shared__ float sx[256];
  if (tid < 32) {
    const int base = blk256 * 256 + tid * 8;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float g = gu[base + i], u = gu[I + base + i];
      if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
      }
      v[i] = (g / (1.0f + __expf(-g))) * u * rw;
    }
    wave32_fwht256_inplace(v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) sx[tid * 8 + i] = v[i];
  }
  __syncthreads();
  const float4 c0 = *reinterpret_cast<const float4*>(cb2 + tid * 8);
  const float4 c1 = *reinterpret_cast<const float4*>(cb2 + tid * 8 + 4);
  const int G2 = I >> 3, g_base = blk256 * 32;
  __half* out_base = lut2_out + ((size_t)u_idx * kMaxSpecM + t) * G2 * 256;
  #pragma unroll 4
  for (int gl = 0; gl < 32; ++gl) {
    const float* xg = sx + gl * 8;
    float dot = xg[0]*c0.x + xg[1]*c0.y + xg[2]*c0.z + xg[3]*c0.w +
                xg[4]*c1.x + xg[5]*c1.y + xg[6]*c1.z + xg[7]*c1.w;
    out_base[(size_t)(g_base + gl) * 256 + tid] = __float2half(dot);
  }
}

template <int THREADS, int N_PT>
__global__ void grouped_union_w2_rms256_accum_hip(
    const __half* __restrict__ lut2,
    const uint32_t* __restrict__ w2_q_all,
    const uint16_t* __restrict__ w2_s_all,
    const ColdExpertUnion* __restrict__ u_info,
    float* __restrict__ y_out,
    int H, int B2, int split_k) {
  const int u_idx = blockIdx.z;
  if (u_idx >= u_info->num_unique) return;
  constexpr int BN = THREADS * N_PT;
  const int eid = u_info->exp_ids[u_idx];
  const int tc = u_info->tok_cnt[u_idx];
  const int tid = threadIdx.x;
  const int n_base = blockIdx.x * BN + tid;
  const int sk_id = blockIdx.y;

  const int b_per_sk = (B2 + split_k - 1) / split_k;
  const int b_start = sk_id * b_per_sk;
  const int b_end = min(b_start + b_per_sk, B2);
  if (b_start >= b_end) return;

  const int G2 = B2 * 32, G4_2 = B2 * 8;
  const uint32_t* q_ptr = w2_q_all + (size_t)eid * G4_2 * H;
  const uint16_t* s_ptr = w2_s_all + (size_t)eid * B2 * H;

  float acc[kMaxSpecM][N_PT];
  #pragma unroll
  for (int t = 0; t < kMaxSpecM; ++t)
    #pragma unroll
    for (int c = 0; c < N_PT; ++c) acc[t][c] = 0.0f;

  __shared__ __half s_lut[kMaxSpecM][4][256];

  for (int blk = b_start; blk < b_end; ++blk) {
    float blk_acc[kMaxSpecM][N_PT];
    #pragma unroll
    for (int t = 0; t < kMaxSpecM; ++t)
      #pragma unroll
      for (int c = 0; c < N_PT; ++c) blk_acc[t][c] = 0.0f;

    for (int sub = 0; sub < 8; ++sub) {
      const int g4 = blk * 8 + sub;
      for (int t = 0; t < tc; ++t) {
        const uint4* src = reinterpret_cast<const uint4*>(
            lut2 + (((size_t)u_idx * kMaxSpecM + t) * G2 + g4 * 4) * 256);
        uint4* dst = reinterpret_cast<uint4*>(&s_lut[t][0][0]);
        for (int i = tid; i < 128; i += THREADS) dst[i] = src[i];
      }
      __syncthreads();

      const uint32_t* row = q_ptr + (size_t)g4 * H + n_base;
      uint32_t w[N_PT];
      #pragma unroll
      for (int c = 0; c < N_PT; ++c) {
        int col = n_base + c * THREADS;
        w[c] = (col < H) ? row[c * THREADS] : 0u;
      }
      for (int t = 0; t < tc; ++t) {
        #pragma unroll
        for (int c = 0; c < N_PT; ++c) {
          blk_acc[t][c] += __half2float(s_lut[t][0][w[c] & 0xFFu])
                         + __half2float(s_lut[t][1][(w[c] >> 8) & 0xFFu])
                         + __half2float(s_lut[t][2][(w[c] >> 16) & 0xFFu])
                         + __half2float(s_lut[t][3][w[c] >> 24]);
        }
      }
      __syncthreads();
    }

    const uint16_t* s_row = s_ptr + (size_t)blk * H + n_base;
    #pragma unroll
    for (int c = 0; c < N_PT; ++c) {
      int col = n_base + c * THREADS;
      if (col < H) {
        float sc = hip_bf16_bits_to_f32(s_row[c * THREADS]);
        for (int t = 0; t < tc; ++t) acc[t][c] += blk_acc[t][c] * sc;
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < N_PT; ++c) {
    int col = n_base + c * THREADS;
    if (col < H) {
      for (int t = 0; t < tc; ++t) {
        int m = u_info->tok_ids[u_idx][t];
        atomicAdd(y_out + (size_t)m * H + col, acc[t][c]);
      }
    }
  }
}

class HipRdna35Backend final : public TierVQBackend {
 public:
  tiervq_backend_kind_t kind() const override { return TIERVQ_BACKEND_HIP; }
  const char* name() const override { return "tiervq-hip-rdna35-sclut"; }

  tiervq_status_t cold_moe_forward(
      const tiervq_cold_layer_desc_t& layer,
      const uint16_t* x_bf16,
      const int32_t* topk_ids_i32,
      const float* topk_w_f32,
      const int16_t* hot_slot_i16,
      tiervq_workspace_t& ws,
      float* y_out_f32,
      int32_t M,
      int32_t top_k,
      void* stream_ptr) override {
    if (M <= 0 || M > kMaxSpecM || top_k <= 0 || top_k > kTopK) return TIERVQ_ERR_INVALID_ARG;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int H = layer.hidden, I = layer.inter, N13 = 2 * I;
    const int B13 = H / 256, B2 = I / 256;
    const int nu_grid = std::min(M * top_k, std::min(ws.max_union, kMaxUnion));
    // Tuned for RDNA 3.5 (40 CUs): keep 80-160 workgroups active for LPDDR5X saturation
    const int sk13 = (nu_grid <= 4) ? 5 : 4;
    const int sk2  = (nu_grid <= 4) ? 3 : 3;

    auto* u_ptr = reinterpret_cast<ColdExpertUnion*>(ws.union_buf);
    hipLaunchKernelGGL(build_cold_expert_union_hip, dim3(1), dim3(1), 0, stream,
                       topk_ids_i32, topk_w_f32, hot_slot_i16, u_ptr, M, top_k);

    hipLaunchKernelGGL(fused_fwht256_build_lut_hip, dim3(H / 256, M), dim3(256), 0, stream,
                       x_bf16, layer.cb13_f32, reinterpret_cast<__half*>(ws.lut13_f16), M, H);

    if (sk13 > 1) {
      hipMemsetAsync(ws.gate_up_f32, 0,
                     static_cast<size_t>(nu_grid) * kMaxSpecM * N13 * sizeof(float), stream);
    }
    hipLaunchKernelGGL((grouped_union_w13_rms256_hip<256, 4>),
                       dim3((N13 + 1023) / 1024, sk13, nu_grid), dim3(256), 0, stream,
                       reinterpret_cast<const __half*>(ws.lut13_f16),
                       layer.w13_q_u32, layer.w13_s_bf16, u_ptr,
                       reinterpret_cast<float*>(ws.gate_up_f32), N13, B13, sk13);

    hipLaunchKernelGGL(fused_swiglu_fwht256_lut2_hip,
                       dim3(I / 256, kMaxSpecM, nu_grid), dim3(256), 0, stream,
                       reinterpret_cast<const float*>(ws.gate_up_f32), layer.cb2_f32, u_ptr,
                       reinterpret_cast<__half*>(ws.lut2_f16), I, layer.swiglu_limit);

    hipLaunchKernelGGL((grouped_union_w2_rms256_accum_hip<256, 4>),
                       dim3((H + 1023) / 1024, sk2, nu_grid), dim3(256), 0, stream,
                       reinterpret_cast<const __half*>(ws.lut2_f16),
                       layer.w2_q_u32, layer.w2_s_bf16, u_ptr,
                       y_out_f32, H, B2, sk2);

    return (hipGetLastError() == hipSuccess) ? TIERVQ_OK : TIERVQ_ERR_RUNTIME;
  }
};

}  // namespace

std::unique_ptr<TierVQBackend> create_default_backend() {
  return std::make_unique<HipRdna35Backend>();
}

}  // namespace tiervq

extern "C" {

tiervq_backend_kind_t tiervq_active_backend(void) { return TIERVQ_BACKEND_HIP; }

tiervq_status_t tiervq_cold_moe_forward(
    const tiervq_cold_layer_desc_t* layer, const uint16_t* x_bf16,
    const int32_t* topk_ids_i32, const float* topk_w_f32,
    const int16_t* hot_slot_i16, tiervq_workspace_t* ws, float* y_out_f32,
    int32_t M, int32_t top_k, void* stream) {
  if (!layer || !ws) return TIERVQ_ERR_INVALID_ARG;
  static auto backend = tiervq::create_default_backend();
  return backend->cold_moe_forward(*layer, x_bf16, topk_ids_i32, topk_w_f32,
                                   hot_slot_i16, *ws, y_out_f32, M, top_k, stream);
}

}  // extern "C"
