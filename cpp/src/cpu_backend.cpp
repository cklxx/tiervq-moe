// SPDX-License-Identifier: Apache-2.0
// Portable C++20 Reference Backend for TierVQ-MoE (CPU / macOS / Linux / CI).
// Implements exact FWHT-256 + Shared-Codebook Activation-LUT (SC-LUT-VQ) +
// Expert-Union M=1..8 deduplication + Clamped SwiGLU.

#include "tiervq/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace tiervq {
namespace {

inline float bf16_to_f32(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

void fwht256_inplace(float* x, int32_t n) {
  for (int32_t blk = 0; blk < n; blk += 256) {
    float* p = x + blk;
    for (int32_t len = 1; len < 256; len <<= 1) {
      for (int32_t i = 0; i < 256; i += (len << 1)) {
        for (int32_t j = 0; j < len; ++j) {
          float u = p[i + j];
          float v = p[i + j + len];
          p[i + j] = u + v;
          p[i + j + len] = u - v;
        }
      }
    }
    for (int32_t i = 0; i < 256; ++i) p[i] *= 0.0625f;
  }
}

struct UnionEntry {
  int32_t eid = 0;
  std::vector<int32_t> tok_ids;
  std::vector<float> tok_w;
};

class CpuRefBackend final : public TierVQBackend {
 public:
  tiervq_backend_kind_t kind() const override { return TIERVQ_BACKEND_CPU_REF; }
  const char* name() const override { return "tiervq-cpu-ref-sclut"; }

  tiervq_status_t cold_moe_forward(
      const tiervq_cold_layer_desc_t& layer,
      const uint16_t* x_bf16,
      const int32_t* topk_ids_i32,
      const float* topk_w_f32,
      const int16_t* hot_slot_i16,
      tiervq_workspace_t& /*ws*/,
      float* y_out_f32,
      int32_t M,
      int32_t top_k,
      void* /*stream*/) override {
    if (!x_bf16 || !topk_ids_i32 || !topk_w_f32 || !hot_slot_i16 || !y_out_f32) {
      return TIERVQ_ERR_INVALID_ARG;
    }
    const int32_t H = layer.hidden;
    const int32_t I = layer.inter;
    const int32_t N13 = 2 * I;
    const int32_t G13 = H / 8;
    const int32_t G4_13 = G13 / 4;
    const int32_t B13 = H / 256;
    const int32_t G2 = I / 8;
    const int32_t G4_2 = G2 / 4;
    const int32_t B2 = I / 256;

    // 1. Build Cold Expert-Union (filter hot_slot >= 0, deduplicate across M tokens)
    std::vector<UnionEntry> ulist;
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t k = 0; k < top_k; ++k) {
        const int32_t eid = topk_ids_i32[m * top_k + k];
        if (hot_slot_i16[eid] >= 0) continue;
        const float rw = topk_w_f32[m * top_k + k];
        int found = -1;
        for (int u = 0; u < static_cast<int>(ulist.size()); ++u) {
          if (ulist[u].eid == eid) { found = u; break; }
        }
        if (found < 0) {
          found = static_cast<int>(ulist.size());
          ulist.push_back(UnionEntry{eid, {}, {}});
        }
        ulist[found].tok_ids.push_back(m);
        ulist[found].tok_w.push_back(rw);
      }
    }
    if (ulist.empty()) return TIERVQ_OK;

    // 2. FWHT-256 + Shared-Codebook Activation-LUT13 ONCE for all cold experts!
    std::vector<float> lut13(static_cast<size_t>(M) * G13 * 256);
    std::vector<float> x_rot(H);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t i = 0; i < H; ++i) x_rot[i] = bf16_to_f32(x_bf16[m * H + i]);
      fwht256_inplace(x_rot.data(), H);
      for (int32_t g = 0; g < G13; ++g) {
        const float* xg = x_rot.data() + g * 8;
        float* lrow = lut13.data() + (static_cast<size_t>(m) * G13 + g) * 256;
        for (int32_t u = 0; u < 256; ++u) {
          const float* c = layer.cb13_f32 + u * 8;
          float d = 0.0f;
          for (int k = 0; k < 8; ++k) d += xg[k] * c[k];
          lrow[u] = d;
        }
      }
    }

    // 3. Process each unique cold expert ONCE for all tokens hitting it!
    std::vector<float> gate_up;
    std::vector<float> h_mid(I);
    std::vector<float> lut2(static_cast<size_t>(G2) * 256);

    for (const auto& ue : ulist) {
      const int32_t tc = static_cast<int32_t>(ue.tok_ids.size());
      gate_up.assign(static_cast<size_t>(tc) * N13, 0.0f);

      const uint32_t* w13_q = layer.w13_q_u32 + static_cast<size_t>(ue.eid) * G4_13 * N13;
      const uint16_t* w13_s = layer.w13_s_bf16 + static_cast<size_t>(ue.eid) * B13 * N13;

      for (int32_t blk = 0; blk < B13; ++blk) {
        std::vector<float> blk_acc(static_cast<size_t>(tc) * N13, 0.0f);
        for (int32_t sub = 0; sub < 8; ++sub) {
          const int32_t g4 = blk * 8 + sub;
          const uint32_t* qrow = w13_q + static_cast<size_t>(g4) * N13;
          for (int32_t t = 0; t < tc; ++t) {
            const int32_t m = ue.tok_ids[t];
            const float* l0 = lut13.data() + (static_cast<size_t>(m) * G13 + g4 * 4 + 0) * 256;
            const float* l1 = lut13.data() + (static_cast<size_t>(m) * G13 + g4 * 4 + 1) * 256;
            const float* l2 = lut13.data() + (static_cast<size_t>(m) * G13 + g4 * 4 + 2) * 256;
            const float* l3 = lut13.data() + (static_cast<size_t>(m) * G13 + g4 * 4 + 3) * 256;
            float* acc = blk_acc.data() + static_cast<size_t>(t) * N13;
            for (int32_t n = 0; n < N13; ++n) {
              const uint32_t w = qrow[n];
              acc[n] += l0[w & 0xFFu] + l1[(w >> 8) & 0xFFu] +
                        l2[(w >> 16) & 0xFFu] + l3[w >> 24];
            }
          }
        }
        const uint16_t* srow = w13_s + static_cast<size_t>(blk) * N13;
        for (int32_t n = 0; n < N13; ++n) {
          const float sc = bf16_to_f32(srow[n]);
          for (int32_t t = 0; t < tc; ++t) {
            gate_up[static_cast<size_t>(t) * N13 + n] +=
                blk_acc[static_cast<size_t>(t) * N13 + n] * sc;
          }
        }
      }

      // Clamped SwiGLU + Router Weight + FWHT-256 + LUT2 -> W2 Accumulate
      const uint32_t* w2_q = layer.w2_q_u32 + static_cast<size_t>(ue.eid) * G4_2 * H;
      const uint16_t* w2_s = layer.w2_s_bf16 + static_cast<size_t>(ue.eid) * B2 * H;

      for (int32_t t = 0; t < tc; ++t) {
        const float* gu = gate_up.data() + static_cast<size_t>(t) * N13;
        const float rw = ue.tok_w[t];
        for (int32_t i = 0; i < I; ++i) {
          float g = gu[i];
          float u = gu[I + i];
          if (layer.swiglu_limit > 0.0f) {
            g = std::min(g, layer.swiglu_limit);
            u = std::clamp(u, -layer.swiglu_limit, layer.swiglu_limit);
          }
          h_mid[i] = (g / (1.0f + std::exp(-g))) * u * rw;
        }
        fwht256_inplace(h_mid.data(), I);
        for (int32_t g = 0; g < G2; ++g) {
          const float* hg = h_mid.data() + g * 8;
          float* lrow = lut2.data() + static_cast<size_t>(g) * 256;
          for (int32_t u = 0; u < 256; ++u) {
            const float* c = layer.cb2_f32 + u * 8;
            float d = 0.0f;
            for (int k = 0; k < 8; ++k) d += hg[k] * c[k];
            lrow[u] = d;
          }
        }
        float* yout = y_out_f32 + static_cast<size_t>(ue.tok_ids[t]) * H;
        for (int32_t blk = 0; blk < B2; ++blk) {
          std::vector<float> bacc(H, 0.0f);
          for (int32_t sub = 0; sub < 8; ++sub) {
            const int32_t g4 = blk * 8 + sub;
            const uint32_t* qrow = w2_q + static_cast<size_t>(g4) * H;
            const float* l0 = lut2.data() + static_cast<size_t>(g4 * 4 + 0) * 256;
            const float* l1 = lut2.data() + static_cast<size_t>(g4 * 4 + 1) * 256;
            const float* l2 = lut2.data() + static_cast<size_t>(g4 * 4 + 2) * 256;
            const float* l3 = lut2.data() + static_cast<size_t>(g4 * 4 + 3) * 256;
            for (int32_t n = 0; n < H; ++n) {
              const uint32_t w = qrow[n];
              bacc[n] += l0[w & 0xFFu] + l1[(w >> 8) & 0xFFu] +
                         l2[(w >> 16) & 0xFFu] + l3[w >> 24];
            }
          }
          const uint16_t* srow = w2_s + static_cast<size_t>(blk) * H;
          for (int32_t n = 0; n < H; ++n) {
            yout[n] += bacc[n] * bf16_to_f32(srow[n]);
          }
        }
      }
    }
    return TIERVQ_OK;
  }
};

}  // namespace

#if !defined(TIERVQ_ENABLE_CUDA) && !defined(TIERVQ_ENABLE_HIP)
std::unique_ptr<TierVQBackend> create_default_backend() {
  return std::make_unique<CpuRefBackend>();
}
#endif

}  // namespace tiervq

extern "C" {

#if !defined(TIERVQ_ENABLE_CUDA) && !defined(TIERVQ_ENABLE_HIP)
tiervq_backend_kind_t tiervq_active_backend(void) {
  return TIERVQ_BACKEND_CPU_REF;
}
#endif

void tiervq_workspace_bytes(int32_t max_m, int32_t top_k, int32_t hidden,
                            int32_t inter, size_t* union_bytes,
                            size_t* lut13_bytes, size_t* gate_up_bytes,
                            size_t* lut2_bytes) {
  const int32_t max_union = max_m * top_k;
  if (union_bytes) *union_bytes = 4096;
  if (lut13_bytes) *lut13_bytes = static_cast<size_t>(max_m) * (hidden / 8) * 256 * sizeof(uint16_t);
  if (gate_up_bytes) *gate_up_bytes = static_cast<size_t>(max_union) * max_m * (2 * inter) * sizeof(float);
  if (lut2_bytes) *lut2_bytes = static_cast<size_t>(max_union) * max_m * (inter / 8) * 256 * sizeof(uint16_t);
}

#if !defined(TIERVQ_ENABLE_CUDA) && !defined(TIERVQ_ENABLE_HIP)
tiervq_status_t tiervq_cold_moe_forward(
    const tiervq_cold_layer_desc_t* layer,
    const uint16_t* x_bf16,
    const int32_t* topk_ids_i32,
    const float* topk_w_f32,
    const int16_t* hot_slot_i16,
    tiervq_workspace_t* ws,
    float* y_out_f32,
    int32_t M,
    int32_t top_k,
    void* stream) {
  if (!layer || !ws) return TIERVQ_ERR_INVALID_ARG;
  static auto backend = tiervq::create_default_backend();
  return backend->cold_moe_forward(*layer, x_bf16, topk_ids_i32, topk_w_f32,
                                   hot_slot_i16, *ws, y_out_f32, M, top_k, stream);
}
#endif

}  // extern "C"
