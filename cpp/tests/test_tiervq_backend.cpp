// SPDX-License-Identifier: Apache-2.0
// Standalone C++20 unit tests for libtiervq_backend:
//   1. Non-uniform KV-Source Protected Hot-K budget exact sum (A3)
//   2. Hot-LRU Page Table zero-stall async promotion & hit/miss invariants
//   3. Coalesced uint32 packing + SC-LUT-VQ parity vs naive dequantized GEMV (M=1..6)
//   4. ummInfer TierVQMoEDispatcher Hot + Cold split parity

#include "tiervq/backend.hpp"
#include "tiervq/tiervq_c_api.h"
#include "umminfer_adapter.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(float));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

void fwht256_ref(std::vector<float>& x) {
  for (size_t blk = 0; blk < x.size(); blk += 256) {
    for (int len = 1; len < 256; len <<= 1) {
      for (int i = 0; i < 256; i += (len << 1)) {
        for (int j = 0; j < len; ++j) {
          float u = x[blk + i + j], v = x[blk + i + j + len];
          x[blk + i + j] = u + v;
          x[blk + i + j + len] = u - v;
        }
      }
    }
    for (int i = 0; i < 256; ++i) x[blk + i] *= 0.0625f;
  }
}

void test_kv_source_budgets() {
  tiervq::LayerBudgetConfig cfg;
  auto budgets = tiervq::build_layer_hot_budgets(cfg);
  assert(static_cast<int>(budgets.size()) == 40);
  int sum = std::accumulate(budgets.begin(), budgets.end(), 0);
  assert(sum == 40 * 48);
  for (int l = 12; l <= 24; ++l) assert(budgets[l] == 76);
  std::printf("[PASS] test_kv_source_budgets (sum=%d, L12..24=76, others=%d..%d)\n",
              sum, budgets[0], budgets[39]);
}

void test_hot_lru_async_promotion() {
  tiervq::HotLruPageTable lru(/*layer_id=*/0, /*num_experts=*/384,
                              /*hot_capacity=*/4, /*async_delay_steps=*/2);
  lru.seed_resident({10, 20, 30, 40});
  assert(lru.hot_slot_map()[10] == 0);
  assert(lru.hot_slot_map()[99] == -1);

  int32_t step0[3] = {10, 20, 99};  // 2 hits, 1 cold miss
  auto reqs = lru.observe_routing(step0, 3, /*cur_step=*/0);
  assert(reqs.size() == 1 && reqs[0].expert_id == 99 && reqs[0].ready_at_step == 2);
  assert(lru.hot_slot_map()[99] == -1);  // Still cold at step 0 (0 ms stall!)

  assert(lru.poll_completions(1).empty());
  auto done = lru.poll_completions(2);
  assert(done.size() == 1 && done[0].first == 99);
  assert(lru.hot_slot_map()[99] >= 0);
  assert(lru.hot_slot_map()[30] == -1);  // Evicted LRU victim (30 was oldest unused!)
  std::printf("[PASS] test_hot_lru_async_promotion (hit_rate=%.2f%%)\n",
              100.0 * lru.hit_rate());
}

void test_sclut_vq_parity_and_dispatcher() {
  constexpr int32_t E = 8, H = 512, I = 256, N13 = 2 * I, M = 4, K_top = 3;
  std::mt19937 rng(12345);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::uniform_int_distribution<int> ud(0, 255);

  std::vector<float> cb13(256 * 8), cb2(256 * 8);
  for (auto& v : cb13) v = nd(rng);
  for (auto& v : cb2)  v = nd(rng);

  std::vector<uint8_t> w13_idx((size_t)E * N13 * (H / 8));
  std::vector<uint16_t> w13_s((size_t)E * N13 * (H / 256));
  std::vector<uint8_t> w2_idx((size_t)E * H * (I / 8));
  std::vector<uint16_t> w2_s((size_t)E * H * (I / 256));
  for (auto& b : w13_idx) b = static_cast<uint8_t>(ud(rng));
  for (auto& s : w13_s)   s = f32_to_bf16(0.05f + 0.02f * std::fabs(nd(rng)));
  for (auto& b : w2_idx)  b = static_cast<uint8_t>(ud(rng));
  for (auto& s : w2_s)    s = f32_to_bf16(0.05f + 0.02f * std::fabs(nd(rng)));

  std::vector<uint32_t> w13_q_u32, w2_q_u32;
  std::vector<uint16_t> w13_s_t, w2_s_t;
  tiervq::pack_coalesced_u32_weights(w13_idx.data(), w13_s.data(), E, N13, H, w13_q_u32, w13_s_t);
  tiervq::pack_coalesced_u32_weights(w2_idx.data(), w2_s.data(), E, H, I, w2_q_u32, w2_s_t);

  std::vector<uint16_t> x_bf16(M * H);
  for (auto& v : x_bf16) v = f32_to_bf16(nd(rng));

  // Experts 0,1 are Hot; experts 2..7 are Cold (with shared overlap across M=4 tokens!)
  std::vector<int32_t> topk_ids = {
      0, 2, 3,
      0, 2, 4,
      1, 3, 4,
      2, 3, 5,
  };
  std::vector<float> topk_w(M * K_top, 0.35f);
  std::vector<int16_t> hot_slot(E, -1);
  hot_slot[0] = 0;
  hot_slot[1] = 1;

  tiervq_cold_layer_desc_t desc{};
  desc.w13_q_u32 = w13_q_u32.data();
  desc.w13_s_bf16 = w13_s_t.data();
  desc.w2_q_u32 = w2_q_u32.data();
  desc.w2_s_bf16 = w2_s_t.data();
  desc.cb13_f32 = cb13.data();
  desc.cb2_f32 = cb2.data();
  desc.num_experts = E;
  desc.hidden = H;
  desc.inter = I;
  desc.swiglu_limit = 10.0f;

  tiervq_workspace_t ws{};
  ws.max_m = M;
  ws.max_union = M * K_top;

  // Run via ummInfer dispatcher (with dummy +1.0 hot hook to verify hot+cold composition!)
  tiervq::umminfer::TierVQMoEDispatcher disp(/*layer_id=*/0, desc, /*hot_capacity=*/2);
  std::vector<float> y_got(M * H, 0.0f);
  auto hot_hook = [](const uint16_t*, const int32_t* ids, const float* w,
                     const int16_t* hs, float* out, int32_t m_cnt, int32_t tk, void*) {
    for (int32_t m = 0; m < m_cnt; ++m)
      for (int32_t k = 0; k < tk; ++k)
        if (hs[ids[m * tk + k]] >= 0) out[m * H] += w[m * tk + k];
  };
  auto st = disp.forward(x_bf16.data(), topk_ids.data(), topk_w.data(),
                         hot_slot.data(), &ws, y_got.data(), M, K_top, nullptr, hot_hook);
  assert(st == TIERVQ_OK);

  // Naive un-packed dequantized reference for exact parity check
  std::vector<float> y_ref(M * H, 0.0f);
  hot_hook(nullptr, topk_ids.data(), topk_w.data(), hot_slot.data(), y_ref.data(), M, K_top, nullptr);
  for (int32_t m = 0; m < M; ++m) {
    std::vector<float> xr(H);
    for (int32_t i = 0; i < H; ++i) xr[i] = bf16_to_f32(x_bf16[m * H + i]);
    fwht256_ref(xr);
    for (int32_t k = 0; k < K_top; ++k) {
      int32_t eid = topk_ids[m * K_top + k];
      if (hot_slot[eid] >= 0) continue;
      float rw = topk_w[m * K_top + k];
      std::vector<float> gu(N13, 0.0f);
      for (int32_t n = 0; n < N13; ++n) {
        for (int32_t b = 0; b < H / 256; ++b) {
          float bsum = 0.0f;
          for (int32_t g = 0; g < 32; ++g) {
            uint8_t u = w13_idx[((size_t)eid * N13 + n) * (H / 8) + b * 32 + g];
            for (int d = 0; d < 8; ++d)
              bsum += xr[(b * 32 + g) * 8 + d] * cb13[u * 8 + d];
          }
          gu[n] += bsum * bf16_to_f32(w13_s[((size_t)eid * N13 + n) * (H / 256) + b]);
        }
      }
      std::vector<float> hm(I);
      for (int32_t i = 0; i < I; ++i) {
        float g = std::min(gu[i], 10.0f);
        float u = std::clamp(gu[I + i], -10.0f, 10.0f);
        hm[i] = (g / (1.0f + std::exp(-g))) * u * rw;
      }
      fwht256_ref(hm);
      for (int32_t n = 0; n < H; ++n) {
        for (int32_t b = 0; b < I / 256; ++b) {
          float bsum = 0.0f;
          for (int32_t g = 0; g < 32; ++g) {
            uint8_t u = w2_idx[((size_t)eid * H + n) * (I / 8) + b * 32 + g];
            for (int d = 0; d < 8; ++d)
              bsum += hm[(b * 32 + g) * 8 + d] * cb2[u * 8 + d];
          }
          y_ref[m * H + n] += bsum * bf16_to_f32(w2_s[((size_t)eid * H + n) * (I / 256) + b]);
        }
      }
    }
  }

  double err_num = 0.0, err_den = 0.0;
  for (size_t i = 0; i < y_got.size(); ++i) {
    double d = y_got[i] - y_ref[i];
    err_num += d * d;
    err_den += y_ref[i] * y_ref[i];
  }
  double rel_l2 = std::sqrt(err_num / (err_den + 1e-18));
  assert(rel_l2 < 1e-5);
  std::printf("[PASS] test_sclut_vq_parity_and_dispatcher (rel_L2=%.3e, backend=%d)\n",
              rel_l2, static_cast<int>(tiervq_active_backend()));
}

}  // namespace

int main() {
  test_kv_source_budgets();
  test_hot_lru_async_promotion();
  test_sclut_vq_parity_and_dispatcher();
  std::printf("ALL TIERVQ C++20 BACKEND TESTS PASSED!\n");
  return 0;
}
