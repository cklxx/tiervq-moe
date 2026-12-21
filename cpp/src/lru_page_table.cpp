// SPDX-License-Identifier: Apache-2.0
// Backend-agnostic Hot-LRU Page Table, Non-Uniform KV-Source Budget, and
// Coalesced uint32 Weight Packer for TierVQ-MoE.

#include "tiervq/backend.hpp"

#include <algorithm>
#include <cassert>
#include <limits>

namespace tiervq {

std::vector<int> build_layer_hot_budgets(const LayerBudgetConfig& cfg) {
  std::vector<int> budgets(cfg.num_layers, cfg.avg_hot_k);
  const int n_prot = std::max(0, cfg.kv_prot_end - cfg.kv_prot_start + 1);
  const int n_other = cfg.num_layers - n_prot;
  if (n_prot == 0 || n_other <= 0) return budgets;

  const int total_slots = cfg.num_layers * cfg.avg_hot_k;
  const int rem_slots = total_slots - n_prot * cfg.kv_prot_hot_k;
  const int base_other = rem_slots / n_other;
  int extra = rem_slots - base_other * n_other;

  for (int l = 0; l < cfg.num_layers; ++l) {
    if (l >= cfg.kv_prot_start && l <= cfg.kv_prot_end) {
      budgets[l] = cfg.kv_prot_hot_k;
    } else {
      budgets[l] = base_other + (extra > 0 ? 1 : 0);
      if (extra > 0) --extra;
    }
  }
  return budgets;
}

HotLruPageTable::HotLruPageTable(int32_t layer_id, int32_t num_experts,
                                 int32_t hot_capacity, int32_t async_delay_steps)
    : layer_id_(layer_id),
      num_experts_(num_experts),
      capacity_(std::min(hot_capacity, num_experts)),
      async_delay_steps_(std::max(0, async_delay_steps)),
      hot_slot_(num_experts, -1),
      slot_to_expert_(capacity_, -1),
      slot_last_used_(capacity_, 0),
      inflight_(num_experts, 0) {}

void HotLruPageTable::seed_resident(const std::vector<int32_t>& initial_hot_ids) {
  std::fill(hot_slot_.begin(), hot_slot_.end(), static_cast<int16_t>(-1));
  std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), -1);
  std::fill(slot_last_used_.begin(), slot_last_used_.end(), 0);
  std::fill(inflight_.begin(), inflight_.end(), static_cast<uint8_t>(0));
  pending_queue_.clear();
  clock_ = 0;

  const int n = std::min<int>(capacity_, static_cast<int>(initial_hot_ids.size()));
  for (int s = 0; s < n; ++s) {
    const int32_t eid = initial_hot_ids[s];
    if (eid >= 0 && eid < num_experts_ && hot_slot_[eid] < 0) {
      hot_slot_[eid] = static_cast<int16_t>(s);
      slot_to_expert_[s] = eid;
      slot_last_used_[s] = ++clock_;
    }
  }
}

int16_t HotLruPageTable::pick_lru_victim() const {
  int16_t best_slot = 0;
  int64_t best_ts = std::numeric_limits<int64_t>::max();
  for (int s = 0; s < capacity_; ++s) {
    if (slot_to_expert_[s] < 0) return static_cast<int16_t>(s);
    if (slot_last_used_[s] < best_ts) {
      best_ts = slot_last_used_[s];
      best_slot = static_cast<int16_t>(s);
    }
  }
  return best_slot;
}

std::vector<std::pair<int32_t, int16_t>> HotLruPageTable::poll_completions(int64_t cur_step) {
  std::vector<std::pair<int32_t, int16_t>> installed;
  while (!pending_queue_.empty() && pending_queue_.front().ready_at_step <= cur_step) {
    PromotionRequest req = pending_queue_.front();
    pending_queue_.pop_front();
    inflight_[req.expert_id] = 0;
    if (hot_slot_[req.expert_id] >= 0) continue;  // Already resident

    const int16_t slot = pick_lru_victim();
    const int32_t evicted = slot_to_expert_[slot];
    if (evicted >= 0) hot_slot_[evicted] = -1;

    hot_slot_[req.expert_id] = slot;
    slot_to_expert_[slot] = req.expert_id;
    slot_last_used_[slot] = ++clock_;
    installed.emplace_back(req.expert_id, slot);
  }
  return installed;
}

std::vector<PromotionRequest> HotLruPageTable::observe_routing(
    const int32_t* expert_ids, int32_t count, int64_t cur_step) {
  std::vector<PromotionRequest> issued;
  if (capacity_ <= 0) {
    misses_ += count;
    return issued;
  }

  for (int32_t i = 0; i < count; ++i) {
    const int32_t eid = expert_ids[i];
    if (eid < 0 || eid >= num_experts_) continue;
    const int16_t slot = hot_slot_[eid];
    if (slot >= 0) {
      ++hits_;
      slot_last_used_[slot] = ++clock_;
    } else {
      ++misses_;
      if (!inflight_[eid]) {
        inflight_[eid] = 1;
        PromotionRequest req;
        req.layer_id = layer_id_;
        req.expert_id = eid;
        req.target_slot = pick_lru_victim();
        req.ready_at_step = cur_step + async_delay_steps_;
        pending_queue_.push_back(req);
        issued.push_back(req);
      }
    }
  }
  return issued;
}

void pack_coalesced_u32_weights(
    const uint8_t* idx_en_g,
    const uint16_t* scale_en_b,
    int32_t E, int32_t N, int32_t K,
    std::vector<uint32_t>& out_q_u32,
    std::vector<uint16_t>& out_s_bf16) {
  assert(K % 256 == 0);
  const int32_t G = K / 8;
  const int32_t G4 = G / 4;
  const int32_t B = K / 256;
  out_q_u32.resize(static_cast<size_t>(E) * G4 * N);
  out_s_bf16.resize(static_cast<size_t>(E) * B * N);

  for (int32_t e = 0; e < E; ++e) {
    for (int32_t g4 = 0; g4 < G4; ++g4) {
      for (int32_t n = 0; n < N; ++n) {
        const size_t src_base = (static_cast<size_t>(e) * N + n) * G + g4 * 4;
        const uint32_t w = static_cast<uint32_t>(idx_en_g[src_base + 0]) |
                           (static_cast<uint32_t>(idx_en_g[src_base + 1]) << 8) |
                           (static_cast<uint32_t>(idx_en_g[src_base + 2]) << 16) |
                           (static_cast<uint32_t>(idx_en_g[src_base + 3]) << 24);
        out_q_u32[(static_cast<size_t>(e) * G4 + g4) * N + n] = w;
      }
    }
    for (int32_t b = 0; b < B; ++b) {
      for (int32_t n = 0; n < N; ++n) {
        out_s_bf16[(static_cast<size_t>(e) * B + b) * N + n] =
            scale_en_b[(static_cast<size_t>(e) * N + n) * B + b];
      }
    }
  }
}

}  // namespace tiervq
