// SPDX-License-Identifier: Apache-2.0
// Backend-agnostic C++20 interfaces for TierVQ-MoE:
//   - HotLruPageTable: Non-uniform per-layer Hot-K MXFP4 LRU page table
//     (supports A3 KV-Source Protection + async NVMe promotion queue with 0 ms stall)
//   - TierVQBackend: Abstract compute backend implemented by CPU, CUDA (SM90+),
//     and AMD ROCm/HIP (RDNA 3.5 gfx1151 / CDNA) libraries.

#pragma once

#include "tiervq/tiervq_c_api.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

namespace tiervq {

// ---------------------------------------------------------------------------
// Non-Uniform Per-Layer Hot-K Budget Helper (A3 KV-Source Protection)
// ---------------------------------------------------------------------------
struct LayerBudgetConfig {
  int num_layers = 40;
  int avg_hot_k = 48;
  int kv_prot_start = 12;   // Inclusive layer index (L12..L24 carry dense KV/index)
  int kv_prot_end = 24;     // Inclusive layer index
  int kv_prot_hot_k = 76;   // Protected layer Hot-K budget
};

// Returns per-layer Hot-K vector matching exact total avg_hot_k * num_layers slots.
std::vector<int> build_layer_hot_budgets(const LayerBudgetConfig& cfg);

// ---------------------------------------------------------------------------
// Async NVMe Promotion Request (consumed by background io_uring / pread thread)
// ---------------------------------------------------------------------------
struct PromotionRequest {
  int32_t layer_id = 0;
  int32_t expert_id = 0;
  int16_t target_slot = 0;
  int64_t ready_at_step = 0;  // Simulated or real completion step
};

// ---------------------------------------------------------------------------
// Per-Layer Hot-LRU Page Table (Zero-Stall, Lookahead-Aware)
// ---------------------------------------------------------------------------
class HotLruPageTable {
 public:
  HotLruPageTable(int32_t layer_id, int32_t num_experts, int32_t hot_capacity,
                  int32_t async_delay_steps = 0);

  // Initialize resident set from offline routing priority order.
  void seed_resident(const std::vector<int32_t>& initial_hot_ids);

  // Advance step counter and commit any completed async NVMe promotions.
  // Returns list of (expert_id, slot) newly resident on this step.
  std::vector<std::pair<int32_t, int16_t>> poll_completions(int64_t cur_step);

  // Record a batch of routed expert IDs (e.g. M=1..6 speculative window).
  // Hits refresh LRU recency; misses schedule non-blocking async promotion
  // (if not already in-flight) while the current step executes Cold 1-bit SC-LUT-VQ!
  std::vector<PromotionRequest> observe_routing(const int32_t* expert_ids,
                                                int32_t count,
                                                int64_t cur_step);

  // Read-only slot table [num_experts]: >=0 Hot MXFP4 slot, -1 Cold 1-bit pool.
  const std::vector<int16_t>& hot_slot_map() const { return hot_slot_; }
  int32_t capacity() const { return capacity_; }
  int64_t total_hits() const { return hits_; }
  int64_t total_misses() const { return misses_; }
  double hit_rate() const {
    const int64_t tot = hits_ + misses_;
    return tot > 0 ? static_cast<double>(hits_) / static_cast<double>(tot) : 0.0;
  }

 private:
  int32_t layer_id_;
  int32_t num_experts_;
  int32_t capacity_;
  int32_t async_delay_steps_;

  std::vector<int16_t> hot_slot_;       // [num_experts], >=0 slot, -1 cold
  std::vector<int32_t> slot_to_expert_; // [capacity], resident expert id
  std::vector<int64_t> slot_last_used_; // [capacity], LRU timestamp
  std::vector<uint8_t> inflight_;       // [num_experts], 1 if async read pending
  std::deque<PromotionRequest> pending_queue_;

  int64_t clock_ = 0;
  int64_t hits_ = 0;
  int64_t misses_ = 0;

  int16_t pick_lru_victim() const;
};

// ---------------------------------------------------------------------------
// Backend-Agnostic Compute Interface (CPU / CUDA / AMD HIP)
// ---------------------------------------------------------------------------
class TierVQBackend {
 public:
  virtual ~TierVQBackend() = default;

  virtual tiervq_backend_kind_t kind() const = 0;
  virtual const char* name() const = 0;

  virtual tiervq_status_t cold_moe_forward(
      const tiervq_cold_layer_desc_t& layer,
      const uint16_t* x_bf16,
      const int32_t* topk_ids_i32,
      const float* topk_w_f32,
      const int16_t* hot_slot_i16,
      tiervq_workspace_t& ws,
      float* y_out_f32,
      int32_t M,
      int32_t top_k,
      void* stream) = 0;
};

// Factory returning the compiled backend instance (CPU, CUDA, or HIP).
std::unique_ptr<TierVQBackend> create_default_backend();

// Pack standard [E, N, K/8] uint8 + [E, N, K/256] bf16 into coalesced
// [E, K/32, N] uint32 + [E, K/256, N] bf16 layout for 128B warp coalescing.
void pack_coalesced_u32_weights(
    const uint8_t* idx_en_g,      // [E, N, K/8]
    const uint16_t* scale_en_b,   // [E, N, K/256]
    int32_t E, int32_t N, int32_t K,
    std::vector<uint32_t>& out_q_u32,
    std::vector<uint16_t>& out_s_bf16);

}  // namespace tiervq
