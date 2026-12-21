// SPDX-License-Identifier: Apache-2.0
// Drop-in C++20 Adapter integrating libtiervq_backend into ummInfer's
// backend-agnostic DeepSeek-V4.1 engine (native/deepseek_v41/).
//
// Usage inside ummInfer:
//   Replace the monolithic 384-expert MXFP4 `launch_dsv41_moe_routed(...)` call
//   with `TierVQMoEDispatcher::forward(...)`, which:
//     1. Runs Hot-K MXFP4 experts (avg K=48; L12..L24 K=76 KV-Source protected)
//        via the active backend's native MXFP4 kernel (CUDA SM90 or AMD HIP RDNA 3.5).
//     2. Runs all Cold misses (0% skipping, 0 ms SSD stall) via `libtiervq_backend`
//        (SC-LUT-VQ Split-K + Warp-Shuffle FWHT-256 + Expert-Union M=1..8).
//     3. Works seamlessly with ummInfer's native DSpark k=5 speculative verifier
//        (`M = 6` batched verify) and 203 GB CPU-mmap Engram table.

#pragma once

#include "tiervq/backend.hpp"
#include "tiervq/tiervq_c_api.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace tiervq::umminfer {

// Function signature for the host runtime's Hot-Tier MXFP4 routed MoE launcher.
// On NVIDIA SM90 this binds directly to `umminfer::dsv41::kernels::launch_dsv41_moe_routed`
// (indexed through `hot_slot_i16[eid]`); on AMD RDNA 3.5 it binds to the ROCm/HIP
// MXFP4/WMMA Hot-K kernel over Unified Memory.
using HotMxfp4LaunchFn = std::function<void(
    const uint16_t* x_bf16,
    const int32_t* topk_ids_i32,
    const float* topk_w_f32,
    const int16_t* hot_slot_i16,
    float* y_out_f32,
    int32_t M,
    int32_t top_k,
    void* stream)>;

// Backend-agnostic Dual-Tier MoE layer dispatcher for ummInfer.
class TierVQMoEDispatcher {
 public:
  TierVQMoEDispatcher(int32_t layer_id,
                      tiervq_cold_layer_desc_t cold_desc,
                      int32_t hot_capacity,
                      int32_t async_nvme_delay_steps = 2)
      : page_table_(layer_id, cold_desc.num_experts, hot_capacity, async_nvme_delay_steps),
        cold_desc_(cold_desc) {}

  HotLruPageTable& page_table() { return page_table_; }
  const HotLruPageTable& page_table() const { return page_table_; }

  // Execute one Dual-Tier MoE layer for M tokens (M=1 decode or M=6 DSpark verify):
  //   - `hot_slot_device_i16`: device-resident copy of page_table_.hot_slot_map()
  //     (updated asynchronously whenever io_uring completes a background promotion).
  //   - `y_out_f32`: [M, hidden] output accumulator (zeroed or pre-filled with shared_out).
  tiervq_status_t forward(const uint16_t* x_bf16,
                          const int32_t* topk_ids_i32,
                          const float* topk_w_f32,
                          const int16_t* hot_slot_device_i16,
                          tiervq_workspace_t* ws,
                          float* y_out_f32,
                          int32_t M,
                          int32_t top_k,
                          void* stream,
                          const HotMxfp4LaunchFn& launch_hot_mxfp4) {
    // 1. Hot-Tier MXFP4 (hits >= 0 in hot_slot_device_i16)
    if (launch_hot_mxfp4 && page_table_.capacity() > 0) {
      launch_hot_mxfp4(x_bf16, topk_ids_i32, topk_w_f32, hot_slot_device_i16,
                       y_out_f32, M, top_k, stream);
    }
    // 2. Cold-Tier 1-Bit SC-LUT-VQ (misses == -1 in hot_slot_device_i16, 0% skip, 0 ms stall!)
    return tiervq_cold_moe_forward(&cold_desc_, x_bf16, topk_ids_i32, topk_w_f32,
                                   hot_slot_device_i16, ws, y_out_f32, M, top_k, stream);
  }

 private:
  HotLruPageTable page_table_;
  tiervq_cold_layer_desc_t cold_desc_;
};

}  // namespace tiervq::umminfer
