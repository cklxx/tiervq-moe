// SPDX-License-Identifier: Apache-2.0
// Pure C ABI for libtiervq_backend — backend-agnostic TierVQ-MoE runtime library.
// Links cleanly into ummInfer (C++20), Zig, Rust, or Python (ctypes) with zero
// framework dependencies.

#ifndef TIERVQ_C_API_H_
#define TIERVQ_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum tiervq_backend_kind {
  TIERVQ_BACKEND_CPU_REF = 0,
  TIERVQ_BACKEND_CUDA    = 1,
  TIERVQ_BACKEND_HIP     = 2,
} tiervq_backend_kind_t;

typedef enum tiervq_status {
  TIERVQ_OK = 0,
  TIERVQ_ERR_INVALID_ARG = -1,
  TIERVQ_ERR_UNSUPPORTED = -2,
  TIERVQ_ERR_RUNTIME     = -3,
} tiervq_status_t;

// Coalesced 1.00-bit RMS Hadamard 8D-VQ layer descriptor (zero-copy view).
// All tensors are laid out with N contiguous for 128-byte coalesced warp loads:
//   w13_q_u32:  [num_experts, (hidden/32), 2*inter]   uint32_t (4 consecutive 8D-VQ bytes)
//   w13_s_bf16: [num_experts, (hidden/256), 2*inter]  uint16_t (BF16 per-256 RMS scale)
//   w2_q_u32:   [num_experts, (inter/32), hidden]     uint32_t
//   w2_s_bf16:  [num_experts, (inter/256), hidden]    uint16_t
//   cb13_f32:   [256, 8] float32 (universal shared codebook for W1+W3)
//   cb2_f32:    [256, 8] float32 (universal shared codebook for W2)
typedef struct tiervq_cold_layer_desc {
  const uint32_t* w13_q_u32;
  const uint16_t* w13_s_bf16;
  const uint32_t* w2_q_u32;
  const uint16_t* w2_s_bf16;
  const float*    cb13_f32;
  const float*    cb2_f32;
  int32_t num_experts;
  int32_t hidden;
  int32_t inter;
  float   swiglu_limit;
} tiervq_cold_layer_desc_t;

// Pre-allocated device/host workspace for zero-malloc graph-safe execution (M <= 8).
typedef struct tiervq_workspace {
  void* union_buf;     // sizeof(ColdExpertUnion), >= 4096 bytes
  void* lut13_f16;     // [max_m, hidden/8, 256] fp16
  void* gate_up_f32;   // [max_union, max_m, 2*inter] fp32
  void* lut2_f16;      // [max_union, max_m, inter/8, 256] fp16
  int32_t max_m;
  int32_t max_union;
} tiervq_workspace_t;

// Returns active compiled backend kind.
tiervq_backend_kind_t tiervq_active_backend(void);

// Returns required byte sizes for workspace buffers given (max_m, top_k, hidden, inter).
void tiervq_workspace_bytes(int32_t max_m, int32_t top_k, int32_t hidden,
                            int32_t inter, size_t* union_bytes,
                            size_t* lut13_bytes, size_t* gate_up_bytes,
                            size_t* lut2_bytes);

// Execute Cold-Tier SC-LUT-VQ MoE for M tokens (M <= 8, speculative verify or M=1 decode).
// Filters out hot experts using hot_slot_i16[eid] >= 0, deduplicates remaining cold
// experts into Expert-Union groups, computes Shared-Codebook Activation-LUT once,
// runs Split-K coalesced 1-bit W13 -> Fused (SwiGLU + RouterWeight + FWHT-256 + LUT2)
// -> Split-K W2, and accumulates into y_out_f32[M, hidden].
// Zero host synchronization on GPU backends (CUDA Graph / HIP Graph safe).
tiervq_status_t tiervq_cold_moe_forward(
    const tiervq_cold_layer_desc_t* layer,
    const uint16_t* x_bf16,        // [M, hidden] BF16
    const int32_t*  topk_ids_i32,  // [M, top_k] int32
    const float*    topk_w_f32,    // [M, top_k] fp32
    const int16_t*  hot_slot_i16,  // [num_experts] >=0 hot MXFP4 slot, -1 cold 1-bit
    tiervq_workspace_t* ws,
    float*          y_out_f32,     // [M, hidden] fp32 (accumulated into existing contents)
    int32_t M,
    int32_t top_k,
    void*   stream);               // cudaStream_t / hipStream_t / NULL for CPU

#ifdef __cplusplus
}
#endif

#endif  // TIERVQ_C_API_H_
