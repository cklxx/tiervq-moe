"""Fused Triton 1.00-bit 8D-VQ GEMV/GEMM kernel with pure-PyTorch fallback.

Reads uint8 8D-VQ indices directly from HBM/DRAM, gathers centroids from the
2 KB L1/SRAM-resident universal Gaussian codebook, applies per-256-group BF16
RMS variance-preserving scales, and accumulates in FP32 with ZERO dequantized
weight writes to DRAM.
"""

from typing import Optional
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _vq8d_1bit_gemv_kernel(
        x_ptr,
        idx_ptr,
        scale_ptr,
        cb_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_in,
        stride_ik,
        stride_sn,
        stride_sg,
        stride_ym,
        stride_yn,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        n_groups = K // 256
        offs_d = tl.arange(0, 8)

        for g in range(0, n_groups):
            sc = tl.load(
                scale_ptr + offs_n * stride_sn + g * stride_sg,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
            g_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            base_byte = g * 32
            base_k = g * 256

            for v in range(0, 32):
                xv = tl.load(
                    x_ptr + pid_m * stride_xm + (base_k + v * 8 + offs_d) * stride_xk
                ).to(tl.float32)
                c_idx = tl.load(
                    idx_ptr + offs_n * stride_in + (base_byte + v) * stride_ik,
                    mask=mask_n,
                    other=0,
                ).to(tl.int32)
                cb_offs = c_idx[:, None] * 8 + offs_d[None, :]
                w8 = tl.load(
                    cb_ptr + cb_offs, mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                g_acc += tl.sum(w8 * xv[None, :], axis=1)

            acc += g_acc * sc

        tl.store(y_ptr + pid_m * stride_ym + offs_n * stride_yn, acc, mask=mask_n)


def fused_vq8d_1bit_linear(
    x_rot: torch.Tensor,
    q_u8: torch.Tensor,
    scale_bf16: torch.Tensor,
    cb_bf16: torch.Tensor,
    block_n: int = 32,
) -> torch.Tensor:
    """Drop-in 1.00-bit 8D-VQ linear layer (`x_rot [M, K] -> y [M, N] fp32`).

    Uses the fused Triton kernel on CUDA when Triton is available; otherwise
    falls back cleanly to an exact PyTorch reference implementation.
    """
    M, K = x_rot.shape
    N = q_u8.shape[0]
    if K % 256 != 0:
        raise ValueError(f"K must be divisible by 256, got {K}")

    if HAS_TRITON and x_rot.is_cuda:
        y = torch.empty((M, N), dtype=torch.float32, device=x_rot.device)
        grid = (triton.cdiv(N, block_n), M)
        _vq8d_1bit_gemv_kernel[grid](
            x_rot,
            q_u8,
            scale_bf16,
            cb_bf16,
            y,
            M,
            N,
            K,
            x_rot.stride(0),
            x_rot.stride(1),
            q_u8.stride(0),
            q_u8.stride(1),
            scale_bf16.stride(0),
            scale_bf16.stride(1),
            y.stride(0),
            y.stride(1),
            BLOCK_N=block_n,
            num_warps=4,
        )
        return y

    n_groups = K // 256
    w = (cb_bf16[q_u8.long()].reshape(N, n_groups, 256) * scale_bf16.unsqueeze(-1)).reshape(N, K)
    return F.linear(x_rot.float(), w.float())
