"""Fused Triton & C++ SC-LUT-VQ 1.00-bit 8D-VQ kernels with pure-PyTorch fallback.

Includes:
  - `fused_vq8d_1bit_linear`: Drop-in 1.00-bit 8D-VQ linear layer (v1 Triton / PyTorch).
  - `triton_fwht256`: Fused in-register 8-stage butterfly FWHT-256 (12.6x vs PyTorch).
  - `fused_vq8d_1bit_splitk_linear`: Coalesced transposed [K//8, N] Split-K Triton kernel.
  - `pack_coalesced_u32`: Repacks [E, N, K//8] uint8 + [E, N, K//256] bf16 into
    128-byte coalesced [E, K//32, N] uint32 + [E, K//256, N] bf16 for the bare-metal
    C++20 / CUDA / AMD HIP `libtiervq_backend` SC-LUT-VQ library (cpp/).
"""

from typing import Tuple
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


def pack_coalesced_u32(
    q_u8: torch.Tensor, scale_bf16: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Repack [..., N, K//8] uint8 + [..., N, K//256] bf16 -> coalesced [..., K//32, N] int32 + [..., K//256, N] bf16.

    Matches the exact 128-byte warp-coalesced layout expected by `libtiervq_backend`
    (CUDA SM90 & AMD RDNA 3.5 HIP SC-LUT-VQ kernels in `cpp/`).
    """
    if q_u8.ndim == 2:
        q_u8 = q_u8.unsqueeze(0)
        scale_bf16 = scale_bf16.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    E, N, G = q_u8.shape
    if G % 4 != 0:
        raise ValueError(f"G = K//8 must be divisible by 4, got {G}")
    q_u32 = (
        q_u8.contiguous()
        .view(E, N, G // 4, 4)
        .view(torch.int32)
        .squeeze(-1)
        .transpose(1, 2)
        .contiguous()
    )
    s_t = scale_bf16.transpose(1, 2).contiguous().to(torch.bfloat16)
    if squeeze:
        return q_u32.squeeze(0), s_t.squeeze(0)
    return q_u32, s_t


if HAS_TRITON:

    @triton.jit
    def _fwht256_kernel(x_ptr, y_ptr, n_blocks):
        pid = tl.program_id(0)
        if pid >= n_blocks:
            return
        offs = pid * 256 + tl.arange(0, 256)
        v = tl.load(x_ptr + offs).to(tl.float32)
        # 8-stage in-register butterfly FWHT-256 (0 HBM intermediate traffic)
        v = tl.reshape(v, (128, 2))
        a, b = tl.split(v)
        v = tl.reshape(tl.join(a + b, a - b), (64, 2, 2))
        v = tl.permute(v, (0, 2, 1))
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (32, 2, 4))
        v = tl.permute(v, (0, 2, 1))
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (16, 2, 8))
        v = tl.permute(v, (0, 2, 1))
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (8, 2, 16))
        v = tl.permute(v, (0, 2, 1))
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (4, 2, 32))
        v = tl.permute(v, (0, 2, 1))
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (2, 2, 64))
        v = tl.permute(v, (0, 2, 1))
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (2, 128))
        v = tl.permute(v, (1, 0))
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (1, 0)), (256,))
        tl.store(y_ptr + offs, v * 0.0625)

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

    @triton.jit
    def _vq8d_1bit_splitk_coalesced_kernel(
        x_ptr,
        idx_t_ptr,      # [K//8, N] uint8 (N contiguous!)
        scale_t_ptr,    # [K//256, N] bf16 (N contiguous!)
        cb_ptr,         # [256, 8] float32
        y_ptr,          # [M, N] fp32 (zeroed before launch when SPLIT_K > 1)
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_ym,
        stride_yn,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups = K // 256
        g_per_sk = (n_groups + SPLIT_K - 1) // SPLIT_K
        g_start = pid_k * g_per_sk
        g_end = tl.minimum(g_start + g_per_sk, n_groups)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_d = tl.arange(0, 8)

        for g in range(g_start, g_end):
            sc = tl.load(scale_t_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            g_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            base_byte = g * 32
            base_k = g * 256
            for v in range(0, 32):
                xv = tl.load(
                    x_ptr + pid_m * stride_xm + (base_k + v * 8 + offs_d) * stride_xk
                ).to(tl.float32)
                c_idx = tl.load(
                    idx_t_ptr + (base_byte + v) * N + offs_n, mask=mask_n, other=0
                ).to(tl.int32)
                w8 = tl.load(cb_ptr + c_idx[:, None] * 8 + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                g_acc += tl.sum(w8 * xv[None, :], axis=1)
            acc += g_acc * sc

        out_ptrs = y_ptr + pid_m * stride_ym + offs_n * stride_yn
        if SPLIT_K == 1:
            tl.store(out_ptrs, acc, mask=mask_n)
        else:
            tl.atomic_add(out_ptrs, acc, mask=mask_n)


def triton_fwht256(x: torch.Tensor) -> torch.Tensor:
    """Fused in-register FWHT-256 along last dimension (Triton on CUDA, exact fallback on CPU)."""
    if x.shape[-1] % 256 != 0:
        raise ValueError(f"Last dim must be divisible by 256, got {x.shape[-1]}")
    if HAS_TRITON and x.is_cuda:
        y = torch.empty_like(x, dtype=torch.float32)
        n_blocks = x.numel() // 256
        _fwht256_kernel[(n_blocks,)](x.contiguous(), y, n_blocks, num_warps=4)
        return y.to(x.dtype)
    from .hadamard import fwht_lastdim

    return fwht_lastdim(x, block_size=256)


def fused_vq8d_1bit_linear(
    x_rot: torch.Tensor,
    q_u8: torch.Tensor,
    scale_bf16: torch.Tensor,
    cb_bf16: torch.Tensor,
    block_n: int = 32,
) -> torch.Tensor:
    """Drop-in 1.00-bit 8D-VQ linear layer (`x_rot [M, K] -> y [M, N] fp32`)."""
    M, K = x_rot.shape
    N = q_u8.shape[0]
    if K % 256 != 0:
        raise ValueError(f"K must be divisible by 256, got {K}")

    if HAS_TRITON and x_rot.is_cuda:
        y = torch.empty((M, N), dtype=torch.float32, device=x_rot.device)
        grid = (triton.cdiv(N, block_n), M)
        _vq8d_1bit_gemv_kernel[grid](
            x_rot, q_u8, scale_bf16, cb_bf16, y,
            M, N, K,
            x_rot.stride(0), x_rot.stride(1),
            q_u8.stride(0), q_u8.stride(1),
            scale_bf16.stride(0), scale_bf16.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_N=block_n, num_warps=4,
        )
        return y

    n_groups = K // 256
    w = (cb_bf16[q_u8.long()].reshape(N, n_groups, 256) * scale_bf16.unsqueeze(-1)).reshape(N, K)
    return F.linear(x_rot.float(), w.float())


def fused_vq8d_1bit_splitk_linear(
    x_rot: torch.Tensor,
    q_u8_t: torch.Tensor,
    scale_bf16_t: torch.Tensor,
    cb_f32: torch.Tensor,
    block_n: int = 128,
    split_k: int = 10,
) -> torch.Tensor:
    """Coalesced Split-K 1.00-bit 8D-VQ linear layer (`q_u8_t: [K//8, N]`, `scale_bf16_t: [K//256, N]`)."""
    M, K = x_rot.shape
    N = q_u8_t.shape[1]
    if K % 256 != 0:
        raise ValueError(f"K must be divisible by 256, got {K}")

    if HAS_TRITON and x_rot.is_cuda:
        y = torch.zeros((M, N), dtype=torch.float32, device=x_rot.device)
        grid = (triton.cdiv(N, block_n), split_k, M)
        _vq8d_1bit_splitk_coalesced_kernel[grid](
            x_rot, q_u8_t.contiguous(), scale_bf16_t.contiguous(), cb_f32.contiguous(), y,
            M, N, K,
            x_rot.stride(0), x_rot.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_N=block_n, SPLIT_K=split_k, num_warps=4,
        )
        return y

    return fused_vq8d_1bit_linear(
        x_rot, q_u8_t.transpose(0, 1).contiguous(), scale_bf16_t.transpose(0, 1).contiguous(), cb_f32
    )
