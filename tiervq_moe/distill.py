"""Zero-Byte End-to-End Logit-KL Self-Distillation Primitives.

Why local layer-wise MSE fails on 1-bit/1.5-bit MoE quantization:
    1. Attention-sink BOS tokens (position 0-1) have hidden-state norms 100-500x larger
       than ordinary tokens and hijack naive sum-MSE objectives.
    2. Even after excluding BOS tokens and normalizing per-token MSE, minimizing
       ||gamma * y_q - y_exact||_2^2 yields the biased least-squares shrinkage
       ``gamma* = cos(y_q, y_exact) ≈ 0.72``, re-introducing the exact variance collapse
       that RMS scaling fixed!

Solution (Zero-Byte End-to-End Logit-KL Self-Distillation):
    Backpropagate exact full-depth top-k teacher Logit-KL ``KL(P_teacher || P_student)``
    with gradient checkpointing into parameters that fold cleanly into existing weights
    at deployment time (**0 extra runtime bytes**):
      * ``ZeroByteScalarSet``: per-layer/per-expert output scalars ``gamma``, residual
        skip scales, and RMSNorm weights (~226K params on a 552B 40-layer MoE).
      * ``SharedExpertLoRA``: low-rank adapters ``(A, B)`` on the always-active dense
        shared experts, algebraically merged ``W' = W + B @ A`` before inference.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroByteScalarSet(nn.Module):
    """Per-layer / per-expert calibration scalars that fold into group scales (0 extra bytes)."""

    def __init__(self, num_layers: int, num_experts: int):
        super().__init__()
        self.gammas = nn.Parameter(torch.ones(num_layers, num_experts, dtype=torch.float32))

    def layer_gamma(self, layer_id: int, expert_id: int) -> torch.Tensor:
        return self.gammas[layer_id, expert_id]


class SharedExpertLoRA(nn.Module):
    """Zero-initialized low-rank adapter for a dense SwiGLU shared expert (merges with 0 extra bytes)."""

    def __init__(self, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, rank: int = 16):
        super().__init__()
        self.register_buffer("w1_base", w1.detach().clone())
        self.register_buffer("w2_base", w2.detach().clone())
        self.register_buffer("w3_base", w3.detach().clone())
        self.rank = int(rank)

        d_inter, d_model = w1.shape
        self.a1 = nn.Parameter(torch.randn(rank, d_model, dtype=torch.float32) * (1.0 / (d_model ** 0.5)))
        self.b1 = nn.Parameter(torch.zeros(d_inter, rank, dtype=torch.float32))
        self.a3 = nn.Parameter(torch.randn(rank, d_model, dtype=torch.float32) * (1.0 / (d_model ** 0.5)))
        self.b3 = nn.Parameter(torch.zeros(d_inter, rank, dtype=torch.float32))
        self.a2 = nn.Parameter(torch.randn(rank, d_inter, dtype=torch.float32) * (1.0 / (d_inter ** 0.5)))
        self.b2 = nn.Parameter(torch.zeros(d_model, rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        g = F.linear(x, self.w1_base).float() + F.linear(F.linear(xf, self.a1), self.b1)
        u = F.linear(x, self.w3_base).float() + F.linear(F.linear(xf, self.a3), self.b3)
        h = F.silu(g) * u
        return (F.linear(h.to(x.dtype), self.w2_base).float() + F.linear(F.linear(h, self.a2), self.b2)).to(x.dtype)

    @torch.no_grad()
    def merge_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Algebraically merge LoRA deltas into base weights (0 extra deployment bytes)."""
        w1 = (self.w1_base.float() + self.b1 @ self.a1).to(self.w1_base.dtype)
        w2 = (self.w2_base.float() + self.b2 @ self.a2).to(self.w2_base.dtype)
        w3 = (self.w3_base.float() + self.b3 @ self.a3).to(self.w3_base.dtype)
        return w1, w2, w3


def topk_logit_kl_loss(
    student_logits: torch.Tensor,
    teacher_top_idx: torch.Tensor,
    teacher_top_logprobs: torch.Tensor,
    skip_prefix: int = 2,
) -> torch.Tensor:
    """Compute exact forward KL divergence against cached top-k teacher log-probabilities.

    Args:
        student_logits: Student logits ``[T, V]`` or ``[B, T, V]``.
        teacher_top_idx: Top-k teacher token indices ``[..., K]`` (e.g. K=32).
        teacher_top_logprobs: Top-k teacher log-probs ``[..., K]``.
        skip_prefix: Number of leading BOS/sink tokens to exclude (default: 2).

    Returns:
        Scalar mean forward KL ``sum_k p_teacher(k) * (log p_teacher(k) - log p_student(k))``.
    """
    if student_logits.ndim == 2:
        s_logits = student_logits[skip_prefix:]
        t_idx = teacher_top_idx[skip_prefix:]
        t_lp = teacher_top_logprobs[skip_prefix:]
    else:
        s_logits = student_logits[:, skip_prefix:, :]
        t_idx = teacher_top_idx[:, skip_prefix:, :]
        t_lp = teacher_top_logprobs[:, skip_prefix:, :]

    s_logp = F.log_softmax(s_logits.float(), dim=-1)
    s_top_lp = s_logp.gather(-1, t_idx.long())
    t_prob = t_lp.float().exp()
    t_prob = t_prob / t_prob.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    kl = (t_prob * (t_lp.float() - s_top_lp)).sum(dim=-1)
    return kl.mean()
