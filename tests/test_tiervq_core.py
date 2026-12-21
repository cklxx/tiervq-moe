"""Unit tests for the TierVQ-MoE core library."""

import torch
import torch.nn.functional as F

from tiervq_moe import (
    CODEBOOK_PRESETS,
    ColdVQExpertBank,
    LazyLRUCache,
    QuantizedExpertVQ,
    SharedExpertLoRA,
    TieredMoELayer,
    ZeroByteScalarSet,
    decode_matrix_vq,
    encode_matrix_vq,
    estimate_memory_footprint_gb,
    fwht_2d,
    fwht_lastdim,
    pack_indices,
    topk_logit_kl_loss,
    train_gaussian_vq,
    unpack_indices,
)
from tiervq_moe.quantizer import swiglu_vq_forward


def test_fwht_orthonormality_and_self_inverse():
    torch.manual_seed(0)
    x = torch.randn(7, 512)
    y = fwht_lastdim(x, block_size=256)
    z = fwht_lastdim(y, block_size=256)
    assert torch.allclose(x, z, atol=1e-5)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)

    w = torch.randn(256, 512)
    w_rot = fwht_lastdim(w, block_size=256)
    # Input-side Hadamard preserves exact inner product: x @ W^T == (x H^T) @ (W H^T)^T
    assert torch.allclose(F.linear(x, w), F.linear(y, w_rot), atol=1e-4)

    w2d = fwht_2d(w, block_size=256)
    assert torch.allclose(w, fwht_2d(w2d, block_size=256), atol=1e-4)


def test_bit_packing_roundtrip_all_modes():
    torch.manual_seed(1)
    cases = [
        ("u8", (16, 32), 256),
        ("p6", (16, 32), 64),
        ("p10", (16, 32), 1024),
        ("p12", (16, 32), 4096),
    ]
    for mode, shape, max_val in cases:
        idx = torch.randint(0, max_val, shape, dtype=torch.long)
        packed = pack_indices(idx, mode)
        assert packed.dtype == torch.uint8
        unpacked = unpack_indices(packed, mode)
        assert torch.equal(idx, unpacked), f"Roundtrip failed for mode={mode}"


def test_rms_scaling_eliminates_swiglu_cubic_shrinkage():
    """Verify beta=1.0 preserves SwiGLU output energy compared to LS beta=0.0."""
    torch.manual_seed(2)
    cb = train_gaussian_vq(dim=8, n_codes=256, n_samples=16_000, iters=15, seed=0, device="cpu")
    d_model, d_inter = 512, 256
    w1 = torch.randn(d_inter, d_model) / (d_model ** 0.5)
    w3 = torch.randn(d_inter, d_model) / (d_model ** 0.5)
    w2 = torch.randn(d_model, d_inter) / (d_inter ** 0.5)
    x = torch.randn(32, d_model)
    y_ref = F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w3), w2)
    x_rot = fwht_lastdim(x, block_size=256)

    exp_ls = QuantizedExpertVQ(
        w1=encode_matrix_vq(w1, cb, group_size=256, pack_mode="u8", beta=0.0),
        w2=encode_matrix_vq(w2, cb, group_size=256, pack_mode="u8", beta=0.0),
        w3=encode_matrix_vq(w3, cb, group_size=256, pack_mode="u8", beta=0.0),
    )
    exp_rms = QuantizedExpertVQ(
        w1=encode_matrix_vq(w1, cb, group_size=256, pack_mode="u8", beta=1.0),
        w2=encode_matrix_vq(w2, cb, group_size=256, pack_mode="u8", beta=1.0),
        w3=encode_matrix_vq(w3, cb, group_size=256, pack_mode="u8", beta=1.0),
    )

    # Identical byte footprint!
    assert exp_ls.nbytes == exp_rms.nbytes

    y_ls = swiglu_vq_forward(x_rot, exp_ls, cb)
    y_rms = swiglu_vq_forward(x_rot, exp_rms, cb)

    ratio_ls = (y_ls.norm() / y_ref.norm()).item()
    ratio_rms = (y_rms.norm() / y_ref.norm()).item()
    assert ratio_ls < 0.70, f"Expected LS shrinkage < 0.70, got {ratio_ls}"
    assert 0.85 <= ratio_rms <= 1.15, f"Expected RMS norm ratio near 1.0, got {ratio_rms}"


def test_tiered_moe_zero_skip_and_lazy_lru_promotion():
    torch.manual_seed(3)
    cb = train_gaussian_vq(dim=8, n_codes=256, n_samples=8_000, iters=10, seed=0, device="cpu")
    n_experts, d_model, d_inter = 8, 256, 256
    w1s = [torch.randn(d_inter, d_model) * 0.05 for _ in range(n_experts)]
    w2s = [torch.randn(d_model, d_inter) * 0.05 for _ in range(n_experts)]
    w3s = [torch.randn(d_inter, d_model) * 0.05 for _ in range(n_experts)]

    cold_bank = ColdVQExpertBank.from_dense_experts(w1s, w2s, w3s, cb, group_size=256, pack_mode="u8", beta=1.0)

    def hot_fn(eid: int, x_sub: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x_sub, w1s[eid])) * F.linear(x_sub, w3s[eid]), w2s[eid])

    promoted_events = []
    cache = LazyLRUCache(
        capacity=2,
        initial_order=[0, 1],
        promote_every=2,
        on_promote=lambda ev, pr: promoted_events.append((ev, pr)),
    )
    layer = TieredMoELayer(hot_expert_fn=hot_fn, cold_bank=cold_bank, lru_cache=cache)

    x = torch.randn(4, d_model)
    # Token 0 hits hot {0,1}; tokens 1 & 2 hit cold expert 5 twice -> triggers promotion!
    indices = torch.tensor([[0, 1], [0, 5], [1, 5], [5, 7]], dtype=torch.long)
    weights = torch.full((4, 2), 0.5)
    out = layer(x, weights, indices)

    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert cache.stats.total == 8
    # First two accesses of expert 5 were cold (triggering promotion after 2nd), 3rd access on tok 3 is HOT!
    assert promoted_events == [(0, 5)] or promoted_events == [(1, 5)]
    assert 5 in cache
    assert cache.stats.hot_hits >= 5


def test_zero_byte_distill_merge_exactness_and_kl_loss():
    torch.manual_seed(4)
    w1 = torch.randn(128, 256) * 0.05
    w2 = torch.randn(256, 128) * 0.05
    w3 = torch.randn(128, 256) * 0.05
    lora = SharedExpertLoRA(w1, w2, w3, rank=8)
    with torch.no_grad():
        lora.b1.normal_(0, 0.01)
        lora.b2.normal_(0, 0.01)
        lora.b3.normal_(0, 0.01)

    x = torch.randn(8, 256)
    y_before = lora(x)
    mw1, mw2, mw3 = lora.merge_weights()
    y_merged = F.linear(F.silu(F.linear(x, mw1)) * F.linear(x, mw3), mw2)
    assert torch.allclose(y_before, y_merged, atol=1e-4)

    scalars = ZeroByteScalarSet(num_layers=4, num_experts=16)
    assert scalars.layer_gamma(2, 7).item() == 1.0

    logits = torch.randn(10, 64, requires_grad=True)
    t_lp, t_idx = F.log_softmax(logits.detach() + 0.1, dim=-1).topk(8, dim=-1)
    loss = topk_logit_kl_loss(logits, t_idx, t_lp, skip_prefix=2)
    loss.backward()
    assert loss.item() >= 0.0
    assert logits.grad is not None and logits.grad[:2].abs().sum().item() == 0.0


def test_memory_plan_matches_552b_budget():
    plan_48 = estimate_memory_footprint_gb(hot_k=48, cold_bpw=1.00, cold_covers_all_experts=False)
    plan_48_all = estimate_memory_footprint_gb(hot_k=48, cold_bpw=1.00, cold_covers_all_experts=True)
    plan_64 = estimate_memory_footprint_gb(hot_k=64, cold_bpw=1.00, cold_covers_all_experts=False)
    assert 101.0 <= plan_48["total_model_gib"] <= 103.0
    assert 109.0 <= plan_48_all["total_model_gib"] <= 112.0
    assert 109.0 <= plan_64["total_model_gib"] <= 112.0
    assert plan_48["headroom_on_128gib"] >= 25.0
    assert plan_48_all["headroom_on_128gib"] >= 17.0


def test_fused_vq8d_1bit_linear_matches_reference():
    from tiervq_moe.triton_vq import fused_vq8d_1bit_linear

    torch.manual_seed(5)
    M, K, N = 4, 512, 64
    cb = torch.randn(256, 8, dtype=torch.bfloat16)
    q_u8 = torch.randint(0, 256, (N, K // 8), dtype=torch.uint8)
    s_bf16 = torch.rand(N, K // 256, dtype=torch.bfloat16) + 0.1
    x = torch.randn(M, K, dtype=torch.bfloat16)

    y_fused = fused_vq8d_1bit_linear(x, q_u8, s_bf16, cb)
    w_ref = (cb[q_u8.long()].reshape(N, K // 256, 256) * s_bf16.unsqueeze(-1)).reshape(N, K)
    y_ref = F.linear(x.float(), w_ref.float())
    assert torch.allclose(y_fused, y_ref, atol=1e-3, rtol=1e-3)


def test_coalesced_u32_packing_and_splitk_fallback():
    from tiervq_moe.triton_vq import (
        fused_vq8d_1bit_splitk_linear,
        pack_coalesced_u32,
        triton_fwht256,
    )

    torch.manual_seed(6)
    M, K, N = 3, 512, 64
    cb = torch.randn(256, 8, dtype=torch.float32)
    q_u8 = torch.randint(0, 256, (N, K // 8), dtype=torch.uint8)
    s_bf16 = torch.rand(N, K // 256, dtype=torch.bfloat16) + 0.1
    x = torch.randn(M, K, dtype=torch.bfloat16)

    x_rot = triton_fwht256(x)
    assert torch.allclose(x_rot.float(), fwht_lastdim(x.float(), 256), atol=1e-2)

    q_u32, s_t = pack_coalesced_u32(q_u8, s_bf16)
    assert q_u32.shape == (K // 32, N) and q_u32.dtype == torch.int32
    assert s_t.shape == (K // 256, N)

    y_sk = fused_vq8d_1bit_splitk_linear(
        x_rot, q_u8.transpose(0, 1).contiguous(), s_t, cb, block_n=64, split_k=2
    )
    w_ref = (cb[q_u8.long()].reshape(N, K // 256, 256) * s_bf16.float().unsqueeze(-1)).reshape(N, K)
    y_ref = F.linear(x_rot.float(), w_ref.float())
    assert torch.allclose(y_sk, y_ref, atol=1e-3, rtol=1e-3)
