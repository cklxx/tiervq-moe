import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from common_config import (
    MODEL_DIR as _CFG_MODEL_DIR,
    WORK_DIR as _CFG_WORK_DIR,
    GSM8K_DIR as _CFG_GSM8K_DIR,
    CKPT_DIR as _CFG_CKPT_DIR,
    EVAL_STEP4_DIR as _CFG_EVAL4,
    EVAL_STEP5_DIR as _CFG_EVAL5,
    EVAL_STEP6_DIR as _CFG_EVAL6,
    CODEBOOKS_PATH as _CFG_CB,
    ROUTING_STATS_PATH as _CFG_RSTATS,
    WIKITEXT_CAL_PATH as _CFG_WIKI_CAL,
    WIKITEXT_VAL_PATH as _CFG_WIKI_VAL,
    MMLU_1000_PATH as _CFG_MMLU,
    GSM8K_TRAIN_PATH as _CFG_GSM_TR,
    GSM8K_VAL_PATH as _CFG_GSM_VAL,
)

import gc
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import load_dsv41_engine, reset_kv_cache, forward_full_logits
import model as dsv_model
from kernel import act_quant as orig_act_quant, fp8_gemm as orig_fp8_gemm, fp4_act_quant as orig_fp4_act_quant
from step4a_baselines_and_lowrank import build_eval_sets, evaluate_model
from step4b_vq_and_tiered import fwht_lastdim
from step5a_local_mse_v1_ablation import (
    load_saved_vq_bank,
    DistilledSharedExpert,
    build_distill_chunks,
    install_distilled_uniform_vq,
)

DEVICE = "cuda:0"
DEV1 = "cuda:1"
OUT_DIR = _CFG_EVAL5
CKPT_DIR = _CFG_CKPT_DIR


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale):
        ctx.save_for_backward(weight, scale)
        x_q, x_s = orig_act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
        return orig_fp8_gemm(x_q, x_s, weight, scale, torch.float8_e8m0fnu, block_size=32)

    @staticmethod
    def backward(ctx, grad_out):
        weight, scale = ctx.saved_tensors
        out_bs = weight.size(0) // scale.size(0)
        in_bs = weight.size(1) // scale.size(1)
        wf = (
            weight.unflatten(0, (-1, out_bs)).unflatten(-1, (-1, in_bs)).float()
            * scale[:, None, :, None].float()
        ).flatten(2, 3).flatten(0, 1).to(grad_out.dtype)
        return grad_out @ wf, None, None


def ste_act_quant_oop(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        q = x.clone()
        orig_act_quant(q, 32, "ue8m0", torch.float8_e8m0fnu, True)
    return x + (q - x).detach()


def ste_fp4_kv_quant_oop(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        q = x.clone()
        orig_fp4_act_quant(q, 16, True, scale_dtype=torch.float8_e4m3fn)
    return x + (q - x).detach()


def diff_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    assert bias is None
    if weight.dtype == torch.float8_e4m3fn:
        if torch.is_grad_enabled() and x.requires_grad:
            return _FP8LinearFn.apply(x, weight, weight.scale)
        x_q, x_s = orig_act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
        return orig_fp8_gemm(x_q, x_s, weight, weight.scale, torch.float8_e8m0fnu, block_size=32)
    return F.linear(x, weight)


def rot_oop(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)


def rot_tail_oop(x: torch.Tensor, rd: int, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    return torch.cat([x[..., :-rd], rot_oop(x[..., -rd:], freqs_cis, inverse)], dim=-1)


def diff_hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    b, s, _ = mixes.size()
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = (m[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]).view(b, s, hc_mult, hc_mult)
    comb = F.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def diff_sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    b, m, h, d = q.shape
    topk = topk_idxs.size(-1)
    valid = topk_idxs >= 0
    safe_idx = topk_idxs.clamp(min=0).long()
    sink = attn_sink.float().view(1, 1, h, 1)
    chunks = []
    chunk_m = 128
    for m0 in range(0, m, chunk_m):
        m1 = min(m0 + chunk_m, m)
        qc = q[:, m0:m1].float()
        ic = safe_idx[:, m0:m1]
        vc = valid[:, m0:m1]
        kv_g = torch.gather(
            kv.unsqueeze(1).expand(b, m1 - m0, -1, d),
            dim=2,
            index=ic.unsqueeze(-1).expand(-1, -1, -1, d),
        ).float()
        scores = torch.einsum("bmhd,bmkd->bmhk", qc, kv_g) * softmax_scale
        scores = scores.masked_fill(~vc.unsqueeze(2), -1e30)
        all_logits = torch.cat([scores, sink.expand(b, m1 - m0, h, 1)], dim=-1)
        probs = F.softmax(all_logits, dim=-1)[..., :-1]
        probs = probs * vc.any(dim=-1, keepdim=True).unsqueeze(2).float()
        oc = torch.einsum("bmhk,bmkd->bmhd", probs, kv_g).to(q.dtype)
        chunks.append(oc)
    return torch.cat(chunks, dim=1)


def diff_attention_forward(self: dsv_model.Attention, x: torch.Tensor, start_pos: int):
    """100% out-of-place differentiable Attention.forward for start_pos=0 training chunks (exact match to model.py!)."""
    assert start_pos == 0
    bsz, seqlen, _ = x.size()
    freqs_cis = self.freqs_cis[:seqlen]
    rd = self.rope_head_dim

    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
    q = rot_tail_oop(q, rd, freqs_cis, False)

    # Window KV (out of place, no cache mutation!)
    kv = self.kv_norm(self.wkv(x))
    kv = rot_tail_oop(kv, rd, freqs_cis, False)
    kv = ste_act_quant_oop(kv)
    topk_idxs = dsv_model.get_window_topk_idxs(self.window_size, bsz, seqlen, 0)

    if self.compress_ratio:
        ratio = self.compress_ratio
        compress_len = seqlen // ratio
        latent = None
        if self.is_kv_source:
            # Compressor out-of-place for start_pos=0
            c = self.compressor
            if ratio == 1:
                latent = c.norm(c.wkv(x))
            else:
                xf = x.float()
                ck, cs = c.wkv(xf), c.wgate(xf)
                cutoff = seqlen - (seqlen % ratio)
                ck = ck[:, :cutoff].unflatten(1, (-1, ratio))
                cs = cs[:, :cutoff].unflatten(1, (-1, ratio))
                latent = c.norm((ck * cs.softmax(dim=2)).sum(dim=2).to(x.dtype))
        # Indexer runs under no_grad (discrete topk indices!)
        with torch.no_grad():
            if self.is_index_source:
                if compress_len == 0:
                    c_idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
                else:
                    if self.indexer.freqs_cis is None:
                        self.indexer.freqs_cis = self.freqs_cis
                    c_idxs = self.indexer(x.detach(), qr.detach(), None if latent is None else latent.detach(), 0, kv.size(1))
                dsv_model.shared_attn.topk_idxs = c_idxs
            else:
                c_idxs = dsv_model.shared_attn.topk_idxs
        if latent is not None:
            c_freqs = self.freqs_cis[: seqlen - seqlen % ratio : ratio]
            c_kv = rot_tail_oop(latent, rd, c_freqs, False)
            c_kv = ste_fp4_kv_quant_oop(c_kv)
            dsv_model.shared_attn.compress_kv = c_kv
        else:
            c_kv = dsv_model.shared_attn.compress_kv[:bsz, :compress_len]
        kv = torch.cat([kv, c_kv], dim=1)
        topk_idxs = torch.cat([topk_idxs, c_idxs], dim=-1)

    o = diff_sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
    o = rot_tail_oop(o, rd, freqs_cis, True)
    o = o.view(bsz, seqlen, self.n_local_groups, -1)
    o = ste_act_quant_oop(o)
    wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
    o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
    return self.wo_b(o.flatten(2))


class DifferentiableMode:
    def __enter__(self):
        self._orig_linear = dsv_model.linear
        self._orig_hc = dsv_model.hc_split_sinkhorn
        self._orig_attn_fwd = dsv_model.Attention.forward
        dsv_model.linear = diff_linear
        dsv_model.hc_split_sinkhorn = diff_hc_split_sinkhorn
        dsv_model.Attention.forward = diff_attention_forward
        return self

    def __exit__(self, *exc):
        dsv_model.linear = self._orig_linear
        dsv_model.hc_split_sinkhorn = self._orig_hc
        dsv_model.Attention.forward = self._orig_attn_fwd


def diff_vq_run_expert(vq_bank, lid: int, eid: int, x_rot: torch.Tensor, w_sub: torch.Tensor, swiglu_limit: float = 10.0) -> torch.Tensor:
    q1, s1, q2, s2, q3, s3 = vq_bank.layers[lid]
    dev = vq_bank.layer_devs[lid]
    cb = vq_bank.cb0 if dev == DEVICE else vq_bank.cb1
    with torch.no_grad():
        with torch.cuda.device(dev):
            i1, i3, i2 = q1[eid], q3[eid], q2[eid]
            if vq_bank.pack_mode == "p12":
                from step4b_vq_and_tiered import unpack_12bit
                i1, i3, i2 = unpack_12bit(i1), unpack_12bit(i3), unpack_12bit(i2)
            def dec(idx, sc):
                out_d, n_v = idx.shape
                in_d = n_v * vq_bank.dim
                return (cb[idx.long()].reshape(out_d, in_d // vq_bank.group_size, vq_bank.group_size) * sc.unsqueeze(-1)).reshape(out_d, in_d)
            W1 = dec(i1, s1[eid])
            W3 = dec(i3, s3[eid])
            W2 = dec(i2, s2[eid])
    xr = x_rot if dev == DEVICE else x_rot.to(dev)
    ws = w_sub if dev == DEVICE else w_sub.to(dev)
    gate = F.linear(xr, W1).float().clamp(max=swiglu_limit)
    up = F.linear(xr, W3).float().clamp(min=-swiglu_limit, max=swiglu_limit)
    h = (F.silu(gate) * up * ws).to(xr.dtype)
    h_rot = fwht_lastdim(h.float(), 256).to(xr.dtype)
    out = F.linear(h_rot, W2).float()
    return out if dev == DEVICE else out.to(DEVICE)


def forward_full_logits_train(model, input_ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        engram_hashes = model.engram_hash(input_ids, 0, None) if model.engram_hash is not None else None
    h = model.embed(input_ids).detach()
    h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
    h.requires_grad_(True)
    pre_mix = dsv_model.make_identity_pre_mix(h, model.hc_mult)

    ckv = torch.empty(0, device=DEVICE)
    ik = torch.empty(0, device=DEVICE)
    tidx = torch.empty(0, dtype=torch.int32, device=DEVICE)
    cands = torch.empty(0, dtype=torch.int32, device=DEVICE)

    for lid, layer in enumerate(model.layers):
        if layer.engram is not None:
            with torch.no_grad():
                eh_l = engram_hashes[:, :, layer.engram.layer_hash_index, :]
            h = layer.engram(h, eh_l, None)

        def make_layer_fn(lyr):
            def fn(x_in, pm_in, ckv_in, ik_in, tidx_in, cands_in):
                dsv_model.shared_attn.compress_kv = None if ckv_in.numel() == 0 else ckv_in
                dsv_model.shared_attn.index_k = None if ik_in.numel() == 0 else ik_in
                dsv_model.shared_attn.topk_idxs = None if tidx_in.numel() == 0 else tidx_in
                dsv_model.shared_attn.candidates = None if cands_in.numel() == 0 else cands_in
                x_out, pm_out = lyr(x_in, 0, pm_in, None)
                sa = dsv_model.shared_attn
                return (
                    x_out,
                    pm_out,
                    torch.empty(0, device=DEVICE) if sa.compress_kv is None else sa.compress_kv,
                    torch.empty(0, device=DEVICE) if sa.index_k is None else sa.index_k,
                    torch.empty(0, dtype=torch.int32, device=DEVICE) if sa.topk_idxs is None else sa.topk_idxs,
                    torch.empty(0, dtype=torch.int32, device=DEVICE) if sa.candidates is None else sa.candidates,
                )
            return fn

        h, pre_mix, ckv, ik, tidx, cands = checkpoint(
            make_layer_fn(layer), h, pre_mix, ckv, ik, tidx, cands, use_reentrant=False
        )

    h = model.layers[-1].hc_pre(h, pre_mix)
    return model.head(model.norm(h), full_logits=True)


def run_e2e_kl_distillation(
    model,
    vq_bank,
    distill_chunks,
    teacher_top_idx,
    teacher_top_lp,
    orig_shared_list,
    orig_norm_w,
    orig_head_w,
    orig_hc_params,
    orig_gate_biases,
    train_shared_rank: int = 0,
    n_epochs: int = 4,
    lr_scalars: float = 4e-3,
    lr_lora: float = 2e-4,
    tag: str = "e2e_1p50b",
):
    t0 = time.time()
    n_chunks = len(distill_chunks)
    n_tr = 20

    for p in model.parameters():
        p.requires_grad_(False)
    model.norm.weight.data.copy_(orig_norm_w)
    model.head.weight.data.copy_(orig_head_w)

    gammas = nn.Parameter(torch.ones((40, 384), dtype=torch.float32, device=DEVICE))
    dist_shared = []
    scalar_params = [gammas, model.norm.weight]
    lora_params = []
    model.norm.weight.requires_grad_(True)

    for lid, layer in enumerate(model.layers):
        layer.hc_ffn_scale.data.copy_(orig_hc_params[lid][0])
        layer.hc_ffn_base.data.copy_(orig_hc_params[lid][1])
        layer.ffn_norm.weight.data.copy_(orig_hc_params[lid][2])
        layer.ffn.gate.bias.data.copy_(orig_gate_biases[lid])

        layer.hc_ffn_scale.requires_grad_(True)
        layer.hc_ffn_base.requires_grad_(True)
        layer.ffn_norm.weight.requires_grad_(True)
        scalar_params.extend([layer.hc_ffn_scale, layer.hc_ffn_base, layer.ffn_norm.weight])

        if train_shared_rank > 0:
            ds = DistilledSharedExpert(orig_shared_list[lid], rank=train_shared_rank, use_bypass=False).to(DEVICE)
            layer.ffn.shared_experts = ds
            dist_shared.append(ds)
            lora_params.extend([p for p in ds.parameters() if p.requires_grad])
        else:
            layer.ffn.shared_experts = orig_shared_list[lid]
            dist_shared.append(orig_shared_list[lid])

        def make_fn(l_id, bk):
            def fn(moe, x2d, weights, indices):
                x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                y = torch.zeros_like(x2d, dtype=torch.float32)
                g_l = gammas[l_id]
                for eid in torch.unique(indices).tolist():
                    idx, top = torch.where(indices == eid)
                    w_scaled = weights[idx, top, None] * g_l[eid]
                    y_e = diff_vq_run_expert(bk, l_id, eid, x_rot[idx], w_scaled, moe.swiglu_limit)
                    y = y.index_add(0, idx, y_e)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, vq_bank)

    n_sc = sum(p.numel() for p in scalar_params)
    n_lo = sum(p.numel() for p in lora_params)
    print(f"  [{tag}] Trainable params: scalars={n_sc:,} | shared_lora={n_lo:,} (0 extra deployment bytes!)", flush=True)

    param_groups = [{"params": scalar_params, "lr": lr_scalars, "weight_decay": 1e-3}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": 5e-2})
    opt = torch.optim.AdamW(param_groups)
    total_steps = n_epochs * (n_tr // 4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr_scalars * 0.1)

    def eval_cal_val_kl():
        kls = []
        with torch.no_grad():
            for ci in range(n_tr, n_chunks):
                reset_kv_cache(model)
                inp = torch.tensor([distill_chunks[ci]], dtype=torch.long, device=DEVICE)
                lg = forward_full_logits(model, inp, start_pos=0)[0, 2:].float()
                ti = teacher_top_idx[ci, 2:].to(DEVICE).long()
                tlp = teacher_top_lp[ci, 2:].to(DEVICE).float()
                tp = tlp.exp(); tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                slp = F.log_softmax(lg, dim=-1).gather(-1, ti)
                kls.append((tp * (tlp - slp)).sum(dim=-1).clamp(min=0.0).mean().item())
        return float(np.mean(kls))

    kl_init = eval_cal_val_kl()
    print(f"  [{tag}] Initial cal-val KL (exact TileLang) = {kl_init:.4f}", flush=True)
    best_kl = kl_init
    best_state = {
        "gammas": gammas.detach().clone(),
        "norm_w": model.norm.weight.detach().clone(),
        "hc": [(l.hc_ffn_scale.detach().clone(), l.hc_ffn_base.detach().clone(), l.ffn_norm.weight.detach().clone()) for l in model.layers],
        "shared": [({k: v.detach().clone() for k, v in ds.state_dict().items()} if train_shared_rank > 0 else None) for ds in dist_shared],
    }

    with DifferentiableMode():
        with torch.no_grad():
            reset_kv_cache(model)
            inp0 = torch.tensor([distill_chunks[n_tr]], dtype=torch.long, device=DEVICE)
            lg_diff = forward_full_logits_train(model, inp0)[0, 2:].float()
            ti = teacher_top_idx[n_tr, 2:].to(DEVICE).long()
            tlp = teacher_top_lp[n_tr, 2:].to(DEVICE).float()
            tp = tlp.exp(); tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            slp = F.log_softmax(lg_diff, dim=-1).gather(-1, ti)
            kl_chk = (tp * (tlp - slp)).sum(dim=-1).clamp(min=0.0).mean().item()
        print(f"  [{tag}] DifferentiableMode exactness check on chunk {n_tr}: KL={kl_chk:.4f}", flush=True)

        opt.zero_grad()
        for ep in range(n_epochs):
            perm = torch.randperm(n_tr).tolist()
            ep_loss = []
            for k, ci in enumerate(perm):
                reset_kv_cache(model)
                inp = torch.tensor([distill_chunks[ci]], dtype=torch.long, device=DEVICE)
                lg = forward_full_logits_train(model, inp)[0, 2:].float()
                ti = teacher_top_idx[ci, 2:].to(DEVICE).long()
                tlp = teacher_top_lp[ci, 2:].to(DEVICE).float()
                tp = tlp.exp(); tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                slp = F.log_softmax(lg, dim=-1).gather(-1, ti)
                kl = (tp * (tlp - slp)).sum(dim=-1).clamp(min=0.0).mean()
                reg = 0.005 * (gammas - 1.0).pow(2).mean()
                loss = (kl + reg) / 4.0
                loss.backward()
                ep_loss.append(kl.item())

                if (k + 1) % 4 == 0:
                    torch.nn.utils.clip_grad_norm_(scalar_params + lora_params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    with torch.no_grad():
                        gammas.clamp_(0.6, 1.5)

            with torch.no_grad():
                val_kl = eval_cal_val_kl()
            print(f"  [{tag}] Epoch {ep+1}/{n_epochs} | train_KL={np.mean(ep_loss):.4f} | val_KL={val_kl:.4f} | gamma={gammas.mean():.3f}+-{gammas.std():.3f} | {time.time()-t0:.1f}s", flush=True)
            if val_kl < best_kl:
                best_kl = val_kl
                best_state = {
                    "gammas": gammas.detach().clone(),
                    "norm_w": model.norm.weight.detach().clone(),
                    "hc": [(l.hc_ffn_scale.detach().clone(), l.hc_ffn_base.detach().clone(), l.ffn_norm.weight.detach().clone()) for l in model.layers],
                    "shared": [({k: v.detach().clone() for k, v in ds.state_dict().items()} if train_shared_rank > 0 else None) for ds in dist_shared],
                }

    with torch.no_grad():
        gammas.copy_(best_state["gammas"])
        model.norm.weight.copy_(best_state["norm_w"])
        for lid, layer in enumerate(model.layers):
            layer.hc_ffn_scale.copy_(best_state["hc"][lid][0])
            layer.hc_ffn_base.copy_(best_state["hc"][lid][1])
            layer.ffn_norm.weight.copy_(best_state["hc"][lid][2])
            if train_shared_rank > 0:
                dist_shared[lid].load_state_dict(best_state["shared"][lid])
                dist_shared[lid].merge_lora_()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"  [{tag}] Best cal-val KL: {kl_init:.4f} -> {best_kl:.4f} ({100*(kl_init-best_kl)/kl_init:+.1f}%)", flush=True)
    return gammas.detach(), dist_shared, best_state


def main():
    tcache = torch.load(_os.path.join(_CFG_EVAL4, "teacher_cache.pt"), map_location="cpu")
    td = torch.load(os.path.join(OUT_DIR, "teacher_distill_targets.pt"), map_location="cpu")
    t_top_idx, t_top_lp = td["top_idx"], td["top_lp"]
    del td; gc.collect()

    model, tok, args = load_dsv41_engine(
        max_batch_size=16, max_seq_len=1024,
        gpu0_experts_per_layer=0, gpu1_experts_per_layer=0,
        use_engram=True, dev0=DEVICE, dev1=None,
    )
    ppl_chunks, mmlu_items, abcd_sp, abcd_no = build_eval_sets(tok)
    distill_chunks = build_distill_chunks(tok, n_chunks=24, chunk_len=512)

    orig_shared_list = [layer.ffn.shared_experts for layer in model.layers]
    orig_norm_w = model.norm.weight.data.clone()
    orig_head_w = model.head.weight.data.clone()
    orig_hc = [(l.hc_ffn_scale.data.clone(), l.hc_ffn_base.data.clone(), l.ffn_norm.weight.data.clone()) for l in model.layers]
    orig_gb = [l.ffn.gate.bias.data.clone() for l in model.layers]

    results = []
    def record(res):
        results.append(res)
        with open(os.path.join(OUT_DIR, "step5_v3_e2e_kl_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ==================== EXP 5.3A & 5.3B: TRUE E2E LOGIT-KL ON 1.50-BIT 8D-VQ (116 GB, ZERO SSD!) ====================
    vq15 = load_saved_vq_bank(os.path.join(CKPT_DIR, "vq8d_1p50b_rms.pt"), g0_layers=16)

    print("\n=== [5.3A] E2E KL Self-Distill: VQ8D_1.50b Scalars-Only (220K params, 0 extra bytes!) ===", flush=True)
    g15a, ds15a, st15a = run_e2e_kl_distillation(
        model, vq15, distill_chunks, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w, orig_hc, orig_gb,
        train_shared_rank=0, n_epochs=4, lr_scalars=5e-3, tag="E2E_KL_1.50b_Scalars",
    )
    install_distilled_uniform_vq(model, vq15, g15a, orig_shared_list, model.norm.weight.data, orig_head_w)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.3A_E2E_KL_VQ8D_1.50b_Scalars (116GB)")[0])

    print("\n=== [5.3B] E2E KL Self-Distill: VQ8D_1.50b Scalars + SharedLoRA-r16 (0 extra bytes after merge!) ===", flush=True)
    g15b, ds15b, st15b = run_e2e_kl_distillation(
        model, vq15, distill_chunks, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w, orig_hc, orig_gb,
        train_shared_rank=16, n_epochs=4, lr_scalars=4e-3, lr_lora=2e-4, tag="E2E_KL_1.50b_SharedR16",
    )
    torch.save({
        "gammas": g15b.cpu(), "norm_w": model.norm.weight.detach().cpu(),
        "hc": [(l.hc_ffn_scale.detach().cpu(), l.hc_ffn_base.detach().cpu(), l.ffn_norm.weight.detach().cpu()) for l in model.layers],
        "shared_sd": [m.state_dict() for m in ds15b],
    }, os.path.join(CKPT_DIR, "e2e_kl_1p50b_best.pt"))
    install_distilled_uniform_vq(model, vq15, g15b, ds15b, model.norm.weight.data, orig_head_w)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.3B_E2E_KL_VQ8D_1.50b_SharedR16 (116GB)")[0])

    for lid, layer in enumerate(model.layers):
        layer.ffn.custom_forward = None
        layer.ffn.shared_experts = orig_shared_list[lid]
        layer.hc_ffn_scale.data.copy_(orig_hc[lid][0])
        layer.hc_ffn_base.data.copy_(orig_hc[lid][1])
        layer.ffn_norm.weight.data.copy_(orig_hc[lid][2])
    model.norm.weight.data.copy_(orig_norm_w)
    del vq15, ds15b; gc.collect(); torch.cuda.empty_cache()

    # ==================== EXP 5.3C: TRUE E2E LOGIT-KL ON 1.00-BIT 8D-VQ (82 GB ZERO SSD!) ====================
    vq10 = load_saved_vq_bank(os.path.join(CKPT_DIR, "vq8d_1p00b.pt"), g0_layers=0)
    print("\n=== [5.3C] E2E KL Self-Distill: VQ8D_1.00b Scalars + SharedLoRA-r16 (82 GB ZERO SSD!) ===", flush=True)
    g10, ds10, st10 = run_e2e_kl_distillation(
        model, vq10, distill_chunks, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w, orig_hc, orig_gb,
        train_shared_rank=16, n_epochs=4, lr_scalars=5e-3, lr_lora=2e-4, tag="E2E_KL_1.00b_SharedR16",
    )
    install_distilled_uniform_vq(model, vq10, g10, ds10, model.norm.weight.data, orig_head_w)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.3C_E2E_KL_VQ8D_1.00b_SharedR16 (82GB)")[0])

    print("\n=== STEP 5 V3 TRUE E2E KL SELF-DISTILLATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
