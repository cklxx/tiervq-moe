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

import copy
import gc
import json
import math
import os
import sys
import time
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import (
    load_dsv41_engine,
    reset_kv_cache,
    forward_full_logits,
)
import model as dsv_model
from step4a_baselines_and_lowrank import build_eval_sets, evaluate_model
from step4b_vq_and_tiered import fwht_lastdim
from step4b_part2_1p25_to_2p00 import FastVQBank

DEVICE = "cuda:0"
DEV1 = "cuda:1"
OUT_DIR = _CFG_EVAL5
CKPT_DIR = _CFG_CKPT_DIR
os.makedirs(OUT_DIR, exist_ok=True)


def load_saved_vq_bank(ckpt_path: str, g0_layers: int = 18) -> FastVQBank:
    t0 = time.time()
    d = torch.load(ckpt_path, map_location="cpu")
    bk = FastVQBank(
        name=os.path.basename(ckpt_path),
        cb_key=d["cb_key"],
        pack_mode=d["pack_mode"],
        group_size=d["group_size"],
        g0_layers=g0_layers,
    )
    for lid in range(40):
        dev = DEVICE if lid < g0_layers else DEV1
        bk.layer_devs[lid] = dev
        tup = d["layers"][lid]
        if len(tup) == 9:
            q1, s1_ls, s1_rm, q2, s2_ls, s2_rm, q3, s3_ls, s3_rm = tup
            bk.layers[lid] = (q1.to(dev), s1_rm.to(dev), q2.to(dev), s2_rm.to(dev), q3.to(dev), s3_rm.to(dev))
        else:
            bk.layers[lid] = tuple(t.to(dev) for t in tup)
    print(f"Loaded {ckpt_path} in {time.time()-t0:.1f}s | VRAM0={torch.cuda.memory_allocated(DEVICE)/1e9:.1f}G VRAM1={torch.cuda.memory_allocated(DEV1)/1e9:.1f}G", flush=True)
    return bk


def dequant_fp8_linear(lin: dsv_model.Linear) -> torch.Tensor:
    w = lin.weight.data
    if lin.scale is None or w.dtype == torch.bfloat16:
        return w.clone().bfloat16()
    s = lin.scale.data
    out_bs = w.size(0) // s.size(0)
    in_bs = w.size(1) // s.size(1)
    wf = w.unflatten(0, (-1, out_bs)).unflatten(-1, (-1, in_bs)).float() * s[:, None, :, None].float()
    return wf.flatten(2, 3).flatten(0, 1).bfloat16()


class DistilledSharedExpert(nn.Module):
    """BF16 shared_experts + trainable LoRA (merges into W1/W2/W3) + tiny linear bypass (optional)."""

    def __init__(self, orig_shared: dsv_model.Expert, rank: int = 64, use_bypass: bool = True):
        super().__init__()
        self.swiglu_limit = orig_shared.swiglu_limit
        self.register_buffer("W1", dequant_fp8_linear(orig_shared.w1))
        self.register_buffer("W2", dequant_fp8_linear(orig_shared.w2))
        self.register_buffer("W3", dequant_fp8_linear(orig_shared.w3))
        self.rank = rank
        self.use_bypass = use_bypass
        if rank > 0:
            self.A1 = nn.Parameter(torch.randn(rank, 5120, device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(5120)))
            self.B1 = nn.Parameter(torch.zeros(2304, rank, device=DEVICE, dtype=torch.float32))
            self.A3 = nn.Parameter(torch.randn(rank, 5120, device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(5120)))
            self.B3 = nn.Parameter(torch.zeros(2304, rank, device=DEVICE, dtype=torch.float32))
            self.A2 = nn.Parameter(torch.randn(rank, 2304, device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(2304)))
            self.B2 = nn.Parameter(torch.zeros(5120, rank, device=DEVICE, dtype=torch.float32))
        if use_bypass:
            self.byp_A = nn.Parameter(torch.randn(rank, 5120, device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(5120)))
            self.byp_B = nn.Parameter(torch.zeros(5120, rank, device=DEVICE, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        g = F.linear(xf, self.W1.float())
        u = F.linear(xf, self.W3.float())
        if self.rank > 0:
            g = g + F.linear(F.linear(xf, self.A1), self.B1)
            u = u + F.linear(F.linear(xf, self.A3), self.B3)
        if self.swiglu_limit > 0:
            g = g.clamp(max=self.swiglu_limit)
            u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        h = F.silu(g) * u
        y = F.linear(h, self.W2.float())
        if self.rank > 0:
            y = y + F.linear(F.linear(h, self.A2), self.B2)
        if self.use_bypass:
            y = y + F.linear(F.linear(xf, self.byp_A), self.byp_B)
        return y.to(x.dtype)

    @torch.no_grad()
    def merge_lora_(self):
        if self.rank > 0:
            self.W1.copy_((self.W1.float() + self.B1 @ self.A1).bfloat16())
            self.W2.copy_((self.W2.float() + self.B2 @ self.A2).bfloat16())
            self.W3.copy_((self.W3.float() + self.B3 @ self.A3).bfloat16())
            self.B1.zero_(); self.B2.zero_(); self.B3.zero_()
            self.rank = 0


def build_distill_chunks(tok, n_chunks=24, chunk_len=512):
    """Strictly TRAIN-ONLY distillation tokens (WikiText train + GSM8K train). ZERO overlap with eval!"""
    wiki_tr = [json.loads(l)["text"] for l in open(_CFG_WIKI_CAL)]
    gsm_tr = [json.loads(l)["prompt"][0]["content"] for l in open(_CFG_GSM_TR)]
    texts = []
    for i in range(max(len(wiki_tr), len(gsm_tr))):
        if i < len(wiki_tr): texts.append(wiki_tr[i])
        if i < len(gsm_tr): texts.append(gsm_tr[i])
    buf, chunks = [], []
    for t in texts:
        buf.extend(tok.encode(t, add_special_tokens=False))
        while len(buf) >= chunk_len:
            chunks.append([tok.bos_token_id or 0] + buf[: chunk_len - 1])
            buf = buf[chunk_len - 1 :]
            if len(chunks) >= n_chunks:
                return chunks
    return chunks


@torch.no_grad()
def capture_teacher_targets(model, distill_chunks, batch_size=4):
    t0 = time.time()
    n_tok = len(distill_chunks) * len(distill_chunks[0])
    teacher_moe_out = [torch.empty((n_tok, 5120), dtype=torch.bfloat16, device="cpu") for _ in range(40)]
    teacher_top_idx = []
    teacher_top_lp = []

    cursor = {"pos": 0}
    orig_forwards = []
    for lid, layer in enumerate(model.layers):
        moe = layer.ffn
        orig_fwd = moe.forward
        orig_forwards.append(orig_fwd)
        def make_wrapped(l_id, fn):
            def wrapped(x, image_mask=None):
                out = fn(x, image_mask)
                flat = out.reshape(-1, 5120)
                p = cursor["pos"]
                teacher_moe_out[l_id][p : p + flat.size(0)].copy_(flat.detach().cpu())
                return out
            return wrapped
        moe.forward = make_wrapped(lid, orig_fwd)

    for bi in range(0, len(distill_chunks), batch_size):
        batch = distill_chunks[bi : bi + batch_size]
        reset_kv_cache(model)
        inp = torch.tensor(batch, dtype=torch.long, device=DEVICE)
        logits = forward_full_logits(model, inp, start_pos=0)  # [B, S, V]
        lp = F.log_softmax(logits.float(), dim=-1)
        top_lp, top_i = lp.topk(32, dim=-1)
        teacher_top_idx.append(top_i.cpu().to(torch.int32))
        teacher_top_lp.append(top_lp.cpu().half())
        cursor["pos"] += inp.numel()
        print(f"  [Teacher Capture] {min(bi+batch_size, len(distill_chunks))}/{len(distill_chunks)} chunks ({time.time()-t0:.1f}s)", flush=True)

    for lid, layer in enumerate(model.layers):
        layer.ffn.forward = orig_forwards[lid]

    return teacher_moe_out, torch.cat(teacher_top_idx, dim=0), torch.cat(teacher_top_lp, dim=0)


def distill_vq_student(
    model,
    vq_bank: FastVQBank,
    distill_chunks,
    teacher_moe_out,
    teacher_top_idx,
    teacher_top_lp,
    orig_shared_list,
    orig_norm_w,
    orig_head_w,
    lora_rank: int = 64,
    steps_per_layer: int = 120,
    lr: float = 1.5e-3,
    batch_size: int = 4,
    tag: str = "1p50b",
):
    t_all = time.time()
    n_chunks = len(distill_chunks)
    seq_len = len(distill_chunks[0])
    n_tok = n_chunks * seq_len
    n_train = int(n_tok * 0.875)
    n_batches = (n_chunks + batch_size - 1) // batch_size

    gammas = torch.ones((40, 384), dtype=torch.float32, device=DEVICE)
    dist_shared = [DistilledSharedExpert(orig_shared_list[l], rank=lora_rank, use_bypass=True).to(DEVICE) for l in range(40)]

    # Initialize per-batch states (exact DeepSeek-V4.1 stream + SharedAttentionRuntime)
    h_batches, pre_batches, eh_batches, sa_batches = [], [], [], []
    with torch.no_grad():
        for bi in range(0, n_chunks, batch_size):
            batch = distill_chunks[bi : bi + batch_size]
            reset_kv_cache(model)
            inp = torch.tensor(batch, dtype=torch.long, device=DEVICE)
            eh = model.engram_hash(inp, 0, None) if model.engram_hash is not None else None
            h = model.embed(inp)
            h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
            pm = dsv_model.make_identity_pre_mix(h, model.hc_mult)
            h_batches.append(h.cpu())
            pre_batches.append(pm.cpu())
            eh_batches.append(None if eh is None else eh.cpu())
            sa_batches.append((None, None, None, None))

    mse_before_all, mse_after_all, layer_stats = [], [], []

    for lid in range(40):
        t_l = time.time()
        layer = model.layers[lid]
        moe = layer.ffn

        # 1. Propagate frozen Attention half for layer `lid` across all batches -> gather student MoE inputs & VQ routed slots!
        x_ffn_all = torch.empty((n_tok, 5120), dtype=torch.bfloat16, device=DEVICE)
        idx_all = torch.empty((n_tok, 6), dtype=torch.long, device=DEVICE)
        routed_slots = torch.empty((n_tok, 6, 5120), dtype=torch.bfloat16, device=DEVICE)
        mid_states = []

        tok_pos = 0
        with torch.no_grad():
            for b_idx in range(n_batches):
                reset_kv_cache(model)
                ckv, ik, tidx, cands = sa_batches[b_idx]
                dsv_model.shared_attn.compress_kv = None if ckv is None else ckv.to(DEVICE)
                dsv_model.shared_attn.index_k = None if ik is None else ik.to(DEVICE)
                dsv_model.shared_attn.topk_idxs = None if tidx is None else tidx.to(DEVICE)
                dsv_model.shared_attn.candidates = None if cands is None else cands.to(DEVICE)

                h = h_batches[b_idx].to(DEVICE)
                pm = pre_batches[b_idx].to(DEVICE)
                if layer.engram is not None and eh_batches[b_idx] is not None:
                    eh = eh_batches[b_idx].to(DEVICE)
                    h = layer.engram(h, eh[:, :, layer.engram.layer_hash_index, :], None)

                # Exact Block.forward attention half
                residual = h
                attn_pre, attn_post, attn_comb = layer.hc_mixes(h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
                xa = layer.attn_norm(layer.hc_pre(h, pm))
                xa = layer.attn(xa, 0)
                h_mid = layer.hc_post(xa, residual, attn_post, attn_comb)

                # Save updated SharedAttentionRuntime for this batch!
                sa = dsv_model.shared_attn
                sa_batches[b_idx] = (
                    None if sa.compress_kv is None else sa.compress_kv.detach().cpu(),
                    None if sa.index_k is None else sa.index_k.detach().cpu(),
                    None if sa.topk_idxs is None else sa.topk_idxs.detach().cpu(),
                    None if sa.candidates is None else sa.candidates.detach().cpu(),
                )

                # Exact Block.forward pre-FFN half
                ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(h_mid, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base)
                xf = layer.ffn_norm(layer.hc_pre(h_mid, attn_pre))  # [B, S, 5120]
                bsz, slen, _ = xf.shape
                xf2d = xf.reshape(-1, 5120)
                n_b = xf2d.size(0)

                weights, indices = moe.gate(xf2d, None)
                x_rot = fwht_lastdim(xf2d.float(), 256).to(xf2d.dtype)
                slots_b = torch.zeros((n_b, 6, 5120), dtype=torch.bfloat16, device=DEVICE)
                uniq = torch.unique(indices).tolist()
                for eid in uniq:
                    idx_r, top_r = torch.where(indices == eid)
                    out_e = vq_bank.run_expert(lid, eid, x_rot[idx_r], weights[idx_r, top_r, None], moe.swiglu_limit)
                    slots_b[idx_r, top_r] = out_e.to(torch.bfloat16)

                x_ffn_all[tok_pos : tok_pos + n_b] = xf2d
                idx_all[tok_pos : tok_pos + n_b] = indices
                routed_slots[tok_pos : tok_pos + n_b] = slots_b
                mid_states.append((h_mid.cpu(), ffn_pre.cpu(), ffn_post.cpu(), ffn_comb.cpu(), bsz, slen))
                tok_pos += n_b

        # 2. Optimize gamma[lid, 384] + dist_shared[lid] on [0:n_train], validate on [n_train:n_tok]!
        y_tgt = teacher_moe_out[lid].to(DEVICE).float()  # [n_tok, 5120]
        ds = dist_shared[lid]
        g_param = nn.Parameter(torch.ones(384, dtype=torch.float32, device=DEVICE))

        def compute_val_rel_mse():
            with torch.no_grad():
                xv = x_ffn_all[n_train:]
                iv = idx_all[n_train:]
                rv = routed_slots[n_train:]
                gv = g_param[iv].unsqueeze(-1)
                yv = (rv.float() * gv).sum(dim=1) + ds(xv).float()
                tv = y_tgt[n_train:]
                return ((yv - tv).pow(2).sum() / tv.pow(2).sum().clamp(min=1e-12)).item()

        val_before = compute_val_rel_mse()
        best_val = val_before
        best_g = g_param.detach().clone()
        best_sd = {k: v.detach().clone() for k, v in ds.state_dict().items()}

        opt = torch.optim.AdamW([
            {"params": [g_param], "lr": lr * 4.0, "weight_decay": 1e-3},
            {"params": [p for p in ds.parameters() if p.requires_grad], "lr": lr, "weight_decay": 2e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_layer, eta_min=lr * 0.05)

        mb = 1024
        for step in range(steps_per_layer):
            perm = torch.randint(0, n_train, (mb,), device=DEVICE)
            xb = x_ffn_all[perm]
            ib = idx_all[perm]
            rb = routed_slots[perm].float()
            tb = y_tgt[perm]
            gb = g_param[ib].clamp(0.4, 1.8).unsqueeze(-1)
            pred = (rb * gb).sum(dim=1) + ds(xb).float()
            loss = (pred - tb).pow(2).sum() / tb.pow(2).sum().clamp(min=1e-12)
            # Mild anchor on gamma near 1.0 to avoid overfitting rare experts!
            loss = loss + 0.002 * (g_param - 1.0).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ds.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                g_param.clamp_(0.4, 1.8)
            if (step + 1) % 30 == 0 or step == steps_per_layer - 1:
                vv = compute_val_rel_mse()
                if vv < best_val:
                    best_val = vv
                    best_g = g_param.detach().clone()
                    best_sd = {k: v.detach().clone() for k, v in ds.state_dict().items()}

        gammas[lid].copy_(best_g)
        ds.load_state_dict(best_sd)
        ds.merge_lora_()
        mse_before_all.append(val_before)
        mse_after_all.append(best_val)

        # 3. Advance student hidden states h_batches using the NEWLY DISTILLED layer `lid`!
        with torch.no_grad():
            tok_pos = 0
            for b_idx in range(n_batches):
                h_mid_c, ffn_pre_c, ffn_post_c, ffn_comb_c, bsz, slen = mid_states[b_idx]
                n_b = bsz * slen
                xb = x_ffn_all[tok_pos : tok_pos + n_b]
                ib = idx_all[tok_pos : tok_pos + n_b]
                rb = routed_slots[tok_pos : tok_pos + n_b].float()
                yb = ((rb * best_g[ib].unsqueeze(-1)).sum(dim=1) + ds(xb).float()).to(torch.bfloat16).reshape(bsz, slen, 5120)
                h_next = layer.hc_post(yb, h_mid_c.to(DEVICE), ffn_post_c.to(DEVICE), ffn_comb_c.to(DEVICE))
                h_batches[b_idx] = h_next.cpu()
                pre_batches[b_idx] = ffn_pre_c
                tok_pos += n_b

        layer_stats.append({"layer": lid, "val_rel_mse_before": round(val_before, 4), "val_rel_mse_after": round(best_val, 4), "gamma_mean": round(best_g.mean().item(), 4), "gamma_std": round(best_g.std().item(), 4)})
        if (lid + 1) % 5 == 0 or lid == 0 or lid == 39:
            print(f"  [{tag}] L{lid:02d} val_rel_MSE: {val_before:.4f} -> {best_val:.4f} ({100*(val_before-best_val)/max(val_before,1e-9):+5.1f}%) | gamma={best_g.mean():.3f}±{best_g.std():.3f} | {time.time()-t_l:.1f}s", flush=True)

        del x_ffn_all, idx_all, routed_slots, y_tgt, mid_states
        torch.cuda.empty_cache()

    # ==================== STAGE 5B: END-TO-END FINAL NORM + HEAD KL DISTILLATION ====================
    print(f"  [{tag}] Stage 5B: Final Norm + Head LoRA KL Distillation...", flush=True)
    # Gather final student hidden states h_final [n_tok, 5120]
    h_final_list = []
    with torch.no_grad():
        last_layer = model.layers[-1]
        for b_idx in range(n_batches):
            hf = last_layer.hc_pre(h_batches[b_idx].to(DEVICE), pre_batches[b_idx].to(DEVICE))
            h_final_list.append(hf.reshape(-1, 5120))
    h_final = torch.cat(h_final_list, dim=0)  # [n_tok, 5120] bf16
    ti_all = teacher_top_idx.reshape(-1, 32).to(DEVICE).long()
    tlp_all = teacher_top_lp.reshape(-1, 32).to(DEVICE).float()
    tp_all = tlp_all.exp()
    tp_all = tp_all / tp_all.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    norm_w = nn.Parameter(orig_norm_w.clone().float().to(DEVICE))
    head_base = orig_head_w.clone().float().to(DEVICE)
    # Rank-64 LoRA on head [vocab, 5120] -> merges cleanly into head.weight!
    h_A = nn.Parameter(torch.randn(64, 5120, device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(5120)))
    h_B = nn.Parameter(torch.zeros(head_base.size(0), 64, device=DEVICE, dtype=torch.float32))

    def eval_head_kl():
        with torch.no_grad():
            hv = h_final[n_train:].float()
            hv_n = hv * torch.rsqrt(hv.pow(2).mean(-1, keepdim=True) + model.norm_eps) * norm_w
            lg = F.linear(hv_n, head_base) + F.linear(F.linear(hv_n, h_A), h_B)
            slp = F.log_softmax(lg, dim=-1).gather(-1, ti_all[n_train:])
            kl = (tp_all[n_train:] * (tlp_all[n_train:] - slp)).sum(dim=-1).clamp(min=0.0).mean().item()
            return kl

    kl_before = eval_head_kl()
    best_kl = kl_before
    best_nw, best_hA, best_hB = norm_w.detach().clone(), h_A.detach().clone(), h_B.detach().clone()
    opt_h = torch.optim.AdamW([
        {"params": [norm_w], "lr": 1e-3, "weight_decay": 1e-3},
        {"params": [h_A, h_B], "lr": 5e-4, "weight_decay": 2e-2},
    ])
    for step in range(80):
        perm = torch.randint(0, n_train, (512,), device=DEVICE)
        hb = h_final[perm].float()
        hb_n = hb * torch.rsqrt(hb.pow(2).mean(-1, keepdim=True) + model.norm_eps) * norm_w
        lg = F.linear(hb_n, head_base) + F.linear(F.linear(hb_n, h_A), h_B)
        slp = F.log_softmax(lg, dim=-1).gather(-1, ti_all[perm])
        kl = (tp_all[perm] * (tlp_all[perm] - slp)).sum(dim=-1).clamp(min=0.0).mean()
        opt_h.zero_grad()
        kl.backward()
        opt_h.step()
        if (step + 1) % 20 == 0:
            vk = eval_head_kl()
            if vk < best_kl:
                best_kl = vk
                best_nw = norm_w.detach().clone()
                best_hA = h_A.detach().clone()
                best_hB = h_B.detach().clone()
    print(f"  [{tag}] Stage 5B cal-val KL: {kl_before:.4f} -> {best_kl:.4f} | Total distill wall: {time.time()-t_all:.1f}s", flush=True)
    merged_head = head_base + best_hB @ best_hA
    return gammas, dist_shared, best_nw.to(orig_norm_w.dtype), merged_head.to(orig_head_w.dtype), layer_stats


def install_distilled_uniform_vq(model, vq_bank: FastVQBank, gammas: torch.Tensor, dist_shared: list, norm_w, head_w):
    model.norm.weight.data.copy_(norm_w)
    model.head.weight.data.copy_(head_w)
    for lid, layer in enumerate(model.layers):
        layer.ffn.shared_experts = dist_shared[lid]
        g_l = gammas[lid]
        def make_fn(l_id, bk, gl):
            def fn(moe, x2d, weights, indices):
                x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(indices).tolist()
                for eid in uniq:
                    idx, top = torch.where(indices == eid)
                    w_scaled = weights[idx, top, None] * gl[eid]
                    y[idx] += bk.run_expert(l_id, eid, x_rot[idx], w_scaled, moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, vq_bank, g_l)


def install_distilled_tiered_lru(model, init_orders, K, cold_vq: FastVQBank, gammas: torch.Tensor, dist_shared: list, norm_w, head_w, promote_every=2, apply_shared=False):
    """Tiered Hot-LRU-K (exact MXFP4, gamma=1.0) + Distilled Cold-1.0b-VQ (with distilled per-expert gamma!)."""
    if apply_shared:
        model.norm.weight.data.copy_(norm_w)
        model.head.weight.data.copy_(head_w)
    states = []
    for lid, layer in enumerate(model.layers):
        if apply_shared:
            layer.ffn.shared_experts = dist_shared[lid]
        cache = OrderedDict((int(e), True) for e in reversed(init_orders[lid][:K]))
        st = {"cache": cache, "mc": {}, "hits": 0, "total": 0}
        states.append(st)
        g_l = gammas[lid]
        def make_fn(l_id, st_ref, bk, gl):
            def fn(moe, x2d, weights, indices):
                cache_d = st_ref["cache"]
                mc = st_ref["mc"]
                idx_np = indices.detach().cpu().numpy()
                T = idx_np.shape[0]
                is_hot_np = np.zeros_like(idx_np, dtype=bool)
                for t in range(T):
                    for j in range(6):
                        e = int(idx_np[t, j])
                        st_ref["total"] += 1
                        if e in cache_d:
                            is_hot_np[t, j] = True
                            cache_d.move_to_end(e)
                            st_ref["hits"] += 1
                        else:
                            mc[e] = mc.get(e, 0) + 1
                            if mc[e] >= promote_every:
                                cache_d.popitem(last=False)
                                cache_d[e] = True
                                mc[e] = 0
                is_hot = torch.from_numpy(is_hot_np).to(indices.device)
                y = torch.zeros_like(x2d, dtype=torch.float32)
                for eid in torch.unique(indices[is_hot]).tolist():
                    idx, top = torch.where((indices == eid) & is_hot)
                    y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], weights[idx, top, None], moe.swiglu_limit)
                cold_mask = ~is_hot
                cold_eids = torch.unique(indices[cold_mask]).tolist()
                if cold_eids:
                    x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                    for eid in cold_eids:
                        idx, top = torch.where((indices == eid) & cold_mask)
                        y[idx] += bk.run_expert(l_id, eid, x_rot[idx], weights[idx, top, None] * gl[eid], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, st, cold_vq, g_l)
    return states


def main():
    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    orders = [rstats["cal_counts"][l].argsort(descending=True).tolist() for l in range(40)]
    tcache = torch.load(_os.path.join(_CFG_EVAL4, "teacher_cache.pt"), map_location="cpu")

    # 1. Load exact 552B Teacher on GPUs 6-7 to capture 12,288 train-split targets ONCE!
    model, tok, args = load_dsv41_engine(
        max_batch_size=16, max_seq_len=1024,
        gpu0_experts_per_layer=80, gpu1_experts_per_layer=112,
        use_engram=True, dev0=DEVICE, dev1=DEV1,
        expert_priority_orders=orders,
    )
    ppl_chunks, mmlu_items, abcd_sp, abcd_no = build_eval_sets(tok)
    distill_chunks = build_distill_chunks(tok, n_chunks=24, chunk_len=512)
    print(f"Distillation train set: {len(distill_chunks)} chunks = {len(distill_chunks)*512} tokens (STRICT ZERO EVAL OVERLAP)", flush=True)

    t_path = os.path.join(OUT_DIR, "teacher_distill_targets.pt")
    if os.path.exists(t_path):
        print("Loading cached teacher_distill_targets.pt...", flush=True)
        td = torch.load(t_path, map_location="cpu")
        t_moe_out, t_top_idx, t_top_lp = td["moe_out"], td["top_idx"], td["top_lp"]
    else:
        t_moe_out, t_top_idx, t_top_lp = capture_teacher_targets(model, distill_chunks, batch_size=4)
        torch.save({"moe_out": t_moe_out, "top_idx": t_top_idx, "top_lp": t_top_lp}, t_path)
        print("Saved teacher_distill_targets.pt!", flush=True)

    # Save pristine copies of original shared_experts, norm, head!
    orig_shared_list = [layer.ffn.shared_experts for layer in model.layers]
    orig_norm_w = model.norm.weight.data.clone()
    orig_head_w = model.head.weight.data.clone()

    # Free MXFP4 GPU cache so GPU0+GPU1 hold our saved VQ checkpoints 100% resident!
    for bank in model._banks:
        bank.n_gpu0 = bank.n_gpu1 = 0
        bank.g0_slot.clear(); bank.g1_slot.clear()
        bank.w1_w_g0 = bank.w1_s_g0 = bank.w2_w_g0 = bank.w2_s_g0 = bank.w3_w_g0 = bank.w3_s_g0 = None
        bank.w1_w_g1 = bank.w1_s_g1 = bank.w2_w_g1 = bank.w2_s_g1 = bank.w3_w_g1 = bank.w3_s_g1 = None
    gc.collect(); torch.cuda.empty_cache()

    results = []
    def record(res):
        results.append(res)
        with open(os.path.join(OUT_DIR, "step5_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ==================== EXP 5.1: SELF-DISTILL UNIFORM 1.50-BIT 8D-VQ (116 GB, ZERO SSD!) ====================
    print("\n================ EXP 5.1: SELF-DISTILL UNIFORM 1.50-BIT 8D-VQ (116 GB) ================", flush=True)
    vq15 = load_saved_vq_bank(os.path.join(CKPT_DIR, "vq8d_1p50b_rms.pt"), g0_layers=16)
    g15, ds15, nw15, hw15, st15 = distill_vq_student(
        model, vq15, distill_chunks, t_moe_out, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w,
        lora_rank=64, steps_per_layer=120, lr=1.5e-3, batch_size=4, tag="VQ8D_1.50b",
    )
    # Save distilled adapter checkpoint!
    torch.save({
        "gammas": g15.cpu(),
        "shared_sd": [m.state_dict() for m in ds15],
        "norm_w": nw15.cpu(),
        "head_w": hw15.cpu(),
        "layer_stats": st15,
    }, os.path.join(CKPT_DIR, "distilled_vq8d_1p50b_adapters.pt"))

    # Evaluate AFTER Stage 5A only (keeping orig norm/head) AND AFTER Stage 5A+5B!
    install_distilled_uniform_vq(model, vq15, g15, ds15, orig_norm_w, orig_head_w)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.1a_Distill5A_VQ8D_1.50b (116GB)")[0])

    install_distilled_uniform_vq(model, vq15, g15, ds15, nw15, hw15)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.1b_Distill5AB_VQ8D_1.50b (116GB)")[0])

    # Cleanup vq15
    for lid, layer in enumerate(model.layers):
        layer.ffn.custom_forward = None
        layer.ffn.shared_experts = orig_shared_list[lid]
    model.norm.weight.data.copy_(orig_norm_w)
    model.head.weight.data.copy_(orig_head_w)
    del vq15, ds15, g15, nw15, hw15
    gc.collect(); torch.cuda.empty_cache()

    # ==================== EXP 5.2: SELF-DISTILL UNIFORM 1.00-BIT 8D-VQ (82 GB) + TIERED LRU-48 (106 GB)! ====================
    print("\n================ EXP 5.2: SELF-DISTILL 1.00-BIT 8D-VQ (82 GB) & TIERED LRU-48 (106 GB) ================", flush=True)
    vq10 = load_saved_vq_bank(os.path.join(CKPT_DIR, "vq8d_1p00b.pt"), g0_layers=0)
    g10, ds10, nw10, hw10, st10 = distill_vq_student(
        model, vq10, distill_chunks, t_moe_out, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w,
        lora_rank=64, steps_per_layer=120, lr=1.5e-3, batch_size=4, tag="VQ8D_1.00b",
    )
    torch.save({
        "gammas": g10.cpu(),
        "shared_sd": [m.state_dict() for m in ds10],
        "norm_w": nw10.cpu(),
        "head_w": hw10.cpu(),
        "layer_stats": st10,
    }, os.path.join(CKPT_DIR, "distilled_vq8d_1p00b_adapters.pt"))

    install_distilled_uniform_vq(model, vq10, g10, ds10, nw10, hw10)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.2a_Distill5AB_VQ8D_1.00b (82GB)")[0])

    # Also test Tiered LRU-48 MXFP4 + Distilled Cold-1.00b (with distilled per-expert gamma, keeping exact shared_experts so Hot-48 stays 100% pure!)
    for lid, layer in enumerate(model.layers):
        layer.ffn.shared_experts = orig_shared_list[lid]
    model.norm.weight.data.copy_(orig_norm_w)
    model.head.weight.data.copy_(orig_head_w)
    st_t48d = install_distilled_tiered_lru(model, orders, K=48, cold_vq=vq10, gammas=g10, dist_shared=ds10, norm_w=nw10, head_w=hw10, promote_every=2, apply_shared=False)
    r_t48d = evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.2b_Tiered_LRU48_MXFP4_DistCold1b (106GB)")[0]
    r_t48d["hot_hit_rate"] = round(100.0 * sum(s["hits"] for s in st_t48d) / max(1, sum(s["total"] for s in st_t48d)), 2)
    record(r_t48d)

    print("\n=== STEP 5 SELF-DISTILLATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
