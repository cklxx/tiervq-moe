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
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import load_dsv41_engine, reset_kv_cache, forward_full_logits
import model as dsv_model
from step4a_baselines_and_lowrank import build_eval_sets, evaluate_model
from step4b_vq_and_tiered import fwht_lastdim
from step5a_local_mse_v1_ablation import (
    load_saved_vq_bank,
    DistilledSharedExpert,
    build_distill_chunks,
    install_distilled_uniform_vq,
    install_distilled_tiered_lru,
)

DEVICE = "cuda:0"
DEV1 = "cuda:1"
OUT_DIR = _CFG_EVAL5
CKPT_DIR = _CFG_CKPT_DIR


def distill_clean(
    model,
    vq_bank,
    distill_chunks,
    teacher_moe_out,
    teacher_top_idx,
    teacher_top_lp,
    orig_shared_list,
    orig_norm_w,
    orig_head_w,
    train_shared_rank: int = 32,
    steps_per_layer: int = 120,
    lr_gamma: float = 1e-2,
    lr_shared: float = 3e-4,
    batch_size: int = 4,
    tag: str = "1p50b",
):
    """PER-TOKEN NORMALIZED (BOS-sink excluded!) sequential error-compensated self-distillation."""
    t_all = time.time()
    n_chunks = len(distill_chunks)
    seq_len = len(distill_chunks[0])
    n_tok = n_chunks * seq_len
    n_batches = (n_chunks + batch_size - 1) // batch_size

    # Mask out pos=0 (BOS attention sink!) and pos=1 from per-token MSE
    pos_idx = torch.arange(n_tok, device=DEVICE) % seq_len
    valid_indices = (pos_idx >= 2).nonzero(as_tuple=False).squeeze(-1)
    cut = int(valid_indices.numel() * 0.85)
    tr_idx = valid_indices[:cut]
    va_idx = valid_indices[cut:]

    gammas = torch.ones((40, 384), dtype=torch.float32, device=DEVICE)
    dist_shared = [
        DistilledSharedExpert(orig_shared_list[l], rank=train_shared_rank, use_bypass=False).to(DEVICE)
        for l in range(40)
    ]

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

    layer_stats = []
    for lid in range(40):
        t_l = time.time()
        layer = model.layers[lid]
        moe = layer.ffn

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

                residual = h
                attn_pre, attn_post, attn_comb = layer.hc_mixes(h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
                xa = layer.attn_norm(layer.hc_pre(h, pm))
                xa = layer.attn(xa, 0)
                h_mid = layer.hc_post(xa, residual, attn_post, attn_comb)

                sa = dsv_model.shared_attn
                sa_batches[b_idx] = (
                    None if sa.compress_kv is None else sa.compress_kv.detach().cpu(),
                    None if sa.index_k is None else sa.index_k.detach().cpu(),
                    None if sa.topk_idxs is None else sa.topk_idxs.detach().cpu(),
                    None if sa.candidates is None else sa.candidates.detach().cpu(),
                )

                ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(h_mid, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base)
                xf = layer.ffn_norm(layer.hc_pre(h_mid, attn_pre))
                bsz, slen, _ = xf.shape
                xf2d = xf.reshape(-1, 5120)
                n_b = xf2d.size(0)

                weights, indices = moe.gate(xf2d, None)
                x_rot = fwht_lastdim(xf2d.float(), 256).to(xf2d.dtype)
                slots_b = torch.zeros((n_b, 6, 5120), dtype=torch.bfloat16, device=DEVICE)
                for eid in torch.unique(indices).tolist():
                    idx_r, top_r = torch.where(indices == eid)
                    out_e = vq_bank.run_expert(lid, eid, x_rot[idx_r], weights[idx_r, top_r, None], moe.swiglu_limit)
                    slots_b[idx_r, top_r] = out_e.to(torch.bfloat16)

                x_ffn_all[tok_pos : tok_pos + n_b] = xf2d
                idx_all[tok_pos : tok_pos + n_b] = indices
                routed_slots[tok_pos : tok_pos + n_b] = slots_b
                mid_states.append((h_mid.cpu(), ffn_pre.cpu(), ffn_post.cpu(), ffn_comb.cpu(), bsz, slen))
                tok_pos += n_b

        y_tgt = teacher_moe_out[lid].to(DEVICE).float()
        t_norm2 = y_tgt.pow(2).sum(dim=-1).clamp(min=1e-4)
        ds = dist_shared[lid]
        g_param = nn.Parameter(torch.ones(384, dtype=torch.float32, device=DEVICE))

        def eval_val_per_tok_mse():
            with torch.no_grad():
                xv = x_ffn_all[va_idx]
                iv = idx_all[va_idx]
                rv = routed_slots[va_idx].float()
                gv = g_param[iv].unsqueeze(-1)
                yv = (rv * gv).sum(dim=1) + ds(xv).float()
                tv = y_tgt[va_idx]
                return ((yv - tv).pow(2).sum(dim=-1) / t_norm2[va_idx]).mean().item()

        val_before = eval_val_per_tok_mse()
        best_val = val_before
        best_g = g_param.detach().clone()
        best_sd = {k: v.detach().clone() for k, v in ds.state_dict().items()}

        param_groups = [{"params": [g_param], "lr": lr_gamma, "weight_decay": 1e-3}]
        if train_shared_rank > 0:
            param_groups.append({"params": [p for p in ds.parameters() if p.requires_grad], "lr": lr_shared, "weight_decay": 5e-2})
        opt = torch.optim.AdamW(param_groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_layer, eta_min=1e-5)

        mb = 1024
        for step in range(steps_per_layer):
            sel = tr_idx[torch.randint(0, tr_idx.numel(), (mb,), device=DEVICE)]
            xb = x_ffn_all[sel]
            ib = idx_all[sel]
            rb = routed_slots[sel].float()
            tb = y_tgt[sel]
            nb2 = t_norm2[sel]
            gb = g_param[ib].clamp(0.5, 1.5).unsqueeze(-1)
            pred = (rb * gb).sum(dim=1) + ds(xb).float()
            loss = ((pred - tb).pow(2).sum(dim=-1) / nb2).mean()
            loss = loss + 0.01 * (g_param - 1.0).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            if train_shared_rank > 0:
                torch.nn.utils.clip_grad_norm_(ds.parameters(), 0.5)
            opt.step()
            sched.step()
            with torch.no_grad():
                g_param.clamp_(0.5, 1.5)
            if (step + 1) % 30 == 0 or step == steps_per_layer - 1:
                vv = eval_val_per_tok_mse()
                if vv < best_val:
                    best_val = vv
                    best_g = g_param.detach().clone()
                    best_sd = {k: v.detach().clone() for k, v in ds.state_dict().items()}

        gammas[lid].copy_(best_g)
        ds.load_state_dict(best_sd)
        ds.merge_lora_()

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

        layer_stats.append({
            "layer": lid,
            "val_tok_mse_before": round(val_before, 4),
            "val_tok_mse_after": round(best_val, 4),
            "gamma_mean": round(best_g.mean().item(), 4),
            "gamma_std": round(best_g.std().item(), 4),
        })
        if (lid + 1) % 5 == 0 or lid == 0 or lid == 39:
            print(f"  [{tag}] L{lid:02d} per-tok relMSE: {val_before:.4f} -> {best_val:.4f} ({100*(val_before-best_val)/max(val_before,1e-9):+5.1f}%) | gamma={best_g.mean():.3f}+-{best_g.std():.3f} | {time.time()-t_l:.1f}s", flush=True)

        del x_ffn_all, idx_all, routed_slots, y_tgt, mid_states
        torch.cuda.empty_cache()

    # Stage 5B: norm.weight ONLY KL distillation on non-BOS tokens (zero overfitting!)
    h_final_list = []
    with torch.no_grad():
        last_layer = model.layers[-1]
        for b_idx in range(n_batches):
            hf = last_layer.hc_pre(h_batches[b_idx].to(DEVICE), pre_batches[b_idx].to(DEVICE))
            h_final_list.append(hf.reshape(-1, 5120))
    h_final = torch.cat(h_final_list, dim=0)
    ti_all = teacher_top_idx.reshape(-1, 32).to(DEVICE).long()
    tlp_all = teacher_top_lp.reshape(-1, 32).to(DEVICE).float()
    tp_all = tlp_all.exp()
    tp_all = tp_all / tp_all.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    norm_w = nn.Parameter(orig_norm_w.clone().float().to(DEVICE))
    head_base = orig_head_w.clone().float().to(DEVICE)

    def eval_kl():
        with torch.no_grad():
            hv = h_final[va_idx].float()
            hv_n = hv * torch.rsqrt(hv.pow(2).mean(-1, keepdim=True) + model.norm_eps) * norm_w
            lg = F.linear(hv_n, head_base)
            slp = F.log_softmax(lg, dim=-1).gather(-1, ti_all[va_idx])
            return (tp_all[va_idx] * (tlp_all[va_idx] - slp)).sum(dim=-1).clamp(min=0.0).mean().item()

    kl_before = eval_kl()
    best_kl = kl_before
    best_nw = norm_w.detach().clone()
    opt_n = torch.optim.AdamW([norm_w], lr=1e-3, weight_decay=1e-3)
    for step in range(80):
        sel = tr_idx[torch.randint(0, tr_idx.numel(), (512,), device=DEVICE)]
        hb = h_final[sel].float()
        hb_n = hb * torch.rsqrt(hb.pow(2).mean(-1, keepdim=True) + model.norm_eps) * norm_w
        lg = F.linear(hb_n, head_base)
        slp = F.log_softmax(lg, dim=-1).gather(-1, ti_all[sel])
        kl = (tp_all[sel] * (tlp_all[sel] - slp)).sum(dim=-1).clamp(min=0.0).mean()
        opt_n.zero_grad(); kl.backward(); opt_n.step()
        if (step + 1) % 20 == 0:
            vk = eval_kl()
            if vk < best_kl:
                best_kl = vk
                best_nw = norm_w.detach().clone()
    print(f"  [{tag}] Stage 5B norm-only cal-val KL: {kl_before:.4f} -> {best_kl:.4f} | wall={time.time()-t_all:.1f}s", flush=True)
    return gammas, dist_shared, best_nw.to(orig_norm_w.dtype), orig_head_w.clone(), layer_stats


def main():
    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    orders = [rstats["cal_counts"][l].argsort(descending=True).tolist() for l in range(40)]
    tcache = torch.load(_os.path.join(_CFG_EVAL4, "teacher_cache.pt"), map_location="cpu")
    td = torch.load(os.path.join(OUT_DIR, "teacher_distill_targets.pt"), map_location="cpu")
    t_moe_out, t_top_idx, t_top_lp = td["moe_out"], td["top_idx"], td["top_lp"]
    print("Loaded cached teacher_distill_targets.pt instantaneously!", flush=True)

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

    results = []
    def record(res):
        results.append(res)
        with open(os.path.join(OUT_DIR, "step5_v2_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ==================== EXP 5.1: 1.50-BIT 8D-VQ (116 GB, ZERO SSD!) ====================
    vq15 = load_saved_vq_bank(os.path.join(CKPT_DIR, "vq8d_1p50b_rms.pt"), g0_layers=16)

    print("\n--- [5.1A] VQ8D_1.50b + Gamma-Only (30KB) + Norm KL ---", flush=True)
    g15a, ds15a, nw15a, hw15a, st15a = distill_clean(
        model, vq15, distill_chunks, t_moe_out, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w,
        train_shared_rank=0, steps_per_layer=100, lr_gamma=1e-2, tag="1.50b_GammaOnly",
    )
    install_distilled_uniform_vq(model, vq15, g15a, ds15a, nw15a, hw15a)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.1A_VQ8D_1.50b_GammaOnly (116GB)")[0])

    print("\n--- [5.1B] VQ8D_1.50b + Gamma + SharedLoRA-r32 (0 extra bytes after merge!) ---", flush=True)
    g15b, ds15b, nw15b, hw15b, st15b = distill_clean(
        model, vq15, distill_chunks, t_moe_out, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w,
        train_shared_rank=32, steps_per_layer=120, lr_gamma=1e-2, lr_shared=3e-4, tag="1.50b_Gamma+SharedR32",
    )
    torch.save({"gammas": g15b.cpu(), "shared_sd": [m.state_dict() for m in ds15b], "norm_w": nw15b.cpu(), "layer_stats": st15b}, os.path.join(CKPT_DIR, "distilled_v2_1p50b.pt"))
    install_distilled_uniform_vq(model, vq15, g15b, ds15b, nw15b, hw15b)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.1B_VQ8D_1.50b_Gamma+SharedR32 (116GB)")[0])

    for lid, layer in enumerate(model.layers):
        layer.ffn.custom_forward = None
        layer.ffn.shared_experts = orig_shared_list[lid]
    model.norm.weight.data.copy_(orig_norm_w)
    model.head.weight.data.copy_(orig_head_w)
    del vq15, ds15a, ds15b; gc.collect(); torch.cuda.empty_cache()

    # ==================== EXP 5.2: 1.00-BIT 8D-VQ (82 GB) + TIERED LRU-48 (106 GB)! ====================
    print("\n--- [5.2] VQ8D_1.00b + Gamma + SharedLoRA-r32 (82 GB) & Tiered LRU-48 (106 GB) ---", flush=True)
    vq10 = load_saved_vq_bank(os.path.join(CKPT_DIR, "vq8d_1p00b.pt"), g0_layers=0)
    g10, ds10, nw10, hw10, st10 = distill_clean(
        model, vq10, distill_chunks, t_moe_out, t_top_idx, t_top_lp,
        orig_shared_list, orig_norm_w, orig_head_w,
        train_shared_rank=32, steps_per_layer=120, lr_gamma=1e-2, lr_shared=3e-4, tag="1.00b_Gamma+SharedR32",
    )
    torch.save({"gammas": g10.cpu(), "shared_sd": [m.state_dict() for m in ds10], "norm_w": nw10.cpu(), "layer_stats": st10}, os.path.join(CKPT_DIR, "distilled_v2_1p00b.pt"))

    install_distilled_uniform_vq(model, vq10, g10, ds10, nw10, hw10)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.2A_VQ8D_1.00b_Gamma+SharedR32 (82GB)")[0])

    for lid, layer in enumerate(model.layers):
        layer.ffn.shared_experts = orig_shared_list[lid]
    model.norm.weight.data.copy_(orig_norm_w)
    model.head.weight.data.copy_(orig_head_w)
    st_t48 = install_distilled_tiered_lru(model, orders, K=48, cold_vq=vq10, gammas=g10, dist_shared=ds10, norm_w=nw10, head_w=hw10, promote_every=2, apply_shared=False)
    r_t48 = evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5.2B_Tiered_LRU48_DistCold1b (106GB)")[0]
    r_t48["hot_hit_rate"] = round(100.0 * sum(s["hits"] for s in st_t48) / max(1, sum(s["total"] for s in st_t48)), 2)
    record(r_t48)

    print("\n=== STEP 5 V2 CLEAN SELF-DISTILLATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
