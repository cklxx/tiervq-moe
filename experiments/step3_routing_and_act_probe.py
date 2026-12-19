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

import json
import math
import os
import sys
import time
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import (
    load_dsv41_engine,
    reset_kv_cache,
    dequant_fp4_gpu,
    FP4_TABLE_CPU,
)

DEVICE = "cuda:0"
PROBE_LAYERS = [0, 10, 20, 30, 39]

def fwht_lastdim(x: torch.Tensor, B: int = 256) -> torch.Tensor:
    orig = x.shape
    y = x.reshape(-1, orig[-1] // B, B).clone()
    h = 1
    while h < B:
        y = y.view(-1, B // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return y.reshape(orig) * (1.0 / math.sqrt(B))

def quant_mat(W: torch.Tensor, mode: str, group_size: int = 32, hadamard: bool = False) -> torch.Tensor:
    X = fwht_lastdim(W) if hadamard else W
    orig = X.shape
    G = X.reshape(-1, group_size)
    if mode == "1bit":
        s = G.abs().mean(dim=-1, keepdim=True).clamp(min=1e-12)
        q = torch.where(G >= 0, 1.0, -1.0)
        Q = (q * s).reshape(orig)
    elif mode == "1.58bit":
        s0 = G.abs().mean(dim=-1, keepdim=True).clamp(min=1e-12)
        t = 0.7 * s0
        q = torch.zeros_like(G)
        q = torch.where(G > t, 1.0, q)
        q = torch.where(G < -t, -1.0, q)
        s = (G * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)
        Q = (q * s).reshape(orig)
    elif mode == "2bit_lm":
        sigma = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        Gn = G / sigma
        q = torch.where(Gn.abs() < 0.9816, 0.4528, 1.5104) * torch.where(Gn >= 0, 1.0, -1.0)
        s = (G * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        Q = (q * s).reshape(orig)
    elif mode == "2bit_asym":
        mn = G.amin(dim=-1, keepdim=True)
        mx = G.amax(dim=-1, keepdim=True)
        sc = (mx - mn).clamp(min=1e-12) / 3.0
        q = torch.round((G - mn) / sc).clamp(0, 3)
        Q = (q * sc + mn).reshape(orig)
    elif mode == "3bit_asym":
        mn = G.amin(dim=-1, keepdim=True)
        mx = G.amax(dim=-1, keepdim=True)
        sc = (mx - mn).clamp(min=1e-12) / 7.0
        q = torch.round((G - mn) / sc).clamp(0, 7)
        Q = (q * sc + mn).reshape(orig)
    else:
        raise ValueError(mode)
    return fwht_lastdim(Q) if hadamard else Q

def swiglu(x, w1, w2, w3, limit=10.0):
    g = F.linear(x, w1).clamp(max=limit)
    u = F.linear(x, w3).clamp(min=-limit, max=limit)
    return F.linear(F.silu(g) * u, w2)

def svd_llm_approx(W: torch.Tensor, L_chol: torch.Tensor, L_inv: torch.Tensor, r: int) -> torch.Tensor:
    # Minimize || (W - W_hat) X ||_F where X^T X = L L^T => SVD of (W @ L), then multiply back by L^{-1}
    WL = W @ L_chol
    U, S, Vh = torch.linalg.svd(WL, full_matrices=False)
    W_hat = ((U[:, :r] * S[:r]) @ Vh[:r, :]) @ L_inv
    return W_hat

def main():
    model, tok, args = load_dsv41_engine(
        max_batch_size=4, max_seq_len=2048,
        gpu0_experts_per_layer=80, gpu1_experts_per_layer=112,
        use_engram=True,
    )
    fp4_table = FP4_TABLE_CPU.to(DEVICE)

    # Build diverse calibration + held-out streams:
    # 1. Calibration stream: WikiText train + GSM8K train (~10K tokens)
    # 2. Held-out stream: WikiText val + MMLU (~4K tokens)
    cal_texts = [json.loads(l)["text"] for l in open(_CFG_WIKI_CAL)][:80]
    gsm_train = [json.loads(l)["prompt"][0]["content"] for l in open(_CFG_GSM_TR)][:40]
    val_texts = [json.loads(l)["text"] for l in open(_CFG_WIKI_VAL)][:40]
    mmlu_rows = [json.loads(l) for l in open(_CFG_MMLU)][:80]
    mmlu_texts = [
        f"Question: {r['question']}\nA. {r['choices'][0]}\nB. {r['choices'][1]}\nC. {r['choices'][2]}\nD. {r['choices'][3]}\nAnswer:"
        for r in mmlu_rows
    ]

    def pack_chunks(texts, chunk_len=512, max_chunks=24):
        buf = []
        chunks = []
        for t in texts:
            buf.extend(tok.encode(t, add_special_tokens=False))
            while len(buf) >= chunk_len:
                chunks.append([tok.bos_token_id or 0] + buf[: chunk_len - 1])
                buf = buf[chunk_len - 1 :]
                if len(chunks) >= max_chunks:
                    return chunks
        return chunks

    cal_chunks = pack_chunks(cal_texts + gsm_train, chunk_len=512, max_chunks=20)  # 10,240 tokens!
    val_chunks = pack_chunks(val_texts, chunk_len=512, max_chunks=6)               # 3,072 tokens!
    mmlu_chunks = pack_chunks(mmlu_texts, chunk_len=512, max_chunks=6)             # 3,072 tokens!
    print(f"Prepared chunks: cal={len(cal_chunks)} ({len(cal_chunks)*512} tok), val={len(val_chunks)}, mmlu={len(mmlu_chunks)}", flush=True)

    # Recorders
    cal_counts = torch.zeros((40, 384), dtype=torch.long, device="cpu")
    cal_weight_sum = torch.zeros((40, 384), dtype=torch.float64, device="cpu")
    val_counts = torch.zeros((40, 384), dtype=torch.long, device="cpu")
    mmlu_counts = torch.zeros((40, 384), dtype=torch.long, device="cpu")
    # Activation storage for PROBE_LAYERS on CPU (fp16)
    probe_cal_x = {l: [] for l in PROBE_LAYERS}
    probe_cal_idx = {l: [] for l in PROBE_LAYERS}
    probe_val_x = {l: [] for l in PROBE_LAYERS}
    probe_val_idx = {l: [] for l in PROBE_LAYERS}
    # Trace for LRU working-set simulation on layers [0, 10, 20, 30, 39]
    lru_trace = {l: [] for l in PROBE_LAYERS}

    mode_ref = {"mode": "cal"}

    def recorder(lid, x2d, weights, indices):
        # indices: [T, 6], weights: [T, 6]
        idx_cpu = indices.detach().cpu()
        w_cpu = weights.detach().float().cpu()
        flat_i = idx_cpu.reshape(-1)
        flat_w = w_cpu.reshape(-1)
        bc = torch.bincount(flat_i, minlength=384)
        bw = torch.zeros(384, dtype=torch.float64, device="cpu")
        bw.scatter_add_(0, flat_i, flat_w.double())
        m = mode_ref["mode"]
        if m == "cal":
            cal_counts[lid] += bc
            cal_weight_sum[lid] += bw
            if lid in probe_cal_x:
                probe_cal_x[lid].append(x2d.detach().half().cpu())
                probe_cal_idx[lid].append(idx_cpu.to(torch.int16))
        elif m == "val":
            val_counts[lid] += bc
            if lid in probe_val_x:
                probe_val_x[lid].append(x2d.detach().half().cpu())
                probe_val_idx[lid].append(idx_cpu.to(torch.int16))
            if lid in lru_trace:
                lru_trace[lid].append(idx_cpu.to(torch.int16))
        elif m == "mmlu":
            mmlu_counts[lid] += bc
            if lid in lru_trace:
                lru_trace[lid].append(idx_cpu.to(torch.int16))

    for layer in model.layers:
        layer.ffn.recorder = recorder

    @torch.inference_mode()
    def run_chunks(chunks, label, batch_size=2):
        mode_ref["mode"] = label
        t0 = time.time()
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            reset_kv_cache(model)
            inp = torch.tensor(batch, dtype=torch.long, device=DEVICE)
            model(inp, start_pos=0)
            if ((i // batch_size) + 1) % 5 == 0 or i + batch_size >= len(chunks):
                print(f"  [{label}] {min(i+batch_size, len(chunks))}/{len(chunks)} chunks ({time.time()-t0:.1f}s)", flush=True)

    run_chunks(cal_chunks, "cal", batch_size=2)
    run_chunks(val_chunks, "val", batch_size=2)
    run_chunks(mmlu_chunks, "mmlu", batch_size=2)

    for layer in model.layers:
        layer.ffn.recorder = None

    # ==================== PART A: ROUTING SKEW & LRU ANALYSIS ====================
    print("\n================ PART A: ROUTING SKEW & STATIC vs LRU HIT RATES ================", flush=True)
    # Save routing stats for Step 4!
    torch.save({
        "cal_counts": cal_counts,
        "cal_weight_sum": cal_weight_sum,
        "val_counts": val_counts,
        "mmlu_counts": mmlu_counts,
    }, _CFG_RSTATS)

    for K in [64, 96, 128, 144, 192, 256]:
        cal_covs, val_covs, mmlu_covs = [], [], []
        for lid in range(40):
            topk = cal_counts[lid].topk(K).indices
            cal_covs.append(cal_counts[lid, topk].sum().item() / cal_counts[lid].sum().item())
            val_covs.append(val_counts[lid, topk].sum().item() / val_counts[lid].sum().item())
            mmlu_covs.append(mmlu_counts[lid, topk].sum().item() / mmlu_counts[lid].sum().item())
        print(f"Static Top-{K:3d}/384 ({100*K/384:4.1f}% experts): "
              f"cal_hit={100*np.mean(cal_covs):5.2f}% | heldout_wiki_hit={100*np.mean(val_covs):5.2f}% | "
              f"heldout_mmlu_hit={100*np.mean(mmlu_covs):5.2f}% (layer min={100*min(mmlu_covs):.1f}%, max={100*max(mmlu_covs):.1f}%)", flush=True)

    # Layer-by-layer skew at K=144 (37.5%, ~110GB budget if pure pruning)
    print("\nPer-layer Static Top-144 (37.5%) held-out MMLU hit rate & effective entropy:")
    layer_hits_144 = []
    for lid in range(40):
        p = cal_counts[lid].float()
        p = p / p.sum().clamp(min=1)
        ent = -(p * (p.clamp(min=1e-12)).log()).sum().item()
        eff_n = math.exp(ent)
        topk = cal_counts[lid].topk(144).indices
        h_m = mmlu_counts[lid, topk].sum().item() / mmlu_counts[lid].sum().item()
        layer_hits_144.append((lid, h_m, eff_n))
        if lid in [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 38, 39]:
            print(f"  L{lid:02d}: top144_mmlu_hit={100*h_m:5.2f}% | eff_experts(exp(H))={eff_n:5.1f}/384 | top10_share={100*p.topk(10).values.sum():.1f}%", flush=True)

    # Working-set growth & LRU simulation over the 6,144 held-out tokens (val + mmlu)
    print("\nWorking-set growth & Dynamic LRU simulation (across 6,144 held-out tokens = wiki + mmlu):", flush=True)
    for lid in PROBE_LAYERS:
        tr = torch.cat(lru_trace[lid], dim=0).numpy()  # [T, 6]
        ws = {}
        for t in [16, 64, 256, 1024, 2048, 4096, len(tr)]:
            ws[t] = len(set(tr[:t].reshape(-1).tolist()))
        lru_res = {}
        for K in [128, 144, 192]:
            # Init LRU with top-K from calibration!
            init_k = cal_counts[lid].topk(K).indices.tolist()
            cache = OrderedDict((e, True) for e in reversed(init_k))
            hits = 0
            evicts = 0
            total = 0
            for row in tr:
                for e in row:
                    e = int(e)
                    total += 1
                    if e in cache:
                        hits += 1
                        cache.move_to_end(e)
                    else:
                        cache.popitem(last=False)
                        cache[e] = True
                        evicts += 1
            lru_res[K] = (100 * hits / total, evicts / len(tr))
        ws_str = " ".join(f"{t}t:{v}" for t, v in ws.items())
        lru_str = " | ".join(f"K={K}:hit={v[0]:.1f}%(ev/tok={v[1]:.2f})" for K, v in lru_res.items())
        print(f"  L{lid:02d} uniq_experts[{ws_str}] | LRU: {lru_str}", flush=True)

    # ==================== PART B: REAL ACTIVATION-SPACE COMPRESSION PROBE ====================
    print("\n================ PART B: REAL ACTIVATION-SPACE EXPERT RECONSTRUCTION ================", flush=True)
    act_results = {}

    for lid in PROBE_LAYERS:
        X_cal = torch.cat(probe_cal_x[lid], dim=0).to(DEVICE).float()      # [10240, 5120]
        I_cal = torch.cat(probe_cal_idx[lid], dim=0).to(DEVICE).long()     # [10240, 6]
        X_val = torch.cat(probe_val_x[lid], dim=0).to(DEVICE).float()      # [3072, 5120]
        I_val = torch.cat(probe_val_idx[lid], dim=0).to(DEVICE).long()     # [3072, 6]

        # 1. Layer-level activation covariance & effective rank!
        C_layer = (X_cal.t() @ X_cal) / X_cal.size(0)
        eig_x = torch.linalg.eigvalsh(C_layer).flip(0).clamp(min=0)
        cum_x = eig_x.cumsum(0) / eig_x.sum()
        dim90 = (cum_x >= 0.90).nonzero()[0].item() + 1
        dim95 = (cum_x >= 0.95).nonzero()[0].item() + 1
        dim99 = (cum_x >= 0.99).nonzero()[0].item() + 1
        # Regularized Cholesky factor L for layer-level SVD-LLM (C_layer + damp*I = L L^T)
        damp = 0.01 * eig_x.mean()
        L_layer = torch.linalg.cholesky(C_layer + damp * torch.eye(5120, device=DEVICE))
        L_layer_inv = torch.linalg.solve_triangular(L_layer, torch.eye(5120, device=DEVICE), upper=False)

        # Router cosine matrix
        gate_w = model.layers[lid].ffn.gate.weight.detach().float()
        gn = F.normalize(gate_w, dim=1)
        g_sim = gn @ gn.t()
        g_sim.fill_diagonal_(-1.0)

        # Hot set = Top-144 by cal_counts; pick 12 cold experts (ranks 180..320) that have >=20 val tokens and >=60 cal tokens!
        order = cal_counts[lid].argsort(descending=True).tolist()
        hot_set = set(order[:144])
        hot_list = order[:144]
        cold_candidates = [e for e in order[150:350] if (I_val == e).any(dim=1).sum().item() >= 15 and (I_cal == e).any(dim=1).sum().item() >= 50]
        test_cold = cold_candidates[:10]

        bank = model._banks[lid]
        def get_dequant(e):
            w1_w, w1_s, w2_w, w2_s, w3_w, w3_s = bank.get_expert_fp4_on_dev0(e)
            return (
                dequant_fp4_gpu(w1_w, w1_s, fp4_table),
                dequant_fp4_gpu(w2_w, w2_s, fp4_table),
                dequant_fp4_gpu(w3_w, w3_s, fp4_table),
            )

        errs = {k: [] for k in [
            "skip_zero",
            "remap_router_hot",
            "remap_router_alpha",
            "remap_best_func_hot",
            "weight_svd_r128", "weight_svd_r256", "weight_svd_r512",
            "svdllm_layer_r128", "svdllm_layer_r256", "svdllm_layer_r512",
            "svdllm_exp_r128", "svdllm_exp_r256",
            "out_lin_lora_r64", "out_lin_lora_r128", "out_lin_lora_r256",
            "base_plus_out_lora_r128",
            "act_prune_512", "act_prune_768", "act_prune_1152",
            "1bit_g32", "1bit_had_g32",
            "1.58bit_g32", "1.58bit_had_g32",
            "2bit_lm_g32", "2bit_lm_had_g32", "2bit_lm_had_g128",
            "3bit_asym_g32",
        ]}
        cos_stats = {"remap_router": [], "remap_best_func": [], "svdllm_r256": [], "1.58bit_had": [], "2bit_lm_had": []}

        for e in test_cold:
            mask_c = (I_cal == e).any(dim=1)
            mask_v = (I_val == e).any(dim=1)
            xc = X_cal[mask_c]  # [Nc, 5120]
            xv = X_val[mask_v]  # [Nv, 5120]
            W1, W2, W3 = get_dequant(e)
            yc_ref = swiglu(xc, W1, W2, W3)
            yv_ref = swiglu(xv, W1, W2, W3)
            yv_norm = yv_ref.norm().item() + 1e-12

            errs["skip_zero"].append(1.0)

            # Nearest HOT base expert by router similarity
            hot_t = torch.tensor(hot_list, device=DEVICE)
            best_pos = g_sim[e, hot_t].argmax().item()
            b_r = hot_list[best_pos]
            W1b, W2b, W3b = get_dequant(b_r)
            yc_b = swiglu(xc, W1b, W2b, W3b)
            yv_b = swiglu(xv, W1b, W2b, W3b)
            errs["remap_router_hot"].append((yv_ref - yv_b).norm().item() / yv_norm)
            cos_stats["remap_router"].append(F.cosine_similarity(yv_ref.flatten(), yv_b.flatten(), dim=0).item())
            alpha_b = (yc_ref * yc_b).sum() / (yc_b.pow(2).sum() + 1e-12)
            errs["remap_router_alpha"].append((yv_ref - alpha_b * yv_b).norm().item() / yv_norm)

            # Check top-16 router-nearest hot experts to find BEST functional match on cal set!
            top16_hot = hot_t[g_sim[e, hot_t].topk(16).indices].tolist()
            best_f_err = 1e9
            best_f_yv = None
            best_f_yc = None
            for cand in top16_hot:
                c1, c2, c3 = get_dequant(cand)
                ycc = swiglu(xc, c1, c2, c3)
                al = (yc_ref * ycc).sum() / (ycc.pow(2).sum() + 1e-12)
                er = (yc_ref - al * ycc).norm().item()
                if er < best_f_err:
                    best_f_err = er
                    best_f_yc = al * ycc
                    best_f_yv = al * swiglu(xv, c1, c2, c3)
            errs["remap_best_func_hot"].append((yv_ref - best_f_yv).norm().item() / yv_norm)
            cos_stats["remap_best_func"].append(F.cosine_similarity(yv_ref.flatten(), best_f_yv.flatten(), dim=0).item())

            # Pure weight SVD (r=128, 256, 512)
            U1, S1, Vh1 = torch.linalg.svd(W1, full_matrices=False)
            U2, S2, Vh2 = torch.linalg.svd(W2, full_matrices=False)
            U3, S3, Vh3 = torch.linalg.svd(W3, full_matrices=False)
            for r in [128, 256, 512]:
                w1r = (U1[:, :r] * S1[:r]) @ Vh1[:r, :]
                w2r = (U2[:, :r] * S2[:r]) @ Vh2[:r, :]
                w3r = (U3[:, :r] * S3[:r]) @ Vh3[:r, :]
                errs[f"weight_svd_r{r}"].append((yv_ref - swiglu(xv, w1r, w2r, w3r)).norm().item() / yv_norm)

            # Activation-Weighted SVD-LLM (Layer covariance for W1/W3, real intermediate h_cal covariance for W2!)
            hc_ref = F.silu(F.linear(xc, W1).clamp(max=10.0)) * F.linear(xc, W3).clamp(min=-10.0, max=10.0)
            Ch = (hc_ref.t() @ hc_ref) / max(hc_ref.size(0), 1)
            eig_h = torch.linalg.eigvalsh(Ch).clamp(min=0)
            Lh = torch.linalg.cholesky(Ch + (0.05 * eig_h.mean() + 1e-4) * torch.eye(2304, device=DEVICE))
            Lh_inv = torch.linalg.solve_triangular(Lh, torch.eye(2304, device=DEVICE), upper=False)
            U1l, S1l, Vh1l = torch.linalg.svd(W1 @ L_layer, full_matrices=False)
            U3l, S3l, Vh3l = torch.linalg.svd(W3 @ L_layer, full_matrices=False)
            U2l, S2l, Vh2l = torch.linalg.svd(W2 @ Lh, full_matrices=False)
            for r in [128, 256, 512]:
                w1l = ((U1l[:, :r] * S1l[:r]) @ Vh1l[:r, :]) @ L_layer_inv
                w3l = ((U3l[:, :r] * S3l[:r]) @ Vh3l[:r, :]) @ L_layer_inv
                w2l = ((U2l[:, :r] * S2l[:r]) @ Vh2l[:r, :]) @ Lh_inv
                y_sl = swiglu(xv, w1l, w2l, w3l)
                errs[f"svdllm_layer_r{r}"].append((yv_ref - y_sl).norm().item() / yv_norm)
                if r == 256:
                    cos_stats["svdllm_r256"].append(F.cosine_similarity(yv_ref.flatten(), y_sl.flatten(), dim=0).item())

            # Expert-specific whitened SVD-LLM (uses expert e's own routed inputs xc!)
            Ce = (xc.t() @ xc) / xc.size(0)
            Ce_blend = 0.7 * Ce + 0.3 * C_layer
            Le = torch.linalg.cholesky(Ce_blend + damp * torch.eye(5120, device=DEVICE))
            Le_inv = torch.linalg.solve_triangular(Le, torch.eye(5120, device=DEVICE), upper=False)
            U1e, S1e, Vh1e = torch.linalg.svd(W1 @ Le, full_matrices=False)
            U3e, S3e, Vh3e = torch.linalg.svd(W3 @ Le, full_matrices=False)
            for r in [128, 256]:
                w1e = ((U1e[:, :r] * S1e[:r]) @ Vh1e[:r, :]) @ Le_inv
                w3e = ((U3e[:, :r] * S3e[:r]) @ Vh3e[:r, :]) @ Le_inv
                w2e = ((U2l[:, :r] * S2l[:r]) @ Vh2l[:r, :]) @ Lh_inv
                errs[f"svdllm_exp_r{r}"].append((yv_ref - swiglu(xv, w1e, w2e, w3e)).norm().item() / yv_norm)

            # Direct Functional Linear Low-Rank Surrogate: fit y_e(x) ≈ x @ M (rank-r ridge regression on xc!)
            # AND Base + Functional Linear Low-Rank Residual: y_e(x) ≈ alpha*y_b(x) + x @ M_res!
            # Solve ridge: M = (X^T X + lam I)^{-1} X^T Y via dual/SVD when Nc < 5120!
            lam = 10.0 * (xc.pow(2).mean() * 5120 / xc.size(0))
            # Using dual Woodbury: M = X^T (X X^T + lam I)^{-1} Y
            K_xc = xc @ xc.t() + lam * torch.eye(xc.size(0), device=DEVICE)
            # Direct surrogate
            A_dual = torch.linalg.solve(K_xc, yc_ref)
            M_full = xc.t() @ A_dual  # [5120, 5120]
            # Wait: rank of M_full is at most Nc! For r <= Nc, take top-r SVD of M_full
            Um, Sm, Vhm = torch.linalg.svd(M_full, full_matrices=False)
            for r in [64, 128, 256]:
                rr = min(r, len(Sm))
                Mr = (Um[:, :rr] * Sm[:rr]) @ Vhm[:rr, :]
                errs[f"out_lin_lora_r{r}"].append((yv_ref - xv @ Mr).norm().item() / yv_norm)
            # Base + residual linear surrogate
            A_res = torch.linalg.solve(K_xc, yc_ref - best_f_yc)
            M_res = xc.t() @ A_res
            Ur, Sr, Vhr = torch.linalg.svd(M_res, full_matrices=False)
            rr = min(128, len(Sr))
            Mr128 = (Ur[:, :rr] * Sr[:rr]) @ Vhr[:rr, :]
            errs["base_plus_out_lora_r128"].append((yv_ref - (best_f_yv + xv @ Mr128)).norm().item() / yv_norm)

            # Activation-Importance SwiGLU Neuron Pruning (real E[|h_i|] * ||w2[:,i]||!)
            n_imp = hc_ref.abs().mean(dim=0) * W2.norm(dim=0)
            for m in [512, 768, 1152]:
                topm = n_imp.topk(m).indices
                mk = torch.zeros(2304, device=DEVICE)
                mk[topm] = 1.0
                errs[f"act_prune_{m}"].append((yv_ref - swiglu(xv, W1 * mk[:, None], W2 * mk[None, :], W3 * mk[:, None])).norm().item() / yv_norm)

            # Ultra-low-bit Quantization on REAL activations!
            for qname, qm, gs, had in [
                ("1bit_g32", "1bit", 32, False),
                ("1bit_had_g32", "1bit", 32, True),
                ("1.58bit_g32", "1.58bit", 32, False),
                ("1.58bit_had_g32", "1.58bit", 32, True),
                ("2bit_lm_g32", "2bit_lm", 32, False),
                ("2bit_lm_had_g32", "2bit_lm", 32, True),
                ("2bit_lm_had_g128", "2bit_lm", 128, True),
                ("3bit_asym_g32", "3bit_asym", 32, False),
            ]:
                q1 = quant_mat(W1, qm, gs, had)
                q2 = quant_mat(W2, qm, gs, had)
                q3 = quant_mat(W3, qm, gs, had)
                yq = swiglu(xv, q1, q2, q3)
                errs[qname].append((yv_ref - yq).norm().item() / yv_norm)
                if qname == "1.58bit_had_g32":
                    cos_stats["1.58bit_had"].append(F.cosine_similarity(yv_ref.flatten(), yq.flatten(), dim=0).item())
                elif qname == "2bit_lm_had_g32":
                    cos_stats["2bit_lm_had"].append(F.cosine_similarity(yv_ref.flatten(), yq.flatten(), dim=0).item())

        mean_errs = {k: float(np.mean(v)) for k, v in errs.items()}
        mean_cos = {k: float(np.mean(v)) for k, v in cos_stats.items()}
        act_results[lid] = {"dim90": dim90, "dim95": dim95, "dim99": dim99, "errs": mean_errs, "cos": mean_cos}
        print(f"\n--- Layer {lid:02d} (n_cold={len(test_cold)} | X eff_dim: 90%={dim90}, 95%={dim95}, 99%={dim99} / 5120) ---", flush=True)
        print(f"  Cosine sim vs exact: router_remap={mean_cos['remap_router']:.3f} | best_func_remap={mean_cos['remap_best_func']:.3f} | svdllm_r256={mean_cos['svdllm_r256']:.3f} | 1.58b_had={mean_cos['1.58bit_had']:.3f} | 2b_had={mean_cos['2bit_lm_had']:.3f}", flush=True)
        for grp, keys in [
            ("Skip/Remap", ["skip_zero", "remap_router_hot", "remap_router_alpha", "remap_best_func_hot"]),
            ("Weight-SVD", ["weight_svd_r128", "weight_svd_r256", "weight_svd_r512"]),
            ("SVD-LLM   ", ["svdllm_layer_r128", "svdllm_layer_r256", "svdllm_layer_r512", "svdllm_exp_r128", "svdllm_exp_r256"]),
            ("Out-LoRA  ", ["out_lin_lora_r64", "out_lin_lora_r128", "out_lin_lora_r256", "base_plus_out_lora_r128"]),
            ("Act-Prune ", ["act_prune_512", "act_prune_768", "act_prune_1152"]),
            ("Low-Bit Q ", ["1bit_g32", "1bit_had_g32", "1.58bit_g32", "1.58bit_had_g32", "2bit_lm_g32", "2bit_lm_had_g32", "2bit_lm_had_g128", "3bit_asym_g32"]),
        ]:
            print(f"  [{grp}] " + " | ".join(f"{k}={mean_errs[k]:.4f}" for k in keys), flush=True)

    with open(_os.path.join(_CFG_WORK_DIR, "step3_results.json"), "w") as f:
        json.dump(act_results, f, indent=2)
    print("\nDONE Step 3! Saved routing_stats.pt & step3_results.json", flush=True)

if __name__ == "__main__":
    main()
