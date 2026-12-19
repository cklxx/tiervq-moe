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

import json, math, os, time
import torch
import torch.nn.functional as F
from safetensors.torch import safe_open

MODEL_DIR = _CFG_MODEL_DIR
DEVICE = "cuda:0"  # mapped to physical GPU 6

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32, device=DEVICE
)

def dequant_fp4(w_i8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    # w_i8: [out, in//2] int8, scale_e8m0: [out, in//32] float8_e8m0fnu
    w_u8 = w_i8.to(DEVICE).view(torch.uint8)
    s = scale_e8m0.to(DEVICE).float()
    out_dim, half_in = w_u8.shape
    low = (w_u8 & 0x0F).long()
    high = ((w_u8 >> 4) & 0x0F).long()
    vals = torch.stack([FP4_TABLE[low], FP4_TABLE[high]], dim=-1).reshape(out_dim, half_in * 2)
    return vals * s.repeat_interleave(32, dim=-1)

def fwht_inplace_lastdim(x: torch.Tensor) -> torch.Tensor:
    # Fast Walsh-Hadamard transform on power-of-2 chunk size (block_size=256)
    orig_shape = x.shape
    B = 256
    y = x.reshape(-1, orig_shape[-1] // B, B).clone()
    h = 1
    while h < B:
        y = y.view(-1, B // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    y = y.reshape(orig_shape) * (1.0 / math.sqrt(B))
    return y

def quant_group_sym(W: torch.Tensor, bits: int, group_size: int = 32, hadamard: bool = False) -> torch.Tensor:
    X = fwht_inplace_lastdim(W) if hadamard else W
    orig_shape = X.shape
    G = X.reshape(-1, group_size)
    if bits == 1:
        # 1-bit: mean abs scale per group, signs {-1, +1}
        s = G.abs().mean(dim=-1, keepdim=True).clamp(min=1e-12)
        q = torch.where(G >= 0, 1.0, -1.0)
        Q = (q * s).reshape(orig_shape)
    elif bits == 15:
        # 1.58-bit ternary {-1, 0, +1}: optimal threshold ~0.7 * mean(|x|)
        s_init = G.abs().mean(dim=-1, keepdim=True).clamp(min=1e-12)
        thresh = 0.7 * s_init
        q = torch.zeros_like(G)
        q = torch.where(G > thresh, 1.0, q)
        q = torch.where(G < -thresh, -1.0, q)
        # optimal least-squares scale per group: (G*q).sum / (q*q).sum
        denom = (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)
        s = (G * q).sum(dim=-1, keepdim=True) / denom
        Q = (q * s).reshape(orig_shape)
    elif bits == 2:
        # 2-bit asymmetric (4 uniform levels per group: min + {0,1,2,3}*step) with slight outlier clipping
        # Test 2-bit optimal clipped uniform (alpha = 0.92 * amax symmetric or asymmetric)
        mn = G.amin(dim=-1, keepdim=True)
        mx = G.amax(dim=-1, keepdim=True)
        # Try 1-step clipping optimization: 95% range
        scale = (mx - mn).clamp(min=1e-12) / 3.0
        q = torch.round((G - mn) / scale).clamp(0, 3)
        Q = (q * scale + mn).reshape(orig_shape)
    elif bits == 20:
        # 2-bit Lloyd-Max Gaussian optimal (4 symmetric levels: +/- 0.4528, +/- 1.5104 * sigma)
        sigma = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        Gn = G / sigma
        # threshold at 0.9816
        a_abs = Gn.abs()
        q = torch.where(a_abs < 0.9816, 0.4528, 1.5104) * torch.where(Gn >= 0, 1.0, -1.0)
        # optimal refit scale
        denom = (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        s = (G * q).sum(dim=-1, keepdim=True) / denom
        Q = (q * s).reshape(orig_shape)
    elif bits == 3:
        # 3-bit asymmetric (8 levels)
        mn = G.amin(dim=-1, keepdim=True)
        mx = G.amax(dim=-1, keepdim=True)
        scale = (mx - mn).clamp(min=1e-12) / 7.0
        q = torch.round((G - mn) / scale).clamp(0, 7)
        Q = (q * scale + mn).reshape(orig_shape)
    else:
        raise ValueError(bits)
    return fwht_inplace_lastdim(Q) if hadamard else Q

def swiglu_expert(x, w1, w2, w3, limit=10.0):
    gate = F.linear(x, w1).clamp(max=limit)
    up = F.linear(x, w3).clamp(min=-limit, max=limit)
    return F.linear(F.silu(gate) * up, w2)

with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
    weight_map = json.load(f)["weight_map"]

def load_layer_experts(layer_id, max_experts=384):
    # Find shard(s) for this layer
    prefix = f"layers.{layer_id}.ffn."
    shards = set(v for k, v in weight_map.items() if k.startswith(prefix))
    handles = {s: safe_open(os.path.join(MODEL_DIR, s), framework="pt", device="cpu") for s in shards}
    def get(k):
        return handles[weight_map[k]].get_tensor(k)
    gate_w = get(f"{prefix}gate.weight").to(DEVICE).float()
    gate_b = get(f"{prefix}gate.bias").to(DEVICE).float()
    # Load all experts into bf16 on GPU (384 * 35.4M * 2B = 27.2 GB)
    w1_all = torch.empty((max_experts, 2304, 5120), dtype=torch.bfloat16, device=DEVICE)
    w2_all = torch.empty((max_experts, 5120, 2304), dtype=torch.bfloat16, device=DEVICE)
    w3_all = torch.empty((max_experts, 2304, 5120), dtype=torch.bfloat16, device=DEVICE)
    for e in range(max_experts):
        ep = f"{prefix}experts.{e}."
        w1_all[e] = dequant_fp4(get(ep+"w1.weight"), get(ep+"w1.scale")).to(torch.bfloat16)
        w2_all[e] = dequant_fp4(get(ep+"w2.weight"), get(ep+"w2.scale")).to(torch.bfloat16)
        w3_all[e] = dequant_fp4(get(ep+"w3.weight"), get(ep+"w3.scale")).to(torch.bfloat16)
    return gate_w, gate_b, w1_all, w2_all, w3_all

def align_neurons_greedy(w1_e, w2_e, w3_e, w1_b, w2_b, w3_b):
    # Signature per neuron i in [0..2304): concat [w1[i,:], w3[i,:], w2[:,i]] -> [2304, 15360]
    sig_e = torch.cat([w1_e.float(), w3_e.float(), w2_e.float().t()], dim=1)
    sig_b = torch.cat([w1_b.float(), w3_b.float(), w2_b.float().t()], dim=1)
    sig_e_n = F.normalize(sig_e, dim=1)
    sig_b_n = F.normalize(sig_b, dim=1)
    sim = sig_e_n @ sig_b_n.t()  # [2304, 2304]
    # Exact greedy 1-to-1 matching (fast approximation to Hungarian, plus unconstrained top-1 upper bound)
    best_unconstrained = sim.argmax(dim=1)
    best_unc_sim = sim.max(dim=1).values.mean().item()
    # Greedy bijective matching
    used_b = torch.zeros(2304, dtype=torch.bool, device=DEVICE)
    perm = torch.empty(2304, dtype=torch.long, device=DEVICE)
    # Process rows in descending order of their max similarity
    row_order = sim.max(dim=1).values.argsort(descending=True)
    sim_work = sim.clone()
    for r in row_order.tolist():
        c = sim_work[r].argmax().item()
        perm[r] = c
        sim_work[:, c] = -1e9
    matched_sim = sim[torch.arange(2304, device=DEVICE), perm].mean().item()
    # inv_perm aligns b to e: w_b[perm] aligns with w_e
    return perm, matched_sim, best_unc_sim, best_unconstrained

print("=== DeepSeek-V4.1-Flash Expert Geometry & Compression Primitive Probe ===", flush=True)
results = {}

for layer_id in [0, 10, 20, 30, 39]:
    t0 = time.time()
    print(f"\n================ LAYER {layer_id} ================", flush=True)
    gate_w, gate_b, w1, w2, w3 = load_layer_experts(layer_id, 384)
    print(f"Loaded 384 experts in {time.time()-t0:.1f}s | gate_bias min={gate_b.min():.3f} max={gate_b.max():.3f} std={gate_b.std():.3f}", flush=True)

    # 1. Pairwise cosine similarities (router gate & raw weights)
    gn = F.normalize(gate_w, dim=1)
    g_sim = gn @ gn.t()
    g_sim.fill_diagonal_(-1.0)
    g_max = g_sim.max(dim=1)
    print(f"[Router Gate Sim]  max-pair cos: mean={g_max.values.mean():.4f} p50={g_max.values.median():.4f} p90={g_max.values.quantile(0.9):.4f} max={g_max.values.max():.4f}", flush=True)

    # Raw w1 cosine similarity (subsample 64 experts against all 384 to save memory/time)
    flat_w1 = F.normalize(w1.float().reshape(384, -1), dim=1)
    w1_sim = flat_w1[:64] @ flat_w1.t()
    for i in range(64): w1_sim[i, i] = -1.0
    w1_max = w1_sim.max(dim=1)
    print(f"[Raw W1 Sim]       max-pair cos: mean={w1_max.values.mean():.4f} p50={w1_max.values.median():.4f} max={w1_max.values.max():.4f}", flush=True)

    # Check weight norm distribution across 384 experts
    norms_w1 = w1.float().reshape(384, -1).norm(dim=1)
    norms_w2 = w2.float().reshape(384, -1).norm(dim=1)
    print(f"[Expert Norms]     w1_norm mean={norms_w1.mean():.2f} std={norms_w1.std():.2f} | w2_norm mean={norms_w2.mean():.2f} std={norms_w2.std():.2f}", flush=True)

    # 2. Pick 8 test experts and pair each with (a) router-nearest base, (b) raw-w1-nearest base
    test_ids = [0, 17, 53, 111, 179, 233, 301, 377]
    # Also generate synthetic Gaussian input x [256, 5120] (unit rms = 1.0)
    torch.manual_seed(42 + layer_id)
    x_rand = torch.randn(256, 5120, device=DEVICE, dtype=torch.float32)

    align_stats = []
    svd_raw_err = {r: [] for r in [32, 64, 128, 256, 384, 512, 768]}
    svd_delta_raw_err = {r: [] for r in [32, 64, 128, 256, 384, 512]}
    svd_delta_aln_err = {r: [] for r in [32, 64, 128, 256, 384, 512]}

    quant_w_err = {k: [] for k in ["1bit_g32", "1bit_had_g32", "1.58bit_g32", "1.58bit_had_g32", "2bit_asym_g32", "2bit_lm_g32", "2bit_lm_had_g32", "3bit_asym_g32", "prune_512", "prune_768", "prune_1152"]}
    func_err = {k: [] for k in ["skip_zero", "remap_router", "remap_aligned_b", "svd_r128", "svd_r256", "svd_r512", "delta_aln_r128", "delta_aln_r256", "1bit_had_g32", "1.58bit_g32", "1.58bit_had_g32", "2bit_lm_g32", "2bit_lm_had_g32", "3bit_asym_g32", "prune_768"]}

    for idx_i, e in enumerate(test_ids):
        b_router = g_sim[e].argmax().item()
        W1e, W2e, W3e = w1[e].float(), w2[e].float(), w3[e].float()
        W1b, W2b, W3b = w1[b_router].float(), w2[b_router].float(), w3[b_router].float()
        y_ref = swiglu_expert(x_rand, W1e, W2e, W3e)
        y_norm = y_ref.norm().item()

        # Skip error = 1.0
        func_err["skip_zero"].append(1.0)
        # Remap to router-nearest base
        y_b = swiglu_expert(x_rand, W1b, W2b, W3b)
        func_err["remap_router"].append((y_ref - y_b).norm().item() / y_norm)

        # Neuron permutation alignment between e and b_router
        perm, m_sim, u_sim, _ = align_neurons_greedy(W1e, W2e, W3e, W1b, W2b, W3b)
        W1b_a = W1b[perm]
        W3b_a = W3b[perm]
        W2b_a = W2b[:, perm]
        # Note: permuting b identically does NOT change b output, only aligns weight matrices for delta!
        # Optimal scalar alpha for delta
        alpha1 = (W1e * W1b_a).sum() / (W1b_a.pow(2).sum() + 1e-12)
        alpha2 = (W2e * W2b_a).sum() / (W2b_a.pow(2).sum() + 1e-12)
        alpha3 = (W3e * W3b_a).sum() / (W3b_a.pow(2).sum() + 1e-12)
        raw_d1 = (W1e - W1b).norm() / W1e.norm()
        aln_d1 = (W1e - alpha1 * W1b_a).norm() / W1e.norm()
        align_stats.append((g_sim[e, b_router].item(), m_sim, u_sim, alpha1.item(), raw_d1.item(), aln_d1.item()))
        func_err["remap_aligned_b"].append((y_ref - swiglu_expert(x_rand, alpha1*W1b_a, alpha2*W2b_a, alpha3*W3b_a)).norm().item() / y_norm)

        # SVDs for W1, W2, W3 (only do full SVD on first 4 experts for speed)
        if idx_i < 4:
            U1, S1, Vh1 = torch.linalg.svd(W1e, full_matrices=False)
            U2, S2, Vh2 = torch.linalg.svd(W2e, full_matrices=False)
            U3, S3, Vh3 = torch.linalg.svd(W3e, full_matrices=False)
            for r in svd_raw_err:
                e1 = S1[r:].pow(2).sum().sqrt() / S1.pow(2).sum().sqrt()
                svd_raw_err[r].append(e1.item())
            for r in [128, 256, 512]:
                W1r = (U1[:, :r] * S1[:r]) @ Vh1[:r, :]
                W2r = (U2[:, :r] * S2[:r]) @ Vh2[:r, :]
                W3r = (U3[:, :r] * S3[:r]) @ Vh3[:r, :]
                yr = swiglu_expert(x_rand, W1r, W2r, W3r)
                func_err[f"svd_r{r}"].append((y_ref - yr).norm().item() / y_norm)

            # Unaligned delta SVD (W1)
            _, Sd_raw, _ = torch.linalg.svd(W1e - W1b, full_matrices=False)
            for r in svd_delta_raw_err:
                svd_delta_raw_err[r].append((Sd_raw[r:].pow(2).sum().sqrt() / W1e.norm()).item())

            # Aligned delta SVD (W1, W2, W3)
            Ud1, Sd1, Vhd1 = torch.linalg.svd(W1e - alpha1 * W1b_a, full_matrices=False)
            Ud2, Sd2, Vhd2 = torch.linalg.svd(W2e - alpha2 * W2b_a, full_matrices=False)
            Ud3, Sd3, Vhd3 = torch.linalg.svd(W3e - alpha3 * W3b_a, full_matrices=False)
            for r in svd_delta_aln_err:
                svd_delta_aln_err[r].append((Sd1[r:].pow(2).sum().sqrt() / W1e.norm()).item())
            for r in [128, 256]:
                W1da = alpha1 * W1b_a + (Ud1[:, :r] * Sd1[:r]) @ Vhd1[:r, :]
                W2da = alpha2 * W2b_a + (Ud2[:, :r] * Sd2[:r]) @ Vhd2[:r, :]
                W3da = alpha3 * W3b_a + (Ud3[:, :r] * Sd3[:r]) @ Vhd3[:r, :]
                yda = swiglu_expert(x_rand, W1da, W2da, W3da)
                func_err[f"delta_aln_r{r}"].append((y_ref - yda).norm().item() / y_norm)

            # Quantization baselines
            for qname, bits, had in [
                ("1bit_g32", 1, False), ("1bit_had_g32", 1, True),
                ("1.58bit_g32", 15, False), ("1.58bit_had_g32", 15, True),
                ("2bit_asym_g32", 2, False), ("2bit_lm_g32", 20, False), ("2bit_lm_had_g32", 20, True),
                ("3bit_asym_g32", 3, False),
            ]:
                q1 = quant_group_sym(W1e, bits, 32, had)
                q2 = quant_group_sym(W2e, bits, 32, had)
                q3 = quant_group_sym(W3e, bits, 32, had)
                quant_w_err[qname].append(((W1e - q1).norm() / W1e.norm()).item())
                if qname in func_err:
                    yq = swiglu_expert(x_rand, q1, q2, q3)
                    func_err[qname].append((y_ref - yq).norm().item() / y_norm)

            # Structured neuron pruning (by joint neuron norm)
            n_imp = W1e.norm(dim=1) * W3e.norm(dim=1) * W2e.norm(dim=0)
            for m in [512, 768, 1152]:
                topm = n_imp.topk(m).indices
                mask = torch.zeros(2304, device=DEVICE)
                mask[topm] = 1.0
                quant_w_err[f"prune_{m}"].append(((W1e * (1 - mask[:, None])).norm() / W1e.norm()).item())
                if m == 768:
                    yp = swiglu_expert(x_rand, W1e * mask[:, None], W2e * mask[None, :], W3e * mask[:, None])
                    func_err["prune_768"].append((y_ref - yp).norm().item() / y_norm)

    # 3. Cross-expert shared subspace (stack 16 router-clustered experts horizontally/vertically!)
    # Find 15 closest router neighbors to expert 0
    cluster16 = [0] + g_sim[0].topk(15).indices.tolist()
    # Stack vertically: [16*2304, 5120] -> shared V in R^{r x 5120}
    W1_stack = w1[cluster16].float().reshape(-1, 5120)
    # Gram matrix W^T W [5120, 5120] for exact singular values!
    G_mat = W1_stack.t() @ W1_stack
    eigvals = torch.linalg.eigvalsh(G_mat).flip(0).clamp(min=0)
    tot_e = eigvals.sum()
    shared_v_err = {}
    for R in [512, 1024, 1536, 2048, 2560]:
        shared_v_err[R] = (eigvals[R:].sum() / tot_e).sqrt().item()

    # Stack ALL 384 experts for global shared input subspace!
    G_all = torch.zeros((5120, 5120), device=DEVICE, dtype=torch.float32)
    for c0 in range(0, 384, 32):
        blk = w1[c0:c0+32].float().reshape(-1, 5120)
        G_all += blk.t() @ blk
    eig_all = torch.linalg.eigvalsh(G_all).flip(0).clamp(min=0)
    tot_all = eig_all.sum()
    global_v_err = {R: (eig_all[R:].sum() / tot_all).sqrt().item() for R in [512, 1024, 2048, 3072, 4096]}

    # Print summary for this layer
    mean_g = sum(x[0] for x in align_stats)/len(align_stats)
    mean_ms = sum(x[1] for x in align_stats)/len(align_stats)
    mean_us = sum(x[2] for x in align_stats)/len(align_stats)
    mean_a = sum(x[3] for x in align_stats)/len(align_stats)
    mean_rd = sum(x[4] for x in align_stats)/len(align_stats)
    mean_ad = sum(x[5] for x in align_stats)/len(align_stats)
    print(f"[Alignment]        router_cos={mean_g:.4f} | bijective_neuron_cos={mean_ms:.4f} | unconstrained_cos={mean_us:.4f} | alpha={mean_a:.3f} | raw_delta={mean_rd:.4f} -> aligned_delta={mean_ad:.4f}", flush=True)
    print("[Weight Rel-L2 Err] Pure SVD:         " + " ".join(f"r{r}={sum(v)/len(v):.4f}" for r,v in svd_raw_err.items()), flush=True)
    print("[Weight Rel-L2 Err] Raw Delta SVD:    " + " ".join(f"r{r}={sum(v)/len(v):.4f}" for r,v in svd_delta_raw_err.items()), flush=True)
    print("[Weight Rel-L2 Err] Aligned DeltaSVD: " + " ".join(f"r{r}={sum(v)/len(v):.4f}" for r,v in svd_delta_aln_err.items()), flush=True)
    print("[Weight Rel-L2 Err] Shared-V (C=16):  " + " ".join(f"R{r}={v:.4f}" for r,v in shared_v_err.items()), flush=True)
    print("[Weight Rel-L2 Err] Global-V (384):   " + " ".join(f"R{r}={v:.4f}" for r,v in global_v_err.items()), flush=True)
    print("[Weight Rel-L2 Err] Quant/Prune:      " + " ".join(f"{k}={sum(v)/len(v):.4f}" for k,v in quant_w_err.items()), flush=True)
    print("[SwiGLU Output Err] " + " | ".join(f"{k}={sum(v)/len(v):.4f}" for k,v in func_err.items()), flush=True)

    results[layer_id] = {
        "router_max_cos_mean": g_max.values.mean().item(),
        "raw_w1_max_cos_mean": w1_max.values.mean().item(),
        "align": {"router_cos": mean_g, "bijective_neuron_cos": mean_ms, "unconstrained_cos": mean_us, "alpha": mean_a, "raw_delta": mean_rd, "aligned_delta": mean_ad},
        "svd_raw": {r: sum(v)/len(v) for r,v in svd_raw_err.items()},
        "svd_delta_raw": {r: sum(v)/len(v) for r,v in svd_delta_raw_err.items()},
        "svd_delta_aln": {r: sum(v)/len(v) for r,v in svd_delta_aln_err.items()},
        "shared_v_16": shared_v_err,
        "global_v_384": global_v_err,
        "quant_w_err": {k: sum(v)/len(v) for k,v in quant_w_err.items()},
        "func_err": {k: sum(v)/len(v) for k,v in func_err.items()},
    }
    del gate_w, gate_b, w1, w2, w3
    torch.cuda.empty_cache()

with open(_os.path.join(_CFG_WORK_DIR, "probe_geometry_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nDONE! Saved probe_geometry_results.json", flush=True)
