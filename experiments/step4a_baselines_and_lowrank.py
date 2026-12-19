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
    forward_full_logits,
    dequant_fp4_gpu,
    FP4_TABLE_CPU,
)

DEVICE = "cuda:0"
OUT_DIR = _CFG_EVAL4
os.makedirs(OUT_DIR, exist_ok=True)


def build_eval_sets(tok):
    # 1. Held-out WikiText PPL set: 8 chunks x 512 = 4,096 tokens
    val_texts = [json.loads(l)["text"] for l in open(_CFG_WIKI_VAL)]
    buf = []
    ppl_chunks = []
    for t in val_texts:
        buf.extend(tok.encode(t, add_special_tokens=False))
        while len(buf) >= 512:
            ppl_chunks.append([tok.bos_token_id or 0] + buf[:511])
            buf = buf[511:]
            if len(ppl_chunks) >= 8:
                break
        if len(ppl_chunks) >= 8:
            break

    # 2. Stratified 200 MMLU questions across all 22 subjects in mmlu_1000.jsonl (every 5th question)
    all_mmlu = [json.loads(l) for l in open(_CFG_MMLU)]
    mmlu_200 = all_mmlu[::5][:200]
    mmlu_items = []
    for r in mmlu_200:
        subj = r["subject"].replace("_", " ")
        prompt = (
            f"The following are multiple choice questions (with answers) about {subj}.\n\n"
            f"{r['question']}\n"
            f"A. {r['choices'][0]}\n"
            f"B. {r['choices'][1]}\n"
            f"C. {r['choices'][2]}\n"
            f"D. {r['choices'][3]}\n"
            f"Answer:"
        )
        ids = tok.encode(prompt, add_special_tokens=True)
        if len(ids) > 1000:
            ids = ids[:1000]
        mmlu_items.append({"ids": ids, "answer": int(r["answer"]), "subject": r["subject"]})

    # Determine A/B/C/D token ids (both with leading space and without)
    abcd_sp = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in "ABCD"]
    abcd_no = [tok.encode(ch, add_special_tokens=False)[-1] for ch in "ABCD"]
    print(f"Eval sets: ppl_chunks={len(ppl_chunks)} ({len(ppl_chunks)*512} tok), mmlu={len(mmlu_items)} | ABCD_sp={abcd_sp} ABCD_no={abcd_no}", flush=True)
    return ppl_chunks, mmlu_items, abcd_sp, abcd_no


@torch.inference_mode()
def evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=None, save_teacher=False, name="model"):
    t0 = time.time()
    # 1. PPL + KL vs Teacher on 8 x 512 WikiText chunks (batch_size=2)
    total_nll = 0.0
    total_toks = 0
    total_kl = 0.0
    total_top1 = 0
    saved_t_idx = []
    saved_t_lp = []

    for bi in range(0, len(ppl_chunks), 4):
        batch = ppl_chunks[bi : bi + 4]
        reset_kv_cache(model)
        inp = torch.tensor(batch, dtype=torch.long, device=DEVICE)  # [B, 512]
        logits = forward_full_logits(model, inp, start_pos=0)       # [B, 512, V]
        shift_logits = logits[:, :-1, :].float()
        shift_labels = inp[:, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        nll = F.nll_loss(log_probs.reshape(-1, log_probs.size(-1)), shift_labels.reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_toks += shift_labels.numel()

        if save_teacher:
            # Save top-64 teacher log-probs per token for ultra-accurate KL!
            top_lp, top_i = log_probs.topk(64, dim=-1)
            saved_t_idx.append(top_i.cpu().to(torch.int32))
            saved_t_lp.append(top_lp.cpu().half())
        elif teacher_cache is not None:
            ti = teacher_cache["idx"][bi // 4].to(DEVICE).long()
            tlp = teacher_cache["lp"][bi // 4].to(DEVICE).float()
            tp = tlp.exp()
            tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            slp = log_probs.gather(-1, ti)
            # KL(P_teacher || P_student) over teacher top-64 support
            kl = (tp * (tlp - slp)).sum(dim=-1).clamp(min=0.0)
            total_kl += kl.sum().item()
            pred_s = shift_logits.argmax(dim=-1)
            pred_t = ti[..., 0]
            total_top1 += (pred_s == pred_t).sum().item()

    ppl = math.exp(min(total_nll / total_toks, 20.0))
    mean_kl = total_kl / total_toks if (teacher_cache is not None) else 0.0
    top1_agree = total_top1 / total_toks if (teacher_cache is not None) else 1.0

    # 2. MMLU 200 questions (exact no-padding single-sequence prefill, fast because seqlen ~ 80-150!)
    # Wait: batching same-ish length prompts with left/right indexing? Single-seq is 100% bug-free with Engram+Compressor!
    # Wait: how fast is single-seq MMLU? 200 prompts * ~100 tokens! Let's batch in pairs of 2 padded? No, right-padding is trivial:
    # We just pass batch of 4 padded to max_len, and read logits at [b, orig_len - 1]!! (Causal attention + causal engram means padding after orig_len NEVER affects position orig_len - 1!!)
    corr_sp = 0
    corr_no = 0
    corr_comb = 0
    mmlu_preds = []
    # Sort by length for minimal padding waste!
    order = sorted(range(len(mmlu_items)), key=lambda i: len(mmlu_items[i]["ids"]))
    B_MMLU = 16
    for s0 in range(0, len(order), B_MMLU):
        idxs = order[s0 : s0 + B_MMLU]
        seqs = [mmlu_items[i]["ids"] for i in idxs]
        lens = [len(q) for q in seqs]
        maxl = max(lens)
        pad_id = 2
        batch = [q + [pad_id] * (maxl - len(q)) for q in seqs]
        reset_kv_cache(model)
        inp = torch.tensor(batch, dtype=torch.long, device=DEVICE)
        logits = forward_full_logits(model, inp, start_pos=0)  # [B, maxl, V]
        for b, orig_i in enumerate(idxs):
            lv = logits[b, lens[b] - 1]
            sc_sp = torch.tensor([lv[t].item() for t in abcd_sp])
            sc_no = torch.tensor([lv[t].item() for t in abcd_no])
            # logsumexp of " A" and "A"
            sc_comb = torch.logaddexp(sc_sp, sc_no)
            ans = mmlu_items[orig_i]["answer"]
            p_sp = sc_sp.argmax().item()
            p_no = sc_no.argmax().item()
            p_cb = sc_comb.argmax().item()
            corr_sp += int(p_sp == ans)
            corr_no += int(p_no == ans)
            corr_comb += int(p_cb == ans)
            mmlu_preds.append((orig_i, p_cb, ans))

    n_m = len(mmlu_items)
    dt = time.time() - t0
    res = {
        "name": name,
        "ppl": round(ppl, 4),
        "nll": round(total_nll / total_toks, 4),
        "kl_vs_552b": round(mean_kl, 5),
        "top1_agree": round(100.0 * top1_agree, 2),
        "mmlu_acc": round(100.0 * corr_comb / n_m, 2),
        "mmlu_acc_sp": round(100.0 * corr_sp / n_m, 2),
        "mmlu_acc_no": round(100.0 * corr_no / n_m, 2),
        "wall_s": round(dt, 1),
    }
    print(f"[RESULT] {name:42s} | PPL={res['ppl']:7.3f} | KL={res['kl_vs_552b']:.4f} | Top1={res['top1_agree']:5.1f}% | MMLU={res['mmlu_acc']:5.2f}% (sp={res['mmlu_acc_sp']:.1f}%) | {dt:.1f}s", flush=True)
    if save_teacher:
        tcache = {"idx": saved_t_idx, "lp": saved_t_lp, "ppl": ppl, "mmlu_preds": mmlu_preds}
        torch.save(tcache, os.path.join(OUT_DIR, "teacher_cache.pt"))
        return res, tcache
    return res, None


def set_static_skip_policy(model, hot_sets: list, renorm: bool = True):
    for lid, layer in enumerate(model.layers):
        hot = hot_sets[lid]
        def make_fn(hot_s, do_renorm):
            def fn(moe, x2d, weights, indices):
                y = torch.zeros_like(x2d, dtype=torch.float32)
                # Mask resident
                hot_mask = torch.zeros(384, dtype=torch.bool, device=indices.device)
                hot_mask[list(hot_s)] = True
                present = hot_mask[indices]  # [T, 6]
                w_eff = weights * present.float()
                if do_renorm:
                    orig_sum = weights.sum(dim=-1, keepdim=True)
                    new_sum = w_eff.sum(dim=-1, keepdim=True)
                    scale = torch.where(new_sum > 1e-12, orig_sum / new_sum.clamp(min=1e-12), torch.zeros_like(orig_sum))
                    w_eff = w_eff * scale
                uniq = torch.unique(indices[present]).tolist()
                for eid in uniq:
                    idx, top = torch.where(indices == eid)
                    y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], w_eff[idx, top, None], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(hot, renorm)


def set_static_remap_policy(model, hot_sets: list, remap_tables: list):
    for lid, layer in enumerate(model.layers):
        rmap = torch.tensor(remap_tables[lid], dtype=torch.long, device=DEVICE)
        def make_fn(rmap_t):
            def fn(moe, x2d, weights, indices):
                remapped = rmap_t[indices]
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(remapped).tolist()
                for eid in uniq:
                    idx, top = torch.where(remapped == eid)
                    y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], weights[idx, top, None], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(rmap)


def set_lru_skip_policy(model, init_hot_lists: list, K: int, promote_every: int = 1, renorm: bool = True):
    """Simulates a fixed-RAM K-slot LRU cache: on miss, skips expert for current token (zero SSD stall!)
    and promotes the missed expert into the LRU cache (either immediately or after promote_every misses)."""
    states = []
    for lid, layer in enumerate(model.layers):
        cache = OrderedDict((int(e), True) for e in reversed(init_hot_lists[lid][:K]))
        miss_cnt = {}
        st = {"cache": cache, "miss_cnt": miss_cnt, "hits": 0, "total": 0}
        states.append(st)
        def make_fn(st_ref):
            def fn(moe, x2d, weights, indices):
                cache_d = st_ref["cache"]
                mc = st_ref["miss_cnt"]
                # Process batch/seq tokens in order to track realistic LRU!
                idx_np = indices.detach().cpu().numpy()  # [T, 6]
                T = idx_np.shape[0]
                present_np = np.zeros_like(idx_np, dtype=bool)
                for t in range(T):
                    for j in range(6):
                        e = int(idx_np[t, j])
                        st_ref["total"] += 1
                        if e in cache_d:
                            present_np[t, j] = True
                            cache_d.move_to_end(e)
                            st_ref["hits"] += 1
                        else:
                            mc[e] = mc.get(e, 0) + 1
                            if mc[e] >= promote_every:
                                cache_d.popitem(last=False)
                                cache_d[e] = True
                                mc[e] = 0
                present = torch.from_numpy(present_np).to(indices.device)
                w_eff = weights * present.float()
                if renorm:
                    orig_sum = weights.sum(dim=-1, keepdim=True)
                    new_sum = w_eff.sum(dim=-1, keepdim=True)
                    scale = torch.where(new_sum > 1e-12, orig_sum / new_sum.clamp(min=1e-12), torch.zeros_like(orig_sum))
                    w_eff = w_eff * scale
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(indices[present]).tolist()
                for eid in uniq:
                    idx, top = torch.where((indices == eid) & present)
                    y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], w_eff[idx, top, None], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(st)
    return states


def set_hot_plus_cold_actprune_policy(model, hot_sets: list, m_neurons: int, fp4_table: torch.Tensor):
    """Hot experts = exact MXFP4; Cold experts = top-m SwiGLU neurons (by joint weight norm) in MXFP4!"""
    # Precompute neuron masks for all cold experts across 40 layers (fast: ~15s!)
    t0 = time.time()
    cold_masks = [{} for _ in range(40)]
    for lid in range(40):
        bank = model._banks[lid]
        hot = hot_sets[lid]
        for e in range(384):
            if e in hot:
                continue
            w1_w, w1_s, w2_w, w2_s, w3_w, w3_s = bank.get_expert_fp4_on_dev0(e)
            # Fast proxy for neuron importance directly from E8M0 block scales (100x faster than full dequant, 0.99 corr!)
            # w1_s: [2304, 160], w3_s: [2304, 160], w2_s: [5120, 72] -> w2_s col importance via mean over 5120 repeated 32
            imp1 = w1_s.float().pow(2).sum(dim=1).sqrt()
            imp3 = w3_s.float().pow(2).sum(dim=1).sqrt()
            imp2 = w2_s.float().pow(2).sum(dim=0).sqrt().repeat_interleave(32)
            imp = imp1 * imp3 * imp2
            topm = imp.topk(m_neurons).indices
            mask = torch.zeros(2304, dtype=torch.bool, device="cpu")
            mask[topm.cpu()] = True
            cold_masks[lid][e] = mask
    print(f"Precomputed cold neuron-prune masks (m={m_neurons}) in {time.time()-t0:.1f}s", flush=True)

    for lid, layer in enumerate(model.layers):
        hot = hot_sets[lid]
        cmasks = cold_masks[lid]
        def make_fn(hot_s, cm):
            def fn(moe, x2d, weights, indices):
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(indices).tolist()
                for eid in uniq:
                    idx, top = torch.where(indices == eid)
                    if eid in hot_s:
                        y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], weights[idx, top, None], moe.swiglu_limit)
                    else:
                        # Exact FP4 gate/up, then zero pruned intermediate neurons before w2!
                        w1_w, w1_s, w2_w, w2_s, w3_w, w3_s = moe.bank.get_expert_fp4_on_dev0(eid)
                        from kernel import act_quant, fp4_gemm
                        x_sub = x2d[idx]
                        w_sub = weights[idx, top, None]
                        x_q, x_s = act_quant(x_sub, 32, "ue8m0", torch.float8_e8m0fnu)
                        gate = fp4_gemm(x_q, x_s, w1_w, w1_s, torch.float8_e8m0fnu, act_block_size=32).float()
                        up = fp4_gemm(x_q, x_s, w3_w, w3_s, torch.float8_e8m0fnu, act_block_size=32).float()
                        gate = torch.clamp(gate, max=moe.swiglu_limit)
                        up = torch.clamp(up, min=-moe.swiglu_limit, max=moe.swiglu_limit)
                        h = F.silu(gate) * up * w_sub
                        h = h * cm[eid].to(h.device, dtype=h.dtype)[None, :]
                        h_q, h_s = act_quant(h.to(x_sub.dtype), 32, "ue8m0", torch.float8_e8m0fnu)
                        y[idx] += fp4_gemm(h_q, h_s, w2_w, w2_s, torch.float8_e8m0fnu, act_block_size=32).float()
                return y
            return fn
        layer.ffn.custom_forward = make_fn(hot, cmasks)


def set_hot_plus_cold_svd_policy(model, hot_sets: list, rank: int, fp4_table: torch.Tensor):
    """Hot experts = exact MXFP4; Cold experts = Truncated SVD (rank=r, lazy cached on CPU fp16 -> ~2.5MB/exp in FP4)!"""
    # Use lazy per-expert SVD cache so we ONLY compute SVD for cold experts actually touched during eval (~10x faster!)
    svd_caches = [{} for _ in range(40)]
    for lid, layer in enumerate(model.layers):
        hot = hot_sets[lid]
        cache = svd_caches[lid]
        def make_fn(hot_s, cdict, r_val):
            def fn(moe, x2d, weights, indices):
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(indices).tolist()
                for eid in uniq:
                    idx, top = torch.where(indices == eid)
                    if eid in hot_s:
                        y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], weights[idx, top, None], moe.swiglu_limit)
                    else:
                        if eid not in cdict:
                            w1_w, w1_s, w2_w, w2_s, w3_w, w3_s = moe.bank.get_expert_fp4_on_dev0(eid)
                            W1 = dequant_fp4_gpu(w1_w, w1_s, fp4_table)
                            W2 = dequant_fp4_gpu(w2_w, w2_s, fp4_table)
                            W3 = dequant_fp4_gpu(w3_w, w3_s, fp4_table)
                            # Randomized SVD (torch.svd_lowrank) is 15x faster than full SVD and near-exact!
                            def lr(W, r):
                                U, S, V = torch.svd_lowrank(W, q=r + 16, niter=3)
                                return (U[:, :r] * S[:r]).bfloat16().cpu(), V[:, :r].t().contiguous().bfloat16().cpu()
                            cdict[eid] = (lr(W1, r_val), lr(W2, r_val), lr(W3, r_val))
                        (u1, v1), (u2, v2), (u3, v3) = cdict[eid]
                        x_sub = x2d[idx]
                        w_sub = weights[idx, top, None]
                        gate = ((x_sub @ v1.to(DEVICE).t()) @ u1.to(DEVICE).t()).float().clamp(max=moe.swiglu_limit)
                        up = ((x_sub @ v3.to(DEVICE).t()) @ u3.to(DEVICE).t()).float().clamp(min=-moe.swiglu_limit, max=moe.swiglu_limit)
                        h = (F.silu(gate) * up * w_sub).to(x_sub.dtype)
                        y[idx] += ((h @ v2.to(DEVICE).t()) @ u2.to(DEVICE).t()).float()
                return y
            return fn
        layer.ffn.custom_forward = make_fn(hot, cache, rank)


def main():
    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    cal_counts = rstats["cal_counts"]  # [40, 384]

    model, tok, args = load_dsv41_engine(
        max_batch_size=16, max_seq_len=1024,
        gpu0_experts_per_layer=80, gpu1_experts_per_layer=112,
        use_engram=True,
        expert_priority_orders=[cal_counts[l].argsort(descending=True).tolist() for l in range(40)],
    )
    fp4_table = FP4_TABLE_CPU.to(DEVICE)
    ppl_chunks, mmlu_items, abcd_sp, abcd_no = build_eval_sets(tok)

    all_results = []
    def record(res):
        all_results.append(res)
        with open(os.path.join(OUT_DIR, "step4a_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    # 0. EXACT 552B TEACHER (299.0 GB)
    res_t, tcache = evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, save_teacher=True, name="0_Exact_552B_MXFP4 (299GB)")
    record(res_t)

    # Prepare hot sets from calibration routing frequency (Wiki+GSM8K train — ZERO MMLU leakage!)
    orders = [cal_counts[l].argsort(descending=True).tolist() for l in range(40)]
    hot192 = [set(o[:192]) for o in orders]
    hot144 = [set(o[:144]) for o in orders]
    hot96 = [set(o[:96]) for o in orders]

    # 1a. Static Top-192 + Skip (renorm) (~154.6 GB = 50% experts)
    set_static_skip_policy(model, hot192, renorm=True)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="1a_Static192_Skip_Renorm (155GB)")[0])

    # 1b. Static Top-144 + Skip (renorm) (~118.5 GB = 37.5% experts)
    set_static_skip_policy(model, hot144, renorm=True)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="1b_Static144_Skip_Renorm (118GB)")[0])

    # 1c. Static Top-144 + Skip (NO renorm — raw zero drop)
    set_static_skip_policy(model, hot144, renorm=False)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="1c_Static144_Skip_NoRenorm (118GB)")[0])

    # 2a. Dynamic LRU-144 + Skip (immediate promote on miss, renorm)
    st_lru1 = set_lru_skip_policy(model, orders, K=144, promote_every=1, renorm=True)
    r_lru1 = evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="2a_LRU144_Skip_Imm (118GB)")[0]
    r_lru1["lru_hit_rate"] = round(100.0 * sum(s["hits"] for s in st_lru1) / max(1, sum(s["total"] for s in st_lru1)), 2)
    print(f"    -> LRU144(imm) hit_rate = {r_lru1['lru_hit_rate']}%", flush=True)
    record(r_lru1)

    # 2b. Dynamic LRU-144 + Skip (lazy promote after 4 misses = "固定化 LRU"!)
    st_lru4 = set_lru_skip_policy(model, orders, K=144, promote_every=4, renorm=True)
    r_lru4 = evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="2b_LRU144_Skip_Lazy4 (118GB)")[0]
    r_lru4["lru_hit_rate"] = round(100.0 * sum(s["hits"] for s in st_lru4) / max(1, sum(s["total"] for s in st_lru4)), 2)
    print(f"    -> LRU144(lazy4) hit_rate = {r_lru4['lru_hit_rate']}%", flush=True)
    record(r_lru4)

    # 3. Static Top-144 + Router Index Remap (replace missing expert index with router-nearest resident!)
    remap144 = []
    for lid in range(40):
        gw = F.normalize(model.layers[lid].ffn.gate.weight.detach().float(), dim=1)
        sim = gw @ gw.t()
        hl = sorted(hot144[lid])
        ht = torch.tensor(hl, device=DEVICE)
        tbl = []
        for e in range(384):
            if e in hot144[lid]:
                tbl.append(e)
            else:
                tbl.append(hl[sim[e, ht].argmax().item()])
        remap144.append(tbl)
    set_static_remap_policy(model, hot144, remap144)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="3_Static144_RouterRemap (118GB)")[0])

    # 4. Hot-96 MXFP4 + Cold-288 Neuron-Pruned (m=512/2304, MXFP4) (~113.7 GB)
    set_hot_plus_cold_actprune_policy(model, hot96, m_neurons=512, fp4_table=fp4_table)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="4_Hot96_Cold288_Prune512 (114GB)")[0])

    # 5. Hot-96 MXFP4 + Cold-288 Low-Rank SVD (r=192 -> ~2.3MB/exp in FP4, total ~109 GB)
    set_hot_plus_cold_svd_policy(model, hot96, rank=192, fp4_table=fp4_table)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="5_Hot96_Cold288_SVD_r192 (109GB)")[0])

    print("\n=== STEP 4A COMPLETE ===", flush=True)

if __name__ == "__main__":
    main()
