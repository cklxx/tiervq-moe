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
import re
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import (
    load_dsv41_engine,
    reset_kv_cache,
    forward_full_logits,
    _run_fp4_expert_on_device,
)
from step4b_vq_and_tiered import fwht_lastdim
from step4b_part2_1p25_to_2p00 import FastVQBank

DEVICE = "cuda:0"
OUT_DIR = _CFG_EVAL6
CKPT_DIR = _CFG_CKPT_DIR
os.makedirs(OUT_DIR, exist_ok=True)


def upgrade_banks_to_4gpu(model, orders):
    """Distribute ALL 384 MXFP4 experts across cuda:0..3 (72/104/104/104 = 384 -> 0 CPU copies!)."""
    t0 = time.time()
    caps = [72, 104, 104, 104]
    devs = [torch.device(f"cuda:{i}") for i in range(4)]
    for lid, bank in enumerate(model._banks):
        order = orders[lid]
        bank.multi_dev = []
        bank.eid_to_loc = {}
        off = 0
        for g_i, cap in enumerate(caps):
            eids = order[off : off + cap]
            off += cap
            idx = torch.tensor(eids, dtype=torch.long, device="cpu")
            d = devs[g_i]
            tup = (
                bank.w1_w_cpu.view(torch.uint8)[idx].view(torch.float4_e2m1fn_x2).to(d),
                bank.w1_s_cpu[idx].to(d),
                bank.w2_w_cpu.view(torch.uint8)[idx].view(torch.float4_e2m1fn_x2).to(d),
                bank.w2_s_cpu[idx].to(d),
                bank.w3_w_cpu.view(torch.uint8)[idx].view(torch.float4_e2m1fn_x2).to(d),
                bank.w3_s_cpu[idx].to(d),
            )
            bank.multi_dev.append((d, tup))
            for slot, e in enumerate(eids):
                bank.eid_to_loc[int(e)] = (g_i, slot)

        def make_run_exact(bk):
            def run_exact(eid: int, x_sub: torch.Tensor, w_sub: torch.Tensor, swiglu_limit: float = 10.0) -> torch.Tensor:
                g_i, slot = bk.eid_to_loc[int(eid)]
                d, (w1w, w1s, w2w, w2s, w3w, w3s) = bk.multi_dev[g_i]
                if g_i == 0:
                    return _run_fp4_expert_on_device(x_sub, w_sub, w1w[slot], w1s[slot], w2w[slot], w2s[slot], w3w[slot], w3s[slot], swiglu_limit)
                with torch.cuda.device(d):
                    out = _run_fp4_expert_on_device(
                        x_sub.to(d), w_sub.to(d),
                        w1w[slot], w1s[slot], w2w[slot], w2s[slot], w3w[slot], w3s[slot],
                        swiglu_limit,
                    )
                return out.to(bk.dev0)
            return run_exact
        bank.run_exact_expert = make_run_exact(bank)
    vrams = [f"G{i}={torch.cuda.memory_allocated(f'cuda:{i}')/1e9:.1f}G" for i in range(4)]
    print(f"[4GPU] Loaded ALL 384 MXFP4 experts x 40 layers 100% into VRAM in {time.time()-t0:.1f}s | {' '.join(vrams)}", flush=True)


def load_vq_bank_on_devs(ckpt_path: str, devs=("cuda:0", "cuda:1")) -> FastVQBank:
    d = torch.load(ckpt_path, map_location="cpu")
    n_d = len(devs)
    per = (40 + n_d - 1) // n_d
    bk = FastVQBank(os.path.basename(ckpt_path), d["cb_key"], d["pack_mode"], d["group_size"], g0_layers=per)
    cbs = torch.load(_CFG_CB, map_location="cpu")[d["cb_key"]].bfloat16()
    bk.cb_by_dev = {dv: cbs.to(dv).contiguous() for dv in devs}
    for lid in range(40):
        dv = devs[min(lid // per, n_d - 1)]
        bk.layer_devs[lid] = dv
        tup = d["layers"][lid]
        if len(tup) == 9:
            q1, _, s1_rm, q2, _, s2_rm, q3, _, s3_rm = tup
            bk.layers[lid] = (q1.to(dv), s1_rm.to(dv), q2.to(dv), s2_rm.to(dv), q3.to(dv), s3_rm.to(dv))
        else:
            bk.layers[lid] = tuple(t.to(dv) for t in tup)
    # Patch run_expert to use cb_by_dev
    orig_pack = bk.pack_mode
    dim = bk.dim
    gs = bk.group_size
    from step4b_vq_and_tiered import unpack_6bit, unpack_10bit, unpack_12bit
    def run_exp(lid: int, eid: int, x_rot: torch.Tensor, w_sub: torch.Tensor, swiglu_limit: float = 10.0) -> torch.Tensor:
        q1, s1, q2, s2, q3, s3 = bk.layers[lid]
        dv = bk.layer_devs[lid]
        cb = bk.cb_by_dev[dv]
        with torch.cuda.device(dv):
            xr = x_rot if dv == DEVICE else x_rot.to(dv)
            ws = w_sub if dv == DEVICE else w_sub.to(dv)
            i1, i3, i2 = q1[eid], q3[eid], q2[eid]
            if orig_pack == "p6":
                i1, i3, i2 = unpack_6bit(i1), unpack_6bit(i3), unpack_6bit(i2)
            elif orig_pack == "p10":
                i1, i3, i2 = unpack_10bit(i1), unpack_10bit(i3), unpack_10bit(i2)
            elif orig_pack == "p12":
                i1, i3, i2 = unpack_12bit(i1), unpack_12bit(i3), unpack_12bit(i2)
            def dec(idx, sc):
                out_d, n_v = idx.shape
                in_d = n_v * dim
                return (cb[idx.long()].reshape(out_d, in_d // gs, gs) * sc.unsqueeze(-1)).reshape(out_d, in_d)
            gate = F.linear(xr, dec(i1, s1[eid])).float().clamp(max=swiglu_limit)
            up = F.linear(xr, dec(i3, s3[eid])).float().clamp(min=-swiglu_limit, max=swiglu_limit)
            h = (F.silu(gate) * up * ws).to(xr.dtype)
            h_rot = fwht_lastdim(h.float(), 256).to(xr.dtype)
            out = F.linear(h_rot, dec(i2, s2[eid])).float()
        return out if dv == DEVICE else out.to(DEVICE)
    bk.run_expert = run_exp
    return bk


def extract_number(text: str):
    # Prefer \boxed{...}, else last number in text
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        s = m[-1].replace(",", "").replace("$", "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", s)
        if nums:
            return nums[-1]
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def has_repetition_loop(tok_ids: list, n: int = 16, min_reps: int = 3) -> bool:
    if len(tok_ids) < n * min_reps:
        return False
    seen = {}
    for i in range(len(tok_ids) - n + 1):
        gram = tuple(tok_ids[i : i + n])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= min_reps:
            return True
    return False


@torch.inference_mode()
def generate_batch_greedy(model, prompts_ids: list, max_new_tokens: int = 384, eos_id: int = 1):
    """Right-aligned/step-wise greedy decode for a batch of prompts of varying lengths!
    Uses exact prefill up to min_len, then overrides prompt tokens during decode (identical to official generate.py!)."""
    reset_kv_cache(model)
    B = len(prompts_ids)
    lens = [len(p) for p in prompts_ids]
    max_p = max(lens)
    min_p = min(lens)
    total_len = min(model.max_seq_len, max_p + max_new_tokens)
    tokens = torch.full((B, total_len), -1, dtype=torch.long, device=DEVICE)
    for i, p in enumerate(prompts_ids):
        tokens[i, : len(p)] = torch.tensor(p, dtype=torch.long, device=DEVICE)
    prompt_mask = tokens != -1
    finished = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    prev_pos = 0
    for cur_pos in range(min_p, total_len):
        _, logits, _ = model(tokens[:, prev_pos:cur_pos], start_pos=prev_pos)
        next_tok = logits.argmax(dim=-1)  # [B]
        next_tok = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_tok)
        tokens[:, cur_pos] = next_tok
        finished |= (~prompt_mask[:, cur_pos]) & (next_tok == eos_id)
        prev_pos = cur_pos
        if finished.all():
            break
    outs = []
    for i in range(B):
        gen = tokens[i, lens[i] : lens[i] + max_new_tokens].tolist()
        if eos_id in gen:
            gen = gen[: gen.index(eos_id)]
        if -1 in gen:
            gen = gen[: gen.index(-1)]
        outs.append(gen)
    return outs


def build_long_docs(tok, n_docs=4, doc_len=3584):
    """Build 4 long continuous 3,584-token documents that SWITCH DOMAINS every ~900 tokens:
    [WikiText -> GSM8K Math -> MMLU STEM -> WikiText] to brutally test long-horizon drift & cache stress!"""
    wiki = [json.loads(l)["text"] for l in open(_CFG_WIKI_VAL)]
    gsm = [json.loads(l)["prompt"][0]["content"] for l in open(_CFG_GSM_VAL)]
    mmlu = [
        f"Question: {r['question']}\nA. {r['choices'][0]}\nB. {r['choices'][1]}\nC. {r['choices'][2]}\nD. {r['choices'][3]}\n"
        for r in [json.loads(l) for l in open(_CFG_MMLU)][1::5]
    ]
    def take_toks(src_list, start_idx, target_len):
        buf, i = [], start_idx
        while len(buf) < target_len and i < len(src_list):
            buf.extend(tok.encode(src_list[i], add_special_tokens=False))
            i += 1
        return buf[:target_len], i

    docs = []
    wi, gi, mi = 0, 0, 0
    for d in range(n_docs):
        seg1, wi = take_toks(wiki, wi, 896)
        seg2, gi = take_toks(gsm, gi, 896)
        seg3, mi = take_toks(mmlu, mi, 896)
        seg4, wi = take_toks(wiki, wi, 895)
        docs.append([tok.bos_token_id or 0] + seg1 + seg2 + seg3 + seg4)
    return docs


def build_multiturn_sessions():
    """6 independent 6-turn stateful multi-domain sessions (36 verifiable turns total!):
    Each session tests exact state tracking across turns + domain-switch distractors (code/history/logic)
    that try to evict working-set experts from LRU caches!"""
    sessions = []
    configs = [
        ("ALPHA", 42, 17, 3, "binary search in Python", "Treaty of Westphalia", 9, 25),
        ("BRAVO", 85, 29, 4, "merge sort in Python", "Meiji Restoration", 11, 31),
        ("DELTA", 63, 14, 5, "BFS shortest path in Python", "Council of Nicaea", 7, 19),
        ("OMEGA", 91, 36, 2, "LRU cache class in Python", "Peace of Utrecht", 13, 28),
        ("SIGMA", 54, 23, 6, "Dijkstra algorithm in Python", "Magna Carta", 8, 22),
        ("ZETA",  77, 18, 3, "trie prefix tree in Python", "Congress of Vienna", 12, 35),
    ]
    for tag, x0, add1, mul2, code_topic, hist_topic, sub4, add5 in configs:
        v1 = x0 + add1
        v2 = v1 * mul2
        v3 = v2 - sub4
        v4 = v3 + add5
        turns = [
            (f"We are starting a multi-turn tracking session named {tag}. Initialize the counter X = {x0}. Now add {add1} to X. Reply with a brief explanation and end with the exact format: Answer: \\boxed{{VALUE}}.", str(v1)),
            (f"Multiply the current value of X from Turn 1 by {mul2}. Show the calculation and end with: Answer: \\boxed{{VALUE}}.", str(v2)),
            (f"Now pause the math for a moment. Write a concise, working implementation of {code_topic} (about 15-20 lines) and explain its time complexity in 2 sentences.", None),
            (f"Now briefly explain the historical significance of the {hist_topic} in 4 sentences, covering causes and outcomes.", None),
            (f"Return to session {tag}'s counter X from Turn 2. Subtract {sub4} from X. State the previous value of X, show the subtraction, and end with: Answer: \\boxed{{VALUE}}.", str(v3)),
            (f"Final check for session {tag}: take X from Turn 5, add {add5}, and confirm the session name. End with: Answer: \\boxed{{VALUE}}.", str(v4)),
        ]
        sessions.append({"tag": tag, "turns": turns})
    return sessions


@torch.inference_mode()
def eval_long_positional_drift(model, long_docs, teacher_long_cache=None, save_teacher=False):
    """Evaluate 4 x 3,584-token domain-switching docs and bin PPL & KL by position:
    [0..512], [512..1024], [1024..2048], [2048..3584] to measure whether errors compound with depth!"""
    bins = [(0, 512), (512, 1024), (1024, 2048), (2048, 3583)]
    bin_nll = [0.0] * len(bins)
    bin_cnt = [0] * len(bins)
    bin_kl = [0.0] * len(bins)
    bin_t1 = [0] * len(bins)
    saved_idx, saved_lp = [], []

    for di, doc in enumerate(long_docs):
        reset_kv_cache(model)
        inp = torch.tensor([doc], dtype=torch.long, device=DEVICE)  # [1, 3584]
        logits = forward_full_logits(model, inp, start_pos=0)       # [1, 3584, V]
        sl = logits[0, :-1].float()  # [3583, V]
        lab = inp[0, 1:]             # [3583]
        lp = F.log_softmax(sl, dim=-1)
        tok_nll = F.nll_loss(lp, lab, reduction="none")  # [3583]

        if save_teacher:
            tlp, ti = lp.topk(32, dim=-1)
            saved_idx.append(ti.cpu().to(torch.int32))
            saved_lp.append(tlp.cpu().half())
            tok_kl = torch.zeros_like(tok_nll)
            tok_t1 = torch.ones_like(lab, dtype=torch.float32)
        else:
            ti = teacher_long_cache["idx"][di].to(DEVICE).long()
            tlp = teacher_long_cache["lp"][di].to(DEVICE).float()
            tp = tlp.exp()
            tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            slp = lp.gather(-1, ti)
            tok_kl = (tp * (tlp - slp)).sum(dim=-1).clamp(min=0.0)
            tok_t1 = (sl.argmax(dim=-1) == ti[:, 0]).float()

        for bi, (a, b) in enumerate(bins):
            bin_nll[bi] += tok_nll[a:b].sum().item()
            bin_cnt[bi] += (b - a)
            bin_kl[bi] += tok_kl[a:b].sum().item()
            bin_t1[bi] += tok_t1[a:b].sum().item()

    out = {}
    for bi, (a, b) in enumerate(bins):
        k = f"{a}_{b}"
        out[k] = {
            "ppl": round(math.exp(min(bin_nll[bi] / bin_cnt[bi], 20.0)), 3),
            "kl": round(bin_kl[bi] / bin_cnt[bi], 4),
            "top1": round(100.0 * bin_t1[bi] / bin_cnt[bi], 2),
        }
    out["overall_ppl"] = round(math.exp(min(sum(bin_nll) / sum(bin_cnt), 20.0)), 3)
    out["overall_kl"] = round(sum(bin_kl) / sum(bin_cnt), 4)
    if save_teacher:
        tc = {"idx": saved_idx, "lp": saved_lp}
        torch.save(tc, os.path.join(OUT_DIR, "teacher_long_cache.pt"))
        return out, tc
    return out, None


@torch.inference_mode()
def eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384):
    eos_id = tok.eos_token_id or 1
    correct = 0
    loops = 0
    tot_gen_toks = 0
    details = []
    t0 = time.time()
    for i in range(0, len(gsm_items), batch_size):
        sub = gsm_items[i : i + batch_size]
        prompts_ids = []
        for item in sub:
            txt = tok.apply_chat_template(item["prompt"], tokenize=False, add_generation_prompt=True)
            prompts_ids.append(tok.encode(txt, add_special_tokens=False))
        gens = generate_batch_greedy(model, prompts_ids, max_new_tokens=max_new_tokens, eos_id=eos_id)
        for item, g in zip(sub, gens):
            txt_out = tok.decode(g, skip_special_tokens=True)
            pred = extract_number(txt_out)
            gold = str(item["label"]).strip().replace(",", "")
            ok = False
            if pred is not None:
                try:
                    ok = abs(float(pred) - float(gold)) < 1e-4
                except Exception:
                    ok = (pred == gold)
            lp = has_repetition_loop(g)
            correct += int(ok)
            loops += int(lp)
            tot_gen_toks += len(g)
            details.append({"gold": gold, "pred": pred, "ok": ok, "loop": lp, "len": len(g)})
    n = len(gsm_items)
    return {
        "gsm8k_acc": round(100.0 * correct / n, 2),
        "gsm8k_correct": f"{correct}/{n}",
        "loop_rate": round(100.0 * loops / n, 2),
        "avg_len": round(tot_gen_toks / n, 1),
        "wall_s": round(time.time() - t0, 1),
    }


@torch.inference_mode()
def eval_multiturn_sessions(model, tok, sessions):
    """Run all 6 continuous 6-turn stateful sessions incrementally using KV cache (1 session at a time or batched!).
    Actually batching all 6 sessions in parallel (batch_size=6) is 6x faster AND exact!"""
    eos_id = tok.eos_token_id or 1
    t0 = time.time()
    # Keep chat message history per session
    histories = [[] for _ in sessions]
    turn_ok = {1: 0, 2: 0, 5: 0, 6: 0}
    turn_loops = 0
    total_turns = 0
    max_ctx_len = 0

    for t_idx in range(6):
        prompts_ids = []
        for si, sess in enumerate(sessions):
            user_msg, _ = sess["turns"][t_idx]
            histories[si].append({"role": "user", "content": user_msg})
            txt = tok.apply_chat_template(histories[si], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(txt, add_special_tokens=False)
            max_ctx_len = max(max_ctx_len, len(ids))
            prompts_ids.append(ids)
        # Generate turn reply for all 6 sessions in one batch!
        max_nt = 256 if t_idx in (2, 3) else 192
        gens = generate_batch_greedy(model, prompts_ids, max_new_tokens=max_nt, eos_id=eos_id)
        for si, (sess, g) in enumerate(zip(sessions, gens)):
            reply = tok.decode(g, skip_special_tokens=True)
            # Strip thinking blocks if any for clean history, or keep full reply (realistic multi-turn!)
            histories[si].append({"role": "assistant", "content": reply})
            total_turns += 1
            if has_repetition_loop(g):
                turn_loops += 1
            gold = sess["turns"][t_idx][1]
            if gold is not None:
                pred = extract_number(reply)
                ok = False
                if pred is not None:
                    try:
                        ok = abs(float(pred) - float(gold)) < 1e-4
                    except Exception:
                        ok = (pred == gold)
                turn_ok[t_idx + 1] += int(ok)

    n = len(sessions)
    early = (turn_ok[1] + turn_ok[2]) / (2 * n)
    late = (turn_ok[5] + turn_ok[6]) / (2 * n)
    overall = sum(turn_ok.values()) / (4 * n)
    return {
        "mt_overall": round(100.0 * overall, 2),
        "mt_early_t12": round(100.0 * early, 2),
        "mt_late_t56": round(100.0 * late, 2),
        "mt_turn_counts": {f"T{k}": f"{v}/{n}" for k, v in turn_ok.items()},
        "mt_loop_rate": round(100.0 * turn_loops / total_turns, 2),
        "max_prompt_toks": max_ctx_len,
        "wall_s": round(time.time() - t0, 1),
    }


def set_lru_skip(model, orders, K=144, promote_every=4, renorm=True):
    states = []
    for lid, layer in enumerate(model.layers):
        cache = OrderedDict((int(e), True) for e in reversed(orders[lid][:K]))
        st = {"cache": cache, "mc": {}, "hits": 0, "total": 0}
        states.append(st)
        def make_fn(st_ref):
            def fn(moe, x2d, weights, indices):
                cache_d, mc = st_ref["cache"], st_ref["mc"]
                idx_np = indices.detach().cpu().numpy()
                present_np = np.zeros_like(idx_np, dtype=bool)
                for t in range(idx_np.shape[0]):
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
                    orig_s = weights.sum(dim=-1, keepdim=True)
                    new_s = w_eff.sum(dim=-1, keepdim=True)
                    w_eff = w_eff * torch.where(new_s > 1e-12, orig_s / new_s.clamp(min=1e-12), torch.zeros_like(orig_s))
                y = torch.zeros_like(x2d, dtype=torch.float32)
                for eid in torch.unique(indices[present]).tolist():
                    idx, top = torch.where((indices == eid) & present)
                    y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], w_eff[idx, top, None], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(st)
    return states


def set_tiered_lru(model, orders, K, cold_vq: FastVQBank, promote_every=2):
    states = []
    for lid, layer in enumerate(model.layers):
        cache = OrderedDict((int(e), True) for e in reversed(orders[lid][:K]))
        st = {"cache": cache, "mc": {}, "hits": 0, "total": 0}
        states.append(st)
        def make_fn(l_id, st_ref, bk):
            def fn(moe, x2d, weights, indices):
                cache_d, mc = st_ref["cache"], st_ref["mc"]
                idx_np = indices.detach().cpu().numpy()
                is_hot_np = np.zeros_like(idx_np, dtype=bool)
                for t in range(idx_np.shape[0]):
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
                        y[idx] += bk.run_expert(l_id, eid, x_rot[idx], weights[idx, top, None], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, st, cold_vq)
    return states


def set_uniform_vq(model, vq_bank: FastVQBank):
    for lid, layer in enumerate(model.layers):
        def make_fn(l_id, bk):
            def fn(moe, x2d, weights, indices):
                x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                y = torch.zeros_like(x2d, dtype=torch.float32)
                for eid in torch.unique(indices).tolist():
                    idx, top = torch.where(indices == eid)
                    y[idx] += bk.run_expert(l_id, eid, x_rot[idx], weights[idx, top, None], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, vq_bank)


def main():
    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    orders = [rstats["cal_counts"][l].argsort(descending=True).tolist() for l in range(40)]

    # Load model core on GPU0 + ALL 384 MXFP4 experts across 4 GPUs (cuda:0..3 -> 384GB VRAM -> ZERO CPU offload!)
    model, tok, args = load_dsv41_engine(
        max_batch_size=8, max_seq_len=4096,
        gpu0_experts_per_layer=0, gpu1_experts_per_layer=0,
        use_engram=True, dev0=DEVICE, dev1=None,
    )
    upgrade_banks_to_4gpu(model, orders)

    gsm_items = [json.loads(l) for l in open(_CFG_GSM_VAL)][:32]
    long_docs = build_long_docs(tok, n_docs=4, doc_len=3584)
    sessions = build_multiturn_sessions()
    print(f"Step 6 Suite ready: GSM8K={len(gsm_items)} problems | LongDocs={len(long_docs)}x3584 tok | MultiTurn={len(sessions)}x6 turns", flush=True)

    results = []
    def record(entry):
        results.append(entry)
        with open(os.path.join(OUT_DIR, "step6_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ==================== 0. EXACT 552B MXFP4 TEACHER (299 GB, 100% 4-GPU VRAM!) ====================
    print("\n--- [0] Exact 552B MXFP4 Teacher (299 GB) ---", flush=True)
    ld0, t_long_cache = eval_long_positional_drift(model, long_docs, save_teacher=True)
    g0 = eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384)
    m0 = eval_multiturn_sessions(model, tok, sessions)
    e0 = {"name": "0_Exact_552B_MXFP4 (299GB)", "long_drift": ld0, "gsm8k": g0, "multiturn": m0}
    print(f"[STEP6] {e0['name']:42s} | GSM8K={g0['gsm8k_acc']:5.1f}% (loop={g0['loop_rate']}%) | MT={m0['mt_overall']:5.1f}% (early={m0['mt_early_t12']}%, late={m0['mt_late_t56']}%, loop={m0['mt_loop_rate']}%) | LongPPL={ld0['overall_ppl']}", flush=True)
    record(e0)

    # ==================== 1a. LRU-144 + Skip Lazy-4 (Renorm, 118 GB) ====================
    print("\n--- [1a] LRU-144 + Skip Lazy-4 Renorm (118 GB) ---", flush=True)
    st = set_lru_skip(model, orders, K=144, promote_every=4, renorm=True)
    ld = eval_long_positional_drift(model, long_docs, teacher_long_cache=t_long_cache)[0]
    st = set_lru_skip(model, orders, K=144, promote_every=4, renorm=True)
    g = eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384)
    st = set_lru_skip(model, orders, K=144, promote_every=4, renorm=True)
    m = eval_multiturn_sessions(model, tok, sessions)
    hit = round(100.0 * sum(s["hits"] for s in st) / max(1, sum(s["total"] for s in st)), 2)
    e1a = {"name": "1a_LRU144_Skip_Lazy4_Renorm (118GB)", "long_drift": ld, "gsm8k": g, "multiturn": m, "mt_hit_rate": hit}
    print(f"[STEP6] {e1a['name']:42s} | GSM8K={g['gsm8k_acc']:5.1f}% (loop={g['loop_rate']}%) | MT={m['mt_overall']:5.1f}% (early={m['mt_early_t12']}%, late={m['mt_late_t56']}%, loop={m['mt_loop_rate']}%) | LongKL={ld['overall_kl']} (0-512:{ld['0_512']['kl']} -> 2k-3.5k:{ld['2048_3583']['kl']})", flush=True)
    record(e1a)

    # ==================== 1b. LRU-144 + Skip Lazy-4 NoRenorm (118 GB) ====================
    print("\n--- [1b] LRU-144 + Skip Lazy-4 NoRenorm (118 GB) ---", flush=True)
    st = set_lru_skip(model, orders, K=144, promote_every=4, renorm=False)
    ld = eval_long_positional_drift(model, long_docs, teacher_long_cache=t_long_cache)[0]
    st = set_lru_skip(model, orders, K=144, promote_every=4, renorm=False)
    g = eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384)
    st = set_lru_skip(model, orders, K=144, promote_every=4, renorm=False)
    m = eval_multiturn_sessions(model, tok, sessions)
    e1b = {"name": "1b_LRU144_Skip_Lazy4_NoRenorm (118GB)", "long_drift": ld, "gsm8k": g, "multiturn": m}
    print(f"[STEP6] {e1b['name']:42s} | GSM8K={g['gsm8k_acc']:5.1f}% (loop={g['loop_rate']}%) | MT={m['mt_overall']:5.1f}% (early={m['mt_early_t12']}%, late={m['mt_late_t56']}%, loop={m['mt_loop_rate']}%) | LongKL={ld['overall_kl']} (0-512:{ld['0_512']['kl']} -> 2k-3.5k:{ld['2048_3583']['kl']})", flush=True)
    record(e1b)

    # Free GPU 2 & GPU 3 MXFP4 shards? Keep GPU 0..1 (176 hot experts!) and free GPU 2..3 (208 cold experts stay in CPU RAM)
    # so GPU 2 & GPU 3 (192 GB!) can hold our saved VQ banks 100% resident!
    for layer in model.layers:
        layer.ffn.custom_forward = None
    for bank in model._banks:
        # Keep g0/g1 (top 176 hot experts) on GPU0/GPU1, move g2/g3 off GPU2/GPU3!
        bank.multi_dev[2] = None
        bank.multi_dev[3] = None
        def make_run_fallback(bk):
            def run_exact(eid: int, x_sub: torch.Tensor, w_sub: torch.Tensor, swiglu_limit: float = 10.0) -> torch.Tensor:
                g_i, slot = bk.eid_to_loc[int(eid)]
                if g_i < 2 and bk.multi_dev[g_i] is not None:
                    d, (w1w, w1s, w2w, w2s, w3w, w3s) = bk.multi_dev[g_i]
                    if g_i == 0:
                        return _run_fp4_expert_on_device(x_sub, w_sub, w1w[slot], w1s[slot], w2w[slot], w2s[slot], w3w[slot], w3s[slot], swiglu_limit)
                    with torch.cuda.device(d):
                        return _run_fp4_expert_on_device(x_sub.to(d), w_sub.to(d), w1w[slot], w1s[slot], w2w[slot], w2s[slot], w3w[slot], w3s[slot], swiglu_limit).to(bk.dev0)
                w1w, w1s, w2w, w2s, w3w, w3s = bk.get_expert_fp4_on_dev0(int(eid))
                return _run_fp4_expert_on_device(x_sub, w_sub, w1w, w1s, w2w, w2s, w3w, w3s, swiglu_limit)
            return run_exact
        bank.run_exact_expert = make_run_fallback(bank)
    gc.collect(); torch.cuda.empty_cache()

    # ==================== 2. TIERED LRU-48 MXFP4 + COLD 1.00-BIT 8D-VQ (106 GB, ZERO SKIP!) ====================
    print("\n--- [2] Tiered LRU-48 MXFP4 + Cold 1.00b-VQ (106 GB) ---", flush=True)
    vq10 = load_vq_bank_on_devs(os.path.join(CKPT_DIR, "vq8d_1p00b.pt"), devs=("cuda:2", "cuda:3"))
    st = set_tiered_lru(model, orders, K=48, cold_vq=vq10, promote_every=2)
    ld = eval_long_positional_drift(model, long_docs, teacher_long_cache=t_long_cache)[0]
    st = set_tiered_lru(model, orders, K=48, cold_vq=vq10, promote_every=2)
    g = eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384)
    st = set_tiered_lru(model, orders, K=48, cold_vq=vq10, promote_every=2)
    m = eval_multiturn_sessions(model, tok, sessions)
    hit = round(100.0 * sum(s["hits"] for s in st) / max(1, sum(s["total"] for s in st)), 2)
    e2 = {"name": "2_Tiered_LRU48_MXFP4_Cold1b (106GB)", "long_drift": ld, "gsm8k": g, "multiturn": m, "mt_hot_hit_rate": hit}
    print(f"[STEP6] {e2['name']:42s} | GSM8K={g['gsm8k_acc']:5.1f}% (loop={g['loop_rate']}%) | MT={m['mt_overall']:5.1f}% (early={m['mt_early_t12']}%, late={m['mt_late_t56']}%, loop={m['mt_loop_rate']}%) | LongKL={ld['overall_kl']} (0-512:{ld['0_512']['kl']} -> 2k-3.5k:{ld['2048_3583']['kl']})", flush=True)
    record(e2)

    for layer in model.layers:
        layer.ffn.custom_forward = None
    del vq10; gc.collect(); torch.cuda.empty_cache()

    # ==================== 3. UNIFORM 1.50-BIT 8D-VQ (116 GB, ZERO SSD!) ====================
    print("\n--- [3] Uniform 1.50-bit 8D-VQ (116 GB, ZERO SSD!) ---", flush=True)
    vq15 = load_vq_bank_on_devs(os.path.join(CKPT_DIR, "vq8d_1p50b_rms.pt"), devs=("cuda:2", "cuda:3"))
    set_uniform_vq(model, vq15)
    ld = eval_long_positional_drift(model, long_docs, teacher_long_cache=t_long_cache)[0]
    g = eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384)
    m = eval_multiturn_sessions(model, tok, sessions)
    e3 = {"name": "3_Uniform_VQ8D_1.50b_rms (116GB_ZeroSSD)", "long_drift": ld, "gsm8k": g, "multiturn": m}
    print(f"[STEP6] {e3['name']:42s} | GSM8K={g['gsm8k_acc']:5.1f}% (loop={g['loop_rate']}%) | MT={m['mt_overall']:5.1f}% (early={m['mt_early_t12']}%, late={m['mt_late_t56']}%, loop={m['mt_loop_rate']}%) | LongKL={ld['overall_kl']} (0-512:{ld['0_512']['kl']} -> 2k-3.5k:{ld['2048_3583']['kl']})", flush=True)
    record(e3)

    print("\n=== STEP 6A LONG-HORIZON & GSM8K COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
