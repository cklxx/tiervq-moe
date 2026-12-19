import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from common_config import WORK_DIR as _CFG_WORK_DIR, CKPT_DIR as _CFG_CKPT_DIR, ROUTING_STATS_PATH as _CFG_RSTATS
"""Step 7 (Phase 1): Exact 552B Teacher + LRU-144 NoRenorm on >110,000-Token Agent Trace.

Uses 4 GPUs (e.g. GPUs 4-7) so all 384 MXFP4 experts stay 100% VRAM-resident for fast 110K prefill.
Saves:
  - eval_step7_100k/trace_110k.pt
  - eval_step7_100k/kv_110k_teacher.pt        (~370 MB reusable 110K KV snapshot!)
  - eval_step7_100k/teacher_turn70_cache.pt   (exact top-32 logprobs on Turn 70)
  - eval_step7_100k/kv_110k_lru144.pt         (compressed own 110K KV snapshot)
  - eval_step7_100k/phase1_results.json
"""

import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


from dsv41_engine import load_dsv41_engine, reset_kv_cache, forward_full_logits
from chunked_kv_engine import (
    enable_exact_chunked_prefill,
    capture_kv_snapshot,
    restore_kv_snapshot,
    chunked_prefill,
    continue_from_snapshot,
)
from step6_long_horizon import (
    upgrade_banks_to_4gpu,
    set_lru_skip,
    has_repetition_loop,
)
from step7_135k_trace_builder import (
    build_110k_agent_trace,
    score_agent_turn70,
    score_probe2_audit,
)

OUT_DIR = _os.path.join(_CFG_WORK_DIR, "eval_step7_135k")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_kv_drift(snap_student: Dict, snap_teacher: Dict) -> Dict:
    """Measure cosine similarity and relative L2 error of 110K compressed KV caches vs Exact 552B Teacher."""
    out = {}
    for lid in sorted(snap_teacher["compress_kv"].keys()):
        t_kv = snap_teacher["compress_kv"][lid].float()[0]  # [L_c, D]
        s_kv = snap_student["compress_kv"][lid].float()[0]
        L = min(t_kv.size(0), s_kv.size(0))
        t_kv, s_kv = t_kv[:L], s_kv[:L]
        # Segment into early (0-25%), mid (25-75%), late (75-100%)
        segs = [("early_0_25pct", 0, L // 4), ("mid_25_75pct", L // 4, 3 * L // 4), ("late_75_100pct", 3 * L // 4, L), ("overall", 0, L)]
        layer_res = {}
        for name, a, b in segs:
            ts, ss = t_kv[a:b], s_kv[a:b]
            cos = F.cosine_similarity(ts, ss, dim=-1).mean().item()
            rel_l2 = ((ts - ss).norm() / ts.norm().clamp(min=1e-8)).item()
            layer_res[name] = {"cos": round(cos, 4), "rel_l2": round(rel_l2, 4)}
        out[f"L{lid}"] = layer_res
    return out


@torch.inference_mode()
def score_turn70_teacher_forced(
    model,
    snap: Dict,
    turn70_suffix_ids: List[int],
    teacher_gen_ids: List[int],
    teacher_t70_cache: Dict,
    tok,
) -> Dict:
    """Restore a 110K KV snapshot, run teacher-forced forward on Turn 70 suffix + teacher_gen_ids,
    and compute exact Turn 70 KL, Top-1, Top-5, and worst-8 distortion tokens."""
    base_pos = restore_kv_snapshot(model, snap)
    seq = turn70_suffix_ids + teacher_gen_ids
    dev = next(model.parameters()).device
    inp = torch.tensor([seq], dtype=torch.long, device=dev)
    logits = forward_full_logits(model, inp, start_pos=base_pos)[0]  # [len(seq), V]

    # Positions predicting teacher_gen_ids[0..G-1] are indices [S-1 .. S+G-2]
    S = len(turn70_suffix_ids)
    G = len(teacher_gen_ids)
    pred_logits = logits[S - 1 : S - 1 + G].float()
    s_lp = F.log_softmax(pred_logits, dim=-1)

    ti = teacher_t70_cache["top_idx"].to(dev, dtype=torch.long)
    tlp = teacher_t70_cache["top_lp"].to(dev, dtype=torch.float32)
    tp = tlp.exp()
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    s_gather = s_lp.gather(-1, ti)
    kl = (tp * (tlp - s_gather)).sum(dim=-1).clamp(min=0.0).cpu().numpy()

    s_top5 = s_lp.topk(5, dim=-1).indices
    s_top1 = s_top5[:, 0]
    t_top1 = ti[:, 0]
    top1 = (s_top1 == t_top1).float().cpu().numpy()
    top5 = (s_top5 == t_top1[:, None]).any(dim=-1).float().cpu().numpy()
    pred_ids = s_top1.cpu().tolist()

    worst = []
    for idx in np.argsort(-kl)[:8]:
        i = int(idx)
        worst.append({
            "step": i,
            "kl": round(float(kl[i]), 3),
            "teacher_tok": tok.decode([teacher_gen_ids[i]]),
            "student_tok": tok.decode([pred_ids[i]]),
        })
    return {
        "n_tok": G,
        "kl": round(float(kl.mean()), 4),
        "top1": round(100.0 * float(top1.mean()), 2),
        "top5": round(100.0 * float(top5.mean()), 2),
        "worst_tokens": worst,
    }


def main():
    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    orders = [rstats["cal_counts"][l].argsort(descending=True).tolist() for l in range(40)]

    print("=== STEP 7 (PHASE 1): >110K AGENT TRACE — EXACT 552B TEACHER & LRU-144 (4 GPUs) ===", flush=True)
    model, tok, args = load_dsv41_engine(
        max_batch_size=1, max_seq_len=147456,
        gpu0_experts_per_layer=0, gpu1_experts_per_layer=0,
        use_engram=True, dev0="cuda:0", dev1=None,
    )
    upgrade_banks_to_4gpu(model, orders)
    enable_exact_chunked_prefill(model)
    eos_id = tok.eos_token_id or 1

    trace = build_110k_agent_trace(tok, target_prefix_tokens=110_000)
    prefix_ids = trace["prefix_ids"]
    turn70_suffix_ids = trace["turn70_suffix_ids"]
    probe2_suffix_ids = trace["probe2_suffix_ids"]
    torch.save(trace, os.path.join(OUT_DIR, "trace_110k.pt"))
    print(
        f"Built >110K Agent Trace: n_turns={trace['n_turns']} | prefix={len(prefix_ids)} tok | "
        f"turn70_suffix={len(turn70_suffix_ids)} tok | probe2_suffix={len(probe2_suffix_ids)} tok",
        flush=True,
    )

    results = {
        "n_turns": trace["n_turns"],
        "prefix_tokens": len(prefix_ids),
        "turn70_suffix_tokens": len(turn70_suffix_ids),
        "models": [],
    }
    def save_res():
        with open(os.path.join(OUT_DIR, "phase1_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ==================== 0. EXACT 552B TEACHER (299 GB) ====================
    print("\n--- [0] Exact 552B Teacher: Chunked Prefill 110K -> Save KV Snapshot ---", flush=True)
    t0 = time.time()
    reset_kv_cache(model)
    _ = chunked_prefill(model, prefix_ids, chunk_size=2048, start_offset=0)
    prefill_s = round(time.time() - t0, 1)
    snap_teacher = capture_kv_snapshot(model, len(prefix_ids), bsz=1)
    kv_path_t = os.path.join(OUT_DIR, "kv_110k_teacher.pt")
    torch.save(snap_teacher, kv_path_t)
    kv_mb = round(os.path.getsize(kv_path_t) / 1e6, 1)
    print(f"  [0] Prefilled {len(prefix_ids)} tok in {prefill_s}s ({len(prefix_ids)/prefill_s:.1f} tok/s) | Saved {kv_path_t} ({kv_mb} MB)", flush=True)

    # Turn 70 generation from saved 110K KV snapshot
    t1 = time.time()
    t_gen70_ids, _ = continue_from_snapshot(model, snap_teacher, turn70_suffix_ids, max_new_tokens=256, eos_id=eos_id)
    t_gen70_s = round(time.time() - t1, 1)
    t_gen70_text = tok.decode(t_gen70_ids, skip_special_tokens=True)
    t_rub70 = score_agent_turn70(t_gen70_text, t_gen70_ids, has_repetition_loop)
    print(f"  [0] Teacher Turn 70 ({len(t_gen70_ids)} tok in {t_gen70_s}s) | Score={t_rub70['score_out_of_6']}/6 | Tool={t_rub70['tool_name']}", flush=True)
    print(f"  [0] Turn 70 preview:\n{t_gen70_text[:550]}\n", flush=True)

    # Cache exact Teacher top-32 logprobs on Turn 70
    base_pos = restore_kv_snapshot(model, snap_teacher)
    dev = next(model.parameters()).device
    seq70 = turn70_suffix_ids + t_gen70_ids
    logits70 = forward_full_logits(model, torch.tensor([seq70], dtype=torch.long, device=dev), start_pos=base_pos)[0]
    S, G = len(turn70_suffix_ids), len(t_gen70_ids)
    lp70 = F.log_softmax(logits70[S - 1 : S - 1 + G].float(), dim=-1)
    top_lp70, top_i70 = lp70.topk(32, dim=-1)
    teacher_t70_cache = {
        "teacher_gen_ids": t_gen70_ids,
        "teacher_gen_text": t_gen70_text,
        "top_idx": top_i70.to(torch.int32).cpu(),
        "top_lp": top_lp70.to(torch.float16).cpu(),
    }
    torch.save(teacher_t70_cache, os.path.join(OUT_DIR, "teacher_turn70_cache.pt"))
    del logits70, lp70

    # Probe 2 reusing the exact same 110K KV snapshot (< 0.5s restore!)
    t2 = time.time()
    t_p2_ids, _ = continue_from_snapshot(model, snap_teacher, probe2_suffix_ids, max_new_tokens=180, eos_id=eos_id)
    t_p2_s = round(time.time() - t2, 1)
    t_p2_text = tok.decode(t_p2_ids, skip_special_tokens=True)
    t_rub_p2 = score_probe2_audit(t_p2_text)
    print(f"  [0] Teacher Probe 2 ({len(t_p2_ids)} tok in {t_p2_s}s) | Audit={t_rub_p2['score_out_of_4']}/4", flush=True)

    results["kv_snapshot_mb"] = kv_mb
    results["teacher_turn70_text"] = t_gen70_text
    results["models"].append({
        "name": "0_Exact_552B_MXFP4 (299GB)",
        "prefill_s": prefill_s,
        "turn70_s": t_gen70_s,
        "turn70_rubric": t_rub70,
        "turn70_text": t_gen70_text,
        "probe2_s": t_p2_s,
        "probe2_rubric": t_rub_p2,
        "probe2_text": t_p2_text,
    })
    save_res()

    # ==================== 1. LRU-144 SKIP LAZY-4 NORENORM (118 GB) ====================
    print("\n--- [1] LRU-144 Skip Lazy-4 NoRenorm (118 GB): Mode A (Teacher KV) + Mode B (Own 110K KV) ---", flush=True)
    # Mode A: Shared 110K Teacher KV -> Compressed Turn 70 Decode
    set_lru_skip(model, orders, K=144, promote_every=4, renorm=False)
    t1 = time.time()
    mA_gen70, _ = continue_from_snapshot(model, snap_teacher, turn70_suffix_ids, max_new_tokens=256, eos_id=eos_id)
    mA_s = round(time.time() - t1, 1)
    mA_text = tok.decode(mA_gen70, skip_special_tokens=True)
    mA_rub = score_agent_turn70(mA_text, mA_gen70, has_repetition_loop)
    set_lru_skip(model, orders, K=144, promote_every=4, renorm=False)
    mA_dist = score_turn70_teacher_forced(model, snap_teacher, turn70_suffix_ids, t_gen70_ids, teacher_t70_cache, tok)
    set_lru_skip(model, orders, K=144, promote_every=4, renorm=False)
    mA_p2_ids, _ = continue_from_snapshot(model, snap_teacher, probe2_suffix_ids, max_new_tokens=180, eos_id=eos_id)
    mA_p2_text = tok.decode(mA_p2_ids, skip_special_tokens=True)
    mA_p2_rub = score_probe2_audit(mA_p2_text)
    print(f"  [1-ModeA TeacherKV] Turn70 Score={mA_rub['score_out_of_6']}/6 | KL={mA_dist['kl']} Top1={mA_dist['top1']}% Top5={mA_dist['top5']}% | Probe2={mA_p2_rub['score_out_of_4']}/4 ({mA_s}s)", flush=True)

    # Mode B: TRUE 110K Compressed Prefill -> Own 110K KV Cache + KV Drift + Turn 70 Decode
    st_lru = set_lru_skip(model, orders, K=144, promote_every=4, renorm=False)
    t0 = time.time()
    reset_kv_cache(model)
    _ = chunked_prefill(model, prefix_ids, chunk_size=2048, start_offset=0)
    mB_prefill_s = round(time.time() - t0, 1)
    lru_hit_110k = round(100.0 * sum(s["hits"] for s in st_lru) / max(1, sum(s["total"] for s in st_lru)), 2)
    snap_lru = capture_kv_snapshot(model, len(prefix_ids), bsz=1)
    torch.save(snap_lru, os.path.join(OUT_DIR, "kv_110k_lru144.pt"))
    kv_drift_lru = compute_kv_drift(snap_lru, snap_teacher)

    # Continue Turn 70 using the LIVE LRU state accumulated over 110K tokens + Own 110K KV!
    t1 = time.time()
    mB_gen70, _ = continue_from_snapshot(model, snap_lru, turn70_suffix_ids, max_new_tokens=256, eos_id=eos_id)
    mB_s = round(time.time() - t1, 1)
    mB_text = tok.decode(mB_gen70, skip_special_tokens=True)
    mB_rub = score_agent_turn70(mB_text, mB_gen70, has_repetition_loop)
    mB_dist = score_turn70_teacher_forced(model, snap_lru, turn70_suffix_ids, t_gen70_ids, teacher_t70_cache, tok)
    mB_p2_ids, _ = continue_from_snapshot(model, snap_lru, probe2_suffix_ids, max_new_tokens=180, eos_id=eos_id)
    mB_p2_text = tok.decode(mB_p2_ids, skip_special_tokens=True)
    mB_p2_rub = score_probe2_audit(mB_p2_text)
    print(
        f"  [1-ModeB Own110K-KV] Prefill={mB_prefill_s}s (LRU hit={lru_hit_110k}%) | "
        f"KV cos L2/L20={kv_drift_lru['L2']['overall']['cos']}/{kv_drift_lru['L20']['overall']['cos']} | "
        f"Turn70 Score={mB_rub['score_out_of_6']}/6 KL={mB_dist['kl']} Top1={mB_dist['top1']}% | Probe2={mB_p2_rub['score_out_of_4']}/4",
        flush=True,
    )

    results["models"].append({
        "name": "1_LRU144_Skip_Lazy4_NoRenorm (118GB)",
        "mode_a_teacher_kv": {
            "turn70_s": mA_s, "turn70_rubric": mA_rub, "turn70_distortion": mA_dist, "turn70_text": mA_text,
            "probe2_rubric": mA_p2_rub, "probe2_text": mA_p2_text,
        },
        "mode_b_own_110k_kv": {
            "prefill_s": mB_prefill_s, "lru_hit_rate_110k": lru_hit_110k, "kv_drift_vs_teacher": kv_drift_lru,
            "turn70_s": mB_s, "turn70_rubric": mB_rub, "turn70_distortion": mB_dist, "turn70_text": mB_text,
            "probe2_rubric": mB_p2_rub, "probe2_text": mB_p2_text,
        },
    })
    save_res()
    print("\n=== STEP 7 PHASE 1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
