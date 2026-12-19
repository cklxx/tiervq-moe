import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from common_config import WORK_DIR as _CFG_WORK_DIR, CKPT_DIR as _CFG_CKPT_DIR, ROUTING_STATS_PATH as _CFG_RSTATS
"""Step 7 (Phase 2): TierVQ-MoE & Uniform VQ Models on >110,000-Token Agent Trace.

Runs cleanly on 2 GPUs (run two instances in parallel on GPUs 4-5 and GPUs 6-7):
  --mode tiervq_and_1b : Evaluates TierVQ-MoE K=48 + Cold 1b (Mode A + Mode B full 110K prefill)
                         and Uniform 1.00b-VQ 82GB (Mode A + Mode B full 110K prefill).
  --mode uniform_1p5b  : Evaluates Uniform 1.50b-VQ Zero-Shot (Mode A)
                         and Uniform 1.50b-VQ E2E-KL 5.3B (Mode A + Mode B full 110K prefill).
"""

import argparse
import gc
import json
import os
import sys
import time
import torch


from dsv41_engine import load_dsv41_engine, reset_kv_cache
from chunked_kv_engine import (
    enable_exact_chunked_prefill,
    capture_kv_snapshot,
    chunked_prefill,
    continue_from_snapshot,
)
from step5_self_distill import DistilledSharedExpert
from step5_v3_e2e_kl_distill import install_distilled_uniform_vq
from step6_long_horizon import (
    load_vq_bank_on_devs,
    set_tiered_lru,
    set_uniform_vq,
    has_repetition_loop,
)
from step7_135k_trace_builder import score_agent_turn70, score_probe2_audit
from step7_135k_phase1_teacher_lru import compute_kv_drift, score_turn70_teacher_forced

OUT_DIR = _os.path.join(_CFG_WORK_DIR, "eval_step7_135k")
CKPT_DIR = _CFG_CKPT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tiervq_and_1b", "uniform_1p5b"], required=True)
    args_cli = ap.parse_args()

    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    orders = [rstats["cal_counts"][l].argsort(descending=True).tolist() for l in range(40)]
    trace = torch.load(os.path.join(OUT_DIR, "trace_110k.pt"), map_location="cpu")
    snap_teacher = torch.load(os.path.join(OUT_DIR, "kv_110k_teacher.pt"), map_location="cpu")
    teacher_t70_cache = torch.load(os.path.join(OUT_DIR, "teacher_turn70_cache.pt"), map_location="cpu")

    prefix_ids = trace["prefix_ids"]
    turn70_suffix_ids = trace["turn70_suffix_ids"]
    probe2_suffix_ids = trace["probe2_suffix_ids"]
    t_gen70_ids = teacher_t70_cache["teacher_gen_ids"]

    gpu0_exp = 48 if args_cli.mode == "tiervq_and_1b" else 0
    model, tok, _ = load_dsv41_engine(
        max_batch_size=1, max_seq_len=147456,
        gpu0_experts_per_layer=gpu0_exp, gpu1_experts_per_layer=0,
        use_engram=True, dev0="cuda:0", dev1=None,
        expert_priority_orders=orders,
    )
    enable_exact_chunked_prefill(model)
    eos_id = tok.eos_token_id or 1

    orig_shared_list = [layer.ffn.shared_experts for layer in model.layers]
    orig_head_w = model.head.weight.data.clone()

    out_path = os.path.join(OUT_DIR, f"phase2_{args_cli.mode}_results.json")
    results = []
    def save_res():
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    def run_eval(name: str, setup_fn, run_mode_b: bool, save_kv_name: str = None, get_hit_fn=None):
        print(f"\n--- {name} ---", flush=True)
        # Mode A: Saved 110K Teacher KV -> Compressed Turn 70 & Probe 2 (fast!)
        setup_fn()
        t1 = time.time()
        mA_gen70, _ = continue_from_snapshot(model, snap_teacher, turn70_suffix_ids, max_new_tokens=384, eos_id=eos_id)
        mA_s = round(time.time() - t1, 1)
        mA_text = tok.decode(mA_gen70, skip_special_tokens=True)
        mA_rub = score_agent_turn70(mA_text, mA_gen70, has_repetition_loop)
        setup_fn()
        mA_dist = score_turn70_teacher_forced(model, snap_teacher, turn70_suffix_ids, t_gen70_ids, teacher_t70_cache, tok)
        setup_fn()
        mA_p2_ids, _ = continue_from_snapshot(model, snap_teacher, probe2_suffix_ids, max_new_tokens=256, eos_id=eos_id)
        mA_p2_text = tok.decode(mA_p2_ids, skip_special_tokens=True)
        mA_p2_rub = score_probe2_audit(mA_p2_text)
        print(
            f"  [{name} ModeA-TeacherKV] Turn70={mA_rub['score_out_of_6']}/6 | "
            f"KL={mA_dist['kl']} Top1={mA_dist['top1']}% Top5={mA_dist['top5']}% | "
            f"Probe2={mA_p2_rub['score_out_of_4']}/4 ({mA_s}s)",
            flush=True,
        )
        entry = {
            "name": name,
            "mode_a_teacher_kv": {
                "turn70_s": mA_s, "turn70_rubric": mA_rub, "turn70_distortion": mA_dist, "turn70_text": mA_text,
                "probe2_rubric": mA_p2_rub, "probe2_text": mA_p2_text,
            },
        }
        results.append(entry)
        save_res()

        if not run_mode_b:
            return

        # Mode B: TRUE 110K Compressed Prefill -> Own 110K KV Cache + KV Drift vs Teacher + Turn 70 & Probe 2!
        st = setup_fn()
        t0 = time.time()
        reset_kv_cache(model)
        # Use chunk_size=2048 so VQ dequantization runs 2x fewer times across 110K tokens while Indexer stays <1GB!
        _ = chunked_prefill(model, prefix_ids, chunk_size=2048, start_offset=0)
        mB_prefill_s = round(time.time() - t0, 1)
        hit_rate = get_hit_fn(st) if get_hit_fn else None
        snap_own = capture_kv_snapshot(model, len(prefix_ids), bsz=1)
        if save_kv_name:
            torch.save(snap_own, os.path.join(OUT_DIR, save_kv_name))
        kv_drift = compute_kv_drift(snap_own, snap_teacher)

        t1 = time.time()
        mB_gen70, _ = continue_from_snapshot(model, snap_own, turn70_suffix_ids, max_new_tokens=384, eos_id=eos_id)
        mB_s = round(time.time() - t1, 1)
        mB_text = tok.decode(mB_gen70, skip_special_tokens=True)
        mB_rub = score_agent_turn70(mB_text, mB_gen70, has_repetition_loop)
        mB_dist = score_turn70_teacher_forced(model, snap_own, turn70_suffix_ids, t_gen70_ids, teacher_t70_cache, tok)
        mB_p2_ids, _ = continue_from_snapshot(model, snap_own, probe2_suffix_ids, max_new_tokens=256, eos_id=eos_id)
        mB_p2_text = tok.decode(mB_p2_ids, skip_special_tokens=True)
        mB_p2_rub = score_probe2_audit(mB_p2_text)
        print(
            f"  [{name} ModeB-Own110K-KV] Prefill={mB_prefill_s}s (hit={hit_rate}%) | "
            f"KV cos L2/L20={kv_drift['L2']['overall']['cos']}/{kv_drift['L20']['overall']['cos']} | "
            f"Turn70={mB_rub['score_out_of_6']}/6 KL={mB_dist['kl']} Top1={mB_dist['top1']}% | "
            f"Probe2={mB_p2_rub['score_out_of_4']}/4",
            flush=True,
        )
        entry["mode_b_own_110k_kv"] = {
            "prefill_s": mB_prefill_s, "hot_hit_rate_110k": hit_rate, "kv_drift_vs_teacher": kv_drift,
            "turn70_s": mB_s, "turn70_rubric": mB_rub, "turn70_distortion": mB_dist, "turn70_text": mB_text,
            "probe2_rubric": mB_p2_rub, "probe2_text": mB_p2_text,
        }
        save_res()

    if args_cli.mode == "tiervq_and_1b":
        vq10 = load_vq_bank_on_devs(os.path.join(CKPT_DIR, "vq8d_1p00b.pt"), devs=("cuda:1",))
        run_eval(
            "2_TierVQ_MoE_K48_Cold1b (102GiB)",
            lambda: set_tiered_lru(model, orders, K=48, cold_vq=vq10, promote_every=2),
            run_mode_b=True,
            save_kv_name="kv_110k_tiervq_k48.pt",
            get_hit_fn=lambda st: round(100.0 * sum(s["hits"] for s in st) / max(1, sum(s["total"] for s in st)), 2),
        )
        run_eval(
            "3_Uniform_VQ8D_1.00b_RMS (76.7GiB_ZeroSSD)",
            lambda: set_uniform_vq(model, vq10),
            run_mode_b=True,
            save_kv_name="kv_110k_1p00b_rms.pt",
        )
    else:
        vq15 = load_vq_bank_on_devs(os.path.join(CKPT_DIR, "vq8d_1p50b_rms.pt"), devs=("cuda:0", "cuda:1"))
        run_eval(
            "4a_Uniform_VQ8D_1.50b_ZeroShot (108.4GiB_ZeroSSD)",
            lambda: set_uniform_vq(model, vq15),
            run_mode_b=False,
        )
        ck = torch.load(os.path.join(CKPT_DIR, "e2e_kl_1p50b_best.pt"), map_location="cpu")
        gammas = ck["gammas"].to("cuda:0")
        norm_w = ck["norm_w"].to("cuda:0")
        dist_shared = []
        for lid, layer in enumerate(model.layers):
            layer.hc_ffn_scale.data.copy_(ck["hc"][lid][0].to("cuda:0"))
            layer.hc_ffn_base.data.copy_(ck["hc"][lid][1].to("cuda:0"))
            layer.ffn_norm.weight.data.copy_(ck["hc"][lid][2].to("cuda:0"))
            ds = DistilledSharedExpert(orig_shared_list[lid], rank=16, use_bypass=False).to("cuda:0")
            ds.load_state_dict(ck["shared_sd"][lid])
            dist_shared.append(ds)
        run_eval(
            "4b_Uniform_VQ8D_1.50b_E2EKL_5.3B (108.4GiB_ZeroSSD)",
            lambda: install_distilled_uniform_vq(model, vq15, gammas, dist_shared, norm_w, orig_head_w),
            run_mode_b=True,
            save_kv_name="kv_110k_53b_1p50b.pt",
        )

    print(f"\n=== STEP 7 PHASE 2 ({args_cli.mode}) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
