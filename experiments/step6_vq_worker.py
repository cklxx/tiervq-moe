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
import os
import sys
import time
import torch

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import load_dsv41_engine
from step6_long_horizon import (
    load_vq_bank_on_devs,
    build_long_docs,
    build_multiturn_sessions,
    eval_long_positional_drift,
    eval_gsm8k,
    eval_multiturn_sessions,
    set_tiered_lru,
    set_uniform_vq,
)

DEVICE = "cuda:0"
OUT_DIR = _CFG_EVAL6
CKPT_DIR = _CFG_CKPT_DIR


def main():
    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    orders = [rstats["cal_counts"][l].argsort(descending=True).tolist() for l in range(40)]
    t_long_cache = torch.load(os.path.join(OUT_DIR, "teacher_long_cache.pt"), map_location="cpu")

    # Stage 1: Hot-64 MXFP4 on GPU0 (48GB + 12.8GB core = 61GB) + Cold 1.00b-VQ on GPU1 (76GB) -> 100% 2-GPU VRAM!
    model, tok, args = load_dsv41_engine(
        max_batch_size=8, max_seq_len=4096,
        gpu0_experts_per_layer=64, gpu1_experts_per_layer=0,
        use_engram=True, dev0="cuda:0", dev1=None,
        expert_priority_orders=orders,
    )
    gsm_items = [json.loads(l) for l in open(_CFG_GSM_VAL)][:32]
    long_docs = build_long_docs(tok, n_docs=4, doc_len=3584)
    sessions = build_multiturn_sessions()

    results = []
    def record(entry):
        results.append(entry)
        with open(os.path.join(OUT_DIR, "step6_vq_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ==================== MODEL A: Tiered LRU-48 MXFP4 + Cold 1.00-bit 8D-VQ (106 GB, ZERO SKIP!) ====================
    print("\n--- [A] Tiered LRU-48 MXFP4 + Cold 1.00b-VQ (106 GB) ---", flush=True)
    vq10 = load_vq_bank_on_devs(os.path.join(CKPT_DIR, "vq8d_1p00b.pt"), devs=("cuda:1",))
    st = set_tiered_lru(model, orders, K=48, cold_vq=vq10, promote_every=2)
    ld = eval_long_positional_drift(model, long_docs, teacher_long_cache=t_long_cache)[0]
    print(f"  [A] LongDocs done: overall_ppl={ld['overall_ppl']} kl={ld['overall_kl']} (0-512:{ld['0_512']['kl']} -> 2k-3.5k:{ld['2048_3583']['kl']})", flush=True)
    st = set_tiered_lru(model, orders, K=48, cold_vq=vq10, promote_every=2)
    g = eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384)
    print(f"  [A] GSM8K done: acc={g['gsm8k_acc']}% ({g['gsm8k_correct']}) loop={g['loop_rate']}% ({g['wall_s']}s)", flush=True)
    st = set_tiered_lru(model, orders, K=48, cold_vq=vq10, promote_every=2)
    m = eval_multiturn_sessions(model, tok, sessions)
    hit = round(100.0 * sum(s["hits"] for s in st) / max(1, sum(s["total"] for s in st)), 2)
    print(f"  [A] MultiTurn done: overall={m['mt_overall']}% (early={m['mt_early_t12']}%, late={m['mt_late_t56']}%, turns={m['mt_turn_counts']}, loop={m['mt_loop_rate']}%, hit={hit}%, {m['wall_s']}s)", flush=True)
    record({"name": "2_Tiered_LRU48_MXFP4_Cold1b (106GB)", "long_drift": ld, "gsm8k": g, "multiturn": m, "mt_hot_hit_rate": hit})

    # Free GPU0 MXFP4 cache + GPU1 vq10 so GPU0+GPU1 hold 116GB Uniform 1.50-bit 8D-VQ 100% resident!
    for layer in model.layers:
        layer.ffn.custom_forward = None
    del vq10
    for bank in model._banks:
        bank.n_gpu0 = bank.n_gpu1 = 0
        bank.g0_slot.clear(); bank.g1_slot.clear()
        bank.w1_w_g0 = bank.w1_s_g0 = bank.w2_w_g0 = bank.w2_s_g0 = bank.w3_w_g0 = bank.w3_s_g0 = None
        bank.w1_w_g1 = bank.w1_s_g1 = bank.w2_w_g1 = bank.w2_s_g1 = bank.w3_w_g1 = bank.w3_s_g1 = None
    gc.collect(); torch.cuda.empty_cache()

    # ==================== MODEL B: Uniform 1.50-bit 8D-VQ (116 GB, ZERO SSD!) ====================
    print("\n--- [B] Uniform 1.50-bit 8D-VQ (116 GB, ZERO SSD!) ---", flush=True)
    vq15 = load_vq_bank_on_devs(os.path.join(CKPT_DIR, "vq8d_1p50b_rms.pt"), devs=("cuda:0", "cuda:1"))
    set_uniform_vq(model, vq15)
    ld = eval_long_positional_drift(model, long_docs, teacher_long_cache=t_long_cache)[0]
    print(f"  [B] LongDocs done: overall_ppl={ld['overall_ppl']} kl={ld['overall_kl']} (0-512:{ld['0_512']['kl']} -> 2k-3.5k:{ld['2048_3583']['kl']})", flush=True)
    g = eval_gsm8k(model, tok, gsm_items, batch_size=8, max_new_tokens=384)
    print(f"  [B] GSM8K done: acc={g['gsm8k_acc']}% ({g['gsm8k_correct']}) loop={g['loop_rate']}% ({g['wall_s']}s)", flush=True)
    m = eval_multiturn_sessions(model, tok, sessions)
    print(f"  [B] MultiTurn done: overall={m['mt_overall']}% (early={m['mt_early_t12']}%, late={m['mt_late_t56']}%, turns={m['mt_turn_counts']}, loop={m['mt_loop_rate']}%, {m['wall_s']}s)", flush=True)
    record({"name": "3_Uniform_VQ8D_1.50b_rms (116GB_ZeroSSD)", "long_drift": ld, "gsm8k": g, "multiturn": m})

    print("\n=== STEP 6 VQ WORKER COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
