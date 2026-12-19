"""Centralized path & environment configuration for TierVQ-MoE experiments.

Configure via environment variables before running any experiment script:
    export TIERVQ_MODEL_DIR="/path/to/DeepSeek-V4.1-Flash"
    export TIERVQ_WORK_DIR="./workspace"
    export TIERVQ_GSM8K_DIR="./workspace/gsm8k"
"""

import os
import sys

EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXPERIMENTS_DIR)
for p in (REPO_ROOT, EXPERIMENTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

MODEL_DIR = os.environ.get("TIERVQ_MODEL_DIR", os.path.join(REPO_ROOT, "models", "DeepSeek-V4.1-Flash"))
WORK_DIR = os.environ.get("TIERVQ_WORK_DIR", os.path.join(REPO_ROOT, "workspace"))
GSM8K_DIR = os.environ.get("TIERVQ_GSM8K_DIR", os.path.join(WORK_DIR, "gsm8k"))

CKPT_DIR = os.path.join(WORK_DIR, "ckpts")
EVAL_STEP4_DIR = os.path.join(WORK_DIR, "eval_step4")
EVAL_STEP5_DIR = os.path.join(WORK_DIR, "eval_step5")
EVAL_STEP6_DIR = os.path.join(WORK_DIR, "eval_step6")

CODEBOOKS_PATH = os.path.join(WORK_DIR, "gaussian_vq_codebooks.pt")
ROUTING_STATS_PATH = os.path.join(WORK_DIR, "routing_stats.pt")
WIKITEXT_CAL_PATH = os.path.join(WORK_DIR, "wikitext_cal.jsonl")
WIKITEXT_VAL_PATH = os.path.join(WORK_DIR, "wikitext_val.jsonl")
MMLU_1000_PATH = os.path.join(WORK_DIR, "mmlu_1000.jsonl")
GSM8K_TRAIN_PATH = os.path.join(GSM8K_DIR, "gsm8k_train320.jsonl")
GSM8K_VAL_PATH = os.path.join(GSM8K_DIR, "gsm8k_val80.jsonl")

for d in (WORK_DIR, CKPT_DIR, EVAL_STEP4_DIR, EVAL_STEP5_DIR, EVAL_STEP6_DIR):
    os.makedirs(d, exist_ok=True)
