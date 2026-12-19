"""Prepare calibration and evaluation datasets (WikiText-2, MMLU-1000, GSM8K) from HuggingFace.

Usage:
    export TIERVQ_WORK_DIR=./workspace
    python3 experiments/prepare_datasets.py
"""

import json
import os
from datasets import load_dataset

from common_config import (
    GSM8K_DIR,
    GSM8K_TRAIN_PATH,
    GSM8K_VAL_PATH,
    MMLU_1000_PATH,
    WIKITEXT_CAL_PATH,
    WIKITEXT_VAL_PATH,
    WORK_DIR,
)


def prepare_wikitext() -> None:
    ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ds_val = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")

    def pack_passages(ds, max_passages: int, min_chars: int = 800):
        out, buf = [], ""
        for row in ds:
            t = row["text"].strip()
            if not t:
                continue
            buf = (buf + "\n" + t) if buf else t
            if len(buf) >= min_chars:
                out.append({"text": buf})
                buf = ""
                if len(out) >= max_passages:
                    break
        return out

    cal = pack_passages(ds_train, max_passages=150)
    val = pack_passages(ds_val, max_passages=100)
    with open(WIKITEXT_CAL_PATH, "w") as f:
        for r in cal:
            f.write(json.dumps(r) + "\n")
    with open(WIKITEXT_VAL_PATH, "w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")
    print(f"Prepared WikiText: cal={len(cal)} -> {WIKITEXT_CAL_PATH}, val={len(val)} -> {WIKITEXT_VAL_PATH}")


def prepare_mmlu() -> None:
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj = {}
    for row in ds:
        by_subj.setdefault(row["subject"], []).append(row)
    subjects = sorted(by_subj.keys())[:22]
    rows = []
    idx = 0
    while len(rows) < 1000:
        added = False
        for s in subjects:
            if idx < len(by_subj[s]):
                r = by_subj[s][idx]
                rows.append({
                    "subject": s,
                    "question": r["question"],
                    "choices": r["choices"],
                    "answer": int(r["answer"]),
                })
                added = True
                if len(rows) >= 1000:
                    break
        if not added:
            break
        idx += 1
    with open(MMLU_1000_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Prepared MMLU-1000: {len(rows)} questions across {len(subjects)} subjects -> {MMLU_1000_PATH}")


def prepare_gsm8k() -> None:
    os.makedirs(GSM8K_DIR, exist_ok=True)
    ds_tr = load_dataset("openai/gsm8k", "main", split="train")
    ds_te = load_dataset("openai/gsm8k", "main", split="test")

    def to_chat_rows(ds, limit: int):
        out = []
        for i in range(min(limit, len(ds))):
            q = ds[i]["question"]
            ans = ds[i]["answer"].split("####")[-1].strip()
            out.append({
                "prompt": [{"role": "user", "content": q}],
                "label": ans,
            })
        return out

    with open(GSM8K_TRAIN_PATH, "w") as f:
        for r in to_chat_rows(ds_tr, 320):
            f.write(json.dumps(r) + "\n")
    with open(GSM8K_VAL_PATH, "w") as f:
        for r in to_chat_rows(ds_te, 80):
            f.write(json.dumps(r) + "\n")
    print(f"Prepared GSM8K: train=320, val=80 -> {GSM8K_DIR}")


if __name__ == "__main__":
    os.makedirs(WORK_DIR, exist_ok=True)
    prepare_wikitext()
    prepare_mmlu()
    prepare_gsm8k()
