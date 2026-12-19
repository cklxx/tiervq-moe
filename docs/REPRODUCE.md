# Reproduction Guide (复现指南)

This guide reproduces both the standalone `tiervq-moe` unit tests and the full 6-stage DeepSeek-V4.1-Flash 552B benchmark suite reported in [README.md](../README.md) and [docs/TECHNICAL_REPORT_ZH.md](TECHNICAL_REPORT_ZH.md).

---

## 1. Quick CPU/GPU Verification (No 552B Model Required, < 10 seconds)

Verify the core math — orthonormal FWHT-256, 6/8/10/12-bit packing roundtrips, SwiGLU RMS variance-preserving scaling ($\beta=1.0$ vs $\beta=0.0$), Hot-LRU + Cold-VQ zero-skip dispatch, and zero-byte E2E-KL LoRA merge exactness:

```bash
pip install -e ".[dev]"
pytest -v
tiervq-moe bench-swiglu --codebook 8d_256 --d-model 512 --d-inter 256
tiervq-moe memory-plan --hot-k 48 --cold-all
```

---

## 2. Full 552B DeepSeek-V4.1-Flash Reproduction

### Hardware & Environment Requirements
- **GPUs**:
  - Steps 1–5 & Step 6 VQ worker: **2 × 96 GB GPUs** (e.g., 2× NVIDIA H20 / H100 / B200) + ≥ 350 GB CPU RAM.
  - Step 6 Exact 552B Teacher: **4 × 96 GB GPUs** (holds all 299 GB MXFP4 experts 100% resident in VRAM for fast generation).
- **Software**: PyTorch ≥ 2.5 (CUDA 12.x/13.x), TileLang / Triton kernels from the DeepSeek-V4.1-Flash `inference/` directory, `safetensors`, `transformers`, `datasets`.

### Step 0: Configure Paths & Prepare Datasets

```bash
export TIERVQ_MODEL_DIR="/path/to/DeepSeek-V4.1-Flash"
export TIERVQ_WORK_DIR="$(pwd)/workspace"
export TIERVQ_GSM8K_DIR="$(pwd)/workspace/gsm8k"

python3 experiments/prepare_datasets.py
```

This generates:
- `$TIERVQ_WORK_DIR/wikitext_cal.jsonl` (150 calibration passages)
- `$TIERVQ_WORK_DIR/wikitext_val.jsonl` (100 held-out validation passages)
- `$TIERVQ_WORK_DIR/mmlu_1000.jsonl` (1,000 stratified questions across 22 MMLU subjects)
- `$TIERVQ_GSM8K_DIR/gsm8k_train320.jsonl` & `gsm8k_val80.jsonl`

---

### Step 1: Expert Weight Geometry & Neuron-Alignment Probe (~2 min, 1 GPU)

Verifies expert weight orthogonality (`0.001–0.004`), SwiGLU bijective neuron alignment (`0.028–0.041`), and SVD vs quantization error across layers `0, 10, 20, 30, 39`:

```bash
CUDA_VISIBLE_DEVICES=0 python3 experiments/step1_geometry_probe.py
# Output: $TIERVQ_WORK_DIR/probe_geometry_results.json
```

### Step 2: Universal Spherical Gaussian VQ Codebooks (~1 min, 1 GPU)

Trains data-free universal Gaussian VQ codebooks (`2d_8`, `4d_32/64/128/256`, `8d_256/1024/4096`) and benchmarks Layer-20 experts:

```bash
CUDA_VISIBLE_DEVICES=0 python3 experiments/step2_vq_codebook_probe.py
# Output: $TIERVQ_WORK_DIR/gaussian_vq_codebooks.pt
```

### Step 3: Real 552B Routing Skew & 27 Activation-Space Primitives (~15 min, 2 GPUs)

Profiles real 552B routing across 16K tokens, Static vs LRU hit rates, working-set growth (64 → 4,096 tok), and evaluates 27 compression primitives on real routed activations:

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 experiments/step3_routing_and_act_probe.py
# Output: $TIERVQ_WORK_DIR/routing_stats.pt, $TIERVQ_WORK_DIR/step3_results.json
```

### Step 4: End-to-End 82–150 GB Pareto Frontier (~1.5 hrs, 2 GPUs)

```bash
# 4a: Exact 552B Teacher + Static/LRU Skip + RouterRemap + Neuron-Prune + SVD
CUDA_VISIBLE_DEVICES=0,1 python3 experiments/step4a_baselines_and_lowrank.py

# 4b (Part 1): Packs 1.00b 8D-VQ (72 GB), runs beta=0.0/0.5/1.0 RMS ablation + TierVQ-MoE K=48/64
CUDA_VISIBLE_DEVICES=0,1 python3 experiments/step4b_vq_and_tiered.py

# 4b (Part 2): Packs 1.50b 8D-VQ (99 GB), runs 1.25b / 1.50b (4D & 8D) / 2.00b / Layer-Adaptive VQ
CUDA_VISIBLE_DEVICES=0,1 python3 experiments/step4b_part2_1p25_to_2p00.py
```

Expected headline checkpoints:
- `0_Exact_552B_MXFP4`: `PPL 2.966 | MMLU 78.5%`
- `9b_Tiered_LRU48_MXFP4_Cold1b`: `PPL 3.223 | KL 0.229 | Top1 86.5% | MMLU 77.5%`
- `9d_Tiered_LRU64_MXFP4_Cold1b`: `PPL 3.193 | KL 0.191 | Top1 87.8% | MMLU 76.5%`
- `8b_Uniform_VQ8D_1.50b_rms`: `PPL 3.982 | KL 0.518 | Top1 78.4% | MMLU 68.5%`

### Step 5: Zero-Byte End-to-End Logit-KL Self-Distillation (~3 hrs for 5.3A, 2 GPUs)

```bash
# (Optional) Cache 24x512=12,288 train-only teacher targets & reproduce local MSE negative results:
CUDA_VISIBLE_DEVICES=0,1 python3 experiments/step5a_local_mse_v1_ablation.py
CUDA_VISIBLE_DEVICES=0,1 python3 experiments/step5a_local_mse_v2_ablation.py

# True 40-layer End-to-End Logit-KL Self-Distillation (0 extra deployment bytes!):
CUDA_VISIBLE_DEVICES=0,1 python3 experiments/step5b_e2e_kl_distill.py
```

Expected checkpoint (`5.3A_E2E_KL_VQ8D_1.50b_Scalars`): `PPL 3.982 -> 3.674 (-30.3% of quantization gap)`, `KL 0.518 -> 0.451`, `Top1 78.4% -> 79.5%`.

### Step 6: Long-Horizon, GSM8K-32 & Stateful Multi-Turn Stress Test

```bash
# Exact 552B Teacher + LRU-144 Skip baselines (4 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 experiments/step6_long_horizon.py

# TierVQ-MoE K=48 + Cold 1.00b-VQ & Uniform 1.50b-VQ (2 GPUs, runs in parallel once teacher_long_cache.pt is written)
CUDA_VISIBLE_DEVICES=4,5 python3 experiments/step6_vq_worker.py
```

Expected checkpoint (`2_Tiered_LRU48_MXFP4_Cold1b`): `GSM8K 87.5% (28/32, 0% loops)`, `3.5K LongDocs PPL 2.670 / KL 0.205 (0-512: 0.204 -> 2k-3.5k: 0.197, zero drift)`.
