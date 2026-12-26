# TierVQ-MoE v4: Complete 8-Dimension Deep Audit & Hardware-Algorithm Co-Design

## Executive Summary

Following TierVQ-MoE v3 (`114.43 GiB`, `0.1745` 4-domain KL, `77.80%` MMLU-500), we systematically closed **all eight remaining algorithmic, evaluation, and hardware dimensions** on DeepSeek-V4.1-Flash (552B MoE, 279.15 GiB MXFP4) with controlled experiments on real NVIDIA H20 silicon.

### Complete Pure-Static Portfolio (`100.88 GiB` to `279.15 GiB`, Zero LRU / Zero NVMe)

| Model | Footprint | Pure `uint8` | Free RAM on 128 GiB | `avg4_KL` ↓ | `avg4 Top-1` ↑ | Wiki PPL ↓ | MMLU-500 ↑ | Best Use Case |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **Exact 552B MXFP4** | 279.15 GiB | — | OOM | `0.0000` | `100.00%` | `2.9657` | `83.60%` | 4×H20 Reference |
| **v3 4-Tier (`615K`)** | **114.43 GiB** | No (12-bit) | 13.6 GiB | **`0.1745`** | **`85.99%`** | `3.0708` | **`77.80%`** | Peak KL & MMLU-500 |
| **v3 + EM Re-Selection** | **114.43 GiB** | No (12-bit) | 13.6 GiB | `0.1760` | `85.80%` | `3.0420` | `79.00%` *(M200)* | Post-distill EM gain |
| **v4 Pure-`uint8` (`240 KB` Learnable CB)** | **114.43 GiB** | **Yes (0-Unpack)** | 13.6 GiB | `0.1943` | `85.54%` | **`3.0278`** | `77.40%` | Fastest decode kernel + lowest PPL |
| **v4 `LC100` Long-Context (`240 KB` CB)** | **100.88 GiB** | No (12-bit) | **27.1 GiB** | `0.2246` | `84.34%` | `3.1913` | `74.40%` | Single-machine 128 GiB + 100K KV |
| v2 3-Tier (`164K`) | 114.89 GiB | No (12-bit) | 13.1 GiB | `0.2064` | `84.57%` | `3.1736` | `75.00%` | Prior static baseline |
| v1 2-Tier (`K=64`) | 111.10 GiB | Yes | 16.9 GiB | `0.2705` | `81.94%` | `3.2860` | `76.80%` | Original 2-tier |

![TierVQ-MoE Pure-Static Portfolio](assets/fig7_v4_portfolio_ppl_mmlu.png)

---

## Findings Across All 8 Audited Dimensions

### 1. SwiGLU Internal Asymmetric Bitwidth (`W1/W3` vs `W2`) — Reversed by Data

Measuring real Fisher-weighted output MSE on 8 layers × 32 top experts falsified the naive assumption that nonlinear `W1/W3` should receive more bits than linear `W2`:

| Matrix Bitwidth (`W1/W3` / `W2`) | Effective Bits | Relative Fisher MSE ↓ | Error Drop / Bit ↑ |
|---|---:|---:|---:|
| `Sym_1.00b` (`1b / 1b`) | 1.062 bpw | `1.0000` | — |
| **`Asym_W13_1b_W2_2b` (`1b / 2b`)** | **1.396 bpw** | **`0.7509`** | **`0.747`** |
| **`Sym_1.50b` (`1.5b / 1.5b`)** | **1.562 bpw** | **`0.5591`** | **`0.882`** |
| `Asym_W13_2b_W2_1b` (`2b / 1b`) | 1.729 bpw | `0.6385` *(worse than 1.50b)* | `0.542` |
| `Sym_2.00b` (`2b / 2b`) | 2.062 bpw | **`0.3118`** | `0.688` |

**Causal mechanism**: `W2` sits at the expert output boundary; compressing `W2` to `1.00b` imposes an irreducible noise floor regardless of `W1/W3` precision. Full-model evaluation confirmed this directly (`U3_Asym_W13_2b_W2_1b` degraded zero-train MMLU-200 by `-6.0%` vs `U1`).

### 2. Per-Layer K-Means + Differentiable 2 KB `W2` Codebooks (`240 KB` Total)

- Offline 15-iteration GPU K-means per layer (`80 KB` for `4d_256`, `160 KB` for `8d_256`) reduced zero-training Fisher MSE by `-1.08%` (`2.00b`) and `-0.64%` (`1.00b`).
- Making the 40 per-layer `W2` codebooks end-to-end differentiable during distillation (`cb20_shift = 0.318`) drove **`v4 Pure-uint8` (`114.43 GiB`) to an all-time pure-static WikiText-4K PPL record of `3.0278`** (`+0.062` from Exact 552B) and **`77.40%` MMLU-500** in only **150 steps** (half of v3's training budget).

### 3. Pure `uint8` Zero-Bit-Unpacking 3-Tier (`H24 + W20=148 + C10=212`)

Eliminating 12-bit `1.50b` unpacking altogether simplifies CUDA/HIP kernels to two pure byte-aligned `uint8` LUTs (`4d_256` and `8d_256`) while achieving **`3.0278` Wiki PPL**, **`77.40%` MMLU-500**, and **`0.1943` 4-domain KL** (`85.54%` Top-1, `0.1048` Code KL) at `114.43 GiB`.

### 4. Post-Distillation EM Expert Re-Selection

After v3 distillation, `PARGate` and `SharedExpert` adaptation shifted **9.5%** of per-layer Hot-24 experts and **12.0%** of Warm20-80 experts. Swapping to post-distill rankings immediately cut Wiki PPL (`3.0708 → 3.0573`) with zero retraining; a 20-step cosine polish pushed **Wiki PPL to `3.0420`** and **MMLU-200 to `79.00%`** (`avg4_KL = 0.1760`).

### 5. Complete Generative & 134,708-Token Long-Context Audit of `TierVQ-MoE v3`

| Benchmark | Exact 552B (279.15 GiB) | **TierVQ-MoE v3 (114.43 GiB Static)** | Result |
|---|---:|---:|---|
| **GSM8K-80 Greedy CoT** | `87.50%` (70/80) | **`88.75%` (71/80, `1.25%` loop)** | Matches / exceeds 552B |
| **Frontier Hard Coding-12** (`6 LCB-v6 + 6 BCB`) | `1/12` (`8.33%`) | **`1/12` (`8.33%`, `0.0%` loop)** | Exact pass@1 parity |
| **134,708-Token 64-Turn Agent Trace (Mode A)** | `6/6` | **`Turn 70 = 6/6`, `KL = 0.0272`, `Top-1 = 95.31%`** | Beats dynamic LRU `0.0308` |
| **134,708-Token 64-Turn Agent Trace (Mode B Own-KV)** | `6/6`, `4/4` | **`Turn 70 = 6/6`, `Probe 2 = 4/4`, `KL = 0.0424`, `Top-1 = 94.14%`** | Full pass (`L2` KV cos `0.988`) |

### 6. MMLU-500 Residual Gap Attribution

Subject breakdown across all 500 questions showed factual subjects already near 552B parity (`human_aging 83.3%`, `human_sexuality 81.6%`, `macroeconomics 78.6%`, `geography 78.0%`), while **4 of the 5 weakest subjects were quantitative math** (`high_school_statistics 66.7%`, `high_school_mathematics 68.2%`, `elementary_mathematics 70.0%`, `abstract_algebra 72.0%`), directly mirroring the strict 24-gram filter that yielded only 33 new math chunks vs 384 wiki chunks.

### 7. `100.88 GiB` Long-Context-Headroom Edition (`LC100`)

Compressing to **`100.88 GiB`** (`H12 + W20=48 + W15=112 + C10=212` + 240 KB learnable `W2` codebooks) leaves **27.1 GiB free on a 128 GiB unified-memory workstation** for OS + 100K KV Cache while still achieving **`0.2246` 4-domain KL** (`-17.0%` vs 111.1 GiB v1), **`84.34%` Top-1**, **`3.1913` Wiki PPL**, and **`74.40%` MMLU-500** (nearly matching 114.9 GiB v2 while saving 14.0 GiB).

### 8. Hopper SM90 `M = 1..64` Roofline (`EF-SC-LUT` vs Native MXFP4)

| Batch `M` | Native MXFP4 (6 exp) | `2.00b 4D-VQ` (`uint8`) | `Asym 2b/1b` (`uint8`) | `1.00b 8D-VQ` (`uint8`) | `Mix 2H+2A+2C` (2-Stream) | Speedup vs MXFP4 |
|---|---:|---:|---:|---:|---:|---:|
| `M = 1` (Decode) | 147.4 μs | **102.4 μs** | **51.8 μs** | **32.3 μs** | **121.4 μs** | **1.21×** |
| `M = 6` (`DSpark`) | 407.7 μs | **328.3 μs** | **239.9 μs** | **153.1 μs** | 478.9 μs | 0.85× |
| `M = 8` | 517.9 μs | **365.1 μs** | **349.2 μs** | **265.9 μs** | **391.4 μs** | **1.32×** |
| `M = 16` | 1003.1 μs | **790.2 μs** | **715.5 μs** | **450.0 μs** | **802.0 μs** | **1.25×** |
| `M = 32` (Prefill) | **1038.3 μs** | 1516.7 μs | 1449.6 μs | **772.5 μs** | 1509.4 μs | 0.69× |
| `M = 64` (Prefill) | **1100.3 μs** | 3128.5 μs | 2453.8 μs | 1675.9 μs | 2455.0 μs | 0.45× |

![Hopper SM90 Roofline M=1..64](assets/fig6_v4_sm90_roofline.png)

**Exact hardware crossover**: `M* ≈ 20–24`. Production engines should dispatch `M ≤ 20` (Decode & `DSpark` verification) to zero-multiply `EF-SC-LUT` (`1.2×–4.5×` faster than MXFP4) and `M ≥ 24` (Prefill) to per-expert VQ-to-BF16 dequantization followed by TensorCore GEMM.

## Raw Reproducibility Artifacts

- `results/v3_full_generative_110k_eval.json`
- `results/v4_algo_frontier_ablation.json`
- `results/v4_phase2_em_codebook_lc100.json`
- `results/v4_sm90_roofline_m1_64.txt`
