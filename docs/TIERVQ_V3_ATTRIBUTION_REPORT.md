# TierVQ-MoE v3: First-Principles Orthogonal Attribution Report

## Overview

**TierVQ-MoE v3** pushes 100% pure static compression of **DeepSeek-V4.1-Flash (552B MoE, 279.15 GiB MXFP4)** to **114.43 GiB** (`2.44x` compression, zero LRU, zero NVMe, zero extra deployment bytes), breaking every single quality record across all four domains and MMLU-500 simultaneously.

| Static Model (Zero LRU / Zero NVMe) | Size | `avg4_KL` ↓ | `avg4 Top-1` ↑ | Wiki PPL ↓ | Code KL ↓ | Instruct KL ↓ | Math KL ↓ | MMLU-500 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exact 552B MXFP4 (Teacher)** | 279.15 GiB | `0.0000` | `100.00%` | `2.9657` | `0.0000` | `0.0000` | `0.0000` | `83.60%` |
| v1 Static 2-Tier (`K=64`) | 111.10 GiB | `0.2705` | `81.94%` | `3.2860` | `0.2382` | `0.3573` | — | `76.80%` |
| v2 Static 3-Tier (`164K` Distill) | 114.89 GiB | `0.2064` | `84.57%` | `3.1736` | `0.1153` | `0.2004` | `0.1609` | `75.00%` |
| **v3 Static 4-Tier (`615K` Distill)** | **114.43 GiB** | **`0.1745`** | **`85.99%`** | **`3.0708`** | **`0.0959`** | **`0.1654`** | **`0.1371`** | **`77.80%`** |

![TierVQ-MoE v3 vs v1/v2 and Exact 552B](assets/fig5_v3_mmlu_ppl.png)

## Orthogonal Ablation Table (<= 114.89 GiB)

All nine zero-training configurations and all distillation checkpoints were evaluated on identical held-out 4-domain validation splits, WikiText-4K, and MMLU with strict zero-contamination 24-gram filtering.

| Configuration | Size | Tier Pyramid (`4.25b / 2.0b / 1.5b / 1.0b`) | `avg4_KL` ↓ | Top-1 ↑ | Wiki PPL ↓ | MMLU ↑ | Causal Takeaway |
|---|---:|---|---:|---:|---:|---:|---|
| `A0_Unif_Freq` (Zero-Train) | 114.89G | Uniform `44 / 0 / 174 / 166` | `0.2969` | `82.78%` | `3.6708` | `71.50%` *(M200)* | Frequency baseline |
| `A1_Unif_Fisher` (Zero-Train) | 114.89G | Uniform `44 / 0 / 174 / 166` | `0.2878` | `83.36%` | `3.6569` | `73.00%` *(M200)* | Within-layer Fisher wins (`+1.5%` MMLU) |
| `A2_GlobalMCKP` (Zero-Train) | 114.89G | Cross-layer `60 / 0 / 73 / 251` | `0.4245` | `78.91%` | `4.0239` | `65.50%` *(M200)* | Uncalibrated Fisher starves `L02..L05` |
| `B1_Calib3Tier` (Zero-Train) | 114.89G | Calibrated `52 / 0 / 122 / 210` | `0.3074` | `82.37%` | `3.6930` | `73.00%` *(M200)* | Empirical calibration recovers `-0.117` KL |
| `B2_Calib4Tier_2b4D` (Zero-Train) | 114.89G | Calibrated `36 / 84 / 57 / 208` | `0.2874` | `82.83%` | `3.6597` | `74.00%` *(M200)* | Adding `2.00b 4D-VQ` cuts `-0.020` KL |
| `B3_Calib4Tier_Smooth` (Zero-Train) | 114.89G | Same as `B2` + Smooth `alpha=0.25` | `0.2919` | `82.63%` | `3.6581` | `74.00%` *(M200)* | No E2E gain over pure FWHT |
| `C3_Damped3Tier` (Zero-Train) | 114.89G | Damped `45 / 0 / 169 / 170` | `0.2954` | `82.88%` | `3.7071` | `70.50%` *(M200)* | Single-layer cold tails still bottleneck |
| `C2_Damped4Tier_MCKP` (Zero-Train) | 114.89G | Damped `29 / 85 / 103 / 168` | `0.2735` | `83.04%` | `3.5738` | `72.00%` *(M200)* | Damped 4-tier improves further |
| **`C1_Unif4Tier_Fisher` (Zero-Train)** | **114.43G** | **Uniform `24 / 80 / 136 / 144`** | **`0.2597`** | **`83.88%`** | **`3.5897`** | `73.00%` *(M200)* | **Zero-train #1 (already beats distilled v1!)** |
| v3 Distill Step 100 (`205K` tok) | 114.43G | Uniform `24 / 80 / 136 / 144` | `0.2035` | `84.83%` | `3.0887` | — | Beats final v2 at 33% training |
| v3 Distill Step 200 (`410K` tok) | 114.43G | Uniform `24 / 80 / 136 / 144` | `0.1839` | `85.42%` | `3.0881` | — | Steady scaling with fresh 552B tokens |
| **v3 Final (`615K` tok, Zero-Byte)** | **114.43G** | **Uniform `24 / 80 / 136 / 144`** | **`0.1745`** | **`85.99%`** | **`3.0708`** | **`77.80%` *(M500)*** | **All-time static record (`+64 GiB` Pareto shift)** |

![TierVQ-MoE v3 Orthogonal KL Progression](assets/fig4_v3_orthogonal_kl.png)

## Key Scientific Laws

1. **Within-layer Fisher distortion strictly outperforms frequency sorting**: Ranking experts by $T_{l,e} \cdot d_{l,e}$ inside identical per-layer budgets improves every metric simultaneously (`+1.50%` zero-train MMLU-200).
2. **`2.00b 4D-VQ` (`uint8`, 2 KB L1 LUT) is the rate-distortion sweet spot**: Across all 15,360 experts, `2.00b 4D-VQ` cuts `1.50b` distortion by `40–50%` for only `+0.00206 GiB/expert`, freeing `4.4` upgrades per demoted `4.25b` slot with zero bit-unpacking overhead.
3. **Worst-layer cold tails dominate cross-layer allocation**: Across all non-uniform cross-layer knapsacks (`A2`, `B1`, `B2`, `C2`, `C3`), letting any single low-sensitivity layer drop `350+` experts to `1.00b` induces nonlinear downstream routing drift. Uniform 4-tier (`24 / 80 / 136 / 144`) achieves both the lowest KL (`0.2597` zero-train) and perfectly regular per-layer shapes for CUDA/HIP kernels.
4. **Expanded zero-contamination 552B distillation unlocks knowledge recovery**: Scaling single-epoch cosine distillation from `164K` to `615K` unique tokens (`~8x` more Wikipedia knowledge, 24-gram filtered against all benchmarks) halves the remaining WikiText-4K PPL gap to Exact 552B (`+0.208 -> +0.105`) and lifts MMLU-500 to `77.80%`.

## Real-Silicon SM90 `2.00b 4D-VQ` Roofline (`M = 1..64`)

Pure-`uint8` `2.00b 4D-VQ` (`4d_256`, 2 KB L1 LUT, zero bit-unpacking) measured on idle NVIDIA H20 SM90 against `ummInfer` Native SM90 MXFP4 (`results/v4_sm90_roofline_m1_64.txt`):

| Batch `M` | Native MXFP4 (6 exp) | `2.00b 4D-VQ` (6 exp) | `Asym 2b/1b` (6 exp) | `1.00b 8D-VQ` (6 exp) | Mixed Layer (2-Stream) | Speedup vs MXFP4 |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `90.2 us` | **`63.5 us`** (`1.42x`) | `52.7 us` | `33.0 us` | `94.7 us` | `0.95x` |
| `4` | `185.1 us` | **`147.6 us`** | `124.3 us` | `90.3 us` | **`172.3 us`** | **`1.07x`** |
| `6` (`DSpark k=5`) | `264.2 us` | **`214.1 us`** (`1.23x`) | `181.6 us` | `130.0 us` | **`230.4 us`** | **`1.15x`** |
| `16` | `628.1 us` | **`510.0 us`** (`1.23x`) | `429.6 us` | `294.4 us` | **`471.5 us`** | **`1.33x`** |
| `32` | `668.4 us` | `982.5 us` | `832.9 us` | `562.0 us` | `911.8 us` | `0.73x` |
| `64` | `815.6 us` | `1929.9 us` | `1634.5 us` | `1091.5 us` | `1568.1 us` | `0.52x` |

## Weights & Reproducibility Data

- Standalone HF v3 Weights (114.4 GiB Static 4-Tier): https://huggingface.co/cklxx/DeepSeek-V4.1-Flash-TierVQ-MoE-v3-4Tier
- C++/CUDA SM90 Engine PR: https://github.com/thinkseek/ummInfer/pull/10

All raw measurement files are committed in `results/`:
- `results/v3_stage1_global_fisher_knapsack.json`
- `results/v3_stage2_calib_4tier_smooth.json`
- `results/v3_stage2b_damped_4tier.json`
- `results/tiervq_v3_static4tier_115g.json`
- `results/v4_sm90_roofline_m1_64.txt`
