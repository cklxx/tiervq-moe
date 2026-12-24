# Quality vs. Size Pareto Frontier of a 552B MoE (33 GiB to 279 GiB)

This report maps the full compression spectrum of **DeepSeek-V4.1-Flash** (552B backbone, 40 layers × 384 routed experts, 279.1 GiB native MXFP4) from **32.6 GiB to 279.1 GiB** under 100% static, zero-LRU, zero-NVMe evaluation, and validates the resulting design rules in **TierVQ-MoE v2** (`114.9 GiB` Static 3-Tier).

## Core Scaling Laws

Across 34 non-zero operating points spanning 4 distinct compression families (`Pure Skip`, `4b+1.00b`, `4b+1.50b`, and `3-Tier`), token-level Top-1 disagreement obeys a single universal power law ($R^2 = 0.9960$):

$$1 - \mathrm{Top1} = 0.3224 \cdot \mathrm{KL}^{0.5207}$$

The exponent `0.521` closely matches the square-root scaling predicted by Pinsker's inequality ($\mathrm{TV} \le \sqrt{\mathrm{KL}/2}$).

Expressed against uncovered cold-expert routing traffic $\mathrm{miss} = 1 - \mathrm{Hit}_{\mathrm{Hot}}$, logit KL separates cleanly by fallback precision:

$$\mathrm{KL}_{\mathrm{Skip}} = 3.429 \cdot \mathrm{miss}^{1.097}, \quad \mathrm{KL}_{1.0\mathrm{b}} = 0.721 \cdot \mathrm{miss}^{0.767}, \quad \mathrm{KL}_{1.5\mathrm{b}} = 0.358 \cdot \mathrm{miss}^{0.586}$$

Replacing dropped cold experts with 1.50-bit Hadamard 8D-VQ cuts the distortion prefactor by **89.6%** relative to skipping and **50.4%** relative to 1.00-bit 8D-VQ.

## Quality vs. Size Frontier

![4-Domain Logit KL vs Model Size Pareto Frontier](./assets/fig1_pareto_kl_vs_size.png)

At identical 4-domain KL (`Wiki / Instruct / Math / Code`), vector-quantized fallbacks shift the entire Pareto frontier left by **83–95 GiB** relative to skipping:

| Target `avg4_KL` | Pure Skip | `4b + 1.00b` | `4b + 1.50b` | Saved vs Skip | Saved vs `1.00b` |
|---:|---:|---:|---:|---:|---:|
| `0.35` | `209.9 GiB` | `138.7 GiB` | **`115.3 GiB`** | **`-94.6 GiB`** | `-23.4 GiB` |
| `0.25` | `231.7 GiB` | `178.1 GiB` | **`141.2 GiB`** | **`-90.5 GiB`** | `-36.9 GiB` |
| `0.20` | unreachable | `202.6 GiB` | **`162.6 GiB`** | — | **`-40.0 GiB`** |
| `0.15` | unreachable | `228.9 GiB` | **`201.5 GiB`** | — | `-27.4 GiB` |

Three distinct regimes partition the frontier:

| Size Regime | Dominant Architecture | KL Drop per `+10 GiB` | Engineering Role |
|---|---|---:|---|
| `77 → 116 GiB` | 3-Tier (`4b + 1.50b + 1.00b`) | `-0.138` | 128 GB workstation regime |
| `116 → 166 GiB` | 2-Tier (`4b + 1.50b`, zero 1.0b) | `-0.030` | Main Pareto sweet spot |
| `166 → 222 GiB` | 2-Tier (`4b + 1.50b`) | `-0.012` | Flat diminishing-returns tail (`11×` flatter) |

## Downstream MMLU-200 & Top-1 Saturation

![MMLU-200 and Top-1 Agreement Along the Pareto Frontier](./assets/fig2_pareto_mmlu_top1_vs_size.png)

Zero-training MMLU-200 measured along the Pareto envelope saturates well before full 552B size:

| Configuration (Zero-Training) | Size | `avg4_KL` ↓ | `avg4 Top-1` ↑ | Wiki PPL ↓ | MMLU-200 ↑ |
|---|---:|---:|---:|---:|---:|
| Uniform `1.00b` (`H0+C384`) | `77.4 GiB` | `0.8749` | `68.71%` | `6.107` | `52.0%` |
| Uniform `1.50b` (`H0+W384`) | `109.1 GiB` | `0.4104` | `79.00%` | `3.957` | `73.5%` |
| 3-Tier (`H44+W174+C166`) | `114.9 GiB` | `0.3553` | `80.76%` | `3.559` | `73.0%` |
| `4b+1.5b` (`H48+W336`) | `130.3 GiB` | `0.2809` | `82.92%` | `3.489` | `76.5%` |
| `4b+1.5b` (`H96+W288`) | `151.6 GiB` | `0.2251` | `84.81%` | `3.174` | `80.5%` |
| **`4b+1.5b` (`H192+W192`)** | **`194.1 GiB`** | **`0.1589`** | **`87.65%`** | **`3.011`** | **`85.0%`** |
| `4b+1.5b` (`H256+W128`) | `222.5 GiB` | `0.1249` | `89.15%` | `2.978` | `85.0%` |
| **Exact 552B (Teacher)** | `279.1 GiB` | `0.0000` | `100.00%` | `2.930` | `86.5%` |

At **194.1 GiB** (69.5% of native size, zero training), MMLU-200 reaches **85.0%** (within `1.5%` of Exact 552B) and stays completely flat through `222.5 GiB`.

## Domain Routing Specialization

![Domain Routing Concentration Under Static Calibration Order](./assets/fig3_routing_domain_cdf.png)

Measuring exact 552B routing CDFs exposed a major hidden flaw in single-domain static expert calibration: under a Wiki/Math-skewed ordering, `K=64` covers `59.0%` of Math traffic and `46.0%` of Wiki, but only **`12.7%` of Code** — worse than uniform random (`64/384 = 16.7%`).

Recomputing an equal-weight 4-domain priority order (`25%` each for Wiki, Instruct, Math, Code) fixed this blind spot at **0 extra bytes**:

| Domain | Old `H44` Hit | Balanced `H44` Hit | Gain | `H44 + W174` (`≥1.50b`) Coverage |
|---|---:|---:|---:|---:|
| Wiki | `43.4%` | **`48.8%`** | `+5.4%` | `93.2%` |
| Instruct | `17.5%` | **`51.8%`** | **`+34.3%`** | `93.3%` |
| Math | `58.9%` | `54.5%` | `-4.4%` | `94.0%` |
| Code | `13.4%` | **`47.1%`** | **`+33.7%`** | `92.8%` |

## Validation: TierVQ-MoE v2 (114.9 GiB Pure Static 3-Tier)

Combining **Static 3-Tier (`H44 MXFP4 + W174 1.50b + C166 1.00b`)**, **4-Domain Balanced Routing Orders**, and **164K-token Zero-Byte Foldable Self-Distillation** (`Shared Expert + MLA wo_b + MLA wq_a + Router Gate + HC + per-expert scales`, all folded back into native MXFP8/BF16 weights) yields **TierVQ-MoE v2**:

| Model (100% Static, Zero LRU) | Size | `avg4_KL` ↓ | `avg4 Top-1` ↑ | Wiki PPL ↓ | Code KL ↓ | Code Top-1 ↑ | Instruct KL ↓ | MMLU-500 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact 552B MXFP4 | `279.1 GiB` | `0.0000` | `100.0%` | `2.9657` | `0.0000` | `100.0%` | `0.0000` | `83.60%` |
| **v2 Static 3-Tier (new HF repo)** | **`114.9 GiB`** | **`0.2064`** | **`84.57%`** | **`3.1736`** | **`0.1153`** | **`90.37%`** | **`0.2004`** | `75.00%` |
| v1 Static 2-Tier (`K=64`) | `111.1 GiB` | `0.2705` | `82.71%` | `3.2864` | `0.2382` | `86.47%` | `0.3573` | **`76.80%`** |
| v2 Zero-Train (balanced orders) | `114.9 GiB` | `0.2963` | `82.63%` | `3.6869` | `0.1448` | `88.97%` | `0.2908` | — |

- **47 GiB effective Pareto shift**: At `114.9 GiB`, `v2` hits `avg4_KL = 0.2064` (**-23.7%** vs v1), matching an un-distilled ~162 GiB `4b+1.5b` model; Code KL drops **-51.6%** (`90.37%` Top-1) and Instruct KL drops **-43.9%**.
- **Explicit multi-domain trade-off**: Equalizing the 44 Hot MXFP4 slots across all 4 domains trades `-1.8%` on factual multiple-choice MMLU-500 (`76.8% → 75.0%`) relative to Wiki-skewed v1 in exchange for dramatically stronger coding, instruction following, and perplexity.

Standalone standard Hugging Face sharded safetensors weights: [cklxx/DeepSeek-V4.1-Flash-TierVQ-MoE-v2-3Tier](https://huggingface.co/cklxx/DeepSeek-V4.1-Flash-TierVQ-MoE-v2-3Tier).
