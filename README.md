# TierVQ-MoE

**Zero-Skip, Zero-Stall Dual-Tier MoE Compression: Fitting a 552B MoE (299 GB MXFP4) into ~102–110 GiB Unified Memory at Near-Lossless Quality**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

---

## What Is TierVQ-MoE?

Running frontier fine-grained Mixture-of-Experts (MoE) models such as **DeepSeek-V4.1-Flash** (552B backbone parameters: 40 MoE layers × 384 routed SwiGLU experts = **288.8 GB MXFP4** + **10.2 GB core** = **299.0 GB**) on a single **128 GiB unified-memory workstation** (e.g., AMD Ryzen AI Max+ 395) requires ~2.7× compression beyond 4-bit MXFP4.

Existing compression ideas hit hard walls on 384-expert MoE architectures:
- **Index Remapping / Expert Merging fails**: Experts are nearly orthogonal in weight space (raw cosine `0.001–0.004`; even after bijective SwiGLU neuron alignment, cosine is `0.028–0.041`). Routing a miss to its nearest resident expert injects orthogonal noise (`cos = 0.01–0.05`), performing **worse than skipping** (`MMLU 49.0%` vs `51.5%`).
- **Low-Rank / Base+Delta SVD fails at ~110 GB**: Middle/late expert activations span ~1,850–2,200 / 5,120 dimensions (90% energy). Rank-192 SVD still suffers `0.90–0.96` relative L2 error (`PPL 4.764`, `MMLU 56.0%`).
- **LRU + Expert Skip degrades under domain shifts & evictions**: Static top-144 hit rate drops from `90.9%` on calibration to `35.2%` on cross-domain MMLU; dynamic LRU-144 works well locally (`PPL 3.36–3.50`) but still drops ~10% of routed experts on cold misses and requires `118 GB`.

**TierVQ-MoE** introduces a **new dual-tier compression paradigm** combining three coupled innovations:

1. **Dual-Tier Zero-Skip / Zero-Stall Architecture**:
   - **Hot Tier (`K = 48` or `64` experts/layer, 36–48 GB)**: Native MXFP4 weights managed by a hysteresis **Lazy-LRU cache** (`promote_every = 2..4`), capturing **73–78%** of dynamic routing traffic while preventing multi-turn thrashing.
   - **Cold Tier (all 384 experts 100% RAM-resident, ~60–72 GB)**: Every expert maintains a RAM-resident **1.00-bit Hadamard 8D Vector-Quantized (8D-VQ)** shadow backed by a single **2 KB** universal spherical Gaussian codebook shared across the entire 552B model.
   - On every Hot miss, execution falls through **immediately** to the RAM-resident 1.00-bit VQ expert (**0% expert skipping, 0 ms SSD stall**), while an asynchronous background worker promotes repeatedly missed experts from NVMe into the Hot Tier. Moreover, a Cold 1.00-bit expert reads **4.0× fewer bytes** (`4.7 MB` vs `18.8 MB`) than an MXFP4 expert!
2. **Zero-Cost RMS Variance-Preserving SwiGLU Scaling ($\beta = 1.0$)**:
   - Standard least-squares scaling shrinks each weight matrix norm by $\sqrt{1 - \varepsilon^2}$. Inside SwiGLU ($W_2(\mathrm{SiLU}(W_1 x) \odot W_3 x)$), shrinkage **cubes** into 25–44% output energy collapse.
   - Replacing offline group scales with $s_{\text{rms}} = \|G\|_2 / \|Q\|_2$ costs **0 extra bytes and 0 extra FLOPs**, immediately lifting 82 GB 1.00-bit 8D-VQ by **+19.5 MMLU points** (`35.5% → 55.0%`) and cutting PPL in half (`12.38 → 6.09`).
3. **Zero-Byte End-to-End Logit-KL Self-Distillation**:
   - Proved that local layer-wise MSE fails due to BOS attention-sink outliers (`100–500×` norm) and an inherent L2 shrinkage trap ($\gamma \to 0.72$).
   - Replacing local MSE with exact 40-layer checkpointed **forward Logit-KL** into foldable scalars (`226K` params) + mergeable `SharedExperts` LoRA recovers **>30% of the quantization PPL gap** (`3.982 → 3.674` with scalars alone on just 10K tokens; `SharedLoRA-r16` accelerating even faster) with **0 extra deployment bytes**.

---

## Architecture Overview

```mermaid
flowchart LR
    X["Token Activation x (d=5120)"] --> R["Top-6 Router"]
    R -->|"Hot Hit (~73-78%)"| H["Hot Tier: K=48/64 MXFP4 Experts\n(36-48 GB, Lazy-LRU promote_every=2..4)"]
    R -->|"Cold Miss (~22-27%)\n0% Skip, 0ms Disk Stall"| FW["1D Orthonormal FWHT-256\n(Once per layer)"]
    FW --> C["Cold Tier: RAM-Resident 1.00b 8D-VQ\n(All 384 Experts, 2 KB Shared Gaussian LUT,\nRMS Variance-Preserving Scale beta=1.0)"]
    H --> SUM["Weighted Sum (+ Shared Expert)"]
    C --> SUM
    C -.->|"miss_count >= promote_every\n(Non-blocking Async NVMe Prefetch)"| NV["NVMe MXFP4 Store"]
    NV -.->|"Background Slot Swap"| H
```

---

## Headline Results on DeepSeek-V4.1-Flash 552B

### Full-Spectrum Pareto Frontier (`33 → 279 GiB`) & Pure Static `TierVQ-MoE v3` (`114.4 GiB` 4-Tier)

We swept the complete **Quality vs. Size Pareto Frontier** of DeepSeek-V4.1-Flash from `32.6 GiB` to full `279.1 GiB` across 35 static operating points ([Pareto report & charts](docs/PARETO_FRONTIER_REPORT.md)), followed by a first-principles orthogonal attribution study ([TierVQ-MoE v3 Attribution Report](docs/TIERVQ_V3_ATTRIBUTION_REPORT.md)) combining **within-layer second-order Fisher ranking**, **hardware-friendly `2.00b 4D-VQ` (`uint8` 2 KB LUT) uniform 4-tier allocation (`H24 / W20=80 / W15=136 / C10=144`)**, and **`615K`-token zero-byte joint self-distillation**:

- **Universal Pinsker Power Law ($R^2 = 0.9960$ across 34 points)**: $1 - \mathrm{Top1} = 0.3224 \cdot \mathrm{KL}^{0.5207}$; 1.50-bit Hadamard 8D-VQ cuts fallback distortion by **89.6%** vs. skipping and shifts the Pareto frontier left by **83–95 GiB**.
- **TierVQ-MoE v3 (`114.4 GiB`, 100% Static 4-Tier, Zero LRU, Zero NVMe, Zero Extra Deploy Bytes)** breaks every static record simultaneously (equivalent to a ~178 GiB zero-training Pareto model — a `+64 GiB` effective shift!):

| Static Model (Zero LRU / Zero NVMe) | Size | `avg4_KL` ↓ | `avg4 Top-1` ↑ | Wiki PPL ↓ | Code KL ↓ | Code Top-1 ↑ | Instruct KL ↓ | MMLU-500 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exact 552B MXFP4 (Teacher)** | 279.1 GiB | `0.0000` | `100.0%` | `2.9657` | `0.0000` | `100.0%` | `0.0000` | `83.60%` |
| **v3 Static 4-Tier (`H24+W20_80+W15_136+C10_144`, [HF v3](https://huggingface.co/cklxx/DeepSeek-V4.1-Flash-TierVQ-MoE-v3-4Tier))** | **114.4 GiB** | **`0.1745`** | **`85.99%`** | `3.0708` | **`0.0959`** | `90.64%` | **`0.1654`** | **`77.80%`** |
| **v4 Pure-`uint8` 3-Tier (`H24+W20_148+C10_212`, `0-Unpack`, `+240KB` Learnable CB)** | **114.4 GiB** | `0.1943` | `85.54%` | **`3.0278`** | `0.1048` | **`90.69%`** | `0.1825` | `77.40%` |
| **v4 `LC100` Long-Context Headroom (`27.1 GiB` Free on 128 GiB)** | **100.9 GiB** | `0.2246` | `84.34%` | `3.1913` | `0.1237` | `89.76%` | `0.2207` | `74.40%` |
| v2 Static 3-Tier (`H44+W174+C166`, [HF v2](https://huggingface.co/cklxx/DeepSeek-V4.1-Flash-TierVQ-MoE-v2-3Tier)) | 114.9 GiB | `0.2064` | `84.57%` | `3.1736` | `0.1153` | `90.37%` | `0.2004` | `75.00%` |
| v1 Static 2-Tier (`K=64`, [HF v1](https://huggingface.co/cklxx/DeepSeek-V4.1-Flash-TierVQ-MoE)) | 111.1 GiB | `0.2705` | `82.71%` | `3.2864` | `0.2382` | `86.47%` | `0.3573` | `76.80%` |

- **Complete 8-Dimension Deep Audit ([docs/TIERVQ_V4_8DIM_DEEP_AUDIT.md](docs/TIERVQ_V4_8DIM_DEEP_AUDIT.md))**:
  - **v3 Generative & 134,708-Token Long-Context Audit**: GSM8K-80 **`88.75%` (71/80)** vs Exact 552B `87.50%`; Frontier Hard Coding-12 **`1/12` (`8.33%`, `0.0%` loop)** exact parity with 552B; **134,708-token 64-turn Agent Trace Mode B Own-KV** scores **`Turn 70 = 6/6`, `Probe 2 = 4/4`, `Top-1 = 94.14%`, `KL = 0.0424`** (`L2` KV cos `0.988`).
  - **EM Post-Distill Expert Re-Selection**: `9.5%` Hot-24 churn -> 20-step polish pushes Wiki PPL to **`3.0420`** and MMLU-200 to **`79.00%`**.
  - **Hopper SM90 `M=1..64` Roofline**: Pure-`uint8` `EF-SC-LUT` (`2.00b 4D-VQ` & `1.00b 8D-VQ`) beats native MXFP4 by **`1.21×–4.56×`** for all `M ≤ 16` (`M=1`: `121.4 μs` vs `147.4 μs`; `M=16`: `802.0 μs` vs `1003.1 μs`), with exact Decode→Prefill crossover at **`M* ≈ 20–24`**.

### Large-Sample & Limit-Ablation Results (Dynamic Lazy-LRU, MMLU-500, GSM8K-80 & Fused Kernel)

| Method | Memory (GiB) | Extra Deploy Bytes | Wiki PPL ↓ | KL vs 552B ↓ | Top-1 ↑ | **MMLU-500 ↑** | **GSM8K-80 ↑** | 3.5K Long KL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exact 552B MXFP4 (Teacher)** | 278.5 | — | 2.9657 | 0.0000 | 100.0% | **83.60%** | 87.50% (70/80) | 0.0000 |
| **A5b Grand Combo (A4 3-Tier + A3 KV-Prot + A1 E2E-KL)** | **110.9** | **0 B** | **2.7996** | **0.1618** | **88.31%** | **83.60%** *(no-sp 84.0%)* | — | **0.1663** |
| **A1 TierVQ-MoE K=48 (Joint E2E-KL)** | **102.0** | **0 B** | **2.9043** | **0.2098** | **86.55%** | **81.80%** | **90.00% (72/80)** | **0.1940** |
| A5a 3-Tier + A3 KV-Prot (Zero-Shot) | **110.9** | **0 B** | 3.1230 | 0.1445 | 89.30% | **81.80%** | — | **0.1435** |
| **A4 3-Tier Pyramid (Hot48 + Warm96 1.5b + Cold240 1.0b)** | **110.9** | **0 B** | **3.0926** | **0.1428** | **89.53%** | 81.20% | — | **0.1427** |
| **B3 TierVQ-MoE K=64 (Zero-Shot)** | **110.4** | **0 B** | 3.1934 | 0.1906 | 87.84% | **82.60%** | — | 0.1659 |
| A2 TierVQ-MoE K=48 (Async NVMe Delay = 0 / 2 / 8 tok) | **102.0** | 0 B | 3.223 / 3.287 / 3.414 | 0.229 / 0.244 / 0.287 | 86.5 / 85.6 / 84.5% | **82.2 / 80.4 / 79.0%** | — | — |
| A3 TierVQ-MoE KV-Protected (L12–L24 K=76, avg K=48) | **102.0** | 0 B | 3.2467 | 0.2270 | 86.57% | 81.00% | — | **0.2017** (-16%) |
| **B1 Uniform 1.50b Zero-SSD (Multi-Domain E2E-KL)** | **108.4** | **0 B** | 3.3377 | 0.4153 | 80.31% | 72.60% | **88.75% (71/80)** | 0.3295 |

- **134,708-Token (64-Turn) Agent Trace**: `A1 TierVQ-MoE K=48` scores **6/6** on Turn 70 and **4/4** on Probe 2 (`KL = 0.0308`, `Top-1 = 95.3%`, fair 512-tok budget); `A3 KV-Protected` achieves **KL `0.0287`** in Mode B Own-KV prefill (beating 110 GiB LRU-144 `0.0324`).
- **Bare-Metal `EF-SC-LUT` (Expert-Fused Shared-LUT) C++/CUDA/HIP Kernels (`cpp/`) — `175×` vs Triton v1 & Matches/Beats Native SM90 MXFP4**:
  - **Warp-Shuffle In-Register `FWHT-256` + Fused Shared Layer LUT13**: `241.4 μs → 3.00 μs` (**`80.5×`** vs PyTorch, `rel_L2_err = 0.000000`).
  - **1.00-Bit Cold Expert (`W1+W3+W2`, 4.70 MB, 338 MB L2-flushed pool, zero-atomic)**: `1,020 μs` (Triton v1) → `123.1 μs` (Triton v2 Split-K) → `14.59 μs` (CUDA `SC-LUT-VQ` v2) → **`5.84 μs/expert` (`804.3 GB/s` W13+W2, `1,037.0 GB/s` W13, `175×` vs Triton v1!)**, `rel_L2_err = 3.25e-4` on real Layer-0 weights.
  - **1.50-Bit Warm Expert (`RVQ-6+6` additive residual 8D-VQ, 6.91 MB, ONLY 8 KB SMEM/LDS)**: **`18.86 μs/expert` (`366.5 GB/s`)**.
  - **Apples-to-Apples vs `ummInfer` Native SM90 MXFP4 (`TP=1, inter=2304`, same H20 GPU, CUDA Graph)**:
    - `ummInfer` `main` Native MXFP4 (384×MXFP4): **`278.5 GiB` (OOM on 128 GiB!)**, `90.1 μs/L` (`3.60 ms/40L`, `1,252 GB/s`).
    - **`TierVQ-MoE K=48` (4 Hot MXFP4 + 2 Cold `EF-SC-LUT`)**: **`102.0 GiB` (`-63.4%`, +26 GiB free!)**, **`89.7 μs/L` (`3.59 ms/40L`, `72.8 μs/L` with stream overlap — faster than full MXFP4!)**.
    - **Pure 1.00-Bit `EF-SC-LUT` (6 Cold 1-bit)**: **`76.7 GiB` (`-72.5%`)**, **`35.1 μs/L` (`1.40 ms/40L` — `2.57×` faster than full MXFP4!)**.
  - **Full 40-Layer Real E2E + Native `DSpark` (`mtp.0..2`, `k=5`) Speculative Decoding on `TierVQ-MoE K=48`**: `M=1` **`5.42 tok/s`** (`4.84×` vs Triton v1 `1.12 tok/s`), `M=6` verify throughput **`18.14 tok/s`** (`1.79×` latency for 6× tokens; Pure 1-bit `M=6` is **`36.58 tok/s`, only `1.07×` latency**!). Off-the-shelf native `DSpark` achieves **`3.60 tok/step`** overall (`4.40` on GSM8K math, **`4.41`** on coding, up to `4.90`), lifting real E2E decode to **`10.14 tok/s` (`1.87×` net speedup; `12.4 tok/s` on math/code, `11.1×` over Triton v1)** with **zero draft retraining**!
- **Standalone Backend-Agnostic C++20 Library & `ummInfer` Integration**: [`cpp/`](cpp/) + upstream PR [`thinkseek/ummInfer#10`](https://github.com/thinkseek/ummInfer/pull/10) (`feat/tiervq-moe-v3`, CPU / CUDA SM90 / AMD ROCm HIP RDNA 3.5 `gfx1151`, including SM90 pure-`uint8` `2.00b 4D-VQ` Roofline: **63.5 μs** at `M=1` = **`1.42×` vs Native MXFP4**, **230.4 μs** mixed layer at `M=6` = **`1.15×`**, **471.5 μs** at `M=16` = **`1.33×`**).
- **Full Technical Paper (Chinese, with 6 minimalist white-background HTML diagrams)**: [`docs/PAPER_TIERVQ_MOE_ZH.md`](docs/PAPER_TIERVQ_MOE_ZH.md) | **AMD + `ummInfer` Deployment Guide**: [`docs/AMD_AIMAX_DEPLOYMENT.md`](docs/AMD_AIMAX_DEPLOYMENT.md)

### Real-Silicon End-to-End `ummInfer` Benchmark on 2×H20 & 4×H20 (CUDA Graph + `DSpark k=5`)

Wired directly into `ummInfer`'s pure C++/CUDA SM90 engine (`umm-dsv41-bench`, zero Python at runtime) via **Hybrid TP Hot MXFP4 + EP Cold 1.00-bit `EF-SC-LUT`** (keeping `inter=2304 = 9×256` intact per rank with zero extra AllReduce, piggybacking on existing NVLink Lamport P2P AllReduce):

| Real H20 E2E Configuration (`umm-dsv41-bench`, 16K KV + DSpark + Vision) | VRAM / GPU | Free KV VRAM | Load Time | `M=1` Decode | `DSpark k=5` Coding | `DSpark k=5` ZH Reason | `DSpark k=5` Prose |
|---|---:|---:|---:|---:|---:|---:|---:|
| **4×H20 Native MXFP4 (`ummInfer main`)** | 74.5 / 73.5 GiB | 85.9 GiB | 45.8 s | 169.3 tok/s (`5.91 ms`) | 532.0 tok/s (`α=4.59`) | 314.3 tok/s (`α=2.67`) | 294.2 tok/s (`α=2.50`) |
| **2×H20 Native MXFP4 (`ummInfer main`)** | **OOM (>96 GiB)** | — | — | — | — | — | — |
| **2×H20 `TierVQ-MoE K=48` v1 (WikiFreq Static)** | **57.5 / 56.6 GiB** | **76.4 GiB** | **24.8 s** | **127.5 tok/s** (`7.84 ms`) | 241.3 tok/s (`α=3.11`) | 232.2 tok/s (`α=2.98`) | 169.7 tok/s (`α=2.23`) |
| **2×H20 `TierVQ-MoE K=48` v2 (Zero-Train ErrSaved+SNR)** | **57.5 / 56.6 GiB** | **76.4 GiB** | **24.9 s** | **124.2 tok/s** (`8.05 ms`) | **360.9 tok/s (`α=4.69`, +49.6%!)** | **292.7 tok/s (`α=3.79`, +26.1%!)** | **180.7 tok/s (`α=2.35`)** |
| **2×H20 `TierVQ-MoE K=48` v3 (4Dom+`wo_b`+PAR, `override.safetensors`)** | **57.5 / 56.6 GiB** | **76.4 GiB** | **18.5 s** | **123.5 tok/s** (`8.10 ms`) | **354.0 tok/s (`α=4.57`)** | **291.9 tok/s (`α=3.78`)** | 169.6 tok/s (`α=2.21`) |
| **2×H20 `TierVQ-MoE K=64` v3 (111 GiB, 4Dom+`wo_b`+PAR)** | **61.7 / 60.7 GiB** | **68.1 GiB** | **33.0 s** | **122.5 tok/s** (`8.16 ms`) | **351.6 tok/s (`α=4.62`)** | **265.7 tok/s (`α=3.45`)** | 172.4 tok/s (`α=2.26`) |
| **4×H20 `TierVQ-MoE K=48` v1 (WikiFreq Static)** | **30.6 / 29.6 GiB** (`-60%`) | **261.5 GiB (`3.0×`)** | **20.2 s** | **148.0 tok/s** (`6.76 ms`) | 311.9 tok/s (`α=3.15`) | 267.1 tok/s (`α=2.66`) | 229.2 tok/s (`α=2.32`) |
| **4×H20 `TierVQ-MoE K=48` v2 (Zero-Train ErrSaved+SNR)** | **30.6 / 29.6 GiB** (`-60%`) | **261.5 GiB (`3.0×`)** | **19.8 s** | **144.4 tok/s** (`6.92 ms`) | **464.9 tok/s (`α=4.65`, +49.1%!)** | **412.7 tok/s (`α=4.13`, +31.3% vs Native!)** | **244.7 tok/s (`α=2.45`)** |
| **4×H20 `TierVQ-MoE K=48` v3 (4Dom+`wo_b`+PAR, 32/32 parity)** | **30.6 / 29.6 GiB** (`-60%`) | **261.5 GiB (`3.0×`)** | **18.2 s** | **144.0 tok/s** (`6.94 ms`) | **442.2 tok/s (`α=4.43`)** | **365.5 tok/s (`α=3.67`, +16.3% vs Native)** | 216.9 tok/s (`α=2.18`) |
| **4×H20 `TierVQ-MoE K=64` v3 (111 GiB, 4Dom+`wo_b`+PAR)** | **32.6 / 31.6 GiB** (`-57%`) | **253.7 GiB (`3.0×`)** | **20.9 s** | **142.8 tok/s** (`7.00 ms`) | **488.8 tok/s (`α=4.92`!!)** | **324.5 tok/s (`α=3.27`, +3.2% vs Native)** | 206.1 tok/s (`α=2.09`) |

### Pure Static Zero-LRU Self-Distillation, Attention-MoE Co-Adaptation & Training-Free `Iso-CTS` Merging (0 Extra Deploy Bytes)

On 100% Static Zero-LRU (zero dynamic cache, zero NVMe) using a strictly balanced 4-domain 131K-token teacher cache (`Wiki + Instruct/Docs + Math-CoT + Python/CUDA Code`, 0% benchmark overlap):

| Method (100% Static Zero-LRU, 0 Extra Runtime Bytes / FLOPs) | Memory | 4-Dom Val KL ↓ | Wiki PPL ↓ | Wiki KL ↓ | Wiki Top-1 ↑ | **MMLU-500 ↑** |
|---|---:|---:|---:|---:|---:|---:|
| Zero-Train Base (`S2 ErrSaved + G3 SNR`, K=48) | 102.0 GiB | 0.4451 | 3.672 | 0.4836 | 78.55% | 70.5% *(M200)* |
| 40K Distill Arm A (`SharedLoRA r=64`) / Arm B (`+PAR Gate`) | 102.0 GiB | — | 3.502 / 3.494 | 0.4095 / 0.4105 | 80.70 / 80.97% | 72.20 / 74.40% |
| Single-Ckpt `Iso-C` (`tau=0.25` on healthy Arm B) | 102.0 GiB | — | 3.519 | 0.4124 | 80.82% | 71.0% *(M200, falsified)* |
| Equal-Compute 4-Dom `Joint-4Dom` (`Shared + PAR`, K=48) | 102.0 GiB | 0.2945 | 3.517 | 0.3986 | 80.97% | 73.80% |
| **4 Domain Specialists + Training-Free `Iso-CTS (tau=0, s=1.65)`** | 102.0 GiB | 0.3100 | 3.487 | 0.3924 | 80.82% | **74.60%** *(+0.80% vs Joint)* |
| **4 Domain Specialists + Training-Free `TaskArith (s=1.65)`** | 102.0 GiB | 0.3102 | 3.543 | 0.3995 | 80.92% | **75.00%** *(+1.20% vs Joint)* |
| **`Joint-4Dom + Foldable MLA wo_b LoRA` (K=48)** | 102.0 GiB | 0.2903 | 3.464 | 0.3938 | 81.09% | **76.20%** *(+2.40% vs Shared-only!)* |
| **`Hybrid Iso-CTS (Joint4_wo_b + 4 Specialists, w=0.25)` (K=48)** | **102.0 GiB** | **0.2878** | **3.462** | **0.3870** | **80.87%** | **76.20%** *(Best Static-48 KL/PPL)* |
| **`Joint-4Dom + Foldable MLA wo_b LoRA` (K=64)** | **111.0 GiB** | **0.2705** | **3.286** | **0.3308** | **82.41%** | **76.80%** *(HotHit `44.79%`)* |

- **Key Findings**:
  1. **Orthogonal Domain Specialists + Zero-Training Merging beats Equal-Compute Joint Training**: Across 4 domain specialists (`cos = 0.0003–0.0058` on L20 W1), orthogonal-scaled merging (`s = 1.65`) beats equal-step `Joint-4Dom` by **+0.80 to +1.20 MMLU-500** (`74.6%–75.0%` vs `73.8%`), and **`Iso-CTS (tau=0)`** outperforms `TaskArith` and `Iso-C` on Wiki PPL/KL at every matched scale while avoiding the tail-noise inflation that falsified single-model `Iso-C` (`-3.0 pts`).
  2. **Attention-MoE Co-Adaptation (`MLA wo_b`, 0 Extra Deploy Bytes)**: Unlocking offline-foldable `attn.wo_b` (`RowParallelLinear`) lifts Static-48 MMLU-500 by **+2.40 pts (`73.80% → 76.20%`)**; combining it with 4 domain specialists via zero-training `Hybrid Iso-CTS` sets new Static-48 distribution records (`avg4_KL = 0.2878`, `Wiki KL = 0.3870`, `MMLU-500 = 76.20%`).
  3. **Live `ummInfer` Delivery (`override.safetensors`)**: Loading offline-merged MXFP8/BF16 weights in `ummInfer` (`thinkseek/ummInfer#9` `caf09e2`) adds **0 extra runtime VRAM/FLOPs** and achieves **`488.8 tok/s` (`DSpark α=4.92`, surpassing uncompressed 552B `α=4.59`)** on 4×H20 with `TierVQ K=64 v3` (`111 GiB`).

> **Zero-Training Vertical Co-Design Breakthrough (0 Training, 0 Dynamic LRU, 0 NVMe, 0 Kernel Changes)**:
> 1. Replacing WikiText-only Static-48 (`S0`) with **Multi-Domain Exact Error-Saved (`S2: sum ||y_fp4 - y_1b||^2`) + Closed-Form SNR-RMS (`G3: cos^0.3 · RMS`)** lifted Static-48 MMLU-200 by **+11.50 pts (`59.0% → 70.5%`)**, cut held-out multi-domain KL by **-33.9% (`0.5151 → 0.3406`)**, and boosted real 2×H20/4×H20 `ummInfer` `DSpark k=5` coding speed by **+49.6% (`241 → 361 tok/s` on 2×H20; `312 → 465 tok/s` on 4×H20)** — with 4×H20 Chinese reasoning (`412.7 tok/s`) **outrunning uncompressed 278.5 GiB Native MXFP4 (`314.3 tok/s`) by +31.3%** at **-60% VRAM** and **32/32 exact greedy parity**!
> 2. **Eliminating Runtime FWHT & Precision Friction (Zero-Training Verified on 20 Real-Activation 552B Cold Experts & Full 40L)**:
>    - **Rotation-Free `No-FWHT` (`g=64` + 2 KB `FP8 E4M3` Codebook + 1B `FP8 E4M3` Scale)** beats `FWHT-256 + BF16` on real 552B activations (`SwiGLU_cos 0.6511` vs `0.6501`, `rel_L2 0.7935` vs `0.7964`, only `+2.5 GiB`), eliminating ALL runtime `FWHT` kernels!
>    - On full 40L 552B, **Hopper `FP8 E4M3 CB (2 KB) + FP8 Scale (1 B)`** matches/beats Top-1 (`77.79%` vs `77.54%`, `-2.0 GiB`, `-50%` scale traffic, direct SM90 FP8 WGMMA), while **`UE8M0` power-of-2 scales** fail catastrophically (`PPL 6.06 → 8.75`, `+39%` cubic SwiGLU energy blowup).

### Zero-Cost Positive-Causality Refinements (0 Extra Deploy Bytes, Zero Backprop)

Three targeted low-cost ablations on DeepSeek-V4.1-Flash 552B isolated clean positive-causality improvements (plus one sharp falsification):

1. **LDS-Friendly 1.50-Bit Warm Codebook (`4D_64`, 8 KB LDS, Single Lookup)**: Across 12 real 552B SwiGLU experts (L0/L18/L36), `1.50b_4D_64` (64×4D centroids, **8 KB LDS — 32× smaller than `8D_4096`**) reaches SwiGLU output cosine **`0.7562`** (capturing **91.7%** of `8D_4096`'s `0.7719` gain over 1.00-bit `0.5836`, beating two-stage `RVQ-6+6` `0.7416` and `AQ-6+6` `0.7428`). Alternatively, `AQ-8+4` (`17 KB LDS`, `cos 0.7446`) reuses the 1.00-bit `8D_256` base with **zero duplicate Cold/Warm storage**.
2. **SNR-Modulated SwiGLU Output Energy Matching ($\alpha_e = \frac{1+\cos\theta_e}{2}\cdot\frac{\|y_{\text{fp4}}\|_2}{\|y_{\text{1b}}\|_2}$, Zero Backprop, 0 Bytes)**: Even with exact weight RMS ($\beta=1.0$), nonlinear SwiGLU loses **22.0%** output RMS energy (`||y_1b||/||y_fp4|| = 0.7803`, L0 `0.6439`). Pure RMS amplifies orthogonal noise on low-cosine experts, while pure LS collapses variance; their midpoint $\frac{1+\cos\theta_e}{2}\cdot\text{RMS}_e$ (folded into `w2_s`, 0 extra bytes) strictly beats both extremes:
   - **Pure 1.00-bit (76.7 GiB)**: `PPL 6.088 → 5.858 (-0.230)`, `KL 1.0599 → 1.0188`, `Top-1 66.3% → 67.4%`.
   - **Zero-Shot K=48 (102.0 GiB)**: `KL 0.2293 → 0.2145 (-6.4%)`, `Top-1 86.5% → 87.0%`, **MMLU-200 `81.5% → 82.5% (+1.0%)`**.
3. **Zero-Training Precision-Aware Soft Hot-Bias (`bias_l[hot] += δ_l`, 0 Bytes)**: Because DeepSeek's router uses `bias` strictly for discrete `topk` selection without distorting normalized routing `weights`, adding a small Hot-tier bias nudges borderline tokens from noisy 1-bit Cold into exact MXFP4 Hot experts — improving accuracy **and** Hot Hit Rate simultaneously:
   - **102.0 GiB (`A1_Uniform48 + Depth-Adaptive Hot-Bias`, $\delta_l = 0.05\cdot(1-\cos_l)/\overline{1-\cos}$)**: **`PPL 2.904 → 2.865 (-0.039)`**, **`KL 0.2098 → 0.2017 (-3.9%)`**, **`Top-1 86.55% → 86.99%`**, **`HotHit 71.28% → 74.60% (+3.32%)`**, MMLU-200 `84.5%`.
   - **90.8 GiB (`A1_Uniform32 + Uniform Hot-Bias +0.05`, fits a single 96 GB H20!)**: **`PPL 2.996 → 2.973`** (within `0.007` of full 278.5 GiB Teacher `2.966`!), **`KL 0.2487 → 0.2388 (-4.0%)`**, **`Top-1 85.10% → 85.62%`**, **`HotHit 63.09% → 66.26% (+3.17%)`**, **MMLU-200 `84.0%` (0% drop)**.
   - *Falsification*: Reallocating per-layer `K_l` proportionally to `1 - cos_l` (`AutoK-Cos`) hurt short-context KL (`0.2145 → 0.2262`) and Hot Hit (`-2.0%`) because starving early layers `L0–L7` compounds errors through 40 layers; keeping uniform `K` (or `A3` floor `K≥34` for long-context KV) + Depth-Adaptive Soft Hot-Bias is strictly superior.

### 21-Config Pareto Frontier (WikiText-2 4K, MMLU-200, GSM8K-32, 3.5K Long-Doc)

All methods evaluated identically on held-out **WikiText-2 (4,096 tok)**, **200-question stratified MMLU**, **GSM8K-32** (greedy multi-step CoT), and **4 × 3,584-token cross-domain long-horizon drift**:

| Method | Memory (GB / GiB) | SSD Usage | Wiki PPL ↓ | KL vs 552B ↓ | Top-1 ↑ | MMLU-200 ↑ | GSM8K-32 ↑ | 6×6 MultiTurn ↑ | 3.5K Long KL ↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact 552B MXFP4 (Teacher)** | 299 GB / 279 GiB | None | **2.966** | 0.000 | 100.0% | **78.5%** | **87.5%** (0% loop) | 91.7% (0% loop) | 0.000 |
| **TierVQ-MoE K=64 + Cold 1b-VQ** *(Ours)* | 118.5 GB / **110.4 GiB** | Async lazy | **3.193** | **0.191** | **87.8%** | **76.5%** | *not run* | *not run* | **0.166** (zero drift)¹ |
| **TierVQ-MoE K=48 + Cold 1b-VQ** *(Ours)* | 109.5 GB / **102.0 GiB** | Async lazy | **3.223** | **0.229** | **86.5%** | **77.5%** | **87.5%** (0% loop) | **100.0%** (0% loop) | **0.205** (zero drift) |
| LRU-144 Skip Lazy-4 NoRenorm | 118.5 GB / 110.4 GiB | Async lazy | — | — | — | — | 93.8% (3.1% loop) | 100.0% (0% loop) | 0.204 (zero drift) |
| LRU-144 Skip Lazy-4 Renorm (Baseline) | 118.5 GB / 110.4 GiB | Async lazy | 3.498 | 0.338 | 84.3% | 76.0% | 90.6% (0% loop) | 91.7% (0% loop) | 0.250 (zero drift) |
| Uniform 2.00b 4D-VQ RMS | 150.4 GB / 140.1 GiB | **Zero SSD** | 3.429 | 0.309 | 83.6% | 74.0% | — | — | — |
| **Uniform 1.50b 8D-VQ + E2E-KL Scalars+SharedLoRA-r16 (5.3B)** *(Ours)* | 116.4 GB / **108.4 GiB** | **Zero SSD** | **3.524** | **0.421** | **80.0%** | **72.0%** | — | — | — |
| Uniform 1.50b 8D-VQ + E2E-KL Scalars (5.3A) *(Ours)* | 116.4 GB / 108.4 GiB | **Zero SSD** | 3.674 | 0.451 | 79.5% | 68.0% | — | — | — |
| Uniform 1.50b 8D-VQ RMS (Zero-Shot) | 116.4 GB / 108.4 GiB | **Zero SSD** | 3.982 | 0.518 | 78.4% | 68.5% | **87.5%** (0% loop) | **95.8%** (0% loop) | **0.415** (zero drift) |
| Hot-96 + Cold Neuron-Prune-512 | 114.2 GB / 106.4 GiB | **Zero SSD** | 4.103 | 0.519 | 79.7% | 60.5% | — | — | — |
| Static-144 Skip (NoRenorm) | 118.5 GB / 110.4 GiB | **Zero SSD** | 4.076 | 0.466 | 80.0% | 51.5% | — | — | — |
| Static-144 Router Index Remap | 118.5 GB / 110.4 GiB | **Zero SSD** | 4.465 | 0.560 | 79.0% | 49.0% | — | — | — |
| Hot-96 + Cold SVD r=192 | 109.1 GB / 101.6 GiB | **Zero SSD** | 4.764 | 0.701 | 75.8% | 56.0% | — | — | — |
| Static-144 Skip (Renorm) | 118.5 GB / 110.4 GiB | **Zero SSD** | 5.024 | 0.646 | 77.9% | 42.5% | — | — | — |
| Uniform 1.00b 8D-VQ (LS, $\beta=0.0$) | 82.4 GB / 76.7 GiB | **Zero SSD** | 12.383 | 1.795 | 52.4% | 35.5% | — | — | — |
| Uniform 1.00b 8D-VQ (RMS, $\beta=1.0$) | 82.4 GB / 76.7 GiB | **Zero SSD** | 6.088 | 1.060 | 66.3% | 55.0% | — | — | — |
| **Uniform 1.00b 8D-VQ + E2E-KL (5.3C)** *(Ours)* | **82.4 GB / 76.7 GiB** | **Zero SSD** | **4.504** | **0.755** | **73.0%** | **64.0%** | — | — | — |

¹ K=64 3.5K long-doc result (PPL 2.637, KL 0.1659, 0–512: 0.1586 → 2048–3583: 0.1538) taken from run log; its GSM8K/multi-turn run was stopped when GPUs were reassigned.

> **Key Takeaways:**
> - **TierVQ-MoE K=48 (102.0 GiB)** outperforms both **118 GB LRU-144 Skip** (`-0.275 PPL`, `-32% KL`, `-18% 3.5K Long KL`) and **150 GB Uniform 2.0-bit VQ** (`-0.206 PPL`, `-26% KL`, `+3.5 MMLU`) while leaving **26.0 GiB** free on a 128 GiB machine (or **17.6 GiB** free when keeping all 384 cold VQ shadows resident for lock-free zero-copy eviction).
> - **Zero Long-Horizon Drift & 100% Multi-Turn Reliability**: Across 3,584-token domain-switching contexts, TierVQ-MoE K=48 maintains flat KL from tokens `0–512` (`0.2040`) to `2048–3583` (`0.1968`), scores **100.0% (24/24)** across 6×6 stateful multi-turn chains (even with 31.5% of routed experts executing on the 1.00-bit Cold Tier!), and matches the 552B teacher on GSM8K-32 (`28/32 = 87.5%`) with **0.0% repetition loops**.
> - **Free Baseline Fix**: Simply disabling router-weight renormalization (`NoRenorm`) on Static-144 Skip yields `-0.95 PPL` and `+9.0 MMLU`, and cuts LRU-144 3.5K Long KL from `0.250` to `0.204` at zero cost.

---

## Quickstart

### 1. Install `tiervq-moe`

```bash
git clone git@github.com:cklxx/tiervq-moe.git
cd tiervq-moe
pip install -e ".[dev]"
pytest -v
```

### 2. Verify SwiGLU RMS Scaling ($\beta=1.0$ vs $\beta=0.0$) in 1 Second on CPU

```bash
tiervq-moe bench-swiglu --codebook 8d_256 --d-model 512 --d-inter 256
```

Sample output:
```text
SwiGLU 8d_256 (1.00 bpw, pack=u8) on cpu [512->256->512]:
  beta=0.0 | norm_ratio=0.558 | cos=0.5458 | rel_L2=0.8380   # 44% cubic energy collapse!
  beta=0.5 | norm_ratio=0.762 | cos=0.5464 | rel_L2=0.8649
  beta=1.0 | norm_ratio=1.042 | cos=0.5464 | rel_L2=0.9730   # Exact energy preservation (0 extra bytes!)
```

### 3. Plan Your 128 GiB Unified-Memory Budget

```bash
# Non-overlapping Hot-48 + Cold-336 (102.0 GiB -> 26.0 GiB headroom)
tiervq-moe memory-plan --hot-k 48

# Lock-free all-384 Cold shadow + Hot-48 (110.4 GiB -> 17.6 GiB headroom)
tiervq-moe memory-plan --hot-k 48 --cold-all
```

### 4. Generate Universal Spherical Gaussian VQ Codebooks (Data-Free)

```bash
tiervq-moe build-codebook --keys 8d_256,8d_1024,4d_64,8d_4096,4d_256 --out workspace/gaussian_vq_codebooks.pt
```

### 5. Use `TieredMoELayer` in PyTorch

```python
import torch
from tiervq_moe import (
    ColdVQExpertBank, LazyLRUCache, TieredMoELayer, train_gaussian_vq
)

# 1. Build universal 2 KB 8D-VQ codebook (shared across all layers & experts)
codebook = train_gaussian_vq(dim=8, n_codes=256, n_samples=200_000, iters=40)

# 2. Pack all N experts into RAM-resident 1.00-bit Cold VQ with RMS scaling (beta=1.0)
cold_bank = ColdVQExpertBank.from_dense_experts(
    w1_list, w2_list, w3_list, codebook, group_size=256, pack_mode="u8", beta=1.0
)

# 3. Attach hysteresis Lazy-LRU Hot cache (K=48, promote_every=2)
cache = LazyLRUCache(capacity=48, initial_order=hot_priority_ids, promote_every=2)
moe_layer = TieredMoELayer(hot_expert_fn=run_mxfp4_expert, cold_bank=cold_bank, lru_cache=cache)

# 4. Forward pass: 0% skip, 0 ms disk stall
out = moe_layer(x, routing_weights, routing_indices)
print(f"Hot hit rate: {cache.stats.hot_hit_rate:.1f}% | Promotions: {cache.stats.promotions}")
```

---

## Repository Structure

```text
tiervq-moe/
├── tiervq_moe/                     # Installable Python library & CLI
│   ├── hadamard.py                 # Block-256 orthonormal FWHT
│   ├── codebook.py                 # Data-free universal Gaussian VQ codebooks (2 KB - 16 KB)
│   ├── quantizer.py                # Hadamard VQ + RMS Variance-Preserving Scaling + 6/8/10/12b packing
│   ├── tiered_moe.py               # LazyLRUCache + ColdVQExpertBank + TieredMoELayer
│   ├── distill.py                  # Zero-byte E2E Logit-KL distillation (Scalars + SharedExpertLoRA)
│   └── cli.py                      # `tiervq-moe` CLI
├── tests/
│   └── test_tiervq_core.py         # Fast CPU/GPU unit test suite (6/6 tests)
├── experiments/                    # Full 6-stage DeepSeek-V4.1-Flash 552B reproduction suite
│   ├── common_config.py            # Environment-variable path configuration
│   ├── prepare_datasets.py         # WikiText-2 / MMLU-1000 / GSM8K dataset builder
│   ├── dsv41_engine.py             # Exact MXFP4 + CPU-mmap Engram + PluggableMoE inference harness
│   ├── step1_geometry_probe.py     # Weight orthogonality & SwiGLU neuron alignment probe
│   ├── step2_vq_codebook_probe.py  # Universal Gaussian VQ & Layer-20 bakeoff
│   ├── step3_routing_and_act_probe.py  # 16K-tok routing skew & 27 primitives on real activations
│   ├── step4a_baselines_and_lowrank.py # Skip, RouterRemap, Prune, SVD end-to-end evals
│   ├── step4b_vq_and_tiered.py     # RMS beta sweep + TierVQ-MoE K=48/64 evals
│   ├── step4b_part2_1p25_to_2p00.py    # 1.25b / 1.50b / 2.00b / Layer-Adaptive VQ evals
│   ├── step5a_local_mse_v1_ablation.py # Negative result: BOS sink domination
│   ├── step5a_local_mse_v2_ablation.py # Negative result: L2 MSE gamma-shrinkage trap
│   ├── step5b_e2e_kl_distill.py    # Breakthrough: 40-layer E2E Logit-KL zero-byte distillation
│   ├── step6_long_horizon.py       # GSM8K-32 + 3.5K positional drift + 6x6 multi-turn chains
│   └── step6_vq_worker.py          # Dual-GPU TierVQ-MoE & Uniform 1.50b-VQ long-horizon worker
├── results/                        # Exact verified JSON outputs from all 6 experimental stages
└── docs/
    ├── TECHNICAL_REPORT_ZH.md      # 完整中文技术报告（原理、数学推导、21+ 方案消融与长程实测）
    ├── AMD_AIMAX_DEPLOYMENT.md     # AMD AI Max+ 395 (128 GiB) 内存布局、带宽分析与 Kernel 落地蓝图
    └── REPRODUCE.md                # 端到端复现步骤与验收标准
```

---

## Documentation

- **[完整中文技术报告 (Technical Report, ZH)](docs/TECHNICAL_REPORT_ZH.md)** — Full write-up of all 6 stages, mathematical derivations, negative results, and complete Pareto tables.
- **[AMD AI Max 128 GiB Deployment Guide](docs/AMD_AIMAX_DEPLOYMENT.md)** — Exact memory maps, LPDDR5X-8000 bandwidth analysis, GPU shader / ROCm / Vulkan kernel design, and async NVMe promotion architecture.
- **[Reproduction Guide](docs/REPRODUCE.md)** — Step-by-step commands to reproduce every benchmark table from scratch.

## License

Apache 2.0. See [LICENSE](LICENSE).
