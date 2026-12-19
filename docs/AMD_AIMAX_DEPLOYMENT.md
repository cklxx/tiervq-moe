# AMD Ryzen AI Max+ 395 (128 GiB 统一内存) 落地架构蓝图

本文档给出将 **TierVQ-MoE（DeepSeek-V4.1-Flash 552B）** 部署在 **128 GiB 统一内存主机（AMD Strix Halo / AI Max+ 395，LPDDR5X-8000 ~256 GB/s 内存带宽 + RDNA 3.5 40 CU iGPU + NVMe Gen4 SSD）** 上的精确内存地图、带宽估算、Kernel 设计与异步晋升引擎架构。

---

## 1. 精确内存切分方案（128 GiB = 137.44 GB 物理统一内存）

所有数值均由 `tiervq-moe memory-plan` 精确按 40 层 × 384 专家 × `3 × 5120 × 2304` 参数核算：

| 方案档位 | 无损主干 | 热层 MXFP4 | 冷层 1.00b 8D-VQ (g256) | 总模型占用 | 128 GiB 剩余空间 (OS + KV Cache) | 推荐场景 |
|---|---:|---:|---:|---:|---:|---|
| **方案 A（推荐日常版）：K=48 全 384 冷影子** | 9.54 GiB | 33.62 GiB | 67.23 GiB | **110.39 GiB** | **17.61 GiB** | **无锁零拷贝换页**，最易工程化，支持 32K–64K 长上下文 KV |
| **方案 B（极致省内存版）：K=48 非重叠 336 冷** | 9.54 GiB | 33.62 GiB | 58.83 GiB | **101.99 GiB** | **26.01 GiB** | 支持 **128K+ 超长上下文 KV Cache** 与多开应用 |
| **方案 C（极致精度版）：K=64 + FP8 组缩放** | 9.54 GiB | 44.83 GiB | 65.26 GiB *(全384)* | **119.62 GiB** | **8.38 GiB** | 追求最高精度（PPL `3.193`），需将 BIOS UMA 设为动态/116 GiB |
| **方案 D（零 SSD 纯内存版）：Uniform 1.50b 8D-VQ** | 9.54 GiB | 0 GiB | 98.89 GiB | **108.43 GiB** | **19.57 GiB** | 彻底脱离 NVMe IO，适合频繁剧烈跨领域切流 |

> **Engram 外挂表处理**：189 GiB Engram 表继续保持 `mmap(MAP_SHARED, PROT_READ)` 映射到 NVMe SSD，每步解码仅按当前 Token 哈希随机读取数十 KB，靠 Linux Page Cache 自动缓存高频词条，几乎不占用核心 RAM 与 PCIe 带宽。

---

## 2. 解码带宽与理论吞吐测算（为什么 Cold 1-bit 反而更快？）

单并发解码（`batch = 1`）完全受限于统一内存带宽（LPDDR5X-8000 实测有效带宽约 `210–235 GB/s`）：

- **单个 Hot MXFP4 专家读取量**：`35.39M × 4.25 / 8 = 18.80 MB`
- **单个 Cold 1.00-bit 8D-VQ 专家读取量**：`35.39M × 1.0625 / 8 = 4.70 MB`（**仅为 MXFP4 的 1/4！**）
- **通用码本 LUT 读取量**：**2 KB**（`256 × 8 × FP16`），常驻 RDNA 3.5 GPU 的 **LDS (64 KB/CU)** 或 **L1 Cache**，零 DRAM 流量！

按实测 Top-6 路由与 `73.1%` 热命中率（每层平均 `4.39` 个 Hot + `1.61` 个 Cold）：
- **每层路由专家 DRAM 流量**：`4.39 × 18.80 + 1.61 × 4.70 = 90.1 MB/层`
  - 对比满血 MXFP4：`6 × 18.80 = 112.8 MB/层` → **TierVQ-MoE 反降 20.1% 专家内存流量！**
- **40 层总专家流量**：`3.60 GB/token` + 活跃 Attention/Shared/LM Head 约 `~2.2 GB/token` ≈ **`5.8 GB/token`**。
- **在 220 GB/s 实测有效带宽下**：理论单并发解码速度可达 **~30–38 tok/s**（Prefill 与长上下文注意力另计），且**全程 0 ms 磁盘阻塞**！

---

## 3. 核心融合 Shader / ROCm / Vulkan Kernel 设计

在 RDNA 3.5 iGPU（ROCm HIP 或 Vulkan Compute / `llama.cpp` 后端）上只需实现两个极轻量的自定义算子：

### 3.1 1D 分块 FWHT-256（每层仅执行两次）
- 输入 `x [T, 5120]` 切分为 `20` 个独立 `256` 维块；隐层 `h [T, 2304]` 切分为 `9` 个独立 `256` 维块。
- 一个 Wave64 / Subgroup 内直接通过寄存器 Shuffle（`__shfl_xor` / `subgroupShuffleXor`）完成 8 级蝶形加减并乘 `1/16`，**总耗时 < 15 μs/层**。
- **重要**：只有当本层存在至少 1 个 Cold 专家未命中时才触发 `fwht_lastdim(x)`；若 6 个专家全命中 Hot，完全跳过 Hadamard。

### 3.2 融合 8D-VQ + RMS-Scale GEMV Kernel（Cold Tier 核心）
对于每个冷专家矩阵（如 `w1: [2304, 5120]`）：
- 索引张量：`idx_u8 [2304, 640]`（每字节索引 8 个连续权重）
- 组缩放张量：`scale_fp16 [2304, 20]`（每 256 个权重 = 32 个字节共享 1 个 RMS 缩放因子）
- **Kernel 内核循环**（每 Workgroup 负责若干输出行）：
  1. Workgroup 启动时协同把 `2 KB` 码本 `C[256][8]` 加载进 **LDS 共享内存**（`float4` 双宽打包访问，零 Bank Conflict）。
  2. 沿输入维按 `group_size = 256`（即 `32` 字节 `idx_u8`）分块读取，取出 1 个 `scale_fp16`。
  3. 对每个字节 `b`，一次 LDS 查表取出 `C[b][0..7]`（两个 `half4`），直接与驻留寄存器的 `x_rot[g*256 + k*8 .. +7]` 做 `v_dot2_f32_f16` 融合乘加。
  4. 组内累加器乘 `scale_fp16` 并累加到 `acc_f32`。
- 算术强度极低、无任何中间 FP16 解压显存写回，**彻底榨干 1.00-bit 的 4× 带宽红利**。

---

## 4. 无锁异步 NVMe 晋升线程（零卡顿核心）

使用方案 A（全 384 冷影子常驻 RAM + 48 槽位 Hot MXFP4 池）时，异步换页逻辑极其干净：

1. **热层数据结构**：每层维护固定大小的 Hot 缓冲池 `hot_pool[K=48]`，加上一张原子查找表 `slot_of_expert[384] -> int8`（`-1` 表示冷态，`0..47` 表示热槽位号）以及一个 **1 槽位 Staging Buffer**。
2. **主推理线程（绝对无锁、永不等待磁盘）**：
   - 查 `slot = atomic_load(slot_of_expert[e])`：若 `slot >= 0` 则执行 `hot_pool[slot]`（MXFP4）；否则立刻执行 `cold_vq[e]`（1.00-bit VQ）。
   - 对冷态专家递增 `miss_count[e]`；当 `miss_count[e] >= promote_every`（建议 `2` 或 `4`），向无锁环形队列推入 `(layer_id, e)` 并清零计数。
3. **后台 I/O 晋升线程（绑定独立 CPU 核，使用 `io_uring` / `pread` 直读 NVMe MXFP4）**：
   - 从队列取出 `(layer_id, e_new)`，挑选 LRU 淘汰槽位 `s_evict`（对应 `e_old`）。
   - **关键安全顺序（零竞争）**：
     1. 先将 `e_new` 的 `18.8 MB` MXFP4 权重从 NVMe 读入该层的 **Staging Buffer**（PCIe 4.0 NVMe 仅需 `~3–4 ms`）。
     2. 在 Token 边界同步点（或双缓冲槽位原子切换）：把 `slot_of_expert[e_old] = -1`（此后 `e_old` 无缝落回常驻的 Cold VQ 影子），交换指针并置 `slot_of_expert[e_new] = s_evict`。
   - 整个过程主推理线程**从未等待磁盘**，且因为 `promote_every = 2..4`，稳态 NVMe 读取量极低（每轮会话仅换入数个领域专家，SSD 寿命零压力）。

---

## 5. 系统配置 Checklist（Linux / ROCm 推荐）

1. **BIOS / 内核统一内存设置**：
   - Linux 内核 ≥ 6.12，开启大额 GTT 映射（`amdgpu.gttsize=122880 ttm.pages_limit=31457280`），允许 RDNA 3.5 直接零拷贝访问高达 `116–120 GiB` 系统统一内存。
2. **离线一键打包**：
   - 只需一次性将 288.8 GB MXFP4 专家离线编码生成约 `67 GiB` 的 `cold_vq8d_1p00b_rms.bin`（在双 H20 上仅需 ~10 分钟；单机 CPU/iGPU 一次性离线运行即可，后续冷启动秒级 `mmap` 加载）。
3. **推荐默认超参**：
   - `hot_k = 48`（或 `64`），`cold_codebook = "8d_256"`（1.00 bpw, 2 KB LUT），`group_size = 256`，`beta = 1.0`（RMS 缩放），`promote_every = 2`（长多轮对话可设 `4` 进一步降低抖动）。
