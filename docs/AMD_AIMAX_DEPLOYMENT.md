# AMD Ryzen AI Max+ 395 (128 GiB 统一内存) × `ummInfer` 独立后端落地架构

本文档给出将 **TierVQ-MoE（DeepSeek-V4.1-Flash 552B）** 通过独立、算子无关的 C++20 后端库 **`libtiervq_backend` (`cpp/`)** 接入 **`ummInfer` (`native/deepseek_v41/`)**，部署在 **128 GiB 统一内存主机（AMD Ryzen AI Max+ 395 / Strix Halo，RDNA 3.5 `gfx1151` 40 CU + 64 KB LDS/CU + LPDDR5X-8000 ~256 GB/s + NVMe Gen4 SSD）** 上的完整工程架构。

---

## 1. 为什么选择 `ummInfer` + 独立 `libtiervq_backend`？

- **`ummInfer` 是零 Python、纯 C++20 的推理引擎**，已内置 DeepSeek-V4.1-Flash 的完整模型拓扑（40 层主干、4-stream Hyper-Connections、203 GB CPU-mmap Engram、FP8/FP4 压缩 KV、以及原生 **DSpark `k=5` Markov 投机解码**）。
- **算子无关的解耦设计**：我们将 TierVQ-MoE 封装为独立 C++20 / C ABI 库 **`cpp/` (`libtiervq_backend`)**，不绑定任何上层框架：
  - `cpp/include/tiervq/tiervq_c_api.h`：零开销 C ABI（`extern "C"`），供 C++、`ummInfer`、Zig、Rust 或 Python `ctypes` 直接静态链接或 `dlopen`。
  - `cpp/include/tiervq/backend.hpp`：后端无关的 `TierVQBackend` 抽象类、`HotLruPageTable`（含 A3 L12–L24 KV 源头非均匀预算与 `io_uring` 异步预取队列）与 128B 对齐权重打包器。
  - `cpp/src/umminfer_adapter.hpp`：即插即用适配器 `TierVQMoEDispatcher`，只需替换 `ummInfer` 中的 `launch_dsv41_moe_routed`，即可在任意后端（CUDA SM90 / AMD HIP RDNA 3.5 / CPU）上无缝运行双层 Hot-MXFP4 + Cold-1bit 路由。
  - **独立后端实现**：
    - `cpp/src/cuda_backend.cu`：NVIDIA SM80/SM90 生产内核（H20 实测验证）。
    - `cpp/src/hip_rdna35_backend.hip`：AMD ROCm/HIP RDNA 3.5 `gfx1151` 生产内核（Wave32 寄存器蝶形 FWHT-256 + 16 KB LDS SC-LUT-VQ + 零拷贝 UMA）。
    - `cpp/src/cpu_backend.cpp`：可移植 C++20 参考后端（macOS/Linux CI 秒级单测验证）。

---

## 2. 精确内存切分方案（128 GiB = 137.44 GB 物理统一内存）

所有数值均由 `tiervq-moe memory-plan` 按 40 层 × 384 专家 × `3 × 5120 × 2304` 参数核算：

| 方案档位 | 无损主干 | 热层 MXFP4 | 冷层 1.00b 8D-VQ (g256) | 总模型占用 | 128 GiB 剩余 (OS + KV + DSpark) | 推荐场景 |
|---|---:|---:|---:|---:|---:|---|
| **方案 A（推荐日常版）：K=48 全 384 冷影子** | 9.54 GiB | 33.62 GiB | 67.23 GiB | **110.39 GiB** | **17.61 GiB** | 无锁零拷贝换页，支持 32K–64K KV + 1-bit DSpark (`1.8 GB`) |
| **方案 B（极致余量版）：K=48 非重叠 336 冷** | 9.54 GiB | 33.62 GiB | 58.83 GiB | **101.99 GiB** | **26.01 GiB** | 支持 **128K+ 长上下文 KV Cache** + 原生 DSpark (`1.8–7.2 GB`) |
| **方案 C（三层金字塔 A4）：Hot48 + Warm96(1.5b) + Cold240(1.0b)** | 9.54 GiB | 33.62 GiB | 67.74 GiB | **110.90 GiB** | **17.10 GiB** | 追求最低分布失真（零样本 KL `0.1428`） |
| **方案 D（零 SSD 纯内存版 B1）：Uniform 1.50b** | 9.54 GiB | 0 GiB | 98.89 GiB | **108.43 GiB** | **19.57 GiB** | 彻底脱离 NVMe IO，磁盘体积减少 61% |

> **Engram 外挂表**：189 GiB Engram 表由 `ummInfer` 的 `dsv41_engram.cpp` 通过 `mmap(MAP_SHARED, PROT_READ)` 留在 NVMe SSD 上，按需随机读几十 KB，几乎不占 RAM。

---

## 3. 核心高性能算子：Shared-Codebook Activation-LUT (`SC-LUT-VQ`)

Step 10 在 H20 上实测证明，朴素 8D-VQ Triton 内核（`1,020 μs / 专家`）受限于非合并读取、无 Split-K 和每字节 8 次标量码本 gather。我们的 C++20/CUDA/HIP `SC-LUT-VQ` 后端用四项融合彻底打穿瓶颈：

1. **Wave32 / Warp-Shuffle 寄存器级 `FWHT-256`（0 LDS / 0 SMEM）**：
   - 每个 Wave32（RDNA 3.5 原生宽度 = 32，每线程 8 个 float = 256 维）在寄存器内完成 3 级本地蝶形 + 5 级 `__shfl_xor` 蝶形，**零共享内存开销**（H20 实测 `241 μs → 3.0 μs`，加速 **80.5×**）。
2. **层共享激活查表 `SC-LUT-VQ`（0 乘法内循环）**：
   - 同一层所有 384 个冷专家共享同一个 `256 × 8` 码本 $C$，因此在 `W1+W3` 之前，**全层只需算一次** $\text{LUT}_{13}[m, g, u] = \langle x_{\text{rot}}[m, g], C[u] \rangle$（与 `FWHT-256` 融合在同一核函数中）。
   - 冷专家权重离线转置打包为 **`[E, K/32, N]` 的 `uint32_t`**（32 线程 × 4B = **128B 精确合并缓存行**）。
   - 内循环加载 1 个 `uint32_t`（覆盖 32 个原始权重）→ 解出 4 个字节 → **4 次单周期 LDS 查表加法**，消除 8× 码本 gather 与全部乘法指令。
   - **RDNA 3.5 LDS 适配**：`hip_rdna35_backend.hip` 采用 `FP16` 形式缓存 4 组 × 8 token LUT（仅 **16 KB LDS**），可在 RDNA 3.5 每 CU 的 64 KB LDS 中驻留 4 个活跃 Workgroup，充分掩盖 LPDDR5X 延迟。
3. **Split-K / Stream-K + `N_PT=4` 高指令级并行**：
   - 沿 `group_size=256` 的 RMS 缩放块做 Split-K（或持久化 CTA Stream-K），每线程处理 4 列输出（LUT 读取流量再降 4×）。
   - H20 实测（321 MB 超 L2 缓存池流式读取）：单冷专家延迟从 `1,020 μs` 降至 **`14.59 μs`**（**69.9× 加速**），有效流式带宽达 **`306–396 GB/s`** — 已超过 AMD Ryzen AI Max+ 395 的 256 GB/s LPDDR5X 物理带宽上限，意味着在 Strix Halo 上可直接跑满内存总线。
4. **零同步 GPU Expert-Union 分组 + 原生 DSpark `k=5` 投机验证**：
   - 路由热/冷过滤和去重完全在 GPU 上完成（零 `.tolist()` 主机同步，100% 兼容 CUDA Graph / HIP Graph）。
   - 配合 DeepSeek-V4.1 原生 **DSpark (`mtp.0..2`, `k=5`)** 一次并行验证 `M = 6` 个 token 时，Expert-Union 对每个被多个 token 共同命中的冷专家**只读取一次 1-bit 权重**，寄存器同时累加所有命中 token，大幅摊薄内存带宽。

---

## 4. 构建与接入 `ummInfer`

```bash
# 1. CPU 参考后端 + C++20 单元测试（macOS / Linux / CI）
cmake -S cpp -B cpp/build -DTIERVQ_BACKEND=CPU
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure

# 2. NVIDIA CUDA 后端（SM80 / SM90 / H20 / H100）
cmake -S cpp -B cpp/build-cuda -DTIERVQ_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=90a
cmake --build cpp/build-cuda -j

# 3. AMD ROCm / HIP 后端（Ryzen AI Max+ 395 RDNA 3.5 gfx1151 / MI300X gfx942）
cmake -S cpp -B cpp/build-hip -DTIERVQ_BACKEND=HIP -DAMDGPU_TARGETS=gfx1151
cmake --build cpp/build-hip -j
```

在 `ummInfer` (`native/deepseek_v41/`) 中只需链接 `tiervq_backend` 并引入 `umminfer_adapter.hpp`：
1. 初始化 40 层 `TierVQMoEDispatcher`（按 A3 非均匀预算 L12–L24 `K=76`，其余 `K=34–35`，均值 `K=48`）。
2. 将 `launch_dsv41_moe_routed(...)` 替换为 `dispatcher[lid].forward(..., hot_mxfp4_hook)`。
3. 后台 I/O 线程监听 `page_table().observe_routing(...)` 产生的 `PromotionRequest`，在 Strix Halo 统一内存（UMA）上直接通过 `io_uring` `pread` 写入目标热槽位（**零 PCIe DMA 拷贝**）并在 token 边界原子更新 `hot_slot_map`。
4. 开启 Linux 大额 GTT 映射（`amdgpu.gttsize=122880 ttm.pages_limit=31457280`），配合 `ummInfer` 原生 DSpark `k=5` 投机验证即可在单台 128 GiB 主机上跑满高吞吐 552B 推理。
