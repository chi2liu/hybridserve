# HybridServe

[English](README.md) | 简体中文

![HybridServe](docs/assets/banner.svg)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#环境要求)
[![Platform: Linux / NVIDIA](https://img.shields.io/badge/platform-Linux%20%7C%20NVIDIA-76b900.svg)](#环境要求)
[![CUDA: sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76b900.svg)](#环境要求)
[![Engine: vLLM V1](https://img.shields.io/badge/engine-vLLM%20V1-0ea5e9.svg)](artifacts/README.md)
[![Paper: COLING 2027 demo](https://img.shields.io/badge/paper-COLING%202027%20demo-blueviolet.svg)](#引用)

**HybridServe 是面向 NVIDIA GPU 的混合架构 MoE 大模型无损投机推理与确定性强化学习推演（RLVR）系统。** 它构建于 `vLLM` 之上，同时击穿单流解码的显存带宽墙与混合循环/稀疏注意力层的跨批归约漂移：**在单张 H100 FP8 上解码速度达原生 `vLLM` 的 2.75 倍（`714.1 tok/s`），在 RTX PRO 6000 Blackwell 上最快达 4.62 倍，将 16K 混合负载 P99 尾延迟压降 95.8%，并保证跨批大小 `0.0` Logprob 漂移。**

HybridServe 原生适配 40 层 `Qwen4-35B-A3B` 混合架构（交替排布 30 层 Gated-DeltaNet 线性注意力、10 层 QSA 稀疏注意力、PLE 短卷积、4 流 Hyper-Connection 残差与 256 专家 MoE），配合 `DFlash2` 或轻量蒸馏的 **DSpark** 块扩散草稿模型（仅训练 `1.38M` 参数），提供统一 `vLLM` 引擎补丁、`hybridserve` 命令行工具以及 **HybridServe Studio** 浏览器交互诊断台。投机解码只改变速度，不改变输出分布。

## 亮点

- 🔥 **解码最快提速 2.75–4.62 倍，输出分布严格无损。** 单张 FP8 H100 上单流解码达 **714.1 tok/s**（TPOT `1.32 ms`，零同步短序列达 `745.3 tok/s`），为原生 `vLLM` AR 的 **2.75 倍**、`vLLM` + MTP-3 的 **1.39 倍**、`SGLang` + DFlash2 的 **1.30 倍**；在 RTX PRO 6000 Blackwell（`SM120`）与 A100（`SM80`）上分别达 **4.62 倍** 与 **4.32 倍**，GSM8K 准确率保持 `99%–100%`（平均接受长度 `τ = 5.51`）。
- 🎯 **位级跨批确定性 RLVR 推演（`0.0` Logprob 漂移）。** `VLLM_BATCH_INVARIANT=1` 将 GDN 递推、PLE 短卷积、QSA 稀疏注意力与 4 流 Hyper-Connection 归约全部锁定为与批大小无关的固定归约顺序，在 `SM80`、`SM90`、`SM120` 上跨 `BS = 1, 8, 16` 实现 `100%` 逐 Token 一致与 `0.00e+00` 最大 Logprob 误差。
- ⚡ **16K 长上下文混跑 P99 尾延迟降低 95.8%。** 基于硬件标定的屋脊（Roofline）FLOPs 预填充配额与 QSA 分块切分，将 H100 上 16K 预填充混跑活跃解码的 P99 ITL 从 `343.0 ms` 压降至 **`14.4 ms`**（尖峰缩减 `23.9 倍`），同时总耗时提速 `1.43 倍`。
- 🔁 **128-Token 混合状态环缓存，共享前缀 TTFT 提速 2.3–21.4 倍。** 以 `2.5–2.7 TB/s` 持续带宽（达 HBM3 理论峰值 `75%–81%`）快照并恢复 GDN 与 ShortConv 循环状态，跳过分组推演中的重复前缀计算（H100 提速 **2.30–6.24 倍**，RTX PRO 6000 提速 **14.6 倍**，A100 提速 **21.4 倍**）。
- 🧠 **DSpark 草稿头：仅训练 1.38M 参数，词表缓存压缩 970–7,760 倍。** 冻结 5 层 `DFlash2` 主干，在线对齐蒸馏一阶/二阶马尔可夫转移重排头与校准置信度头（`ECE = 0.0059`），将 `[32, 8, 248320]` FP32 草稿缓存从 `254.3 MB` 压缩至 `262 KB`（`K=128`）或 `32.8 KB`（`K=16`）。
- 🧩 **全图化变长混合验证，全程零主机同步。** GPU 端累积存活率动态截断（`S_j < S_cut`）、变长 QSA/PLE 解码 CUDA Graph 与架构分派的 Hyper-Connection FP8 融合核全程通过 `VLLM_GPU_SYNC_CHECK=error` 校验（`0` 次意外主机同步）。
- 🖥️ **CLI + HybridServe Studio，连线实机或离线笔记本均可运行。** `hybridserve serve`、`audit-rlvr`、`bench` 与 `studio` 既可直连在线 OpenAI 兼容端点，也可在无 GPU 的笔记本上直接回放 H100 实测遥测轨迹。
- 💻 **横跨三代 NVIDIA GPU 架构（`sm_80+`）。** 自动识别并分派 Ampere（`A100`）、Ada（`L40S`、`RTX 4090`）、Hopper（`H100`、`H200`）与 Blackwell（`B200`、`RTX PRO 6000`）最优算子与预填充配额。

## 性能

![HybridServe 单卡 H100 FP8 解码吞吐与全并发扩展曲线](docs/assets/benchmark-serving.svg)

单卡 FP8 服务吞吐（`tok/s`）与延迟，测试平台为 **1× NVIDIA H100 80GB HBM3（`SM90`，CUDA 13.2）**，目标模型 `Qwen4-35B-A3B-FP8`（`TP=1`，最大投机步长 `k_max = 7`）：

| 推理系统 | c=1 (tok/s) | c=1 TPOT (ms) | c=8 | c=16 | c=32 | 16K 上下文 (c=8) | 冷启动 (s) | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGLang v0.5.10 AR | 171.5 | 5.38 | 1,022.4 | 1,615.0 | 2,456.3 | 981.9 | 142.3 | 99% |
| SGLang v0.5.10 + DFlash2 | 551.2 | 1.67 | 2,686.6 | 2,792.0 | 3,402.3 | 1,285.1 | 675.5 | 99% |
| vLLM AR | 259.4 | 3.80 | 1,167.4 | 1,775.9 | 2,696.9 | 1,048.9 | 224.1 | 98% |
| vLLM + MTP-3 | 512.9 | 1.87 | 2,117.6 | 2,888.6 | 3,936.5 | 1,483.4 | 234.6 | 100% |
| HybridServe + DFlash2 (Adapt) | 646.2 | 1.46 | 2,581.1 | 2,916.2 | **3,990.7** | 1,366.2 | 76.8 | 100% |
| HybridServe + DSpark (默认) | 706.7 | 1.33 | **2,768.4** | 3,086.8 | 3,968.2 | 1,400.0 | **71.5** | 98% |
| **HybridServe + DSpark (Top-128)** | **714.1** | **1.32** | 2,629.3 | **3,116.4** | 3,966.1 | 1,443.9 | 71.7 | 99% |

在随机采样（`T = 0.6`）RL Rollout 下，无损拒绝采样在 `c=1` 仍稳定达到 **671.3 tok/s**（TPOT `1.41 ms`，`τ = 5.04`），`c=16` 达 **3,122.2 tok/s**（全程 `0` 主机同步）；双卡 H100 `DP=2 + EP` 锁步协同下，`c=64` 整机吞吐达 **7,323.8 tok/s**。

![HybridServe 16K 尾延迟 SLA、RLVR 跨批确定性与混合状态环效率对比](docs/assets/benchmark-sla-rlvr.svg)

H100 上 16K 预填充 + 活跃解码混跑尾延迟，以及引擎级受控批大小（`BS = 1, 8, 16`，每组 `G = 8` 条提示）RLVR 确定性审计结果：

| 负载与策略 | 核心指标 | P50 / BS=1v8 | P90 / BS=1v16 | P99 ITL / 最大 \|Δlogprob\| | 结果 |
|---|---|---:|---:|---:|---|
| 16K 混跑 — 未分块（`FLOPS=0`） | Token 间延迟 | 11.99 ms | 157.30 ms | 343.03 ms | 总耗时 7.59 s |
| 16K 混跑 — 宽松 34 ms 配额 | Token 间延迟 | 83.06 ms | 86.62 ms | 104.09 ms | 总耗时 10.86 s |
| **16K 混跑 — 14 ms 屋脊配额** | Token 间延迟 | **11.84 ms** | **13.10 ms** | **14.39 ms** | **总耗时 5.29 s（P99 -95.8%）** |
| RLVR 推演 — 标准模式（`INV=0`） | 逐 Token 完全一致率 | 12.5% | 0.0% | 2.9367 | 第 1 步即发生分叉 |
| **RLVR 推演 — 确定性模式（`INV=1`）** | 逐 Token 完全一致率 | **100.0%** | **100.0%** | **0.0000** | **跨批逐位一致** |

![HybridServe 跨三代 NVIDIA GPU 架构（SM80 / SM90 / SM120）加速对比](docs/assets/benchmark-multiarch.svg)

跨三代 NVIDIA GPU 架构实测加速对比（基于最新 `vLLM` V1 `main@a6768a2ac6` + 完整 CUDA Graph 捕获；H100 为 40 层全量生产权重，RTX PRO 6000 与 A100 为同构维度 `V=248,320, H=2048, hc=4` 标定引擎实机测试）：

| 评测维度 | H100 SXM 80GB (`SM90`) | RTX PRO 6000 96GB (`SM120`) | A100 SXM4 80GB (`SM80`) |
|---|---:|---:|---:|
| 单流低延迟解码（`c=1` 对比 AR） | **2.75×**（`714.1 tok/s`） | **4.62×**（`1,421.5 tok/s`） | **4.32×**（`1,077.7 tok/s`） |
| 高并发吞吐（`c=16` 对比 AR） | **1.88×**（`3,116.4 tok/s`） | **1.82×**（`6,174.3 tok/s`） | **1.72×**（`4,783.8 tok/s`） |
| 预填充混跑尾延迟尖峰压降 | **23.9×**（`343.0 → 14.4 ms`） | **3.75×**（`48.3 → 12.9 ms`） | **3.08×**（`1,259 → 408 ms`） |
| 128-Token 状态环共享前缀 TTFT | **2.30×–6.24×**（`2.7 TB/s`） | **14.6×**（`206.4 → 14.2 ms`） | **21.4×**（`1,905 → 89.2 ms`） |
| RLVR `BS=1 vs 8/16` 最大 `\|Δlogprob\|` | **`0.00e+00`**（`100%`） | **`0.00e+00`**（`100%`） | **`0.00e+00`**（`100%`） |

完整评测套件与构建流程见 [artifacts/README.md](artifacts/README.md)。

## 快速开始

在任意电脑（仅需 CPU，无需 GPU）上即可安装 CLI、查看归档的 H100 基准表、回放 RLVR 确定性审计并启动 **HybridServe Studio**：

```bash
pip install -e demo_app
hybridserve bench --summary
hybridserve audit-rlvr --replay
hybridserve studio --host 127.0.0.1 --port 7860
```

在 NVIDIA GPU（`sm_80+`）上部署在线推理服务时，将统一补丁应用到 `vLLM` 并运行 `hybridserve serve`：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm && git checkout a6768a2ac6
git apply /path/to/hybridserve/artifacts/patches/hybridserve_vllm_latest.patch
pip install -e . --no-build-isolation

hybridserve serve \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --drafter /models/Qwen4-35B-A3B-DSpark \
  --preset interactive --arch auto --port 8000
```

待服务端监听 `http://127.0.0.1:8000` 后，在另一个终端发起请求：

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen4-35B-A3B-FP8",
       "messages": [{"role": "user", "content": "求满足 7n ≡ 1 (mod 30) 的最小正整数 n。"}]}'
```

任何兼容 OpenAI 的 SDK、RLVR 训练框架或 `hybridserve studio --endpoint http://127.0.0.1:8000/v1` 均可直接接入。

### 环境要求

- **CLI 与 Studio 离线诊断（`--replay` / `--dry-run`）**：Python 3.10+，Linux 或 macOS，纯 CPU 即可运行（依赖 `fastapi>=0.110`、`uvicorn>=0.27`）。
- **GPU 在线推理引擎**：Linux x86_64，Python 3.10+，PyTorch 2.10+ / CUDA 12.4+（Hopper TMA 与原生 Blackwell `sm_120a` 推荐 CUDA 13.2+），计算能力 `8.0` 及以上的 NVIDIA GPU（`A100`、`L40S`、`RTX 4090`、`H100`、`H200`、`B200`、`RTX PRO 6000`）。

## 模型与硬件配置

HybridServe 支持 `Qwen4-35B-A3B` 目标模型权重配合 `DFlash2` 或轻量蒸馏版 `DSpark` 草稿模型运行：

| 角色 | 权重标识 / 路径 | 精度与并行形态 | 说明 |
|---|---|---|---|
| 目标模型（FP8） | `Qwen/Qwen4-35B-A3B-FP8` | W8A8 FP8（80 GB+ 单卡 `TP=1`） | 40 层混合架构：30 GDN + 10 QSA + PLE + 4 流 HC + 256 专家 MoE |
| 目标模型（BF16） | `Qwen/Qwen4-35B-A3B` | BF16（80 GB 双卡 `TP=2`，96 GB 单卡 `TP=1`） | `SM80` Ampere 原生路径（自动启用 `0 MB` 零拷贝共享草稿头） |
| 基础草稿模型 | `RadixArk/Qwen4-35B-A3B-Dflash2` | 5 层块扩散草稿（`k_max=7`） | 开箱即用，直接获得 HybridServe 自适应验证加速 |
| **DSpark 草稿模型** | [`artifacts/Qwen4-35B-A3B-DSpark`](artifacts/Qwen4-35B-A3B-DSpark/config.json) | 冻结 5 层主干 + `1.38M` 训练参数 | 融合一阶/二阶马尔可夫转移重排与校准存活率头（`ECE=0.0059`） |

如需基于 `DFlash2` 通过两阶段在线对齐蒸馏复现 `Qwen4-35B-A3B-DSpark` Safetensors 权重：

```bash
python artifacts/scripts/distill_qwen4_dspark.py \
  --target-model /models/Qwen4-35B-A3B-FP8 \
  --base-draft-model /models/Qwen4-35B-A3B-Dflash2 \
  --output-model /models/Qwen4-35B-A3B-DSpark \
  --rollout-dir ./dspark_rollouts \
  --bench-suite artifacts/benchmarks_h100/bench_suite.py \
  --gsm8k-test /datasets/gsm8k_test.jsonl --gpus 1,2,3,4,5,6,7
```

`hybridserve serve --arch` 会自动按 GPU 计算能力分派算子与屋脊预填充预算：

| `--arch` | 代表 GPU | 草稿词表头（`lm_head`） | Hyper-Connection 与 GDN 算子路径 |
|---|---|---|---|
| `auto` | 运行时自动探测 SM 版本 | `≥sm_89` 选 `FP8`，`sm_80` 零拷贝共享 `BF16` | 引擎启动时按硬件自动路由 |
| `sm80` | A100 80GB | 零拷贝共享目标 `BF16` 头（省 `1.02 GB` 显存） | 融合 BF16 双档 HC + Triton GDN（`250 TFLOPS` 配额） |
| `sm89` | L40S / RTX 4090 | 在线 CUTLASS W8A8 FP8（显存减半） | `68 KB` smem 直出 FP8 HC（`295 TFLOPS` 配额） |
| `sm90` | H100 / H200 | 在线 CUTLASS W8A8 FP8（提速 `1.93×`） | Hopper `8-CTA DSMEM` + TMA FP8 HC + CuTe GDN（`670 TFLOPS` 配额） |
| `sm100` | B200 / GB200 | 在线 CUTLASS W8A8 FP8 | Blackwell CuTe / Triton FP8 HC + GDN（`1,500 TFLOPS` 配额） |
| `sm120` | RTX PRO 6000 Blackwell | 在线 CUTLASS W8A8 FP8（提速 `1.94×`） | `68 KB` smem 直出 FP8 HC + `sm_120a` GDN（`680 TFLOPS` 配额） |

## 使用 API 与 Studio 诊断台

服务端完整暴露 OpenAI 兼容的 `/v1/chat/completions`、`/v1/completions`、`/v1/models` 与 `/health` 接口，包含 RLVR 训练与一致性审计所需的逐 Token `logprobs`：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B-FP8",
    messages=[{"role": "user", "content": "分步计算 17^2 mod 29。"}],
)
print(resp.choices[0].message.content)
```

针对任意运行中的推理端点执行跨并发 Token 与 Logprob 一致性实时探测：

```bash
hybridserve audit-rlvr --endpoint http://127.0.0.1:8000/v1 --concurrencies 1,8,16 --group 8
```

启动 **HybridServe Studio**（`http://127.0.0.1:7860`），可视化逐块马尔可夫转移重排与 GPU 存活率截断（`S_j < S_cut`）、交互式调节 16K 屋脊预填充配额，并执行在线推理或 RLVR 漂移审计：

![HybridServe Studio](docs/assets/studio_ui.png)

Studio 后端接口：`GET /api/telemetry`、`GET /api/roofline`、`GET /api/preset_cmd`、`POST /api/live_complete` 与 `POST /api/live_audit`（详见 [demo_app/README.md](demo_app/README.md)）。

## 配置

`hybridserve serve` 主要参数（加 `--dry-run` 可在不启动进程的情况下打印净化后的环境变量与完整 `vllm serve` 命令）：

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--model` | `Qwen/Qwen4-35B-A3B-FP8` | 目标混合 MoE 模型的 Hugging Face 仓库名或本地路径 |
| `--drafter` | `Qwen4-35B-A3B-DSpark` | `DSpark` 或 `DFlash2` 草稿模型路径 |
| `--preset` | `interactive` | 负载预设（`interactive`、`long-context-sla`、`rlvr-deterministic`、`rlvr-ring-cache`、`dp-ep-cluster`） |
| `--arch` | `auto` | GPU 架构档位（`auto`、`sm80`、`sm89`、`sm90`、`sm100`、`sm120`） |
| `--port` | `8000` | OpenAI 兼容 HTTP 监听端口 |
| `--sla-ms` | 随预设而定 | 目标屋脊分块预填充 SLA 配额（`VLLM_CHUNKED_PREFILL_TARGET_MS`） |
| `--topk-cache` | `128` | 稀疏草稿词表缓存宽度（`VLLM_SPEC_FORCE_TOPK`，HBM 提案流量压缩 `16,600×`） |
| `--dry-run` | 关 | 仅打印解析后的 `VLLM_*` 环境变量与 `vllm serve` 命令并退出 |

内置五组无冲突预设（启动前自动剥离宿主残留的 `VLLM_*` 环境变量）：
- `interactive` —— 自适应 `DSpark` `k_max=7` 投机验证、稀疏 `Top-128` 缓存、HC-FP8 尾融合与严格 CUDA 同步守卫。
- `long-context-sla` —— 启用 `14.0 ms` 屋脊 FLOPs 分块预填充与 `8,192` QSA 切块上限（16K 混跑 P99 ITL `14.38 ms`）。
- `rlvr-deterministic` —— 开启 `VLLM_BATCH_INVARIANT=1` 并关闭投机与环缓存，保证跨批推演逐位一致。
- `rlvr-ring-cache` —— 开启 `128-token` GDN + ShortConv 状态环快照（`VLLM_ENABLE_128_STATE_RING_CACHE=1`），加速同提示 `G` 路采样。
- `dp-ep-cluster` —— 多卡 `--data-parallel-size 2 --enable-expert-parallel` 锁步部署，开启代价模型投机预算同步（`VLLM_SPEC_DP_SYNC_ALGORITHM=complex`）。

其他子命令：`hybridserve audit-rlvr`（在线 HTTP 并发一致性探测或 `--replay` 归档回放）、`hybridserve bench --summary`（打印 H100 基准汇总表）与 `hybridserve studio`（`--host`、`--port`、`--endpoint`）。

## 设计

块扩散草稿模型一次前向即可并行给出 `k` 个候选 Token，但各位置独立的输出头缺乏相邻词元转移约束，且高并发下尾部低置信度位置会白白消耗目标模型算力。**DSpark** 冻结 5 层 `DFlash2` 主干，仅训练 `1.38M` 参数：低秩一阶/二阶马尔可夫转移头在片上对相邻候选词元对做重排，校准存活率头则计算累积存活概率 `S_j = ∏_{m≤j} c_m` 并在 GPU 核内二分搜索当步验证预算，零主机同步地将查询从 `1 + 7` 动态截断为 `1 + k*`，同时仅保留稀疏 `Top-K` 提案概率即可完成精确残差拒绝采样。在目标模型侧，HybridServe 为全部四类异构状态算子（GDN 线性递推、PLE 短卷积、QSA 稀疏注意力与融合 4 流 Hyper-Connection）捕获变长解码 CUDA Graph，按硬件标定的屋脊 FLOPs 配额切分长预填充，以 128 Token 为粒度在 HBM 状态环上快照循环层，并在 `VLLM_BATCH_INVARIANT=1` 下将所有归约锁定为与批大小无关的固定分块顺序——这正是投机解码只改变速度、RLVR 推演跨批零漂移的原因。

## 新闻

- **2026-12** —— **HybridServe 0.2.0**：适配上游最新 `vLLM` `main@a6768a2ac6` 统一补丁，新增 `SM80` / `SM89` / `SM90` / `SM100` / `SM120` 跨代算子与屋脊参数自动分派及预设环境净化。
- **2026-12** —— **HybridServe 0.1.0**：首次发布，包含 `DSpark` 在线对齐蒸馏、稀疏 `Top-K` 词表缓存、`VLLM_BATCH_INVARIANT=1` 确定性审计器、128-Token 混合状态环与 **HybridServe Studio**。

## 引用

如果 HybridServe 对你的研究或工程部署有帮助，欢迎引用本系统演示论文：

```bibtex
@inproceedings{hybridserve2027,
  title     = {{HybridServe}: Speculative Serving, Deterministic Rollouts, and Visual Diagnostics for Hybrid {MoE} Language Models},
  author    = {{The HybridServe authors}},
  booktitle = {Proceedings of the 32nd International Conference on Computational Linguistics (COLING 2027), System Demonstrations},
  year      = {2027},
  url       = {https://github.com/chi2liu/hybridserve}
}
```

## 参考

HybridServe 建立在以下开源推理引擎、投机解码方法与混合架构工作之上：

- **vLLM** —— 高吞吐、高显存利用率的大模型推理与服务引擎（Apache-2.0）：<https://github.com/vllm-project/vllm>
- **DFlash & DFlash 2** —— 块扩散投机解码草稿模型：<https://github.com/z-lab/dflash> · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **对比基线** —— `SGLang`（Apache-2.0）：<https://github.com/sgl-project/sglang>

## 参与贡献

欢迎提交 Issue、性能优化与新硬件适配 PR：

- [CLI、Studio 与单元测试（`pytest -q`）](demo_app/README.md)：本地安装、Mock 端点实时审计测试与 Studio 接口说明。
- [引擎补丁、蒸馏与基准评测](artifacts/README.md)：应用 `hybridserve_vllm_latest.patch`、复现 `DSpark` 蒸馏与运行 `bench_suite.py`。
- 问题反馈：<https://github.com/chi2liu/hybridserve/issues>

## 许可证

Apache License 2.0 —— 见 [LICENSE](LICENSE)。Copyright 2026 The HybridServe authors.

HybridServe 的引擎补丁面向 `vLLM`（Apache-2.0）构建；目标模型权重与基础 `DFlash2` 草稿权重均从各自上游仓库获取，遵循原仓库许可证。
