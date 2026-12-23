# HybridServe

English | [简体中文](README.zh-CN.md)

![HybridServe](docs/assets/banner.svg)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#requirements)
[![Platform: Linux / NVIDIA](https://img.shields.io/badge/platform-Linux%20%7C%20NVIDIA-76b900.svg)](#requirements)
[![CUDA: sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76b900.svg)](#requirements)
[![Engine: vLLM V1](https://img.shields.io/badge/engine-vLLM%20V1-0ea5e9.svg)](artifacts/README.md)
[![Paper: COLING 2027 demo](https://img.shields.io/badge/paper-COLING%202027%20demo-blueviolet.svg)](#citation)

**HybridServe is a fast, lossless speculative serving and deterministic rollout stack for hybrid MoE language models on NVIDIA GPUs.** Built on `vLLM`, it breaks the memory-bandwidth wall of single-stream decoding while eliminating cross-batch logprob drift for reinforcement learning with verifiable rewards (RLVR): **2.75× faster than stock `vLLM` on H100 FP8 (`714.1 tok/s`), up to 4.62× on RTX PRO 6000 Blackwell, 95.8% lower P99 tail latency under 16K prefills, and `0.0` logprob drift across batch sizes.**

HybridServe runs 40-layer `Qwen4-35B-A3B` models—interleaving 30 Gated-DeltaNet (GDN) layers, 10 QSA sparse-attention layers, PLE short convolutions, 4-stream Hyper-Connections, and 256-expert MoEs—paired with `DFlash2` or our distilled **DSpark** block-diffusion drafter (`1.38M` trained parameters). It ships as a unified `vLLM` engine patch, the `hybridserve` CLI, and **HybridServe Studio** for live OpenAI-compatible serving, Roofline SLA tuning, and RLVR invariance auditing. Speculation changes the speed; nothing else changes.

## Highlights

- 🔥 **Up to 2.75×–4.62× faster decoding, lossless output.** Reaches **714.1 tok/s** (`1.32 ms` TPOT; `745.3 tok/s` zero-sync) on a single FP8 H100—**2.75×** stock `vLLM` AR, **1.39×** `vLLM` + MTP-3, and **1.30×** `SGLang` + DFlash2—and scales to **4.62×** on RTX PRO 6000 Blackwell (`SM120`) and **4.32×** on A100 (`SM80`), maintaining `99%–100%` GSM8K exact match (`mean τ = 5.51`).
- 🎯 **Bitwise batch-invariant RLVR rollouts (`0.0` logprob drift).** `VLLM_BATCH_INVARIANT=1` locks GDN recurrences, PLE short convolutions, QSA sparse attention, and 4-stream Hyper-Connection reductions to fixed reduction order: `100%` exact token match and `0.00e+00` max prompt/output logprob diff across `BS = 1, 8, 16` on `SM80`, `SM90`, and `SM120`.
- ⚡ **95.8% lower P99 tail latency under 16K prefills.** Hardware-calibrated Roofline FLOPs quotas and QSA chunk slicing cut mixed 16K prefill + active decode P99 ITL on H100 from `343.0 ms` to **`14.4 ms`** (`23.9×` spike reduction) while finishing the workload `1.43×` faster.
- 🔁 **2.3×–21.4× faster shared-prefix TTFT via a 128-token state ring.** Sub-block recurrent checkpointing snapshots GDN and ShortConv states at `2.5–2.7 TB/s` on HBM3 (`75%–81%` peak bandwidth), skipping redundant group-rollout prefills (**2.30×–6.24×** on H100, **14.6×** on RTX PRO 6000, **21.4×** on A100).
- 🧠 **DSpark drafter: 1.38M trained parameters, 970×–7,760× smaller logit cache.** Freezes the 5-layer `DFlash2` backbone and distills 1st/2nd-order Markov transition heads plus a calibrated survival head (`ECE = 0.0059`), shrinking `[32, 8, 248320]` FP32 draft caches from `254.3 MB` to `262 KB` (`K=128`) or `32.8 KB` (`K=16`).
- 🧩 **Full-graph varlen hybrid verification, zero host sync.** GPU-resident cumulative-survival pruning (`S_j < S_cut`), varlen QSA/PLE decode CUDA graphs, and SM90 8-CTA DSMEM / SM120 68 KB Hyper-Connection FP8 fusion run under `VLLM_GPU_SYNC_CHECK=error` with `0` unexpected host synchronizations.
- 🖥️ **CLI + HybridServe Studio, online or on a laptop.** `hybridserve serve`, `audit-rlvr`, `bench`, and `studio` connect to live OpenAI-compatible `vLLM` servers or replay archived H100 traces on CPU without GPUs.
- 💻 **Runs across three generations of NVIDIA GPUs (`sm_80+`).** Automatic architecture dispatch for Ampere (`A100`), Ada (`L40S`, `RTX 4090`), Hopper (`H100`, `H200`), and Blackwell (`B200`, `RTX PRO 6000`).

## Performance

![HybridServe serving throughput and concurrency scaling on NVIDIA H100 FP8](docs/assets/benchmark-serving.svg)

Single-GPU serving throughput (`tok/s`) and latency on **1× NVIDIA H100 80GB HBM3 (`SM90`, CUDA 13.2)** with `Qwen4-35B-A3B-FP8` (`TP=1`) and `k_max = 7` speculative blocks:

| System | c=1 (tok/s) | c=1 TPOT (ms) | c=8 | c=16 | c=32 | 16K ctx (c=8) | Cold Start (s) | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGLang v0.5.10 AR | 171.5 | 5.38 | 1,022.4 | 1,615.0 | 2,456.3 | 981.9 | 142.3 | 99% |
| SGLang v0.5.10 + DFlash2 | 551.2 | 1.67 | 2,686.6 | 2,792.0 | 3,402.3 | 1,285.1 | 675.5 | 99% |
| vLLM AR | 259.4 | 3.80 | 1,167.4 | 1,775.9 | 2,696.9 | 1,048.9 | 224.1 | 98% |
| vLLM + MTP-3 | 512.9 | 1.87 | 2,117.6 | 2,888.6 | 3,936.5 | 1,483.4 | 234.6 | 100% |
| HybridServe + DFlash2 (Adapt) | 646.2 | 1.46 | 2,581.1 | 2,916.2 | **3,990.7** | 1,366.2 | 76.8 | 100% |
| HybridServe + DSpark (Default) | 706.7 | 1.33 | **2,768.4** | 3,086.8 | 3,968.2 | 1,400.0 | **71.5** | 98% |
| **HybridServe + DSpark (Top-128)** | **714.1** | **1.32** | 2,629.3 | **3,116.4** | 3,966.1 | 1,443.9 | 71.7 | 99% |

Under stochastic RL sampling (`T = 0.6`), lossless rejection sampling sustains **671.3 tok/s** at `c=1` (`1.41 ms` TPOT, `τ = 5.04`) and **3,122.2 tok/s** at `c=16` (`0` host syncs). With 2× H100 lockstep `DP=2 + EP` speculative budget sync, cluster throughput reaches **7,323.8 tok/s** at `c=64`.

![HybridServe 16K tail SLA, RLVR batch-invariance, and hybrid state efficiency](docs/assets/benchmark-sla-rlvr.svg)

Mixed 16K prefill + active decode tail latency and engine-controlled RLVR rollout invariance (`BS = 1, 8, 16`, `G = 8` prompts) on H100:

| Workload & Policy | Key Metric | P50 / BS=1v8 | P90 / BS=1v16 | P99 ITL / Max \|Δlogprob\| | Outcome |
|---|---|---:|---:|---:|---|
| 16K Mixed — Unchunked (`FLOPS=0`) | Inter-token latency | 11.99 ms | 157.30 ms | 343.03 ms | 7.59 s wall |
| 16K Mixed — Loose 34 ms Quota | Inter-token latency | 83.06 ms | 86.62 ms | 104.09 ms | 10.86 s wall |
| **16K Mixed — 14 ms Roofline Quota** | Inter-token latency | **11.84 ms** | **13.10 ms** | **14.39 ms** | **5.29 s (-95.8% P99)** |
| RLVR Rollout — Standard (`INV=0`) | Exact token match | 12.5% | 0.0% | 2.9367 | Diverges at step 1 |
| **RLVR Rollout — Deterministic (`INV=1`)** | Exact token match | **100.0%** | **100.0%** | **0.0000** | **Bitwise identical** |

![HybridServe cross-architecture GPU acceleration across SM80, SM90, and SM120](docs/assets/benchmark-multiarch.svg)

Measured across three NVIDIA GPU generations (`vLLM` V1 `main@a6768a2ac6` + full CUDA Graph capture; full-depth 40L FP8/BF16 on H100 and production-isomorphic `V=248,320, H=2048, hc=4` calibrated engines on RTX PRO 6000 and A100):

| Metric | H100 SXM 80GB (`SM90`) | RTX PRO 6000 96GB (`SM120`) | A100 SXM4 80GB (`SM80`) |
|---|---:|---:|---:|
| Single-stream decode (`c=1` vs AR) | **2.75×** (`714.1 tok/s`) | **4.62×** (`1,421.5 tok/s`) | **4.32×** (`1,077.7 tok/s`) |
| Concurrent throughput (`c=16` vs AR) | **1.88×** (`3,116.4 tok/s`) | **1.82×** (`6,174.3 tok/s`) | **1.72×** (`4,783.8 tok/s`) |
| Mixed prefill + decode ITL spike cut | **23.9×** (`343.0 → 14.4 ms`) | **3.75×** (`48.3 → 12.9 ms`) | **3.08×** (`1,259 → 408 ms`) |
| 128-token state ring shared-prefix TTFT | **2.30×–6.24×** (`2.7 TB/s`) | **14.6×** (`206.4 → 14.2 ms`) | **21.4×** (`1,905 → 89.2 ms`) |
| RLVR `BS=1 vs 8/16` max `\|Δlogprob\|` | **`0.00e+00`** (`100%`) | **`0.00e+00`** (`100%`) | **`0.00e+00`** (`100%`) |

Full benchmark harnesses and build scripts are in [artifacts/README.md](artifacts/README.md).

## Quick start

Explore archived H100 benchmarks, replay RLVR invariance audits, and launch **HybridServe Studio** on any machine (CPU-only, no GPU required):

```bash
pip install -e demo_app
hybridserve bench --summary
hybridserve audit-rlvr --replay
hybridserve studio --host 127.0.0.1 --port 7860
```

To serve live models on an NVIDIA GPU (`sm_80+`), apply the unified `vLLM` patch and launch `hybridserve serve`:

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

Once `vllm serve` is listening on `http://127.0.0.1:8000`, query it from another terminal:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen4-35B-A3B-FP8",
       "messages": [{"role": "user", "content": "Find the smallest positive integer n with 7n ≡ 1 (mod 30)."}]}'
```

Any OpenAI-compatible client, RLVR trainer, or `hybridserve studio --endpoint http://127.0.0.1:8000/v1` can connect directly.

### Requirements

- **CLI & Studio walkthrough (`--replay` / `--dry-run`)**: Python 3.10+, Linux or macOS, CPU-only (`fastapi>=0.110`, `uvicorn>=0.27`).
- **Live GPU engine**: Linux x86_64, Python 3.10+, PyTorch 2.10+ / CUDA 12.4+ (CUDA 13.2+ recommended for Hopper TMA and native Blackwell `sm_120a`), NVIDIA GPU with compute capability `8.0+` (`A100`, `L40S`, `RTX 4090`, `H100`, `H200`, `B200`, `RTX PRO 6000`).

## Models & Hardware Profiles

HybridServe supports `Qwen4-35B-A3B` target checkpoints paired with either `DFlash2` or the distilled `DSpark` speculator:

| Role | Checkpoint | Precision & Layout | Notes |
|---|---|---|---|
| Target (FP8) | `Qwen/Qwen4-35B-A3B-FP8` | W8A8 FP8 (`TP=1` on 80 GB+) | 40L hybrid: 30 GDN + 10 QSA + PLE + 4-stream HC + 256-expert MoE |
| Target (BF16) | `Qwen/Qwen4-35B-A3B` | BF16 (`TP=2` on 80 GB, `TP=1` on 96 GB) | Native path for `SM80` Ampere (`0 MB` zero-copy shared draft head) |
| Base Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` | 5L block-diffusion (`k_max=7`) | Plug-and-play with HybridServe adaptive GPU verification |
| **DSpark Drafter** | [`artifacts/Qwen4-35B-A3B-DSpark`](artifacts/Qwen4-35B-A3B-DSpark/config.json) | Frozen 5L + `1.38M` trained params | Adds 1st/2nd-order Markov reranking + calibrated survival head (`ECE=0.0059`) |

To reproduce the `Qwen4-35B-A3B-DSpark` Safetensors checkpoint from `DFlash2` via two-stage online-aligned distillation:

```bash
python artifacts/scripts/distill_qwen4_dspark.py \
  --target-model /models/Qwen4-35B-A3B-FP8 \
  --base-draft-model /models/Qwen4-35B-A3B-Dflash2 \
  --output-model /models/Qwen4-35B-A3B-DSpark \
  --rollout-dir ./dspark_rollouts \
  --bench-suite artifacts/benchmarks_h100/bench_suite.py \
  --gsm8k-test /datasets/gsm8k_test.jsonl --gpus 1,2,3,4,5,6,7
```

`hybridserve serve --arch` automatically selects hardware-matched kernels and Roofline prefill budgets:

| `--arch` | Target GPUs | Draft `lm_head` | Hyper-Connection & GDN Kernel Path |
|---|---|---|---|
| `auto` | Runtime SM detection | Auto (`FP8` on `≥sm_89`, shared `BF16` on `sm_80`) | Dispatched at engine startup |
| `sm80` | A100 80GB | Zero-copy shared target `BF16` (`saves 1.02 GB`) | Fused BF16 dual-tier HC + Triton GDN (`250 TFLOPS` quota) |
| `sm89` | L40S / RTX 4090 | Online CUTLASS W8A8 FP8 (`-50%` memory) | `68 KB` smem direct-FP8 HC (`295 TFLOPS` quota) |
| `sm90` | H100 / H200 | Online CUTLASS W8A8 FP8 (`1.93×` faster) | Hopper `8-CTA DSMEM` + TMA FP8 HC + CuTe GDN (`670 TFLOPS` quota) |
| `sm100` | B200 / GB200 | Online CUTLASS W8A8 FP8 | Blackwell CuTe / Triton FP8 HC + GDN (`1,500 TFLOPS` quota) |
| `sm120` | RTX PRO 6000 Blackwell | Online CUTLASS W8A8 FP8 (`1.94×` faster) | `68 KB` smem direct-FP8 HC + `sm_120a` GDN (`680 TFLOPS` quota) |

## Use the API & Studio

The serving endpoint exposes standard OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` routes, including token `logprobs` required by RLVR trainers and live consistency audits:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B-FP8",
    messages=[{"role": "user", "content": "Compute 17^2 mod 29 step by step."}],
)
print(resp.choices[0].message.content)
```

Audit live cross-concurrency token and logprob parity against any running endpoint:

```bash
hybridserve audit-rlvr --endpoint http://127.0.0.1:8000/v1 --concurrencies 1,8,16 --group 8
```

Launch **HybridServe Studio** (`http://127.0.0.1:7860`) to inspect block-by-block Markov transition promotions and GPU survival cuts (`S_j < S_cut`), simulate 16K Roofline prefill quotas, and run live completions or RLVR drift checks:

![HybridServe Studio](docs/assets/studio_ui.png)

Studio REST endpoints: `GET /api/telemetry`, `GET /api/roofline`, `GET /api/preset_cmd`, `POST /api/live_complete`, and `POST /api/live_audit` (details in [demo_app/README.md](demo_app/README.md)).

## Settings

Key options for `hybridserve serve` (pass `--dry-run` to inspect the sanitized environment and `vllm serve` command without launching):

| Option | Default | Meaning |
|---|---|---|
| `--model` | `Qwen/Qwen4-35B-A3B-FP8` | Target hybrid MoE Hugging Face repo ID or local path |
| `--drafter` | `Qwen4-35B-A3B-DSpark` | `DSpark` or `DFlash2` speculative drafter path |
| `--preset` | `interactive` | Workload preset (`interactive`, `long-context-sla`, `rlvr-deterministic`, `rlvr-ring-cache`, `dp-ep-cluster`) |
| `--arch` | `auto` | GPU profile (`auto`, `sm80`, `sm89`, `sm90`, `sm100`, `sm120`) |
| `--port` | `8000` | OpenAI-compatible HTTP listen port |
| `--sla-ms` | preset default | Target Roofline chunked-prefill SLA quota (`VLLM_CHUNKED_PREFILL_TARGET_MS`) |
| `--topk-cache` | `128` | Sparse `DraftLogitsCache` width (`VLLM_SPEC_FORCE_TOPK`; `16,600×` HBM traffic reduction) |
| `--dry-run` | off | Print resolved `VLLM_*` environment and `vllm serve` command, then exit |

Built-in presets configure non-conflicting engine flags automatically (stripping ambient `VLLM_*` overrides before launch):
- `interactive` — Adaptive `DSpark` `k_max=7` speculation, sparse `Top-128` logit cache, HC-FP8 fusion, and strict CUDA sync guard.
- `long-context-sla` — Adds `14.0 ms` Roofline FLOPs chunked prefill and `8,192`-token QSA chunk caps (`14.38 ms` P99 ITL at 16K).
- `rlvr-deterministic` — `VLLM_BATCH_INVARIANT=1` with speculation and ring cache disabled for bitwise-identical rollouts.
- `rlvr-ring-cache` — `128-token` GDN + ShortConv state ring checkpointing (`VLLM_ENABLE_128_STATE_RING_CACHE=1`) for fast `G`-way group rollouts.
- `dp-ep-cluster` — Multi-GPU `--data-parallel-size 2 --enable-expert-parallel` with cost-model speculative budget sync (`VLLM_SPEC_DP_SYNC_ALGORITHM=complex`).

Other commands: `hybridserve audit-rlvr` (live HTTP concurrency probe or `--replay`), `hybridserve bench --summary` (archived H100 table), and `hybridserve studio` (`--host`, `--port`, `--endpoint`).

## Design

Block-diffusion drafters propose `k` tokens in one forward pass, but parallel token heads ignore adjacent draft transitions and waste target FLOPs when late positions collapse at high batch sizes. **DSpark** freezes the 5-layer `DFlash2` transformer and trains only `1.38M` parameters: low-rank 1st/2nd-order Markov transition heads that rerank adjacent token pairs on-device, plus a calibrated survival head whose cumulative product `S_j = ∏_{m≤j} c_m` binary-searches the step verification budget inside a GPU kernel—truncating `1 + 7 → 1 + k*` without host synchronization while storing only sparse `Top-K` draft probabilities for exact residual rejection sampling. On the target side, HybridServe captures varlen decode CUDA graphs across all four heterogeneous state backends (GDN linear recurrences, PLE short convolutions, QSA sparse attention, and fused 4-stream Hyper-Connections), slices long prefills by calibrated Roofline FLOPs quotas, checkpoints recurrent states every 128 tokens on an HBM ring, and—when `VLLM_BATCH_INVARIANT=1` is enabled—locks every reduction to a batch-independent tile order so rollout logprobs stay bitwise identical regardless of batch composition.

## News

- **2026-12** — **HybridServe 0.2.0**: Unified `vLLM` `main@a6768a2ac6` engine patch, hardware-dispatched `SM80` / `SM89` / `SM90` / `SM100` / `SM120` kernel & Roofline profiles, and sanitized preset launcher.
- **2026-12** — **HybridServe 0.1.0**: Initial release with `DSpark` online-aligned distillation, sparse `Top-K` logit caching, `VLLM_BATCH_INVARIANT=1` RLVR auditor, 128-token hybrid state ring, and **HybridServe Studio**.

## Citation

If you use HybridServe in your research or engineering workflows, please cite our system demonstration paper:

```bibtex
@inproceedings{hybridserve2027,
  title     = {{HybridServe}: Speculative Serving, Deterministic Rollouts, and Visual Diagnostics for Hybrid {MoE} Language Models},
  author    = {{The HybridServe authors}},
  booktitle = {Proceedings of the 32nd International Conference on Computational Linguistics (COLING 2027), System Demonstrations},
  year      = {2027},
  url       = {https://github.com/chi2liu/hybridserve}
}
```

## References

HybridServe builds on open-source serving infrastructure, speculative drafters, and hybrid architectures:

- **vLLM** — High-throughput, memory-efficient LLM serving engine (Apache-2.0): <https://github.com/vllm-project/vllm>
- **DFlash & DFlash 2** — Block-diffusion speculative decoding drafters: <https://github.com/z-lab/dflash> · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Baseline Comparison** — `SGLang` (Apache-2.0): <https://github.com/sgl-project/sglang>

## Contributing

Contributions, bug reports, and architecture ports are welcome:

- [CLI, Studio & Test Suite (`pytest -q`)](demo_app/README.md): local installation, mock-endpoint live audit tests, and Studio API routes.
- [Engine Patch, Distillation & Benchmarks](artifacts/README.md): applying `hybridserve_vllm_latest.patch`, reproducing `DSpark`, and running `bench_suite.py`.
- Issue tracker: <https://github.com/chi2liu/hybridserve/issues>

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 The HybridServe authors.

HybridServe's engine patch targets `vLLM` (Apache-2.0). Target model checkpoints and base `DFlash2` draft weights are obtained from their respective upstream repositories under their original licenses.
