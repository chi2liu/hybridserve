# HybridServe

**Speculative Serving, Deterministic Rollouts, and Visual Diagnostics for Hybrid MoE Language Models**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**HybridServe** is an open-source speculative inference engine extension, lightweight frozen-backbone drafter distillation pipeline, deterministic RLVR rollout auditor, and interactive browser diagnostic workbench (**HybridServe Studio**) built atop `vLLM` for 40-layer hybrid Mixture-of-Experts (MoE) language models (`Qwen4-35B-A3B` + `Qwen4-35B-A3B-DSpark`).

---

## Repository Structure

```text
.
├── LICENSE                     # Apache License 2.0
├── README.md                   # Overview & quickstart
├── demo_app/                   # Installable `hybridserve` CLI & HybridServe Studio web UI
│   ├── LICENSE
│   ├── README.md
│   ├── pyproject.toml
│   └── hybridserve/
│       ├── __init__.py
│       ├── __main__.py         # `serve`, `audit-rlvr`, `bench`, and `studio` commands
│       ├── studio_app.py       # FastAPI server & live OpenAI-compatible proxy routes
│       ├── telemetry_data.py   # Calibrated Roofline surrogate & walkthrough presets
│       └── static/index.html   # Interactive HybridServe Studio browser UI
└── artifacts/                  # vLLM engine patch, distillation & H100 harnesses
    ├── README.md               # SM90 H100 build, distillation & serving instructions
    ├── patches/
    │   └── hybridserve_vllm_latest.patch
    ├── scripts/
    │   └── distill_qwen4_dspark.py
    ├── Qwen4-35B-A3B-DSpark/
    │   └── config.json
    └── benchmarks_h100/
        ├── bench_suite.py
        └── bench_p3_suite.py
```

---

## Quickstart

### 1. Install `hybridserve` CLI & Launch HybridServe Studio

```bash
cd demo_app
pip install -e .

# Launch HybridServe Studio (Offline Walkthrough Mode or Live Endpoint Mode)
python -m hybridserve studio --host 127.0.0.1 --port 7860
```

### 2. Speculative Serving & RLVR Determinism Audit

```bash
# Inspect resolved vLLM flags across SM80 (A100), SM90 (H100), or SM120 (RTX PRO 6000 Blackwell)
python -m hybridserve serve \
  --model /models/Qwen4-35B-A3B-FP8 \
  --drafter /models/Qwen4-35B-A3B-DSpark \
  --preset interactive --arch auto --sla-ms 14 --dry-run

# Audit live HTTP token & logprob invariance against a running vLLM endpoint
python -m hybridserve audit-rlvr --endpoint http://127.0.0.1:8000/v1
```

### 3. Multi-Architecture `vLLM` Engine Patch & `DSpark` Distillation

`artifacts/patches/hybridserve_vllm_latest.patch` targets upstream `vLLM` (`main` @ `a6768a2ac6`) and supports **NVIDIA A100 (`SM80`), Ada (`SM89`), H100/H200 (`SM90`), B200 (`SM100`), and RTX PRO 6000 Blackwell (`SM120`)** GPUs with hardware-calibrated FLOPS prefill quotas, architecture-dispatched HyperConnection & GDN kernels, automatic `< SM89` zero-copy BF16 draft LM head fallback, and bitwise-exact `VLLM_BATCH_INVARIANT=1` RLVR rollouts (`0.0` logprob drift across batch sizes). See [`artifacts/README.md`](artifacts/README.md) for build and distillation instructions.

---

## License

Released under the [Apache License 2.0](LICENSE).
