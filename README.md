# HybridServe

**Speculative Serving, Deterministic Rollouts, and Visual Diagnostics for Hybrid MoE Language Models**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**HybridServe** is an open-source speculative inference engine extension, lightweight frozen-backbone drafter distillation pipeline, deterministic RLVR rollout auditor, and interactive browser diagnostic workbench (**HybridServe Studio**) built atop `vLLM` V1 for 40-layer hybrid Mixture-of-Experts (MoE) language models (`Qwen4-35B-A3B` + `Qwen4-35B-A3B-DSpark`).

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
└── artifacts/                  # vLLM V1 engine patches, distillation & H100 harnesses
    ├── README.md               # SM90 H100 build, distillation & serving instructions
    ├── patches/
    │   ├── phase1_vllm_qwen4_dflash2_adaptive.patch
    │   └── phase2_deepinfer_vllm_qwen4_dspark.patch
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
# Inspect resolved vLLM V1 + SM90 flags (or omit --dry-run on an H100 GPU node)
python -m hybridserve serve \
  --model /models/Qwen4-35B-A3B-FP8 \
  --drafter /models/Qwen4-35B-A3B-DSpark \
  --preset interactive --sla-ms 14 --dry-run

# Audit live HTTP token & logprob invariance against a running vLLM endpoint
python -m hybridserve audit-rlvr --endpoint http://127.0.0.1:8000/v1
```

### 3. Apply `vLLM` SM90 Engine Patches & Distill `DSpark`

See [`artifacts/README.md`](artifacts/README.md) for step-by-step instructions to apply the unified `vLLM` patches and run frozen-backbone `Qwen4-35B-A3B-DSpark` distillation on NVIDIA H100 GPUs.

---

## License

Released under the [Apache License 2.0](LICENSE).
