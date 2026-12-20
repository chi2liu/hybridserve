# HybridServe CLI & Interactive Studio

**HybridServe** is an Apache-2.0 speculative serving launcher, RLVR batch-invariance auditor, and browser-based telemetry inspector built atop vLLM for 40-layer hybrid Mixture-of-Experts language models (`Qwen4-35B-A3B` + `Qwen4-35B-A3B-DSpark`). The unified latest-`vLLM` engine patch (`hybridserve_vllm_latest.patch`), H100 evaluation harnesses, and `Qwen4-35B-A3B-DSpark` distillation artifacts are bundled in `../artifacts/`.

It supports two explicit operating modes:
1. **Offline H100 Benchmark & Walkthrough Mode (`--replay` / offline Studio)**: Runs on any CPU laptop without GPUs, allowing users to inspect measured SM90 H100 benchmark artifacts (KPI cards, 16K mixed-load P99 ITL policies, engine-batch `BS=1,8,16` RLVR invariance, and separate `INV=0` 128-token ring-cache speedups), explore drafter-aware Roofline decode surrogates, and step through an illustrative modular-arithmetic block-diffusion walkthrough calibrated to frozen H100 aggregates (`DSpark-64M`, `DFlash2`, `vLLM MTP3`).
2. **Live Endpoint Mode (`--endpoint http://host:8000/v1`)**: Connects directly to a running OpenAI-compatible `HybridServe / vLLM` GPU server (see `../artifacts/README.md` for latest `vLLM` `main@a6768a2ac6` patch installation and `Qwen4-35B-A3B-DSpark` distillation commands) to execute strict client-concurrency token/logprob consistency probes (`audit-rlvr`) and live `/api/live_complete` Studio completions. Note: `pytest -q` validates CLI flag compilation, environment sanitization, replay fidelity, and live HTTP client/audit logic against local mock endpoints on CPU; live SM90 CUDA kernel execution requires an NVIDIA H100 GPU.

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Inspect resolved vLLM + HybridServe preset flags (--arch auto|sm80|sm89|sm90|sm100|sm120)
python -m hybridserve serve --preset interactive --arch auto --port 8000 --dry-run

# 2. Replay archived H100 engine-batch [1,8,16] RLVR audit (or omit --replay for live HTTP concurrency probe)
python -m hybridserve audit-rlvr --replay

# 3. Print archived 8x H100 1-to-1 single-run serving benchmark summary table
python -m hybridserve bench --summary

# 4. Launch HybridServe Studio interactive Web UI
python -m hybridserve studio --host 127.0.0.1 --port 7860

# 5. Run unit tests
pytest -q
```
