# HybridServe Engine Patches & Drafter Distillation

This directory contains the unified `vLLM` V1 engine patches, standalone `Qwen4-35B-A3B-DSpark` frozen-backbone distillation script, drafter architecture configuration, and SM90 H100 evaluation scripts.

## Contents

- `patches/phase1_vllm_qwen4_dflash2_adaptive.patch`:
  Zero-copy `hc_mix` hidden-state tapping at Eagle3 auxiliary layers `(20, 24, 28, 32, 36)`, block-diffusion `DFlash2` proposer, and `DecodePerfCache` runtime estimator on `vLLM` V1 (commit `50e9608da`).
- `patches/phase2_deepinfer_vllm_qwen4_dspark.patch`:
  Full HybridServe engine & distillation implementation (`TargetSamplingCudaGraph` 3-graph shared pool, `MappedHostMemoryTensor`, sparse Top-`K` `DraftLogitsCache`, `N-2` event ring + `_decoupled_assign_and_scan_kernel`, `FlopsEstimator` Roofline prefill quota, QSA `8192` pre-split + 4-in-1 `qsa_prepare`, SM90 8-CTA `HcUpGateMixSmallMFp8`, `DFlash2DSparkDraftModel` + `DSparkCalibratedConfidenceHead`, `VLLM_BATCH_INVARIANT=1`, `VLLM_ENABLE_128_STATE_RING_CACHE`, and `spec_dp_sync_algorithm`).
- `scripts/distill_qwen4_dspark.py`:
  Standalone two-stage frozen-backbone distillation & `materialize_tables()` Safetensors export script for `Qwen4-35B-A3B-DSpark`.
- `Qwen4-35B-A3B-DSpark/config.json`:
  Exported `DFlash2DSparkDraftModel` architecture configuration.
- `benchmarks_h100/bench_suite.py` & `bench_p3_suite.py`:
  End-to-end speculative serving, mixed 16K ITL quota, and `BATCH_INVARIANT` RLVR evaluation harnesses.

## Build, Distillation & Serving on NVIDIA H100 (SM90)

```bash
# 1. Clone vLLM at baseline commit and apply HybridServe patches
git clone https://github.com/vllm-project/vllm.git
cd vllm && git checkout 50e9608da
git apply /path/to/hybridserve/artifacts/patches/phase1_vllm_qwen4_dflash2_adaptive.patch
git apply /path/to/hybridserve/artifacts/patches/phase2_deepinfer_vllm_qwen4_dspark.patch
pip install -e . --no-build-isolation

# 2. (Optional) Distill Qwen4-35B-A3B-DSpark weights on H100 GPUs
python scripts/distill_qwen4_dspark.py \
  --target-model /models/Qwen4-35B-A3B-FP8 \
  --base-draft-model /models/Qwen4-35B-A3B-Dflash2 \
  --output-model /models/Qwen4-35B-A3B-DSpark \
  --rollout-dir ./dspark_rollouts \
  --bench-suite /path/to/hybridserve/artifacts/benchmarks_h100/bench_suite.py \
  --gsm8k-test /datasets/gsm8k_test.jsonl \
  --gpus 1,2,3,4,5,6,7

# 3. Launch live HybridServe server & Studio UI
pip install -e /path/to/hybridserve/demo_app
python -m hybridserve serve --model /models/Qwen4-35B-A3B-FP8 \
  --drafter /models/Qwen4-35B-A3B-DSpark --preset interactive --port 8000
python -m hybridserve studio --endpoint http://127.0.0.1:8000/v1 --port 7860
```
