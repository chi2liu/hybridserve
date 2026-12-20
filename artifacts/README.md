# HybridServe Engine Patches, Distillation & H100 Reproducibility Artifacts

This directory bundles the complete Apache-2.0 engine patches, distillation pipeline, H100 benchmark harnesses, and `Qwen4-35B-A3B-DSpark` model configuration & distillation telemetry.

## 1. Bundled Artifact Inventory & Full SHA-256 Checksums

All 73 bundled files (unified latest-`vLLM` engine patch, archival baseline patches, standalone distillation script, H100 evaluation harnesses, `Qwen4-35B-A3B-DSpark` metadata, and raw Phase 1 + Phase 2 H100 benchmark JSONs & logs) are listed with full 64-character SHA-256 digests in [`SHA256SUMS.txt`](SHA256SUMS.txt) (`cd artifacts && shasum -a 256 -c SHA256SUMS.txt`):

- `patches/hybridserve_vllm_latest.patch` (`a3f4dd00de42397495d59f929757aca2417bc592e493a579d4ea1d420c1afc51`):
  **Primary unified single-step patch** against latest upstream `vLLM` (`main` @ `a6768a2ac6`, `v0.36+`), harmonized with upstream `Qwen4Exp` `SupportsEagle3`, `DraftEarlyExit`, `target_lm_head_quantization`, `vllm.v1.worker.gpu.sample`, and native multi-architecture execution across **NVIDIA Ampere (`SM80`), Ada (`SM89`), Hopper (`SM90`), and Blackwell (`SM100` / `SM120`)** GPUs.
- `patches/phase1_vllm_qwen4_dflash2_adaptive.patch` (`79559b8dff1fa9089af5f901cb47645c445e0777492ebdf6ff6d86bc4ce62b07`) & `patches/phase2_deepinfer_vllm_qwen4_dspark.patch` (`e92de80035fc5a33b163f45f8089f86eda9119abf1ce2cb6cdfcedf47ed2bba7`):
  Archival two-stage patches matching the exact `vLLM` commit (`50e9608da`) used when recording `raw_benchmarks/`.
- `scripts/distill_qwen4_dspark.py` (`b67aac2d08460aa734e607ffc539da3c29b8f1d35e8a961b9faed2cebd5ad196`):
  Standalone copy of the two-stage 7×H100 `DSpark` frozen-backbone distillation & `materialize_tables()` Safetensors export script (identical to the copy applied by `hybridserve_vllm_latest.patch`).
- `benchmarks_h100/`:
  - `bench_suite.py` (`966993f69179c6a696165d8b1a00e95d1fe700d4a54ea5c6c6b748dc3f06fa72`)
  - `bench_p3_suite.py` (`743fe097fb66fe338840f34d45e33ba258512d5648e4ea62db2e5fb10cb9c690`)
  - `bench_suite_sglang.py` (`1e17f57b2e6624cc43e6cd6c815bc866e9a9f9d6682e3d830a75d0a9504970ad`)
- `Qwen4-35B-A3B-DSpark/`:
  - `config.json` (`c4ae90a360e83f615025952ce68836e6d1090c3f2478697efaf8679f3fd8ceae`)
  - `distill_metrics.json` (`c5b80559826db999127fb441e0dca0486c3ffbb03a19830ef981c0b23ca18b0b`)
- `raw_benchmarks/phase1/` and `raw_benchmarks/phase2/`:
  Self-contained archive of all raw measured H100 JSON records and run logs (`stock_vllm/`, `stock_sglang/`, `deepinfer_vllm/`, `p0/`, `p1/`, `p2/`, `p3/`) backing the `HybridServe Studio` replay and audit panels.

## 2. Live SM90 H100 Engine Build & Patch Installation

Note: Multi-gigabyte Safetensors weights (`Qwen4-35B-A3B-FP8` ~35 GB, base `Qwen4-35B-A3B-Dflash2`, and exported `Qwen4-35B-A3B-DSpark` `model.safetensors` ~129 MB) are excluded from the repository due to Git archive size limits. On an SM90 NVIDIA H100 node (CUDA 13.2+, PyTorch 2.14+) with base target and `DFlash2` checkpoints available locally or from HuggingFace (`Qwen/Qwen4-35B-A3B-FP8`, `RadixArk/Qwen4-35B-A3B-Dflash2`), build the full live engine and reproduce `Qwen4-35B-A3B-DSpark` as follows:

```bash
# 1. Verify bundled artifact checksums, clone latest vLLM, and apply unified HybridServe patch
(cd /path/to/hybridserve/artifacts && shasum -a 256 -c SHA256SUMS.txt)
git clone https://github.com/vllm-project/vllm.git
cd vllm && git checkout a6768a2ac6
git apply /path/to/hybridserve/artifacts/patches/hybridserve_vllm_latest.patch
pip install -e . --no-build-isolation

# 2. (Optional) Reproduce Qwen4-35B-A3B-DSpark Safetensors weights via 7x H100 distillation
#    Explicitly pass portable paths for --rollout-dir, --bench-suite, and --gsm8k-test
#    (by default GPUs 1..7 are used while GPU 0 is left free via --forbid-gpu0)
python scripts/distill_qwen4_dspark.py \
  --target-model /models/Qwen4-35B-A3B-FP8 \
  --base-draft-model /models/Qwen4-35B-A3B-Dflash2 \
  --output-model /models/Qwen4-35B-A3B-DSpark \
  --rollout-dir ./dspark_rollouts \
  --bench-suite /path/to/hybridserve/artifacts/benchmarks_h100/bench_suite.py \
  --gsm8k-test /datasets/gsm8k_test.jsonl \
  --gpus 1,2,3,4,5,6,7

# 3. Launch live HybridServe server & connect HybridServe Studio / RLVR auditor
#    Pass --arch auto (default) or explicit --arch {sm80,sm89,sm90,sm100,sm120}
pip install -e /path/to/hybridserve/demo_app
python -m hybridserve serve --model /models/Qwen4-35B-A3B-FP8 \
  --drafter /models/Qwen4-35B-A3B-DSpark --preset interactive --arch auto --port 8000
python -m hybridserve studio --endpoint http://127.0.0.1:8000/v1 --port 7860
```

### Supported NVIDIA GPU Architectures (`hybridserve_vllm_latest.patch`)

| Architecture | Representative GPUs | Speculative Drafter Head | HyperConnection & GDN Path | RLVR `BATCH_INVARIANT=1` |
| :--- | :--- | :--- | :--- | :--- |
| **`SM80`** | NVIDIA A100 80GB | Zero-copy shared BF16 `target_lm_head` | BF16 HC + C++ FP8 group quant, Triton GDN | Bitwise exact (`0.0` logprob diff) |
| **`SM89`** | NVIDIA L40S / RTX 4090 | W8A8 FP8 (`CutlassFp8LinearKernel`) | 68 KB smem Triton / CuTe FP8 HC | Bitwise exact (`0.0` logprob diff) |
| **`SM90`** | NVIDIA H100 / H200 | W8A8 FP8 (`CutlassFp8LinearKernel`) | Hopper TMA 132 KB FP8 HC + CuTe GDN | Bitwise exact (`0.0` logprob diff) |
| **`SM100`** | NVIDIA B200 / GB200 | W8A8 FP8 (`CutlassFp8LinearKernel`) | Blackwell CuTe / Triton FP8 HC + GDN | Bitwise exact (`0.0` logprob diff) |
| **`SM120`** | NVIDIA RTX PRO 6000 Blackwell | W8A8 FP8 (`CutlassFp8LinearKernel`) | 68 KB smem Triton / CuTe FP8 HC + `sm_120a` GDN | Bitwise exact (`0.0` logprob diff) |

