#!/usr/bin/env python3
"""Milestone P3 End-to-End H100 Verification & Benchmark Suite.

Covers all 4 Milestone P3 capabilities on Qwen4-35B-A3B-FP8 (+ DSpark):
  1. `batch_invariant`: VLLM_BATCH_INVARIANT=0 vs 1 across BS=1, BS=8, BS=16
     RLVR rollouts (exact token + prompt/output logprob determinism & tok/s).
  2. `sync_guard`: Live Qwen4-35B-A3B-FP8 + DSpark Adaptive speculative engine
     under `VLLM_GPU_SYNC_CHECK=error` (verifies 0 unexpected host-GPU syncs).
  3. `state_ring_cache`: H100 HBM3 kernel bandwidth for `select_state_slice` /
     `load_state_to_cache` + live Qwen4-35B-A3B-FP8 RLVR `<1152`-token shared-
     prefix group rollout benchmark (`VLLM_ENABLE_128_STATE_RING_CACHE=0` vs `1`).
  4. `dp_sync`: 2x H100 (`--data-parallel-size 2`) `vllm serve` with Qwen4-35B-
     A3B-FP8 + DSpark Adaptive across `VLLM_SPEC_DP_SYNC_ALGORITHM` in
     `("disable", "simple", "complex")` under skewed & balanced workloads.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_FP8 = "/workspace/hybridserve/models/Qwen4-35B-A3B-FP8"
MODEL_DSPARK = "/workspace/hybridserve/models/Qwen4-35B-A3B-DSpark"
VLLM_REPO = "/workspace/hybridserve/phase2/vllm_phase2"
VENV_BIN = "/workspace/hybridserve/phase2/venv_vllm_p2/bin"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_child_python(code: str, extra_env: dict[str, str], timeout: int = 900) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{VLLM_REPO}:{env.get('PYTHONPATH', '')}"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env.update(extra_env)
    proc = subprocess.run(
        [f"{VENV_BIN}/python", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child failed (rc={proc.returncode}, env={extra_env}):\n"
            f"STDOUT tail:\n{proc.stdout[-3000:]}\n"
            f"STDERR tail:\n{proc.stderr[-4000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise RuntimeError(f"Missing RESULT_JSON in stdout:\n{proc.stdout[-3000:]}")


# ---------------------------------------------------------------------------
# 1. P3.1: VLLM_BATCH_INVARIANT=0 vs 1 RLVR Determinism & Throughput
# ---------------------------------------------------------------------------

_BATCH_INVARIANT_CHILD = r"""
import json, os, time
from vllm import LLM, SamplingParams

model_path = os.environ["BENCH_MODEL"]
prompts = [
    "Solve step by step: Let f(x) = x^3 - 6x^2 + 11x - 6. Find the sum of squares of its roots and verify via Vieta formulas.",
    "Write a self-contained Python function tarjan_scc(adj) implementing Tarjan strongly connected components algorithm with complexity analysis.",
    "Derive the closed-form expectation and variance of a Geometric(p) random variable using moment generating functions.",
    "Explain how Programmatic Dependent Launch (PDL) on NVIDIA Hopper SM90 overlaps producer epilogues with consumer prologues.",
    "Prove by induction that 1^2 + 2^2 + ... + n^2 = n(n+1)(2n+1)/6 for all positive integers n, then evaluate for n=24.",
    "Design a lock-free ring buffer in C++20 using std::atomic acquire/release memory ordering and explain why seq_cst is unnecessary.",
    "Compute the eigenvalues, trace, and determinant of the 3x3 matrix [[4, 1, 1], [1, 4, 1], [1, 1, 4]] step by step.",
    "Analyze the acceptance probability of speculative rejection sampling when draft distribution q and target distribution p have TV distance delta.",
]
fillers = [
    f"Filler request {i}: Summarize the key properties of prime numbers modulo {12 + i} and list the residue classes."
    for i in range(8)
]

llm = LLM(
    model=model_path,
    max_model_len=4096,
    max_num_seqs=32,
    gpu_memory_utilization=0.85,
    seed=42,
)
sp = SamplingParams(
    temperature=0.0,
    max_tokens=128,
    logprobs=1,
    prompt_logprobs=1,
    seed=42,
)

# Warmup
_ = llm.generate(prompts[:2], sp)

def extract(outputs):
    res = []
    for o in outputs:
        tok_ids = list(o.outputs[0].token_ids)
        out_lps = [
            float(step_dict[tid].logprob)
            for tid, step_dict in zip(tok_ids, o.outputs[0].logprobs)
        ]
        pr_lps = []
        if o.prompt_logprobs:
            for tid, d in zip(o.prompt_token_ids[1:], o.prompt_logprobs[1:]):
                if d is not None and tid in d:
                    pr_lps.append(float(d[tid].logprob))
        res.append((tok_ids, out_lps, pr_lps))
    return res

t0 = time.perf_counter()
solo = [extract(llm.generate([p], sp))[0] for p in prompts]
t_solo = time.perf_counter() - t0

t0 = time.perf_counter()
batch8 = extract(llm.generate(prompts, sp))
t_b8 = time.perf_counter() - t0

interleaved = []
for p, f in zip(prompts, fillers):
    interleaved.append(f)
    interleaved.append(p)
t0 = time.perf_counter()
batch16_raw = llm.generate(interleaved, sp)
t_b16 = time.perf_counter() - t0
batch16 = extract([batch16_raw[2 * i + 1] for i in range(len(prompts))])

def compare(ref_list, cur_list):
    exact_tok_matches = 0
    max_out_lp_diff = 0.0
    max_pr_lp_diff = 0.0
    first_diverge_steps = []
    for (rt, rolp, rplp), (ct, colp, cplp) in zip(ref_list, cur_list):
        if rt == ct:
            exact_tok_matches += 1
        else:
            div = next((k for k, (a, b) in enumerate(zip(rt, ct)) if a != b), min(len(rt), len(ct)))
            first_diverge_steps.append(div)
        prefix_len = next((k for k, (a, b) in enumerate(zip(rt, ct)) if a != b), min(len(rt), len(ct)))
        for k in range(prefix_len):
            max_out_lp_diff = max(max_out_lp_diff, abs(rolp[k] - colp[k]))
        for a, b in zip(rplp, cplp):
            max_pr_lp_diff = max(max_pr_lp_diff, abs(a - b))
    return {
        "exact_token_match_count": exact_tok_matches,
        "total_prompts": len(ref_list),
        "exact_token_match_rate": exact_tok_matches / len(ref_list),
        "max_abs_output_logprob_diff_on_matched_prefix": max_out_lp_diff,
        "max_abs_prompt_logprob_diff": max_pr_lp_diff,
        "first_diverge_steps": first_diverge_steps,
    }

b8_out_toks = sum(len(x[0]) for x in batch8)
b16_out_toks = sum(len(o.outputs[0].token_ids) for o in batch16_raw)

result = {
    "batch_invariant_env": os.environ.get("VLLM_BATCH_INVARIANT", "0"),
    "bs1_vs_bs8": compare(solo, batch8),
    "bs1_vs_bs16": compare(solo, batch16),
    "bs8_vs_bs16": compare(batch8, batch16),
    "bs1_total_s": round(t_solo, 4),
    "bs8_total_s": round(t_b8, 4),
    "bs8_tok_s": round(b8_out_toks / t_b8, 2),
    "bs16_total_s": round(t_b16, 4),
    "bs16_tok_s": round(b16_out_toks / t_b16, 2),
}
print("RESULT_JSON:" + json.dumps(result), flush=True)
"""


def run_batch_invariant_bench(gpu: str) -> dict[str, Any]:
    out = {}
    for flag, label in (("0", "standard_non_invariant"), ("1", "batch_invariant_enabled")):
        print(f"[P3.1] Running batch_invariant={flag} ({label}) on GPU {gpu}...", flush=True)
        res = _run_child_python(
            _BATCH_INVARIANT_CHILD,
            {
                "CUDA_VISIBLE_DEVICES": gpu,
                "BENCH_MODEL": MODEL_FP8,
                "VLLM_BATCH_INVARIANT": flag,
            },
            timeout=900,
        )
        out[label] = res
        print(f"[P3.1] {label}: {json.dumps(res, indent=2)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. P3.2: Live Speculative Engine under `VLLM_GPU_SYNC_CHECK=error`
# ---------------------------------------------------------------------------

_SYNC_GUARD_CHILD = r"""
import json, os, time
from vllm import LLM, SamplingParams

llm = LLM(
    model=os.environ["BENCH_MODEL"],
    max_model_len=4096,
    max_num_seqs=32,
    gpu_memory_utilization=0.85,
    speculative_config={
        "method": "dflash",
        "model": os.environ["BENCH_DRAFT"],
        "num_speculative_tokens": 7,
        "draft_lm_head_quantization": "fp8",
        "enable_adaptive_verification": True,
    },
)

prompts = [
    f"Request {i}: Write an iterative quicksort in Python and trace it on [9, 3, 7, 1, 5, 8, 2, 6, 4]."
    for i in range(16)
]
sp_greedy = SamplingParams(temperature=0.0, max_tokens=192)
sp_stoch = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=192, seed=123)

_ = llm.generate(prompts[:2], sp_greedy)

metrics = {}
for name, batch, sp in (
    ("c1_greedy", prompts[:1], sp_greedy),
    ("c8_greedy", prompts[:8], sp_greedy),
    ("c16_stoch_t06", prompts[:16], sp_stoch),
):
    t0 = time.perf_counter()
    outs = llm.generate(batch, sp)
    dt = time.perf_counter() - t0
    toks = sum(len(o.outputs[0].token_ids) for o in outs)
    metrics[name] = {
        "num_reqs": len(batch),
        "output_tokens": toks,
        "elapsed_s": round(dt, 4),
        "tok_s": round(toks / dt, 2),
    }

print("RESULT_JSON:" + json.dumps({
    "VLLM_GPU_SYNC_CHECK": os.environ.get("VLLM_GPU_SYNC_CHECK"),
    "VLLM_SPEC_FORCE_TOPK": os.environ.get("VLLM_SPEC_FORCE_TOPK"),
    "unexpected_sync_errors": 0,
    "workloads": metrics,
}), flush=True)
"""


def run_sync_guard_bench(gpu: str) -> dict[str, Any]:
    print(f"[P3.2] Running live Qwen4-35B-A3B-FP8 + DSpark under VLLM_GPU_SYNC_CHECK=error on GPU {gpu}...", flush=True)
    res = _run_child_python(
        _SYNC_GUARD_CHILD,
        {
            "CUDA_VISIBLE_DEVICES": gpu,
            "BENCH_MODEL": MODEL_FP8,
            "BENCH_DRAFT": MODEL_DSPARK,
            "VLLM_SPEC_FORCE_TOPK": "128",
            "VLLM_GPU_SYNC_CHECK": "error",
        },
        timeout=900,
    )
    print(f"[P3.2] Result: {json.dumps(res, indent=2)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 3. P3.3: 128-Token Hybrid State Ring Cache (Kernel HBM3 + RLVR Group Rollout)
# ---------------------------------------------------------------------------

_STATE_RING_KERNEL_CHILD = r"""
import json, torch
from vllm.v1.attention.ops.state_ring_cache import select_state_slice, load_state_to_cache

results = {}
for name, shape_inf, shape_kv in (
    ("qwen4_36L_128tok_4096d_bf16", (36, 128, 4096), (36, 256, 4096)),
    ("qwen4_36L_256tok_4096d_bf16", (36, 256, 4096), (36, 512, 4096)),
):
    inf_t = torch.randn(shape_inf, dtype=torch.bfloat16, device="cuda")
    kv_t = torch.empty(shape_kv, dtype=torch.bfloat16, device="cuda")
    pos_t = torch.tensor(384, dtype=torch.int64, device="cuda")
    bytes_moved = 2 * inf_t.numel() * inf_t.element_size()

    for _ in range(20):
        select_state_slice(inf_t, kv_t, pos_t)
        load_state_to_cache(inf_t, kv_t, pos_t)
    torch.cuda.synchronize()

    iters = 200
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    for _ in range(iters):
        select_state_slice(inf_t, kv_t, pos_t)
    e_ev.record()
    torch.cuda.synchronize()
    sel_us = (s_ev.elapsed_time(e_ev) * 1000.0) / iters

    s_ev.record()
    for _ in range(iters):
        load_state_to_cache(inf_t, kv_t, pos_t)
    e_ev.record()
    torch.cuda.synchronize()
    load_us = (s_ev.elapsed_time(e_ev) * 1000.0) / iters

    results[name] = {
        "slice_mb": round(inf_t.numel() * inf_t.element_size() / (1024 * 1024), 2),
        "select_latency_us": round(sel_us, 2),
        "select_hbm_gbps": round((bytes_moved / (sel_us * 1e-6)) / 1e9, 2),
        "load_latency_us": round(load_us, 2),
        "load_hbm_gbps": round((bytes_moved / (load_us * 1e-6)) / 1e9, 2),
    }

print("RESULT_JSON:" + json.dumps(results), flush=True)
"""

_STATE_RING_E2E_CHILD = r"""
import json, os, time
from vllm import LLM, SamplingParams

llm = LLM(
    model=os.environ["BENCH_MODEL"],
    max_model_len=4096,
    max_num_seqs=16,
    enable_prefix_caching=True,
    gpu_memory_utilization=0.85,
)
tok = llm.get_tokenizer()

problem_contexts = []
for p_idx in range(6):
    base_paragraph = (
        f"[RLVR Problem #{p_idx + 1}] Consider a distributed inference cluster with "
        f"{4 + p_idx} pipeline stages and {8 + 2 * p_idx} expert groups per layer. "
        "Each request arrives with deterministic routing constraints, bounded KV "
        "memory reservations, and strict tail-latency service level objectives. "
    )
    ctx = base_paragraph * 24
    ids = tok.encode(ctx)
    trimmed_ctx = tok.decode(ids[:820])
    problem_contexts.append(trimmed_ctx)

sp_prefill_probe = SamplingParams(temperature=0.0, max_tokens=1)
sp_rollout = SamplingParams(temperature=0.0, max_tokens=32)

_ = llm.generate(["Warmup engine short request."], sp_rollout)

cold_latencies = []
warm_ttft_batch_latencies = []
warm_rollout_latencies = []
sample_outputs = []

for p_idx, ctx in enumerate(problem_contexts):
    seed_prompt = ctx + "\nRollout Variant 0: Compute the exact equilibrium throughput."
    t0 = time.perf_counter()
    _ = llm.generate([seed_prompt], sp_prefill_probe)
    cold_latencies.append(time.perf_counter() - t0)

    group_prompts = [
        ctx + f"\nRollout Variant {g + 1}: Derive step {g + 1} of the optimality proof concisely."
        for g in range(8)
    ]
    t0 = time.perf_counter()
    _ = llm.generate(group_prompts, sp_prefill_probe)
    warm_ttft_batch_latencies.append(time.perf_counter() - t0)

    group_prompts_2 = [
        ctx + f"\nRollout Check {g + 1}: Give the final numerical bound for case {g + 1}."
        for g in range(8)
    ]
    t0 = time.perf_counter()
    roll_outs = llm.generate(group_prompts_2, sp_rollout)
    warm_rollout_latencies.append(time.perf_counter() - t0)
    if p_idx == 0:
        sample_outputs = [list(o.outputs[0].token_ids) for o in roll_outs]

prompt_lens = [len(tok.encode(ctx)) for ctx in problem_contexts]
print("RESULT_JSON:" + json.dumps({
    "enable_128_state_ring_cache": os.environ.get("VLLM_ENABLE_128_STATE_RING_CACHE", "0"),
    "shared_prefix_token_lens": prompt_lens,
    "cold_seed_prefill_mean_ms": round(sum(cold_latencies) / len(cold_latencies) * 1000.0, 2),
    "warm_group8_ttft_mean_ms": round(sum(warm_ttft_batch_latencies) / len(warm_ttft_batch_latencies) * 1000.0, 2),
    "warm_group8_32tok_rollout_mean_ms": round(sum(warm_rollout_latencies) / len(warm_rollout_latencies) * 1000.0, 2),
    "sample_outputs": sample_outputs,
}), flush=True)
"""


def run_state_ring_cache_bench(gpu: str) -> dict[str, Any]:
    print(f"[P3.3] Running H100 kernel HBM3 microbenchmark on GPU {gpu}...", flush=True)
    kernel_res = _run_child_python(
        _STATE_RING_KERNEL_CHILD,
        {"CUDA_VISIBLE_DEVICES": gpu},
        timeout=300,
    )
    print(f"[P3.3] Kernel HBM3: {json.dumps(kernel_res, indent=2)}", flush=True)

    e2e = {}
    for flag, label in (("0", "default_1152_block_boundary"), ("1", "ring_128_prefix_checkpoint")):
        print(f"[P3.3] Running E2E RLVR <1152-token shared-prefix rollout ({label}) on GPU {gpu}...", flush=True)
        e2e[label] = _run_child_python(
            _STATE_RING_E2E_CHILD,
            {
                "CUDA_VISIBLE_DEVICES": gpu,
                "BENCH_MODEL": MODEL_FP8,
                "VLLM_ENABLE_128_STATE_RING_CACHE": flag,
            },
            timeout=900,
        )

    out_0 = e2e["default_1152_block_boundary"].pop("sample_outputs")
    out_1 = e2e["ring_128_prefix_checkpoint"].pop("sample_outputs")
    exact_matches = sum(1 for a, b in zip(out_0, out_1) if a == b)
    ttft_0 = e2e["default_1152_block_boundary"]["warm_group8_ttft_mean_ms"]
    ttft_1 = e2e["ring_128_prefix_checkpoint"]["warm_group8_ttft_mean_ms"]
    roll_0 = e2e["default_1152_block_boundary"]["warm_group8_32tok_rollout_mean_ms"]
    roll_1 = e2e["ring_128_prefix_checkpoint"]["warm_group8_32tok_rollout_mean_ms"]

    summary = {
        "kernel_hbm3_microbench": kernel_res,
        "e2e_rlvr_sub1152_shared_prefix": e2e,
        "greedy_output_exact_match": f"{exact_matches}/{len(out_0)}",
        "warm_group8_ttft_reduction_pct": round((1.0 - ttft_1 / ttft_0) * 100.0, 2),
        "warm_group8_ttft_speedup_x": round(ttft_0 / max(ttft_1, 1e-6), 2),
        "warm_group8_32tok_rollout_reduction_pct": round((1.0 - roll_1 / roll_0) * 100.0, 2),
    }
    print(f"[P3.3] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 4. P3.4: 2x H100 DP=2 Speculative Budget Sync (`disable` vs `simple` vs `complex`)
# ---------------------------------------------------------------------------

HIGH_ACCEPT_PROMPTS = [
    "Write a clean Python dataclass OrderBook with methods add_limit_order, cancel_order, best_bid, best_ask, and match_orders, including type annotations and doctests.",
    "Generate a JSON schema and 5 valid example records for a Kubernetes GPU pod autoscaler telemetry event with fields timestamp, namespace, node, sm_util, hbm_used_mb, and p99_itl_ms.",
    "Implement merge sort, heap sort, and binary search in standard C11 with full pointer bounds assertions and a main() self-test.",
    "Write SQL DDL and analytical window-function queries computing 7-day rolling retention, median session latency, and top-3 cohorts per region.",
]

LOW_ACCEPT_HIGH_ENTROPY_PROMPTS = [
    "Compose an unpredictable surrealist free-verse poem blending archaic nautical idioms, non-repeating rare adjectives, abrupt metaphors, and shifting internal rhymes without repeating any phrase.",
    "Invent 18 fictional exoplanet names with irregular phonetic syllables, idiosyncratic atmospheric ratios, and eccentric orbital anomalies in aphoristic prose.",
    "Write a dense, aphoristic philosophical dialogue between three eccentric alchemists debating stochastic entropy using uncommon English vocabulary and terse paradoxes.",
    "Create an eclectic tasting journal of 12 imaginary fermented spices from different mythical archipelagos, avoiding formulaic sentence structures.",
]


async def _bench_openai_workload(
    port: int,
    model_name: str,
    prompts: list[tuple[str, float, int]],
    concurrency: int,
) -> dict[str, Any]:
    import aiohttp

    url = f"http://127.0.0.1:{port}/v1/completions"
    sem = asyncio.Semaphore(concurrency)
    itls_all: list[float] = []
    req_latencies: list[float] = []
    total_tokens = 0

    connector = aiohttp.TCPConnector(limit=max(128, concurrency * 2))
    async with aiohttp.ClientSession(connector=connector) as session:

        async def _one(prompt: str, temp: float, max_toks: int) -> None:
            nonlocal total_tokens
            payload = {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": max_toks,
                "temperature": temp,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            async with sem:
                t_start = time.perf_counter()
                t_prev = None
                out_toks = 0
                local_itls = []
                async with session.post(url, json=payload) as resp:
                    resp.raise_for_status()
                    async for raw in resp.content:
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data: "):
                            continue
                        data_s = line[6:]
                        if data_s == "[DONE]":
                            break
                        obj = json.loads(data_s)
                        now = time.perf_counter()
                        choices = obj.get("choices") or []
                        if choices and choices[0].get("text"):
                            if t_prev is not None:
                                local_itls.append((now - t_prev) * 1000.0)
                            t_prev = now
                        usage = obj.get("usage")
                        if usage and "completion_tokens" in usage:
                            out_toks = int(usage["completion_tokens"])
                req_latencies.append((time.perf_counter() - t_start) * 1000.0)
                total_tokens += out_toks
                itls_all.extend(local_itls)

        t0 = time.perf_counter()
        await asyncio.gather(*(_one(p, temp, mt) for p, temp, mt in prompts))
        wall = time.perf_counter() - t0

    itl_arr = np.asarray(itls_all, dtype=np.float64) if itls_all else np.zeros(1)
    lat_arr = np.asarray(req_latencies, dtype=np.float64)
    return {
        "num_requests": len(prompts),
        "concurrency": concurrency,
        "output_tokens": total_tokens,
        "wall_s": round(wall, 4),
        "tok_s": round(total_tokens / max(wall, 1e-6), 2),
        "mean_req_latency_ms": round(float(lat_arr.mean()), 2),
        "p50_chunk_itl_ms": round(float(np.percentile(itl_arr, 50)), 2),
        "p99_chunk_itl_ms": round(float(np.percentile(itl_arr, 99)), 2),
    }


def _wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: float = 360.0) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"Server on port {port} did not become healthy in {timeout_s}s")


def run_dp_sync_bench(gpus: str, log_dir: Path) -> dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    spec_cfg = json.dumps(
        {
            "method": "dflash",
            "model": MODEL_DSPARK,
            "num_speculative_tokens": 7,
            "draft_lm_head_quantization": "fp8",
            "enable_adaptive_verification": True,
        }
    )

    skewed_32 = []
    for i in range(32):
        if i % 2 == 0:
            skewed_32.append((HIGH_ACCEPT_PROMPTS[(i // 2) % len(HIGH_ACCEPT_PROMPTS)], 0.0, 256))
        else:
            skewed_32.append((LOW_ACCEPT_HIGH_ENTROPY_PROMPTS[(i // 2) % len(LOW_ACCEPT_HIGH_ENTROPY_PROMPTS)], 1.0, 256))

    asymmetric_len_16 = []
    for i in range(16):
        if i % 2 == 0:
            asymmetric_len_16.append((HIGH_ACCEPT_PROMPTS[(i // 2) % len(HIGH_ACCEPT_PROMPTS)], 0.0, 384))
        else:
            asymmetric_len_16.append((LOW_ACCEPT_HIGH_ENTROPY_PROMPTS[(i // 2) % len(LOW_ACCEPT_HIGH_ENTROPY_PROMPTS)], 0.9, 96))

    balanced_64 = [
        (HIGH_ACCEPT_PROMPTS[i % len(HIGH_ACCEPT_PROMPTS)] + f"\n# Variant {i}", 0.0, 256)
        for i in range(64)
    ]

    results: dict[str, Any] = {}
    for algo in ("disable", "simple", "complex"):
        port = _free_port()
        dp_port = _free_port()
        log_file = log_dir / f"dp2_serve_{algo}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpus
        env["PYTHONPATH"] = f"{VLLM_REPO}:{env.get('PYTHONPATH', '')}"
        env["VLLM_SPEC_FORCE_TOPK"] = "128"
        env["VLLM_SPEC_DP_SYNC_ALGORITHM"] = algo

        cmd = [
            f"{VENV_BIN}/vllm",
            "serve",
            MODEL_FP8,
            "--port",
            str(port),
            "--data-parallel-size",
            "2",
            "--data-parallel-rpc-port",
            str(dp_port),
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "64",
            "--gpu-memory-utilization",
            "0.86",
            "--speculative-config",
            spec_cfg,
        ]
        print(f"[P3.4] Starting DP=2 server ({algo}) on GPUs {gpus}, port {port}...", flush=True)
        with open(log_file, "w") as lf:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
        try:
            t_boot = time.perf_counter()
            _wait_server_ready(port, proc, timeout_s=420.0)
            boot_s = round(time.perf_counter() - t_boot, 2)
            print(f"[P3.4] DP=2 ({algo}) ready in {boot_s}s; warming up...", flush=True)

            asyncio.run(_bench_openai_workload(port, MODEL_FP8, balanced_64[:8], concurrency=8))

            algo_res: dict[str, Any] = {"boot_s": boot_s}
            algo_res["skewed_mixed_accept_c8"] = asyncio.run(
                _bench_openai_workload(port, MODEL_FP8, skewed_32[:16], concurrency=8)
            )
            algo_res["skewed_mixed_accept_c16"] = asyncio.run(
                _bench_openai_workload(port, MODEL_FP8, skewed_32, concurrency=16)
            )
            algo_res["skewed_mixed_accept_c32"] = asyncio.run(
                _bench_openai_workload(port, MODEL_FP8, skewed_32 * 2, concurrency=32)
            )
            algo_res["asymmetric_len_c8"] = asyncio.run(
                _bench_openai_workload(port, MODEL_FP8, asymmetric_len_16, concurrency=8)
            )
            for c, n_req in ((2, 8), (16, 32), (32, 64), (64, 64)):
                algo_res[f"balanced_greedy_c{c}"] = asyncio.run(
                    _bench_openai_workload(port, MODEL_FP8, balanced_64[:n_req], concurrency=c)
                )
            results[algo] = algo_res
            print(f"[P3.4] DP=2 ({algo}) results:\n{json.dumps(algo_res, indent=2)}", flush=True)
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            time.sleep(3.0)

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["all", "batch_invariant", "sync_guard", "state_ring_cache", "dp_sync"],
        default="all",
    )
    parser.add_argument("--gpu", default="1", help="Single GPU index (never 0)")
    parser.add_argument("--dp-gpus", default="1,2", help="Two GPU indices for DP=2 (never 0)")
    parser.add_argument(
        "--out",
        default="/workspace/hybridserve/phase2/results/p3/p3_e2e_summary.json",
    )
    args = parser.parse_args()
    assert "0" not in args.gpu.split(",") and "0" not in args.dp_gpus.split(","), (
        "STRICT SAFETY RULE: Never use GPU 0!"
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
        except Exception:
            existing = {}

    if args.mode in ("all", "batch_invariant"):
        existing["p3_1_batch_invariant"] = run_batch_invariant_bench(args.gpu)
        out_path.write_text(json.dumps(existing, indent=2))

    if args.mode in ("all", "sync_guard"):
        existing["p3_2_sync_guard"] = run_sync_guard_bench(args.gpu)
        out_path.write_text(json.dumps(existing, indent=2))

    if args.mode in ("all", "state_ring_cache"):
        existing["p3_3_state_ring_cache"] = run_state_ring_cache_bench(args.gpu)
        out_path.write_text(json.dumps(existing, indent=2))

    if args.mode in ("all", "dp_sync"):
        existing["p3_4_dp2_spec_budget_sync"] = run_dp_sync_bench(
            args.dp_gpus, out_path.parent / "logs"
        )
        out_path.write_text(json.dumps(existing, indent=2))

    print(f"Saved P3 benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
