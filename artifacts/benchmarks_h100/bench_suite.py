import argparse
import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.reader import Counter, Vector, get_metrics_snapshot

DIVERSE_PROMPTS = [
    # Math & Quantitative Reasoning (8)
    "Solve step by step: A train leaves Station A at 60 mph. Two hours later, an express train leaves Station A on a parallel track at 85 mph. How long after the express train departs will it overtake the first train, and at what distance from Station A?",
    "Find all integer solutions (x, y) to x^2 - y^2 = 2024, showing the complete prime factorization and case analysis.",
    "Derive the closed-form sum of S_n = sum_{k=1}^n k^2 * 2^k using generating functions or finite calculus, and verify for n=4.",
    "A box contains 7 red, 5 blue, and 4 green balls. Three balls are drawn without replacement. Compute the exact probability that all three have different colors vs all three having the same color.",
    "Prove by mathematical induction that 7^n - 1 is divisible by 6 for all positive integers n, then generalize to a^n - 1.",
    "Find the eigenvalues, eigenvectors, determinant, and matrix exponential e^(tA) of A = [[3, 1], [0, 2]].",
    "A factory runs 3 machines producing 30%, 45%, and 25% of total output, with defect rates 2%, 3%, and 5% respectively. Given a randomly chosen item is defective, compute the posterior probability it came from each machine.",
    "Compute the definite integral int_0^{pi/2} ln(sin(x)) dx step by step using symmetry properties.",
    # Systems, CUDA, Python & Algorithms Coding (8)
    "Write a complete, production-ready Python implementation of an LRU Cache with O(1) get and put using a doubly linked list and hash map, including type annotations, thread-safety considerations, and unit tests.",
    "Implement a Triton GPU kernel in Python for fused row-wise RMSNorm + residual addition in FP16/BF16 with FP32 accumulation, including grid launch wrapper and PyTorch reference verification.",
    "Write a C++20 lock-free single-producer single-consumer (SPSC) ring buffer with proper std::memory_order_acquire and std::memory_order_release semantics, cache-line padding, and benchmark harness.",
    "Implement Dijkstra shortest path with path reconstruction and early exit in Python using heapq, then extend it to A* search on a weighted 2D grid with obstacles.",
    "Write a Python asyncio rate-limited HTTP worker pool with exponential backoff, jitter, circuit breaker state machine, and structured metrics collection.",
    "Design and implement a B+ tree in-memory node split and range-scan algorithm in Python supporting insert(key, val) and range_query(lo, hi).",
    "Write a CUDA C++ warp-level online softmax reduction kernel using __shfl_xor_sync for head_dim=128, explaining register usage and numerical stability.",
    "Implement Tarjan strongly connected components (SCC) algorithm iteratively (without recursion stack limits) in Python and analyze its time and space complexity.",
    # Architecture, Distributed Systems & Analytical Reasoning (8)
    "Compare PagedAttention, RadixAttention, Linear Attention (Gated DeltaNet), and Sparse Attention Indexers (QSA/NSA) in modern LLM serving engines across memory bandwidth, KV footprint, prefix caching, and speculative verification.",
    "Analyze the trade-offs between Raft and Multi-Paxos under network partitions, leader lease expiration, read-index optimization, and joint consensus membership changes.",
    "Explain why speculative decoding speedups degrade as batch size increases on Hopper/Blackwell GPUs, and derive the throughput objective E[accepted_tokens] / (T_draft(B) + T_verify(M)) for adaptive variable-length verification.",
    "Design an end-to-end distributed feature store serving <5ms P99 online lookups at 200k QPS while maintaining point-in-time correctness for offline training joins.",
    "Walk through how Linux io_uring achieves zero-copy asynchronous I/O using submission/completion ring buffers, registered buffers, and kernel-side polling.",
    "Compare FP8 (E4M3/E5M2), MXFP8, and NVFP4 quantization formats on NVIDIA Hopper (SM90) and Blackwell (SM100/SM120) Tensor Cores, covering block scaling, dynamic range, and outlier mitigation.",
    "Diagnose a production PostgreSQL incident where tail latency spiked from 4ms to 800ms due to transaction ID wraparound autovacuum, buffer pool eviction, and lock convoying, and propose concrete remediations.",
    "Explain the memory hierarchy of NVIDIA H100 (registers, shared memory/L1, TMA, L2 cache, HBM3) and how warp group matrix multiply-accumulate (WGMMA) overlaps TMA loads with math.",
    # Structured SQL, Compilers & Bilingual Technical Analysis (8)
    "Write an advanced PostgreSQL analytical query with CTEs and window functions to compute 7-day rolling retention, cohort LTV, and week-over-week churn anomalies from events(user_id, event_time, event_type, revenue_cents).",
    "Design a JSON Schema and a recursive-descent parser in Python for boolean filter expressions supporting AND, OR, NOT, parentheses, and comparison operators (=, !=, <, <=, >, >=, IN).",
    "请详细推导混合专家模型（MoE）在 Tensor Parallelism、Expert Parallelism 与 Data Parallelism Attention 组合部署下的通信量模型，并给出 H100 NVLink 与 PCIe 场景下的最优切分策略。",
    "请用中文系统分析投机解码（Speculative Decoding）中树形验证、马尔可夫候选链（DFlash2/DSpark）与动态变长验证预算分配的核心数学原理及无损采样证明。",
    "Write a small SSA-based compiler optimization pass in Python that performs constant folding, copy propagation, and dead code elimination on a basic block IR.",
    "请编写一份面向高性能推理引擎的 GPU 显存碎片治理与 CUDA Graph 多桶捕获（Piecewise vs Full Varlen Graph）工程技术方案。",
    "Construct a complete OpenAPI 3.1 YAML specification and FastAPI Pydantic v2 implementation for an asynchronous batch job orchestration service with idempotency keys and cursor pagination.",
    "Compare Write-Ahead Logging (WAL) in ARIES recovery (steal/no-force, physiological logging, analysis/redo/undo passes) against Copy-on-Write shadow paging in LMDB.",
]

LONG_BASE_TEXT = (
    "Section {sec}: Distributed LLM Inference Systems Technical Reference.\n"
    "Modern transformer and hybrid state-space architectures combine sparse paged GQA "
    "attention with linear recurrent Gated DeltaNet (GDN) state updates and per-layer "
    "n-gram short convolution embeddings. During autoregressive decoding at batch size B, "
    "arithmetic intensity is bounded by weight and KV-cache HBM3 memory bandwidth, whereas "
    "parallel block speculative verification increases token rows M = B + sum_i k_i to raise "
    "Tensor Core utilization until crossing into the compute-bound regime. Online survival "
    "probability estimation and hardware-calibrated latency curves choose M* to maximize "
    "realized accepted tokens per millisecond across varying sequence lengths and expert loads.\n"
)


def build_long_prompts(tokenizer: AutoTokenizer, target_tokens: int, count: int) -> list[str]:
    chunks = []
    sec = 1
    while True:
        chunks.append(LONG_BASE_TEXT.format(sec=sec))
        sec += 1
        candidate = "".join(chunks)
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) >= target_tokens:
            base_ids = ids[: target_tokens - 48]
            base_body = tokenizer.decode(base_ids)
            break
    prompts = []
    for i in range(count):
        header = f"[SessionTrace-{i:04d}-Ctx{target_tokens}]\n"
        question = (
            f"\n\nBased on the technical reference above (trace {i}), derive the exact "
            "relationship between verification token budget M*, draft overhead, KV context "
            "length, and Tensor Core saturation, providing concrete numerical examples."
        )
        prompts.append(header + base_body + question)
    return prompts


def read_spec_metrics() -> dict[str, Any]:
    snap = get_metrics_snapshot()
    out: dict[str, Any] = {
        "num_drafts": 0,
        "num_draft_tokens": 0,
        "num_verified_tokens": 0,
        "num_accepted_tokens": 0,
        "accepted_per_pos": [],
        "drafted_per_pos": [],
    }
    for m in snap:
        if isinstance(m, Counter):
            if m.name == "vllm:spec_decode_num_drafts":
                out["num_drafts"] += m.value
            elif m.name == "vllm:spec_decode_num_draft_tokens":
                out["num_draft_tokens"] += m.value
            elif m.name == "vllm:spec_decode_num_verified_tokens":
                out["num_verified_tokens"] += m.value
            elif m.name == "vllm:spec_decode_num_accepted_tokens":
                out["num_accepted_tokens"] += m.value
        elif isinstance(m, Vector):
            if m.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
                if not out["accepted_per_pos"]:
                    out["accepted_per_pos"] = list(m.values)
                else:
                    out["accepted_per_pos"] = [
                        a + b for a, b in zip(out["accepted_per_pos"], m.values)
                    ]
            elif m.name == "vllm:spec_decode_num_draft_tokens_per_pos":
                if not out["drafted_per_pos"]:
                    out["drafted_per_pos"] = list(m.values)
                else:
                    out["drafted_per_pos"] = [
                        a + b for a, b in zip(out["drafted_per_pos"], m.values)
                    ]
    return out


def diff_spec_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    d_drafts = after["num_drafts"] - before["num_drafts"]
    d_draft_toks = after["num_draft_tokens"] - before["num_draft_tokens"]
    d_ver_toks = after["num_verified_tokens"] - before["num_verified_tokens"]
    d_acc_toks = after["num_accepted_tokens"] - before["num_accepted_tokens"]
    acc_pos = [
        b - a
        for a, b in zip(
            before["accepted_per_pos"] or [0] * len(after["accepted_per_pos"]),
            after["accepted_per_pos"],
        )
    ]
    drf_pos = [
        b - a
        for a, b in zip(
            before["drafted_per_pos"] or [0] * len(after["drafted_per_pos"]),
            after["drafted_per_pos"],
        )
    ]
    if d_drafts <= 0:
        return {"enabled": False}
    return {
        "enabled": True,
        "num_drafts": d_drafts,
        "num_draft_tokens": d_draft_toks,
        "num_verified_tokens": d_ver_toks,
        "mean_verified_tokens_per_step": round(d_ver_toks / d_drafts, 4),
        "num_accepted_tokens": d_acc_toks,
        "mean_acceptance_length": round(1.0 + d_acc_toks / d_drafts, 4),
        "mean_draft_tokens_per_step": round(d_draft_toks / d_drafts, 4),
        "acceptance_rate": round(d_acc_toks / max(d_draft_toks, 1), 4),
        "per_pos_acceptance": [
            round(a / max(d, 1), 4) for a, d in zip(acc_pos, drf_pos)
        ],
        "per_pos_drafted": drf_pos,
    }


async def run_one_request(
    engine: AsyncLLM, prompt: str, sp: SamplingParams, req_id: str
) -> dict[str, Any]:
    t0 = time.perf_counter()
    t_first = None
    final_text = ""
    num_out = 0
    num_prompt = 0
    async for out in engine.generate(prompt, sp, request_id=req_id):
        toks = out.outputs[0].token_ids
        if t_first is None and len(toks) > 0:
            t_first = time.perf_counter()
        if out.finished:
            final_text = out.outputs[0].text
            num_out = len(toks)
            num_prompt = len(out.prompt_token_ids or [])
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    e2e_s = t_end - t0
    ttft_ms = (t_first - t0) * 1000.0
    tpot_ms = ((t_end - t_first) * 1000.0) / max(num_out - 1, 1)
    ms_per_tok_e2e = (e2e_s * 1000.0) / max(num_out, 1)
    return {
        "e2e_s": e2e_s,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "ms_per_tok_e2e": ms_per_tok_e2e,
        "num_out": num_out,
        "num_prompt": num_prompt,
        "text": final_text,
    }


async def run_wave_benchmark(
    engine: AsyncLLM,
    prompts: list[str],
    concurrency: int,
    max_tokens: int,
    temperature: float,
    ignore_eos: bool = True,
    waves: int = 1,
) -> dict[str, Any]:
    sp = SamplingParams(
        temperature=temperature,
        top_p=0.95 if temperature > 0 else 1.0,
        max_tokens=max_tokens,
        ignore_eos=ignore_eos,
        seed=42 if temperature > 0 else None,
    )
    # Warmup wave
    warm_n = min(concurrency, len(prompts))
    warm_tasks = [
        run_one_request(
            engine,
            prompts[i % len(prompts)],
            SamplingParams(temperature=temperature, top_p=0.95 if temperature > 0 else 1.0, max_tokens=32, ignore_eos=True, seed=1),
            f"warm-{uuid.uuid4().hex}",
        )
        for i in range(warm_n)
    ]
    await asyncio.gather(*warm_tasks)

    m_before = read_spec_metrics()
    all_reqs: list[dict[str, Any]] = []
    total_wall = 0.0
    for w in range(waves):
        batch_prompts = [
            prompts[(w * concurrency + i) % len(prompts)] for i in range(concurrency)
        ]
        t_w0 = time.perf_counter()
        res = await asyncio.gather(
            *[
                run_one_request(engine, p, sp, f"bench-c{concurrency}-w{w}-{i}-{uuid.uuid4().hex}")
                for i, p in enumerate(batch_prompts)
            ]
        )
        total_wall += time.perf_counter() - t_w0
        all_reqs.extend(res)
    m_after = read_spec_metrics()

    total_out = sum(r["num_out"] for r in all_reqs)
    e2es = [r["e2e_s"] for r in all_reqs]
    ttfts = [r["ttft_ms"] for r in all_reqs]
    tpots = [r["tpot_ms"] for r in all_reqs]
    text_hashes = [hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16] for r in all_reqs]
    return {
        "concurrency": concurrency,
        "waves": waves,
        "num_requests": len(all_reqs),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "total_output_tokens": total_out,
        "wall_time_s": round(total_wall, 4),
        "output_tok_per_s": round(total_out / total_wall, 2),
        "per_req_tok_per_s": round((total_out / total_wall) / concurrency, 2),
        "mean_e2e_s": round(float(np.mean(e2es)), 4),
        "p50_e2e_s": round(float(np.percentile(e2es, 50)), 4),
        "p99_e2e_s": round(float(np.percentile(e2es, 99)), 4),
        "mean_ttft_ms": round(float(np.mean(ttfts)), 2),
        "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 2),
        "mean_tpot_ms": round(float(np.mean(tpots)), 3),
        "p50_tpot_ms": round(float(np.percentile(tpots, 50)), 3),
        "p99_tpot_ms": round(float(np.percentile(tpots, 99)), 3),
        "spec_metrics": diff_spec_metrics(m_before, m_after),
        "text_hashes": text_hashes[:8],
        "sample_output_0": all_reqs[0]["text"][:200],
    }


def extract_gsm8k_num(text: str) -> str | None:
    if "####" in text:
        tail = text.split("####")[-1].strip()
        m = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", tail)
        if m:
            return m.group(0).replace(",", "")
    # Fallback boxed or last number
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        m = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", boxed[-1])
        if m:
            return m.group(0).replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


async def run_gsm8k_eval(
    engine: AsyncLLM, tokenizer: AutoTokenizer, gsm8k_path: str, limit: int = 100, concurrency: int = 16
) -> dict[str, Any]:
    rows = []
    with open(gsm8k_path) as f:
        for idx, line in enumerate(f):
            if idx >= limit:
                break
            rows.append(json.loads(line))

    formatted_prompts = []
    gold_answers = []
    for row in rows:
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        gold_answers.append(gold)
        msgs = [
            {
                "role": "user",
                "content": (
                    "Solve the following math word problem concisely step by step. "
                    "End your response with '#### <number>'.\n\nQuestion: "
                    + row["question"]
                ),
            }
        ]
        formatted_prompts.append(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )

    sp = SamplingParams(temperature=0.0, max_tokens=512, ignore_eos=False)
    sem = asyncio.Semaphore(concurrency)

    async def bounded_req(i: int, p: str):
        async with sem:
            return i, await run_one_request(engine, p, sp, f"gsm8k-{i}-{uuid.uuid4().hex}")

    m_before = read_spec_metrics()
    t0 = time.perf_counter()
    indexed_res = await asyncio.gather(*[bounded_req(i, p) for i, p in enumerate(formatted_prompts)])
    wall_s = time.perf_counter() - t0
    m_after = read_spec_metrics()

    indexed_res.sort(key=lambda x: x[0])
    correct = 0
    total_out = 0
    tpots = []
    e2es = []
    preds = []
    for i, r in indexed_res:
        pred = extract_gsm8k_num(r["text"])
        gold = gold_answers[i]
        ok = False
        if pred is not None:
            try:
                ok = abs(float(pred) - float(gold)) < 1e-4
            except ValueError:
                ok = pred == gold
        if ok:
            correct += 1
        total_out += r["num_out"]
        tpots.append(r["tpot_ms"])
        e2es.append(r["e2e_s"])
        preds.append({"idx": i, "gold": gold, "pred": pred, "ok": ok, "hash": hashlib.sha256(r["text"].encode()).hexdigest()[:12]})

    return {
        "num_questions": len(rows),
        "concurrency": concurrency,
        "exact_match_accuracy": round(correct / len(rows), 4),
        "num_correct": correct,
        "wall_time_s": round(wall_s, 3),
        "total_output_tokens": total_out,
        "output_tok_per_s": round(total_out / wall_s, 2),
        "mean_e2e_s": round(float(np.mean(e2es)), 4),
        "mean_tpot_ms": round(float(np.mean(tpots)), 3),
        "spec_metrics": diff_spec_metrics(m_before, m_after),
        "predictions_head": preds[:15],
        "all_hashes": [p["hash"] for p in preds],
    }


async def main_async(args: argparse.Namespace) -> None:
    spec_cfg = json.loads(args.speculative_config) if args.speculative_config else None
    hf_overrides = json.loads(args.hf_overrides) if args.hf_overrides else {}
    t_init0 = time.perf_counter()
    engine_args = AsyncEngineArgs(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
        disable_log_stats=False,
        speculative_config=spec_cfg,
        hf_overrides=hf_overrides,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    startup_s = time.perf_counter() - t_init0
    print(f"[{args.tag}] Engine initialized in {startup_s:.2f}s", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    chat_diverse = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in DIVERSE_PROMPTS
    ]

    results: dict[str, Any] = {
        "tag": args.tag,
        "model": args.model,
        "tp": args.tp,
        "speculative_config": spec_cfg,
        "hf_overrides": hf_overrides,
        "startup_s": round(startup_s, 2),
        "greedy_concurrency_sweep": {},
        "stochastic_sweep": {},
        "long_context": {},
        "gsm8k": None,
    }

    concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    for c in concurrencies:
        waves = 4 if c == 1 else (2 if c == 4 else 1)
        r = await run_wave_benchmark(
            engine, chat_diverse, concurrency=c, max_tokens=args.max_tokens, temperature=0.0, ignore_eos=True, waves=waves
        )
        results["greedy_concurrency_sweep"][str(c)] = r
        acc_str = r["spec_metrics"].get("mean_acceptance_length", "N/A")
        adm_str = r["spec_metrics"].get("mean_verified_tokens_per_step", "N/A")
        print(
            f"[{args.tag}] greedy c={c:2d}: {r['output_tok_per_s']:7.2f} tok/s | "
            f"TPOT={r['mean_tpot_ms']:6.3f} ms | E2E={r['mean_e2e_s']:6.3f}s | "
            f"accept_len={acc_str} (drafts/step={adm_str})",
            flush=True,
        )

    if not args.skip_stochastic:
        for c in [1, 8, 16]:
            if c not in concurrencies:
                continue
            waves = 3 if c == 1 else 1
            r = await run_wave_benchmark(
                engine, chat_diverse, concurrency=c, max_tokens=args.max_tokens, temperature=0.6, ignore_eos=True, waves=waves
            )
            results["stochastic_sweep"][str(c)] = r
            acc_str = r["spec_metrics"].get("mean_acceptance_length", "N/A")
            print(
                f"[{args.tag}] temp=0.6 c={c:2d}: {r['output_tok_per_s']:7.2f} tok/s | "
                f"TPOT={r['mean_tpot_ms']:6.3f} ms | E2E={r['mean_e2e_s']:6.3f}s | accept_len={acc_str}",
                flush=True,
            )

    if not args.skip_long_context:
        for ctx_len in [4096, 16384]:
            if ctx_len >= args.max_model_len:
                continue
            raw_long = build_long_prompts(tokenizer, ctx_len, 8)
            chat_long = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for p in raw_long
            ]
            results["long_context"][str(ctx_len)] = {}
            for c in [1, 4, 8]:
                waves = 2 if c == 1 else 1
                r = await run_wave_benchmark(
                    engine, chat_long, concurrency=c, max_tokens=256, temperature=0.0, ignore_eos=True, waves=waves
                )
                results["long_context"][str(ctx_len)][str(c)] = r
                acc_str = r["spec_metrics"].get("mean_acceptance_length", "N/A")
                print(
                    f"[{args.tag}] ctx={ctx_len} c={c:2d}: {r['output_tok_per_s']:7.2f} tok/s | "
                    f"TTFT={r['mean_ttft_ms']:6.1f} ms | TPOT={r['mean_tpot_ms']:6.3f} ms | "
                    f"E2E={r['mean_e2e_s']:6.3f}s | accept_len={acc_str}",
                    flush=True,
                )

    if not args.skip_gsm8k:
        g = await run_gsm8k_eval(
            engine, tokenizer, args.gsm8k_path, limit=args.gsm8k_limit, concurrency=16
        )
        results["gsm8k"] = g
        print(
            f"[{args.tag}] GSM8K ({g['num_questions']}q, c=16): acc={g['exact_match_accuracy']*100:.1f}% | "
            f"{g['output_tok_per_s']:.2f} tok/s | E2E={g['mean_e2e_s']:.3f}s",
            flush=True,
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{args.tag}] Saved full results to {args.output}", flush=True)
    engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=20480)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--concurrencies", default="1,4,8,16,32")
    parser.add_argument("--speculative-config", default=None)
    parser.add_argument("--hf-overrides", default=None)
    parser.add_argument("--gsm8k-path", default="/workspace/hybridserve/datasets/gsm8k_test.jsonl")
    parser.add_argument("--gsm8k-limit", type=int, default=100)
    parser.add_argument("--skip-stochastic", action="store_true")
    parser.add_argument("--skip-long-context", action="store_true")
    parser.add_argument("--skip-gsm8k", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
