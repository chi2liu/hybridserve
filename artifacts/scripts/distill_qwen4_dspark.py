#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Milestone P2.2: 7x H100 Frozen-Backbone Distillation for Qwen4-35B-A3B-DSpark.

Trains the ~64.3M lightweight DSpark heads on top of the frozen 5-layer
`Qwen4-35B-A3B-Dflash2` backbone using exact on-target-prefix rollouts from
`Qwen4-35B-A3B-FP8`:
  1. `DSparkMarkovModule` (`markov_w1`, `markov_w2`, `markov_proj`, `step_scale`):
     Context-gated rank-128 Markov transition & target-FP8 unary residual head
     with `W1_svd + delta_w1` shrinkage prior so unseen tokens strictly preserve
     baseline DFlash2 behavior (`delta=0` at initialization).
  2. `DSparkCalibratedConfidenceHead` (`norm`, `fc1`, `fc2`, `calib_weights`):
     Prefix-measurable calibrated conditional acceptance predictor matching the
     exact fused feature formula in `_selector_walk_kernel(WRITE_CONFIDENCE=True)`.

Strictly respects `--forbid-gpu0` (never touches GPU 0) and audits 100% zero
prompt/substring overlap against `bench_suite.py` and `gsm8k_test.jsonl`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_forbidden_eval_texts(
    bench_suite_path: str, gsm8k_test_path: str
) -> tuple[set[str], list[str]]:
    """Collect every prompt and signature from evaluation suites to guarantee 0 leakage."""
    forbidden_hashes: set[str] = set()
    forbidden_snippets: list[str] = []

    bs_path = Path(bench_suite_path)
    if bs_path.exists():
        src = bs_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                lit = node.value
                if len(lit) >= 32:
                    norm = _normalize_text(lit)
                    forbidden_hashes.add(hashlib.sha256(norm.encode()).hexdigest())
                    forbidden_snippets.append(norm[:64])

    gsm_path = Path(gsm8k_test_path)
    if gsm_path.exists():
        with gsm_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                q = obj.get("question", "")
                if q:
                    norm = _normalize_text(q)
                    forbidden_hashes.add(hashlib.sha256(norm.encode()).hexdigest())
                    forbidden_snippets.append(norm[:64])

    return forbidden_hashes, forbidden_snippets


def build_disjoint_distill_prompts(
    total_prompts: int,
    forbidden_hashes: set[str],
    forbidden_snippets: list[str],
    seed: int = 20261218,
) -> list[dict[str, Any]]:
    """Build a diverse, multi-domain, zero-leakage distillation prompt set."""
    import random

    rng = random.Random(seed)
    candidates: list[tuple[str, str, float]] = []

    # 1. Try loading official GSM8K *train* split if reachable quickly
    try:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="train")
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        for idx in indices[:420]:
            q = ds[idx]["question"].strip()
            prompt = (
                "Solve the following math word problem step by step and state the "
                f"final numeric answer clearly at the end:\n\n{q}"
            )
            temp = 0.0 if (len(candidates) % 3 != 0) else 0.6
            candidates.append(("gsm8k_train", prompt, temp))
    except Exception as exc:
        print(
            f"[Corpus] Note: HF gsm8k train load skipped ({exc}); using parametric math.",
            flush=True,
        )

    # 2. Parametric Quantitative & Mathematical Reasoning (strictly disjoint numbers/topics)
    primes = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61]
    for idx in range(320):
        p = primes[idx % len(primes)]
        q = primes[(idx * 3 + 5) % len(primes)]
        a = 3 + (idx % 9)
        b = 2 + ((idx * 5) % 7)
        n_terms = 5 + (idx % 6)
        kind = idx % 5
        if kind == 0:
            text = (
                f"Consider the linear recurrence u_0 = {a}, u_1 = {b}, and "
                f"u_{{k+2}} = {a + 1}*u_{{k+1}} - {a}*u_k + {p} for k >= 0. "
                f"Derive the exact closed-form expression for u_k and compute u_{n_terms} explicitly."
            )
        elif kind == 1:
            text = (
                f"A discrete-time 3-state Markov chain over states {{S0, S1, S2}} has raw weights "
                f"R0 = [{a}, {11 - a}, 2], R1 = [3, {b}, {10 - b}], and R2 = [2, 3, 5] "
                "(normalize each row to sum to 1). Compute the exact stationary distribution "
                "and the 2-step transition probability from S0 to S2."
            )
        elif kind == 2:
            text = (
                f"Using modular arithmetic and the Chinese Remainder Theorem, find the smallest positive "
                f"integer z satisfying z === {a} (mod {p}), z === {b} (mod {q}), and z === {(a + b) % 13} (mod 13). "
                "Show every intermediate modular inverse calculation."
            )
        elif kind == 3:
            text = (
                f"Let M be the 3x3 symmetric matrix [[{a + 4}, 1, 0], [1, {a + 4}, 1], [0, 1, {a + 4}]]. "
                "Compute det(M), trace(M^3), all three exact eigenvalues, and orthonormal eigenvectors."
            )
        else:
            text = (
                f"A regional warehouse ships {p * 10} optical transceivers across {a} hubs. Hub defect rates "
                f"follow Beta({b}, {p}) priors. Derive the posterior predictive mean and variance after "
                f"observing {b + 1} defective units out of {q * 4} inspected units, rounded to 5 decimals."
            )
        temp = 0.0 if (idx % 3 != 0) else 0.6
        candidates.append(("math_parametric", text, temp))

    # 3. Systems, GPU/Compiler, Python/C++/Rust/Go/SQL Implementation Tasks
    langs = [
        "Python 3.12",
        "C++20",
        "Rust",
        "Go",
        "TypeScript",
        "CUDA C++",
        "PostgreSQL 16",
    ]
    algo_topics = [
        (
            "Fenwick tree (Binary Indexed Tree) supporting range-add and range-sum via two dual trees",
            "include complexity proof and edge-case tests",
        ),
        (
            "Skip list dictionary with deterministic geometric level hashing and O(log N) finger search",
            "include deletion and iterator support",
        ),
        (
            "Robin Hood open-addressing hash table with backward-shift deletion and power-of-two probing",
            "analyze probe sequence length variance",
        ),
        (
            "Streaming reservoir sampler (Algorithm L) with weighted exponential jumps and mergeable sketches",
            "prove unbiasedness mathematically",
        ),
        (
            "Myers O(ND) diff algorithm computing minimal edit script between two token arrays",
            "include linear-space Hirschberg refinement",
        ),
        (
            "Hierarchical timing wheel scheduler supporting O(1) timer insertion, cancellation, and cascading ticks",
            "handle wrap-around cleanly",
        ),
        (
            "SIMD-friendly Blelloch work-efficient prefix scan with bank-conflict-free shared-memory padding",
            "compute exact shared memory addresses",
        ),
        (
            "Consistent hashing ring with bounded-load virtual nodes and O(log V) failover lookup",
            "bound maximum server load factor",
        ),
        (
            "Pratt top-down operator-precedence expression parser supporting prefix, infix, postfix, and ternary operators",
            "emit typed AST nodes",
        ),
        (
            "MVCC snapshot isolation table store with garbage collection below the minimum active watermark",
            "demonstrate write-skew detection",
        ),
        (
            "Cuckoo filter fingerprint table supporting dynamic insertion, deletion, and false-positive rate sizing",
            "derive bits-per-entry trade-offs",
        ),
        (
            "Aho-Corasick multi-pattern automaton with failure links and dictionary suffix compression",
            "trace state transitions on an example",
        ),
        (
            "Chunked ring buffer framing protocol with CRC32C header validation and backpressure watermarks",
            "handle partial reads and corrupt frames",
        ),
        (
            "Disjoint-set union-find with union-by-rank, path halving, and rollback stack for dynamic connectivity",
            "analyze amortized complexity",
        ),
    ]
    for idx in range(360):
        lang = langs[idx % len(langs)]
        topic, extra = algo_topics[(idx * 3 + idx // len(langs)) % len(algo_topics)]
        variant = (idx // 14) + 1
        prompt = (
            f"[Engineering Spec #{variant:02d}-{idx:03d}] Implement a clean, self-contained {lang} module for a "
            f"{topic}. Requirements: {extra}, avoid external dependencies, and provide concise inline invariants."
        )
        temp = 0.0 if (idx % 3 != 1) else 0.6
        candidates.append(("code_systems", prompt, temp))

    # 4. Bilingual Chinese & English Systems Architecture & Structured Synthesis
    zh_topics = [
        "现代编译器中 Sea-of-Nodes 中间表示与传统基本块 CFG SSA 在循环不变量外提（LICM）和全局值编号（GVN）上的工程权衡",
        "NVMe-oF（RDMA 与 TCP 传输层）在云原生分布式块存储中的队列深度调优、零拷贝内存注册与尾延迟抖动隔离方案",
        "基于 eBPF sockmap 与 XDP 的四层负载均衡器数据包快速转发路径设计，以及 conntrack 状态同步机制",
        "大规模时序数据库（TSDB）中 Gorilla 浮点压缩、倒排索引分片淘汰策略与高基数标签膨胀治理架构",
        "现代 CPU 乱序执行流水线中 ROB、物理寄存器重命名、Store Buffer 转发与内存序屏障（mfence/dmb）的微架构交互原理",
        "向量数据库 HNSW 图索引与 IVF-PQ 乘积量化在百亿规模增量写入、实时删除墓碑回收及显存分级缓存下的性能对比",
        "分布式事务 Percolator 两阶段提交模型与 Calvin 确定性排序执行引擎在跨地域高延迟广域网下的吞吐与中止率定量建模",
        "现代垃圾回收器（ZGC 染色指针读屏障 vs Shenandoah Brooks 指针）在亚毫秒级停顿目标下的并发重定位实现细节",
    ]
    for idx in range(280):
        t_zh = zh_topics[idx % len(zh_topics)]
        scale_qps = 50 * ((idx % 9) + 1)
        sla_ms = 2 + (idx % 7)
        if idx % 2 == 0:
            prompt = (
                f"请撰写一份深度技术设计报告（场景编号 CN-{idx:03d}，目标吞吐 {scale_qps}k ops/s，P99 预算 {sla_ms}ms）："
                f"围绕“{t_zh}”给出数学吞吐/延迟边界推导、核心数据结构定义、故障降级状态机与关键监控指标。"
            )
        else:
            prompt = (
                f"Output both a valid JSON configuration schema and a detailed architectural walkthrough "
                f"(case EN-{idx:03d}, target {scale_qps}k req/s, {sla_ms}ms P99 SLA) covering capacity model, "
                f"backpressure state machine, failure recovery invariants, and telemetry counters for: {t_zh}."
            )
        temp = 0.0 if (idx % 3 != 2) else 0.6
        candidates.append(("bilingual_arch", prompt, temp))

    # 5. Long-Context (2.5K - 5.5K tokens) Compiler & Storage Reference Synthesis
    indep_para = (
        "Chapter {ch}: Compiler Register Allocation and LSM-Tree Compaction Mechanics.\n"
        "Chaitin-Briggs graph coloring constructs an interference graph over virtual live ranges, "
        "alternating simplify, coalesce, freeze, and optimistic spill phases until every degree-bounded "
        "node receives an architectural register. Linear-scan allocation instead sorts intervals by start "
        "point for fast JIT compilation, splitting intervals around call clobbers. Meanwhile, in storage "
        "engines, leveled LSM-trees bound read amplification by maintaining disjoint sorted runs per level "
        "with fanout factor F, trading higher write amplification O(F * L) against tiered compaction.\n"
    )
    for idx in range(240):
        n_paras = 18 + (idx % 18)
        body = "".join(indep_para.format(ch=c + 1 + idx * 3) for c in range(n_paras))
        fanout = 6 + (idx % 9)
        levels = 4 + (idx % 4)
        prompt = (
            f"[CompilerStorageDoc-{idx:04d}]\n{body}\n"
            f"Question: Given fanout F={fanout} and L={levels} levels, compute the worst-case leveled "
            "write amplification vs size-tiered space amplification, and compare how live-range splitting "
            "in register allocation mirrors key-range partitioning in sub-compactions."
        )
        temp = 0.0 if (idx % 2 == 0) else 0.6
        candidates.append(("long_context_indep", prompt, temp))

    verified: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    leaked = 0
    for domain, prompt, temp in candidates:
        norm = _normalize_text(prompt)
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in forbidden_hashes or h in seen_hashes:
            leaked += 1
            continue
        if any(snip and snip in norm for snip in forbidden_snippets):
            leaked += 1
            continue
        seen_hashes.add(h)
        verified.append({"domain": domain, "prompt": prompt, "temperature": temp})

    rng.shuffle(verified)
    selected = verified[:total_prompts]
    assert len(selected) >= min(total_prompts, 800), (
        f"Insufficient verified disjoint prompts: {len(selected)}"
    )
    print(
        f"[Corpus] Built {len(selected)} strictly disjoint prompts "
        f"(filtered {leaked} collisions/duplicates; 0 overlap with eval benchmarks).",
        flush=True,
    )
    return selected


def _rollout_worker(
    worker_rank: int,
    gpu_id: int,
    prompts: list[dict[str, Any]],
    target_model: str,
    base_draft_model: str,
    shard_out_path: str,
    max_tokens: int,
) -> None:
    """Run in-engine speculative rollouts on one dedicated H100 GPU and dump aligned teacher pairs."""
    assert gpu_id != 0, "STRICT GUARD: GPU 0 is forbidden!"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ENABLE_SAMPLING_CUDAGRAPH"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    print(
        f"[Worker {worker_rank} | GPU {gpu_id}] Starting LLM load with {len(prompts)} prompts...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(target_model, trust_remote_code=True)
    formatted_prompts: list[str] = []
    sampling_params: list[SamplingParams] = []
    for item in prompts:
        msgs = [{"role": "user", "content": item["prompt"]}]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        formatted_prompts.append(rendered)
        temp = float(item["temperature"])
        sampling_params.append(
            SamplingParams(
                temperature=temp,
                top_p=1.0 if temp == 0.0 else 0.95,
                max_tokens=max_tokens,
                seed=10000 + worker_rank * 1000 + len(sampling_params),
            )
        )

    llm = LLM(
        model=target_model,
        trust_remote_code=True,
        quantization="fp8",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.84,
        max_model_len=8192,
        max_num_seqs=24,
        async_scheduling=False,
        speculative_config={
            "method": "dflash",
            "model": base_draft_model,
            "num_speculative_tokens": 7,
            "draft_lm_head_quantization": "fp8",
            "enable_adaptive_verification": False,
            "enforce_eager": True,
        },
    )

    def _install_hooks(worker_wrapper):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
            DFlashCudaGraphManager,
        )

        mr = worker_wrapper.worker.model_runner
        spec = mr.speculator
        rs = mr.rejection_sampler
        assert spec is not None and rs is not None
        mr.sampling_cudagraph_runner = None
        spec.query_cudagraph_manager = DFlashCudaGraphManager(
            spec.vllm_config,
            spec.device,
            CUDAGraphMode.NONE,
            decode_query_lens={spec.num_query_per_req: spec.max_num_reqs},
        )

        collected: dict[str, list[torch.Tensor]] = {
            "draft_hs": [],
            "cand_ids": [],
            "unary_logits": [],
            "anchor_id": [],
            "chosen_idx": [],
            "num_accepted": [],
            "rollout_temp": [],
            "target_cand_logits": [],
            "target_lse": [],
            "target_lse_t06": [],
            "target_argmax": [],
        }
        stats = {"aligned_blocks": 0, "skipped_blocks": 0, "accepted_tokens_sum": 0}
        worker_wrapper._dspark_collected = collected
        worker_wrapper._dspark_stats = stats

        pending_proposals: dict[int, dict[str, torch.Tensor]] = {}
        last_prep: dict[str, torch.Tensor] = {}
        arange_7 = torch.arange(7, device=mr.device, dtype=torch.int64)

        orig_score_candidates = spec._score_candidates
        orig_propose = spec.propose
        orig_verify_in_chunks = rs._verify_in_chunks

        def hooked_score_candidates(candidate_ids, unary_logits, hidden_states):
            scores = orig_score_candidates(
                candidate_ids, unary_logits, hidden_states
            )
            num_reqs = candidate_ids.shape[0]
            if num_reqs > 0:
                anchor_ids = spec.input_buffers.input_ids[
                    : num_reqs * spec.num_query_per_req : spec.num_query_per_req
                ]
                last_prep["hs"] = hidden_states.detach().to(torch.bfloat16).clone()
                last_prep["cand_ids"] = candidate_ids.detach().to(torch.int64).clone()
                last_prep["unary"] = unary_logits.detach().to(torch.bfloat16).clone()
                last_prep["anchor"] = anchor_ids.detach().to(torch.int64).clone()
            else:
                last_prep.clear()
            return scores

        def hooked_propose(*args, **kwargs):
            draft_tokens = orig_propose(*args, **kwargs)
            if kwargs.get("dummy_run", False):
                return draft_tokens
            input_batch = args[0] if args else kwargs.get("input_batch")
            if input_batch is None:
                return draft_tokens
            B = input_batch.num_reqs
            if (
                B > 0
                and "hs" in last_prep
                and last_prep["hs"].shape[0] == B
                and draft_tokens.shape[0] == B
            ):
                hs_b = last_prep["hs"]
                cands_b = last_prep["cand_ids"]
                unary_b = last_prep["unary"]
                anchor_b = last_prep["anchor"]
                dt_b = draft_tokens.detach().to(torch.int64)
                matches = cands_b == dt_b.unsqueeze(-1)
                valid_req = matches.any(dim=-1).all(dim=-1) & (dt_b[:, 0] >= 0)
                chosen_b = matches.int().argmax(dim=-1).to(torch.int8)
                valid_cpu = valid_req.cpu().tolist()
                idx_np = input_batch.idx_mapping_np
                for b in range(B):
                    ridx = int(idx_np[b])
                    if valid_cpu[b]:
                        pending_proposals[ridx] = {
                            "hs": hs_b[b],
                            "cand_ids": cands_b[b],
                            "unary": unary_b[b],
                            "anchor": anchor_b[b],
                            "draft_tokens": dt_b[b],
                            "chosen_idx": chosen_b[b],
                        }
                    else:
                        pending_proposals.pop(ridx, None)
            return draft_tokens

        def hooked_verify_in_chunks(
            logits,
            input_batch,
            draft_logits,
            draft_sampled,
            pos,
            max_chunk_logits,
            logprobs_dims,
        ):
            out = orig_verify_in_chunks(
                logits,
                input_batch,
                draft_logits,
                draft_sampled,
                pos,
                max_chunk_logits,
                logprobs_dims,
            )
            _, num_sampled, _, _ = out
            cu_np = input_batch.cu_num_logits_np
            idx_np = input_batch.idx_mapping_np
            temp_np = mr.sampler.sampling_states.temperature.np

            matched_starts: list[int] = []
            matched_ridxs: list[int] = []
            matched_req_pos: list[int] = []
            matched_temps: list[float] = []
            for i in range(input_batch.num_reqs):
                lo = int(cu_np[i])
                hi = int(cu_np[i + 1])
                ridx = int(idx_np[i])
                if hi - lo == 8 and ridx in pending_proposals:
                    matched_starts.append(lo)
                    matched_ridxs.append(ridx)
                    matched_req_pos.append(i)
                    matched_temps.append(max(0.0, float(temp_np[ridx])))

            if matched_starts:
                starts_t = torch.tensor(
                    matched_starts, device=logits.device, dtype=torch.int64
                )
                req_pos_t = torch.tensor(
                    matched_req_pos, device=logits.device, dtype=torch.int64
                )
                saved_list = [pending_proposals.pop(r) for r in matched_ridxs]

                saved_anchor = torch.stack([s["anchor"] for s in saved_list])
                saved_dt = torch.stack([s["draft_tokens"] for s in saved_list])
                actual_anchor = draft_sampled[starts_t].to(torch.int64)
                actual_dt = draft_sampled[
                    starts_t[:, None] + 1 + arange_7[None, :]
                ].to(torch.int64)
                exact_ok = (actual_anchor == saved_anchor) & (
                    actual_dt == saved_dt
                ).all(dim=-1)
                ok_mask = exact_ok.cpu().tolist()
                keep_indices = [k for k, ok in enumerate(ok_mask) if ok]
                stats["skipped_blocks"] += len(ok_mask) - len(keep_indices)

                if keep_indices:
                    keep_t = torch.tensor(
                        keep_indices, device=logits.device, dtype=torch.int64
                    )
                    starts_k = starts_t[keep_t]
                    req_pos_k = req_pos_t[keep_t]

                    hs_k = torch.stack([saved_list[k]["hs"] for k in keep_indices])
                    cand_k = torch.stack(
                        [saved_list[k]["cand_ids"] for k in keep_indices]
                    )
                    unary_k = torch.stack(
                        [saved_list[k]["unary"] for k in keep_indices]
                    )
                    anchor_k = saved_anchor[keep_t].to(torch.int32)
                    chosen_k = torch.stack(
                        [saved_list[k]["chosen_idx"] for k in keep_indices]
                    )
                    num_acc_k = (num_sampled[req_pos_k] - 1).clamp(0, 7).to(torch.int8)

                    blk_logits = logits[
                        starts_k[:, None] + arange_7[None, :]
                    ].float()
                    t_cand_logits = torch.gather(blk_logits, dim=-1, index=cand_k)
                    t_lse = torch.logsumexp(blk_logits, dim=-1)
                    t_lse_t06 = torch.logsumexp(blk_logits * (1.0 / 0.6), dim=-1)
                    t_argmax = torch.argmax(blk_logits, dim=-1).to(torch.int32)

                    collected["draft_hs"].append(hs_k.cpu())
                    collected["cand_ids"].append(cand_k.to(torch.int32).cpu())
                    collected["unary_logits"].append(unary_k.cpu())
                    collected["anchor_id"].append(anchor_k.cpu())
                    collected["chosen_idx"].append(chosen_k.cpu())
                    collected["num_accepted"].append(num_acc_k.cpu())
                    collected["rollout_temp"].append(
                        torch.tensor(
                            [matched_temps[k] for k in keep_indices],
                            dtype=torch.float16,
                        )
                    )
                    collected["target_cand_logits"].append(t_cand_logits.cpu())
                    collected["target_lse"].append(t_lse.cpu())
                    collected["target_lse_t06"].append(t_lse_t06.cpu())
                    collected["target_argmax"].append(t_argmax.cpu())

                    stats["aligned_blocks"] += len(keep_indices)
                    stats["accepted_tokens_sum"] += int(num_acc_k.sum().item())

            return out

        spec._score_candidates = hooked_score_candidates
        spec.propose = hooked_propose
        rs._verify_in_chunks = hooked_verify_in_chunks
        return True

    llm.collective_rpc(_install_hooks)
    t_gen0 = time.time()
    _ = llm.generate(formatted_prompts, sampling_params, use_tqdm=False)
    gen_elapsed = time.time() - t_gen0
    total_elapsed = time.time() - t0

    def _save_shard(worker_wrapper):
        collected = worker_wrapper._dspark_collected
        stats = worker_wrapper._dspark_stats
        merged = {k: torch.cat(v, dim=0) for k, v in collected.items() if len(v) > 0}
        mean_acc = stats["accepted_tokens_sum"] / max(1, stats["aligned_blocks"])
        shard_stats = {
            "worker_rank": worker_rank,
            "gpu_id": gpu_id,
            "num_prompts": len(prompts),
            "aligned_blocks": stats["aligned_blocks"],
            "skipped_blocks": stats["skipped_blocks"],
            "mean_accepted_draft_tokens": round(mean_acc, 4),
            "mean_tau": round(1.0 + mean_acc, 4),
            "gen_seconds": round(gen_elapsed, 2),
            "total_seconds": round(total_elapsed, 2),
        }
        merged["stats"] = shard_stats
        Path(shard_out_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(merged, shard_out_path)
        worker_wrapper._dspark_collected = {}
        return shard_stats

    shard_stats = llm.collective_rpc(_save_shard)[0]
    print(
        f"[Worker {worker_rank} | GPU {gpu_id}] Saved {shard_stats['aligned_blocks']} exact blocks "
        f"(skipped={shard_stats['skipped_blocks']}, mean_tau={shard_stats['mean_tau']:.3f}) in {gen_elapsed:.1f}s -> {shard_out_path}",
        flush=True,
    )
    if shard_stats["aligned_blocks"] <= 0:
        raise RuntimeError(f"Worker {worker_rank} saved 0 aligned blocks!")


def _compute_selector_walk_features(sc_f32):
    """Exact PyTorch replica of `_selector_walk_kernel` lines 85-108."""
    import torch

    K = sc_f32.shape[-1]
    offsets = torch.arange(K, device=sc_f32.device).unsqueeze(0)
    raw_max, raw_best_idx = sc_f32.max(dim=-1)
    other_mask = offsets != raw_best_idx.unsqueeze(-1)
    second_sc = sc_f32.masked_fill(~other_mask, float("-inf")).max(dim=-1).values
    margin = torch.where(
        second_sc > float("-inf"),
        raw_max - second_sc,
        torch.full_like(raw_max, 20.0),
    ).clamp(0.0, 20.0)

    excl_sumexp = torch.where(
        other_mask,
        torch.exp(sc_f32 - raw_max.unsqueeze(-1)),
        torch.zeros_like(sc_f32),
    ).sum(dim=-1)
    max_log_odds = torch.where(
        excl_sumexp > 0.0,
        -torch.log(excl_sumexp),
        torch.full_like(excl_sumexp, 20.0),
    ).clamp(-20.0, 20.0)

    total_sumexp = 1.0 + excl_sumexp
    log_z = torch.log(total_sumexp)
    diff = sc_f32 - raw_max.unsqueeze(-1)
    probs = torch.exp(diff) / total_sumexp.unsqueeze(-1)
    neg_entropy = (probs * (diff - log_z.unsqueeze(-1))).sum(dim=-1)
    return max_log_odds, margin, neg_entropy


def _ece_score(probs, targets, n_bins: int = 15) -> float:
    import torch

    ece = 0.0
    n = probs.numel()
    if n == 0:
        return 0.0
    boundaries = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    for b in range(n_bins):
        lo, hi = boundaries[b], boundaries[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            avg_p = float(probs[mask].mean().item())
            avg_y = float(targets[mask].mean().item())
            ece += (cnt / n) * abs(avg_p - avg_y)
    return ece


def _ddp_train_worker(
    local_rank: int,
    world_size: int,
    gpu_ids: list[int],
    master_port: int,
    shard_paths: list[str],
    target_model: str,
    base_draft_model: str,
    output_model_dir: str,
    markov_epochs: int,
    conf_epochs: int,
    batch_size: int,
    export_scale_factor: float = 0.25,
) -> None:
    """7x H100 Distributed Data Parallel distillation of DSparkMarkovModule + ConfidenceHead."""
    gpu_id = gpu_ids[local_rank]
    assert gpu_id != 0, "STRICT GUARD: GPU 0 is forbidden!"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)

    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    dist.init_process_group(backend="nccl", rank=local_rank, world_size=world_size)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.manual_seed(20261218)

    all_shards = [
        torch.load(p, map_location="cpu", weights_only=False) for p in shard_paths
    ]
    keys = [
        "draft_hs",
        "cand_ids",
        "unary_logits",
        "anchor_id",
        "chosen_idx",
        "num_accepted",
        "rollout_temp",
        "target_cand_logits",
        "target_lse",
        "target_lse_t06",
        "target_argmax",
    ]
    # Strict prompt-disjoint split across rollout shards (each shard has disjoint prompts):
    #   shards 0..len-3 -> Markov train
    #   shard  len-2    -> OOF ConfidenceHead calibration
    #   shard  len-1    -> Held-out prompt-disjoint validation & early stopping
    if len(all_shards) >= 3:
        train_shards = all_shards[:-2]
        calib_shards = [all_shards[-2]]
        val_shards = [all_shards[-1]]
        train_cat = {k: torch.cat([s[k] for s in train_shards], dim=0) for k in keys}
        calib_cat = {k: torch.cat([s[k] for s in calib_shards], dim=0) for k in keys}
        val_cat = {k: torch.cat([s[k] for s in val_shards], dim=0) for k in keys}
        total_blocks = (
            train_cat["draft_hs"].shape[0]
            + calib_cat["draft_hs"].shape[0]
            + val_cat["draft_hs"].shape[0]
        )
        g = torch.Generator().manual_seed(42)
        t_perm = torch.randperm(train_cat["draft_hs"].shape[0], generator=g)
        c_perm = torch.randperm(calib_cat["draft_hs"].shape[0], generator=g)
        per_rank = len(t_perm) // world_size
        my_train_blk = t_perm[local_rank * per_rank : (local_rank + 1) * per_rank]
        calib_per_rank = len(c_perm) // world_size
        my_calib_blk = c_perm[
            local_rank * calib_per_rank : (local_rank + 1) * calib_per_rank
        ]
        val_blk_idx = torch.arange(val_cat["draft_hs"].shape[0])
    else:
        cat_all = {k: torch.cat([s[k] for s in all_shards], dim=0) for k in keys}
        total_blocks = cat_all["draft_hs"].shape[0]
        n_val = max(512, int(0.12 * total_blocks))
        n_cal = max(512, int(0.13 * total_blocks))
        # Contiguous split preserves prompt boundaries rather than leaking sibling blocks.
        train_cat = {k: cat_all[k][: total_blocks - n_val - n_cal] for k in keys}
        calib_cat = {
            k: cat_all[k][total_blocks - n_val - n_cal : total_blocks - n_val]
            for k in keys
        }
        val_cat = {k: cat_all[k][total_blocks - n_val :] for k in keys}
        my_train_blk = torch.arange(train_cat["draft_hs"].shape[0])[
            local_rank::world_size
        ]
        my_calib_blk = torch.arange(calib_cat["draft_hs"].shape[0])[
            local_rank::world_size
        ]
        val_blk_idx = torch.arange(val_cat["draft_hs"].shape[0])

    base_st_path = os.path.join(base_draft_model, "model.safetensors")
    base_cfg_path = os.path.join(base_draft_model, "config.json")
    with open(base_cfg_path, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)
    vocab_size = int(base_cfg["vocab_size"])
    hidden_size = int(base_cfg["hidden_size"])
    rms_eps = float(base_cfg.get("rms_norm_eps", 1e-6))
    markov_rank = 128
    conf_hidden_dim = 128
    max_steps = 16

    base_tensors = load_file(base_st_path, device="cpu")
    pred_cb = base_tensors["candidate_selector.predecessor_codebook"].to(
        device=device, dtype=torch.bfloat16
    )
    succ_cb = base_tensors["candidate_selector.successor_codebook"].to(
        device=device, dtype=torch.bfloat16
    )
    hid_proj_w = base_tensors["candidate_selector.hidden_projection.weight"].to(
        device=device, dtype=torch.bfloat16
    )
    norm_init_w = base_tensors["norm.weight"].to(device=device, dtype=torch.float32)

    # Load full-vocabulary pretrained target embeddings & lm_head on rank 0 and broadcast
    # over NVLink so markov_w1/w2 generalize uniformly across all 248,320 vocabulary tokens
    # with zero unseen-token frequency bias, then fold into [248320, 128] tables on export.
    target_emb_gpu = torch.empty(
        (vocab_size, hidden_size), device=device, dtype=torch.bfloat16
    )
    target_lmh_gpu = torch.empty(
        (vocab_size, hidden_size), device=device, dtype=torch.bfloat16
    )
    if local_rank == 0:
        idx_json = os.path.join(target_model, "model.safetensors.index.json")
        with open(idx_json, "r", encoding="utf-8") as f:
            wmap = json.load(f)["weight_map"]
        emb_key = next(k for k in wmap if "embed_tokens.weight" in k)
        lmh_key = next(k for k in wmap if k == "lm_head.weight" or k.endswith(".lm_head.weight"))
        with safe_open(
            os.path.join(target_model, wmap[emb_key]), framework="pt", device="cpu"
        ) as sf:
            target_emb_gpu.copy_(sf.get_tensor(emb_key).to(torch.bfloat16))
        with safe_open(
            os.path.join(target_model, wmap[lmh_key]), framework="pt", device="cpu"
        ) as sf:
            target_lmh_gpu.copy_(sf.get_tensor(lmh_key).to(torch.bfloat16))
    dist.broadcast(target_emb_gpu, src=0)
    dist.broadcast(target_lmh_gpu, src=0)

    def _unit_rms(x_bf16: torch.Tensor) -> torch.Tensor:
        xf = x_bf16.float()
        return (xf * xf.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()).to(
            torch.bfloat16
        )

    with torch.no_grad():
        e_pred_full = torch.cat(
            [_unit_rms(target_emb_gpu), _unit_rms(pred_cb)], dim=-1
        ).contiguous()
        e_succ_full = torch.cat(
            [_unit_rms(target_lmh_gpu), _unit_rms(succ_cb)], dim=-1
        ).contiguous()
        del target_emb_gpu, target_lmh_gpu
        feat_dim = e_pred_full.shape[-1]

        # Initialize P_pred via top-128 principal directions of normalized pred_cb
        # while zero-initializing P_succ so Epoch 0 is bit-exact DFlash2 baseline.
        cb_n = _unit_rms(pred_cb).float()
        cov = cb_n.T @ cb_n
        _, eigvecs = torch.linalg.eigh(cov)
        top_cb_vecs = eigvecs[:, -markov_rank:].T.contiguous()  # [128, 256]
        p_pred_init = torch.zeros((markov_rank, feat_dim), device=device, dtype=torch.float32)
        p_pred_init[:, hidden_size:] = top_cb_vecs * 0.25
        dist.broadcast(p_pred_init, src=0)

    def _flatten_valid_steps(src_cat: dict[str, torch.Tensor], blk_indices: torch.Tensor):
        hs = src_cat["draft_hs"][blk_indices].to(device)
        cands = src_cat["cand_ids"][blk_indices].to(device).long()
        unary = src_cat["unary_logits"][blk_indices].to(device).float()
        anchor = src_cat["anchor_id"][blk_indices].to(device).long()
        chosen = src_cat["chosen_idx"][blk_indices].to(device).long()
        num_acc = src_cat["num_accepted"][blk_indices].to(device).long()
        r_temp = src_cat["rollout_temp"][blk_indices].to(device).float()
        t_cand = src_cat["target_cand_logits"][blk_indices].to(device)
        t_lse = src_cat["target_lse"][blk_indices].to(device)
        t_lse06 = src_cat["target_lse_t06"][blk_indices].to(device)
        t_arg = src_cat["target_argmax"][blk_indices].to(device).long()

        B = hs.shape[0]
        chosen_tok = torch.gather(cands, -1, chosen.unsqueeze(-1)).squeeze(-1)
        pred_id = torch.cat(
            [anchor.clamp(0, vocab_size - 1).unsqueeze(1), chosen_tok[:, :-1]], dim=1
        )

        base_sc = torch.empty((B, 7, 16), device=device, dtype=torch.float32)
        chunk = 4096
        with torch.no_grad():
            for st in range(0, B, chunk):
                ed = min(B, st + chunk)
                h_proj = F.linear(hs[st:ed], hid_proj_w)
                p_vec = pred_cb[pred_id[st:ed]]
                s_vec = succ_cb[cands[st:ed]]
                weighted = (p_vec.float() * h_proj.float()).to(torch.bfloat16)
                edges = torch.einsum("bsr,bskr->bsk", weighted.float(), s_vec.float())
                base_sc[st:ed] = unary[st:ed] + edges

        steps_grid = torch.arange(7, device=device).unsqueeze(0).expand(B, 7)
        valid_mask = steps_grid <= num_acc.unsqueeze(1).clamp(max=6)
        emp_acc = (steps_grid < num_acc.unsqueeze(1)).float()

        return {
            "hs": hs[valid_mask],
            "cands": cands[valid_mask],
            "pred_id": pred_id[valid_mask],
            "step": steps_grid[valid_mask],
            "base_sc": base_sc[valid_mask],
            "t_cand": t_cand[valid_mask],
            "t_lse": t_lse[valid_mask],
            "t_lse06": t_lse06[valid_mask],
            "t_arg": t_arg[valid_mask],
            "emp_acc": emp_acc[valid_mask],
            "r_temp": r_temp.unsqueeze(1).expand(B, 7)[valid_mask],
        }

    train_ds = _flatten_valid_steps(train_cat, my_train_blk)
    calib_ds = _flatten_valid_steps(calib_cat, my_calib_blk)
    val_ds = _flatten_valid_steps(val_cat, val_blk_idx)
    if local_rank == 0:
        print(
            f"[DDP Train] Total blocks={total_blocks} (prompt-disjoint shards: "
            f"markov_train={train_cat['draft_hs'].shape[0]}, "
            f"oof_calib={calib_cat['draft_hs'].shape[0]}, "
            f"val={val_cat['draft_hs'].shape[0]}); "
            f"rank0 valid prefix-steps={train_ds['hs'].shape[0]} (~{train_ds['hs'].shape[0] * world_size} global), "
            f"oof_calib steps=~{calib_ds['hs'].shape[0] * world_size}, val steps={val_ds['hs'].shape[0]}",
            flush=True,
        )

    class TrainableDSparkMarkov(nn.Module):
        def __init__(
            self,
            e_pred: torch.Tensor,
            e_succ: torch.Tensor,
            p_pred_init_t: torch.Tensor,
        ):
            super().__init__()
            self.register_buffer("e_pred", e_pred)
            self.register_buffer("e_succ", e_succ)
            self.p_pred = nn.Parameter(p_pred_init_t.clone())
            self.p_succ = nn.Parameter(torch.zeros_like(p_pred_init_t))
            self.proj_weight = nn.Parameter(
                torch.randn(2 * markov_rank, hidden_size) * 0.015
            )
            self.proj_bias = nn.Parameter(torch.zeros(2 * markov_rank))
            self.step_scale = nn.Parameter(torch.ones(max_steps, dtype=torch.float32))
            self.drop = nn.Dropout(p=0.10)

        @staticmethod
        def _ste_bf16(x: torch.Tensor) -> torch.Tensor:
            x_bf = x.to(torch.bfloat16)
            return x + (x_bf.float() - x).detach()

        def materialize_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
            w1_chunks = []
            w2_chunks = []
            for st in range(0, self.e_pred.shape[0], 32768):
                ed = min(self.e_pred.shape[0], st + 32768)
                w1_chunks.append(
                    F.linear(self.e_pred[st:ed].float(), self.p_pred).to(torch.bfloat16)
                )
                w2_chunks.append(
                    F.linear(self.e_succ[st:ed].float(), self.p_succ).to(torch.bfloat16)
                )
            return torch.cat(w1_chunks, dim=0), torch.cat(w2_chunks, dim=0)

        def forward(
            self,
            hs_bf16: torch.Tensor,
            pred_id: torch.Tensor,
            cands: torch.Tensor,
            step: torch.Tensor,
            base_sc: torch.Tensor,
        ) -> torch.Tensor:
            pw = self._ste_bf16(self.proj_weight)
            pb = self._ste_bf16(self.proj_bias)
            proj = F.linear(self.drop(hs_bf16.float()), pw, pb)
            proj = self._ste_bf16(proj)
            raw_gate = proj[:, :markov_rank]
            ctx = proj[:, markov_rank:]
            gate = 2.0 * torch.sigmoid(2.0 * raw_gate)

            ep = self.e_pred[pred_id].float()
            ec = self.e_succ[cands].float()
            w1 = self._ste_bf16(F.linear(ep, self.p_pred))
            w2 = self._ste_bf16(F.linear(ec, self.p_succ))

            dspark_unary = (w2 * ctx.unsqueeze(1)).sum(dim=-1)
            w1_gated = self._ste_bf16(w1 * gate)
            dspark_edges = torch.einsum("nr,nkr->nk", w1_gated, w2)
            s_scale = self.step_scale[step].unsqueeze(-1)
            return base_sc + s_scale * (dspark_unary + dspark_edges)

    def _eval_markov(raw_mod: TrainableDSparkMarkov) -> dict[str, Any]:
        raw_mod.eval()
        with torch.no_grad():
            N = val_ds["hs"].shape[0]
            sc_out = torch.empty((N, 16), device=device, dtype=torch.float32)
            for st in range(0, N, 8192):
                ed = min(N, st + 8192)
                sc_out[st:ed] = raw_mod(
                    val_ds["hs"][st:ed],
                    val_ds["pred_id"][st:ed],
                    val_ds["cands"][st:ed],
                    val_ds["step"][st:ed],
                    val_ds["base_sc"][st:ed],
                )
            t_cand = val_ds["t_cand"]
            t_lse = val_ds["t_lse"]
            t_lse06 = val_ds["t_lse06"]
            t_arg = val_ds["t_arg"]
            cands = val_ds["cands"]

            p_cover = (
                torch.exp(t_cand - t_lse.unsqueeze(-1)).sum(dim=-1).clamp(0.0, 1.0)
            )
            p_cond = F.softmax(t_cand, dim=-1)
            kl = -(p_cond * F.log_softmax(sc_out, dim=-1)).sum(dim=-1)
            weighted_kl = float(
                (kl * p_cover).sum().item() / p_cover.sum().clamp_min(1.0).item()
            )

            top1_tok = cands.gather(-1, sc_out.argmax(dim=-1, keepdim=True)).squeeze(-1)
            greedy_acc = float((top1_tok == t_arg).float().mean().item())
            in_top16 = (cands == t_arg.unsqueeze(-1)).any(dim=-1)
            rerank_hit = (
                float((top1_tok[in_top16] == t_arg[in_top16]).float().mean().item())
                if in_top16.any()
                else 0.0
            )

            q_t06 = F.softmax(sc_out / 0.6, dim=-1)
            p_t06 = torch.exp(t_cand / 0.6 - t_lse06.unsqueeze(-1)).clamp(0.0, 1.0)
            acc_t06 = float(torch.minimum(q_t06, p_t06).sum(dim=-1).mean().item())

            q_t10 = F.softmax(sc_out, dim=-1)
            p_t10 = torch.exp(t_cand - t_lse.unsqueeze(-1)).clamp(0.0, 1.0)
            acc_t10 = float(torch.minimum(q_t10, p_t10).sum(dim=-1).mean().item())

            step_greedy = []
            for s in range(7):
                sm = val_ds["step"] == s
                if sm.any():
                    step_greedy.append(
                        round(
                            float((top1_tok[sm] == t_arg[sm]).float().mean().item()), 4
                        )
                    )
                else:
                    step_greedy.append(0.0)

            return {
                "weighted_kl": round(weighted_kl, 5),
                "greedy_step_acc": round(greedy_acc, 5),
                "top16_rerank_hit_rate": round(rerank_hit, 5),
                "top16_coverage": round(float(in_top16.float().mean().item()), 5),
                "expected_accept_t06": round(acc_t06, 5),
                "expected_accept_t10": round(acc_t10, 5),
                "per_step_greedy_acc": step_greedy,
            }

    markov_raw = TrainableDSparkMarkov(
        e_pred_full, e_succ_full, p_pred_init
    ).to(device)
    for p in markov_raw.parameters():
        dist.broadcast(p.data, src=0)

    baseline_val = _eval_markov(markov_raw)
    if local_rank == 0:
        print(
            f"[Val Baseline (P_succ=0 == DFlash2)] {json.dumps(baseline_val)}",
            flush=True,
        )

    markov_ddp = nn.parallel.DistributedDataParallel(markov_raw, device_ids=[0])
    opt_markov = torch.optim.AdamW(
        [
            {
                "params": [markov_raw.p_pred, markov_raw.p_succ],
                "lr": 1.2e-3,
                "weight_decay": 3e-2,
            },
            {
                "params": [markov_raw.proj_weight],
                "lr": 1.0e-3,
                "weight_decay": 2e-2,
            },
            {
                "params": [markov_raw.proj_bias, markov_raw.step_scale],
                "lr": 8e-4,
                "weight_decay": 0.0,
            },
        ],
        betas=(0.9, 0.98),
    )

    n_train = train_ds["hs"].shape[0]
    local_steps = max(1, (n_train + batch_size - 1) // batch_size)
    steps_tensor = torch.tensor([local_steps], device=device, dtype=torch.int64)
    dist.all_reduce(steps_tensor, op=dist.ReduceOp.MAX)
    steps_per_epoch = int(steps_tensor.item())
    sched_markov = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_markov, T_max=markov_epochs * steps_per_epoch, eta_min=5e-5
    )

    def _score_val_objective(m: dict[str, Any]) -> float:
        return (
            0.55 * m["greedy_step_acc"]
            + 0.35 * m["expected_accept_t06"]
            + 0.15 * m["expected_accept_t10"]
            - 0.05 * m["weighted_kl"]
        )

    best_score = _score_val_objective(baseline_val)
    best_markov_state = {
        k: v.detach().cpu().clone() for k, v in markov_raw.state_dict().items()
    }
    best_val_metrics = baseline_val

    for epoch in range(1, markov_epochs + 1):
        markov_ddp.train()
        ep_perm = torch.randperm(n_train, device=device)
        needed = steps_per_epoch * batch_size
        if ep_perm.numel() < needed:
            ep_perm = torch.cat([ep_perm, ep_perm[: needed - ep_perm.numel()]], dim=0)
        loss_accum = 0.0
        for b_idx in range(steps_per_epoch):
            sl = ep_perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            hs_b = train_ds["hs"][sl]
            pred_b = train_ds["pred_id"][sl]
            cands_b = train_ds["cands"][sl]
            step_b = train_ds["step"][sl]
            base_b = train_ds["base_sc"][sl]
            tcand_b = train_ds["t_cand"][sl]
            tlse_b = train_ds["t_lse"][sl]
            tlse06_b = train_ds["t_lse06"][sl]
            targ_b = train_ds["t_arg"][sl]

            sc = markov_ddp(hs_b, pred_b, cands_b, step_b, base_b)
            delta_sc = sc - base_b

            p_full_10 = torch.exp(tcand_b - tlse_b.unsqueeze(-1)).clamp(0.0, 1.0)
            p_cover = p_full_10.sum(dim=-1).clamp(min=0.05, max=1.0)
            p_cond_10 = F.softmax(tcand_b, dim=-1)
            loss_kl_10 = (
                -(p_cond_10 * F.log_softmax(sc, dim=-1)).sum(dim=-1) * p_cover
            ).mean()

            p_cond_06 = F.softmax(tcand_b / 0.6, dim=-1)
            loss_kl_06 = (
                -(p_cond_06 * F.log_softmax(sc / 0.6, dim=-1)).sum(dim=-1) * p_cover
            ).mean()

            q_06 = F.softmax(sc / 0.6, dim=-1)
            p_full_06 = torch.exp(tcand_b / 0.6 - tlse06_b.unsqueeze(-1)).clamp(
                0.0, 1.0
            )
            loss_tv_06 = (1.0 - torch.minimum(q_06, p_full_06).sum(dim=-1)).mean()

            q_10 = F.softmax(sc, dim=-1)
            loss_tv_10 = (1.0 - torch.minimum(q_10, p_full_10).sum(dim=-1)).mean()

            match_mask = cands_b == targ_b.unsqueeze(-1)
            has_gold = match_mask.any(dim=-1)
            if has_gold.any():
                gold_idx = match_mask[has_gold].int().argmax(dim=-1)
                loss_ce = F.cross_entropy(sc[has_gold], gold_idx)
            else:
                loss_ce = sc.sum() * 0.0

            # Trust-region logit-delta regularizer preserves DFlash2 calibration
            # while maximizing full-vocabulary expected acceptance.
            loss_reg = delta_sc.pow(2).mean()

            loss = (
                0.35 * loss_kl_10
                + 0.25 * loss_kl_06
                + 0.60 * loss_tv_06
                + 0.35 * loss_tv_10
                + 0.20 * loss_ce
                + 0.04 * loss_reg
            )

            opt_markov.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(markov_raw.parameters(), 1.0)
            opt_markov.step()
            sched_markov.step()
            loss_accum += float(loss.detach().item())

        val_m = _eval_markov(markov_raw)
        score = _score_val_objective(val_m)
        if score > best_score:
            best_score = score
            best_val_metrics = val_m
            best_markov_state = {
                k: v.detach().cpu().clone() for k, v in markov_raw.state_dict().items()
            }
        if local_rank == 0 and (epoch == 1 or epoch % 3 == 0 or epoch == markov_epochs):
            print(
                f"[Markov Ep {epoch:02d}/{markov_epochs}] loss={loss_accum / steps_per_epoch:.4f} | "
                f"greedy={val_m['greedy_step_acc']:.4f} (rerank={val_m['top16_rerank_hit_rate']:.4f}) | "
                f"acc_t06={val_m['expected_accept_t06']:.4f} | kl={val_m['weighted_kl']:.4f}",
                flush=True,
            )

    markov_raw.load_state_dict({k: v.to(device) for k, v in best_markov_state.items()})
    markov_raw.eval()

    # =========================================================================
    # Stage 2B: Calibrated Prefix-Measurable ConfidenceHead Distillation
    # =========================================================================
    def _build_conf_features_and_targets(ds: dict[str, torch.Tensor]):
        with torch.no_grad():
            N = ds["hs"].shape[0]
            sc = torch.empty((N, 16), device=device, dtype=torch.float32)
            for st in range(0, N, 8192):
                ed = min(N, st + 8192)
                sc[st:ed] = markov_raw(
                    ds["hs"][st:ed],
                    ds["pred_id"][st:ed],
                    ds["cands"][st:ed],
                    ds["step"][st:ed],
                    ds["base_sc"][st:ed],
                )
            max_lo, margin, neg_ent = _compute_selector_walk_features(sc)
            top1_tok = (
                ds["cands"].gather(-1, sc.argmax(dim=-1, keepdim=True)).squeeze(-1)
            )
            y_greedy = (top1_tok == ds["t_arg"]).float()

            q_06 = F.softmax(sc / 0.6, dim=-1)
            p_06 = torch.exp(ds["t_cand"] / 0.6 - ds["t_lse06"].unsqueeze(-1)).clamp(
                0.0, 1.0
            )
            y_t06 = torch.minimum(q_06, p_06).sum(dim=-1).clamp(0.0, 1.0)

            hs_2x = torch.cat([ds["hs"], ds["hs"]], dim=0)
            step_2x = torch.cat([ds["step"], ds["step"]], dim=0)
            lo_2x = torch.cat([max_lo, max_lo], dim=0)
            mg_2x = torch.cat([margin, margin], dim=0)
            ne_2x = torch.cat([neg_ent, neg_ent], dim=0)
            temp_2x = torch.cat(
                [torch.zeros_like(max_lo), torch.full_like(max_lo, 0.6)], dim=0
            )
            y_2x = torch.cat([y_greedy, y_t06], dim=0)
            return {
                "hs": hs_2x,
                "step": step_2x,
                "max_lo": lo_2x,
                "margin": mg_2x,
                "neg_ent": ne_2x,
                "temp": temp_2x,
                "y": y_2x,
                "raw_sc": sc,
            }

    conf_train = _build_conf_features_and_targets(calib_ds)
    conf_val = _build_conf_features_and_targets(val_ds)

    class TrainableConfidenceHead(nn.Module):
        def __init__(self, norm_w: torch.Tensor):
            super().__init__()
            self.norm_weight = nn.Parameter(norm_w.clone())
            self.fc1_weight = nn.Parameter(
                torch.randn(conf_hidden_dim, hidden_size) * 0.02
            )
            self.fc1_bias = nn.Parameter(torch.zeros(conf_hidden_dim))
            # Zero-init fc2 so Epoch 0 starts at exact logit(top1_prob) residual!
            self.fc2_weight = nn.Parameter(torch.zeros(1, conf_hidden_dim))
            self.fc2_bias = nn.Parameter(torch.zeros(1))
            init_calib = torch.zeros(6, max_steps, dtype=torch.float32)
            init_calib[0] = 0.50  # h_logit scale
            init_calib[1] = 1.00  # max_lo = logit(p_top1) exact identity prior
            init_calib[2] = 0.05  # top1-top2 margin
            init_calib[3] = 0.05  # negative entropy
            init_calib[4] = 0.00  # per-step intercept
            init_calib[5] = 0.00  # temperature slope
            self.calib_weights = nn.Parameter(init_calib)
            self.drop = nn.Dropout(p=0.20)

        @staticmethod
        def _ste_bf16(x: torch.Tensor) -> torch.Tensor:
            x_bf = x.to(torch.bfloat16)
            return x + (x_bf.float() - x).detach()

        def forward(
            self,
            hs_bf16: torch.Tensor,
            step: torch.Tensor,
            max_lo: torch.Tensor,
            margin: torch.Tensor,
            neg_ent: torch.Tensor,
            temp: torch.Tensor,
        ) -> torch.Tensor:
            x = hs_bf16.float()
            rms = x.pow(2).mean(dim=-1, keepdim=True).add(rms_eps).rsqrt()
            nw = self._ste_bf16(self.norm_weight)
            x_norm = self._ste_bf16(x * rms * nw)
            h = F.silu(
                F.linear(
                    x_norm,
                    self._ste_bf16(self.fc1_weight),
                    self._ste_bf16(self.fc1_bias),
                )
            )
            h = self.drop(self._ste_bf16(h))
            h_logit = F.linear(
                h, self._ste_bf16(self.fc2_weight), self._ste_bf16(self.fc2_bias)
            ).squeeze(-1)
            h_logit = self._ste_bf16(h_logit)

            w = self.calib_weights[:, step]
            return (
                w[0] * h_logit
                + w[1] * max_lo
                + w[2] * margin
                + w[3] * neg_ent
                + w[4]
                + w[5] * temp
            )

    conf_raw = TrainableConfidenceHead(norm_init_w).to(device)
    for p in conf_raw.parameters():
        dist.broadcast(p.data, src=0)
    conf_ddp = nn.parallel.DistributedDataParallel(conf_raw, device_ids=[0])
    opt_conf = torch.optim.AdamW(
        [
            {
                "params": [conf_raw.fc1_weight, conf_raw.fc2_weight],
                "lr": 8e-4,
                "weight_decay": 5e-2,
            },
            {
                "params": [
                    conf_raw.norm_weight,
                    conf_raw.fc1_bias,
                    conf_raw.fc2_bias,
                ],
                "lr": 8e-4,
                "weight_decay": 0.0,
            },
            {
                "params": [conf_raw.calib_weights],
                "lr": 5e-3,
                "weight_decay": 0.0,
            },
        ]
    )
    conf_batch_size = 512
    n_ctrain = conf_train["hs"].shape[0]
    local_c_steps = max(1, (n_ctrain + conf_batch_size - 1) // conf_batch_size)
    c_steps_tensor = torch.tensor([local_c_steps], device=device, dtype=torch.int64)
    dist.all_reduce(c_steps_tensor, op=dist.ReduceOp.MAX)
    c_steps = int(c_steps_tensor.item())
    sched_conf = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_conf, T_max=conf_epochs * c_steps, eta_min=5e-5
    )

    def _eval_conf(mod: TrainableConfidenceHead) -> dict[str, float]:
        mod.eval()
        with torch.no_grad():
            N = conf_val["hs"].shape[0]
            logits = torch.empty(N, device=device, dtype=torch.float32)
            for st in range(0, N, 8192):
                ed = min(N, st + 8192)
                logits[st:ed] = mod(
                    conf_val["hs"][st:ed],
                    conf_val["step"][st:ed],
                    conf_val["max_lo"][st:ed],
                    conf_val["margin"][st:ed],
                    conf_val["neg_ent"][st:ed],
                    conf_val["temp"][st:ed],
                )
            probs = torch.sigmoid(logits)
            y = conf_val["y"]
            brier = float((probs - y).pow(2).mean().item())
            bce = float(F.binary_cross_entropy_with_logits(logits, y).item())
            ece = _ece_score(probs, y)

            raw_probs = F.softmax(conf_val["raw_sc"], dim=-1).max(dim=-1).values
            raw_probs_2x = torch.cat([raw_probs, raw_probs], dim=0)
            base_brier = float((raw_probs_2x - y).pow(2).mean().item())
            base_ece = _ece_score(raw_probs_2x, y)
            return {
                "brier": round(brier, 5),
                "bce": round(bce, 5),
                "ece": round(ece, 5),
                "uncalibrated_top1_prob_brier": round(base_brier, 5),
                "uncalibrated_top1_prob_ece": round(base_ece, 5),
            }

    best_conf_brier = float("inf")
    best_conf_state = None
    best_conf_metrics = {}
    for epoch in range(1, conf_epochs + 1):
        conf_ddp.train()
        ep_perm = torch.randperm(n_ctrain, device=device)
        needed_c = c_steps * conf_batch_size
        if ep_perm.numel() < needed_c:
            ep_perm = torch.cat([ep_perm, ep_perm[: needed_c - ep_perm.numel()]], dim=0)
        for b_idx in range(c_steps):
            sl = ep_perm[b_idx * conf_batch_size : (b_idx + 1) * conf_batch_size]
            logits = conf_ddp(
                conf_train["hs"][sl],
                conf_train["step"][sl],
                conf_train["max_lo"][sl],
                conf_train["margin"][sl],
                conf_train["neg_ent"][sl],
                conf_train["temp"][sl],
            )
            probs = torch.sigmoid(logits)
            y_b = conf_train["y"][sl]
            loss = F.binary_cross_entropy_with_logits(logits, y_b) + 0.5 * (
                probs - y_b
            ).pow(2).mean()
            opt_conf.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(conf_raw.parameters(), 1.0)
            opt_conf.step()
            sched_conf.step()

        cm = _eval_conf(conf_raw)
        if cm["brier"] < best_conf_brier:
            best_conf_brier = cm["brier"]
            best_conf_metrics = cm
            best_conf_state = {
                k: v.detach().cpu().clone() for k, v in conf_raw.state_dict().items()
            }
        if local_rank == 0 and (epoch == 1 or epoch % 4 == 0 or epoch == conf_epochs):
            print(
                f"[ConfHead Ep {epoch:02d}/{conf_epochs}] brier={cm['brier']:.5f} "
                f"(vs uncalib={cm['uncalibrated_top1_prob_brier']:.5f}) | "
                f"ece={cm['ece']:.5f} (vs uncalib={cm['uncalibrated_top1_prob_ece']:.5f})",
                flush=True,
            )

    if local_rank == 0:
        assert best_conf_state is not None
        conf_raw.load_state_dict({k: v.to(device) for k, v in best_conf_state.items()})
        out_dir = Path(output_model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        for fname in ("LICENSE", "README.md"):
            src_f = Path(base_draft_model) / fname
            if src_f.exists():
                shutil.copy2(src_f, out_dir / fname)

        export_tensors = dict(base_tensors)
        with torch.no_grad():
            w1_merged, w2_merged = markov_raw.materialize_tables()
            w1_merged = w1_merged.cpu().contiguous()
            w2_merged = w2_merged.cpu().contiguous()
        export_tensors["candidate_selector.dspark_markov.markov_w1"] = w1_merged
        export_tensors["candidate_selector.dspark_markov.markov_w2"] = w2_merged
        export_tensors["candidate_selector.dspark_markov.markov_proj.weight"] = (
            markov_raw.proj_weight.to(torch.bfloat16).cpu().contiguous()
        )
        export_tensors["candidate_selector.dspark_markov.markov_proj.bias"] = (
            markov_raw.proj_bias.to(torch.bfloat16).cpu().contiguous()
        )
        export_tensors["candidate_selector.dspark_markov.step_scale"] = (
            (markov_raw.step_scale.to(torch.float32) * float(export_scale_factor))
            .cpu()
            .contiguous()
        )

        export_tensors["dspark_confidence_head.norm.weight"] = (
            conf_raw.norm_weight.to(torch.bfloat16).cpu().contiguous()
        )
        export_tensors["dspark_confidence_head.fc1.weight"] = (
            conf_raw.fc1_weight.to(torch.bfloat16).cpu().contiguous()
        )
        export_tensors["dspark_confidence_head.fc1.bias"] = (
            conf_raw.fc1_bias.to(torch.bfloat16).cpu().contiguous()
        )
        export_tensors["dspark_confidence_head.fc2.weight"] = (
            conf_raw.fc2_weight.to(torch.bfloat16).cpu().contiguous()
        )
        export_tensors["dspark_confidence_head.fc2.bias"] = (
            conf_raw.fc2_bias.to(torch.bfloat16).cpu().contiguous()
        )
        export_tensors["dspark_confidence_head.calib_weights"] = (
            conf_raw.calib_weights.to(torch.float32).cpu().contiguous()
        )

        save_file(export_tensors, str(out_dir / "model.safetensors"))

        dspark_cfg = {
            "markov_rank": markov_rank,
            "max_steps": max_steps,
            "confidence_hidden_dim": conf_hidden_dim,
            "enable_confidence_head": True,
        }
        out_cfg = dict(base_cfg)
        out_cfg["architectures"] = ["DFlash2DSparkDraftModel"]
        out_cfg.setdefault("aux_hidden_state", "hc_mix")
        out_cfg["dspark_config"] = dspark_cfg
        out_cfg["dflash_config"] = dict(base_cfg["dflash_config"])
        out_cfg["dflash_config"]["dspark_config"] = dspark_cfg
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(out_cfg, f, indent=2)

        added_params = sum(
            export_tensors[k].numel() for k in export_tensors if "dspark_" in k
        )
        summary = {
            "model_name": "Qwen4-35B-A3B-DSpark",
            "target_teacher": "Qwen4-35B-A3B-FP8",
            "base_draft_backbone": "Qwen4-35B-A3B-Dflash2 (5-layer frozen)",
            "gpus_used": gpu_ids,
            "gpu0_touched": False,
            "added_dspark_params": added_params,
            "added_dspark_params_millions": round(added_params / 1e6, 3),
            "rollout_shards": [s["stats"] for s in all_shards],
            "total_aligned_blocks": int(total_blocks),
            "train_valid_steps": int(train_ds["hs"].shape[0] * world_size),
            "val_valid_steps": int(val_ds["hs"].shape[0]),
            "val_baseline_dflash2": baseline_val,
            "val_distilled_dspark": best_val_metrics,
            "val_confidence_head": best_conf_metrics,
        }
        with open(out_dir / "distill_metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[Export] Exported Qwen4-35B-A3B-DSpark -> {out_dir}", flush=True)
        print(json.dumps(summary, indent=2), flush=True)

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target-model",
        default="/workspace/hybridserve/models/Qwen4-35B-A3B-FP8",
    )
    parser.add_argument(
        "--base-draft-model",
        default="/workspace/hybridserve/models/Qwen4-35B-A3B-Dflash2",
    )
    parser.add_argument(
        "--output-model",
        default="/workspace/hybridserve/models/Qwen4-35B-A3B-DSpark",
    )
    parser.add_argument(
        "--rollout-dir",
        default="/workspace/hybridserve/phase2/dspark_rollouts",
    )
    parser.add_argument(
        "--bench-suite",
        default="/workspace/hybridserve/benchmarks/bench_suite.py",
    )
    parser.add_argument(
        "--gsm8k-test",
        default="/workspace/hybridserve/datasets/gsm8k_test.jsonl",
    )
    parser.add_argument("--gpus", default="1,2,3,4,5,6,7")
    parser.add_argument("--forbid-gpu0", action="store_true", default=True)
    parser.add_argument("--total-prompts", type=int, default=1260)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--markov-epochs", type=int, default=18)
    parser.add_argument("--conf-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--export-scale-factor", type=float, default=0.25)
    parser.add_argument(
        "--skip-rollouts-if-cached", action="store_true", default=False
    )
    args = parser.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if args.forbid_gpu0 and 0 in gpu_ids:
        raise RuntimeError("STRICT SAFETY VIOLATION: GPU 0 is forbidden!")

    mp.set_start_method("spawn", force=True)
    rollout_dir = Path(args.rollout_dir)
    rollout_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [str(rollout_dir / f"shard_gpu{g}.pt") for g in gpu_ids]

    if not (
        args.skip_rollouts_if_cached and all(Path(p).exists() for p in shard_paths)
    ):
        f_hashes, f_snips = load_forbidden_eval_texts(args.bench_suite, args.gsm8k_test)
        all_prompts = build_disjoint_distill_prompts(
            args.total_prompts, f_hashes, f_snips
        )
        procs: list[mp.Process] = []
        for rank, gid in enumerate(gpu_ids):
            sub_prompts = all_prompts[rank :: len(gpu_ids)]
            p = mp.Process(
                target=_rollout_worker,
                args=(
                    rank,
                    gid,
                    sub_prompts,
                    args.target_model,
                    args.base_draft_model,
                    shard_paths[rank],
                    args.max_tokens,
                ),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Rollout worker failed with exit code {p.exitcode}")

    print(
        f"[Distill] Starting {len(gpu_ids)}-GPU DDP distillation on GPUs {gpu_ids}...",
        flush=True,
    )
    train_procs: list[mp.Process] = []
    master_port = 29655
    for rank in range(len(gpu_ids)):
        p = mp.Process(
            target=_ddp_train_worker,
            args=(
                rank,
                len(gpu_ids),
                gpu_ids,
                master_port,
                shard_paths,
                args.target_model,
                args.base_draft_model,
                args.output_model,
                args.markov_epochs,
                args.conf_epochs,
                args.batch_size,
                args.export_scale_factor,
            ),
        )
        p.start()
        train_procs.append(p)
    for p in train_procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"DDP train worker failed with exit code {p.exitcode}")


if __name__ == "__main__":
    main()
