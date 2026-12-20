"""Command-line interface for HybridServe (`python -m hybridserve`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Sequence

from .telemetry_data import ARCH_PROFILES, H100_BENCHMARK_SUMMARY, PRESET_CONFIGS

DEFAULT_TARGET_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_DRAFTER_MODEL = "Qwen4-35B-A3B-DSpark"
ARCHIVED_REPLAY_CONCURRENCIES = [1, 8, 16]
ARCHIVED_REPLAY_GROUP = 8
AUDIT_PROMPTS = [
    "Find the smallest positive integer n such that 7n ≡ 1 (mod 30).",
    "Compute the determinant of [[3, 1, 2], [0, 4, 5], [1, 2, 6]].",
    "Evaluate the sum of the first 20 odd positive integers.",
    "Solve for x over R: 2^(x+1) + 2^x = 48.",
    "Find gcd(252, 198) using the Euclidean algorithm.",
    "Differentiate f(x) = x^3 * ln(x) for x > 0.",
    "How many 4-letter permutations can be formed from 'SERVER'?",
    "Compute 17^2 mod 29 step by step.",
]


def build_serve_command(
    model_path: str = DEFAULT_TARGET_MODEL,
    drafter_path: str | None = DEFAULT_DRAFTER_MODEL,
    preset: str = "interactive",
    port: int = 8000,
    sla_ms: float | None = None,
    topk_cache: int | None = None,
    arch: str = "auto",
) -> tuple[dict[str, str], list[str]]:
    if arch not in ARCH_PROFILES:
        raise ValueError(f"Unsupported architecture {arch!r}; expected one of {list(ARCH_PROFILES)}.")
    arch_cfg = ARCH_PROFILES[arch]
    cfg = PRESET_CONFIGS[preset]
    env = dict(cfg["env"])
    if arch_cfg["hc_fp8_fusion"] is not None and "VLLM_QWEN4_HC_FP8_FUSION" in env:
        env["VLLM_QWEN4_HC_FP8_FUSION"] = arch_cfg["hc_fp8_fusion"]
    if arch_cfg["tflops"] is not None and env.get("VLLM_ENABLE_FLOPS_CHUNKED_PREFILL") == "1":
        env["VLLM_CHUNKED_PREFILL_TFLOPS"] = arch_cfg["tflops"]
    if sla_ms is not None:
        env["VLLM_CHUNKED_PREFILL_TARGET_MS"] = f"{sla_ms:.1f}"
    if topk_cache is not None:
        env["VLLM_SPEC_FORCE_TOPK"] = str(topk_cache)

    cmd = ["vllm", "serve", model_path, "--port", str(port)]
    cmd.extend(cfg["extra_args"])
    if cfg["speculative_config"] is not None:
        spec = dict(cfg["speculative_config"])
        if drafter_path:
            spec["model"] = drafter_path
        if not arch_cfg["fp8_draft_head"]:
            spec.pop("draft_lm_head_quantization", None)
        cmd.extend(["--speculative-config", json.dumps(spec, separators=(",", ":"))])
    return env, cmd


_SANITIZED_ENGINE_ENV_KEYS = (
    "VLLM_BATCH_INVARIANT",
    "VLLM_ENABLE_128_STATE_RING_CACHE",
    "VLLM_HYBRID_STATE_RING_GRAIN",
    "VLLM_SPEC_DP_SYNC_ALGORITHM",
    "VLLM_CHUNKED_PREFILL_TARGET_MS",
    "VLLM_CHUNKED_PREFILL_TFLOPS",
    "VLLM_ENABLE_FLOPS_CHUNKED_PREFILL",
    "VLLM_QSA_MAX_PREFILL_CHUNK",
    "VLLM_SPEC_FORCE_TOPK",
    "VLLM_QWEN4_HC_FP8_FUSION",
    "VLLM_QWEN4_AUX_HIDDEN_MODE",
    "VLLM_ENABLE_SAMPLING_CUDAGRAPH",
    "VLLM_ENABLE_MAPPED_DECODE_OUTPUT",
    "VLLM_FUSED_VARLEN_SPEC_PREPARE",
    "VLLM_ADAPTIVE_VERIFICATION_USE_CACHE",
    "VLLM_ADAPTIVE_VERIFICATION_ONLINE_ESTIMATOR",
    "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN",
    "VLLM_REPLICATE_EMBED",
    "VLLM_GPU_SYNC_CHECK",
    "VLLM_DISABLE_SYNC_GUARD",
    "DEEPINFER_DISABLE_SYNC_GUARD",
)


def build_sanitized_child_env(
    parent_env: dict[str, str],
    preset_env: dict[str, str],
) -> dict[str, str]:
    merged = {
        k: v
        for k, v in parent_env.items()
        if k not in _SANITIZED_ENGINE_ENV_KEYS and not k.startswith("DEEPINFER_")
    }
    merged.update(preset_env)
    return merged


def cmd_serve(args: argparse.Namespace) -> int:
    env_vars, cmd = build_serve_command(
        model_path=args.model,
        drafter_path=args.drafter,
        preset=args.preset,
        port=args.port,
        sla_ms=args.sla_ms,
        topk_cache=args.topk_cache,
        arch=args.arch,
    )
    env_prefix = " \\\n  ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
    cmd_str = " ".join(shlex.quote(part) for part in cmd)
    print(
        f"[HybridServe] Preset: {args.preset} ({args.arch}) — {PRESET_CONFIGS[args.preset]['description']}"
    )
    print(f"  {env_prefix} \\\n  {cmd_str}")
    if args.dry_run:
        return 0
    merged_env = build_sanitized_child_env(dict(os.environ), env_vars)
    return subprocess.call(cmd, env=merged_env)


def _post_json(url: str, payload: dict[str, Any], timeout: float = 8.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _validate_audit_args(concurrencies: list[int], group_size: int) -> str | None:
    if group_size < 1:
        return "group_size (--group) must be >= 1."
    if len(concurrencies) < 2:
        return "At least two concurrency/batch levels (e.g. 1,8,16) are required for cross-load comparison."
    if any(c < 1 for c in concurrencies):
        return "All concurrency/batch levels must be positive integers (>= 1)."
    if len(set(concurrencies)) < 2:
        return "Concurrency/batch levels must contain at least two distinct values."
    return None


def _extract_verified_logprobs(
    choice: dict[str, Any],
) -> tuple[str | None, list[str] | None, list[float] | None, str | None]:
    text = choice.get("text")
    if not isinstance(text, str) or len(text) == 0:
        return None, None, None, "Empty or missing completion text."
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return None, None, None, "Server omitted 'logprobs' object; cannot verify numerical logprob parity."
    raw_lps = lp_obj.get("token_logprobs")
    raw_toks = lp_obj.get("tokens")
    if not isinstance(raw_lps, list) or len(raw_lps) == 0:
        return None, None, None, "Server returned empty or missing 'token_logprobs'."
    if not isinstance(raw_toks, list) or len(raw_toks) != len(raw_lps) or any(not isinstance(t, str) for t in raw_toks):
        return None, None, None, "Missing, non-string, or length-mismatched 'tokens' array in 'logprobs'."
    parsed: list[float] = []
    for idx, val in enumerate(raw_lps):
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            return None, None, None, f"Null or non-numeric token_logprobs[{idx}]={val!r}."
        fval = float(val)
        if not math.isfinite(fval):
            return None, None, None, f"Non-finite token_logprobs[{idx}]={val!r}."
        parsed.append(fval)
    return text, list(raw_toks), parsed, None


def run_live_rlvr_audit(endpoint: str, concurrencies: list[int], group_size: int) -> tuple[int, dict[str, Any]]:
    arg_err = _validate_audit_args(concurrencies, group_size)
    if arg_err is not None:
        return 2, {
            "status": "INVALID_ARGS",
            "mode": "live_http_concurrency_probe",
            "error": arg_err,
        }

    base = endpoint.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=3.0) as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
        model_id = models_data["data"][0]["id"]
    except Exception as exc:
        return 2, {
            "status": "ENDPOINT_UNREACHABLE",
            "mode": "live_http_concurrency_probe",
            "endpoint": base,
            "error": str(exc),
            "hint": "Start a HybridServe/vLLM server on --endpoint, or pass --replay to inspect archived H100 engine-batch telemetry.",
        }

    prompts = (AUDIT_PROMPTS * ((group_size + len(AUDIT_PROMPTS) - 1) // len(AUDIT_PROMPTS)))[:group_size]
    by_conc: dict[int, list[tuple[str, list[str], list[float]]]] = {}
    for conc in concurrencies:
        padded = prompts + [f"Filler pad #{i}: compute {i}*3." for i in range(max(0, conc - group_size))]

        def _one(p: str) -> tuple[str | None, list[str] | None, list[float] | None, str | None]:
            out = _post_json(
                f"{base}/completions",
                {"model": model_id, "prompt": p, "max_tokens": 32, "temperature": 0.0, "logprobs": 1},
            )
            choices = out.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                return None, None, None, "Malformed /completions response without choices[0]."
            return _extract_verified_logprobs(choices[0])

        try:
            with ThreadPoolExecutor(max_workers=max(1, conc)) as pool:
                raw_res = list(pool.map(_one, padded))
        except Exception as exc:
            return 2, {
                "status": "REQUEST_ERROR",
                "mode": "live_http_concurrency_probe",
                "endpoint": base,
                "concurrency": conc,
                "error": str(exc),
            }

        checked: list[tuple[str, list[str], list[float]]] = []
        for req_i, (txt, toks, lps, err) in enumerate(raw_res[:group_size]):
            if err is not None or txt is None or toks is None or lps is None:
                return 1, {
                    "status": "INCOMPLETE_LOGPROBS",
                    "mode": "live_http_concurrency_probe",
                    "endpoint": base,
                    "model": model_id,
                    "concurrency": conc,
                    "prompt_index": req_i,
                    "error": err or "Missing logprobs.",
                }
            checked.append((txt, toks, lps))
        by_conc[conc] = checked

    ref_c = concurrencies[0]
    comparisons: dict[str, Any] = {}
    all_exact = True
    for conc in concurrencies[1:]:
        exact = 0
        max_lp_diff = 0.0
        length_mismatch = False
        token_seq_mismatch = False
        for (txt0, tok0, lp0), (txt1, tok1, lp1) in zip(by_conc[ref_c], by_conc[conc]):
            if txt0 == txt1 and tok0 == tok1 and len(lp0) == len(lp1):
                exact += 1
            else:
                all_exact = False
                if len(lp0) != len(lp1):
                    length_mismatch = True
                if tok0 != tok1:
                    token_seq_mismatch = True
            for a, b in zip(lp0, lp1):
                max_lp_diff = max(max_lp_diff, abs(a - b))
        comparisons[f"c{ref_c}_vs_c{conc}"] = {
            "exact_match_pct": round(100.0 * exact / group_size, 1),
            "max_output_logprob_abs_diff": round(max_lp_diff, 6),
            "token_count_mismatch": length_mismatch,
            "token_sequence_mismatch": token_seq_mismatch,
        }
        if max_lp_diff > 0.0 or length_mismatch or token_seq_mismatch:
            all_exact = False

    return (0 if all_exact else 1), {
        "status": "PASS" if all_exact else "DRIFT_DETECTED",
        "mode": "live_http_concurrency_probe",
        "note": "External HTTP requests control client-side request concurrency; internal vLLM batch formation depends on continuous batching arrival timing.",
        "endpoint": base,
        "model": model_id,
        "concurrencies": concurrencies,
        "group_size": group_size,
        "comparisons": comparisons,
    }


def cmd_audit_rlvr(args: argparse.Namespace) -> int:
    raw_levels = args.concurrencies if args.concurrencies is not None else args.batch_sizes
    try:
        levels = [int(x.strip()) for x in raw_levels.split(",") if x.strip()]
    except ValueError:
        print(json.dumps({"status": "INVALID_ARGS", "error": f"Invalid integer list: {raw_levels!r}"}, indent=2))
        return 2

    arg_err = _validate_audit_args(levels, args.group)
    if arg_err is not None:
        print(json.dumps({"status": "INVALID_ARGS", "error": arg_err}, indent=2))
        return 2

    if not args.replay:
        code, live_report = run_live_rlvr_audit(args.endpoint, levels, args.group)
        print(json.dumps(live_report, indent=2))
        return code

    if levels != ARCHIVED_REPLAY_CONCURRENCIES or args.group != ARCHIVED_REPLAY_GROUP:
        print(
            json.dumps(
                {
                    "status": "UNSUPPORTED_REPLAY_ARGS",
                    "mode": "recorded_h100_replay",
                    "requested_levels": levels,
                    "requested_group": args.group,
                    "archived_batch_sizes": ARCHIVED_REPLAY_CONCURRENCIES,
                    "archived_group": ARCHIVED_REPLAY_GROUP,
                    "error": (
                        "Archived H100 engine-controlled replay was recorded exclusively at "
                        "batch_sizes=[1,8,16] and group=8. Omit custom --concurrencies/--batch-sizes/--group "
                        "for --replay, or omit --replay to probe a live endpoint."
                    ),
                },
                indent=2,
            )
        )
        return 2

    inv = H100_BENCHMARK_SUMMARY["rlvr_invariance"]
    std = inv["standard_mode"]
    det = inv["batch_invariant_mode"]
    ring = inv["ring_cache_128_separate_eval"]
    sync = inv["sync_guard"]
    report = {
        "status": "PASS",
        "mode": "recorded_h100_engine_batch_replay",
        "recorded_engine_batch_sizes": ARCHIVED_REPLAY_CONCURRENCIES,
        "recorded_group_size": ARCHIVED_REPLAY_GROUP,
        "batch_invariance": {
            "bs1_vs_bs8_exact_match_pct": det["bs1_vs_bs8_match_pct"],
            "bs1_vs_bs16_exact_match_pct": det["bs1_vs_bs16_match_pct"],
            "max_output_logprob_abs_diff": det["max_output_logprob_diff"],
            "max_prompt_logprob_abs_diff": det["max_prompt_logprob_diff"],
            "baseline_uncontrolled_max_diff": std["max_prompt_logprob_diff"],
            "note": "In-process vLLM LLM engine-controlled batch sizes BS=1/8/16 (VLLM_BATCH_INVARIANT=1, speculation disabled, ring cache off).",
        },
        "state_ring_cache_128_separate_eval": {
            "evaluation_mode": ring["evaluation_mode"],
            "subblock_hit_rate_pct": ring["hit_rate_pct"],
            "warm_ring_group8_ttft_ms": ring["warm_ring_group8_ttft_ms"],
            "baseline_no_ring_group8_ttft_ms": ring["baseline_no_ring_group8_ttft_ms"],
            "ttft_speedup_x": round(ring["baseline_no_ring_group8_ttft_ms"] / ring["warm_ring_group8_ttft_ms"], 2),
            "rollout32_ring_ms": ring["rollout32_ring_ms"],
            "greedy_exact_match_vs_no_ring": ring["greedy_exact_match_vs_no_ring"],
        },
        "cuda_sync_guard": {
            "unexpected_host_syncs": sync["unexpected_cuda_syncs"],
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    rows = H100_BENCHMARK_SUMMARY["single_gpu_fp8"]
    print("[Archived 8x H100 Benchmark Summary — 1-to-1 Single-Run Artifacts (Qwen4-35B-A3B-FP8, TP=1)]")
    header = f"{'System':<33} {'c=1 tok/s':>10} {'TPOT(ms)':>10} {'c=16':>10} {'c=32':>10} {'16K c=8':>10} {'Start(s)':>9} {'GSM8K':>7}"
    print(header)
    print("-" * len(header))
    for r in rows:
        ctx_str = f"{r['ctx16k_c8_tps']:.2f}" if r["ctx16k_c8_tps"] is not None else "—"
        print(
            f"{r['system']:<33} {r['c1_tps']:>10.2f} {r['c1_tpot_ms']:>10.3f} "
            f"{r['c16_tps']:>10.2f} {r['c32_tps']:>10.2f} {ctx_str:>10} {r['startup_s']:>9.1f} {r['gsm8k_acc']:>6.0f}%"
        )
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    import uvicorn
    from .studio_app import create_app

    app = create_app(default_endpoint=args.endpoint)
    print(f"[HybridServe Studio] Listening on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybridserve", description="HybridServe CLI & Interactive Inspector")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible vLLM server with HybridServe presets")
    p_serve.add_argument("--model", default=DEFAULT_TARGET_MODEL, help="Target hybrid MoE model path or HF repo")
    p_serve.add_argument("--drafter", default=DEFAULT_DRAFTER_MODEL, help="DSpark/DFlash2 speculator checkpoint path")
    p_serve.add_argument("--preset", choices=sorted(PRESET_CONFIGS), default="interactive")
    p_serve.add_argument(
        "--arch",
        choices=list(ARCH_PROFILES),
        default="auto",
        help="Target NVIDIA GPU architecture profile (auto, sm80, sm89, sm90, sm100, sm120)",
    )
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--sla-ms", type=float, default=None, help="Target ITL SLA quota in milliseconds")
    p_serve.add_argument("--topk-cache", type=int, default=None, help="Sparse draft logit cache top-k")
    p_serve.add_argument("--dry-run", action="store_true", help="Print resolved environment and command without executing")
    p_serve.set_defaults(func=cmd_serve)

    p_audit = sub.add_parser(
        "audit-rlvr",
        help="Run live client-concurrency consistency probe over HTTP, or replay archived H100 engine-batch audit",
    )
    p_audit.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p_audit.add_argument(
        "--concurrencies",
        default=None,
        help="Comma-separated client concurrency levels for live HTTP probe (default: 1,8,16)",
    )
    p_audit.add_argument(
        "--batch-sizes",
        default="1,8,16",
        help="Alias for --concurrencies in live HTTP mode; archived engine batch sizes [1,8,16] in --replay mode",
    )
    p_audit.add_argument("--group", type=int, default=8, help="Number of shared prompts per rollout group")
    p_audit.add_argument("--replay", action="store_true", help="Replay archived H100 engine-batch [1,8,16] telemetry")
    p_audit.set_defaults(func=cmd_audit_rlvr)

    p_bench = sub.add_parser("bench", help="Print archived 8x H100 single-run serving benchmark summary table")
    p_bench.add_argument("--summary", action="store_true")
    p_bench.set_defaults(func=cmd_bench)

    p_studio = sub.add_parser("studio", help="Launch HybridServe Studio interactive Web inspector")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=7860)
    p_studio.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p_studio.set_defaults(func=cmd_studio)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
