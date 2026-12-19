"""FastAPI web application for HybridServe Studio interactive inspector."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
from typing import Any
import urllib.request

from fastapi import Body, FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse

from .__main__ import _extract_verified_logprobs, _post_json, build_serve_command
from .telemetry_data import H100_BENCHMARK_SUMMARY, PRESET_CONFIGS

STATIC_DIR = Path(__file__).parent / "static"

DRAFTER_TRACES: dict[str, dict[str, Any]] = {
    "dspark_64m": {
        "label": "DSpark-64M (Markov + ConfHead)",
        "c1_tps": "714.1 tok/s",
        "c1_sub": "TPOT 1.32 ms (2.75x vs vLLM AR)",
        "tau": "5.51 tok/step",
        "tau_sub": "+0.71 tok vs DFlash2-Adapt · ECE 0.0059",
        "tag": "Single-Pass 5L Drafter · k_max = 7",
        "steps": [
            {
                "step": 1, "budget_k": 7, "accepted_k": 6, "verify_ms": 3.69,
                "detailLeft": "<strong>Selected Block #1 Diagnostics:</strong><br/>Accepted 6/7 draft tokens in 1 pass; pos j=7 (<code>\" 15)\"</code>, c_7=0.34) rejected by lossless sampler and replaced by target bonus token <code>\" 30).\"</code>.",
                "detailRight": "<strong>Markov w1/w2 Edge Rerank @ pos j=4 (<code>\" &equiv;\"</code>):</strong><br/>Transition score +0.14 aligned modular congruence notation with prompt syntax.",
                "tokens": [
                    {"tok": "We", "role": "anchor", "sub": "anchor"},
                    {"tok": " need", "role": "accepted", "sub": "c=.97 +0.04"},
                    {"tok": " 7", "role": "accepted", "sub": "c=.95 +0.06"},
                    {"tok": "n", "role": "accepted", "sub": "c=.96 +0.09"},
                    {"tok": " ≡", "role": "accepted", "sub": "c=.91 M2+0.14"},
                    {"tok": " 1", "role": "accepted", "sub": "c=.94 +0.08"},
                    {"tok": " (mod", "role": "accepted", "sub": "c=.88 +0.11"},
                    {"tok": " 15)", "role": "rejected", "sub": "rej→\" 30).\""}
                ]
            },
            {
                "step": 2, "budget_k": 7, "accepted_k": 7, "verify_ms": 3.71,
                "detailLeft": "<strong>Selected Block #2 Diagnostics:</strong><br/>Full 7/7 draft acceptance (+1 target bonus = 8 tokens emitted in 3.71 ms, effective 0.46 ms/tok).",
                "detailRight": "<strong>Markov w1/w2 Edge Rerank @ pos j=4 (<code>\" 13\"</code>):</strong><br/>Second-order transition <code>(\"7\", \"×\", \"13\")</code> boosted modular inverse candidate by +0.19.",
                "tokens": [
                    {"tok": " 30).", "role": "anchor", "sub": "bonus"},
                    {"tok": " Since", "role": "accepted", "sub": "c=.93 +0.05"},
                    {"tok": " 7", "role": "accepted", "sub": "c=.95 +0.07"},
                    {"tok": " ×", "role": "accepted", "sub": "c=.92 +0.13"},
                    {"tok": " 13", "role": "accepted", "sub": "c=.89 M2+0.19"},
                    {"tok": " =", "role": "accepted", "sub": "c=.98 +0.03"},
                    {"tok": " 91", "role": "accepted", "sub": "c=.96 M2+0.16"},
                    {"tok": " =", "role": "accepted", "sub": "c=.91 +0.08"}
                ]
            },
            {
                "step": 3, "budget_k": 5, "accepted_k": 5, "verify_ms": 3.52,
                "detailLeft": "<strong>Selected Block #3 Diagnostics (GPU Cumulative-Survival Cut):</strong><br/>Cumulative survival <code>S_j = &prod;_{m&le;j} c_m</code> dropped from <code>S_5 = 0.72</code> to <code>S_6 = 0.21</code> (<code>c_6=0.29</code>) and <code>S_7 = 0.05</code>, ranking below the binary-searched step budget cutoff; GPU kernel truncated query <code>1+7 &rarr; 1+5</code> without host sync.",
                "detailRight": "<strong>Markov w1/w2 Edge Rerank @ pos j=5 (<code>\" n=13.\"</code>):</strong><br/>DFlash2 prior rank #2 (<code>p=0.41</code>) promoted to #1 (<code>score +0.18</code>) and accepted by Qwen4-35B.",
                "tokens": [
                    {"tok": " 3", "role": "anchor", "sub": "bonus"},
                    {"tok": " ×", "role": "accepted", "sub": "c=.97 +0.04"},
                    {"tok": " 30", "role": "accepted", "sub": "c=.96 +0.09"},
                    {"tok": " +", "role": "accepted", "sub": "c=.98 +0.02"},
                    {"tok": " 1,", "role": "accepted", "sub": "c=.92 +0.07"},
                    {"tok": " n=13.", "role": "accepted", "sub": "c=.86 M2+0.18"},
                    {"tok": " Thus", "role": "pruned", "sub": "S_6=.21 cut"},
                    {"tok": " S=", "role": "pruned", "sub": "S_7=.05 cut"}
                ]
            },
            {
                "step": 4, "budget_k": 6, "accepted_k": 6, "verify_ms": 3.61,
                "detailLeft": "<strong>Selected Block #4 Diagnostics:</strong><br/>Cumulative survival dropped from <code>S_6 = 0.76</code> to <code>S_7 = 0.24</code> (<code>c_7=0.31</code>), pruning pos j=7 outside budget; 6/6 verified tokens accepted (<code>S = 208</code>).",
                "detailRight": "<strong>SM90 Kernel Path:</strong><br/><code>HcUpGateMixSmallMFp8</code> 8-CTA DSMEM active (170.9 &mu;s across 40 MoE HC tails, 1.33&times; speedup).",
                "tokens": [
                    {"tok": " Then", "role": "anchor", "sub": "bonus"},
                    {"tok": " S", "role": "accepted", "sub": "c=.98 +0.03"},
                    {"tok": " =", "role": "accepted", "sub": "c=.99 +0.01"},
                    {"tok": " 13^2", "role": "accepted", "sub": "c=.94 +0.12"},
                    {"tok": " +", "role": "accepted", "sub": "c=.97 +0.02"},
                    {"tok": " 3(13)", "role": "accepted", "sub": "c=.91 M2+0.15"},
                    {"tok": " = 208.", "role": "accepted", "sub": "c=.95 M2+0.21"},
                    {"tok": " \\qed", "role": "pruned", "sub": "S_7=.24 cut"}
                ]
            }
        ],
    },
    "dflash2_static": {
        "label": "DFlash2 Static (No Markov/Cut)",
        "c1_tps": "654.9 tok/s",
        "c1_sub": "TPOT 1.45 ms (2.52x vs vLLM AR)",
        "tau": "4.88 tok/step",
        "tau_sub": "Parallel 5L Draft · No Markov Head",
        "tag": "Parallel 5L Drafter · Fixed k = 7",
        "steps": [
            {
                "step": 1, "budget_k": 7, "accepted_k": 3, "verify_ms": 3.74,
                "detailLeft": "<strong>DFlash2 Block #1:</strong><br/>Without Markov transition bias, pos j=4 proposed <code>\" ==\"</code> instead of <code>\" &equiv;\"</code>; 3/7 draft tokens accepted (+1 replacement bonus), wasting 3 trailing verify slots.",
                "detailRight": "<strong>Comparison vs DSpark:</strong><br/>DSpark promoted <code>\" &equiv;\"</code> (+0.14) and accepted 6/7 tokens in the same step.",
                "tokens": [
                    {"tok": "We", "role": "anchor", "sub": "anchor"},
                    {"tok": " need", "role": "accepted", "sub": "p=.95"},
                    {"tok": " 7", "role": "accepted", "sub": "p=.92"},
                    {"tok": "n", "role": "accepted", "sub": "p=.93"},
                    {"tok": " ==", "role": "rejected", "sub": "rej→\" ≡\""},
                    {"tok": " 1", "role": "pruned", "sub": "wasted"},
                    {"tok": " mod", "role": "pruned", "sub": "wasted"},
                    {"tok": " 30", "role": "pruned", "sub": "wasted"}
                ]
            },
            {
                "step": 2, "budget_k": 7, "accepted_k": 4, "verify_ms": 3.75,
                "detailLeft": "<strong>DFlash2 Block #2:</strong><br/>Parallel position-independent head guessed <code>\" 11\"</code> at pos j=5 (7*11=77 != 91); target resampled <code>\" 13\"</code>.",
                "detailRight": "<strong>Why Block-Diffusion Drifts:</strong><br/>Independent token heads lack adjacent-token conditioning on multi-digit factors.",
                "tokens": [
                    {"tok": " ≡", "role": "anchor", "sub": "bonus"},
                    {"tok": " 1", "role": "accepted", "sub": "p=.94"},
                    {"tok": " (mod", "role": "accepted", "sub": "p=.89"},
                    {"tok": " 30).", "role": "accepted", "sub": "p=.91"},
                    {"tok": " Try", "role": "accepted", "sub": "p=.78"},
                    {"tok": " 11", "role": "rejected", "sub": "rej→\" 13\""},
                    {"tok": ":", "role": "pruned", "sub": "wasted"},
                    {"tok": " 77", "role": "pruned", "sub": "wasted"}
                ]
            },
        ],
    },
    "vllm_mtp3": {
        "label": "Stock vLLM MTP3 (Sequential k=3)",
        "c1_tps": "512.9 tok/s",
        "c1_sub": "TPOT 1.87 ms (1.98x vs vLLM AR)",
        "tau": "3.41 tok/step",
        "tau_sub": "3 Sequential MTP Steps · 80.4% Draft Accept",
        "tag": "Sequential MTP-3 · k_max = 3",
        "steps": [
            {
                "step": 1, "budget_k": 3, "accepted_k": 3, "verify_ms": 4.92,
                "detailLeft": "<strong>Stock MTP3 Step #1:</strong><br/>3 sequential MTP forward passes limit max burst to 4 tokens (vs 8 in single-pass DSpark).",
                "detailRight": "<strong>Latency Breakdown:</strong><br/>3 serial draft launches + un-graphed rejection sampling add ~1.2 ms step overhead.",
                "tokens": [
                    {"tok": "We", "role": "anchor", "sub": "anchor"},
                    {"tok": " need", "role": "accepted", "sub": "mtp-1"},
                    {"tok": " 7", "role": "accepted", "sub": "mtp-2"},
                    {"tok": "n", "role": "accepted", "sub": "mtp-3"}
                ]
            },
            {
                "step": 2, "budget_k": 3, "accepted_k": 2, "verify_ms": 4.88,
                "detailLeft": "<strong>Stock MTP3 Step #2:</strong><br/>Accepted 2/3 MTP tokens; capped at 4.0 tokens/step ceiling (measured mean 3.41 tok/step).",
                "detailRight": "<strong>Throughput Ceiling:</strong><br/>Reaches 512.9 tok/s at c=1 vs 714.1 tok/s (+39.2%) with HybridServe.",
                "tokens": [
                    {"tok": " ≡", "role": "anchor", "sub": "bonus"},
                    {"tok": " 1", "role": "accepted", "sub": "mtp-1"},
                    {"tok": " (mod", "role": "accepted", "sub": "mtp-2"},
                    {"tok": " 15)", "role": "rejected", "sub": "rej→\" 30).\""}
                ]
            },
        ],
    },
}


_DRAFTER_SURROGATE_PARAMS: dict[str, dict[str, Any]] = {
    "dspark_64m": {
        "alpha": [0.95, 0.92, 0.89, 0.85, 0.80, 0.72, 0.62],
        "k_max": 7,
        "draft_base_ms": 1.48,
        "draft_slope_ms": 0.078,
        "sequential_draft": False,
    },
    "dflash2_static": {
        "alpha": [0.91, 0.86, 0.80, 0.74, 0.67, 0.58, 0.49],
        "k_max": 7,
        "draft_base_ms": 1.46,
        "draft_slope_ms": 0.078,
        "sequential_draft": False,
    },
    "vllm_mtp3": {
        "alpha": [0.91, 0.82, 0.72],
        "k_max": 3,
        "draft_base_ms": 0.68,
        "draft_slope_ms": 0.036,
        "sequential_draft": True,
    },
}


def compute_adaptive_budget(
    concurrency: int,
    context_len: int,
    conf_threshold: float,
    drafter: str = "dspark_64m",
    preset: str = "interactive",
) -> dict[str, Any]:
    """Piecewise H100 Roofline analytical surrogate fitted to Qwen4-35B-A3B DecodePerfCache telemetry."""
    spec_disabled = PRESET_CONFIGS.get(preset, {}).get("speculative_config") is None or drafter == "none"
    if spec_disabled:
        kv_mem_ms = concurrency * max(0.0, (context_len - 1024.0) / 15360.0) * 0.76
        # Batch-invariant mode disables split-K / PDL fast paths (~1.8x slower per step at BS=16)
        inv_penalty = 1.75 if preset == "rlvr-deterministic" else 1.0
        step_ms = (4.35 + 0.38 * max(0, concurrency - 1) ** 0.55 + 0.057 * (concurrency ** 1.16) + kv_mem_ms) * inv_penalty
        tps = round((concurrency / step_ms) * 1000.0, 1)
        return {
            "model_source": "piecewise_h100_roofline_surrogate",
            "drafter": "none",
            "preset": preset,
            "speculative_enabled": False,
            "optimal_k": 0,
            "peak_tok_s": tps,
            "candidates": [
                {
                    "k": 0,
                    "effective_k": 0,
                    "expected_accept_tau": 1.0,
                    "step_ms": round(step_ms, 2),
                    "throughput_tok_s": tps,
                }
            ],
        }

    cfg = _DRAFTER_SURROGATE_PARAMS.get(drafter, _DRAFTER_SURROGATE_PARAMS["dspark_64m"])
    alpha = cfg["alpha"]
    k_max = cfg["k_max"]

    best_k = 0
    best_rate = 0.0
    curve = []
    for k in range(0, k_max + 1):
        expected_toks = 1.0
        surv = 1.0
        eff_k = 0
        for j in range(k):
            if drafter != "dflash2_static" and (surv * alpha[j]) < conf_threshold:
                break
            surv *= alpha[j]
            expected_toks += surv
            eff_k += 1
        total_q = concurrency * (1 + eff_k)
        if eff_k == 0:
            t_draft = 0.0
        elif cfg["sequential_draft"]:
            t_draft = eff_k * (cfg["draft_base_ms"] + cfg["draft_slope_ms"] * concurrency)
        else:
            t_draft = cfg["draft_base_ms"] + cfg["draft_slope_ms"] * concurrency
        kv_mem_ms = concurrency * max(0.0, (context_len - 1024.0) / 15360.0) * 0.76 * (1.0 + 0.14 * eff_k)
        t_verify = 4.35 + 0.38 * ((total_q - 1) ** 0.55) + 0.057 * (total_q ** 1.16) + kv_mem_ms
        step_ms = t_draft + t_verify
        rate = (concurrency * expected_toks) / step_ms
        curve.append(
            {
                "k": k,
                "effective_k": eff_k,
                "expected_accept_tau": round(expected_toks, 2),
                "step_ms": round(step_ms, 2),
                "throughput_tok_s": round(rate * 1000.0, 1),
            }
        )
        if rate > best_rate:
            best_rate = rate
            best_k = eff_k
    return {
        "model_source": "piecewise_h100_roofline_surrogate",
        "drafter": drafter if drafter in _DRAFTER_SURROGATE_PARAMS else "dspark_64m",
        "preset": preset,
        "speculative_enabled": True,
        "optimal_k": best_k,
        "peak_tok_s": round(best_rate * 1000.0, 1),
        "candidates": curve,
    }


def create_app(default_endpoint: str = "http://127.0.0.1:8000/v1") -> FastAPI:
    app = FastAPI(title="HybridServe Studio", version="0.2.1")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "HybridServe Studio", "default_endpoint": default_endpoint}

    @app.get("/api/telemetry")
    def telemetry() -> JSONResponse:
        return JSONResponse({"presets": PRESET_CONFIGS, "benchmarks": H100_BENCHMARK_SUMMARY})

    @app.get("/api/traces")
    def traces(drafter: str = Query("dspark_64m")) -> JSONResponse:
        key = drafter if drafter in DRAFTER_TRACES else "dspark_64m"
        return JSONResponse(
            {
                "drafter": key,
                "telemetry_source": "illustrative_walkthrough_calibrated_to_h100_aggregates",
                "available": list(DRAFTER_TRACES.keys()),
                "trace": DRAFTER_TRACES[key],
            }
        )

    @app.get("/api/compile_preset")
    def compile_preset(preset: str = Query("interactive")) -> JSONResponse:
        key = preset if preset in PRESET_CONFIGS else "interactive"
        env_vars, cmd = build_serve_command(preset=key)
        env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
        cmd_str = " ".join(shlex.quote(p) for p in cmd)
        return JSONResponse({
            "preset": key,
            "description": PRESET_CONFIGS[key]["description"],
            "speculative_enabled": PRESET_CONFIGS[key]["speculative_config"] is not None,
            "command": f"{env_str} {cmd_str}".strip(),
        })

    @app.get("/api/live_probe")
    def live_probe(endpoint: str = Query(default_endpoint)) -> JSONResponse:
        base = endpoint.rstrip("/")
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return JSONResponse(
                {
                    "reachable": True,
                    "mode": "endpoint_reachable",
                    "telemetry_panels": "measured_h100_benchmarks_and_illustrative_walkthrough",
                    "live_completion_route": "/api/live_complete",
                    "endpoint": base,
                    "models": data.get("data", []),
                }
            )
        except Exception as exc:
            return JSONResponse(
                {
                    "reachable": False,
                    "mode": "offline_h100_benchmarks",
                    "telemetry_panels": "measured_h100_benchmarks_and_illustrative_walkthrough",
                    "endpoint": base,
                    "reason": str(exc),
                }
            )

    @app.post("/api/live_complete")
    def live_complete(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        base = str(payload.get("endpoint") or default_endpoint).rstrip("/")
        prompt = str(payload.get("prompt") or "Find the smallest positive integer n such that 7n ≡ 1 (mod 30).")
        max_tokens = max(1, min(256, int(payload.get("max_tokens", 32))))
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=2.0) as resp:
                models_data = json.loads(resp.read().decode("utf-8"))
            model_id = models_data["data"][0]["id"]
            out = _post_json(
                f"{base}/completions",
                {"model": model_id, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "logprobs": 1},
            )
            choice = (out.get("choices") or [{}])[0]
            text, _toks, lps, err = _extract_verified_logprobs(choice)
            return JSONResponse(
                {
                    "status": "ok" if err is None else "incomplete_logprobs",
                    "source": "live_openai_endpoint",
                    "endpoint": base,
                    "model": model_id,
                    "text": choice.get("text", ""),
                    "num_logprobs": len(lps) if lps is not None else 0,
                    "mean_logprob": round(sum(lps) / len(lps), 5) if lps else None,
                    "logprob_warning": err,
                }
            )
        except Exception as exc:
            return JSONResponse(
                {
                    "status": "offline",
                    "source": "live_openai_endpoint",
                    "endpoint": base,
                    "error": str(exc),
                },
                status_code=503,
            )

    @app.get("/api/simulate_budget")
    def simulate_budget(
        concurrency: int = Query(1, ge=1, le=64),
        context_len: int = Query(2048, ge=256, le=32768),
        conf_threshold: float = Query(0.35, ge=0.0, le=0.95),
        drafter: str = Query("dspark_64m"),
        preset: str = Query("interactive"),
    ) -> JSONResponse:
        return JSONResponse(
            compute_adaptive_budget(
                concurrency=concurrency,
                context_len=context_len,
                conf_threshold=conf_threshold,
                drafter=drafter,
                preset=preset,
            )
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    return app
