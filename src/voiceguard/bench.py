"""Throughput, latency and cost benchmarks."""

from __future__ import annotations

import os
import platform
import time
from typing import Any

import numpy as np

from .engine import AuditEngine, audit_parallel
from .policy import PolicySet
from .tier2 import default_scorer
from .tier3 import Triage

DAILY_CALLS = 100_000


def latency_profile(events: list[dict[str, Any]], policies: PolicySet, scorer=None):
    """Per-event ingest latency in streaming mode (includes reorder + all tiers)."""
    eng = AuditEngine(policies, scorer=scorer, triage=Triage(policies))
    lat = np.empty(len(events), dtype=np.float64)
    t0 = time.perf_counter()
    for i, e in enumerate(events):
        s = time.perf_counter_ns()
        eng.ingest(e)
        lat[i] = (time.perf_counter_ns() - s) / 1e6
    eng.flush()
    wall = time.perf_counter() - t0
    res = eng.result()
    return res, {
        "events": len(events), "calls": res.calls_audited, "wall_s": round(wall, 3),
        "events_per_s": round(len(events) / wall, 1), "calls_per_s": round(res.calls_audited / wall, 1),
        "latency_ms": {q: round(float(np.percentile(lat, p)), 4) for q, p in
                       (("p50", 50), ("p95", 95), ("p99", 99), ("p999", 99.9))} | {"max": round(float(lat.max()), 3)},
    }


def throughput_scaling(events: list[dict[str, Any]], policies: PolicySet, workers: list[int]) -> list[dict[str, Any]]:
    rows = []
    for w in workers:
        t0 = time.perf_counter()
        res = audit_parallel(events, policies, w, scorer_factory=default_scorer, triage=Triage(policies))
        wall = time.perf_counter() - t0
        rows.append({"workers": w, "wall_s": round(wall, 3), "calls_per_s": round(res.calls_audited / wall, 1),
                     "events_per_s": round(len(events) / wall, 1)})
    return rows


def capacity_projection(calls_per_s_single_core: float, avg_events_per_call: float,
                        review_rate: float, peak_factor: float = 10.0,
                        llm_tokens_per_call: int = 1500, usd_per_m_tokens: float = 0.10) -> dict[str, Any]:
    """Back-of-envelope capacity and LLM cost at 100k calls/day.

    llm_tokens_per_call and usd_per_m_tokens are stated ASSUMPTIONS, not quotes.
    """
    avg_cps = DAILY_CALLS / 86_400
    peak_cps = avg_cps * peak_factor
    llm_all = DAILY_CALLS * llm_tokens_per_call / 1e6 * usd_per_m_tokens
    llm_cascade = DAILY_CALLS * review_rate * llm_tokens_per_call / 1e6 * usd_per_m_tokens
    return {
        "daily_calls": DAILY_CALLS,
        "avg_calls_per_s": round(avg_cps, 2),
        "peak_calls_per_s_assumed": round(peak_cps, 1),
        "peak_events_per_s": round(peak_cps * avg_events_per_call, 1),
        "cores_needed_at_peak": max(1, int(np.ceil(peak_cps / max(calls_per_s_single_core, 1e-9)))),
        "headroom_single_core_vs_avg": round(calls_per_s_single_core / avg_cps, 1),
        "llm_judge_cost_usd_per_day": {"judge_every_call": round(llm_all, 2), "cascade": round(llm_cascade, 2),
                                       "assumptions": {"tokens_per_call": llm_tokens_per_call,
                                                       "usd_per_million_tokens": usd_per_m_tokens}},
    }


def environment() -> dict[str, Any]:
    import sklearn

    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "sklearn": sklearn.__version__}
