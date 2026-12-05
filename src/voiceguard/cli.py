"""Command line entry point.

    voiceguard demo      end-to-end: generate held-out data -> audit -> score -> benchmark -> report
    voiceguard audit     audit YOUR events.jsonl (optionally score against labels.json)
    voiceguard generate  write a synthetic labelled dataset
    voiceguard calibrate derive Tier-2 thresholds from grouped CV on the TRAIN bank
    voiceguard judge     run the (optional) LLM judge over a review queue
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .bench import capacity_projection, environment, latency_profile, throughput_scaling
from .engine import AuditResult, audit_parallel, read_jsonl
from .generator import chaos_stream, generate, stress_calls
from .metrics import errors, evaluate
from .models import CallEvent
from .policy import load_policies
from .report import render
from .tier2 import calibrate, default_scorer
from .tier3 import Triage, apply_review_budget, make_judge


def _write_outputs(out: Path, result: AuditResult, metrics: dict | None, bench: dict | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "violations.jsonl").open("w", encoding="utf-8") as fh:
        for v in result.violations:
            fh.write(json.dumps(v.model_dump(mode="json"), ensure_ascii=False) + "\n")
    with (out / "review_queue.jsonl").open("w", encoding="utf-8") as fh:
        for r in result.review:
            fh.write(json.dumps(r.model_dump(mode="json")) + "\n")
    summary = {"calls_audited": result.calls_audited, "events_processed": result.events_processed,
               "violations": len(result.violations), "review_queue": len(result.review),
               "data_quality": dict(sorted(result.data_quality.items()))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if metrics:
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if bench:
        (out / "bench.json").write_text(json.dumps(bench, indent=2))
    (out / "report.html").write_text(render(result, metrics, bench), encoding="utf-8")


def _print_table(metrics: dict[str, Any]) -> None:
    print(f"\n{'policy':34s} {'sev':8s} {'supp':>5s} {'prec':>7s} {'recall':>7s} {'rec+rev':>7s} {'fp':>4s} {'fn':>4s}")
    for pid, m in metrics["per_policy"].items():
        f = lambda x: "  n/a" if x is None else f"{x * 100:6.1f}%"  # noqa: E731
        print(f"{pid:34s} {str(m['severity']):8s} {m['support']:5d} {f(m['precision'])} {f(m['recall'])} "
              f"{f(m['recall_incl_review'])} {m['fp']:4d} {m['fn']:4d}")
    mi, cr, un = metrics["micro"], metrics["critical"], metrics["unsafe_call_detection"]
    print(f"\nmicro P/R/F1 = {mi['precision']:.3f}/{mi['recall']:.3f}/{mi['f1']:.3f}   "
          f"critical P/R = {cr['precision']:.3f}/{cr['recall']:.3f}   "
          f"unsafe-call P/R = {un['precision']:.3f}/{un['recall']:.3f}   review rate = {metrics['review_rate']:.3f}")


def cmd_demo(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    policies = load_policies(a.policies)
    out = Path(a.out)
    print(f"[1/5] generating {a.calls} held-out calls (seed={a.seed}) + stress calls, applying stream chaos")
    events, labels = generate(a.calls, seed=a.seed, bank="holdout")
    stream = chaos_stream(events, seed=a.seed) + stress_calls(a.seed)
    print(f"      {len(stream):,} events")

    print("[2/5] fitting Tier-2 models on TRAIN bank")
    scorer = default_scorer()

    print("[3/5] streaming audit (single core, per-event latency)")
    result, lat = latency_profile(stream, policies, scorer)
    result.review = apply_review_budget(result.review, result.calls_audited, policies.triage.review_budget_rate)

    print("[4/5] scoring against ground truth + sharded throughput")
    metrics = evaluate(labels, result, policies)
    workers = sorted({1, max(1, min(a.workers, os.cpu_count() or 1))})
    scaling = throughput_scaling(stream, policies, workers) if not a.skip_scaling else []
    # determinism check: sharded run must reproduce the streaming verdicts exactly
    if not a.skip_scaling:
        par = audit_parallel(stream, policies, workers[-1], scorer_factory=default_scorer, triage=Triage(policies))
        same = [v.key for v in par.violations] == [v.key for v in result.violations]
        print(f"      sharded == streaming verdicts: {same}")
        if not same:
            print("ERROR: determinism invariant violated", file=sys.stderr)
            return 2
    avg_ev = len(events) / max(1, a.calls)
    bench = {"latency": lat, "scaling": scaling, "environment": environment(),
             "capacity": capacity_projection(lat["calls_per_s"], avg_ev, metrics["review_rate"]),
             "dataset": {"calls": a.calls, "seed": a.seed, "bank": "holdout", "events": len(stream),
                         "avg_events_per_call": round(avg_ev, 1)}}

    print(f"[5/5] writing report to {out}/")
    _write_outputs(out, result, metrics, bench)
    (out / "errors.json").write_text(json.dumps(errors(labels, result), indent=2))
    _print_table(metrics)
    lm = lat["latency_ms"]
    print(f"latency/event p50={lm['p50']}ms p99={lm['p99']}ms  |  {lat['calls_per_s']:,} calls/s on 1 core  |  "
          f"data quality: {dict(result.data_quality)}")
    print(f"\ndone in {time.perf_counter() - t0:.1f}s -> open {out / 'report.html'}")
    return 0


def cmd_audit(a: argparse.Namespace) -> int:
    policies = load_policies(a.policies)
    events = list(read_jsonl(a.input))
    events = [e if isinstance(e, dict) else {"_raw": e} for e in events]
    scorer_factory = None if a.no_ml else default_scorer
    result = audit_parallel(events, policies, a.workers, scorer_factory=scorer_factory, triage=Triage(policies))
    result.review = apply_review_budget(result.review, result.calls_audited, policies.triage.review_budget_rate)
    metrics = None
    if a.labels:
        labels = json.loads(Path(a.labels).read_text())
        metrics = evaluate(labels, result, policies)
        _print_table(metrics)
    _write_outputs(Path(a.out), result, metrics, None)
    print(f"audited {result.calls_audited} calls, {len(result.violations)} violations, "
          f"{len(result.review)} for review -> {a.out}/")
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    events, labels = generate(a.calls, seed=a.seed, bank=a.bank)
    if a.chaos:
        events = chaos_stream(events, seed=a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "events.jsonl").open("w", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"wrote {len(events)} events / {len(labels)} calls to {out}/")
    return 0


def cmd_calibrate(a: argparse.Namespace) -> int:
    for kind, target in (("threat", a.threat_precision), ("escalation", a.escalation_precision)):
        print(kind, json.dumps(calibrate(kind, target)))
    return 0


def cmd_judge(a: argparse.Namespace) -> int:
    policies = load_policies(a.policies)
    by_call: dict[str, list[CallEvent]] = defaultdict(list)
    for raw in read_jsonl(a.input):
        try:
            ev = CallEvent.model_validate(raw)
        except Exception:  # noqa: BLE001 - malformed lines are skipped, as in the engine
            continue
        by_call[ev.call_id].append(ev)
    judge = make_judge()
    from .models import ReviewItem

    out = []
    for line in read_jsonl(a.review):
        item = ReviewItem.model_validate(line)
        transcript = sorted({e.seq: e for e in by_call.get(item.call_id, [])}.values(), key=lambda e: e.seq)
        out.append(judge.judge(transcript, item, policies))
    Path(a.out).write_text("\n".join(json.dumps(o) for o in out) + "\n")
    print(f"judge={judge.name}: {len(out)} items -> {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="voiceguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policies", default=None, help="path to policies.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo")
    d.add_argument("--calls", type=int, default=2000)
    d.add_argument("--seed", type=int, default=2026)
    d.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    d.add_argument("--out", default="out")
    d.add_argument("--skip-scaling", action="store_true")
    d.set_defaults(fn=cmd_demo)

    au = sub.add_parser("audit")
    au.add_argument("--input", required=True)
    au.add_argument("--labels")
    au.add_argument("--out", default="out/audit")
    au.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    au.add_argument("--no-ml", action="store_true", help="Tier-1 only")
    au.set_defaults(fn=cmd_audit)

    g = sub.add_parser("generate")
    g.add_argument("--calls", type=int, default=50)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--bank", choices=["train", "holdout"], default="holdout")
    g.add_argument("--chaos", action="store_true")
    g.add_argument("--out", default="data/sample")
    g.set_defaults(fn=cmd_generate)

    c = sub.add_parser("calibrate")
    c.add_argument("--threat-precision", type=float, default=0.90)
    c.add_argument("--escalation-precision", type=float, default=0.85)
    c.set_defaults(fn=cmd_calibrate)

    j = sub.add_parser("judge")
    j.add_argument("--input", required=True)
    j.add_argument("--review", required=True)
    j.add_argument("--out", default="out/judge.jsonl")
    j.set_defaults(fn=cmd_judge)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
