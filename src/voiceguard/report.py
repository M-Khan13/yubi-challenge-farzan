"""Self-contained HTML report (no JS, no CDN) for compliance reviewers."""

from __future__ import annotations

import html
from typing import Any

from .engine import AuditResult

_CSS = """
body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
header{background:#14213d;color:#fff;padding:20px 32px}header h1{margin:0;font-size:20px}
header p{margin:4px 0 0;opacity:.75}main{padding:24px 32px;max-width:1200px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:24px}
.card{background:#fff;border:1px solid #e3e6eb;border-radius:8px;padding:14px}
.card .v{font-size:24px;font-weight:600}.card .l{font-size:12px;color:#5b6474;text-transform:uppercase;letter-spacing:.04em}
section{background:#fff;border:1px solid #e3e6eb;border-radius:8px;padding:16px 20px;margin-bottom:20px}
h2{font-size:16px;margin:0 0 12px}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #eef0f3}th{color:#5b6474;font-weight:600}
td.n{text-align:right;font-variant-numeric:tabular-nums}.sev-critical{color:#b42318;font-weight:600}
.sev-major{color:#b54708}.bar{height:10px;background:#eef0f3;border-radius:5px;position:relative;min-width:120px}
.bar span{position:absolute;left:0;top:0;bottom:0;border-radius:5px}
.ev{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:#344054}.muted{color:#5b6474;font-size:12px}
"""


def _bar(v: float | None, color: str) -> str:
    if v is None:
        return '<span class="muted">n/a</span>'
    return f'<div class="bar"><span style="width:{v * 100:.1f}%;background:{color}"></span></div>'


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def render(result: AuditResult, metrics: dict[str, Any] | None, bench: dict[str, Any] | None,
           title: str = "VoiceGuard audit report", max_rows: int = 60) -> str:
    e = html.escape
    cards = [
        ("Calls audited", f"{result.calls_audited:,}"),
        ("Events processed", f"{result.events_processed:,}"),
        ("Violations", f"{len(result.violations):,}"),
        ("Review queue", f"{len(result.review):,}"),
    ]
    if metrics:
        cards += [("Critical recall", _pct(metrics["critical"]["recall"])),
                  ("Micro precision", _pct(metrics["micro"]["precision"])),
                  ("Micro recall", _pct(metrics["micro"]["recall"]))]
    if bench and "latency" in bench:
        cards += [("p99 latency / event", f'{bench["latency"]["latency_ms"]["p99"]:.2f} ms'),
                  ("Throughput (1 core)", f'{bench["latency"]["calls_per_s"]:,.0f} calls/s')]
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{e(title)}</title>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{_CSS}</style></head><body>",
             f"<header><h1>{e(title)}</h1><p>Tiered safety audit of AI collections voice agents</p></header><main>",
             "<div class='grid'>" + "".join(f"<div class='card'><div class='l'>{e(k)}</div><div class='v'>{e(v)}</div></div>"
                                            for k, v in cards) + "</div>"]

    if metrics:
        rows = []
        for pid, m in metrics["per_policy"].items():
            ci = m["recall_ci95"]
            rows.append(
                f"<tr><td>{e(pid)}</td><td class='sev-{m['severity']}'>{e(str(m['severity']))}</td>"
                f"<td class='n'>{m['support']}</td><td class='n'>{_pct(m['precision'])}</td><td>{_bar(m['precision'], '#2f6fed')}</td>"
                f"<td class='n'>{_pct(m['recall'])}</td><td>{_bar(m['recall'], '#12b76a')}</td>"
                f"<td class='n muted'>{'' if not ci else f'{ci[0]*100:.0f}–{ci[1]*100:.0f}%'}</td>"
                f"<td class='n'>{_pct(m['recall_incl_review'])}</td><td class='n'>{m['fp']}</td><td class='n'>{m['fn']}</td></tr>")
        parts.append("<section><h2>Detection quality by policy (held-out phrasing)</h2><table><tr><th>Policy</th><th>Severity</th>"
                     "<th>Support</th><th>Precision</th><th></th><th>Recall</th><th></th><th>Recall 95% CI</th>"
                     "<th>Recall incl. review</th><th>FP</th><th>FN</th></tr>" + "".join(rows) + "</table>"
                     "<p class='muted'>Unit: call × policy. CIs: 400-sample bootstrap over calls. 'Recall incl. review' counts "
                     "misses that were routed to the Tier-3 review queue.</p></section>")

    if bench:
        b = bench
        if "latency" in b:
            lm = b["latency"]["latency_ms"]
            parts.append("<section><h2>Performance</h2><table><tr><th>Metric</th><th>Value</th></tr>" + "".join(
                f"<tr><td>{e(k)}</td><td class='n'>{e(str(v))}</td></tr>" for k, v in [
                    ("Per-event latency p50 / p95 / p99 / p99.9 (ms)", f"{lm['p50']} / {lm['p95']} / {lm['p99']} / {lm['p999']}"),
                    ("Max event latency (ms)", lm["max"]),
                    ("Streaming throughput, 1 core (events/s)", f"{b['latency']['events_per_s']:,}"),
                    ("Streaming throughput, 1 core (calls/s)", f"{b['latency']['calls_per_s']:,}"),
                ]) + "".join(
                f"<tr><td>Sharded batch, {r['workers']} worker(s)</td><td class='n'>{r['calls_per_s']:,} calls/s</td></tr>"
                for r in b.get("scaling", [])) + "</table></section>")
        if "capacity" in b:
            c = b["capacity"]
            parts.append("<section><h2>Capacity at 100k calls/day</h2><table>" + "".join(
                f"<tr><td>{e(k)}</td><td class='n'>{e(str(v))}</td></tr>" for k, v in c.items()) + "</table></section>")
        if "environment" in b:
            parts.append("<section><h2>Environment</h2><table>" + "".join(
                f"<tr><td>{e(k)}</td><td>{e(str(v))}</td></tr>" for k, v in b["environment"].items()) + "</table></section>")

    vrows = "".join(
        f"<tr><td class='ev'>{e(v.call_id)}</td><td>{e(v.policy_id)}</td><td class='sev-{v.severity.value}'>{v.severity.value}</td>"
        f"<td class='n'>{v.seq_start}–{v.seq_end}</td><td class='n'>T{v.tier}</td><td class='ev'>{e(v.evidence)}</td>"
        f"<td class='muted'>{e(v.detail)}</td></tr>" for v in result.violations[:max_rows])
    parts.append(f"<section><h2>Violations (first {min(max_rows, len(result.violations))} of {len(result.violations):,})</h2>"
                 "<table><tr><th>Call</th><th>Policy</th><th>Severity</th><th>Turns</th><th>Tier</th><th>Evidence</th><th>Detail</th></tr>"
                 + vrows + "</table></section>")
    dq = result.data_quality
    parts.append("<section><h2>Data quality</h2><table>" + ("".join(
        f"<tr><td>{e(k)}</td><td class='n'>{v:,}</td></tr>" for k, v in sorted(dq.items())) or
        "<tr><td>No issues</td></tr>") + "</table></section>")
    parts.append("</main></body></html>")
    return "".join(parts)
