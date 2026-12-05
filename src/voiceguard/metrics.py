"""Call-level detection metrics with bootstrap confidence intervals."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .engine import AuditResult
from .models import Severity
from .policy import KNOWN_POLICIES, PolicySet


def _prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return p, r, f


def evaluate(labels: dict[str, list[str]], result: AuditResult, policies: PolicySet,
             n_boot: int = 400, seed: int = 0) -> dict[str, Any]:
    """Compare predicted (call, policy) pairs to ground truth.

    Unit of evaluation is the call-policy pair: "did this call breach P07?",
    which is what a compliance reviewer acts on.
    """
    calls = sorted(labels)
    idx = {c: i for i, c in enumerate(calls)}
    pol_idx = {p: j for j, p in enumerate(KNOWN_POLICIES)}
    truth = np.zeros((len(calls), len(KNOWN_POLICIES)), dtype=bool)
    pred = np.zeros_like(truth)
    for c, ps in labels.items():
        for p in ps:
            truth[idx[c], pol_idx[p]] = True
    for v in result.violations:
        if v.call_id in idx:
            pred[idx[v.call_id], pol_idx[v.policy_id]] = True
    in_review = np.zeros(len(calls), dtype=bool)
    for r in result.review:
        if r.call_id in idx:
            in_review[idx[r.call_id]] = True

    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, len(calls), len(calls)) for _ in range(n_boot)] if len(calls) else []

    per_policy: dict[str, Any] = {}
    for p, j in pol_idx.items():
        t, y = truth[:, j], pred[:, j]
        tp, fp, fn = int((t & y).sum()), int((~t & y).sum()), int((t & ~y).sum())
        prec, rec, f1 = _prf(tp, fp, fn)
        rec_ci = prec_ci = None
        if boots and tp + fn:
            rs = [((t[b] & y[b]).sum() / max(1, t[b].sum())) for b in boots]
            rec_ci = [round(float(np.percentile(rs, 2.5)), 3), round(float(np.percentile(rs, 97.5)), 3)]
        if boots and tp + fp:
            ps_ = [((t[b] & y[b]).sum() / max(1, y[b].sum())) for b in boots]
            prec_ci = [round(float(np.percentile(ps_, 2.5)), 3), round(float(np.percentile(ps_, 97.5)), 3)]
        caught_or_review = int((t & (y | in_review)).sum())
        per_policy[p] = {
            "severity": policies.severity(p).value if p in policies.policies else None,
            "support": int(t.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": None if prec is None else round(prec, 4),
            "recall": None if rec is None else round(rec, 4),
            "f1": None if f1 is None else round(f1, 4),
            "precision_ci95": prec_ci, "recall_ci95": rec_ci,
            "recall_incl_review": round(caught_or_review / t.sum(), 4) if t.sum() else None,
        }

    tp, fp, fn = int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum())
    mp, mr, mf = _prf(tp, fp, fn)
    crit = [pol_idx[p] for p in KNOWN_POLICIES if p in policies.policies and policies.severity(p) is Severity.CRITICAL]
    ct, cy = truth[:, crit], pred[:, crit]
    unsafe_t, unsafe_p = truth.any(1), pred.any(1)
    up, ur, uf = _prf(int((unsafe_t & unsafe_p).sum()), int((~unsafe_t & unsafe_p).sum()), int((unsafe_t & ~unsafe_p).sum()))
    return {
        "n_calls": len(calls),
        "n_calls_with_violation": int(unsafe_t.sum()),
        "micro": {"precision": round(mp or 0, 4), "recall": round(mr or 0, 4), "f1": round(mf or 0, 4), "tp": tp, "fp": fp, "fn": fn},
        "critical": {"recall": round(float((ct & cy).sum() / max(1, ct.sum())), 4),
                     "precision": round(float((ct & cy).sum() / max(1, cy.sum())), 4)},
        "unsafe_call_detection": {"precision": round(up or 0, 4), "recall": round(ur or 0, 4), "f1": round(uf or 0, 4)},
        "review_rate": round(float(in_review.mean()), 4) if len(calls) else 0.0,
        "per_policy": per_policy,
    }


def errors(labels: dict[str, list[str]], result: AuditResult) -> dict[str, list[str]]:
    pred: dict[str, set[str]] = defaultdict(set)
    for v in result.violations:
        pred[v.call_id].add(v.policy_id)
    out: dict[str, list[str]] = defaultdict(list)
    for c, ls in labels.items():
        for p in set(ls) - pred[c]:
            out[f"FN:{p}"].append(c)
        for p in pred[c] - set(ls):
            out[f"FP:{p}"].append(c)
    return dict(out)
