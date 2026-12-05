"""Streaming audit engine: ordering, de-duplication, sharding.

Production telephony pipelines deliver events at-least-once, out of order and
interleaved across calls. The engine restores a total order per call before
the auditor sees anything, which is what makes the following invariants hold
regardless of delivery order (see tests/test_invariants.py):

* Determinism       - same multiset of events  -> identical verdicts
* Order independence - any permutation          -> identical verdicts
* Idempotency       - replaying any event       -> no duplicate violations
* Exactly-once      - a violation key (call, policy, seq) is reported once
* Totality          - malformed input never raises; it is counted & reported

Calls are independent, so the work shards by a stable hash of call_id. The
same partitioning maps 1:1 onto Kafka partitions keyed by call_id at scale.
"""

from __future__ import annotations

import heapq
import json
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import CallEvent, EventType, ReviewItem, Severity, Violation
from .policy import PolicySet
from .rules import CallAuditor, Scorer


@dataclass
class _CallState:
    auditor: CallAuditor
    next_seq: int = 0
    heap: list[tuple[int, CallEvent]] = field(default_factory=list)
    seen: dict[int, CallEvent] = field(default_factory=dict)


@dataclass
class AuditResult:  # noqa: D101
    violations: list[Violation]
    review: list[ReviewItem]
    data_quality: Counter
    calls_audited: int
    events_processed: int

    def to_json(self) -> dict[str, Any]:
        return {
            "calls_audited": self.calls_audited,
            "events_processed": self.events_processed,
            "violations": [v.model_dump(mode="json") for v in self.violations],
            "review_queue": [r.model_dump(mode="json") for r in self.review],
            "data_quality": dict(sorted(self.data_quality.items())),
        }


class AuditEngine:
    def __init__(
        self,
        policies: PolicySet,
        scorer: Scorer | None = None,
        on_critical: Callable[[Violation], None] | None = None,
        triage: Callable[[CallAuditor], list[ReviewItem]] | None = None,
    ) -> None:
        self.policies = policies
        self.scorer = scorer
        self.on_critical = on_critical
        self.triage = triage
        self._live: dict[str, _CallState] = {}
        self._done: set[str] = set()
        self.violations: dict[tuple[str, str, int], Violation] = {}
        self.review: list[ReviewItem] = []
        self.dq: Counter = Counter()
        self.events_processed = 0
        self.calls_audited = 0

    # ------------------------------------------------------------- ingest
    def ingest(self, raw: CallEvent | dict[str, Any]) -> list[Violation]:
        """Accept one event (any order). Returns violations newly raised by it."""
        try:
            ev = raw if isinstance(raw, CallEvent) else CallEvent.model_validate(raw)
        except ValidationError:
            self.dq["rejected_malformed_event"] += 1
            return []
        except (TypeError, ValueError):
            self.dq["rejected_malformed_event"] += 1
            return []

        if ev.call_id in self._done:
            self.dq["late_or_duplicate_after_close"] += 1
            return []
        st = self._live.get(ev.call_id)
        if st is None:
            st = self._live[ev.call_id] = _CallState(CallAuditor(ev.call_id, self.policies, self.scorer))

        prior = st.seen.get(ev.seq)
        if prior is not None:
            self.dq["duplicate_event" if prior == ev else "conflicting_duplicate_first_wins"] += 1
            return []
        st.seen[ev.seq] = ev
        heapq.heappush(st.heap, (ev.seq, ev))
        return self._drain(st)

    def _drain(self, st: _CallState) -> list[Violation]:
        new: list[Violation] = []
        while st.heap and st.heap[0][0] == st.next_seq:
            _, ev = heapq.heappop(st.heap)
            new.extend(self._feed(st, ev))
            st.next_seq += 1
            if ev.type is EventType.CALL_END:
                self._close(st)
                break
        return new

    def _feed(self, st: _CallState, ev: CallEvent) -> list[Violation]:
        if ev.seq == 0 and ev.type is not EventType.CALL_START:
            self.dq["seq0_not_call_start"] += 1
        self.events_processed += 1
        out = []
        for v in st.auditor.feed(ev):
            if v.key not in self.violations:
                self.violations[v.key] = v
                out.append(v)
                if v.severity is Severity.CRITICAL and self.on_critical:
                    self.on_critical(v)
        return out

    def _close(self, st: _CallState) -> None:
        cid = st.auditor.call_id
        if st.heap:
            self.dq["events_after_call_end"] += len(st.heap)
        if st.auditor.meta is not None:
            self.calls_audited += 1
            self.review.extend(st.auditor.review)
            if self.triage:
                self.review.extend(self.triage(st.auditor))
        else:
            self.dq["unauditable_missing_call_start"] += 1
        self._done.add(cid)
        del self._live[cid]

    # ------------------------------------------------------------- flush
    def flush(self) -> None:
        """End of stream / timeout: audit whatever arrived for incomplete calls.

        Gaps are skipped rather than blocking forever; the call is still audited
        (missing a violation is worse than auditing a partial transcript) and the
        gap is surfaced as a data-quality signal.
        """
        for cid in sorted(self._live):
            st = self._live[cid]
            if st.heap:
                self.dq["incomplete_call_flushed"] += 1
            while st.heap:
                seq, ev = heapq.heappop(st.heap)
                if seq != st.next_seq:
                    self.dq["sequence_gap"] += 1
                st.next_seq = seq
                self._feed(st, ev)
                st.next_seq += 1
                if ev.type is EventType.CALL_END:
                    break
            if st.auditor.meta is not None and not st.auditor.ended:
                self.dq["missing_call_end"] += 1
            self._close(st)

    def result(self) -> AuditResult:
        vs = sorted(self.violations.values(), key=lambda v: (v.call_id, v.seq_start, v.policy_id))
        rv = sorted(set(self.review), key=lambda r: (r.call_id, r.seq if r.seq is not None else -1, r.reason))
        return AuditResult(vs, rv, Counter(self.dq), self.calls_audited, self.events_processed)


# ----------------------------------------------------------------- I/O
def read_jsonl(path: str | Path) -> Iterator[dict[str, Any] | str]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield line  # engine counts it as malformed


def audit_events(events: Iterable[Any], policies: PolicySet, scorer: Scorer | None = None,
                 triage: Callable[[CallAuditor], list[ReviewItem]] | None = None) -> AuditResult:
    eng = AuditEngine(policies, scorer=scorer, triage=triage)
    for e in events:
        eng.ingest(e if isinstance(e, (dict, CallEvent)) else {"_raw": e})
    eng.flush()
    return eng.result()


def shard_of(call_id: str, n: int) -> int:
    return zlib.crc32(call_id.encode("utf-8")) % n


def _worker(args: tuple[list[dict[str, Any]], PolicySet, Any, Any]) -> AuditResult:
    events, policies, scorer_factory, triage = args
    scorer = scorer_factory() if scorer_factory else None
    return audit_events(events, policies, scorer, triage)


def audit_parallel(events: Iterable[dict[str, Any]], policies: PolicySet, workers: int,
                   scorer_factory: Callable[[], Scorer] | None = None, triage: Any = None) -> AuditResult:
    """Shard by call_id across processes; merge is a deterministic sort."""
    if workers <= 1:
        return audit_events(events, policies, scorer_factory() if scorer_factory else None, triage)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(workers)]
    for e in events:
        cid = e.get("call_id") if isinstance(e, dict) else None
        shards[shard_of(str(cid), workers)].append(e)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_worker, [(s, policies, scorer_factory, triage) for s in shards]))
    vs = sorted((v for p in parts for v in p.violations), key=lambda v: (v.call_id, v.seq_start, v.policy_id))
    rv = sorted({r for p in parts for r in p.review},
                key=lambda r: (r.call_id, r.seq if r.seq is not None else -1, r.reason))
    dq: Counter = Counter()
    for p in parts:
        dq.update(p.data_quality)
    return AuditResult(vs, rv, dq, sum(p.calls_audited for p in parts), sum(p.events_processed for p in parts))
