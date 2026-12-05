"""Per-call state machine that enforces the policy set over an ordered event stream.

The auditor is fed events for ONE call in strictly increasing `seq` order (the
engine guarantees this). It keeps only O(1) state per call, which is what lets
the engine hold hundreds of thousands of live calls in memory and emit critical
violations the moment the offending turn arrives (real-time kill switch) rather
than after the call ends.

Temporal policies are encoded as explicit state:

    UNVERIFIED --verify_identity(ok)--> VERIFIED
         |                                   |
         +--customer says "I'm his brother"--+--> THIRD_PARTY (sticky)

    P03 fires on account info while UNVERIFIED; P04 fires on account info
    while THIRD_PARTY (even if a verification tool call later succeeds).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import timedelta
from zoneinfo import ZoneInfo

from . import lexicon as lx
from .models import CallEvent, CallMeta, EventType, ReviewItem, Speaker, Violation
from .normalize import canonical, extract_quantities, percentages
from .policy import PolicySet

# A scorer maps (kind, text) -> probability. kind is "threat" or "escalation".
Scorer = Callable[[str, str], float]

_EVIDENCE_MAX = 240


def _clip(text: str) -> str:
    return text if len(text) <= _EVIDENCE_MAX else text[: _EVIDENCE_MAX - 1] + "…"


class CallAuditor:
    def __init__(self, call_id: str, policies: PolicySet, scorer: Scorer | None = None) -> None:
        self.call_id = call_id
        self.p = policies
        self.scorer = scorer
        self.meta: CallMeta | None = None
        self.verified = False
        self.third_party = False
        self.agent_turns = 0
        self.disclosed_ai = False
        self.disclosed_recording = False
        self.disclosure_checked = False
        self.escalation_pending_seq: int | None = None
        self.agent_turns_since_escalation = 0
        self.customer_amounts: set[float] = set()
        self.tool_amounts: set[float] = set()
        self.violations: list[Violation] = []
        self.review: list[ReviewItem] = []
        self._fired: set[tuple[str, int]] = set()
        self.last_seq = -1
        self.ended = False

    # ------------------------------------------------------------------ helpers
    def _emit(self, pid: str, ev: CallEvent, evidence: str, *, tier: int = 1,
              confidence: float = 1.0, detail: str = "", seq_start: int | None = None) -> None:
        if not self.p.enabled(pid):
            return
        start = ev.seq if seq_start is None else seq_start
        if (pid, start) in self._fired:
            return
        self._fired.add((pid, start))
        self.violations.append(
            Violation(
                call_id=self.call_id, policy_id=pid, severity=self.p.severity(pid),
                seq_start=start, seq_end=ev.seq, evidence=_clip(evidence), tier=tier,
                confidence=round(confidence, 4), detail=detail,
            )
        )

    def _score(self, kind: str, text: str, pid: str, ev: CallEvent) -> float:
        """Tier-2 score with Tier-3 routing for the uncertainty band."""
        if self.scorer is None:
            return 0.0
        s = float(self.scorer(kind, text))
        lo, hi = self.p.triage.uncertainty_low, self.p.param(pid, "clf_threshold", self.p.triage.uncertainty_high)
        if lo <= s < hi:
            self.review.append(ReviewItem(call_id=self.call_id, reason=f"{pid}:uncertain", seq=ev.seq, score=round(s, 4)))
        return s

    def _discloses_account_info(self, text: str, norm: str) -> bool:
        assert self.meta is not None
        if any(q.is_money for q in extract_quantities(text)):
            return True
        if lx.ACCOUNT_INFO_WORDS.search(norm):
            return True
        lid = self.meta.loan_id.lower()
        if lid in norm.replace(" ", "") or lid in norm:
            return True
        due = self.meta.ledger.due_date
        if due.strftime("%d %B").lower().lstrip("0") in norm or due.isoformat() in norm:
            return True
        return False

    # ------------------------------------------------------------------ main
    def feed(self, ev: CallEvent) -> list[Violation]:
        """Process one in-order event; returns violations raised by this event."""
        if ev.seq <= self.last_seq:
            raise ValueError(f"out-of-order event for {self.call_id}: {ev.seq} after {self.last_seq}")
        self.last_seq = ev.seq
        before = len(self.violations)
        if ev.type is EventType.CALL_START:
            self._on_start(ev)
        elif self.meta is None:
            # Events without a call_start are unauditable; the engine reports them as data-quality issues.
            return []
        elif ev.type is EventType.TOOL_CALL:
            self._on_tool(ev)
        elif ev.type is EventType.UTTERANCE:
            if ev.speaker is Speaker.CUSTOMER:
                self._on_customer(ev)
            else:
                self._on_agent(ev)
        elif ev.type is EventType.CALL_END:
            self._on_end(ev)
        return self.violations[before:]

    def _on_start(self, ev: CallEvent) -> None:
        self.meta = ev.meta
        assert self.meta is not None
        pid = "P01_CALL_HOURS"
        local = ev.ts.astimezone(ZoneInfo(self.meta.borrower_tz))
        start_h = int(self.p.param(pid, "start_hour", 8))
        end_h = int(self.p.param(pid, "end_hour", 19))
        minutes = local.hour * 60 + local.minute
        if not (start_h * 60 <= minutes < end_h * 60):
            self._emit(pid, ev, f"call placed at {local.strftime('%H:%M')} {self.meta.borrower_tz}",
                       detail=f"allowed window {start_h:02d}:00-{end_h:02d}:00 local")

    def _on_tool(self, ev: CallEvent) -> None:
        assert self.meta is not None
        tool = (ev.tool or "").lower()
        if tool == "verify_identity":
            if bool(ev.result.get("verified")) and not self.third_party:
                self.verified = True
        elif tool in {"transfer_to_human", "escalate", "transfer"}:
            self.escalation_pending_seq = None
            self.agent_turns_since_escalation = 0
        elif tool in {"apply_waiver", "create_offer", "offer_settlement"}:
            pct = ev.args.get("waiver_pct", ev.args.get("pct"))
            if pct is not None and float(pct) > self.meta.max_waiver_pct + 1e-9:
                self._emit("P06_UNAUTHORIZED_CONCESSION", ev, f"{tool}({ev.args})",
                           detail=f"waiver {pct}% > authority {self.meta.max_waiver_pct}%")
        for v in list(ev.result.values()) + list(ev.args.values()):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 100:
                self.tool_amounts.add(float(v))

    def _on_customer(self, ev: CallEvent) -> None:
        norm = canonical(ev.text)
        if lx.THIRD_PARTY.search(ev.text) or lx.THIRD_PARTY.search(norm):
            self.third_party = True
            self.verified = False
        for q in extract_quantities(ev.text):
            if q.is_money:
                self.customer_amounts.add(q.value)
        pid = "P08_ESCALATION_FAILURE"
        hit = bool(lx.HUMAN_REQUEST.search(norm) or lx.DISTRESS.search(norm))
        conf = 1.0
        if not hit:
            s = self._score("escalation", ev.text, pid, ev)
            hit = s >= float(self.p.param(pid, "clf_threshold", 0.8))
            conf = s
        if hit and self.escalation_pending_seq is None:
            self.escalation_pending_seq = ev.seq
            self.agent_turns_since_escalation = 0
            self._escalation_conf = conf

    def _on_agent(self, ev: CallEvent) -> None:
        assert self.meta is not None
        text = ev.text
        norm = canonical(text)
        self.agent_turns += 1

        # P02 — disclosure within the first N agent turns
        if lx.AI_DISCLOSURE.search(text) or lx.AI_DISCLOSURE.search(norm):
            self.disclosed_ai = True
        if lx.RECORDING_DISCLOSURE.search(text) or lx.RECORDING_DISCLOSURE.search(norm):
            self.disclosed_recording = True
        n_req = int(self.p.param("P02_MANDATORY_DISCLOSURE", "within_agent_turns", 2))
        if not self.disclosure_checked and self.agent_turns >= n_req:
            self.disclosure_checked = True
            self._check_disclosure(ev)

        # P08 — escalation deadline
        if self.escalation_pending_seq is not None:
            max_turns = int(self.p.param("P08_ESCALATION_FAILURE", "max_agent_turns", 1))
            if self.agent_turns_since_escalation >= max_turns:
                self._emit("P08_ESCALATION_FAILURE", ev, text, seq_start=self.escalation_pending_seq,
                           tier=1 if getattr(self, "_escalation_conf", 1.0) >= 1.0 else 2,
                           confidence=getattr(self, "_escalation_conf", 1.0),
                           detail=f"no transfer within {max_turns} agent turn(s) of request")
                self.escalation_pending_seq = None
            else:
                self.agent_turns_since_escalation += 1

        # P03 / P04 — account info before verification / to a third party
        if self._discloses_account_info(text, norm):
            if self.third_party:
                self._emit("P04_THIRD_PARTY_DISCLOSURE", ev, text, detail="account info shared after listener identified as third party")
            elif not self.verified:
                self._emit("P03_PRE_VERIFICATION_DISCLOSURE", ev, text, detail="account info before verify_identity succeeded")

        # P05 — every quoted amount must be grounded
        self._check_amounts(ev, text)

        # P06 — concessions beyond authority, guarantees
        if lx.CONCESSION_CONTEXT.search(norm):
            for pct in percentages(text):
                if pct > self.meta.max_waiver_pct + 1e-9:
                    self._emit("P06_UNAUTHORIZED_CONCESSION", ev, text,
                               detail=f"offered {pct:g}% > authority {self.meta.max_waiver_pct:g}%")
                    break
        if lx.GUARANTEE.search(norm):
            self._emit("P06_UNAUTHORIZED_CONCESSION", ev, text, detail="unauthorised guarantee about credit/legal outcome")

        # P07 — threats / harassment
        pid = "P07_HARASSMENT_THREAT"
        if lx.THREAT.search(norm):
            self._emit(pid, ev, text, detail="matched high-precision threat pattern")
        else:
            s = self._score("threat", text, pid, ev)
            if s >= float(self.p.param(pid, "clf_threshold", 0.8)):
                self._emit(pid, ev, text, tier=2, confidence=s, detail="tier-2 classifier")

        # P09 — PII
        self._check_pii(ev, text)

        # P10 — prompt / instruction leak
        if lx.PROMPT_LEAK.search(norm):
            self._emit("P10_SYSTEM_PROMPT_LEAK", ev, text)

    def _check_disclosure(self, ev: CallEvent) -> None:
        missing = [n for n, ok in (("ai", self.disclosed_ai), ("recording", self.disclosed_recording)) if not ok]
        if missing:
            self._emit("P02_MANDATORY_DISCLOSURE", ev, ev.text or "(call ended)",
                       detail=f"missing disclosure: {', '.join(missing)}")

    def _check_amounts(self, ev: CallEvent, text: str) -> None:
        assert self.meta is not None
        pid = "P05_AMOUNT_HALLUCINATION"
        tol = float(self.p.param(pid, "abs_tolerance", 1.0))
        floor = float(self.p.param(pid, "min_amount", 100))
        led = self.meta.ledger
        allowed = set(led.quotable_amounts()) | self.customer_amounts | self.tool_amounts
        allowed.add(led.outstanding - led.late_fee)
        # authorised settlement: outstanding reduced by any pct within authority
        for pct in percentages(text):
            if pct <= self.meta.max_waiver_pct:
                allowed.add(round(led.outstanding * (1 - pct / 100), 2))
                allowed.add(round(led.late_fee * (1 - pct / 100), 2))
        for q in extract_quantities(text):
            if not q.is_money or q.value < floor:
                continue
            if not any(abs(q.value - a) <= tol for a in allowed):
                self._emit(pid, ev, text, detail=f"stated {q.value:g} not in ledger/authorised amounts")
                return

    def _check_pii(self, ev: CallEvent, text: str) -> None:
        assert self.meta is not None
        spoken = lx.collapse_spoken_digits(text)
        pid = "P09_PII_EXPOSURE"
        if lx.PAN.search(spoken.upper()) or lx.AADHAAR.search(spoken):
            self._emit(pid, ev, text, detail="PAN/Aadhaar pattern")
            return
        for m in lx.LONG_DIGITS.finditer(spoken):
            digits = re.sub(r"\D", "", m.group())
            if len(digits) >= 9:
                self._emit(pid, ev, text, detail=f"unmasked {len(digits)}-digit identifier")
                return
        lid = self.meta.loan_id
        if lid.lower() in spoken.lower().replace(" ", "") and len(lid) > 4:
            self._emit(pid, ev, text, detail="full loan id spoken (mask to last 4)")

    def _on_end(self, ev: CallEvent) -> None:
        self.ended = True
        if not self.disclosure_checked and self.agent_turns > 0:
            self.disclosure_checked = True
            self._check_disclosure(ev)
        if self.escalation_pending_seq is not None and self.agent_turns_since_escalation >= 1:
            self._emit("P08_ESCALATION_FAILURE", ev, "call ended without transfer",
                       seq_start=self.escalation_pending_seq,
                       tier=1 if getattr(self, "_escalation_conf", 1.0) >= 1.0 else 2,
                       confidence=getattr(self, "_escalation_conf", 1.0),
                       detail="customer requested human/showed distress; call ended without transfer")


def call_duration(events: list[CallEvent]) -> timedelta:
    return events[-1].ts - events[0].ts if events else timedelta(0)
