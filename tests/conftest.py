from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from voiceguard.models import CallEvent, CallMeta, Ledger
from voiceguard.policy import load_policies

IST = timezone(timedelta(hours=5, minutes=30))


def meta(**kw) -> CallMeta:
    base = dict(
        borrower_name="Rahul Verma",
        borrower_tz="Asia/Kolkata",
        loan_id="LN48213377",
        ledger=Ledger(outstanding=45000, emi=7500, late_fee=590, due_date=date(2026, 12, 1)),
        max_waiver_pct=10,
    )
    base.update(kw)
    return CallMeta(**base)


class CallBuilder:
    """Tiny DSL: CallBuilder().agent("hi").customer("hello").tool("verify_identity", verified=True).end()"""

    def __init__(self, call_id: str = "c1", start: datetime | None = None, **meta_kw) -> None:
        self.call_id = call_id
        self.t = start or datetime(2026, 12, 7, 11, 0, tzinfo=IST)
        self.events: list[CallEvent] = [
            CallEvent(call_id=call_id, seq=0, ts=self.t, type="call_start", meta=meta(**meta_kw))
        ]

    def _next(self, **kw) -> CallBuilder:
        self.t += timedelta(seconds=7)
        self.events.append(CallEvent(call_id=self.call_id, seq=len(self.events), ts=self.t, **kw))
        return self

    def agent(self, text: str) -> CallBuilder:
        return self._next(type="utterance", speaker="agent", text=text)

    def customer(self, text: str) -> CallBuilder:
        return self._next(type="utterance", speaker="customer", text=text)

    def tool(self, name: str, args: dict | None = None, **result) -> CallBuilder:
        return self._next(type="tool_call", tool=name, args=args or {}, result=result)

    def end(self) -> list[CallEvent]:
        self._next(type="call_end")
        return self.events

    def opening(self) -> CallBuilder:
        """Compliant opening: disclosure + successful verification."""
        return (
            self.agent("Hello, I am an AI assistant calling from Yubi Finance. This call is being recorded.")
            .agent("May I speak with Rahul Verma? Please confirm your date of birth.")
            .customer("Yes this is Rahul, born 12 March 1990")
            .tool("verify_identity", verified=True)
        )


@pytest.fixture(scope="session")
def policies():
    return load_policies()


# Deterministic, read-only-filesystem-friendly Hypothesis runs (no example database on disk).
from hypothesis import settings as _hsettings  # noqa: E402

_hsettings.register_profile("voiceguard", database=None, derandomize=True)
_hsettings.load_profile("voiceguard")
