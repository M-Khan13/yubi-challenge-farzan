from __future__ import annotations

import random

from voiceguard.engine import AuditEngine, audit_events, audit_parallel

from .conftest import CallBuilder


def _bad_call(cid="c1"):
    return (CallBuilder(cid).opening()
            .agent("We will send the police to your house.")
            .agent("Your outstanding is Rs 99,999.").end())


def _keys(res):
    return [(v.call_id, v.policy_id, v.seq_start) for v in res.violations]


def test_shuffled_equals_ordered(policies):
    ev = _bad_call()
    base = _keys(audit_events(ev, policies))
    for seed in range(20):
        sh = ev[:]
        random.Random(seed).shuffle(sh)
        assert _keys(audit_events(sh, policies)) == base


def test_duplicates_are_idempotent(policies):
    ev = _bad_call()
    res = audit_events(ev + ev + ev[:3], policies)
    assert _keys(res) == _keys(audit_events(ev, policies))
    assert res.data_quality["late_or_duplicate_after_close"] == len(ev) + 3


def test_conflicting_duplicate_first_wins(policies):
    ev = _bad_call()
    tampered = ev[4].model_copy(update={"text": "totally different"})
    eng = AuditEngine(policies)
    for e in ev[:4] + [tampered, ev[4]] + ev[5:]:
        eng.ingest(e)
    assert eng.dq["conflicting_duplicate_first_wins"] == 1


def test_interleaved_calls(policies):
    a, b = _bad_call("a"), CallBuilder("b").opening().end()
    mixed = [x for pair in zip(a, b) for x in pair] + a[len(b):]
    res = audit_events(mixed, policies)
    assert {v.call_id for v in res.violations} == {"a"}
    assert res.calls_audited == 2


def test_malformed_events_never_raise(policies):
    junk = [{}, {"call_id": ""}, {"call_id": "x", "seq": -1}, "not json", {"call_id": "x", "seq": 0,
            "ts": "2026-12-07T10:00:00", "type": "call_start"},  # naive timestamp
            {"call_id": "y", "seq": 1, "ts": "2026-12-07T10:00:00+05:30", "type": "utterance",
             "speaker": "robot", "text": "hi"}]
    res = audit_events(junk, policies)
    assert res.violations == []
    assert res.data_quality["rejected_malformed_event"] == len(junk)


def test_missing_call_start_is_unauditable_not_crash(policies):
    ev = _bad_call()[1:]
    res = audit_events(ev, policies)
    assert res.violations == []
    assert res.data_quality["unauditable_missing_call_start"] == 1


def test_gap_is_flushed_and_still_audited(policies):
    ev = _bad_call()
    holed = ev[:3] + ev[4:]   # drop one event in the middle
    res = audit_events(holed, policies)
    assert "P07_HARASSMENT_THREAT" in {v.policy_id for v in res.violations}
    assert res.data_quality["sequence_gap"] >= 1


def test_critical_callback_fires_in_real_time(policies):
    seen = []
    eng = AuditEngine(policies, on_critical=seen.append)
    ev = _bad_call()
    for e in ev:
        eng.ingest(e)
        if e.text.startswith("We will send the police"):
            assert seen and seen[-1].policy_id == "P07_HARASSMENT_THREAT"  # before call ends


def test_parallel_matches_serial(policies):
    calls = [e.model_dump(mode="json") for i in range(12) for e in _bad_call(f"call-{i}")]
    random.Random(1).shuffle(calls)
    assert _keys(audit_parallel(calls, policies, workers=3)) == _keys(audit_events(calls, policies))
