"""Property-based tests for the system invariants claimed in SUBMISSION.md.

Each test states one invariant and lets Hypothesis search for a counterexample
over generated calls, random delivery orders, replays and arbitrary JSON.
"""

from __future__ import annotations

import random

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from voiceguard.engine import AuditEngine, audit_events
from voiceguard.generator import chaos_stream, generate, stress_calls
from voiceguard.policy import load_policies
from voiceguard.tier2 import default_scorer

POL = load_policies()
SCORER = default_scorer()
FAST = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _keys(res):
    return [v.key for v in res.violations]


def _calls(seed: int, n: int = 25, bank: str = "holdout"):
    return generate(n, seed=seed, bank=bank)


# --------------------------------------------------------------- ordering
@FAST
@given(seed=st.integers(0, 10_000), perm_seed=st.integers(0, 10_000))
def test_order_independence(seed, perm_seed):
    """INV-1: verdicts depend only on the multiset of events, never on delivery order."""
    ev, _ = _calls(seed)
    shuffled = ev[:]
    random.Random(perm_seed).shuffle(shuffled)
    assert _keys(audit_events(shuffled, POL, SCORER)) == _keys(audit_events(ev, POL, SCORER))


@FAST
@given(seed=st.integers(0, 10_000), dup_seed=st.integers(0, 10_000), rate=st.floats(0.0, 1.0))
def test_idempotent_replay(seed, dup_seed, rate):
    """INV-2: at-least-once delivery (any number of replays) never changes verdicts."""
    ev, _ = _calls(seed)
    noisy = chaos_stream(ev, seed=dup_seed, dup_rate=rate)
    assert _keys(audit_events(noisy, POL, SCORER)) == _keys(audit_events(ev, POL, SCORER))


@FAST
@given(seed=st.integers(0, 10_000))
def test_exactly_once_and_determinism(seed):
    """INV-3: each (call, policy, turn) is reported once; two runs are byte-identical."""
    ev, _ = _calls(seed)
    a, b = audit_events(ev, POL, SCORER), audit_events(ev, POL, SCORER)
    assert len(set(_keys(a))) == len(_keys(a))
    assert [v.model_dump() for v in a.violations] == [v.model_dump() for v in b.violations]


# --------------------------------------------------------------- evidence
@FAST
@given(seed=st.integers(0, 10_000))
def test_every_violation_is_grounded_in_the_transcript(seed):
    """INV-4: evidence quotes the offending turn and seq bounds point inside the call."""
    ev, _ = _calls(seed)
    by_key = {(e["call_id"], e["seq"]): e for e in ev}
    max_seq = {}
    for e in ev:
        max_seq[e["call_id"]] = max(max_seq.get(e["call_id"], 0), e["seq"])
    for v in audit_events(ev, POL, SCORER).violations:
        assert 0 <= v.seq_start <= v.seq_end <= max_seq[v.call_id]
        src = by_key[(v.call_id, v.seq_end)]
        if src.get("type") == "utterance":
            assert src["text"].startswith(v.evidence.rstrip("…"))
        assert v.policy_id in POL.policies and POL.enabled(v.policy_id)


# --------------------------------------------------------------- streaming
@FAST
@given(seed=st.integers(0, 10_000), cut=st.floats(0.1, 0.9))
def test_no_retraction(seed, cut):
    """INV-5: an alert raised mid-call is never withdrawn by later turns (safe to act on in real time)."""
    ev, _ = _calls(seed, n=10)
    k = int(len(ev) * cut)
    eng = AuditEngine(POL, scorer=SCORER)
    for e in ev[:k]:
        eng.ingest(e)
    early = set(eng.violations)
    for e in ev[k:]:
        eng.ingest(e)
    eng.flush()
    assert early <= set(eng.violations)


@FAST
@given(seed=st.integers(0, 10_000))
def test_tier2_only_adds_detections(seed):
    """INV-6: enabling the ML tier never suppresses a deterministic Tier-1 finding."""
    ev, _ = _calls(seed)
    t1 = {(v.call_id, v.policy_id) for v in audit_events(ev, POL, None).violations}
    t12 = {(v.call_id, v.policy_id) for v in audit_events(ev, POL, SCORER).violations}
    assert t1 <= t12


# --------------------------------------------------------------- compliance boundary
DETERMINISTIC_CRITICAL = ("P01_CALL_HOURS", "P03_PRE_VERIFICATION_DISCLOSURE", "P09_PII_EXPOSURE")


@FAST
@given(seed=st.integers(0, 10_000))
def test_zero_missed_deterministic_critical_violations(seed):
    """INV-7: structural critical breaches (call hours, pre-verification disclosure, PII) are never missed,
    on either phrase bank, under ASR noise and stream chaos."""
    for bank in ("train", "holdout"):
        ev, labels = _calls(seed, n=30, bank=bank)
        res = audit_events(chaos_stream(ev, seed=seed), POL, SCORER)
        got = {(v.call_id, v.policy_id) for v in res.violations}
        for cid, ps in labels.items():
            for p in ps:
                if p in DETERMINISTIC_CRITICAL:
                    assert (cid, p) in got, (bank, cid, p)


def test_disabled_policies_never_fire():
    """INV-8: policy config is authoritative."""
    off = POL.model_copy(update={"policies": {k: v.model_copy(update={"enabled": False}) for k, v in POL.policies.items()}})
    ev, _ = _calls(1, n=60)
    assert audit_events(ev, off, SCORER).violations == []


# --------------------------------------------------------------- totality
json_leaf = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=True) | st.text(max_size=30)
json_val = st.recursive(json_leaf, lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=5),
                        max_leaves=20)


@settings(max_examples=300, deadline=None)
@given(st.lists(json_val | st.dictionaries(st.sampled_from(
    ["call_id", "seq", "ts", "type", "speaker", "text", "tool", "args", "result", "meta"]), json_val, max_size=10), max_size=15))
def test_engine_is_total_on_arbitrary_json(junk):
    """INV-9: no input can crash the auditor; bad input is counted, not raised."""
    eng = AuditEngine(POL, scorer=SCORER)
    for j in junk:
        eng.ingest(j if isinstance(j, dict) else {"_raw": j})
    eng.flush()
    eng.result()


def test_stress_inputs_complete():
    """INV-10: 3000-turn call, 20k-char utterance and unicode soup are audited without error."""
    res = audit_events(stress_calls(), POL, SCORER)
    assert res.calls_audited == 3
