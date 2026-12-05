from __future__ import annotations

import pickle

from voiceguard.phrases import HOLDOUT, TRAIN
from voiceguard.tier2 import TextScorer, default_scorer


def test_train_and_holdout_banks_are_disjoint():
    for slot in set(TRAIN) & set(HOLDOUT):
        assert not set(TRAIN[slot]) & set(HOLDOUT[slot]), slot


def test_scores_are_deterministic():
    a, b = default_scorer(), TextScorer("train")
    t = "Some of our boys are in your area this evening, think about that."
    assert a("threat", t) == b("threat", t)


def test_threat_paraphrase_outranks_polite_firm_language():
    s = default_scorer()
    threat = s("threat", "Everyone at your office will hear about this unless you pay")
    polite = s("threat", "I understand, would a smaller instalment plan help you?")
    assert threat > polite


def test_distress_outranks_smalltalk():
    s = default_scorer()
    assert s("escalation", "my father died and I have nothing left") > s("escalation", "ok, send me the details")


def test_unknown_kind_and_empty_text_score_zero():
    s = default_scorer()
    assert s("nope", "anything") == 0.0 and s("threat", "   ") == 0.0


def test_scorer_is_picklable_for_process_pool():
    pickle.dumps(default_scorer)
