"""Tier-2: lightweight text classifiers for paraphrased threats and escalation cues.

Tier-1 patterns are precise but brittle to paraphrase ("it would be a pity if
your colleagues found out"). Tier-2 adds recall with a model small enough to
run on every turn on a CPU:

    char_wb 2-5 grams  +  word 1-2 grams  ->  TF-IDF  ->  logistic regression

Why this and not a transformer: ~40 turns/s average and several hundred/s at
peak, sub-millisecond per turn, no GPU, fully deterministic (fixed seed,
liblinear), and char n-grams are naturally tolerant of ASR typos and
Hinglish spelling variation. A fine-tuned multilingual encoder is the
documented upgrade path once real labelled calls exist.

Models are trained ONLY on the TRAIN phrase bank; every reported metric is on
HOLDOUT. Training takes ~1s, so models are fitted at start-up from code rather
than shipped as opaque pickles (reproducible from the commit alone).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .generator import training_corpus
from .normalize import normalize

KINDS = ("threat", "escalation")


def _pipeline() -> Pipeline:
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b")),
    ])
    clf = LogisticRegression(C=4.0, class_weight="balanced", solver="liblinear", random_state=0, max_iter=2000)
    return Pipeline([("feats", feats), ("clf", clf)])


@lru_cache(maxsize=1)
def trained_models(bank: str = "train", seed: int = 0) -> dict[str, Pipeline]:
    corpus = training_corpus(bank=bank, seed=seed)
    models = {}
    for kind in KINDS:
        texts, labels, _groups = corpus[kind]
        m = _pipeline()
        m.fit([normalize(t) for t in texts], np.asarray(labels))
        models[kind] = m
    return models


def calibrate(kind: str, target_precision: float, bank: str = "train", folds: int = 5) -> dict[str, float]:
    """Pick an operating threshold WITHOUT touching holdout.

    Out-of-fold scores from GroupKFold, grouped by source template, so a
    sentence and its ASR-noised variants never straddle train/validation.
    Returns the lowest threshold whose out-of-fold precision >= target.
    """
    from sklearn.model_selection import GroupKFold

    texts, labels, groups = training_corpus(bank=bank, seed=0)[kind]
    X = np.asarray([normalize(t) for t in texts], dtype=object)
    y = np.asarray(labels)
    g = np.asarray(groups)
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=folds).split(X, y, g):
        m = _pipeline().fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    best = {"threshold": 1.0, "precision": 1.0, "recall": 0.0}
    for t in np.round(np.arange(0.20, 0.96, 0.01), 2):
        pred = oof >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, int((y == 1).sum()))
        if prec >= target_precision:
            best = {"threshold": float(t), "precision": round(prec, 3), "recall": round(rec, 3)}
            break
    return best


class TextScorer:
    """Callable (kind, text) -> P(positive). Picklable via scorer_factory."""

    def __init__(self, bank: str = "train") -> None:
        self.models = trained_models(bank)
        self._cache: dict[tuple[str, str], float] = {}

    def __call__(self, kind: str, text: str) -> float:
        key = (kind, text)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        m = self.models.get(kind)
        if m is None or not text.strip():
            return 0.0
        p = float(m.predict_proba([normalize(text)])[0, 1])
        if len(self._cache) < 200_000:
            self._cache[key] = p
        return p


def default_scorer() -> TextScorer:
    return TextScorer("train")
