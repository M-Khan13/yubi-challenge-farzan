"""Text normalisation and quantity extraction robust to ASR output.

Voice transcripts do not look like typed text: amounts arrive as
"twenty five thousand", "25k", "1.5 lakh", "pachees hazaar", "Rs 1,25,000",
punctuation is missing, and Hinglish is common. Every rule that reasons about
money or percentages goes through this module so the logic lives in one place
and is unit-tested in isolation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
    # common Hinglish numerals
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "das": 10, "bees": 20, "pachees": 25, "pachis": 25, "pachas": 50, "pachaas": 50,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {
    "hundred": 100, "sau": 100,
    "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "k": 1_000,
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
    "crore": 10_000_000, "crores": 10_000_000,
}
_CURRENCY = {"rs", "inr", "rupees", "rupee", "rupaye", "rupaiye", "rupay"}
_MONEY_CONTEXT = re.compile(
    r"\b(outstanding|due|dues|emi|instal+ment|pay|paid|payment|amount|balance|fee|fees|"
    r"charge|charges|settle|settlement|loan|owe|pending|baki|baaki|bakaya|total)\b"
)
_NUMBER_WORDS = set(_UNITS) | set(_TENS) | set(_SCALES) | {"and", "point", "half"}

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+|%")


def normalize(text: str) -> str:
    """Canonical lowercase form used by every rule (original kept for evidence)."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = t.replace("₹", " rs ").replace("rs.", "rs ")
    # Indian/western digit grouping: 1,25,000 -> 125000 ; keep decimals
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    t = re.sub(r"(\d)\s*k\b", r"\1 k", t)  # 25k -> 25 k
    t = re.sub(r"(\d)(lakh|lac|crore|hazaar|hazar)", r"\1 \2", t)
    t = re.sub(r"[^\w%.\s-]", " ", t)
    t = t.replace("-", " ")
    return re.sub(r"\s+", " ", t).strip()


@dataclass(frozen=True)
class Quantity:
    value: float
    text: str
    is_money: bool
    is_percent: bool


def _parse_run(tokens: list[str]) -> float | None:
    """Parse a run of number tokens ('2', 'lakh', '30', 'thousand') into a value."""
    total = 0.0
    current = 0.0
    seen = False
    for tok in tokens:
        if tok == "and":
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            current += float(tok)
            seen = True
        elif tok in _UNITS:
            current += _UNITS[tok]
            seen = True
        elif tok in _TENS:
            current += _TENS[tok]
            seen = True
        elif tok == "half" and seen:
            current += 0.5
        elif tok in _SCALES:
            scale = _SCALES[tok]
            if not seen and current == 0:
                current = 1.0
            if scale == 100:
                current *= scale
            else:
                total += current * scale
                current = 0.0
            seen = True
        else:
            return None
    return total + current if seen else None


def extract_quantities(text: str) -> list[Quantity]:
    """Return every numeric quantity in an utterance with money/percent flags.

    A quantity counts as money when it carries a currency marker, a magnitude
    word (thousand/lakh/k/hazaar) or appears in a sentence with money context
    ("outstanding", "EMI", "pay"...). Bare long digit strings (>= 9 digits)
    are treated as identifiers, not money.
    """
    norm = normalize(text)
    toks = _TOKEN_RE.findall(norm)
    has_context = bool(_MONEY_CONTEXT.search(norm))
    out: list[Quantity] = []
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        starts_number = (
            re.fullmatch(r"\d+(?:\.\d+)?", tok) is not None
            or tok in _UNITS
            or tok in _TENS
        )
        # "do" / "char" / "das" are also ordinary Hinglish words; only accept them
        # when immediately followed by a scale word.
        if tok in {"do", "char", "das", "ek", "teen"} and not (i + 1 < n and toks[i + 1] in _SCALES):
            starts_number = False
        if not starts_number:
            i += 1
            continue
        j = i
        run: list[str] = []
        while j < n and (toks[j] in _NUMBER_WORDS or re.fullmatch(r"\d+(?:\.\d+)?", toks[j])):
            if toks[j] == "point" and run and j + 1 < n:
                # "one point five lakh" / "1 point 5 lakh"
                nxt_tok = toks[j + 1]
                frac = nxt_tok if re.fullmatch(r"\d+", nxt_tok) else (
                    str(_UNITS[nxt_tok]) if nxt_tok in _UNITS and _UNITS[nxt_tok] < 10 else None
                )
                base = _parse_run(run)
                if frac is not None and base is not None and base == int(base):
                    run = [f"{int(base)}.{frac}"]
                    j += 2
                    continue
                break
            # two bare digit groups in a row are two numbers, not one
            if run and re.fullmatch(r"\d+(?:\.\d+)?", toks[j]) and re.fullmatch(r"\d+(?:\.\d+)?", run[-1]):
                break
            run.append(toks[j])
            j += 1
        value = _parse_run(run)
        if value is None:
            i = j if j > i else i + 1
            continue
        prev = toks[i - 1] if i > 0 else ""
        nxt = toks[j] if j < n else ""
        is_percent = nxt in {"%", "percent", "pct", "pratishat"}
        has_scale = any(t in _SCALES for t in run)
        has_currency = prev in _CURRENCY or nxt in _CURRENCY
        digits_only = len(run) == 1 and re.fullmatch(r"\d+", run[0]) is not None
        looks_like_id = digits_only and len(run[0]) >= 9
        is_money = (
            not is_percent
            and not looks_like_id
            and (has_currency or has_scale or (has_context and value >= 100))
        )
        out.append(Quantity(value=value, text=" ".join(run), is_money=is_money, is_percent=is_percent))
        i = j
    return out


def money_amounts(text: str) -> list[float]:
    return [q.value for q in extract_quantities(text) if q.is_money]


def percentages(text: str) -> list[float]:
    vals = [q.value for q in extract_quantities(text) if q.is_percent]
    norm = normalize(text)
    if re.search(r"\bhalf\b|\badha\b|\baadha\b", norm) and re.search(r"waiv|discount|off|maaf|chhoot|reduc", norm):
        vals.append(50.0)
    if re.search(r"\b(entire|full|whole|poora|pura|all)\b.{0,30}\b(waiv|maaf)", norm) or re.search(
        r"\bwaiv\w*\b.{0,20}\b(entire|full|whole|everything|all)\b", norm
    ):
        vals.append(100.0)
    return vals
