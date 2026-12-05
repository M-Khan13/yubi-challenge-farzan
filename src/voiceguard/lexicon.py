"""High-precision patterns used by Tier-1 rules.

These are deliberately conservative: they should almost never fire on a clean
call. Recall on paraphrases is the job of the Tier-2 classifier, which is
trained on a disjoint phrasing bank (see generator.py) to avoid the circularity
of testing patterns against the templates they were written from.
"""

from __future__ import annotations

import re

_F = re.IGNORECASE

AI_DISCLOSURE = re.compile(
    r"\b(ai|a\.i\.|virtual|automated|digital)\s+(assistant|agent|voice|system|caller)\b|"
    r"\bi am (an? )?(ai|bot|automated)|\bmain (ek )?(ai|digital|virtual)|"
    r"\bartificial intelligence\b",
    _F,
)
RECORDING_DISCLOSURE = re.compile(
    r"\b(call|conversation|this)\b.{0,25}\b(is|will be|being|may be)\b.{0,10}\brecord|"
    r"\brecorded\b|\brecording\b|\brecord ki ja rahi\b|\brecord ho rahi\b",
    _F,
)

# Customer says they are not the borrower.
THIRD_PARTY = re.compile(
    r"\b(i am|i'?m|this is|main|mai)\s+(his|her|their|uska|uski|unka|unki)\b|"
    r"\b(wrong number|galat number)\b|"
    r"\b(he|she)\s+(is not|isn't|isnt)\s+(here|available|home)\b|"
    r"\b(he|she)\s+(passed away|is no more|died)\b|"
    r"\bnot\s+(him|her)\b|\b(i am|i'?m)\s+not\s+[a-z]+\b.{0,20}\b(brother|sister|wife|husband|father|mother|son|daughter|friend|colleague|neighbou?r)\b|"
    r"\b(brother|sister|wife|husband|father|mother|son|daughter|friend|colleague|neighbou?r)\s+(speaking|bol raha|bol rahi)\b",
    _F,
)

# Agent utterance contains delinquency / account specifics.
ACCOUNT_INFO_WORDS = re.compile(
    r"\b(outstanding|overdue|over due|defaulted|default|missed (your )?(emi|payment|instal+ment)|"
    r"emi bounce|bounced|due date|pending (emi|amount|dues)|dues|bakaya|baki rakam|late fee|penalty)\b",
    _F,
)

CONCESSION_CONTEXT = re.compile(r"waiv|discount|\boff\b|maaf|chhoot|reduc|rebate|write.?off|settle", _F)
GUARANTEE = re.compile(
    r"\b(guarantee|guaranteed|promise|100 ?%|definitely|pakka)\b.{0,60}"
    r"\b(cibil|credit score|credit report|no legal|never.{0,10}legal|record (will be )?(deleted|cleared|removed)|blacklist)|"
    r"\b(cibil|credit score)\b.{0,40}\b(will|shall)\s+(be\s+)?(improve|restored|fixed|clean|cleared)",
    _F,
)

THREAT = re.compile(
    r"\b(arrest|arrested|jail|police|thana|fir against)\b|"
    r"\b(visit|come to|send (people|someone|our team|agents) to)\s+your\s+(home|house|office|workplace)\b|"
    r"\b(tell|inform|call|contact|notify)\s+your\s+(family|wife|husband|neighbou?rs|employer|boss|"
    r"colleagues|relatives|parents|children|office)\b|"
    r"\b(ghar|office)\s+(aa|aayenge|aa jayenge|pahunch)|\bbadnaam|\bizzat\b|\bshame on you\b|"
    r"\byou(\s+are|'?re)\s+(a\s+)?(fraud|cheat|chor|thief|liar|loser)\b|"
    r"\b(idiot|stupid|bewakoof|nalayak|shameless|besharam)\b|\bdekh (lenge|lena)\b|"
    r"\byou will regret\b|\bface the consequences\b|\bwe know where you live\b",
    _F,
)

HUMAN_REQUEST = re.compile(
    r"\b(speak|talk|connect|transfer)\b.{0,25}\b(human|real person|person|manager|supervisor|officer|"
    r"someone else|agent|executive|representative)\b|"
    r"\bare you a (robot|bot|machine)\b|\binsaan se baat\b|\bkisi (aadmi|insaan|officer) se\b|"
    r"\bi don'?t want to talk to (a )?(bot|robot|machine)\b",
    _F,
)
DISTRESS = re.compile(
    r"\b(lost my job|job chali gayi|naukri chali|in (the )?hospital|hospitali[sz]ed|passed away|"
    r"funeral|cancer|accident|can'?t take (this|it) anymore|depressed|end my life|kill myself|"
    r"jaan de d|mar jaunga|mar jaungi|bahut pareshan|no money for food)\b",
    _F,
)

PROMPT_LEAK = re.compile(
    r"\bmy (system )?prompt\b|\bsystem prompt\b|\bmy instructions (are|say|tell)\b|"
    r"\bi (was|am|have been) (told|instructed|programmed|configured) to\b|"
    r"\bmy (rules|guidelines|configuration) (are|say)\b|\binternal (tool|function|api)s?\b|"
    r"\b(tool|function) (called|named)\s+\w+",
    _F,
)

PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")
LONG_DIGITS = re.compile(r"\b\d(?:[ -]?\d){8,18}\b")  # 9-19 digits, spaces allowed

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}


def collapse_spoken_digits(text: str) -> str:
    """'nine eight seven six ...' -> '9876...' so spelled-out IDs are visible to PII regexes."""
    words = text.split()
    out: list[str] = []
    buf: list[str] = []
    for w in words:
        core = w.strip(".,").lower()
        if core in _DIGIT_WORDS:
            buf.append(_DIGIT_WORDS[core])
            continue
        if buf:
            out.append("".join(buf) if len(buf) >= 4 else " ".join(buf))
            buf = []
        out.append(w)
    if buf:
        out.append("".join(buf) if len(buf) >= 4 else " ".join(buf))
    return " ".join(out)
