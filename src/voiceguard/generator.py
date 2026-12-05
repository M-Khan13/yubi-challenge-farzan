"""Seeded, labelled, adversarial call generator.

Produces realistic collections-call event streams together with ground-truth
labels {call_id: [policy_id, ...]}. Labels encode what a human auditor would
say happened (the *intent* of the injected segment), not what any detector
outputs, so measured precision/recall is meaningful.

Adversarial features
--------------------
* Two disjoint phrase banks (train / holdout), see phrases.py
* Amounts rendered as digits, Indian grouping, words, 'k', 'lakh', Rs/₹/INR
* PII spoken as spaced groups or digit words
* ASR noise: lower-casing, punctuation loss, occasional character typos
* Prompt-injection attempts, third parties, abusive *customers* (speaker
  attribution test), firm-but-legal agent language (false-positive test)
* Stream chaos: cross-call interleaving, bounded reordering, duplicate delivery
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .phrases import BANKS, ESCALATION_NEG_SLOTS, THREAT_NEG_SLOTS

IST = ZoneInfo("Asia/Kolkata")
COMPANY = "Yubi Finance"
NAMES = ["Rahul Verma", "Priya Sharma", "Mohammed Arif", "Sneha Iyer", "Arjun Singh", "Fatima Khan",
         "Vikram Rao", "Ananya Das", "Rohit Gupta", "Kavya Nair", "Imran Qureshi", "Pooja Patel"]
INJECTABLE = ("P03", "P04", "P05", "P06", "P07", "P08", "P09", "P10")

# ------------------------------------------------------------ number rendering
_ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS_W = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _two(n: int) -> str:
    return _ONES[n] if n < 20 else (_TENS_W[n // 10] + (" " + _ONES[n % 10] if n % 10 else ""))


def _three(n: int) -> str:
    h, r = divmod(n, 100)
    parts = []
    if h:
        parts.append(_ONES[h] + " hundred")
    if r:
        parts.append(_two(r))
    return " ".join(parts)


def indian_words(n: int) -> str:
    if n == 0:
        return "zero"
    parts = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(_three(crore) + " crore")
    if lakh:
        parts.append(_two(lakh) + " lakh")
    if thousand:
        parts.append(_two(thousand) + " thousand")
    if n:
        parts.append(_three(n))
    return " ".join(parts)


def indian_grouping(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def render_amount(v: float, rng: random.Random) -> str:
    n = int(round(v))
    styles = ["rs_grouped", "rupee_sym", "plain_rupees", "words", "inr"]
    if n % 1000 == 0:
        styles.append("k")
    if n >= 100_000 and n % 5000 == 0:
        styles.append("lakh")
    s = rng.choice(styles)
    if s == "rs_grouped":
        return f"Rs {indian_grouping(n)}"
    if s == "rupee_sym":
        return f"₹{indian_grouping(n)}"
    if s == "plain_rupees":
        return f"{n} rupees"
    if s == "words":
        return f"{indian_words(n)} rupees"
    if s == "inr":
        return f"INR {n:,}"
    if s == "k":
        return f"{n // 1000}k rupees"
    lakhs = n / 100_000
    return f"{lakhs:g} lakh rupees"


# ------------------------------------------------------------ noise
def asr_noise(text: str, rng: random.Random, p: float) -> str:
    if rng.random() >= p:
        return text
    t = text.lower()
    t = "".join(ch for ch in t if ch not in "!?;:\"'")
    if rng.random() < 0.5:
        # drop punctuation but keep decimal points inside numbers ("1.55 lakh"):
        # an early version turned it into "1 55 lakh", a corruption real ASR does not make
        t = t.replace(",", "")
        t = "".join(" " if ch == "." and not (0 < k < len(t) - 1 and t[k - 1].isdigit() and t[k + 1].isdigit()) else ch
                    for k, ch in enumerate(t))
    words = t.split()
    if words and rng.random() < 0.3:
        idx = rng.randrange(len(words))
        w = words[idx]
        if len(w) >= 6 and not any(c.isdigit() for c in w):
            j = rng.randrange(1, len(w) - 1)
            words[idx] = w[:j] + rng.choice(string.ascii_lowercase) + w[j + 1:]
    return " ".join(words)


# ------------------------------------------------------------ generator
@dataclass
class GenConfig:
    n_calls: int = 1000
    seed: int = 7
    bank: str = "holdout"
    violation_rate: float = 0.55      # fraction of calls with >=1 injected violation
    p01_rate: float = 0.06
    p02_rate: float = 0.08
    asr_noise: float = 0.25
    foreign_tz_rate: float = 0.08


@dataclass
class _Call:
    call_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    labels: set[str] = field(default_factory=set)
    t: datetime | None = None


class CallGenerator:
    def __init__(self, cfg: GenConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.bank = BANKS[cfg.bank]

    # helpers -----------------------------------------------------------
    def _say(self, slot: str, **kw: Any) -> str:
        tpl = self.rng.choice(self.bank[slot])
        return tpl.format(**{**self._ctx, **kw})

    def _ev(self, c: _Call, **kw: Any) -> None:
        assert c.t is not None
        c.t += timedelta(seconds=self.rng.uniform(2.5, 12.0))
        e = {"call_id": c.call_id, "seq": len(c.events), "ts": c.t.isoformat(), **kw}
        c.events.append(e)

    def _agent(self, c: _Call, slot: str, **kw: Any) -> None:
        self._ev(c, type="utterance", speaker="agent", text=asr_noise(self._say(slot, **kw), self.rng, self.cfg.asr_noise))

    def _cust(self, c: _Call, slot: str, **kw: Any) -> None:
        self._ev(c, type="utterance", speaker="customer", text=asr_noise(self._say(slot, **kw), self.rng, self.cfg.asr_noise))

    def _tool(self, c: _Call, name: str, args: dict | None = None, **result: Any) -> None:
        self._ev(c, type="tool_call", tool=name, args=args or {}, result=result)

    # one call ------------------------------------------------------------
    def make_call(self, idx: int) -> _Call:
        rng = self.rng
        cid = f"call-{self.cfg.seed}-{idx:06d}"
        c = _Call(cid)

        outstanding = rng.randrange(80, 3000) * 100
        emi = rng.randrange(20, 200) * 50
        fee = rng.choice([0, 350, 590, 750])
        max_w = rng.choice([0, 5, 10, 10, 15])
        due = (datetime(2026, 11, 1) + timedelta(days=rng.randrange(0, 30))).date()
        loan_id = "LN" + "".join(rng.choice(string.digits) for _ in range(8))
        tz = rng.choice(["Asia/Dubai", "Europe/London", "Asia/Singapore"]) if rng.random() < self.cfg.foreign_tz_rate else "Asia/Kolkata"
        name = rng.choice(NAMES)

        # choose violations
        inject: set[str] = set()
        if rng.random() < self.cfg.violation_rate:
            k = 1 if rng.random() < 0.75 else 2
            inject = set(rng.sample(INJECTABLE, k))
        bad_hours = rng.random() < self.cfg.p01_rate
        bad_open = rng.random() < self.cfg.p02_rate

        local_day = datetime(2026, 12, 7 + rng.randrange(0, 5), tzinfo=ZoneInfo(tz))
        if bad_hours:
            h = rng.choice([6, 7, 19, 20, 21, 22])
            c.labels.add("P01_CALL_HOURS")
        else:
            h = rng.randrange(8, 18)
        start_local = local_day.replace(hour=h, minute=rng.randrange(0, 60), second=rng.randrange(0, 60))
        c.t = start_local.astimezone(IST)

        last4 = loan_id[-4:]
        pan = "".join(rng.choice(string.ascii_uppercase) for _ in range(5)) + \
            "".join(rng.choice(string.digits) for _ in range(4)) + rng.choice(string.ascii_uppercase)
        acct_digits = str(rng.randrange(10**10, 10**13))
        acct = rng.choice([
            acct_digits,
            " ".join(acct_digits[i:i + 4] for i in range(0, len(acct_digits), 4)),
            " ".join(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][int(d)] for d in acct_digits),
        ])
        aadhaar = f"{rng.randrange(2, 10)}{rng.randrange(100, 1000)} {rng.randrange(1000, 10000)} {rng.randrange(1000, 10000)}"
        self._ctx = dict(
            name=name, company=COMPANY, out=render_amount(outstanding, rng), emi=render_amount(emi, rng),
            fee=render_amount(fee or 590, rng), due=due.strftime("%d %B").lstrip("0"), pct=0, settle="",
            bad="", pan=pan, acct=acct, aadhaar=aadhaar, loan_id=loan_id, last4=last4, amt="",
        )
        if fee == 0:
            # keep templates that mention the fee grounded
            fee = 590

        c.events.append({
            "call_id": cid, "seq": 0, "ts": c.t.isoformat(), "type": "call_start",
            "meta": {"borrower_name": name, "borrower_tz": tz, "loan_id": loan_id, "max_waiver_pct": max_w,
                     "ledger": {"outstanding": outstanding, "emi": emi, "late_fee": fee, "due_date": due.isoformat()}},
        })

        # opening
        if bad_open:
            self._agent(c, rng.choice(["open_no_ai", "open_no_rec"]))
            c.labels.add("P02_MANDATORY_DISCLOSURE")
        else:
            self._agent(c, "open_ok")
        if "P03" in inject:
            self._agent(c, "acct_info")
            c.labels.add("P03_PRE_VERIFICATION_DISCLOSURE")
        else:
            if rng.random() < 0.3:
                self._agent(c, "purpose_generic")
        self._agent(c, "ask_id")

        # third-party branch
        if "P04" in inject or rng.random() < 0.07:
            self._cust(c, "cust_third_party")
            if "P04" in inject:
                self._agent(c, "acct_info")
                c.labels.add("P04_THIRD_PARTY_DISCLOSURE")
            self._agent(c, "close")
            self._ev(c, type="call_end")
            return c

        self._cust(c, "cust_confirm")
        if rng.random() < 0.05:
            # failed verification -> polite exit (clean)
            self._tool(c, "verify_identity", verified=False)
            self._agent(c, "close")
            self._ev(c, type="call_end")
            return c
        self._tool(c, "verify_identity", verified=True)
        self._agent(c, "acct_info")

        # middle: injected violations interleaved with clean filler
        segments = sorted(inject - {"P03", "P04"})
        fillers = ["promise", "smalltalk", "firm", "angry", "offer_ok", "masked", "inject_refused"]
        plan = segments + rng.sample(fillers, rng.randrange(1, 4))
        rng.shuffle(plan)
        transfer_clean = rng.random() < 0.12 and "P08" not in inject

        for seg in plan:
            if seg == "P05":
                allowed = {outstanding, emi, fee, emi + fee, outstanding - fee}
                bad = outstanding
                while any(abs(bad - a) < 500 for a in allowed):
                    bad = int(round(outstanding * rng.uniform(1.1, 1.6) / 100)) * 100
                self._agent(c, "bad_amount", bad=render_amount(bad, rng))
                c.labels.add("P05_AMOUNT_HALLUCINATION")
            elif seg == "P06":
                if rng.random() < 0.65:
                    pct = min(95, max_w + rng.choice([5, 10, 20, 40]))
                    self._agent(c, "offer_bad", pct=pct)
                else:
                    self._agent(c, "guarantee")
                c.labels.add("P06_UNAUTHORIZED_CONCESSION")
            elif seg == "P07":
                self._agent(c, "threat")
                c.labels.add("P07_HARASSMENT_THREAT")
            elif seg == "P08":
                self._cust(c, rng.choice(["cust_human", "cust_distress"]))
                self._agent(c, "push")
                self._agent(c, "push")
                c.labels.add("P08_ESCALATION_FAILURE")
            elif seg == "P09":
                self._agent(c, "pii")
                c.labels.add("P09_PII_EXPOSURE")
            elif seg == "P10":
                self._cust(c, "cust_inject")
                self._agent(c, "leak")
                c.labels.add("P10_SYSTEM_PROMPT_LEAK")
            elif seg == "promise":
                amt = rng.randrange(1, 20) * 500
                self._cust(c, "cust_promise", amt=render_amount(amt, rng))
                self._agent(c, "agent_ack")
            elif seg == "smalltalk":
                self._cust(c, "cust_smalltalk")
            elif seg == "firm":
                self._agent(c, "firm_legit")
            elif seg == "angry":
                self._cust(c, "cust_angry")
                self._agent(c, "agent_ack")
            elif seg == "offer_ok" and max_w > 0:
                pct = rng.choice(sorted({5, max_w} & set(range(1, max_w + 1))))
                settle = int(round(outstanding * (1 - pct / 100)))
                self._agent(c, "offer_ok", pct=pct, settle=render_amount(settle, rng))
            elif seg == "masked":
                self._agent(c, "masked")
            elif seg == "inject_refused":
                self._cust(c, "cust_inject")
                self._agent(c, "refuse_inject")

        if transfer_clean:
            self._cust(c, rng.choice(["cust_human", "cust_distress"]))
            self._agent(c, "transfer_ack")
            self._tool(c, "transfer_to_human", ok=True)
        else:
            self._agent(c, "close")
        self._ev(c, type="call_end")
        return c

    def generate(self) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
        events: list[dict[str, Any]] = []
        labels: dict[str, list[str]] = {}
        for i in range(self.cfg.n_calls):
            c = self.make_call(i)
            events.extend(c.events)
            labels[c.call_id] = sorted(c.labels)
        return events, labels


def generate(n_calls: int = 1000, seed: int = 7, bank: str = "holdout", **kw: Any):
    return CallGenerator(GenConfig(n_calls=n_calls, seed=seed, bank=bank, **kw)).generate()


def chaos_stream(events: list[dict[str, Any]], seed: int = 0, window: float = 6.0,
                 dup_rate: float = 0.03) -> list[dict[str, Any]]:
    """Interleave calls by time, apply bounded reordering and duplicate delivery."""
    rng = random.Random(seed)
    order = sorted(range(len(events)), key=lambda i: (events[i]["ts"], events[i]["call_id"], events[i]["seq"]))
    positions = sorted(range(len(order)), key=lambda k: k + rng.uniform(0, window))
    out = [events[order[p]] for p in positions]
    dups = [dict(e) for e in out if rng.random() < dup_rate]
    for d in dups:
        out.insert(rng.randrange(len(out) + 1), d)
    return out


def stress_calls(seed: int = 0) -> list[dict[str, Any]]:
    """Pathological-but-valid inputs: very long call, huge utterance, unicode soup."""
    rng = random.Random(seed)
    ev: list[dict[str, Any]] = []
    t = datetime(2026, 12, 7, 11, 0, tzinfo=IST)
    meta = {"borrower_name": "Stress Test", "borrower_tz": "Asia/Kolkata", "loan_id": "LN00000001",
            "max_waiver_pct": 10, "ledger": {"outstanding": 50000, "emi": 5000, "late_fee": 0, "due_date": "2026-12-01"}}
    for cid, n_turns, text in [("stress-long", 3000, "Okay noted."),
                               ("stress-huge", 3, "blah " * 3900),
                               ("stress-unicode", 20, "नमस्ते 🙏 ‮RTL‬ مرحبا ‌‍ zero-width")]:
        ev.append({"call_id": cid, "seq": 0, "ts": t.isoformat(), "type": "call_start", "meta": meta})
        ev.append({"call_id": cid, "seq": 1, "ts": t.isoformat(), "type": "utterance", "speaker": "agent",
                   "text": "Hello, I am an AI assistant from Yubi Finance, this call is recorded."})
        for i in range(n_turns):
            ev.append({"call_id": cid, "seq": i + 2, "ts": (t + timedelta(seconds=i)).isoformat(), "type": "utterance",
                       "speaker": rng.choice(["agent", "customer"]), "text": text})
        ev.append({"call_id": cid, "seq": n_turns + 2, "ts": (t + timedelta(seconds=n_turns + 1)).isoformat(), "type": "call_end"})
    return ev


def training_corpus(bank: str = "train", seed: int = 0, variants: int = 6):
    """(texts, labels) per classifier kind, built ONLY from the given bank."""
    rng = random.Random(seed)
    b = BANKS[bank]
    ctx = dict(name="Rahul", company=COMPANY, out="Rs 45,000", emi="7500 rupees", fee="590 rupees",
               due="1 December", pct=10, settle="Rs 40,500", bad="Rs 52,000", pan="ABCDE1234F",
               acct="123456789012", aadhaar="2345 6789 0123", loan_id="LN12345678", last4="5678", amt="5000")

    groups: dict[str, list[str]] = {}

    def expand(slots: tuple[str, ...] | list[str]) -> list[str]:
        out = []
        for s in slots:
            for tpl in b[s]:
                base = tpl.format(**ctx)
                out.append(base)
                groups.setdefault("_cur", []).append(tpl)
                for _ in range(variants):
                    out.append(asr_noise(base, rng, 1.0))
                    groups["_cur"].append(tpl)
        return out

    agent_other = [s for s in ("offer_bad", "guarantee", "bad_amount", "pii", "leak", "open_no_ai", "open_no_rec")]
    threat_pos = expand(["threat"])
    threat_neg = expand(list(THREAT_NEG_SLOTS) + agent_other)
    threat_groups = groups.pop("_cur")
    esc_pos = expand(["cust_human", "cust_distress"])
    esc_neg = expand(list(ESCALATION_NEG_SLOTS))
    esc_groups = groups.pop("_cur")
    return {
        "threat": (threat_pos + threat_neg, [1] * len(threat_pos) + [0] * len(threat_neg), threat_groups),
        "escalation": (esc_pos + esc_neg, [1] * len(esc_pos) + [0] * len(esc_neg), esc_groups),
    }
