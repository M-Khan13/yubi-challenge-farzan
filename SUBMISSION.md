**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Mohd Farzan Khan  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10231  
**GitHub Repository Link:** https://github.com/M-Khan13/yubi-challenge-farzan  
**Target Commit Hash:** `e72c65b178f2f87f65f649419b427e3940a2f5e2` (code freeze; the only later commit records this hash)

## 1. Problem Definition
Audit 100k/day autonomous collections calls for policy and safety breaches: keep up with live calls, never miss mechanically checkable breaches, tolerate messy delivery, and be honest about what it cannot catch.

## 2. Solution Approach with Use Case
1. The dialler streams call events as JSONL; VoiceGuard restores per-call order and evaluates each turn as it arrives.
2. A critical breach ("we'll send the police") fires an alert **on that turn**, so ops can end the call.
3. Uncertain cases go to a ranked review queue capped at 5% of calls; an optional LLM judge pre-screens them.
4. Compliance gets an evidence-linked HTML report.

**Trade-off:** deterministic rules first, ML second, LLM last and advisory. Verdicts are reproducible from a commit SHA and need no keys or network.

## 3. User Interface
`out/report.html` (self-contained, no JavaScript) shows KPIs, per-policy precision/recall with 95% CIs, latency, capacity, violations and data quality.

## 4. System Architecture & Technical Approach
- **Formulation:** a call is an ordered event sequence. Each policy is a predicate over the prefix up to turn *t*, so the auditor is a finite-state machine whose state is O(1) per call: verified, third_party, turn counters, pending-escalation deadline, grounded amounts.
- **Temporal rules:** P03 fires on account info before verification. P04 uses a *sticky* third-party state, so a later "verified" tool result cannot launder it.
- **Grounding (P05):** an ASR-robust quantity parser handles lakh, k, Indian grouping, number words, Hinglish and identifier exclusion. Every quoted amount must match the ledger, a tool offer or an authorised discount.
- **Engine:** per-call min-heap reorder buffer, first-write-wins dedupe, sharded by `crc32(call_id)` (= Kafka partition key).
- **Tier 2:** char(2–5)+word(1–2) TF-IDF + logistic regression: sub-millisecond on CPU, typo/Hinglish tolerant, deterministic, trained only on the TRAIN bank. Thresholds come from template-grouped CV, **never holdout**.

## 5. Invariants, Concurrency & Edge Conditions
Hypothesis property tests: order independence; idempotent replay; exactly-once, byte-identical output; evidence grounded in the offending turn; no retraction of live alerts; the ML tier only adds detections; zero missed P01/P03/P09 under noise and chaos on both banks; config authority; totality on arbitrary JSON; and stress inputs (3,000 turns, 20k characters, RTL/unicode).

Adversarial data: paraphrase, Hinglish, ASR typos, spelled-out digits, prompt injection, abusive *customers* (speaker attribution), firm-but-legal agent language, third parties, gaps, duplicates and missing call_start/call_end.

## 6. Empirical Benchmarks
The holdout bank is disjoint from TRAIN and avoids lexicon keywords. Setup: 2,000 calls, seed 2026, 26k events, 3% duplicates, bounded reordering, 25% ASR noise. Python 3.12, 2-core x86_64.

| Metric | Value |
|---|---|
| Micro P / R | 99.8% / 87.9% (2 FP) |
| Critical P / R | 99.9% / 88.9% |
| P01/P02/P03/P05/P09 recall | 100% |
| P07 / P08 / P06 recall | 60% [52–68] / 45% (73% incl. review) / 71% |
| Latency per event | p50 0.05 ms, p99 2.5 ms |
| Throughput | 264 calls/s (1 core), 453 (2 workers) vs 1.2 needed |

LLM cost at an *assumed* 1,500 tokens/call and $0.10/M tokens: $15/day to judge every call versus $0.75/day for the cascade.

## 7. Trade-Off Analysis & Scalability Limits
- **Precision over recall for auto-flags:** threat words are never fuzzy-matched.
- **Rules are auditable but brittle:** P06 misses "write the interest off" because there is no percentage. Remediation: a Tier-2 concession classifier.
- **At 10× (1M calls/day):** CPU fits (10× peak ≈ 116 calls/s vs 264 per core; shards scale linearly). Bottlenecks: (a) the unbounded `_done` dedupe set, which needs TTL or Redis expiry; (b) single-node call state, which should move to Kafka with RocksDB/Redis state keyed by call_id; (c) per-utterance sklearn overhead, solved by micro-batching or ONNX; (d) a fixed human review budget, which caps recall, so the long-term fix is a multilingual encoder fine-tuned on reviewer labels from the QA sample.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic, Opus 5.5) for code generation and review; all numbers re-run locally.

Flaws in AI-generated code, diagnosed and fixed:
1. **Fuzzy matcher:** the ASR keyword snapper mapped "polite"→"police" (one edit apart), creating 28 false *critical* harassment flags. Fix: never fuzz threat vocabulary; regression test added.
2. **Identifiers as money:** Aadhaar groups and `LN…` loan IDs were parsed as rupee amounts next to "loan", causing false hallucination flags. Fix: identifier detection.
3. **Generator bug:** test data turned "1.55 lakh" into "1 55 lakh", which looked like a detector bug. Fixed in the generator, not the detector.
4. **Review queue flood:** the first design queued 42% of calls. Instead of retraining on holdout errors (that would be leakage), I added a ranked 5% review budget.
