from __future__ import annotations

import json

from voiceguard.cli import main
from voiceguard.engine import AuditResult, audit_events
from voiceguard.metrics import evaluate
from voiceguard.models import ReviewItem
from voiceguard.tier3 import apply_review_budget

from .conftest import CallBuilder


def test_metrics_perfect_and_miss(policies):
    good = CallBuilder("a").opening().agent("We will send the police").end()
    clean = CallBuilder("b").opening().end()
    res = audit_events(good + clean, policies)
    m = evaluate({"a": ["P07_HARASSMENT_THREAT"], "b": []}, res, policies, n_boot=50)
    assert m["per_policy"]["P07_HARASSMENT_THREAT"]["recall"] == 1.0
    assert m["micro"]["fp"] == 0
    m2 = evaluate({"a": ["P07_HARASSMENT_THREAT"], "b": ["P09_PII_EXPOSURE"]}, res, policies, n_boot=50)
    assert m2["per_policy"]["P09_PII_EXPOSURE"]["fn"] == 1


def test_review_budget_caps_and_keeps_highest_risk():
    items = [ReviewItem(call_id=f"c{i}", reason="P07:uncertain", seq=1, score=i / 100) for i in range(100)]
    items.append(ReviewItem(call_id="qa", reason="random_qa_sample"))
    kept = apply_review_budget(items, n_calls=100, budget_rate=0.05)
    ids = {r.call_id for r in kept}
    assert "qa" in ids and len(ids) == 5
    assert {"c99", "c98", "c97", "c96"} <= ids


def test_cli_generate_then_audit_roundtrip(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "out"
    assert main(["generate", "--calls", "40", "--seed", "3", "--chaos", "--out", str(data)]) == 0
    assert main(["audit", "--input", str(data / "events.jsonl"), "--labels", str(data / "labels.json"),
                 "--out", str(out), "--workers", "1"]) == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n_calls"] == 40
    assert (out / "report.html").read_text().startswith("<!DOCTYPE html>")


def test_cli_audit_tolerates_garbage_lines(tmp_path):
    f = tmp_path / "events.jsonl"
    good = [e.model_dump(mode="json") for e in CallBuilder("g").opening().end()]
    f.write_text("not json\n{}\n" + "\n".join(json.dumps(e) for e in good) + "\n")
    assert main(["audit", "--input", str(f), "--out", str(tmp_path / "o"), "--workers", "1", "--no-ml"]) == 0
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert summary["calls_audited"] == 1 and summary["data_quality"]["rejected_malformed_event"] == 2


def test_audit_result_json_roundtrip(policies):
    res = audit_events(CallBuilder().opening().agent("you are a fraud").end(), policies)
    assert isinstance(res, AuditResult)
    blob = json.dumps(res.to_json())
    assert "P07_HARASSMENT_THREAT" in blob
