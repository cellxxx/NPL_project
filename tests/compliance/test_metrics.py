"""Юнит-тесты формул метрик на игрушечных данных. Это НЕ оценка качества агента."""

import json

import pytest

from evaluation.compliance.build_dataset import ALL_REQUIREMENTS, build_dataset
from evaluation.compliance.metrics import (
    Counts,
    evidence_is_valid,
    percentile,
    precision_recall_f1,
    score_scenario,
    scores_from_counts,
    timing_summary,
)
from schemas import AgentResult, Block, Document, EvidenceRef, Finding


def finding(rid, status, refs=()):
    return Finding(requirement_id=rid, agent="compliance", status=status, explanation="x", evidence_refs=list(refs))


def result(*findings):
    return AgentResult(agent="compliance", status="completed", findings=list(findings), duration_s=0.1)


DOC = Document(
    doc_id="report", role="report", name="r.docx", blocks=[Block(block_id="p1", text="Текст абзаца для проверки цитаты")]
)
DOCS = {"report": DOC}


def test_precision_recall_f1_formulas():
    assert precision_recall_f1(3, 1, 1) == (0.75, 0.75, 0.75)
    precision, recall, f1 = precision_recall_f1(2, 0, 2)
    assert (precision, recall) == (1.0, 0.5)
    assert f1 == pytest.approx(2 / 3)
    assert precision_recall_f1(0, 0, 0) == (None, None, None)
    assert precision_recall_f1(0, 2, 2)[2] == 0.0


def test_percentile_nearest_rank():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 50) == 5
    assert percentile(values, 95) == 10
    assert percentile([], 95) is None


def test_timing_summary():
    summary = timing_summary([1.0, 2.0, 3.0], [4, 6, 8])
    assert summary["time_median_s"] == 2.0
    assert summary["tool_calls_mean"] == 6.0 and summary["tool_calls_max"] == 8


def test_score_scenario_counts():
    gold = {
        "a": {"status": "violated", "expects_location": True},
        "b": {"status": "violated", "expects_location": False},
        "c": {"status": "satisfied"},
        "d": {"status": "unknown"},
        "e": {"status": "not_applicable"},
    }
    ref = EvidenceRef(doc_id="report", block_id="p1", quote="Текст абзаца")
    predicted = result(
        finding("a", "violated", [ref]),  # TP с корректной ссылкой
        finding("c", "violated", [ref]),  # FP
        finding("d", "unknown"),  # корректное воздержание
        finding("e", "satisfied"),  # не применимо по эталону
    )
    counts = score_scenario(gold, predicted, DOCS)
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 1)
    assert counts.applicable == 4  # a, b, c, d
    assert counts.grounded == 2  # a, c
    assert counts.unknown == 1
    assert counts.abstention_total == 1 and counts.abstention_correct == 1
    assert counts.status_correct == 2  # a и d
    assert counts.evidence_total == 3 and counts.evidence_correct == 3

    scores = scores_from_counts(counts)
    assert scores.precision == 0.5 and scores.recall == 0.5
    assert scores.requirement_coverage == 0.5
    assert scores.unknown_share == 0.25
    assert scores.abstention_accuracy == 1.0


def test_counts_add_is_micro_aggregation():
    total = Counts()
    total.add(Counts(tp=1, fp=2))
    total.add(Counts(tp=3, fn=1))
    assert (total.tp, total.fp, total.fn) == (4, 2, 1)


def test_evidence_validation():
    good = EvidenceRef(doc_id="report", block_id="p1", quote="Текст абзаца")
    wrong_quote = EvidenceRef(doc_id="report", block_id="p1", quote="Совсем другой текст")
    missing_block = EvidenceRef(doc_id="report", block_id="p99")
    unknown_doc = EvidenceRef(doc_id="other", block_id="p1")
    assert evidence_is_valid(finding("a", "violated", [good]), DOCS)
    assert not evidence_is_valid(finding("a", "violated", [wrong_quote]), DOCS)
    assert not evidence_is_valid(finding("a", "violated", [missing_block]), DOCS)
    assert not evidence_is_valid(finding("a", "violated", [unknown_doc]), DOCS)
    assert not evidence_is_valid(finding("a", "violated"), DOCS, expects_location=True)
    assert evidence_is_valid(finding("a", "violated"), DOCS, expects_location=False)


def test_dataset_builder_structure(tmp_path):
    scenarios = build_dataset(tmp_path)
    assert 30 <= len(scenarios) <= 40
    lines = (tmp_path / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(scenarios)
    ids = [json.loads(line)["scenario_id"] for line in lines]
    assert len(ids) == len(set(ids))
    assert {s["split"] for s in scenarios} == {"dev", "test"}
    known = set(ALL_REQUIREMENTS) | {"cmp.line_spacing.2"}
    for scenario in scenarios:
        assert set(scenario["gold"]) <= known
        assert (tmp_path / scenario["report"]).is_file()
    assert any(not any(g["status"] == "violated" for g in s["gold"].values()) for s in scenarios)
