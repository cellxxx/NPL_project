"""Метрики оценки ComplianceAgent (чистые функции, без запуска агентов).

Определения (см. раздел 6 плана проекта):

* Precision / Recall / F1 — по нарушениям (``violated``), сопоставление по ``requirement_id``;
  микро-усреднение по всем сценариям.
* Requirement Coverage — доля применимых требований эталона (статус не ``not_applicable``),
  которым система присвоила «обоснованный» статус (``satisfied`` или ``violated``).
  Доля ``unknown`` считается отдельно (``unknown_share``), чтобы покрытие не завышало полноту.
* Status Accuracy — совпадение статуса с эталоном среди применимых требований.
* Abstention Accuracy — среди требований, где эталон ``unknown`` (мало данных, конфликт),
  доля случаев, когда система тоже вернула ``unknown``.
* Evidence Accuracy — среди выводов ``violated``/``satisfied`` доля тех, чьи ссылки существуют
  в источнике, а цитаты в нём найдены; для ``violated`` без ссылок это допустимо только если
  эталон не ожидает места нарушения (например, отсутствующий раздел).
* Время и вызовы — среднее, медиана, p95 (метод ближайшего ранга).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from schemas import AgentResult, Document, Finding

GROUNDED = {"satisfied", "violated"}


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    applicable: int = 0
    grounded: int = 0
    unknown: int = 0
    status_correct: int = 0
    abstention_total: int = 0
    abstention_correct: int = 0
    evidence_total: int = 0
    evidence_correct: int = 0

    def add(self, other: "Counts") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class Scores:
    precision: float | None
    recall: float | None
    f1: float | None
    requirement_coverage: float | None
    unknown_share: float | None
    status_accuracy: float | None
    abstention_accuracy: float | None
    evidence_accuracy: float | None
    counts: Counts = field(default_factory=Counts)

    def as_row(self) -> dict[str, Any]:
        row = {k: v for k, v in self.__dict__.items() if k != "counts"}
        row.update({f"n_{k}": v for k, v in self.counts.__dict__.items()})
        return row


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0 if (precision is not None and recall is not None) else None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def evidence_is_valid(finding: Finding, documents: Mapping[str, Document], expects_location: bool = True) -> bool:
    """Ссылки существуют, цитаты найдены в источнике; у нарушения есть ссылка, если эталон ждёт место."""
    if finding.status == "violated" and expects_location and not finding.evidence_refs:
        return False
    for ref in finding.evidence_refs:
        doc = documents.get(ref.doc_id)
        if doc is None:
            return False
        block = next((b for b in doc.blocks if b.block_id == ref.block_id), None)
        if block is None:
            return False
        if ref.quote and ref.quote.strip() and ref.quote.strip()[:60] not in block.text:
            return False
    return True


def score_scenario(
    gold: Mapping[str, Mapping[str, Any]],
    result: AgentResult,
    documents: Mapping[str, Document],
) -> Counts:
    """``gold``: requirement_id -> {"status": ..., "expects_location": bool}."""
    predicted = {f.requirement_id: f for f in result.findings}
    counts = Counts()
    gold_violations = {rid for rid, g in gold.items() if g["status"] == "violated"}
    predicted_violations = {rid for rid, f in predicted.items() if f.status == "violated"}
    counts.tp = len(gold_violations & predicted_violations)
    counts.fp = len(predicted_violations - gold_violations)
    counts.fn = len(gold_violations - predicted_violations)

    for rid, expected in gold.items():
        status = expected["status"]
        finding = predicted.get(rid)
        got = finding.status if finding is not None else None
        if status != "not_applicable":
            counts.applicable += 1
            counts.grounded += int(got in GROUNDED)
            counts.unknown += int(got == "unknown")
            counts.status_correct += int(got == status)
        if status == "unknown":
            counts.abstention_total += 1
            counts.abstention_correct += int(got == "unknown")

    for finding in predicted.values():
        if finding.status in GROUNDED:
            expects = bool(gold.get(finding.requirement_id, {}).get("expects_location", True))
            counts.evidence_total += 1
            counts.evidence_correct += int(evidence_is_valid(finding, documents, expects))
    return counts


def scores_from_counts(counts: Counts) -> Scores:
    precision, recall, f1 = precision_recall_f1(counts.tp, counts.fp, counts.fn)
    return Scores(
        precision=precision,
        recall=recall,
        f1=f1,
        requirement_coverage=_ratio(counts.grounded, counts.applicable),
        unknown_share=_ratio(counts.unknown, counts.applicable),
        status_accuracy=_ratio(counts.status_correct, counts.applicable),
        abstention_accuracy=_ratio(counts.abstention_correct, counts.abstention_total),
        evidence_accuracy=_ratio(counts.evidence_correct, counts.evidence_total),
        counts=counts,
    )


def percentile(values: Iterable[float], q: float) -> float | None:
    """Перцентиль методом ближайшего ранга (q в процентах)."""
    data = sorted(values)
    if not data:
        return None
    rank = max(1, math.ceil(q / 100 * len(data)))
    return data[rank - 1]


def timing_summary(durations: list[float], tool_calls: list[int]) -> dict[str, float | None]:
    return {
        "time_mean_s": statistics.fmean(durations) if durations else None,
        "time_median_s": statistics.median(durations) if durations else None,
        "time_p95_s": percentile(durations, 95),
        "tool_calls_mean": statistics.fmean(tool_calls) if tool_calls else None,
        "tool_calls_max": max(tool_calls) if tool_calls else None,
    }


def count_tool_calls(result: AgentResult) -> int:
    """Вызовы инструментов и модели в трассировке (включая планировщик)."""
    return len(result.trace)
