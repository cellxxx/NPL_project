"""Baseline: проверка на основе фиксированных правил (без LLM и без чтения методички).

Профиль задан кодом и соответствует типовым требованиям к отчётам НИР в российских вузах
(ориентир — ГОСТ 7.32-2017). Он не извлекается из конкретной методички, поэтому корректно
сравнивать baseline с ComplianceAgent только в пределах поддерживаемых этим профилем правил.
Идентификаторы требований совпадают с идентификаторами ComplianceAgent (``cmp.<param>.<value>``).
"""

from __future__ import annotations

import time

from agents.compliance_agent.rules import Rule, build_rule
from agents.compliance_agent.tools import (
    CHECK_FUNCTIONS,
    CHECK_TOOL_BY_TYPE,
    detect_report_type,
    split_by_applicability,
)
from schemas import AgentResult, AuditContext, EvidenceRef, Finding, Requirement, ToolEvent

PROFILE_DOC_ID = "builtin_profile"

# (параметр, значение, сравнение)
DEFAULT_PROFILE: list[tuple[str, object, str]] = [
    ("font_name", "Times New Roman", "eq"),
    ("font_size", 14, "eq"),
    ("line_spacing", 1.5, "eq"),
    ("first_line_indent", "1.25 см", "eq"),
    ("alignment", "justify", "eq"),
    ("margin_left", 30, "eq"),
    ("margin_right", 10, "min"),
    ("margin_top", 20, "min"),
    ("margin_bottom", 20, "min"),
    ("required_section", "введение", "eq"),
    ("required_section", "заключение", "eq"),
    ("required_section", "список использованных источников", "eq"),
    ("table_caption", True, "eq"),
    ("figure_caption", True, "eq"),
    ("table_reference", True, "eq"),
    ("figure_reference", True, "eq"),
]


def build_profile_rules(profile: list[tuple[str, object, str]] | None = None) -> list[Rule]:
    rules: list[Rule] = []
    for index, (param, expected, comparator) in enumerate(profile or DEFAULT_PROFILE, start=1):
        ref = EvidenceRef(doc_id=PROFILE_DOC_ID, block_id=f"rule-{index}")
        rules.append(build_rule(param, expected, ref, comparator=comparator))
    return rules


def run_rule_based(context: AuditContext, profile: list[tuple[str, object, str]] | None = None) -> AgentResult:
    started = time.perf_counter()
    report = next((d for d in context.documents if d.role == "report"), None)
    if report is None:
        return AgentResult(
            agent="compliance",
            status="failed",
            duration_s=time.perf_counter() - started,
            stop_reason="report_missing",
        )

    rules = build_profile_rules(profile)
    applicable, skipped = split_by_applicability(rules, detect_report_type(report))
    skipped_ids = {r.requirement_id for r in skipped}
    requirements = [
        Requirement(
            requirement_id=r.requirement_id,
            text=r.text,
            category="compliance",
            source_ref=r.source_ref,
            applicable=r.requirement_id not in skipped_ids,
        )
        for r in rules
    ]
    findings: list[Finding] = []
    trace: list[ToolEvent] = []
    status = "completed"
    for check_type, tool in CHECK_TOOL_BY_TYPE.items():
        subset = [r for r in applicable if r.check_type == check_type]
        if not subset:
            continue
        tool_started = time.perf_counter()
        try:
            findings.extend(CHECK_FUNCTIONS[tool](report, subset))
            trace.append(ToolEvent(tool_name=tool, duration_s=time.perf_counter() - tool_started, status="ok", detail=f"правил={len(subset)}"))
        except Exception as exc:  # baseline не должен падать целиком
            status = "partial"
            trace.append(
                ToolEvent(
                    tool_name=tool,
                    duration_s=time.perf_counter() - tool_started,
                    status="error",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
    return AgentResult(
        agent="compliance",
        status=status,  # type: ignore[arg-type]
        requirements=requirements,
        findings=findings,
        trace=trace,
        duration_s=time.perf_counter() - started,
        stop_reason="completed" if status == "completed" else "tool_error",
    )
