"""Агентный цикл ComplianceAgent на LangGraph.

prepare → extract → plan ⇄ act → finish

* prepare — выбор отчёта и нормативных документов, проверка входов;
* extract — извлечение правил из методички и определение применимости;
* plan    — выбор следующего инструмента (детерминированная политика; LLM, если доступна,
            выбирает порядок среди независимых проверок, результат валидируется);
* act     — проверка аргументов, вызов инструмента, запись в трассировку;
* finish  — неизученные правила → ``unknown``, итоговый статус и причина остановки.

Параметры оформления измеряет код; LLM используется только для извлечения правил и выбора порядка.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.llm import LLMClient, LLMError, build_llm
from schemas import AgentResult, AuditContext, Document, Finding, Requirement, ToolEvent

from .prompts import PLANNER_SYSTEM, PLANNER_USER
from .rules import ELEMENT, FORMATTING, Rule
from .state import ComplianceState
from .tools import (
    AGENT,
    CHECK_FUNCTIONS,
    CHECK_TOOL_BY_TYPE,
    ToolArgumentError,
    detect_report_type,
    detect_requirement_conflicts,
    extract_regulatory_requirements,
    inspect_document_properties,
    split_by_applicability,
    validate_tool_args,
)

DEFAULT_DEADLINE_S = 120.0
CONFLICT_TOOL = "detect_requirement_conflicts"
INSPECT_TOOL = "inspect_document_properties"


def _event(name: str, started: float, status: str, detail: str | None = None) -> ToolEvent:
    return ToolEvent(tool_name=name, duration_s=max(0.0, time.perf_counter() - started), status=status, detail=detail)  # type: ignore[arg-type]


def _documents(context: AuditContext) -> tuple[Document | None, list[Document]]:
    report = next((d for d in context.documents if d.role == "report"), None)
    guidelines = [d for d in context.documents if d.role == "guideline"]
    return report, guidelines


def _unknown(rule: Rule, reason: str) -> Finding:
    return Finding(
        requirement_id=rule.requirement_id,
        agent=AGENT,  # type: ignore[arg-type]
        status="unknown",
        evidence_refs=[rule.source_ref],
        explanation=reason,
        suggestion="Проверьте требование вручную или повторите проверку.",
        expected=rule.expected,
    )


def build_compliance_graph(
    llm: LLMClient | None = None,
    priority: list[str] | None = None,
    cache_dir: Path | str | None = None,
    deadline_s: float | None = DEFAULT_DEADLINE_S,
) -> Any:
    """Собрать и скомпилировать граф агента."""

    # ---------------- prepare ----------------
    def prepare(state: ComplianceState) -> dict[str, Any]:
        started = time.perf_counter()
        report, guidelines = _documents(state["context"])
        now = time.perf_counter()
        update: dict[str, Any] = {
            "started_at": now,
            "deadline_at": None if deadline_s is None else now + deadline_s,
            "done": [],
            "rules": [],
            "active_rules": [],
            "had_error": False,
            "stop_reason": None,
            "next_tool": None,
        }
        if report is None:
            update["stop_reason"] = "report_missing"
            update["had_error"] = True
            update["trace"] = state["trace"] + [_event("prepare", started, "error", "в контексте нет отчёта (role=report)")]
        elif not guidelines:
            update["stop_reason"] = "guideline_missing"
            update["trace"] = state["trace"] + [
                _event("prepare", started, "error", "в контексте нет методических указаний (role=guideline)")
            ]
        return update

    # ---------------- extract ----------------
    def extract(state: ComplianceState) -> dict[str, Any]:
        started = time.perf_counter()
        report, guidelines = _documents(state["context"])
        assert report is not None
        trace = list(state["trace"])
        try:
            validate_tool_args("extract_regulatory_requirements", {"guidelines": guidelines})
            result = extract_regulatory_requirements(guidelines, llm=llm, cache_dir=cache_dir)
        except Exception as exc:  # инструмент не должен ронять весь прогон
            trace.append(_event("extract_regulatory_requirements", started, "error", f"{type(exc).__name__}: {exc}"))
            return {"trace": trace, "stop_reason": "extraction_failed", "had_error": True,
                    "remaining_steps": state["remaining_steps"] - 1}

        detail = f"режим={result.mode}, правил={len(result.rules)}, вызовов LLM={result.llm_calls}"
        if result.warnings:
            detail += "; предупреждения: " + " | ".join(result.warnings[:5])
        trace.append(_event("extract_regulatory_requirements", started, "ok", detail))

        report_type = detect_report_type(report)
        applicable, skipped = split_by_applicability(result.rules, report_type)
        skipped_ids = {r.requirement_id for r in skipped}
        requirements = [
            Requirement(
                requirement_id=rule.requirement_id,
                text=rule.text,
                category="compliance",
                source_ref=rule.source_ref,
                applicable=rule.requirement_id not in skipped_ids,
            )
            for rule in result.rules
        ]
        findings = list(state["findings"])
        for rule in skipped:
            findings.append(
                Finding(
                    requirement_id=rule.requirement_id,
                    agent=AGENT,  # type: ignore[arg-type]
                    status="not_applicable",
                    evidence_refs=[rule.source_ref],
                    explanation=f"Требование относится к типу отчёта «{rule.applies_to}», а проверяется отчёт типа «{report_type}».",
                    expected=rule.expected,
                )
            )
        update: dict[str, Any] = {
            "trace": trace,
            "rules": result.rules,
            "active_rules": applicable,
            "requirements": requirements,
            "findings": findings,
            "report_type": report_type,
            "remaining_steps": state["remaining_steps"] - 1,
        }
        if not result.rules:
            update["stop_reason"] = "no_requirements_extracted"
        return update

    # ---------------- plan ----------------
    def plan(state: ComplianceState) -> dict[str, Any]:
        active = state.get("active_rules", [])
        done = state.get("done", [])
        trace = list(state["trace"])

        needs_conflicts = len({r.source_ref.doc_id for r in active}) > 1
        has_layout = any(r.check_type in {FORMATTING, ELEMENT} for r in active)
        types_present = {r.check_type for r in active}
        pending_checks = [t for ty, t in CHECK_TOOL_BY_TYPE.items() if ty in types_present and t not in done]

        candidates: list[str]
        if needs_conflicts and CONFLICT_TOOL not in done:
            candidates = [CONFLICT_TOOL]
        elif has_layout and INSPECT_TOOL not in done and state["remaining_steps"] > len(pending_checks):
            candidates = [INSPECT_TOOL]
        else:
            candidates = pending_checks

        if not candidates:
            return {"next_tool": None}
        if state["remaining_steps"] <= 0:
            return {"next_tool": None, "stop_reason": "max_steps"}
        deadline = state.get("deadline_at")
        if deadline is not None and time.perf_counter() > deadline:
            return {"next_tool": None, "stop_reason": "deadline"}

        choice = candidates[0]
        if llm is not None and len(candidates) > 1:
            started = time.perf_counter()
            summary = {
                "осталось_шагов": state["remaining_steps"],
                "тип_отчёта": state.get("report_type"),
                "ожидают_проверки": {t: sum(1 for r in active if CHECK_TOOL_BY_TYPE[r.check_type] == t) for t in candidates},
            }
            try:
                answer = llm.complete_json(
                    PLANNER_SYSTEM,
                    PLANNER_USER.format(state=json.dumps(summary, ensure_ascii=False), allowed=", ".join(candidates)),
                )
                picked = answer.get("tool") if isinstance(answer, dict) else None
                if picked in candidates:
                    choice = picked
                    trace.append(_event("llm_planner", started, "ok", f"выбран {picked}"))
                else:
                    trace.append(_event("llm_planner", started, "error", f"недопустимый выбор {picked!r}; взят {choice}"))
            except LLMError as exc:
                trace.append(_event("llm_planner", started, "error", f"{exc}; взят {choice}"))
        return {"next_tool": choice, "trace": trace}

    # ---------------- act ----------------
    def act(state: ComplianceState) -> dict[str, Any]:
        tool = state["next_tool"] or ""
        report, _ = _documents(state["context"])
        assert report is not None
        active = list(state.get("active_rules", []))
        done = list(state.get("done", [])) + [tool]
        trace = list(state["trace"])
        findings = list(state["findings"])
        requirements = list(state["requirements"])
        had_error = state.get("had_error", False)
        started = time.perf_counter()
        remaining = state["remaining_steps"] - 1

        try:
            if tool == CONFLICT_TOOL:
                validate_tool_args(tool, {"rules": active})
                conflicts = detect_requirement_conflicts(active, priority)
                by_id = {r.requirement_id: r for r in active}
                dropped: set[str] = set()
                for loser, winner in conflicts.overridden.items():
                    rule, win = by_id[loser], by_id[winner]
                    dropped.add(loser)
                    findings.append(
                        Finding(
                            requirement_id=loser,
                            agent=AGENT,  # type: ignore[arg-type]
                            status="not_applicable",
                            evidence_refs=[rule.source_ref, win.source_ref],
                            explanation=(
                                f"Конфликт требований: источник «{win.source_ref.doc_id}» имеет более высокий приоритет "
                                f"(там {win.text!r}), поэтому правило из «{rule.source_ref.doc_id}» не применяется."
                            ),
                            expected=rule.expected,
                        )
                    )
                for left_id, right_id in conflicts.unresolved:
                    left, right = by_id[left_id], by_id[right_id]
                    for rule, other in ((left, right), (right, left)):
                        if rule.requirement_id in dropped:
                            continue
                        dropped.add(rule.requirement_id)
                        findings.append(
                            Finding(
                                requirement_id=rule.requirement_id,
                                agent=AGENT,  # type: ignore[arg-type]
                                status="unknown",
                                evidence_refs=[rule.source_ref, other.source_ref],
                                explanation=(
                                    f"Конфликт требований: {rule.text!r} ({rule.source_ref.doc_id}) противоречит "
                                    f"{other.text!r} ({other.source_ref.doc_id}), приоритет источников не задан."
                                ),
                                suggestion="Уточните у руководителя, какой источник приоритетнее, или задайте приоритет.",
                                expected={rule.requirement_id: rule.expected, other.requirement_id: other.expected},
                            )
                        )
                        requirements = [
                            r.model_copy(update={"text": f"{r.text} [КОНФЛИКТ с {other.requirement_id}]"})
                            if r.requirement_id == rule.requirement_id
                            else r
                            for r in requirements
                        ]
                requirements = [
                    r.model_copy(update={"applicable": False}) if r.requirement_id in conflicts.overridden else r
                    for r in requirements
                ]
                active = [r for r in active if r.requirement_id not in dropped]
                detail = f"переопределено={len(conflicts.overridden)}, без приоритета={len(conflicts.unresolved)}"
            elif tool == INSPECT_TOOL:
                validate_tool_args(tool, {"report": report})
                props = inspect_document_properties(report)
                detail = (
                    f"формат={props.get('format')}, блоков={props['blocks']}, заголовков={len(props['headings'])}, "
                    f"таблиц={props['tables']}, рисунков={props['images']}"
                )
            elif tool in CHECK_FUNCTIONS:
                check_type = next(ty for ty, name in CHECK_TOOL_BY_TYPE.items() if name == tool)
                subset = [r for r in active if r.check_type == check_type]
                validate_tool_args(tool, {"report": report, "rules": subset})
                new_findings = CHECK_FUNCTIONS[tool](report, subset)
                findings.extend(new_findings)
                checked = {f.requirement_id for f in new_findings}
                active = [r for r in active if r.requirement_id not in checked]
                counts: dict[str, int] = {}
                for f in new_findings:
                    counts[f.status] = counts.get(f.status, 0) + 1
                detail = f"правил={len(subset)}, статусы={counts}"
            else:
                raise ToolArgumentError(f"неизвестный инструмент: {tool}")
            trace.append(_event(tool, started, "ok", detail))
        except Exception as exc:
            had_error = True
            trace.append(_event(tool, started, "error", f"{type(exc).__name__}: {exc}"))
            if tool in CHECK_FUNCTIONS:
                check_type = next(ty for ty, name in CHECK_TOOL_BY_TYPE.items() if name == tool)
                failed = [r for r in active if r.check_type == check_type]
                findings.extend(_unknown(r, f"Инструмент {tool} завершился ошибкой: {exc}") for r in failed)
                active = [r for r in active if r.check_type != check_type]

        return {
            "active_rules": active,
            "done": done,
            "trace": trace,
            "findings": findings,
            "requirements": requirements,
            "had_error": had_error,
            "remaining_steps": remaining,
            "next_tool": None,
        }

    # ---------------- finish ----------------
    def finish(state: ComplianceState) -> dict[str, Any]:
        findings = list(state["findings"])
        stop_reason = state.get("stop_reason")
        reason_texts = {
            "max_steps": "исчерпан лимит шагов агента",
            "deadline": "истекло время, отведённое на проверку",
        }
        for rule in state.get("active_rules", []):
            findings.append(_unknown(rule, f"Проверка не выполнена: {reason_texts.get(stop_reason or '', 'нет данных')}."))
        return {"findings": findings, "stop_reason": stop_reason or "completed"}

    # ---------------- сборка ----------------
    def after_prepare(state: ComplianceState) -> str:
        return "finish" if state.get("stop_reason") else "extract"

    def after_extract(state: ComplianceState) -> str:
        return "finish" if state.get("stop_reason") else "plan"

    def after_plan(state: ComplianceState) -> str:
        return "act" if state.get("next_tool") else "finish"

    builder = StateGraph(ComplianceState)
    builder.add_node("prepare", prepare)
    builder.add_node("extract", extract)
    builder.add_node("plan", plan)
    builder.add_node("act", act)
    builder.add_node("finish", finish)
    builder.add_edge(START, "prepare")
    builder.add_conditional_edges("prepare", after_prepare, {"extract": "extract", "finish": "finish"})
    builder.add_conditional_edges("extract", after_extract, {"plan": "plan", "finish": "finish"})
    builder.add_conditional_edges("plan", after_plan, {"act": "act", "finish": "finish"})
    builder.add_edge("act", "plan")
    builder.add_edge("finish", END)
    return builder.compile()


def run_compliance(
    context: AuditContext,
    *,
    llm: LLMClient | None = None,
    use_llm: bool = True,
    priority: list[str] | None = None,
    cache_dir: Path | str | None = None,
    deadline_s: float | None = DEFAULT_DEADLINE_S,
) -> AgentResult:
    """Запустить ComplianceAgent. Совместима с вызовом ``run_compliance(context)``.

    ``llm`` — готовый клиент (например, мок в тестах); если не задан и ``use_llm=True``,
    клиент строится из ``API.json``/``.env``; без ключа агент работает в режиме regex.
    ``priority`` — doc_id источников от более приоритетного к менее приоритетному.
    """
    started = time.perf_counter()
    notes: list[ToolEvent] = []
    if llm is None and use_llm:
        try:
            llm = build_llm()
        except LLMError as exc:
            notes.append(ToolEvent(tool_name="llm_setup", duration_s=0.0, status="error", detail=str(exc)))

    graph = build_compliance_graph(llm=llm, priority=priority, cache_dir=cache_dir, deadline_s=deadline_s)
    initial: ComplianceState = {
        "context": context,
        "requirements": [],
        "findings": [],
        "trace": notes,
        "remaining_steps": context.max_steps,
    }
    final = graph.invoke(initial, config={"recursion_limit": 100})

    stop_reason = final.get("stop_reason") or "completed"
    if stop_reason == "report_missing":
        status = "failed"
    elif stop_reason != "completed" or final.get("had_error"):
        status = "partial"
    else:
        status = "completed"

    # одно требование — одно замечание; повторные выводы не считаем дважды
    unique: dict[str, Finding] = {}
    for finding in final["findings"]:
        unique.setdefault(finding.requirement_id, finding)

    return AgentResult(
        agent="compliance",
        status=status,  # type: ignore[arg-type]
        requirements=final["requirements"],
        findings=list(unique.values()),
        trace=final["trace"],
        duration_s=max(0.0, time.perf_counter() - started),
        stop_reason=stop_reason,
    )
