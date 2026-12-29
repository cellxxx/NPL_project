"""Состояние графа ComplianceAgent: что агент «помнит» между шагами цикла.

Обязательные поля (контекст, требования, замечания, трассировка, остаток шагов) общие для
обоих агентов; необязательные нужны только ComplianceAgent: извлечённые правила, ещё не
проверенные правила, список выполненных инструментов, причина остановки и дедлайн.
"""

from typing import TypedDict

from schemas import AuditContext, Finding, Requirement, ToolEvent

from .rules import Rule


class _BaseState(TypedDict):
    context: AuditContext
    requirements: list[Requirement]
    findings: list[Finding]
    trace: list[ToolEvent]
    remaining_steps: int


class ComplianceState(_BaseState, total=False):
    rules: list[Rule]  # все извлечённые правила
    active_rules: list[Rule]  # применимые и без неразрешённых конфликтов — их ещё предстоит проверить
    done: list[str]  # уже выполненные инструменты
    report_type: str | None
    next_tool: str | None
    stop_reason: str | None
    had_error: bool
    started_at: float
    deadline_at: float | None
