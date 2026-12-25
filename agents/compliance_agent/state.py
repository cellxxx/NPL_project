from typing import TypedDict

from schemas import AuditContext, Finding, Requirement, ToolEvent


class ComplianceState(TypedDict):
    context: AuditContext
    requirements: list[Requirement]
    findings: list[Finding]
    trace: list[ToolEvent]
    remaining_steps: int
