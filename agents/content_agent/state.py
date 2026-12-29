from typing import Literal, TypedDict

from pydantic import BaseModel, Field

from schemas import AuditContext, Finding, Requirement, ToolEvent


class ExtractedTask(BaseModel):
    source: str
    task: str


class Extraction(BaseModel):
    tasks: list[ExtractedTask]


class Action(BaseModel):
    req: str
    action: Literal["search", "read_section", "submit"]
    arg: str = ""
    status: Literal["satisfied", "violated", "unknown"] = "unknown"
    refs: list[str] = Field(default_factory=list)
    why: str = ""
    suggestion: str = ""


class DecisionBatch(BaseModel):
    actions: list[Action]


class ToolObservation(TypedDict):
    action: str
    arg: str
    refs: list[str]
    new_refs: list[str]


class ContentState(TypedDict, total=False):
    context: AuditContext
    requirements: list[Requirement]
    findings: list[Finding]
    trace: list[ToolEvent]
    remaining_steps: int
    observations: dict[str, list[str]]
    history: dict[str, list[ToolObservation]]
    must_submit: list[str]
    active: list[str]
    actions: list[Action]
    error: str
    stop_reason: str
