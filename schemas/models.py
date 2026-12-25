from typing import Any, Literal

from pydantic import BaseModel, Field

DocumentRole = Literal["report", "assignment", "guideline", "comments", "previous"]
AgentName = Literal["content", "compliance"]
FindingStatus = Literal["satisfied", "violated", "unknown", "not_applicable"]
RunStatus = Literal["completed", "partial", "failed"]


class Block(BaseModel):
    block_id: str
    text: str
    section: str | None = None
    page: int | None = Field(default=None, ge=1)
    kind: str = "paragraph"
    properties: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    doc_id: str
    role: DocumentRole
    name: str
    blocks: list[Block] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)


class EvidenceRef(BaseModel):
    doc_id: str
    block_id: str
    quote: str | None = None


class Requirement(BaseModel):
    requirement_id: str
    text: str
    category: AgentName
    source_ref: EvidenceRef
    applicable: bool | None = None


class Finding(BaseModel):
    requirement_id: str
    agent: AgentName
    status: FindingStatus
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    explanation: str
    suggestion: str | None = None
    expected: Any = None
    actual: Any = None


class ToolEvent(BaseModel):
    tool_name: str
    duration_s: float = Field(ge=0)
    status: Literal["ok", "error"]
    detail: str | None = None


class AuditContext(BaseModel):
    documents: list[Document] = Field(default_factory=list)
    max_steps: int = Field(default=8, ge=1)


class AgentResult(BaseModel):
    agent: AgentName
    status: RunStatus
    requirements: list[Requirement] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    trace: list[ToolEvent] = Field(default_factory=list)
    duration_s: float = Field(ge=0)
    stop_reason: str | None = None


class AuditResult(BaseModel):
    status: RunStatus
    content: AgentResult | None = None
    compliance: AgentResult | None = None
    findings: list[Finding] = Field(default_factory=list)
    duration_s: float = Field(ge=0)
