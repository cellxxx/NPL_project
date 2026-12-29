from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.content_agent.graph import run_content
from schemas import AgentResult, AuditContext, AuditResult


class AuditState(TypedDict, total=False):
    context: AuditContext
    content: AgentResult
    compliance: AgentResult


def _safe_run(name, function, context):
    started = perf_counter()
    try:
        return function(context)
    except Exception as exc:
        return AgentResult(agent=name, status="failed", duration_s=perf_counter()-started,
                           stop_reason=str(exc))


def run_audit(context: AuditContext) -> AuditResult:
    from agents.compliance_agent.graph import run_compliance

    started = perf_counter()
    graph = StateGraph(AuditState)
    graph.add_node("content", lambda s: {"content": _safe_run("content", run_content, s["context"])})
    graph.add_node("compliance", lambda s: {"compliance": _safe_run("compliance", run_compliance, s["context"])})
    # Sequential execution avoids local model memory contention.
    graph.add_edge(START, "content")
    graph.add_edge("content", "compliance")
    graph.add_edge("compliance", END)
    result = graph.compile().invoke({"context": context})
    content, compliance = result["content"], result["compliance"]
    statuses = {content.status, compliance.status}
    status = "completed" if statuses == {"completed"} else "failed" if statuses == {"failed"} else "partial"
    return AuditResult(status=status, content=content, compliance=compliance,
                       findings=content.findings + compliance.findings,
                       duration_s=perf_counter()-started)
