"""Orchestrate two independent, specialized agents on one document context."""
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.content_agent.graph import run_content
from agents.content_agent.llm import JsonModel, get_model
from agents.compliance_agent.graph import run_compliance, DEFAULT_DEADLINE_S
from agents.llm import LLMClient, SharedModelAdapter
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
                           stop_reason=f"{type(exc).__name__}: {exc}")


def combine_results(content: AgentResult, compliance: AgentResult, duration_s: float) -> AuditResult:
    statuses = {content.status, compliance.status}
    status = "completed" if statuses == {"completed"} else "failed" if statuses == {"failed"} else "partial"
    return AuditResult(status=status, content=content, compliance=compliance,
                       findings=content.findings + compliance.findings, duration_s=duration_s)


def run_audit(
    context: AuditContext,
    *,
    model: JsonModel | None = None,
    compliance_llm: LLMClient | None = None,
    use_compliance_llm: bool = True,
    priority: list[str] | None = None,
    cache_dir: Path | str | None = None,
    deadline_s: float | None = DEFAULT_DEADLINE_S,
) -> AuditResult:
    started = perf_counter()
    shared_model = model

    def content_node(state: AuditState):
        nonlocal shared_model
        def execute(ctx):
            nonlocal shared_model
            if shared_model is None:
                shared_model = get_model()
            return run_content(ctx, model=shared_model)
        return {"content": _safe_run("content", execute, state["context"])}

    def compliance_node(state: AuditState):
        client = compliance_llm if use_compliance_llm else None
        if client is None and use_compliance_llm and shared_model is not None:
            client = SharedModelAdapter(shared_model)
        # When ContentAgent cannot initialize the model, still run deterministic
        # compliance checks instead of retrying an invalid configuration.
        result = _safe_run("compliance", lambda ctx: run_compliance(
            ctx, llm=client, use_llm=False, priority=priority,
            cache_dir=cache_dir, deadline_s=deadline_s), state["context"])
        return {"compliance": result}

    graph = StateGraph(AuditState)
    graph.add_node("content", content_node)
    graph.add_node("compliance", compliance_node)
    graph.add_edge(START, "content")
    graph.add_edge("content", "compliance")
    graph.add_edge("compliance", END)
    result = graph.compile().invoke({"context": context})
    return combine_results(result["content"], result["compliance"], perf_counter()-started)
