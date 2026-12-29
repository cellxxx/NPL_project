"""Single-shot content baseline using the same model and evidence rules."""
from time import perf_counter

from pydantic import BaseModel, Field

from agents.content_agent.llm import JsonModel, get_model
from agents.content_agent.prompts import BASELINE_PROMPT
from agents.content_agent.state import Action, ExtractedTask, Extraction
from agents.content_agent.tools import (build_requirements, event, observations_text,
    report_blocks, source_text, validate_finding)
from schemas import AgentResult, AuditContext


class BaselineTask(ExtractedTask):
    status: str
    refs: list[str] = Field(default_factory=list)
    why: str
    suggestion: str = ""


class BaselineOutput(BaseModel):
    tasks: list[BaselineTask]


def run_single_shot(context: AuditContext, model: JsonModel | None = None) -> AgentResult:
    start = perf_counter()
    model = model or get_model()
    try:
        keys = list(report_blocks(context))
        source = source_text(context)
        if not keys or not source:
            raise ValueError("Нет отчёта или задания.")
        text = observations_text(context, keys)
        if len(text) > 16000:
            raise ValueError("Отчёт слишком длинный для single-shot MVP.")
        out = model.generate(BASELINE_PROMPT, f"ЗАДАНИЕ:\n{source}\nОТЧЁТ:\n{text}",
                             BaselineOutput, 1600)
        requirements, findings = [], []
        seen = set()
        for task in out.tasks:
            key = (task.source, task.task.strip().casefold())
            if key in seen:
                continue
            seen.add(key)
            req = build_requirements(context, Extraction(tasks=[
                ExtractedTask(source=task.source, task=task.task)]))[0]
            req.requirement_id = f"content-{len(requirements)+1:03d}"
            action = Action(req=req.requirement_id, action="submit",
                            status=task.status if task.status in
                            ("satisfied", "violated", "unknown") else "unknown",
                            refs=task.refs, why=task.why, suggestion=task.suggestion)
            requirements.append(req)
            findings.append(validate_finding(context, req, action, keys))
        status = ("failed" if not requirements else
                  "partial" if any(f.status == "unknown" for f in findings) else "completed")
        return AgentResult(agent="content", status=status, requirements=requirements,
                           findings=findings, duration_s=perf_counter()-start,
                           trace=[event("single_shot", start)])
    except Exception as exc:
        return AgentResult(agent="content", status="failed", duration_s=perf_counter()-start,
                           stop_reason=str(exc), trace=[event("single_shot", start, str(exc), True)])
