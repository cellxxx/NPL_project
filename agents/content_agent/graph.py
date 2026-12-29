import json
from time import perf_counter

from langgraph.graph import END, START, StateGraph

from schemas import AgentResult, AuditContext

from .llm import JsonModel, get_model
from .prompts import DECIDE_PROMPT, EXTRACT_PROMPT
from .state import ContentState, DecisionBatch, Extraction
from .tools import (build_requirements, event, merge_observations,
                    observations_text, read_section, report_blocks,
                    search_document_evidence, sections, source_text,
                    unknown_finding, validate_finding)

BATCH_SIZE = 2


def _action_key(action: str, arg: str) -> tuple[str, str]:
    return action, " ".join(arg.casefold().split())


def build_graph(model: JsonModel):
    def extract(state: ContentState):
        start = perf_counter()
        trace = []
        try:
            context = state["context"]
            if not report_blocks(context):
                return {"error": "Отчёт отсутствует или пуст.", "trace": trace}
            source = source_text(context)
            if not source:
                return {"error": "Нет индивидуального задания/замечаний.", "trace": trace}
            raw = model.generate(EXTRACT_PROMPT, source, Extraction, 1024)
            requirements = build_requirements(context, raw)
            trace.append(event("extract_requirements", start, f"Найдено: {len(requirements)}"))
            if not requirements:
                return {"error": "Не найдено содержательных требований.", "trace": trace}
            return {"requirements": requirements, "trace": trace}
        except Exception as exc:
            trace.append(event("extract_requirements", start, str(exc), True))
            return {"error": str(exc), "trace": trace}

    def seed(state: ContentState):
        context = state["context"]
        observations = {}
        history = {}
        trace = list(state["trace"])
        for req in state["requirements"]:
            started = perf_counter()
            keys = search_document_evidence(context, req.text)
            observations[req.requirement_id] = keys
            history[req.requirement_id] = [{"action": "search", "arg": req.text,
                                            "refs": keys, "new_refs": keys}]
            trace.append(event("search", started, f"{req.requirement_id}: {keys}"))
        return {"observations": observations, "history": history, "trace": trace}

    def decide(state: ContentState):
        started = perf_counter()
        trace = list(state["trace"])
        done = {f.requirement_id for f in state["findings"]}
        pending = [r for r in state["requirements"] if r.requirement_id not in done][:BATCH_SIZE]
        active = [r.requirement_id for r in pending]
        message = {
            "remaining_steps": state["remaining_steps"],
            "sections": sections(state["context"]),
            "requirements": [
                {"req": req.requirement_id, "task": req.text,
                 "observations": observations_text(state["context"],
                    state["observations"].get(req.requirement_id, [])),
                 "history": state["history"].get(req.requirement_id, []),
                 "must_submit": (req.requirement_id in state["must_submit"]
                                 or state["remaining_steps"] <= 1)}
                for req in pending],
        }
        try:
            batch = model.generate(DECIDE_PROMPT, json.dumps(message, ensure_ascii=False),
                                   DecisionBatch, 768)
            trace.append(event("choose_actions", started,
                               "; ".join(f"{a.req}:{a.action}" for a in batch.actions)))
            return {"actions": batch.actions, "active": active, "trace": trace}
        except Exception as exc:
            trace.append(event("choose_actions", started, str(exc), True))
            return {"error": str(exc), "trace": trace, "actions": [], "active": active}

    def execute(state: ContentState):
        trace = list(state["trace"])
        observations = dict(state["observations"])
        history = {req: list(items) for req, items in state["history"].items()}
        must_submit = list(state["must_submit"])
        findings = list(state["findings"])
        reqs = {r.requirement_id: r for r in state["requirements"]}
        done = {f.requirement_id for f in findings}
        seen = set()
        for action in state["actions"]:
            started = perf_counter()
            if action.req not in state["active"] or action.req in seen or action.req in done:
                trace.append(event("reject_action", started, f"Некорректный ID: {action.req}", True))
                continue
            seen.add(action.req)
            if action.action == "submit":
                finding = validate_finding(state["context"], reqs[action.req],
                                           action, observations.get(action.req, []))
                findings.append(finding)
                trace.append(event("submit", started, f"{action.req}: {finding.status}"))
            else:
                if action.req in must_submit:
                    findings.append(unknown_finding(reqs[action.req],
                        "После повторного действия агент не сформировал обоснованный вывод."))
                    trace.append(event("stop_repeat", started, action.req))
                    continue
                actions_taken = history.setdefault(action.req, [])
                key = _action_key(action.action, action.arg)
                if any(_action_key(item["action"], item["arg"]) == key
                       for item in actions_taken):
                    must_submit.append(action.req)
                    trace.append(event("skip_repeated_action", started,
                                       f"{action.req}: {action.action} {action.arg}"))
                    continue
                func = search_document_evidence if action.action == "search" else read_section
                keys = func(state["context"], action.arg)
                old = observations.get(action.req, [])
                previously_seen = {ref for item in actions_taken for ref in item["refs"]}
                new = [ref for ref in keys if ref not in previously_seen]
                actions_taken.append({"action": action.action, "arg": action.arg,
                                      "refs": keys, "new_refs": new})
                observations[action.req] = merge_observations(old, keys)
                trace.append(event(action.action, started,
                                   f"{action.req}: {action.arg} -> {keys}; новые: {new}"))
        return {"observations": observations, "history": history, "must_submit": must_submit,
                "findings": findings, "trace": trace,
                "remaining_steps": state["remaining_steps"] - 1}

    def finalize(state: ContentState):
        existing = {f.requirement_id: f for f in state["findings"]}
        reason = state.get("error")
        if not reason and len(existing) < len(state["requirements"]):
            reason = "Исчерпан лимит шагов."
        results = [existing.get(r.requirement_id) or unknown_finding(r, reason or "Недостаточно данных.")
                   for r in state["requirements"]]
        if not reason:
            reason = ("Не все требования удалось подтвердить."
                      if any(f.status == "unknown" for f in results) else "Проверка завершена.")
        return {"findings": results, "stop_reason": reason}

    graph = StateGraph(ContentState)
    for name, node in (("extract", extract), ("seed", seed), ("decide", decide),
                       ("execute", execute), ("finalize", finalize)):
        graph.add_node(name, node)
    graph.add_edge(START, "extract")
    graph.add_conditional_edges("extract",
        lambda s: "finalize" if s.get("error") else "seed",
        {"finalize": "finalize", "seed": "seed"})
    graph.add_edge("seed", "decide")
    graph.add_conditional_edges("decide", lambda s: "finalize" if s.get("error") else "execute",
                                {"finalize": "finalize", "execute": "execute"})
    graph.add_conditional_edges("execute",
        lambda s: "finalize" if s["remaining_steps"] <= 0 or
            len(s["findings"]) == len(s["requirements"]) else "decide",
        {"finalize": "finalize", "decide": "decide"})
    graph.add_edge("finalize", END)
    return graph.compile()


def run_content(context: AuditContext, model: JsonModel | None = None) -> AgentResult:
    started = perf_counter()
    graph = build_graph(model or get_model())
    state = graph.invoke({"context": context, "requirements": [], "findings": [],
                         "trace": [], "remaining_steps": context.max_steps,
                         "observations": {}, "history": {}, "must_submit": [],
                         "actions": [], "active": []},
                         config={"recursion_limit": 2 * context.max_steps + 10})
    findings = state["findings"]
    status = ("failed" if not state["requirements"] else
              "partial" if state.get("error") or any(f.status == "unknown" for f in findings)
              else "completed")
    return AgentResult(agent="content", status=status, requirements=state["requirements"],
                       findings=findings, trace=state["trace"],
                       duration_s=perf_counter()-started, stop_reason=state["stop_reason"])
