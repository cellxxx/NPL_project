import re
from collections import Counter
from time import perf_counter

from schemas import AuditContext, EvidenceRef, Finding, Requirement, ToolEvent

from .state import Action, Extraction

MAX_BLOCK_CHARS = 850
MAX_SOURCE_CHARS = 10000
MAX_RESULTS = 3
MAX_OBSERVATIONS = 4

_STOP = {"для", "при", "или", "что", "как", "это", "надо", "нужно", "быть",
         "были", "было", "свой", "данный", "отчёт", "отчет", "работа"}


def source_blocks(context: AuditContext):
    return {
        f"s{i}": (doc, block)
        for i, (doc, block) in enumerate(
            ((d, b) for d in context.documents if d.role in ("assignment", "comments")
             for b in d.blocks if b.text.strip()), 1)
    }


def report_blocks(context: AuditContext):
    return {
        f"b{i}": (doc, block)
        for i, (doc, block) in enumerate(
            ((d, b) for d in context.documents if d.role == "report"
             for b in d.blocks if b.text.strip()), 1)
    }


def source_text(context: AuditContext) -> str:
    lines = [f"[{key}] ({doc.role}) {block.text}"
             for key, (doc, block) in source_blocks(context).items()]
    text = "\n".join(lines)
    if len(text) > MAX_SOURCE_CHARS:
        raise ValueError("Задание/замечания слишком длинные для MVP: выдели пункты требований.")
    return text


def build_requirements(context: AuditContext, extracted: Extraction):
    src = source_blocks(context)
    result = []
    seen = set()
    for task in extracted.tasks:
        if task.source not in src or not task.task.strip():
            raise ValueError(f"LLM вернула некорректное требование: {task.source}")
        key = (task.source, task.task.casefold().strip())
        if key in seen:
            continue
        seen.add(key)
        doc, block = src[task.source]
        result.append(Requirement(
            requirement_id=f"content-{len(result)+1:03d}", text=task.task.strip(),
            category="content", source_ref=EvidenceRef(doc_id=doc.doc_id,
                block_id=block.block_id, quote=block.text[:MAX_BLOCK_CHARS])))
    return result


def _tokens(text: str):
    return Counter(word[:5] for word in re.findall(r"\w+", text.lower().replace("ё", "е"))
                   if (len(word) >= 3 or (len(word) >= 2 and any(c.isdigit() for c in word)))
                   and word not in _STOP)


def search_document_evidence(context: AuditContext, query: str) -> list[str]:
    query_terms = _tokens(query)
    scored = []
    for key, (_, block) in report_blocks(context).items():
        terms = _tokens((block.section or "") + " " + block.text)
        score = sum(min(count, terms[term]) for term, count in query_terms.items())
        if score:
            scored.append((score, key))
    scored.sort(key=lambda pair: (-pair[0], int(pair[1][1:])))
    return [key for _, key in scored[:MAX_RESULTS]]


def read_section(context: AuditContext, name: str) -> list[str]:
    name = name.casefold().strip()
    if not name:
        return []
    return [key for key, (_, b) in report_blocks(context).items()
            if b.section and name in b.section.casefold()][:MAX_RESULTS]


def sections(context: AuditContext) -> list[str]:
    return list(dict.fromkeys(b.section for _, b in report_blocks(context).values()
                              if b.section))[:30]


def observations_text(context: AuditContext, keys: list[str]) -> str:
    blocks = report_blocks(context)
    return "\n".join(f"[{key}] ({blocks[key][1].section or 'без раздела'}) "
                     f"{blocks[key][1].text[:MAX_BLOCK_CHARS]}"
                     for key in keys if key in blocks)


def merge_observations(old: list[str], new: list[str]) -> list[str]:
    return list(dict.fromkeys([*new, *old]))[:MAX_OBSERVATIONS]


def validate_finding(context: AuditContext, requirement: Requirement,
                     action: Action, observed: list[str]) -> Finding:
    blocks = report_blocks(context)
    provided = list(dict.fromkeys(action.refs))
    refs_ok = all(key in observed and key in blocks for key in provided)
    evidence = []
    if refs_ok:
        for key in provided:
            doc, block = blocks[key]
            evidence.append(EvidenceRef(doc_id=doc.doc_id, block_id=block.block_id,
                                        quote=block.text[:MAX_BLOCK_CHARS]))
    status = action.status
    explanation = action.why or "Модель не предоставила обоснование."
    if not refs_ok or (status != "unknown" and (not evidence or not action.why.strip())):
        status = "unknown"
        evidence = []
        explanation = "Нельзя подтвердить вывод: ссылка отсутствует или некорректна."
    return Finding(requirement_id=requirement.requirement_id, agent="content",
                   status=status, evidence_refs=evidence,
                   explanation=explanation, suggestion=action.suggestion or None)


def unknown_finding(req: Requirement, reason: str) -> Finding:
    return Finding(requirement_id=req.requirement_id, agent="content",
                   status="unknown", explanation=reason)


def event(name: str, start: float, detail: str = "", error: bool = False):
    return ToolEvent(tool_name=name, duration_s=perf_counter()-start,
                     status="error" if error else "ok", detail=detail)
