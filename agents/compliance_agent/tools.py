"""Инструменты ComplianceAgent.

* extract_regulatory_requirements — правила из текста методички (LLM или regex);
* inspect_document_properties     — сводка фактических параметров отчёта (читает код, не LLM);
* check_document_structure        — наличие обязательных разделов;
* check_formatting                — детерминированная проверка шрифта, интервалов, отступов, полей;
* check_document_elements         — подписи и ссылки на таблицы и рисунки;
* detect_requirement_conflicts    — конфликты правил из разных источников и приоритеты.

Параметры оформления измеряет код. Если значение надёжно получить нельзя — статус ``unknown``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agents.llm import LLMClient
from schemas import Block, Document, EvidenceRef, Finding

from .extraction import ExtractionResult, extract_requirements
from .rules import ELEMENT, FORMATTING, STRUCTURE, Rule, format_number
from .vocab import section_matches

AGENT = "compliance"
BODY_MIN_CHARS = 50  # короткие строки (титульный лист, подписи) не считаются «основным текстом»
UNKNOWN_SHARE_LIMIT = 0.2
MAX_EVIDENCE = 5

TOLERANCE = {
    "font_size": 0.05,
    "line_spacing": 0.03,
    "first_line_indent": 0.5,
    "margin_left": 0.5,
    "margin_right": 0.5,
    "margin_top": 0.5,
    "margin_bottom": 0.5,
}
MARGIN_KEY = {
    "margin_left": "margin_left_mm",
    "margin_right": "margin_right_mm",
    "margin_top": "margin_top_mm",
    "margin_bottom": "margin_bottom_mm",
}
TEXT_KINDS = {"paragraph", "heading", "caption"}


class ToolArgumentError(ValueError):
    """Аргументы инструмента не прошли проверку."""


# ---------------------------------------------------------------------------
# Вспомогательное
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return "не определено"
    if isinstance(value, float):
        return format_number(value)
    if value is True:
        return "да"
    if value is False:
        return "нет"
    return str(value)


def _ref(doc: Document, block: Block | str, quote: bool = True) -> EvidenceRef:
    if isinstance(block, str):
        return EvidenceRef(doc_id=doc.doc_id, block_id=block)
    return EvidenceRef(doc_id=doc.doc_id, block_id=block.block_id, quote=block.text[:80] if quote else None)


def _finding(
    rule: Rule,
    status: str,
    explanation: str,
    evidence: list[EvidenceRef] | None = None,
    suggestion: str | None = None,
    expected: Any = None,
    actual: Any = None,
) -> Finding:
    return Finding(
        requirement_id=rule.requirement_id,
        agent=AGENT,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        evidence_refs=evidence or [],
        explanation=explanation,
        suggestion=suggestion,
        expected=rule.expected if expected is None else expected,
        actual=actual,
    )


def _is_body(block: Block) -> bool:
    props = block.properties
    return block.kind == "paragraph" and not props.get("is_list") and len(block.text) >= BODY_MIN_CHARS


def detect_report_type(report: Document) -> str | None:
    """Определить тип отчёта (``nir``/``practice``) по началу документа; ``None`` — не удалось."""
    head = " ".join(b.text for b in report.blocks[:30]).lower()
    practice = "практик" in head
    nir = bool(re.search(r"\bнир\b|научно-исследовательск", head))
    if practice and not nir:
        return "practice"
    if nir and not practice:
        return "nir"
    return None


def split_by_applicability(rules: list[Rule], report_type: str | None) -> tuple[list[Rule], list[Rule]]:
    """(применимые, неприменимые). При неизвестном типе отчёта правила «для всех» и частные применимы."""
    applicable: list[Rule] = []
    skipped: list[Rule] = []
    for rule in rules:
        if rule.applies_to == "all" or report_type is None or rule.applies_to == report_type:
            applicable.append(rule)
        else:
            skipped.append(rule)
    return applicable, skipped


# ---------------------------------------------------------------------------
# extract_regulatory_requirements
# ---------------------------------------------------------------------------


def extract_regulatory_requirements(
    guidelines: list[Document],
    llm: LLMClient | None = None,
    cache_dir: Path | str | None = None,
) -> ExtractionResult:
    if not guidelines:
        raise ToolArgumentError("не передан ни один нормативный документ")
    return extract_requirements(guidelines, llm=llm, cache_dir=cache_dir)


# ---------------------------------------------------------------------------
# inspect_document_properties
# ---------------------------------------------------------------------------


def _known(values: list[Any]) -> list[Any]:
    return [v for v in values if v is not None]


def inspect_document_properties(report: Document) -> dict[str, Any]:
    """Сводка фактических параметров: поля, шрифты, интервалы, отступы, заголовки, элементы."""
    is_docx = report.properties.get("format") == "docx"
    summary: dict[str, Any] = {
        "format": report.properties.get("format"),
        "blocks": len(report.blocks),
        "sections": report.properties.get("sections", []),
        "tables": len(report.properties.get("tables", [])),
        "images": report.properties.get("image_count", 0),
        "headings": [b.text for b in report.blocks if b.kind == "heading"],
        "formatting_available": is_docx,
    }
    if not is_docx:
        return summary
    fonts: Counter[str] = Counter()
    sizes: Counter[float] = Counter()
    spacing: Counter[float] = Counter()
    indents: Counter[float] = Counter()
    undefined = 0
    for block in report.blocks:
        if block.kind not in TEXT_KINDS:
            continue
        fonts.update(_known(block.properties.get("font_names", [])))
        sizes.update(_known(block.properties.get("font_sizes_pt", [])))
        undefined += sum(v is None for v in block.properties.get("font_names", []))
        if _is_body(block):
            if block.properties.get("line_spacing") is not None:
                spacing[block.properties["line_spacing"]] += 1
            if block.properties.get("first_line_indent_mm") is not None:
                indents[block.properties["first_line_indent_mm"]] += 1
    summary.update(
        fonts=dict(fonts),
        font_sizes_pt=dict(sizes),
        line_spacing=dict(spacing),
        first_line_indent_mm=dict(indents),
        runs_with_undefined_font=undefined,
    )
    return summary


# ---------------------------------------------------------------------------
# check_document_structure
# ---------------------------------------------------------------------------

_TOC_LINE_RE = re.compile(r"\.{3,}|\t|\s\d+$")


def check_document_structure(report: Document, rules: list[Rule]) -> list[Finding]:
    headings = [b for b in report.blocks if b.kind == "heading"]
    fallback = [
        b
        for b in report.blocks
        if b.kind == "paragraph" and len(b.text) <= 80 and not _TOC_LINE_RE.search(b.text)
    ]
    findings: list[Finding] = []
    for rule in rules:
        if rule.param != "required_section":
            raise ToolArgumentError(f"check_document_structure не умеет проверять {rule.param}")
        name = str(rule.expected)
        match = next((b for b in headings if section_matches(name, b.text)), None)
        loose = False
        if match is None:
            match = next((b for b in fallback if section_matches(name, b.text)), None)
            loose = match is not None
        if match is None:
            findings.append(
                _finding(
                    rule,
                    "violated",
                    f"Раздел «{name}» не найден среди заголовков отчёта.",
                    suggestion=f"Добавьте раздел «{name}» в соответствии с методическими указаниями.",
                    expected=f"раздел «{name}»",
                    actual="отсутствует",
                )
            )
        else:
            note = " (оформлен не стилем заголовка)" if loose else ""
            findings.append(
                _finding(
                    rule,
                    "satisfied",
                    f"Раздел «{name}» найден: «{match.text[:60]}»{note}.",
                    evidence=[_ref(report, match)],
                    expected=f"раздел «{name}»",
                    actual=f"найден ({match.block_id})",
                )
            )
    return findings


# ---------------------------------------------------------------------------
# check_formatting
# ---------------------------------------------------------------------------


def _within(actual: float, expected: float, comparator: str, tolerance: float) -> bool:
    if comparator == "min":
        return actual >= expected - tolerance
    if comparator == "max":
        return actual <= expected + tolerance
    return abs(actual - expected) <= tolerance


def _block_values(rule: Rule, block: Block) -> list[Any]:
    props = block.properties
    if rule.param == "font_name":
        return list(props.get("font_names", [None]) or [None])
    if rule.param == "font_size":
        return list(props.get("font_sizes_pt", [None]) or [None])
    if rule.param == "line_spacing":
        return [props.get("line_spacing")]
    if rule.param == "first_line_indent":
        return [props.get("first_line_indent_mm")]
    if rule.param == "alignment":
        return [props.get("alignment")]
    raise ToolArgumentError(f"неизвестный параметр оформления: {rule.param}")


def _value_ok(rule: Rule, value: Any) -> bool:
    if rule.param == "font_name":
        return str(value).strip().lower() == str(rule.expected).strip().lower()
    if rule.param == "alignment":
        return value == rule.expected
    return _within(float(value), float(rule.expected), rule.comparator, TOLERANCE[rule.param])


def _selected_blocks(rule: Rule, report: Document) -> list[Block]:
    if rule.param in {"font_name", "font_size"}:
        return [b for b in report.blocks if b.kind in TEXT_KINDS and b.properties.get("font_names")]
    return [b for b in report.blocks if _is_body(b)]


def _aggregate_blocks(rule: Rule, report: Document, blocks: list[Block]) -> Finding:
    ok: list[Block] = []
    bad: list[tuple[Block, Any]] = []
    unknown: list[Block] = []
    for block in blocks:
        values = _block_values(rule, block)
        wrong = [v for v in values if v is not None and not _value_ok(rule, v)]
        if wrong:
            bad.append((block, wrong[0]))
        elif any(v is None for v in values) or not values:
            unknown.append(block)
        else:
            ok.append(block)

    total = len(blocks)
    if total == 0:
        return _finding(
            rule,
            "unknown",
            f"В отчёте нет абзацев, к которым применимо требование «{rule.text}».",
        )
    if bad:
        counter = Counter(_fmt(v) for _, v in bad)
        top_value, _ = counter.most_common(1)[0]
        evidence = [_ref(report, b) for b, _ in bad[:MAX_EVIDENCE]]
        listed = ", ".join(b.block_id for b, _ in bad[:MAX_EVIDENCE])
        more = "…" if len(bad) > MAX_EVIDENCE else ""
        return _finding(
            rule,
            "violated",
            f"{rule.title}: требуется {_comparator_text(rule)}{_fmt(rule.expected)}, "
            f"фактически {top_value} — нарушение в {len(bad)} из {total} блоков ({listed}{more}).",
            evidence=evidence,
            suggestion=f"Приведите параметр «{rule.title}» к значению {_comparator_text(rule)}{_fmt(rule.expected)}.",
            expected=f"{_comparator_text(rule)}{_fmt(rule.expected)}".strip(),
            actual=top_value,
        )
    if len(unknown) / total > UNKNOWN_SHARE_LIMIT or not ok:
        return _finding(
            rule,
            "unknown",
            f"{rule.title}: не удалось надёжно определить значение у {len(unknown)} из {total} блоков "
            "(например, параметр задан темой или в символах).",
            evidence=[_ref(report, b) for b in unknown[:MAX_EVIDENCE]],
            suggestion="Проверьте параметр вручную в Word.",
        )
    note = f" У {len(unknown)} блоков значение не определено." if unknown else ""
    return _finding(
        rule,
        "satisfied",
        f"{rule.title}: соответствует требованию ({_comparator_text(rule)}{_fmt(rule.expected)}) в {len(ok)} из {total} блоков.{note}",
        evidence=[_ref(report, b) for b in ok[:3]],
        actual=_fmt(rule.expected),
    )


def _comparator_text(rule: Rule) -> str:
    return {"eq": "", "min": "не менее ", "max": "не более "}[rule.comparator]


def _check_margin(rule: Rule, report: Document) -> Finding:
    sections = report.properties.get("sections") or []
    key = MARGIN_KEY[rule.param]
    bad: list[tuple[dict[str, Any], float]] = []
    unknown = 0
    for section in sections:
        value = section.get(key)
        if value is None:
            unknown += 1
        elif not _within(float(value), float(rule.expected), rule.comparator, TOLERANCE[rule.param]):
            bad.append((section, float(value)))
    if not sections:
        return _finding(rule, "unknown", f"{rule.title}: в документе нет сведений о секциях страницы.")
    if bad:
        evidence = [
            _ref(report, s["first_block_id"], quote=False) for s, _ in bad[:MAX_EVIDENCE] if s.get("first_block_id")
        ]
        values = ", ".join(_fmt(v) for _, v in bad)
        return _finding(
            rule,
            "violated",
            f"{rule.title}: требуется {_comparator_text(rule)}{_fmt(rule.expected)}, "
            f"фактически {values} (секций с нарушением: {len(bad)} из {len(sections)}).",
            evidence=evidence,
            suggestion=f"Установите «{rule.title}» {_comparator_text(rule)}{_fmt(rule.expected)} в параметрах страницы.",
            expected=f"{_comparator_text(rule)}{_fmt(rule.expected)}".strip(),
            actual=bad[0][1],
        )
    if unknown == len(sections):
        return _finding(rule, "unknown", f"{rule.title}: значение полей не определено.")
    first = sections[0].get("first_block_id")
    return _finding(
        rule,
        "satisfied",
        f"{rule.title}: соответствует требованию ({_comparator_text(rule)}{_fmt(rule.expected)}) во всех секциях.",
        evidence=[_ref(report, first, quote=False)] if first else [],
        actual=sections[0].get(key),
    )


def check_formatting(report: Document, rules: list[Rule]) -> list[Finding]:
    findings: list[Finding] = []
    is_docx = report.properties.get("format") == "docx"
    for rule in rules:
        if rule.check_type != FORMATTING:
            raise ToolArgumentError(f"check_formatting не умеет проверять {rule.param}")
        if not is_docx:
            findings.append(
                _finding(
                    rule,
                    "unknown",
                    "Проверка оформления возможна только для DOCX: в PDF параметры форматирования не извлекаются.",
                    suggestion="Загрузите отчёт в формате DOCX.",
                )
            )
        elif rule.param in MARGIN_KEY:
            findings.append(_check_margin(rule, report))
        else:
            findings.append(_aggregate_blocks(rule, report, _selected_blocks(rule, report)))
    return findings


# ---------------------------------------------------------------------------
# check_document_elements
# ---------------------------------------------------------------------------

_CAPTION_NUM_RE = re.compile(
    r"^\s*(?P<kind>таблица|рисунок|рис\.)\s*(?P<num>[А-ЯA-Z]?[.\-]?\d+(?:\.\d+)*)", re.IGNORECASE
)


def _caption_number(block: Block, word: str) -> str | None:
    match = _CAPTION_NUM_RE.match(block.text)
    if not match:
        return None
    kind = match.group("kind").lower()
    if (word == "table") != (kind == "таблица"):
        return None
    return match.group("num")


def _is_caption(block: Block | None, word: str) -> bool:
    return block is not None and block.kind == "caption" and _caption_number(block, word) is not None


def _referenced(report: Document, number: str, word: str) -> bool:
    prefix = r"табл\w*\.?" if word == "table" else r"рис\w*\.?"
    pattern = re.compile(rf"{prefix}\s*(?:№\s*)?{re.escape(number)}(?![\d])", re.IGNORECASE)
    for block in report.blocks:
        if block.kind in {"table_cell", "caption", "toc"}:
            continue
        if pattern.search(block.text):
            return True
    return False


def check_document_elements(report: Document, rules: list[Rule]) -> list[Finding]:
    order = {b.block_id: i for i, b in enumerate(report.blocks)}
    tables = report.properties.get("tables", [])
    figures = [b for b in report.blocks if b.properties.get("has_image")]
    findings: list[Finding] = []

    def neighbour(block: Block, delta: int) -> Block | None:
        index = order[block.block_id] + delta
        return report.blocks[index] if 0 <= index < len(report.blocks) else None

    for rule in rules:
        if rule.check_type != ELEMENT:
            raise ToolArgumentError(f"check_document_elements не умеет проверять {rule.param}")
        if report.properties.get("format") != "docx":
            findings.append(
                _finding(rule, "unknown", "Элементы документа проверяются только в DOCX.", suggestion="Загрузите DOCX.")
            )
            continue

        if rule.param == "table_caption":
            if not tables:
                findings.append(_finding(rule, "not_applicable", "В отчёте нет таблиц."))
                continue
            missing: list[str] = []
            for table in tables:
                first = table.get("first_block_id")
                if first is None or first not in order:
                    continue
                first_block = report.blocks[order[first]]
                if not _is_caption(neighbour(first_block, -1), "table"):
                    missing.append(first)
            findings.append(_caption_finding(rule, report, missing, len(tables), "таблиц", "«Таблица N — Название» над таблицей"))

        elif rule.param == "figure_caption":
            if not figures:
                findings.append(_finding(rule, "not_applicable", "В отчёте нет рисунков."))
                continue
            missing = []
            for block in figures:
                if not (_is_caption(neighbour(block, 1), "figure") or _is_caption(neighbour(block, -1), "figure")):
                    missing.append(block.block_id)
            findings.append(_caption_finding(rule, report, missing, len(figures), "рисунков", "«Рисунок N — Название» под рисунком"))

        elif rule.param in {"table_reference", "figure_reference"}:
            word = "table" if rule.param == "table_reference" else "figure"
            captions = [(b, _caption_number(b, word)) for b in report.blocks if b.kind == "caption"]
            captions = [(b, n) for b, n in captions if n]
            label = "таблиц" if word == "table" else "рисунков"
            if not captions:
                has_elements = bool(tables) if word == "table" else bool(figures)
                findings.append(
                    _finding(
                        rule,
                        "unknown" if has_elements else "not_applicable",
                        f"Нумерованных подписей {label} нет, поэтому проверить ссылки в тексте нельзя."
                        if has_elements
                        else f"В отчёте нет {label}.",
                    )
                )
                continue
            unreferenced = [b for b, n in captions if not _referenced(report, n, word)]
            if unreferenced:
                findings.append(
                    _finding(
                        rule,
                        "violated",
                        f"На {len(unreferenced)} из {len(captions)} {label} нет ссылки в тексте: "
                        + ", ".join(b.text[:30] for b in unreferenced[:MAX_EVIDENCE]) + ".",
                        evidence=[_ref(report, b) for b in unreferenced[:MAX_EVIDENCE]],
                        suggestion="Добавьте в текст ссылки вида «(таблица 1)» / «(рисунок 1)».",
                        expected="ссылка на каждый элемент",
                        actual=f"без ссылки: {len(unreferenced)}",
                    )
                )
            else:
                findings.append(
                    _finding(
                        rule,
                        "satisfied",
                        f"На все {len(captions)} {label} есть ссылки в тексте.",
                        evidence=[_ref(report, captions[0][0])],
                    )
                )
        else:
            raise ToolArgumentError(f"неизвестный элемент: {rule.param}")
    return findings


def _caption_finding(
    rule: Rule, report: Document, missing: list[str], total: int, label: str, example: str
) -> Finding:
    if missing:
        return _finding(
            rule,
            "violated",
            f"Нет подписи у {len(missing)} из {total} {label} ({', '.join(missing[:MAX_EVIDENCE])}).",
            evidence=[_ref(report, m) for m in missing[:MAX_EVIDENCE]],
            suggestion=f"Добавьте подпись по образцу {example}.",
            expected="подпись у каждого элемента",
            actual=f"без подписи: {len(missing)}",
        )
    return _finding(rule, "satisfied", f"У всех {total} {label} есть подпись.", actual="подписи есть")


# ---------------------------------------------------------------------------
# detect_requirement_conflicts
# ---------------------------------------------------------------------------


@dataclass
class ConflictReport:
    overridden: dict[str, str] = field(default_factory=dict)  # проигравшее правило -> победившее
    unresolved: list[tuple[str, str]] = field(default_factory=list)  # пары правил без приоритета

    @property
    def unresolved_ids(self) -> set[str]:
        return {rid for pair in self.unresolved for rid in pair}


def detect_requirement_conflicts(rules: list[Rule], priority: list[str] | None = None) -> ConflictReport:
    """Найти правила с одним предметом и разными значениями из разных источников.

    ``priority`` — doc_id источников от более приоритетного к менее приоритетному.
    Без приоритета конфликт остаётся неразрешённым — нужно уточнение у пользователя.
    """
    priority = priority or []
    rank = {doc_id: index for index, doc_id in enumerate(priority)}
    report = ConflictReport()
    groups: dict[tuple[str, ...], list[Rule]] = {}
    for rule in rules:
        groups.setdefault(rule.subject, []).append(rule)

    for group in groups.values():
        for i, left in enumerate(group):
            for right in group[i + 1 :]:
                if left.expected == right.expected or left.source_ref.doc_id == right.source_ref.doc_id:
                    continue
                left_rank = rank.get(left.source_ref.doc_id)
                right_rank = rank.get(right.source_ref.doc_id)
                if left_rank is not None and right_rank is not None and left_rank != right_rank:
                    winner, loser = (left, right) if left_rank < right_rank else (right, left)
                    report.overridden[loser.requirement_id] = winner.requirement_id
                elif left_rank is not None and right_rank is None:
                    report.overridden[right.requirement_id] = left.requirement_id
                elif right_rank is not None and left_rank is None:
                    report.overridden[left.requirement_id] = right.requirement_id
                else:
                    report.unresolved.append((left.requirement_id, right.requirement_id))
    report.unresolved = [
        pair for pair in report.unresolved if not (set(pair) & set(report.overridden))
    ]
    return report


# ---------------------------------------------------------------------------
# Реестр инструментов и проверка аргументов
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    name: str
    required_args: tuple[str, ...]
    description: str


TOOL_SPECS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec("extract_regulatory_requirements", ("guidelines",), "Правила из текста методички"),
        ToolSpec("detect_requirement_conflicts", ("rules",), "Конфликты правил из разных источников"),
        ToolSpec("inspect_document_properties", ("report",), "Фактические параметры отчёта"),
        ToolSpec("check_document_structure", ("report", "rules"), "Обязательные разделы"),
        ToolSpec("check_formatting", ("report", "rules"), "Шрифты, интервалы, отступы, поля"),
        ToolSpec("check_document_elements", ("report", "rules"), "Подписи и ссылки на таблицы и рисунки"),
    )
}

CHECK_TOOL_BY_TYPE: dict[str, str] = {
    STRUCTURE: "check_document_structure",
    FORMATTING: "check_formatting",
    ELEMENT: "check_document_elements",
}

CHECK_FUNCTIONS: dict[str, Callable[[Document, list[Rule]], list[Finding]]] = {
    "check_document_structure": check_document_structure,
    "check_formatting": check_formatting,
    "check_document_elements": check_document_elements,
}


def validate_tool_args(tool: str, args: dict[str, Any]) -> None:
    spec = TOOL_SPECS.get(tool)
    if spec is None:
        raise ToolArgumentError(f"неизвестный инструмент: {tool}")
    for name in spec.required_args:
        value = args.get(name)
        if value is None or (isinstance(value, (list, dict)) and not value):
            raise ToolArgumentError(f"{tool}: отсутствует аргумент {name}")


__all__ = [
    "AGENT",
    "CHECK_FUNCTIONS",
    "CHECK_TOOL_BY_TYPE",
    "ConflictReport",
    "TOOL_SPECS",
    "ToolArgumentError",
    "check_document_elements",
    "check_document_structure",
    "check_formatting",
    "detect_report_type",
    "detect_requirement_conflicts",
    "extract_regulatory_requirements",
    "inspect_document_properties",
    "split_by_applicability",
    "validate_tool_args",
]
