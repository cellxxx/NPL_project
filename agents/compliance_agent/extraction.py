"""Извлечение формализованных правил из текста методички.

Два режима:
* LLM — структурированный JSON по фрагментам методички (длинные документы режутся на окна);
* regex-fallback — детерминированный разбор типовых формулировок, работает без ключа и сети.

Требования с неподдерживаемой семантикой (например, диапазон полей) не извлекаются:
лучше пропустить правило, чем проверить его неверно.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.llm import LLMClient, LLMError
from schemas import Block, Document, EvidenceRef

from .prompts import EXTRACTION_SYSTEM, EXTRACTION_USER, PROMPT_VERSION
from .rules import PARAM_CHECK_TYPE, Rule, RuleError, build_rule
from .vocab import canonical_name, find_vocab_names

CHUNK_CHARS = 6000


@dataclass
class ExtractionResult:
    rules: list[Rule] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    llm_calls: int = 0
    mode: str = "regex"  # regex | llm | llm+regex


# ---------------------------------------------------------------------------
# Regex-fallback
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z«\"(])|\n+")
_NUM = r"(\d+(?:[.,]\d+)?)"
_FONT_NAMES = (
    "Times New Roman",
    "Liberation Serif",
    "Arial",
    "Calibri",
    "Cambria",
    "Courier New",
    "Verdana",
    "Tahoma",
    "Georgia",
    "Garamond",
)
# предложения про заголовки/подписи/сноски описывают другое оформление — не путаем с основным текстом
_NOT_BODY_RE = re.compile(
    r"заголовк|названи|наименовани|подпис|сноск|колонтитул|номер\w*\s+страниц|перед\s|после\s|"
    r"титульн|таблиц|рисун|иллюстрац|формул|приложени|организац|гриф|удк|идентифицирующ|данные\s+под|шифр|по\s+центру\s+страницы|прописн"
)
_STRUCT_TRIGGER_RE = re.compile(
    r"структур|должен\s+содержать|должна\s+содержать|должны\s+содержать|включа\w+|состо\w+\s+из|"
    r"следующ\w+\s+(?:структурн\w+\s+)?элемент|обязательн",
    re.IGNORECASE,
)
_OPTIONAL_RE = re.compile(
    r"при\s+необходимости|при\s+наличии|допускается|разрешается|рекоменду\w+|по\s+желанию|может\s+быть|могут\s+быть",
    re.IGNORECASE,
)
_NAMING_RE = re.compile(r"наименовани\w+\s+структурн", re.IGNORECASE)
_MIN_RE = re.compile(r"не\s+менее|не\s+меньше|минимум|минимальн|\bот\s*$", re.IGNORECASE)
_MAX_RE = re.compile(r"не\s+более|не\s+больше|максимум|максимальн|\bдо\s*$", re.IGNORECASE)
_SIDE_WORD = r"(?:лев(?:ое|ый|ого)|прав(?:ое|ый|ого)|верхн(?:ее|ий|его)|нижн(?:ее|ий|его))"
_SIDE_RE = re.compile(_SIDE_WORD, re.IGNORECASE)
_SIDE_PARAM = {"лев": "margin_left", "пра": "margin_right", "вер": "margin_top", "ниж": "margin_bottom"}


def _applies_to(sentence: str) -> str:
    low = sentence.lower()
    practice = "практик" in low
    # «НИР» без указания типа отчёта (как в самом ГОСТ о НИР) не сужает применимость
    nir = bool(re.search(r"отч[её]т\w*\s+(?:по|о)\s+(?:нир|научно)|для\s+(?:нир|научно)", low))
    if practice and not nir:
        return "practice"
    if nir and not practice and re.search(r"только|лишь|специальн", low):
        return "nir"
    return "all"


def _comparator(sentence: str, position: int) -> str:
    before = sentence[max(0, position - 22) : position].lower()
    if _MIN_RE.search(before):
        return "min"
    if _MAX_RE.search(before):
        return "max"
    return "eq"


def _strip_bullet(text: str) -> str:
    return re.sub(r"^[\s\-–—•*·]+|^\d+[.)]\s+", "", text).strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def _formatting_rules(sentence: str, ref: EvidenceRef) -> list[Rule]:
    rules: list[Rule] = []
    low = sentence.lower()
    applies = _applies_to(sentence)

    def add(param: str, expected: Any, comparator: str = "eq") -> None:
        try:
            rules.append(build_rule(param, expected, ref, applies, comparator=comparator))
        except RuleError:
            pass

    # поля страницы: «левое — 30 мм, правое — не менее 10 мм», «верхнее и нижнее — 20 мм»
    pair = re.compile(
        rf"(?P<sides>{_SIDE_WORD}(?:\s*(?:,|и)\s*{_SIDE_WORD})*)\s*(?:пол(?:я|е|ей)?)?\s*[—–:\-]?\s*"
        rf"(?P<prefix>не\s+(?:менее|более)\s+)?(?P<num>\d+(?:[.,]\d+)?)\s*(?P<unit>мм|см)",
        re.IGNORECASE,
    )
    for match in pair.finditer(sentence):
        comparator = "eq"
        if match.group("prefix"):
            comparator = "min" if "менее" in match.group("prefix").lower() else "max"
        value = f"{match.group('num')} {match.group('unit')}"
        for side in _SIDE_RE.finditer(match.group("sides")):
            add(_SIDE_PARAM[side.group(0).lower()[:3]], value, comparator)

    body_context = not _NOT_BODY_RE.search(low)

    if body_context and re.search(r"шрифт|гарнитур|кегл", low):
        found_font = None
        for name in _FONT_NAMES:
            if name.lower() in low:
                found_font = name
                break
        if found_font:
            add("font_name", found_font)

        range_match = re.search(rf"{_NUM}\s*[–—\-]\s*{_NUM}\s*(?:пт|pt|пункт)", low)
        if range_match:
            add("font_size", range_match.group(1), "min")
            add("font_size", range_match.group(2), "max")
        else:
            size = re.search(rf"(?:размер\w*|кегл\w*)[^\d]{{0,25}}?{_NUM}(?!\s*(?:мм|см))", low)
            if not size:
                size = re.search(rf"{_NUM}\s*(?:пт\b|pt\b|пункт\w*)", low)
            if size:
                add("font_size", size.group(1), _comparator(low, size.start(1)))

    if body_context and "интервал" in low:
        words = re.search(r"(одинарн\w*|полуторн\w*|полтора|двойн\w*|через\s+один|через\s+два)", low)
        number = re.search(rf"{_NUM}\s*(?:межстрочн\w+\s+)?интервал|интервал\w*\s*(?:[—–:\-]|равен|должен\s+быть)?\s*{_NUM}(?!\s*(?:мм|см|пт|pt))", low)
        if words:
            add("line_spacing", words.group(1))
        elif number:
            add("line_spacing", number.group(1) or number.group(2))

    if body_context:
        indent = re.search(rf"(?:абзацн\w+\s+отступ|красн\w+\s+строк)\w*[^\d]{{0,80}}?{_NUM}\s*(мм|см)", low)
        if indent:
            add("first_line_indent", f"{indent.group(1)} {indent.group(2)}", _comparator(low, indent.start(1)))
        align = re.search(r"выравнива\w*[^.]{0,40}?(ширин\w+|левому\s+краю|центру|правому\s+краю)", low)
        if align:
            add("alignment", align.group(1))
    return rules


def _element_rules(sentence: str, ref: EvidenceRef) -> list[Rule]:
    low = sentence.lower()
    applies = _applies_to(sentence)
    rules: list[Rule] = []

    def add(param: str) -> None:
        try:
            rules.append(build_rule(param, True, ref, applies))
        except RuleError:
            pass

    has_table = "таблиц" in low
    has_figure = bool(re.search(r"рисун|иллюстрац", low))
    must = bool(re.search(r"долж\w+|необходимо|следует|обязательн|нумеруют|нумеруются|имеют|снабжа", low))
    if not must:
        return rules
    if has_table and re.search(r"ссылк", low):
        add("table_reference")
    about_reference = bool(re.search(r"ссыл", low))  # «при ссылке пишут слово „таблица“ и номер» — не про подпись
    if has_table and not about_reference and re.search(r"названи|подпис|заголов|таблиц\w*.{0,60}(?:нумер|номер)", low):
        add("table_caption")
    if has_figure and re.search(r"ссылк", low):
        add("figure_reference")
    if has_figure and not about_reference and re.search(
        r"названи|подпис|(?:рисун|иллюстрац)\w*.{0,120}(?:нумер|номер)", low
    ):
        add("figure_caption")
    return rules


def _section_rules(segments: list[str], ref: EvidenceRef) -> list[Rule]:
    rules: list[Rule] = []
    applies = _applies_to(" ".join(segments))
    for segment in segments:
        if _OPTIONAL_RE.search(segment):
            continue
        for name in find_vocab_names(segment):
            try:
                rules.append(build_rule("required_section", name, ref, applies))
            except RuleError:
                pass
    return rules


def extract_rules_regex(blocks: list[Block], doc_id: str) -> list[Rule]:
    rules: list[Rule] = []
    list_mode = False
    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        ref_block = EvidenceRef(doc_id=doc_id, block_id=block.block_id, quote=text[:200])

        # элементы маркированного списка после «Отчёт должен содержать:»
        if list_mode:
            entry = _strip_bullet(text)
            if len(entry) <= 80:
                name = None if _OPTIONAL_RE.search(entry) else canonical_name(entry)
                if name:
                    rules.extend(_section_rules([name], ref_block))
                continue  # короткий пункт списка (известный, необязательный или незнакомый): список продолжается
            list_mode = False
        list_mode = bool(text.endswith(":") and _STRUCT_TRIGGER_RE.search(text))

        for sentence in _sentences(text):
            ref = EvidenceRef(doc_id=doc_id, block_id=block.block_id, quote=sentence[:200])
            if not _OPTIONAL_RE.search(sentence):  # «допускается», «при необходимости» — не обязательные требования
                rules.extend(_formatting_rules(sentence, ref))
                rules.extend(_element_rules(sentence, ref))
            if _NAMING_RE.search(sentence):
                continue  # перечень наименований элементов, а не требование их наличия
            names = find_vocab_names(sentence)
            if re.search(r"рекоменду\w+|допускается|разрешается", sentence, re.IGNORECASE):
                continue
            if _STRUCT_TRIGGER_RE.search(sentence) and (
                len(names) >= 2 or (names and re.search(r"обязательн", sentence, re.IGNORECASE))
            ):
                # делим по запятым/точкам с запятой, чтобы отсеять «при необходимости»
                segments = [seg for seg in re.split(r"[,;:]", sentence) if seg.strip()]
                rules.extend(_section_rules(segments, ref))
    return _dedupe(rules)


def _dedupe(rules: list[Rule]) -> list[Rule]:
    seen: set[str] = set()
    unique: list[Rule] = []
    for rule in rules:
        if rule.requirement_id in seen:
            continue
        seen.add(rule.requirement_id)
        unique.append(rule)
    return unique


# ---------------------------------------------------------------------------
# LLM-извлечение
# ---------------------------------------------------------------------------


def chunk_blocks(blocks: list[Block], max_chars: int = CHUNK_CHARS) -> list[list[Block]]:
    chunks: list[list[Block]] = []
    current: list[Block] = []
    size = 0
    for block in blocks:
        length = len(block.text) + len(block.block_id) + 4
        if current and size + length > max_chars:
            chunks.append(current)
            current, size = [], 0
        current.append(block)
        size += length
    if current:
        chunks.append(current)
    return chunks


def _cache_path(cache_dir: Path, llm_name: str, chunk_text: str) -> Path:
    digest = hashlib.sha256(f"{PROMPT_VERSION}|{llm_name}|{chunk_text}".encode("utf-8")).hexdigest()[:32]
    return cache_dir / f"rules_{digest}.json"


def _llm_chunk(
    llm: LLMClient,
    chunk: list[Block],
    cache_dir: Path | None,
) -> tuple[list[dict[str, Any]], bool]:
    """Вернуть (сырые элементы, был_ли_вызов_модели)."""
    chunk_text = "\n".join(f"[{b.block_id}] {b.text}" for b in chunk)
    path = None
    if cache_dir is not None:
        path = _cache_path(cache_dir, str(getattr(llm, "name", "llm")), chunk_text)
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8")), False
            except (OSError, json.JSONDecodeError):
                pass
    response = llm.complete_json(EXTRACTION_SYSTEM, EXTRACTION_USER.format(chunk=chunk_text))
    if isinstance(response, dict):
        response = response.get("requirements") or response.get("items") or []
    if not isinstance(response, list):
        raise LLMError("Ожидался JSON-массив требований")
    if path is not None:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
            path.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    return response, True


def _rules_from_llm_items(
    items: list[Any],
    chunk: list[Block],
    doc_id: str,
    warnings: list[str],
) -> list[Rule]:
    by_id = {b.block_id: b for b in chunk}
    rules: list[Rule] = []
    for item in items:
        if not isinstance(item, dict):
            warnings.append("пропущен элемент ответа LLM: не объект")
            continue
        param = item.get("param")
        block_id = item.get("block_id")
        if param not in PARAM_CHECK_TYPE:
            warnings.append(f"пропущено требование с неизвестным param={param!r}")
            continue
        if block_id not in by_id:
            warnings.append(f"пропущено требование {param}: block_id={block_id!r} нет во фрагменте")
            continue
        source = by_id[block_id]
        quote = str(item.get("quote") or source.text)[:200]
        ref = EvidenceRef(doc_id=doc_id, block_id=source.block_id, quote=quote)
        try:
            rules.append(
                build_rule(
                    param,
                    item.get("expected"),
                    ref,
                    applies_to=str(item.get("applies_to") or "all"),
                    comparator=str(item.get("comparator") or "eq"),
                )
            )
        except RuleError as exc:
            warnings.append(f"пропущено требование {param}: {exc}")
    return rules


def extract_requirements(
    guidelines: list[Document],
    llm: LLMClient | None = None,
    cache_dir: Path | str | None = None,
) -> ExtractionResult:
    """Извлечь правила из всех нормативных документов (методичка, шаблон)."""
    result = ExtractionResult()
    cache = Path(cache_dir) if cache_dir is not None else None
    used_llm = used_regex = False
    all_rules: list[Rule] = []

    for doc in guidelines:
        if not doc.blocks:
            result.warnings.append(f"документ {doc.name} не содержит текста")
            continue
        for chunk in chunk_blocks(doc.blocks):
            if llm is not None:
                try:
                    items, called = _llm_chunk(llm, chunk, cache)
                    result.llm_calls += int(called)
                    all_rules.extend(_rules_from_llm_items(items, chunk, doc.doc_id, result.warnings))
                    used_llm = True
                    continue
                except LLMError as exc:
                    result.warnings.append(f"LLM недоступна для фрагмента {chunk[0].block_id}: {exc}; использован regex")
            all_rules.extend(extract_rules_regex(chunk, doc.doc_id))
            used_regex = True

    result.rules = _dedupe(all_rules)
    result.mode = "llm+regex" if used_llm and used_regex else ("llm" if used_llm else "regex")
    return result
