"""Формализованные правила ComplianceAgent и нормализация их значений.

Правило — атомарное проверяемое условие, извлечённое из методички (LLM или regex-fallback).
Профиль ГОСТ нигде не зашит: набор правил целиком определяется текстом методички.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from schemas import EvidenceRef

from .vocab import canonical_name

STRUCTURE = "structure"
FORMATTING = "formatting"
ELEMENT = "element"

# параметр -> тип проверки
PARAM_CHECK_TYPE: dict[str, str] = {
    "required_section": STRUCTURE,
    "font_name": FORMATTING,
    "font_size": FORMATTING,
    "line_spacing": FORMATTING,
    "first_line_indent": FORMATTING,
    "alignment": FORMATTING,
    "margin_left": FORMATTING,
    "margin_right": FORMATTING,
    "margin_top": FORMATTING,
    "margin_bottom": FORMATTING,
    "table_caption": ELEMENT,
    "figure_caption": ELEMENT,
    "table_reference": ELEMENT,
    "figure_reference": ELEMENT,
}

APPLIES_TO = ("all", "nir", "practice")

# сравнение: eq — равно, min — не менее, max — не более
COMPARATORS = ("eq", "min", "max")
NUMERIC_PARAMS = {
    "font_size",
    "line_spacing",
    "first_line_indent",
    "margin_left",
    "margin_right",
    "margin_top",
    "margin_bottom",
}

PARAM_TITLES: dict[str, str] = {
    "required_section": "Обязательный раздел",
    "font_name": "Шрифт",
    "font_size": "Размер шрифта, пт",
    "line_spacing": "Межстрочный интервал",
    "first_line_indent": "Абзацный отступ, мм",
    "alignment": "Выравнивание текста",
    "margin_left": "Левое поле, мм",
    "margin_right": "Правое поле, мм",
    "margin_top": "Верхнее поле, мм",
    "margin_bottom": "Нижнее поле, мм",
    "table_caption": "Подписи к таблицам",
    "figure_caption": "Подписи к рисункам",
    "table_reference": "Ссылки на таблицы в тексте",
    "figure_reference": "Ссылки на рисунки в тексте",
}


@dataclass(frozen=True)
class Rule:
    requirement_id: str
    param: str
    expected: Any
    text: str
    source_ref: EvidenceRef
    applies_to: str = "all"
    comparator: str = "eq"

    @property
    def check_type(self) -> str:
        return PARAM_CHECK_TYPE[self.param]

    @property
    def title(self) -> str:
        return PARAM_TITLES[self.param]

    @property
    def subject(self) -> tuple[str, ...]:
        """Предмет правила: два правила с одним предметом и разными значениями конфликтуют."""
        if self.param == "required_section":
            return (self.param, str(self.expected).lower())
        return (self.param, self.applies_to, self.comparator)


class RuleError(ValueError):
    """Значение правила не удалось привести к нормальной форме."""


_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
_SPACING_WORDS = {
    "одинарн": 1.0,
    "полуторн": 1.5,
    "полтор": 1.5,
    "двойн": 2.0,
    "через два": 2.0,
    "через один": 1.0,
}
_ALIGNMENT_WORDS = {
    "justify": "justify",
    "both": "justify",
    "ширин": "justify",
    "left": "left",
    "лев": "left",
    "center": "center",
    "centre": "center",
    "центр": "center",
    "right": "right",
    "прав": "right",
}


def _to_float(value: Any) -> float:
    if isinstance(value, bool):
        raise RuleError("булево значение вместо числа")
    if isinstance(value, (int, float)):
        return float(value)
    match = _NUMBER_RE.search(str(value))
    if not match:
        raise RuleError(f"не число: {value!r}")
    return float(match.group(0).replace(",", "."))


def _to_mm(value: Any) -> float:
    """Число в мм; строки с «см» переводятся, числа без единиц считаются миллиметрами."""
    number = _to_float(value)
    if isinstance(value, str) and re.search(r"\bсм\b|\bcm\b", value.lower()):
        number *= 10
    return round(number, 2)


def normalize_expected(param: str, value: Any) -> Any:
    """Привести ожидаемое значение к канонической форме или выбросить ``RuleError``."""
    if param not in PARAM_CHECK_TYPE:
        raise RuleError(f"неизвестный параметр: {param}")
    if param == "required_section":
        text = re.sub(r"\s+", " ", str(value)).strip(" .:;")
        if not text:
            raise RuleError("пустое название раздела")
        return canonical_name(text) or text
    if param == "font_name":
        text = str(value).strip(" .,;\"'«»")
        if not text:
            raise RuleError("пустое название шрифта")
        return text
    if param == "font_size":
        number = _to_float(value)
        if not 6 <= number <= 72:
            raise RuleError(f"недопустимый размер шрифта: {number}")
        return round(number, 1)
    if param == "line_spacing":
        if isinstance(value, str):
            lowered = value.lower()
            for stem, number in _SPACING_WORDS.items():
                if stem in lowered:
                    return number
        number = _to_float(value)
        if not 0.5 <= number <= 4:
            raise RuleError(f"недопустимый интервал: {number}")
        return round(number, 2)
    if param in {"first_line_indent", "margin_left", "margin_right", "margin_top", "margin_bottom"}:
        number = _to_mm(value)
        if not 0 <= number <= 300:
            raise RuleError(f"недопустимое значение в мм: {number}")
        return number
    if param == "alignment":
        lowered = str(value).lower()
        for stem, canonical in _ALIGNMENT_WORDS.items():
            if stem in lowered:
                return canonical
        raise RuleError(f"неизвестное выравнивание: {value!r}")
    # элементы документа: проверка «есть/нет»
    return True


def format_number(value: float) -> str:
    return f"{value:g}"


def make_requirement_id(param: str, expected: Any, applies_to: str = "all", comparator: str = "eq") -> str:
    """Стабильный ID, не зависящий от порядка извлечения и от того, LLM это или regex."""
    if isinstance(expected, bool):
        value = ""
    elif isinstance(expected, float):
        value = {"eq": "", "min": "ge", "max": "le"}[comparator] + format_number(expected)
    else:
        value = re.sub(r"\s+", "_", str(expected).strip().lower())
    base = f"cmp.{param}" + (f".{value}" if value else "")
    return base if applies_to == "all" else f"{base}@{applies_to}"


def describe_expected(param: str, expected: Any, comparator: str = "eq") -> str:
    """Короткое человекочитаемое представление требования."""
    if param == "required_section":
        return f"Раздел «{expected}» обязателен"
    if param == "alignment":
        names = {"justify": "по ширине", "left": "по левому краю", "center": "по центру", "right": "по правому краю"}
        return f"Выравнивание текста: {names.get(expected, expected)}"
    if param in {"table_caption", "figure_caption", "table_reference", "figure_reference"}:
        return PARAM_TITLES[param]
    value = format_number(expected) if isinstance(expected, float) else str(expected)
    prefix = {"eq": "", "min": "не менее ", "max": "не более "}[comparator]
    return f"{PARAM_TITLES[param]}: {prefix}{value}"


def build_rule(
    param: str,
    expected: Any,
    source_ref: EvidenceRef,
    applies_to: str = "all",
    text: str | None = None,
    comparator: str = "eq",
) -> Rule:
    normalized = normalize_expected(param, expected)
    if applies_to not in APPLIES_TO:
        applies_to = "all"
    if comparator not in COMPARATORS or param not in NUMERIC_PARAMS:
        comparator = "eq"
    return Rule(
        requirement_id=make_requirement_id(param, normalized, applies_to, comparator),
        param=param,
        expected=normalized,
        text=text or describe_expected(param, normalized, comparator),
        source_ref=source_ref,
        applies_to=applies_to,
        comparator=comparator,
    )
