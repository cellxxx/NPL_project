"""Словарь типовых структурных элементов отчёта и их допустимых написаний в заголовках."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# каноническое название -> регулярное выражение для поиска в тексте методички и в заголовках отчёта
SECTION_PATTERNS: dict[str, str] = {
    "титульный лист": r"титульн\w*\s+лист",
    "список исполнителей": r"список\s+исполнител",
    "реферат": r"реферат",
    "содержание": r"содержани|оглавлени",
    "перечень сокращений и обозначений": r"перечень\s+сокращений|список\s+сокращений|обозначени\w+\s+и\s+сокращени",
    "термины и определения": r"термин\w*\s+и\s+определени",
    "введение": r"введени",
    "основная часть": r"основн\w+\s+част",
    "заключение": r"заключени",
    "список использованных источников": (
        r"список\s+(?:использованн\w+\s+)?(?:источник|литератур)\w*|библиографическ\w+\s+список"
        r"|список\s+использованн\w+"
    ),
    "приложения": r"приложени",
}

_COMPILED = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in SECTION_PATTERNS.items()}


def normalize_title(text: str) -> str:
    """Убрать нумерацию, знаки и регистр: «1. ВВЕДЕНИЕ» → «введение»."""
    text = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?|[IVXLC]+[.)])\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е"))
    return re.sub(r"\s+", " ", text).strip()


def find_vocab_names(text: str) -> list[str]:
    """Канонические названия элементов, упомянутых в тексте (в порядке словаря)."""
    return [name for name, pattern in _COMPILED.items() if pattern.search(text)]


def canonical_name(text: str) -> str | None:
    """Если ``text`` целиком — название элемента из словаря, вернуть каноническое название."""
    normalized = normalize_title(text)
    for name, pattern in _COMPILED.items():
        match = pattern.search(normalized)
        if match and len(normalized) <= len(match.group(0)) + 25:
            return name
    return None


def section_matches(required: str, heading: str) -> bool:
    """Подходит ли заголовок ``heading`` под требуемый раздел ``required``."""
    required_norm = normalize_title(required)
    heading_norm = normalize_title(heading)
    if not required_norm or not heading_norm:
        return False
    if required_norm == heading_norm:
        return True
    pattern = _COMPILED.get(canonical_name(required) or required.strip().lower())
    if pattern is not None:
        match = pattern.search(heading_norm)
        return bool(match) and len(heading_norm) <= len(match.group(0)) + 25
    if required_norm in heading_norm and len(heading_norm) <= len(required_norm) + 25:
        return True
    return SequenceMatcher(None, required_norm, heading_norm).ratio() >= 0.88
