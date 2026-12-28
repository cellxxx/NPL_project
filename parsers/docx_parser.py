"""Парсер DOCX со стабильными идентификаторами блоков.

Идентификаторы:
* ``p{N}``        — N-й абзац верхнего уровня (нумерация сквозная, пустые абзацы тоже занимают номер);
* ``t{N}r{M}c{K}`` — ячейка K строки M таблицы N (нумерация с единицы).

Номер страницы для DOCX не выдумывается (``page=None``): ссылкой служит ID блока.

Параметры оформления (шрифт, размер, интервал, отступ, выравнивание) вычисляются кодом
с учётом наследования: свойства абзаца/символов → стиль → базовые стили → docDefaults.
Если значение надёжно определить нельзя (например, шрифт задан темой), в ``properties``
кладётся ``None``, и проверки возвращают ``unknown``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator

from docx import Document as open_docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from schemas.models import Block, Document, DocumentRole

CAPTION_RE = re.compile(
    r"^\s*(?:таблица|рисунок|рис\.)\s*[А-ЯA-Z]?[.\-]?\d+(?:\.\d+)*\s*(?:[—–\-.:]|$)", re.IGNORECASE
)
_TWIPS_PER_MM = 1440 / 25.4
_JC_MAP = {
    "left": "left",
    "start": "left",
    "right": "right",
    "end": "right",
    "center": "center",
    "both": "justify",
    "distribute": "justify",
}


# ---------------------------------------------------------------------------
# Низкоуровневые вспомогательные функции
# ---------------------------------------------------------------------------


def _twips_to_mm(value: str | int | float) -> float:
    return round(float(value) / _TWIPS_PER_MM, 2)


def _style_chain(style: Any) -> Iterator[Any]:
    seen: set[int] = set()
    while style is not None and id(style) not in seen:
        seen.add(id(style))
        yield style
        style = style.base_style


def _doc_defaults(document: Any, kind: str) -> Any:
    """``kind``: ``rPr`` или ``pPr`` из w:docDefaults."""
    styles = document.styles.element
    defaults = styles.find(qn("w:docDefaults"))
    if defaults is None:
        return None
    holder = defaults.find(qn(f"w:{kind}Default"))
    if holder is None:
        return None
    return holder.find(qn(f"w:{kind}"))


def _style_prop(style: Any, kind: str) -> Any:
    element = getattr(style, "element", None)
    return None if element is None else element.find(qn(f"w:{kind}"))


def _levels(document: Any, own: Any, styles: list[Any], kind: str) -> list[Any]:
    """rPr/pPr по убыванию приоритета: собственный → стили → docDefaults."""
    levels = [own]
    for style in styles:
        for item in _style_chain(style):
            levels.append(_style_prop(item, kind))
    levels.append(_doc_defaults(document, kind))
    return [level for level in levels if level is not None]


# ---------------------------------------------------------------------------
# Вычисление эффективных параметров
# ---------------------------------------------------------------------------


def _font_name(rpr_levels: list[Any]) -> str | None:
    for rpr in rpr_levels:
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            continue
        if fonts.get(qn("w:asciiTheme")) or fonts.get(qn("w:hAnsiTheme")):
            return None  # шрифт задан темой (она приоритетнее явного имени) — надёжно не определить
        name = fonts.get(qn("w:ascii")) or fonts.get(qn("w:hAnsi"))
        if name:
            return name
    return None


def _font_size_pt(rpr_levels: list[Any]) -> float | None:
    for rpr in rpr_levels:
        size = rpr.find(qn("w:sz"))
        if size is not None and size.get(qn("w:val")):
            return int(size.get(qn("w:val"))) / 2
    return None


def _first_attr(ppr_levels: list[Any], tag: str, attrs: tuple[str, ...]) -> tuple[Any, dict[str, str]] | None:
    for ppr in ppr_levels:
        element = ppr.find(qn(tag))
        if element is None:
            continue
        found = {a: element.get(qn(f"w:{a}")) for a in attrs if element.get(qn(f"w:{a}")) is not None}
        if found:
            return element, found
    return None


def _line_spacing(ppr_levels: list[Any]) -> tuple[float | None, float | None]:
    """Вернуть (множитель, точное значение в пт). Для exact/atLeast множитель неизвестен."""
    for ppr in ppr_levels:
        spacing = ppr.find(qn("w:spacing"))
        if spacing is None or spacing.get(qn("w:line")) is None:
            continue
        line = float(spacing.get(qn("w:line")))
        rule = spacing.get(qn("w:lineRule")) or "auto"
        if rule == "auto":
            return round(line / 240, 3), None
        return None, round(line / 20, 2)
    return None, None


def _first_line_indent_mm(ppr_levels: list[Any]) -> float | None:
    hit = _first_attr(ppr_levels, "w:ind", ("firstLine", "hanging", "firstLineChars", "hangingChars"))
    if hit is None:
        return 0.0
    _, attrs = hit
    if "firstLine" in attrs:
        return _twips_to_mm(attrs["firstLine"])
    if "hanging" in attrs:
        return -_twips_to_mm(attrs["hanging"])
    return None  # отступ в символах: в мм без шрифта не перевести


def _alignment(ppr_levels: list[Any]) -> str:
    for ppr in ppr_levels:
        jc = ppr.find(qn("w:jc"))
        if jc is not None and jc.get(qn("w:val")):
            return _JC_MAP.get(jc.get(qn("w:val")), jc.get(qn("w:val")))
    return "left"


def _has_numbering(ppr_levels: list[Any]) -> bool:
    return any(ppr.find(qn("w:numPr")) is not None for ppr in ppr_levels)


def _outline_level(ppr_levels: list[Any]) -> int | None:
    for ppr in ppr_levels:
        outline = ppr.find(qn("w:outlineLvl"))
        if outline is not None and outline.get(qn("w:val")) is not None:
            value = int(outline.get(qn("w:val")))
            return value + 1 if value < 9 else None
    return None


def _paragraph_properties(document: Any, paragraph: Paragraph) -> dict[str, Any]:
    style = paragraph.style
    ppr_levels = _levels(document, paragraph._p.pPr, [style], "pPr")

    font_names: list[str | None] = []
    font_sizes: list[float | None] = []
    for run in paragraph.runs:
        if not run.text.strip():
            continue
        run_styles = [run.style, style] if run.style is not None else [style]
        # у символьного стиля приоритет выше стиля абзаца; для порядка достаточно цепочки
        rpr_levels = _levels(document, run._r.rPr, run_styles, "rPr")
        font_names.append(_font_name(rpr_levels))
        font_sizes.append(_font_size_pt(rpr_levels))

    multiplier, exact_pt = _line_spacing(ppr_levels)
    return {
        "style": style.name if style is not None else None,
        "font_names": font_names,
        "font_sizes_pt": font_sizes,
        "line_spacing": multiplier,
        "line_spacing_exact_pt": exact_pt,
        "first_line_indent_mm": _first_line_indent_mm(ppr_levels),
        "alignment": _alignment(ppr_levels),
        "is_list": _has_numbering(ppr_levels),
        "outline_level": _outline_level(ppr_levels),
    }


def _classify(paragraph: Paragraph, props: dict[str, Any], has_image: bool, text: str) -> tuple[str, int | None]:
    style_name = (props.get("style") or "").lower()
    if style_name.startswith(("toc", "оглавление", "table of contents", "содержание")):
        return "toc", None
    level = None
    if style_name.startswith("heading"):
        digits = re.findall(r"\d+", style_name)
        level = int(digits[0]) if digits else 1
    elif style_name.startswith("заголовок"):
        digits = re.findall(r"\d+", style_name)
        level = int(digits[0]) if digits else 1
    elif props.get("outline_level"):
        level = props["outline_level"]
    if level is not None and text:
        return "heading", level
    if has_image and not text:
        return "image", None
    if text and CAPTION_RE.match(text):
        return "caption", None
    return "paragraph", None


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------


def _iter_body(document: Any) -> Iterator[Paragraph | Table]:
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def parse_docx(path: Path, role: DocumentRole, doc_id: str) -> Document:
    path = Path(path)
    docx = open_docx(str(path))

    blocks: list[Block] = []
    tables: list[dict[str, Any]] = []
    sections_first_block: dict[int, str] = {}
    image_count = 0
    paragraph_no = 0
    table_no = 0
    section_idx = 0
    current_heading: str | None = None

    def remember(block_id: str) -> None:
        sections_first_block.setdefault(section_idx, block_id)

    for item in _iter_body(docx):
        if isinstance(item, Paragraph):
            paragraph_no += 1
            block_id = f"p{paragraph_no}"
            text = item.text.strip()
            has_image = bool(item._p.xpath(".//w:drawing | .//w:pict"))
            if has_image:
                image_count += 1
            sectpr_here = item._p.pPr is not None and item._p.pPr.find(qn("w:sectPr")) is not None
            if text or has_image:
                props = _paragraph_properties(docx, item)
                kind, level = _classify(item, props, has_image, text)
                props["has_image"] = has_image
                if level is not None:
                    props["heading_level"] = level
                    current_heading = text
                blocks.append(
                    Block(
                        block_id=block_id,
                        text=text if text else "[изображение]",
                        section=current_heading if kind != "heading" else text,
                        page=None,
                        kind=kind,
                        properties=props,
                    )
                )
                remember(block_id)
            if sectpr_here:
                section_idx += 1
        else:
            table_no += 1
            first_cell_block: str | None = None
            seen: set[int] = set()
            for r_idx, row in enumerate(item.rows, start=1):
                for c_idx, cell in enumerate(row.cells, start=1):
                    if id(cell._tc) in seen:
                        continue
                    seen.add(id(cell._tc))
                    cell_text = cell.text.strip()
                    if not cell_text:
                        continue
                    block_id = f"t{table_no}r{r_idx}c{c_idx}"
                    first_cell_block = first_cell_block or block_id
                    blocks.append(
                        Block(
                            block_id=block_id,
                            text=cell_text,
                            section=current_heading,
                            kind="table_cell",
                            properties={"table_id": f"t{table_no}", "row": r_idx, "col": c_idx},
                        )
                    )
                    remember(block_id)
            tables.append(
                {
                    "table_id": f"t{table_no}",
                    "first_block_id": first_cell_block,
                    "rows": len(item.rows),
                }
            )

    sections: list[dict[str, Any]] = []
    for idx, section in enumerate(docx.sections):
        sections.append(
            {
                "index": idx,
                "first_block_id": sections_first_block.get(idx) or (blocks[0].block_id if blocks else None),
                "page_width_mm": _length_mm(section.page_width),
                "page_height_mm": _length_mm(section.page_height),
                "margin_left_mm": _length_mm(section.left_margin),
                "margin_right_mm": _length_mm(section.right_margin),
                "margin_top_mm": _length_mm(section.top_margin),
                "margin_bottom_mm": _length_mm(section.bottom_margin),
            }
        )

    return Document(
        doc_id=doc_id,
        role=role,
        name=path.name,
        blocks=blocks,
        properties={
            "format": "docx",
            "sections": sections,
            "tables": tables,
            "image_count": image_count,
        },
    )


def _length_mm(value: Any) -> float | None:
    return None if value is None else round(value.mm, 2)
