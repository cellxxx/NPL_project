"""Генератор синтетических отчётов и методичек (DOCX) с контролируемыми нарушениями.

Используется юнит-тестами и генератором эталонных сценариев. Бинарные файлы в репозиторий
не кладутся: всё создаётся кодом, поэтому известно, какие нарушения заложены.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path

from docx import Document as new_docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt

# 1x1 PNG для рисунка
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

BODY_TEXT = "Текст основной части отчёта содержит описание выполненных работ и полученных результатов."

DEFAULT_SECTIONS = ["Введение", "Основная часть", "Заключение", "Список использованных источников"]

_ALIGN = {
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
}


@dataclass(frozen=True)
class ReportSpec:
    font: str = "Times New Roman"
    size: float = 14
    line_spacing: float = 1.5
    indent_cm: float = 1.25
    alignment: str = "justify"
    margins_mm: tuple[float, float, float, float] = (30, 15, 20, 20)  # левое, правое, верхнее, нижнее
    sections: list[str] = field(default_factory=lambda: list(DEFAULT_SECTIONS))
    title: str = "Отчёт по научно-исследовательской работе (НИР)"
    paragraphs_per_section: int = 2
    table: bool = True
    table_caption: bool = True
    table_reference: bool = True
    figure: bool = True
    figure_caption: bool = True
    figure_reference: bool = True
    inherit_style: bool = False  # True: параметры заданы в стиле Normal, а не в каждом абзаце


def _apply_paragraph(paragraph, spec: ReportSpec, body: bool, inherit: bool) -> None:
    fmt = paragraph.paragraph_format
    if body:
        if not inherit:
            fmt.line_spacing = spec.line_spacing
            fmt.first_line_indent = Cm(spec.indent_cm)
            fmt.alignment = _ALIGN[spec.alignment]
    if not inherit:
        for run in paragraph.runs:
            run.font.name = spec.font
            run.font.size = Pt(spec.size)


def build_report(path: Path | str, spec: ReportSpec | None = None) -> Path:
    spec = spec or ReportSpec()
    doc = new_docx()

    normal = doc.styles["Normal"]
    normal.font.name = spec.font
    normal.font.size = Pt(spec.size)
    if spec.inherit_style:
        normal.paragraph_format.line_spacing = spec.line_spacing
        normal.paragraph_format.first_line_indent = Cm(spec.indent_cm)
        normal.paragraph_format.alignment = _ALIGN[spec.alignment]
    heading = doc.styles["Heading 1"]
    heading.font.name = spec.font
    heading.font.size = Pt(spec.size)
    fonts = heading.element.rPr.rFonts
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attr), None)  # тема приоритетнее явного имени шрифта

    section = doc.sections[0]
    left, right, top, bottom = spec.margins_mm
    section.left_margin, section.right_margin = Mm(left), Mm(right)
    section.top_margin, section.bottom_margin = Mm(top), Mm(bottom)

    title = doc.add_paragraph(spec.title)
    _apply_paragraph(title, spec, body=False, inherit=spec.inherit_style)

    for index, name in enumerate(spec.sections):
        heading_paragraph = doc.add_heading(name, level=1)
        for run in heading_paragraph.runs:
            run.font.name = spec.font
            run.font.size = Pt(spec.size)
        for _ in range(spec.paragraphs_per_section):
            paragraph = doc.add_paragraph(BODY_TEXT)
            _apply_paragraph(paragraph, spec, body=True, inherit=spec.inherit_style)

        if index == 1:  # таблица и рисунок — в основной части
            if spec.table_reference and spec.table:
                ref = doc.add_paragraph("Результаты экспериментов приведены в таблице 1 и обсуждаются далее в тексте.")
                _apply_paragraph(ref, spec, body=True, inherit=spec.inherit_style)
            if spec.table:
                if spec.table_caption:
                    caption = doc.add_paragraph("Таблица 1 — Результаты экспериментов")
                    _apply_paragraph(caption, spec, body=False, inherit=spec.inherit_style)
                table = doc.add_table(rows=2, cols=2)
                for r, row in enumerate(table.rows):
                    for c, cell in enumerate(row.cells):
                        cell.text = f"Значение {r + 1}.{c + 1}"
            if spec.figure_reference and spec.figure:
                ref = doc.add_paragraph("Общая схема решения показана на рисунке 1 и подробно описана ниже по тексту.")
                _apply_paragraph(ref, spec, body=True, inherit=spec.inherit_style)
            if spec.figure:
                picture = doc.add_paragraph()
                picture.add_run().add_picture(BytesIO(_PNG), width=Cm(3))
                if spec.figure_caption:
                    caption = doc.add_paragraph("Рисунок 1 — Схема решения")
                    _apply_paragraph(caption, spec, body=False, inherit=spec.inherit_style)

    path = Path(path)
    doc.save(str(path))
    return path


GUIDELINE_BLOCKS = [
    "Требования к оформлению отчёта по НИР.",
    "Отчёт должен содержать: введение, основную часть, заключение, список использованных источников.",
    "Текст набирается шрифтом Times New Roman, размер 14 пт.",
    "Межстрочный интервал — полуторный.",
    "Абзацный отступ — 1,25 см.",
    "Выравнивание текста — по ширине.",
    "Поля: левое — 30 мм, правое — не менее 10 мм, верхнее и нижнее — 20 мм.",
    "Таблицы должны иметь название и порядковый номер. На все таблицы должны быть ссылки в тексте.",
    "Рисунки должны иметь подпись. На все рисунки должны быть ссылки в тексте.",
]


def build_guideline(path: Path | str, blocks: list[str] | None = None) -> Path:
    doc = new_docx()
    for text in blocks if blocks is not None else GUIDELINE_BLOCKS:
        doc.add_paragraph(text)
    path = Path(path)
    doc.save(str(path))
    return path


def mutate(spec: ReportSpec, **changes) -> ReportSpec:
    return replace(spec, **changes)
