"""Тесты парсеров: DOCX (идентификаторы блоков, наследование стилей, поля, таблицы, рисунки),
PDF (номера страниц, скан), TXT и выбор парсера по расширению."""

import pytest

from evaluation.compliance.synthetic import ReportSpec, build_report
from parsers.loader import UnsupportedFormatError, load_document
from parsers.pdf_parser import ScannedPdfError


def test_docx_blocks_have_stable_ids_and_no_invented_pages(tmp_path):
    path = build_report(tmp_path / "r.docx")
    first = load_document(path, "report", "report")
    second = load_document(path, "report", "report")
    assert first == second
    assert first.blocks[0].block_id == "p1"
    assert all(b.page is None for b in first.blocks)
    assert len({b.block_id for b in first.blocks}) == len(first.blocks)


def test_docx_all_table_cells_are_retained_across_repeated_parsing(tmp_path):
    path = build_report(tmp_path / "r.docx")
    for _ in range(10):
        doc = load_document(path, "report", "report")
        assert [b.block_id for b in doc.blocks if b.kind == "table_cell"] == [
            "t1r1c1", "t1r1c2", "t1r2c1", "t1r2c2",
        ]


def test_docx_headings_tables_images(tmp_path):
    doc = load_document(build_report(tmp_path / "r.docx"), "report", "report")
    headings = [b.text for b in doc.blocks if b.kind == "heading"]
    assert headings == ["Введение", "Основная часть", "Заключение", "Список использованных источников"]
    assert doc.properties["format"] == "docx"
    assert doc.properties["image_count"] == 1
    assert doc.properties["tables"][0]["first_block_id"] == "t1r1c1"
    captions = [b.text for b in doc.blocks if b.kind == "caption"]
    assert captions == ["Таблица 1 — Результаты экспериментов", "Рисунок 1 — Схема решения"]


def test_docx_direct_formatting_is_measured(tmp_path):
    doc = load_document(build_report(tmp_path / "r.docx"), "report", "report")
    body = next(b for b in doc.blocks if b.text.startswith("Текст основной части"))
    assert body.properties["font_names"] == ["Times New Roman"]
    assert body.properties["font_sizes_pt"] == [14.0]
    assert body.properties["line_spacing"] == 1.5
    assert body.properties["first_line_indent_mm"] == pytest.approx(12.5, abs=0.1)
    assert body.properties["alignment"] == "justify"
    section = doc.properties["sections"][0]
    assert section["margin_left_mm"] == pytest.approx(30, abs=0.1)
    assert section["margin_right_mm"] == pytest.approx(15, abs=0.1)


def test_docx_style_inheritance(tmp_path):
    spec = ReportSpec(inherit_style=True, font="Arial", size=12, line_spacing=1.0)
    doc = load_document(build_report(tmp_path / "r.docx", spec), "report", "report")
    body = next(b for b in doc.blocks if b.text.startswith("Текст основной части"))
    assert body.properties["font_names"] == ["Arial"]
    assert body.properties["font_sizes_pt"] == [12.0]
    assert body.properties["line_spacing"] == 1.0
    assert body.properties["alignment"] == "justify"


def test_docx_unresolvable_font_is_none(tmp_path):
    from docx import Document

    path = tmp_path / "plain.docx"
    document = Document()
    document.add_paragraph("Абзац без явного шрифта, у которого шрифт задан только темой документа.")
    document.save(str(path))
    doc = load_document(path, "report", "report")
    assert doc.blocks[0].properties["font_names"] == [None]


def test_txt_parser(tmp_path):
    path = tmp_path / "comments.txt"
    path.write_text("Первое замечание\n\nВторое замечание\n", encoding="utf-8")
    doc = load_document(path, "comments", "comments")
    assert [b.block_id for b in doc.blocks] == ["l1", "l3"]


def test_unsupported_format_and_missing_file(tmp_path):
    bad = tmp_path / "data.xlsx"
    bad.write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError):
        load_document(bad, "report")
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "nope.docx", "report")


def _make_pdf(path, texts):
    import fitz

    pdf = fitz.open()
    for text in texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(str(path))
    pdf.close()


def test_pdf_blocks_have_page_numbers(tmp_path):
    path = tmp_path / "g.pdf"
    _make_pdf(path, ["Font size 14 pt", "Margins 20 mm"])
    doc = load_document(path, "guideline", "guideline")
    assert [b.page for b in doc.blocks] == [1, 2]
    assert doc.blocks[0].block_id == "pg1b1"
    assert doc.properties["format"] == "pdf"


def test_scanned_pdf_is_rejected(tmp_path):
    path = tmp_path / "scan.pdf"
    _make_pdf(path, [""])
    with pytest.raises(ScannedPdfError):
        load_document(path, "guideline", "guideline")
