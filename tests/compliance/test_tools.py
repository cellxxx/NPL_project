"""Тесты шести инструментов ComplianceAgent по отдельности (без графа и без LLM):
структура, оформление, элементы, конфликты, осмотр свойств, применимость, проверка аргументов."""

import pytest

from agents.compliance_agent.rules import build_rule
from agents.compliance_agent.tools import (
    ToolArgumentError,
    check_document_elements,
    check_document_structure,
    check_formatting,
    detect_report_type,
    detect_requirement_conflicts,
    inspect_document_properties,
    split_by_applicability,
    validate_tool_args,
)
from agents.compliance_agent.vocab import section_matches
from evaluation.compliance.synthetic import ReportSpec, build_report
from parsers.loader import load_document
from schemas import Block, Document, EvidenceRef


def rule(param, expected, comparator="eq", doc_id="guideline", applies_to="all"):
    return build_rule(param, expected, EvidenceRef(doc_id=doc_id, block_id="p1"), applies_to, comparator=comparator)


def report_doc(tmp_path, **spec):
    return load_document(build_report(tmp_path / "r.docx", ReportSpec(**spec)), "report", "report")


def test_section_matching_rules():
    assert section_matches("введение", "1 ВВЕДЕНИЕ")
    assert section_matches("список использованных источников", "Список литературы")
    assert section_matches("приложения", "Приложение А")
    assert not section_matches("заключение", "Заключение и выводы по главе 2 и дальнейшие планы работы")
    assert not section_matches("введение", "Результаты")


def test_structure_found_and_missing(tmp_path):
    doc = report_doc(tmp_path, sections=["Введение", "Заключение"])
    findings = check_document_structure(doc, [rule("required_section", "введение"), rule("required_section", "реферат")])
    by_id = {f.requirement_id: f for f in findings}
    assert by_id["cmp.required_section.введение"].status == "satisfied"
    assert by_id["cmp.required_section.введение"].evidence_refs[0].block_id.startswith("p")
    assert by_id["cmp.required_section.реферат"].status == "violated"
    assert by_id["cmp.required_section.реферат"].actual == "отсутствует"


def test_structure_ignores_table_of_contents_lines():
    blocks = [
        Block(block_id="p1", text="Содержание", kind="heading"),
        Block(block_id="p2", text="Введение .......... 3", kind="paragraph"),
        Block(block_id="p3", text="Заключение\t5", kind="paragraph"),
    ]
    doc = Document(doc_id="report", role="report", name="r.docx", blocks=blocks)
    findings = check_document_structure(doc, [rule("required_section", "введение")])
    assert findings[0].status == "violated"


def test_formatting_correct_and_incorrect(tmp_path):
    ok = report_doc(tmp_path)
    rules = [rule("font_size", 14), rule("line_spacing", 1.5), rule("alignment", "justify")]
    assert [f.status for f in check_formatting(ok, rules)] == ["satisfied"] * 3

    bad = report_doc(tmp_path, size=12, line_spacing=1.0, alignment="left")
    findings = check_formatting(bad, rules)
    assert [f.status for f in findings] == ["violated"] * 3
    size = findings[0]
    assert size.expected == "14" and size.actual == "12"
    assert size.evidence_refs and size.evidence_refs[0].quote


def test_formatting_min_comparator_for_margins(tmp_path):
    doc = report_doc(tmp_path, margins_mm=(30, 8, 20, 20))
    findings = {f.requirement_id: f for f in check_formatting(doc, [rule("margin_right", 10, "min"), rule("margin_left", 30)])}
    assert findings["cmp.margin_right.ge10"].status == "violated"
    assert findings["cmp.margin_right.ge10"].actual == pytest.approx(8.0, abs=0.1)
    assert findings["cmp.margin_left.30"].status == "satisfied"


def test_formatting_unknown_when_value_cannot_be_measured():
    props = {"font_names": [None], "font_sizes_pt": [None]}
    blocks = [Block(block_id=f"p{i}", text="Абзац " * 15, kind="paragraph", properties=props) for i in range(1, 4)]
    doc = Document(doc_id="report", role="report", name="r.docx", blocks=blocks, properties={"format": "docx"})
    assert check_formatting(doc, [rule("font_name", "Times New Roman")])[0].status == "unknown"


def test_formatting_unknown_for_pdf_report():
    doc = Document(
        doc_id="report",
        role="report",
        name="r.pdf",
        blocks=[Block(block_id="pg1b1", text="Text", page=1)],
        properties={"format": "pdf"},
    )
    finding = check_formatting(doc, [rule("font_size", 14)])[0]
    assert finding.status == "unknown"
    assert "DOCX" in finding.explanation


def test_elements_ok_and_violations(tmp_path):
    ok = report_doc(tmp_path)
    rules = [
        rule("table_caption", True),
        rule("figure_caption", True),
        rule("table_reference", True),
        rule("figure_reference", True),
    ]
    assert {f.status for f in check_document_elements(ok, rules)} == {"satisfied"}

    bad = report_doc(tmp_path, table_caption=False, figure_caption=False, table_reference=False, figure_reference=False)
    findings = {f.requirement_id: f for f in check_document_elements(bad, rules)}
    assert findings["cmp.table_caption"].status == "violated"
    assert findings["cmp.figure_caption"].status == "violated"
    # без подписей нумерованных элементов проверить ссылки нельзя
    assert findings["cmp.table_reference"].status == "unknown"


def test_elements_unreferenced_caption_is_violation(tmp_path):
    doc = report_doc(tmp_path, table_reference=False)
    finding = check_document_elements(doc, [rule("table_reference", True)])[0]
    assert finding.status == "violated"


def test_elements_not_applicable_without_tables(tmp_path):
    doc = report_doc(tmp_path, table=False, figure=False)
    findings = check_document_elements(doc, [rule("table_caption", True), rule("figure_caption", True)])
    assert {f.status for f in findings} == {"not_applicable"}


def test_conflicts_without_and_with_priority():
    a = rule("line_spacing", 1.5, doc_id="guideline")
    b = rule("line_spacing", 2.0, doc_id="template")
    same = rule("font_size", 14, doc_id="template")

    unresolved = detect_requirement_conflicts([a, b, same])
    assert unresolved.unresolved == [(a.requirement_id, b.requirement_id)]
    assert unresolved.overridden == {}

    resolved = detect_requirement_conflicts([a, b], priority=["template", "guideline"])
    assert resolved.overridden == {a.requirement_id: b.requirement_id}
    assert resolved.unresolved == []


def test_different_comparators_do_not_conflict():
    a = rule("margin_right", 10, "min", doc_id="guideline")
    b = rule("margin_right", 15, "eq", doc_id="template")
    report = detect_requirement_conflicts([a, b])
    assert report.unresolved == [] and report.overridden == {}


def test_report_type_and_applicability(tmp_path):
    doc = report_doc(tmp_path)
    assert detect_report_type(doc) == "nir"
    practice = rule("margin_left", 25, applies_to="practice")
    everywhere = rule("margin_left", 30)
    applicable, skipped = split_by_applicability([practice, everywhere], "nir")
    assert applicable == [everywhere] and skipped == [practice]
    applicable, skipped = split_by_applicability([practice, everywhere], None)
    assert len(applicable) == 2 and skipped == []


def test_inspect_document_properties(tmp_path):
    summary = inspect_document_properties(report_doc(tmp_path))
    assert summary["formatting_available"] is True
    assert list(summary["fonts"]) == ["Times New Roman"]
    assert summary["tables"] == 1 and summary["images"] == 1
    assert "Введение" in summary["headings"]


def test_validate_tool_args():
    validate_tool_args("check_formatting", {"report": object(), "rules": [1]})
    with pytest.raises(ToolArgumentError):
        validate_tool_args("check_formatting", {"report": object(), "rules": []})
    with pytest.raises(ToolArgumentError):
        validate_tool_args("rm_rf", {})


def test_wrong_rule_type_is_rejected(tmp_path):
    doc = report_doc(tmp_path)
    with pytest.raises(ToolArgumentError):
        check_formatting(doc, [rule("required_section", "введение")])
