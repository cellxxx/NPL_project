"""Generate small synthetic DOCX reports, guidelines and assignments.

The gold labels come from controlled mutations, not from either agent.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass

from docx import Document as Word
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Mm, Pt

from agents.compliance_agent.rules import build_rule
from evaluation.content.cases import Case
from parsers.loader import load_document
from schemas import AuditContext, EvidenceRef


@dataclass
class JointCase:
    content_case: Case
    compliance_gold: dict


def make_case(name: str, *, body_size: int, required_size: int, f1_status: str,
              speed_status: str, max_steps: int = 8) -> JointCase:
    f1 = {
        "satisfied": "Качество модели оценено по метрике F1: 0,87.",
        "violated": "Метрика F1 не измерялась.",
        "unknown": "В работе исследовалось качество модели.",
    }
    speed = {
        "satisfied": "Измерено время выполнения алгоритма: 1,2 секунды.",
        "violated": "Время выполнения алгоритма не измерялось.",
        "unknown": "Алгоритм был запущен на тестовой выборке.",
    }
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        doc = Word()
        normal = doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(body_size)
        normal.paragraph_format.line_spacing = 1.5
        normal.paragraph_format.first_line_indent = Mm(12.5)
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        section = doc.sections[0]
        section.left_margin, section.right_margin = Mm(30), Mm(15)
        section.top_margin, section.bottom_margin = Mm(20), Mm(20)
        doc.add_paragraph("Отчёт по научно-исследовательской работе (НИР)")
        doc.add_heading("Введение", 1)
        doc.add_paragraph("Цель работы — исследование качества алгоритма классификации.")
        doc.add_heading("Основная часть", 1)
        doc.add_paragraph(f1[f1_status])
        doc.add_paragraph(speed[speed_status])
        doc.add_heading("Заключение", 1)
        doc.add_paragraph("Подведены итоги исследования.")
        doc.add_heading("Список использованных источников", 1)
        doc.add_paragraph("Учебные материалы по машинному обучению.")
        for paragraph in doc.paragraphs:
            for run in paragraph.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(body_size)
        doc.save(path / "report.docx")
        (path / "assignment.txt").write_text(
            "Оценить качество модели по метрике F1.\nИзмерить время выполнения алгоритма.\n", encoding="utf-8")
        (path / "guideline.txt").write_text(
            f"Текст набирается шрифтом Times New Roman, размер {required_size} пт.\n"
            "Межстрочный интервал — полуторный.\n",
            encoding="utf-8")
        report = load_document(path / "report.docx", "report")
        assignment = load_document(path / "assignment.txt", "assignment")
        guideline = load_document(path / "guideline.txt", "guideline")
    context = AuditContext(documents=[report, assignment, guideline], max_steps=max_steps)
    expected = {}
    for block, status, passage in zip(assignment.blocks, (f1_status, speed_status),
                                     (f1[f1_status], speed[speed_status])):
        expected[block.block_id] = (status, {b.block_id for b in report.blocks if b.text == passage})
    gold = {}
    for param, value, status in (
        ("font_name", "Times New Roman", "satisfied"),
        ("font_size", required_size, "satisfied" if body_size == required_size else "violated"),
        ("line_spacing", 1.5, "satisfied"),
    ):
        rid = build_rule(param, value, EvidenceRef(doc_id="guideline", block_id="l1")).requirement_id
        gold[rid] = {"status": status, "expects_location": True}
    return JointCase(Case(name, context, expected), gold)


def demo_case(max_steps: int = 8) -> JointCase:
    return make_case("mixed", body_size=12, required_size=14,
                     f1_status="satisfied", speed_status="violated", max_steps=max_steps)


def cases() -> list[JointCase]:
    return [
        demo_case(),
        make_case("all_correct", body_size=14, required_size=14,
                  f1_status="satisfied", speed_status="satisfied"),
        make_case("local_requirements", body_size=14, required_size=12,
                  f1_status="unknown", speed_status="satisfied"),
    ]
