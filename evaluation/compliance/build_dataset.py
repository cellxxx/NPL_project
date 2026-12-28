"""Генерация эталонного набора сценариев для ComplianceAgent (dataset.jsonl + DOCX).

Все отчёты синтетические и обезличенные: нарушения заложены кодом, поэтому эталон
известен точно, а не размечен «на глаз». Запуск:

    python -m evaluation.compliance.build_dataset [--out evaluation/compliance/dataset]

Сценарии делятся на ``dev`` и ``test``: ``test`` не используется при отладке агента
и считается один раз в финальном прогоне.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from .synthetic import GUIDELINE_BLOCKS, ReportSpec, build_guideline, build_report

DEFAULT_OUT = Path(__file__).resolve().parent / "dataset"

# все 17 требований базовой методички (идентификаторы совпадают с ComplianceAgent)
ALL_REQUIREMENTS = [
    "cmp.required_section.введение",
    "cmp.required_section.основная_часть",
    "cmp.required_section.заключение",
    "cmp.required_section.список_использованных_источников",
    "cmp.font_name.times_new_roman",
    "cmp.font_size.14",
    "cmp.line_spacing.1.5",
    "cmp.first_line_indent.12.5",
    "cmp.alignment.justify",
    "cmp.margin_left.30",
    "cmp.margin_right.ge10",
    "cmp.margin_top.20",
    "cmp.margin_bottom.20",
    "cmp.table_caption",
    "cmp.figure_caption",
    "cmp.table_reference",
    "cmp.figure_reference",
]

# имя -> (изменения ReportSpec, какие требования нарушены)
MUTATIONS: dict[str, tuple[dict[str, Any], set[str]]] = {
    "font_arial": ({"font": "Arial"}, {"cmp.font_name.times_new_roman"}),
    "size_12": ({"size": 12}, {"cmp.font_size.14"}),
    "spacing_single": ({"line_spacing": 1.0}, {"cmp.line_spacing.1.5"}),
    "spacing_double": ({"line_spacing": 2.0}, {"cmp.line_spacing.1.5"}),
    "indent_zero": ({"indent_cm": 0}, {"cmp.first_line_indent.12.5"}),
    "align_left": ({"alignment": "left"}, {"cmp.alignment.justify"}),
    "margin_left_20": ({"margins_mm": (20, 15, 20, 20)}, {"cmp.margin_left.30"}),
    "margin_right_5": ({"margins_mm": (30, 5, 20, 20)}, {"cmp.margin_right.ge10"}),
    "margin_top_15": ({"margins_mm": (30, 15, 15, 20)}, {"cmp.margin_top.20"}),
    "margin_bottom_30": ({"margins_mm": (30, 15, 20, 30)}, {"cmp.margin_bottom.20"}),
    "no_intro": ({"sections": ["Основная часть", "Заключение", "Список использованных источников"]},
                 {"cmp.required_section.введение"}),
    "no_conclusion": ({"sections": ["Введение", "Основная часть", "Список использованных источников"]},
                      {"cmp.required_section.заключение"}),
    "no_references": ({"sections": ["Введение", "Основная часть", "Заключение"]},
                      {"cmp.required_section.список_использованных_источников"}),
    "no_main": ({"sections": ["Введение", "Заключение", "Список использованных источников"]},
                {"cmp.required_section.основная_часть"}),
    "no_table_caption": ({"table_caption": False}, {"cmp.table_caption"}),
    "no_figure_caption": ({"figure_caption": False}, {"cmp.figure_caption"}),
    "no_table_reference": ({"table_reference": False}, {"cmp.table_reference"}),
    "no_figure_reference": ({"figure_reference": False}, {"cmp.figure_reference"}),
}

# смешанные нарушения
COMBINATIONS: list[list[str]] = [
    ["font_arial", "size_12"],
    ["spacing_single", "indent_zero"],
    ["margin_left_20", "margin_top_15"],
    ["no_intro", "no_conclusion"],
    ["align_left", "no_table_caption"],
    ["size_12", "spacing_double", "margin_right_5"],
    ["no_references", "no_figure_reference", "font_arial"],
    ["indent_zero", "align_left", "margin_bottom_30", "no_table_reference"],
]

TEMPLATE_BLOCKS = ["Межстрочный интервал — двойной."]


def _build_spec(names: list[str], inherit: bool = False) -> tuple[ReportSpec, set[str]]:
    changes: dict[str, Any] = {}
    violated: set[str] = set()
    for name in names:
        spec_changes, bad = MUTATIONS[name]
        changes.update(spec_changes)
        violated |= bad
    return replace(ReportSpec(), inherit_style=inherit, **changes), violated


def _gold(spec: ReportSpec, violated: set[str]) -> dict[str, dict[str, Any]]:
    gold: dict[str, dict[str, Any]] = {}
    for rid in ALL_REQUIREMENTS:
        status = "violated" if rid in violated else "satisfied"
        gold[rid] = {"status": status, "expects_location": not rid.startswith("cmp.required_section")}
    # без нумерованных подписей проверить ссылки на элементы нельзя — ожидаем «неизвестно»
    if not spec.table_caption:
        gold["cmp.table_reference"] = {"status": "unknown", "expects_location": False}
    if not spec.figure_caption:
        gold["cmp.figure_reference"] = {"status": "unknown", "expects_location": False}
    return gold


def build_dataset(out_dir: Path | str = DEFAULT_OUT) -> list[dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    guideline_path = build_guideline(out / "guideline.docx", GUIDELINE_BLOCKS)
    template_path = build_guideline(out / "template.docx", TEMPLATE_BLOCKS)

    scenarios: list[dict[str, Any]] = []

    def add(name: str, description: str, spec: ReportSpec, gold: dict[str, Any], **extra: Any) -> None:
        report_path = build_report(out / f"{name}.docx", spec)
        scenarios.append(
            {
                "scenario_id": name,
                "description": description,
                "report": report_path.name,
                "guideline": guideline_path.name,
                "gold": gold,
                **extra,
            }
        )

    spec, bad = _build_spec([])
    add("ok_direct", "Корректный отчёт, оформление задано в абзацах", spec, _gold(spec, bad))
    spec, bad = _build_spec([], inherit=True)
    add("ok_inherited", "Корректный отчёт, оформление задано в стиле Normal", spec, _gold(spec, bad))

    for name in MUTATIONS:
        spec, bad = _build_spec([name])
        add(f"single_{name}", f"Одно нарушение: {name}", spec, _gold(spec, bad))
    for index, names in enumerate(COMBINATIONS, start=1):
        spec, bad = _build_spec(names)
        add(f"mixed_{index:02d}", "Смешанные нарушения: " + ", ".join(names), spec, _gold(spec, bad))
    for name in ("font_arial", "no_conclusion", "margin_left_20", "align_left"):
        spec, bad = _build_spec([name], inherit=True)
        add(f"inherited_{name}", f"Нарушение {name} при настройках в стиле", spec, _gold(spec, bad))

    # конфликт методички и шаблона
    spec, bad = _build_spec([])
    conflict_gold = _gold(spec, bad)
    conflict_gold["cmp.line_spacing.1.5"] = {"status": "unknown", "expects_location": False}
    conflict_gold["cmp.line_spacing.2"] = {"status": "unknown", "expects_location": False}
    add("conflict_no_priority", "Методичка требует 1,5, шаблон — 2; приоритет не задан", spec, conflict_gold,
        template=template_path.name, priority=[])

    prio_gold = _gold(spec, bad)
    prio_gold["cmp.line_spacing.1.5"] = {"status": "not_applicable", "expects_location": False}
    prio_gold["cmp.line_spacing.2"] = {"status": "violated", "expects_location": True}
    add("conflict_template_first", "Шаблон приоритетнее методички: интервал 1,5 нарушает требование 2",
        spec, prio_gold, template=template_path.name, priority=["template", "guideline"])

    spec2, bad2 = _build_spec(["spacing_double"])
    prio_gold2 = _gold(spec2, set())
    prio_gold2["cmp.line_spacing.1.5"] = {"status": "not_applicable", "expects_location": False}
    prio_gold2["cmp.line_spacing.2"] = {"status": "satisfied", "expects_location": True}
    add("conflict_template_first_ok", "Шаблон приоритетнее методички: интервал 2 соответствует",
        spec2, prio_gold2, template=template_path.name, priority=["template", "guideline"])

    # разметка dev/test: каждый четвёртый сценарий откладывается для финального теста
    for index, scenario in enumerate(scenarios):
        scenario["split"] = "test" if index % 4 == 3 else "dev"

    with (out / "dataset.jsonl").open("w", encoding="utf-8") as handle:
        for scenario in scenarios:
            handle.write(json.dumps(scenario, ensure_ascii=False) + "\n")
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    scenarios = build_dataset(args.out)
    print(f"Сценариев: {len(scenarios)} → {args.out}")


if __name__ == "__main__":
    main()
