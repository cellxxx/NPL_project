"""Тесты rule-based baseline: фиксированный профиль работает без методички и без LLM."""

from conftest import statuses

from baselines.rule_based import DEFAULT_PROFILE, run_rule_based
from evaluation.compliance.synthetic import ReportSpec


def test_rule_based_on_correct_report(make_context):
    result = run_rule_based(make_context(guideline_blocks="none"))
    assert result.status == "completed"
    assert len(result.requirements) == len(DEFAULT_PROFILE)
    assert set(statuses(result).values()) == {"satisfied"}


def test_rule_based_finds_violations_and_ignores_guideline(make_context):
    result = run_rule_based(make_context(ReportSpec(size=12, sections=["Введение", "Заключение"])))
    bad = {k for k, v in statuses(result).items() if v == "violated"}
    assert bad == {"cmp.font_size.14", "cmp.required_section.список_использованных_источников"}


def test_rule_based_without_report_fails(make_context):
    context = make_context()
    context.documents = [d for d in context.documents if d.role != "report"]
    assert run_rule_based(context).status == "failed"
