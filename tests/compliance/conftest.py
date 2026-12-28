"""Общие заготовки тестов ComplianceAgent: мок LLM и фабрика ``AuditContext`` из синтетических DOCX.

Зачем: тесты не ходят в сеть и не зависят от ключа — модель подменяется ``FakeLLM``,
а отчёт и методичка генерируются кодом (``evaluation/compliance/synthetic.py``).
"""

import pytest

from agents.llm import LLMError
from evaluation.compliance.synthetic import ReportSpec, build_guideline, build_report
from parsers.loader import load_document
from schemas import AuditContext


class FakeLLM:
    """Мок LLM: handler(system, user) -> JSON-ответ или исключение."""

    name = "fake"

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append((system, user))
        response = self.handler(system, user)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture
def llm_error():
    return LLMError


@pytest.fixture
def make_context(tmp_path):
    def _make(spec=None, guideline_blocks=None, max_steps=8, extra_guidelines=()):
        report = load_document(build_report(tmp_path / "report.docx", spec or ReportSpec()), "report", "report")
        docs = [report]
        if guideline_blocks != "none":
            guideline = load_document(
                build_guideline(tmp_path / "guideline.docx", guideline_blocks), "guideline", "guideline"
            )
            docs.append(guideline)
        for doc_id, blocks in extra_guidelines:
            path = build_guideline(tmp_path / f"{doc_id}.docx", blocks)
            docs.append(load_document(path, "guideline", doc_id))
        return AuditContext(documents=docs, max_steps=max_steps)

    return _make


def statuses(result):
    return {f.requirement_id: f.status for f in result.findings}
