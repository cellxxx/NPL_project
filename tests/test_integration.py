import json
from pathlib import Path
from unittest.mock import patch

import httpx
from groq import Groq

from agents.content_agent.llm import GroqModel
from agents.content_agent.tools import report_blocks
from agents.compliance_agent.graph import run_compliance
from agents.llm import SharedModelAdapter
from evaluation.multi_agent.cases import cases, demo_case
from orchestration.graph import run_audit
from schemas import AuditContext


class CombinedTestModel:
    """Controlled fake transport; no actual API calls in unit tests."""
    provider = "test"
    model = "scripted"

    def __init__(self, context):
        self.context = context
        self.extraction_calls = 0

    def generate(self, system, user, schema, max_tokens=768):
        if schema.__name__ == "Extraction":
            assignment = next(d for d in self.context.documents if d.role == "assignment")
            return schema.model_validate({"tasks": [
                {"source": f"s{i}", "task": b.text} for i, b in enumerate(assignment.blocks, 1)
            ]})
        observed = report_blocks(self.context)
        evidence = {}
        for key, (_, block) in observed.items():
            text = block.text
            if text.startswith("Качество модели"):
                evidence["content-001"] = (key, "satisfied")
            if text.startswith("Время выполнения"):
                evidence["content-002"] = (key, "violated")
        return schema.model_validate({"actions": [
            {"req": req, "action": "submit", "status": status, "refs": [key],
             "why": "См. абзац отчёта."}
            for req, (key, status) in evidence.items()
        ]})

    def complete_json(self, system, user):
        self.extraction_calls += 1
        return [
            {"param": "font_size", "expected": 14, "comparator": "eq",
             "applies_to": "all", "block_id": "l1", "quote": "размер 14 пт"},
        ]


def test_joint_graph_with_shared_transport():
    ctx = demo_case().content_case.context
    model = CombinedTestModel(ctx)
    result = run_audit(ctx, model=model)
    assert model.extraction_calls == 1
    assert result.content.status == "completed", result.content.model_dump()
    assert result.compliance.status == "completed"
    assert any(f.agent == "content" and f.status == "violated" for f in result.findings)
    assert any(f.agent == "compliance" and f.status == "violated" for f in result.findings)
    assert len(result.findings) == len(result.content.findings) + len(result.compliance.findings)


def test_compliance_survives_content_failure():
    ctx = demo_case().content_case.context
    with patch("orchestration.graph.get_model", side_effect=ValueError("API not configured")):
        result = run_audit(ctx, use_compliance_llm=False)
    assert result.status == "partial"
    assert result.content.status == "failed"
    assert result.compliance.findings


def test_synthetic_gold_matches_regex_checks():
    for scenario in cases():
        result = run_compliance(scenario.content_case.context, use_llm=False)
        actual = {f.requirement_id: f.status for f in result.findings}
        assert actual == {k: v["status"] for k, v in scenario.compliance_gold.items()}


def test_missing_documents():
    result = run_audit(AuditContext(), model=CombinedTestModel(AuditContext()), use_compliance_llm=False)
    assert result.status == "failed"


def test_groq_bridge_request(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "unit-test-key")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    model = GroqModel()
    model.client.close()
    def handler(request):
        body = json.loads(request.content)
        assert body["response_format"]["type"] == "json_object"
        assert '"result"' in body["messages"][0]["content"]
        return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0,
            "model": model.model, "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": '{"result":[{"param":"font_size","expected":14}]}'}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model.client = Groq(api_key=model.api_key, base_url=model.url, max_retries=0, http_client=client)
        assert SharedModelAdapter(model).complete_json("Return list", "Test") == [
            {"param": "font_size", "expected": 14}]
        assert model.request_count == 1


def test_streamlit_demo_end_to_end():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=20).run()
    assert not app.exception
    with patch("orchestration.graph.get_model", return_value=CombinedTestModel(demo_case().content_case.context)):
        app.button[0].click().run()
    assert not app.exception
    assert app.metric[2].label == "Нарушения"
    assert app.metric[2].value == "2"
    assert len(app.tabs) == 2
