import json
import unittest

from agents.content_agent.graph import run_content
from agents.content_agent.tools import search_document_evidence
from baselines.single_shot import run_single_shot
from evaluation.content.cases import benchmark_cases
from evaluation.content.run import evaluate
from schemas import AuditContext


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = 0
        self.inputs = []

    def generate(self, system, user, schema, max_tokens=768):
        self.calls += 1
        self.inputs.append(user)
        return schema.model_validate(next(self.responses))


def extraction(task="Выполнить оценку модели по метрике F1."):
    return {"tasks": [{"source": "s1", "task": task}]}


def submit(status="satisfied", refs=None):
    return {"actions": [{"req": "content-001", "action": "submit", "status": status,
                         "refs": refs if refs is not None else ["b1"], "why": "Есть результат."}]}


class ContentAgentTests(unittest.TestCase):
    def setUp(self):
        self.case = benchmark_cases()[0]

    def test_graph_submits_real_evidence(self):
        result = run_content(self.case.context, ScriptedModel(extraction(), submit()))
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.findings[0].status, "satisfied")
        self.assertEqual(result.findings[0].evidence_refs[0].block_id, "r1")
        self.assertIn("0,87", result.findings[0].evidence_refs[0].quote)

    def test_dynamic_tool_and_loop(self):
        model = ScriptedModel(extraction("Определить качество"),
            {"actions": [{"req": "content-001", "action": "read_section", "arg": "Результаты"}]},
            submit())
        result = run_content(self.case.context, model)
        self.assertEqual(result.status, "completed")
        self.assertEqual(model.calls, 3)
        self.assertIn("read_section", [e.tool_name for e in result.trace])

    def test_repeat_is_skipped_and_history_is_visible(self):
        action = {"actions": [{"req": "content-001", "action": "read_section",
                               "arg": "Результаты"}]}
        repeated = {"actions": [{"req": "content-001", "action": "read_section",
                                 "arg": "  РЕЗУЛЬТАТЫ "}]}
        model = ScriptedModel(extraction("Определить качество"),
                              action, repeated, submit())
        result = run_content(self.case.context, model)
        self.assertEqual(result.status, "completed")
        tools = [item.tool_name for item in result.trace]
        self.assertEqual(tools.count("read_section"), 1)
        self.assertEqual(tools.count("skip_repeated_action"), 1)
        history = json.loads(model.inputs[2])["requirements"][0]["history"]
        self.assertEqual(history[-1]["refs"], ["b1"])
        self.assertTrue(json.loads(model.inputs[3])["requirements"][0]["must_submit"])

    def test_repeat_refusal_stops_safely(self):
        action = {"actions": [{"req": "content-001", "action": "read_section",
                               "arg": "Результаты"}]}
        model = ScriptedModel(extraction("Определить качество"),
                              action, action, action)
        result = run_content(self.case.context, model)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.findings[0].status, "unknown")
        self.assertEqual([item.tool_name for item in result.trace].count("read_section"), 1)
        self.assertIn("stop_repeat", [item.tool_name for item in result.trace])

    def test_hallucinated_evidence_downgraded(self):
        result = run_content(self.case.context, ScriptedModel(extraction(), submit(refs=["b999"])))
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.findings[0].status, "unknown")
        self.assertEqual(result.findings[0].evidence_refs, [])

    def test_no_evidence_downgraded(self):
        result = run_content(self.case.context, ScriptedModel(extraction(), submit(refs=[])))
        self.assertEqual(result.findings[0].status, "unknown")

    def test_budget(self):
        ctx = self.case.context.model_copy(update={"max_steps": 1})
        model = ScriptedModel(extraction(),
            {"actions": [{"req": "content-001", "action": "search", "arg": "F1"}]})
        result = run_content(ctx, model)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.findings[0].status, "unknown")
        self.assertIn("лимит", result.stop_reason)

    def test_empty_input(self):
        model = ScriptedModel()
        result = run_content(AuditContext(), model)
        self.assertEqual(result.status, "failed")
        self.assertEqual(model.calls, 0)

    def test_bad_source(self):
        result = run_content(self.case.context, ScriptedModel(
            {"tasks": [{"source": "s999", "task": "Fake"}]}))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.requirements, [])

    def test_search(self):
        self.assertEqual(search_document_evidence(self.case.context, "метрика F1"), ["b1"])
        self.assertEqual(search_document_evidence(self.case.context, "бананы"), [])

    def test_baseline_and_metrics(self):
        model = ScriptedModel({"tasks": [{"source": "s1", "task": "F1", "status": "satisfied",
                                          "refs": ["b1"], "why": "F1=0,87"}]})
        result = run_single_shot(self.case.context, model)
        self.assertEqual(model.calls, 1)
        self.assertEqual(result.status, "completed")
        metrics = evaluate([self.case], [result])
        self.assertEqual(metrics["status_accuracy"], 1)
        self.assertEqual(metrics["evidence_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
