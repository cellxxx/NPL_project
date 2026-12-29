import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.content.cases import benchmark_cases, validation_cases
from evaluation.content.run import main
from schemas import AgentResult


class EvaluationTests(unittest.TestCase):
    def test_validation_cases_have_separate_ids_and_valid_gold(self):
        cases = validation_cases()
        self.assertTrue(set(c.name for c in cases).isdisjoint(c.name for c in benchmark_cases()))
        statuses = set()
        for case in cases:
            sources = {b.block_id for d in case.context.documents
                       if d.role == "assignment" for b in d.blocks}
            report = {b.block_id for d in case.context.documents
                      if d.role == "report" for b in d.blocks}
            self.assertEqual(set(case.expected), sources)
            for status, refs in case.expected.values():
                statuses.add(status)
                self.assertTrue(refs <= report)
                self.assertEqual(bool(refs), status != "unknown")
        self.assertEqual(statuses, {"unknown", "satisfied", "violated"})

    def test_alternating_order_and_retry_metrics(self):
        class Model:
            model, provider = "mock", "groq"
            request_count = 0
            retry_wait_seconds = 0.0
            rate_limit_hits = 0

        model = Model()
        order = []

        def fake(name, context, model):
            order.append(name)
            model.request_count += 2
            model.retry_wait_seconds += 1.0
            model.rate_limit_hits += 1
            return AgentResult(agent="content", status="failed", duration_s=2.0)

        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "validation.json"
            with patch("evaluation.content.run.get_model", return_value=model), \
                 patch("evaluation.content.run.run_content",
                       side_effect=lambda c, m: fake("agent", c, m)), \
                 patch("evaluation.content.run.run_single_shot",
                       side_effect=lambda c, m: fake("baseline", c, m)), \
                 patch("sys.argv", ["run", "--benchmark", "--suite", "validation",
                                    "--limit", "2", "--output", str(output)]):
                main()
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(order, ["baseline", "agent", "agent", "baseline"])
        self.assertEqual(result["suite"], "validation")
        for metrics in result["metrics"].values():
            self.assertEqual(metrics["api_request_attempts"], 4)
            self.assertEqual(metrics["rate_limit_hits"], 2)
            self.assertEqual(metrics["mean_retry_wait_seconds"], 1.0)
            self.assertEqual(metrics["mean_seconds_excluding_retry_wait"], 1.0)
