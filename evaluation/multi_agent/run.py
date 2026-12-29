"""Run end-to-end demo or benchmark with the configured real model."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from agents.content_agent.llm import get_model
from baselines.rule_based import run_rule_based
from baselines.single_shot import run_single_shot
from evaluation.content.run import evaluate
from evaluation.compliance.metrics import Counts, score_scenario, scores_from_counts
from orchestration.graph import combine_results, run_audit
from .cases import cases, demo_case


def aggregate(scenarios, results):
    content_metrics = evaluate([c.content_case for c in scenarios],
                               [r.content for r in results])
    totals = Counts()
    for c, result in zip(scenarios, results):
        docs = {d.doc_id: d for d in c.content_case.context.documents}
        totals.add(score_scenario(c.compliance_gold, result.compliance, docs))
    tp = content_metrics["tp"] + totals.tp
    fp = content_metrics["fp"] + totals.fp
    fn = content_metrics["fn"] + totals.fn
    return {
        "violation_precision": tp / (tp + fp) if tp + fp else None,
        "violation_recall": tp / (tp + fn) if tp + fn else None,
        "violation_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "tp": tp, "fp": fp, "fn": fn,
        "mean_seconds": mean(r.duration_s for r in results),
        "failed_agents": sum(a.status == "failed" for r in results for a in (r.content, r.compliance)),
        "content": content_metrics,
        "compliance": scores_from_counts(totals).as_row(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--no-compliance-llm", action="store_true")
    parser.add_argument("--output", default="results/multi_agent.json")
    args = parser.parse_args()
    model = get_model()
    if not args.benchmark:
        result = run_audit(demo_case().content_case.context, model=model,
                           use_compliance_llm=not args.no_compliance_llm)
        print(result.model_dump_json(indent=2))
        if result.status == "failed":
            raise SystemExit(1)
        return
    scenarios = cases()
    runs = {"fixed_rules_plus_single_shot": [], "two_agents": []}
    calls = {key: 0 for key in runs}
    waits = {key: 0.0 for key in runs}
    for i, scenario in enumerate(scenarios):
        context = scenario.content_case.context
        for key in (list(runs) if i % 2 == 0 else list(reversed(runs))):
            before_calls = getattr(model, "request_count", 0)
            before_wait = getattr(model, "retry_wait_seconds", 0.0)
            start = perf_counter()
            if key == "two_agents":
                result = run_audit(context, model=model,
                                   use_compliance_llm=not args.no_compliance_llm)
            else:
                content = run_single_shot(context, model)
                compliance = run_rule_based(context)
                result = combine_results(content, compliance, perf_counter()-start)
            runs[key].append(result)
            calls[key] += getattr(model, "request_count", 0) - before_calls
            waits[key] += getattr(model, "retry_wait_seconds", 0.0) - before_wait
            print(f"{key} | {scenario.content_case.name} | {result.status} | {result.duration_s:.2f}s", flush=True)
    metrics = {key: aggregate(scenarios, values) for key, values in runs.items()}
    for key in metrics:
        if hasattr(model, "request_count"):
            metrics[key]["api_attempts"] = calls[key]
            metrics[key]["retry_wait_seconds"] = waits[key]
    output = {"provider": model.provider, "model": model.model,
              "compliance_llm": not args.no_compliance_llm,
              "cases": [c.content_case.name for c in scenarios],
              "metrics": metrics,
              "runs": {k: [r.model_dump(mode="json") for r in v] for k, v in runs.items()}}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
