"""Воспроизводимый прогон оценки ComplianceAgent и rule-based baseline.

    python -m evaluation.compliance.build_dataset          # один раз: создать сценарии
    python -m evaluation.compliance.run_eval --split test  # прогон (нужен API.json для LLM-режима)
    python -m evaluation.compliance.run_eval --no-llm      # только режим без LLM (regex-извлечение)

Результаты пишутся в ``results/compliance/``: ``<method>.jsonl`` (по сценариям), ``summary.csv``
(итоговые метрики) и ``config.json`` (параметры прогона). Числа в README переносятся только отсюда.
Скрипт НЕ вызывается автоматически и не запускался при разработке: финальный прогон
делается на готовом проекте.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

from agents.compliance_agent.graph import run_compliance
from agents.llm import SharedModelAdapter, build_llm, load_llm_config
from baselines.rule_based import run_rule_based
from parsers.loader import load_document
from schemas import AgentResult, AuditContext, Document

from .build_dataset import DEFAULT_OUT
from .metrics import Counts, count_tool_calls, score_scenario, scores_from_counts, timing_summary

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "compliance"


def load_scenarios(dataset_dir: Path, split: str) -> list[dict[str, Any]]:
    path = dataset_dir / "dataset.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Сначала: python -m evaluation.compliance.build_dataset")
    scenarios = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [s for s in scenarios if split == "all" or s["split"] == split]


def build_context(dataset_dir: Path, scenario: dict[str, Any]) -> AuditContext:
    docs: list[Document] = [
        load_document(dataset_dir / scenario["report"], "report", "report"),
        load_document(dataset_dir / scenario["guideline"], "guideline", "guideline"),
    ]
    if scenario.get("template"):
        docs.append(load_document(dataset_dir / scenario["template"], "guideline", "template"))
    return AuditContext(documents=docs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_OUT))
    parser.add_argument("--out", default=str(RESULTS_DIR))
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--no-llm", action="store_true", help="не использовать LLM (regex-извлечение)")
    parser.add_argument("--repeats", type=int, default=1, help="повторов на сценарий (для оценки времени)")
    args = parser.parse_args()

    dataset_dir, out_dir = Path(args.dataset), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = load_scenarios(dataset_dir, args.split)

    llm = None if args.no_llm else build_llm()
    config = load_llm_config() if not args.no_llm and not isinstance(llm, SharedModelAdapter) else None
    llm_label = "none" if llm is None else getattr(llm, "name", "llm")

    methods: dict[str, Callable[[AuditContext, dict[str, Any]], AgentResult]] = {
        "rule_based": lambda ctx, sc: run_rule_based(ctx),
        "compliance_agent": lambda ctx, sc: run_compliance(
            ctx, llm=llm, use_llm=False, priority=sc.get("priority") or None,
            cache_dir=out_dir / "cache" if llm is not None else None,
        ),
    }

    summary_rows: list[dict[str, Any]] = []
    for method, runner in methods.items():
        totals = Counts()
        durations: list[float] = []
        calls: list[int] = []
        with (out_dir / f"{method}.jsonl").open("w", encoding="utf-8") as handle:
            for scenario in scenarios:
                context = build_context(dataset_dir, scenario)
                documents = {d.doc_id: d for d in context.documents}
                result: AgentResult | None = None
                for _ in range(max(1, args.repeats)):
                    started = time.perf_counter()
                    result = runner(context, scenario)
                    durations.append(time.perf_counter() - started)
                    calls.append(count_tool_calls(result))
                assert result is not None
                counts = score_scenario(scenario["gold"], result, documents)
                totals.add(counts)
                handle.write(
                    json.dumps(
                        {
                            "scenario_id": scenario["scenario_id"],
                            "split": scenario["split"],
                            "status": result.status,
                            "stop_reason": result.stop_reason,
                            "duration_s": result.duration_s,
                            "findings": {f.requirement_id: f.status for f in result.findings},
                            "counts": counts.__dict__,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        row = {"method": method, "split": args.split, "scenarios": len(scenarios)}
        row.update(scores_from_counts(totals).as_row())
        row.update(timing_summary(durations, calls))
        summary_rows.append(row)

    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "split": args.split,
                "scenarios": len(scenarios),
                "repeats": args.repeats,
                "llm": llm_label,
                "llm_provider": getattr(llm, "provider", config.provider if config else None),
                "llm_model": getattr(llm, "model", config.model if config else None),
                "dataset": str(dataset_dir),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for row in summary_rows:
        print(row["method"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k.startswith(("precision", "recall", "f1"))})


if __name__ == "__main__":
    main()
