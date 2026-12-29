"""Run a real LLM demo or pilot benchmark; no precomputed scores."""
import argparse
import json
from pathlib import Path
from statistics import mean

from pydantic import BaseModel

from agents.content_agent.graph import run_content
from agents.content_agent.llm import get_model
from baselines.single_shot import run_single_shot
from schemas import AgentResult, AuditContext, Block, Document
from .cases import benchmark_cases, demo_case, validation_cases


def load_document(path: str, role: str) -> Document:
    file = Path(path)
    blocks = []
    section = None

    def add(text, page=None):
        if text.strip():
            # Keep long paragraphs searchable in bounded chunks.
            for start in range(0, len(text), 750):
                chunk = text[start:start+750].strip()
                if chunk:
                    blocks.append(Block(block_id=f"p{len(blocks)+1}",
                                        text=chunk, section=section, page=page))

    match file.suffix.lower():
        case ".docx":
            from docx import Document as Word
            for para in Word(file).paragraphs:
                if para.style and para.style.name.startswith("Heading"):
                    section = para.text
                add(para.text)
        case ".pdf":
            import fitz
            with fitz.open(file) as pdf:
                for index, page in enumerate(pdf, 1):
                    for text in page.get_text("blocks"):
                        add(text[4], index)
        case ".txt" | ".md":
            for line in file.read_text(encoding="utf-8-sig").splitlines():
                if line.startswith("#"):
                    section = line.lstrip("# ").strip()
                add(line)
        case _:
            raise ValueError(f"Формат {file.suffix} не поддерживается")
    return Document(doc_id=role, role=role, name=file.name, blocks=blocks)


def evaluate(cases, results):
    tp = fp = fn = correct = total = covered = 0
    evidence_correct = evidence_total = unknown_correct = unknown_total = 0
    extra_count = 0
    for case, result in zip(cases, results):
        requirements = {r.requirement_id: r for r in result.requirements}
        predictions = {}
        for finding in result.findings:
            req = requirements.get(finding.requirement_id)
            source = req.source_ref.block_id if req and req.source_ref.doc_id == "assignment" else None
            if source not in case.expected or source in predictions:
                extra_count += 1
                fp += finding.status == "violated"
            else:
                predictions[source] = finding
        for source, (expected, refs) in case.expected.items():
            total += 1
            finding = predictions.get(source)
            predicted = finding.status if finding else None
            covered += finding is not None
            correct += predicted == expected
            if expected == "unknown":
                unknown_total += 1
                unknown_correct += predicted == "unknown"
            tp += predicted == expected == "violated"
            fp += predicted == "violated" and expected != "violated"
            fn += expected == "violated" and predicted != "violated"
            if finding and finding.status in ("satisfied", "violated"):
                evidence_total += 1
                found = {(ref.doc_id, ref.block_id) for ref in finding.evidence_refs}
                evidence_correct += predicted == expected and bool(found) and found <= {("report", ref) for ref in refs}
    precision = tp/(tp+fp) if tp+fp else 0
    recall = tp/(tp+fn) if tp+fn else 0
    return {
        "violation_precision": precision, "violation_recall": recall,
        "violation_f1": 2*precision*recall/(precision+recall) if precision+recall else 0,
        "status_accuracy": correct/total,
        "requirement_coverage": covered/total,
        "evidence_accuracy": evidence_correct/evidence_total if evidence_total else None,
        "unknown_accuracy": unknown_correct/unknown_total if unknown_total else None,
        "extra_predictions": extra_count, "gold_requirements": total,
        "tp": tp, "fp": fp, "fn": fn,
        "mean_seconds": mean(r.duration_s for r in results),
        "failed_runs": sum(r.status == "failed" for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--check-api", action="store_true", help="Один тестовый запрос без документов")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--suite", choices=["pilot", "validation"], default="pilot")
    parser.add_argument("--report")
    parser.add_argument("--assignment")
    parser.add_argument("--comments")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    try:
        model = get_model()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Провайдер: {model.provider} | Модель: {model.model}", flush=True)
    if args.check_api:
        class HealthCheck(BaseModel):
            answer: str

        try:
            response = model.generate(
                "Верни JSON с полем answer.", "Напиши OK.", HealthCheck, 128)
        except Exception as exc:
            raise SystemExit(f"Проверка API не пройдена: {exc}") from exc
        print(response.model_dump_json())
        return
    if args.benchmark:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit должен быть положительным")
        cases = (validation_cases() if args.suite == "validation" else benchmark_cases())[:args.limit]
        output = {"provider": model.provider, "model": model.model, "suite": args.suite,
                  "cases": [c.name for c in cases],
                  "metrics": {}, "runs": {}}
        # The local model requires warmup; cloud requests do not load local weights.
        if model.provider == "ollama":
            warmup = run_content(demo_case().context, model)
            if warmup.status == "failed":
                raise SystemExit(f"Прогрев не пройден: {warmup.stop_reason}")
        methods = [("single_shot", run_single_shot), ("content_agent", run_content)]
        results = {name: [] for name, _ in methods}
        attempts = {name: 0 for name, _ in methods}
        wait = {name: 0.0 for name, _ in methods}
        limits = {name: 0 for name, _ in methods}
        # Alternate order per case to reduce systematic time/order effects.
        for index, case in enumerate(cases):
            for name, function in (methods if index % 2 == 0 else methods[::-1]):
                calls_before = getattr(model, "request_count", 0)
                wait_before = getattr(model, "retry_wait_seconds", 0.0)
                limits_before = getattr(model, "rate_limit_hits", 0)
                result = function(case.context, model)
                results[name].append(result)
                attempts[name] += getattr(model, "request_count", 0) - calls_before
                wait[name] += getattr(model, "retry_wait_seconds", 0.0) - wait_before
                limits[name] += getattr(model, "rate_limit_hits", 0) - limits_before
                print(f"{name} | {case.name} | {result.status} | {result.duration_s:.1f}s"
                      + (f" | {result.stop_reason}" if result.status == "failed" else ""), flush=True)
        for name, runs in results.items():
            output["metrics"][name] = evaluate(cases, runs)
            if hasattr(model, "request_count"):
                output["metrics"][name]["api_request_attempts"] = attempts[name]
                output["metrics"][name]["rate_limit_hits"] = limits[name]
                output["metrics"][name]["mean_retry_wait_seconds"] = wait[name] / len(cases)
                output["metrics"][name]["mean_seconds_excluding_retry_wait"] = (
                    output["metrics"][name]["mean_seconds"] - wait[name] / len(cases))
            output["metrics"][name]["logical_llm_calls"] = sum(
                event.tool_name in ("single_shot", "extract_requirements", "choose_actions")
                for run in runs for event in run.trace)
            output["metrics"][name]["runs_with_errors"] = sum(
                any(event.status == "error" for event in run.trace) for run in runs)
            output["runs"][name] = [r.model_dump(mode="json") for r in runs]
        path = Path(args.output or ("results/content_validation.json" if args.suite == "validation"
                                    else "results/content_benchmark.json"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(output["metrics"], indent=2, ensure_ascii=False))
        print(f"Результаты: {path}")
    else:
        if args.report or args.assignment:
            if not (args.report and args.assignment):
                parser.error("Нужны одновременно --report и --assignment")
            docs = [load_document(args.report, "report"), load_document(args.assignment, "assignment")]
            if args.comments:
                docs.append(load_document(args.comments, "comments"))
            context = AuditContext(documents=docs, max_steps=args.max_steps)
        else:
            context = demo_case().context
            context.max_steps = args.max_steps
        result = run_content(context, model)
        print(result.model_dump_json(indent=2))
        if result.status == "failed":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
