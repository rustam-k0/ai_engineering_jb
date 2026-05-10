from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore", category=PendingDeprecationWarning)
try:
    from langchain_core._api.deprecation import LangChainPendingDeprecationWarning

    warnings.filterwarnings("ignore", category=LangChainPendingDeprecationWarning)
except Exception:
    pass

from dotenv import load_dotenv

from stem_agent.core.agent import RuntimeStemAgent
from stem_agent.core.state import TaskSpec
from stem_agent.evaluation.benchmark import evaluate_outputs
from stem_agent.evolution.adopt import inspect_adopted_specialist, list_adopted_specialists
from stem_agent.artifacts import _render_image_with_openai
from stem_agent.journal import WriteupJournal
from stem_agent.llm import LLMClient
from stem_agent.observability.runs import (
    format_run_inspect,
    format_runs_list,
    inspect_run,
    list_runs,
    record_completed_run,
)
from stem_agent.paths import DATASETS_DIR, PROJECT_ROOT, RUNS_DIR, TASK_CLASSES_DIR
from stem_agent.tracing import TraceLogger
from stem_agent.ux import HumanProgressLogger, print_final_summary


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="stem-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run")
    run.add_argument("--task", help="Task slug from task_classes/. Optional if --prompt is provided.")
    run.add_argument("--prompt", help="Optional raw user prompt overriding the task objective text.")
    run.add_argument("--name", help="Optional human-friendly run folder name, e.g. support-notes-report-demo.")
    run.add_argument("--max-retries", type=int, default=2, help="Repair attempts after the first failed sandbox run.")
    run.add_argument("--model", help="OpenAI model name. Defaults to OPENAI_MODEL or gpt-5.4.")

    bench = subparsers.add_parser("bench")
    bench.add_argument("--task", action="append", required=True, help="Task slug. Repeat for multiple tasks.")
    bench.add_argument("--runs", type=int, default=5, help="Real runs per task.")
    bench.add_argument("--max-retries", type=int, default=2)
    bench.add_argument("--model", help="OpenAI model name. Defaults to OPENAI_MODEL or gpt-5.4.")

    trace_last = subparsers.add_parser("trace-last", help="Print the latest local JSONL trace path and tail.")
    trace_last.add_argument("--task", help="Optional task slug under runs/.")
    trace_last.add_argument("--lines", type=int, default=5)
    trace_last.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    runs_parser = subparsers.add_parser("runs", help="List or inspect local runs.")
    runs_subparsers = runs_parser.add_subparsers(dest="runs_command", required=True)
    runs_list = runs_subparsers.add_parser("list", help="List recent runs.")
    runs_list.add_argument("--limit", type=int, default=20)
    runs_inspect = runs_subparsers.add_parser("inspect", help="Inspect a run id, latest, or latest for a task slug.")
    runs_inspect.add_argument("identifier")

    subparsers.add_parser("smoke-openai", help="Smoke-check OpenAI credentials with tracing.")
    subparsers.add_parser("smoke-openai-image", help="Smoke-check OpenAI image generation.")
    subparsers.add_parser("smoke-langfuse", help="Smoke-check Langfuse mirroring with a local trace fallback.")

    specialists = subparsers.add_parser("specialists", help="List or inspect adopted specialists.")
    specialist_subparsers = specialists.add_subparsers(dest="specialists_command", required=True)
    specialist_subparsers.add_parser("list", help="List adopted specialists.")
    inspect = specialist_subparsers.add_parser("inspect", help="Inspect an adopted specialist.")
    inspect.add_argument("specialization_id")

    args = parser.parse_args()
    if args.command == "bench":
        payload = run_benchmark(
            [load_task_spec(slug) for slug in args.task],
            runs=args.runs,
            max_retries=args.max_retries,
            model=args.model,
        )
        print(json.dumps(payload, indent=2))
        return
    if args.command == "trace-last":
        payload = latest_trace_payload(task=args.task, lines=args.lines)
        print(json.dumps(payload, indent=2) if args.json else _format_latest_trace(payload))
        return
    if args.command == "runs":
        if args.runs_command == "list":
            print(format_runs_list(list_runs(limit=args.limit)))
            return
        if args.runs_command == "inspect":
            print(format_run_inspect(inspect_run(args.identifier), args.identifier))
            return
    if args.command == "smoke-openai":
        print(json.dumps(smoke_openai(), indent=2))
        return
    if args.command == "smoke-openai-image":
        print(json.dumps(smoke_openai_image(), indent=2))
        return
    if args.command == "smoke-langfuse":
        print(json.dumps(smoke_langfuse(), indent=2))
        return
    if args.command == "specialists":
        if args.specialists_command == "list":
            print(json.dumps(list_adopted_specialists(), indent=2))
            return
        if args.specialists_command == "inspect":
            print(json.dumps(inspect_adopted_specialist(args.specialization_id), indent=2))
            return

    if not args.task and not args.prompt:
        parser.error("run requires --task, --prompt, or both")
    spec = load_task_spec(args.task) if args.task else ad_hoc_task_spec(args.prompt)

    if args.command == "run":
        result = run_stem_agent(
            spec,
            raw_prompt=args.prompt,
            run_name=args.name,
            max_retries=args.max_retries,
            model=args.model,
        )
        print_final_summary(result, run_dir=result.run_dir, run_record=result.run_record)


def load_task_spec(slug: str) -> TaskSpec:
    path = TASK_CLASSES_DIR / f"{slug}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return TaskSpec(
        slug=data["slug"],
        title=data["title"],
        kind=data["kind"],
        objective=data["objective"],
        dataset_dir=DATASETS_DIR / data["dataset"],
        expected_capabilities=data["expected_capabilities"],
        success_metrics=data["success_metrics"],
        adoption_gate=data.get("adoption_gate"),
    )


def ad_hoc_task_spec(prompt: str) -> TaskSpec:
    slug = f"ad_hoc_{_prompt_slug(prompt)}"

    return TaskSpec(
        slug=slug,
        title=f"Ad Hoc: {_prompt_title(prompt)}",
        kind="ad_hoc",
        objective=prompt,
        dataset_dir=RUNS_DIR / slug / "dataset",
        expected_capabilities=[],
        success_metrics=["satisfy the raw user prompt"],
    )


def run_stem_agent(
    spec: TaskSpec,
    *,
    raw_prompt: str | None = None,
    run_name: str | None = None,
    max_retries: int = 2,
    model: str | None = None,
):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_slug = _safe_run_name(run_name) if run_name else spec.slug
    run_dir = RUNS_DIR / run_slug / run_id
    active_model = model or os.getenv("OPENAI_MODEL", "gpt-5.4")
    trace = TraceLogger(
        run_dir / "trace.jsonl",
        run_name=f"stem-agent-{spec.slug}",
        run_id=run_id,
        task_slug=spec.slug,
        model=active_model,
    )
    journal = WriteupJournal(PROJECT_ROOT / "WRITEUP_JOURNAL.md")
    trace.add_listener(HumanProgressLogger(run_id=run_id, task_slug=spec.slug, model=active_model, run_dir=run_dir))
    result = RuntimeStemAgent(llm=LLMClient(model=active_model), max_retries=max_retries).run(
        spec,
        trace,
        run_dir,
        raw_prompt=raw_prompt,
        journal=journal,
    )
    record = record_completed_run(spec=spec, result=result, model=active_model)
    result.run_record = record
    return result


def _safe_run_name(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug[:64].strip("_") or "named_run"


def _prompt_slug(prompt: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")
    words = [word for word in slug.split("_") if word]
    stop = {
        "a",
        "an",
        "and",
        "build",
        "create",
        "design",
        "that",
        "the",
        "with",
        "for",
        "into",
        "reads",
        "read",
        "specialist",
        "agent",
    }
    useful = [word for word in words if word not in stop]
    selected = useful[:5] or words[:5] or ["prompt"]
    return "_".join(selected)[:48].strip("_")


def _prompt_title(prompt: str) -> str:
    cleaned = " ".join(prompt.split())
    return cleaned[:70] + ("..." if len(cleaned) > 70 else "")


def run_benchmark(
    specs: list[TaskSpec],
    *,
    runs: int,
    max_retries: int,
    model: str | None,
) -> dict[str, object]:
    summary: dict[str, object] = {"runs_per_task": runs, "tasks": {}}
    for spec in specs:
        task_runs = []
        for _ in range(runs):
            result = run_stem_agent(spec, max_retries=max_retries, model=model)
            hidden_gate = result.evolution.get("hidden_validation") or {}
            task_runs.append(
                {
                    "status": result.evolution.get("status"),
                    "trace": str(result.trace_path),
                    "before": evaluate_outputs(spec, result.baseline_outputs),
                    "after": evaluate_outputs(spec, result.final_outputs),
                    "hidden_before": hidden_gate.get("baseline_metrics"),
                    "hidden_after": hidden_gate.get("candidate_metrics"),
                    "tokens": _trace_token_totals(result.trace_path),
                }
            )
        summary["tasks"][spec.slug] = {
            "runs": task_runs,
            "aggregate": _aggregate_runs(task_runs),
        }
    return summary


def _trace_token_totals(path) -> dict[str, int | float | None]:
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    estimated_cost = 0.0
    saw_cost = False
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("event") != "llm_generation":
                continue
            payload = record.get("payload", {})
            usage = payload.get("usage") or {}
            input_tokens += int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
            output_tokens += int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
            total_tokens += int(usage.get("total_tokens", 0) or 0)
            cost = payload.get("estimated_cost_usd")
            if cost is not None:
                estimated_cost += float(cost)
                saw_cost = True
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens or input_tokens + output_tokens,
        "estimated_cost_usd": round(estimated_cost, 8) if saw_cost else None,
    }


def _aggregate_runs(runs: list[dict[str, object]]) -> dict[str, object]:
    statuses = [str(run.get("status")) for run in runs]
    hidden_scores = [
        float((run.get("hidden_after") or {}).get("task_score", 0.0))
        for run in runs
        if isinstance(run.get("hidden_after"), dict)
    ]
    weak_improvements = []
    for run in runs:
        before = run.get("hidden_before") or {}
        after = run.get("hidden_after") or {}
        if isinstance(before, dict) and isinstance(after, dict):
            weak_improvements.append(
                str(run.get("status")) != "self_evolved"
                and float(after.get("task_score", 0.0) or 0.0) > float(before.get("task_score", 0.0) or 0.0)
            )
    totals = [run.get("tokens", {}) for run in runs]
    token_total = sum(int(tokens.get("total_tokens", 0)) for tokens in totals if isinstance(tokens, dict))
    return {
        "success_rate": _mean([status == "self_evolved" for status in statuses]),
        "adoption_rate": _mean([status == "self_evolved" for status in statuses]),
        "rollback_rate": _mean([status == "rolled_back" for status in statuses]),
        "weak_improvement_not_adopted_rate": _mean(weak_improvements),
        "hidden_score_mean": _mean(hidden_scores),
        "hidden_score_variance": _variance(hidden_scores),
        "hidden_score_distribution": hidden_scores,
        "failure_modes": {
            "sandbox_or_gate_rollback": statuses.count("rolled_back"),
            "runtime_failed": statuses.count("failed"),
            "adopted": statuses.count("self_evolved"),
        },
        "total_tokens": token_total,
    }


def _mean(values) -> float:
    items = [float(value) for value in values]
    return round(sum(items) / len(items), 4) if items else 0.0


def _variance(values) -> float:
    items = [float(value) for value in values]
    if len(items) < 2:
        return 0.0
    mean = sum(items) / len(items)
    return round(sum((item - mean) ** 2 for item in items) / len(items), 4)


def latest_trace_payload(*, task: str | None = None, lines: int = 5) -> dict[str, object]:
    root = RUNS_DIR / task if task else RUNS_DIR
    traces = sorted(root.glob("**/trace.jsonl"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not traces:
        return {"found": False, "root": str(root), "trace": None, "tail": []}
    trace_path = traces[0]
    tail = trace_path.read_text(encoding="utf-8").splitlines()[-max(lines, 0) :]
    summary_path = trace_path.parent / "run_summary.md"
    return {
        "found": True,
        "root": str(root),
        "trace": str(trace_path),
        "summary": str(summary_path) if summary_path.exists() else None,
        "tail": tail,
    }


def _format_latest_trace(payload: dict[str, object]) -> str:
    if not payload.get("found"):
        return f"No local trace found under {payload['root']}"
    tail = "\n".join(str(line) for line in payload.get("tail", []))
    summary = f"Run summary: {payload['summary']}\n" if payload.get("summary") else ""
    return f"Trace: {payload['trace']}\n{summary}{tail}"


def smoke_openai() -> dict[str, object]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    trace = TraceLogger(
        RUNS_DIR / "_smoke" / run_id / "trace.jsonl",
        run_name="stem-agent-smoke-openai",
        run_id=run_id,
        task_slug="_smoke",
        model=os.getenv("OPENAI_MODEL", "gpt-5.4"),
    )
    try:
        result = LLMClient().complete(
            system="Return a tiny plain-text health check.",
            user="Say ok.",
            trace=trace,
            name="smoke_openai",
        )
        trace.set_context(status="ok")
        trace.event("smoke_openai_completed", chars=len(result.text))
        return {"ok": True, "trace": str(trace.path), "model": result.model, "text_preview": result.text[:80]}
    except Exception as exc:
        trace.set_context(status="failed")
        trace.event("smoke_openai_failed", error=str(exc))
        return {"ok": False, "trace": str(trace.path), "error": str(exc)}
    finally:
        trace.flush()


def smoke_openai_image() -> dict[str, object]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = RUNS_DIR / "_smoke" / run_id
    trace = TraceLogger(
        run_dir / "trace.jsonl",
        run_name="stem-agent-smoke-openai-image",
        run_id=run_id,
        task_slug="_smoke",
        model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1"),
    )
    path = run_dir / "openai-image-smoke.png"
    prompt = "A small clean diagram of a green checkmark on a white background"
    result = _render_image_with_openai(path, prompt)
    status = "ok" if result.get("ok") else "failed"
    trace.set_context(status=status)
    trace.event("smoke_openai_image_completed", **result)
    trace.flush()
    return {
        "ok": bool(result.get("ok")),
        "trace": str(trace.path),
        "path": str(path),
        "model": result.get("model"),
        "endpoint": result.get("endpoint", "images.generate"),
        "error": result.get("error"),
        "bytes": path.stat().st_size if path.exists() else 0,
    }


def smoke_langfuse() -> dict[str, object]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    trace = TraceLogger(
        RUNS_DIR / "_smoke" / run_id / "trace.jsonl",
        run_name="stem-agent-smoke-langfuse",
        run_id=run_id,
        task_slug="_smoke",
        model=os.getenv("OPENAI_MODEL", "gpt-5.4"),
    )
    trace.event("smoke_langfuse_event", message="local JSONL trace is alive")
    trace.generation("smoke_langfuse_generation", "ping", "pong", model=trace.context.model)
    trace.set_context(status="ok")
    trace.flush()
    return {"ok": True, "trace": str(trace.path), "langfuse_enabled": trace._langfuse.client is not None}


if __name__ == "__main__":
    main()
