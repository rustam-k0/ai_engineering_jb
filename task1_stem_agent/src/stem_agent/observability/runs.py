from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stem_agent.core.state import StemAgentRunResult, TaskSpec
from stem_agent.evaluation.benchmark import evaluate_outputs
from stem_agent.paths import ADOPTED_SPECIALISTS_DIR, RUNS_DIR


def write_run_summary(
    *,
    spec: TaskSpec,
    result: StemAgentRunResult,
    model: str,
    started_at: str | None = None,
    finished_at: str | None = None,
) -> Path:
    run_dir = result.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = build_run_summary(
        spec=spec,
        result=result,
        model=model,
        started_at=started_at,
        finished_at=finished_at,
    )
    summary_path = run_dir / "run_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    return summary_path


def build_run_summary(
    *,
    spec: TaskSpec,
    result: StemAgentRunResult,
    model: str,
    started_at: str | None = None,
    finished_at: str | None = None,
) -> str:
    events = read_trace_events(result.trace_path)
    started_at = started_at or _event_ts(events, first=True)
    finished_at = finished_at or _event_ts(events, first=False) or datetime.now(timezone.utc).isoformat()
    status = str(result.evolution.get("status", "unknown"))
    visible_before = _safe_metrics(spec, result.baseline_outputs)
    visible_after = _safe_metrics(spec, result.final_outputs)
    hidden_gate = _hidden_gate(result, events)
    adopted_path = _adopted_specialist_path(result, events)
    candidate_rows = _candidate_rows(events)
    timeline = _timeline(events)
    key_files = _key_files(result.run_dir, result.trace_path, adopted_path)

    lines = [
        f"# Stem Agent Run Summary: {spec.slug}",
        "",
        "## Task Metadata",
        "",
        f"- Run id: `{_run_id_from_trace(result.trace_path, events)}`",
        f"- Task slug: `{spec.slug}`",
        f"- Run folder: `{result.run_dir.parent.name}`",
        f"- Title: {spec.title}",
        f"- Kind: `{spec.kind}`",
        f"- Model: `{model}`",
        f"- Final status: `{status}`",
        f"- Started at: {started_at or 'unknown'}",
        f"- Finished at: {finished_at or 'unknown'}",
        f"- Run directory: `{result.run_dir}`",
        f"- Trace path: `{result.trace_path}`",
        f"- Adopted specialist path: `{adopted_path or 'none'}`",
        "",
        "## Visible Metrics",
        "",
        _metrics_table(visible_before, visible_after),
        "",
        "## Evaluation Interpretation",
        "",
        _evaluation_interpretation(spec),
        "",
        "## Hidden Validation Metrics",
        "",
        _hidden_metrics_block(hidden_gate),
        "",
        "## Candidate Variants",
        "",
        _candidate_table(candidate_rows),
        "",
        "## Key Files",
        "",
        *[f"- `{path}`" for path in key_files],
        "",
        "## FSM Timeline",
        "",
        *[f"- {item}" for item in timeline],
        "",
    ]
    return "\n".join(lines)


def update_runs_index(
    *,
    spec: TaskSpec,
    result: StemAgentRunResult,
    model: str,
    summary_path: Path,
    started_at: str | None = None,
    finished_at: str | None = None,
    root: Path = RUNS_DIR,
) -> dict[str, Any]:
    events = read_trace_events(result.trace_path)
    hidden_gate = _hidden_gate(result, events)
    visible_before = _safe_metrics(spec, result.baseline_outputs)
    visible_after = _safe_metrics(spec, result.final_outputs)
    started_at = started_at or _event_ts(events, first=True)
    finished_at = finished_at or _event_ts(events, first=False) or datetime.now(timezone.utc).isoformat()
    record = {
        "run_id": _run_id_from_trace(result.trace_path, events),
        "task_slug": spec.slug,
        "run_folder": result.run_dir.parent.name,
        "started_at": started_at,
        "finished_at": finished_at,
        "status": result.evolution.get("status", "unknown"),
        "model": model,
        "run_dir": str(result.run_dir),
        "trace_path": str(result.trace_path),
        "summary_path": str(summary_path),
        "before_score": _metric_score(visible_before),
        "final_score": _metric_score(visible_after),
        "hidden_score": _metric_score((hidden_gate or {}).get("candidate_metrics") or {}),
        "adopted_specialist_path": _adopted_specialist_path(result, events),
    }
    index_path = root / "index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index = {"runs": []}
    runs = [item for item in index.get("runs", []) if item.get("run_id") != record["run_id"]]
    runs.append(record)
    runs.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)
    index["runs"] = runs
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def record_completed_run(
    *,
    spec: TaskSpec,
    result: StemAgentRunResult,
    model: str,
    started_at: str | None = None,
    finished_at: str | None = None,
    root: Path = RUNS_DIR,
) -> dict[str, Any]:
    summary_path = write_run_summary(
        spec=spec,
        result=result,
        model=model,
        started_at=started_at,
        finished_at=finished_at,
    )
    return update_runs_index(
        spec=spec,
        result=result,
        model=model,
        summary_path=summary_path,
        started_at=started_at,
        finished_at=finished_at,
        root=root,
    )


def load_runs_index(root: Path = RUNS_DIR) -> dict[str, Any]:
    index_path = root / "index.json"
    if not index_path.exists():
        return {"runs": []}
    return json.loads(index_path.read_text(encoding="utf-8"))


def list_runs(root: Path = RUNS_DIR, *, limit: int = 20) -> list[dict[str, Any]]:
    return load_runs_index(root).get("runs", [])[:limit]


def inspect_run(identifier: str, root: Path = RUNS_DIR) -> dict[str, Any] | None:
    runs = load_runs_index(root).get("runs", [])
    if identifier == "latest":
        return runs[0] if runs else None
    for run in runs:
        if run.get("run_id") == identifier:
            return run
    for run in runs:
        if run.get("task_slug") == identifier:
            return run
    return None


def format_runs_list(runs: list[dict[str, Any]]) -> str:
    if not runs:
        return "No runs recorded yet. Try: stem-agent run --task <task_slug>"
    lines = ["Recent runs:"]
    for run in runs:
        lines.append(
            "  {run_id}  {task_slug}  {status}  score={score} hidden={hidden}  {summary}".format(
                run_id=run.get("run_id", "unknown"),
                task_slug=run.get("task_slug", "unknown"),
                status=run.get("status", "unknown"),
                score=_display_value(run.get("final_score")),
                hidden=_display_value(run.get("hidden_score")),
                summary=run.get("summary_path", ""),
            )
        )
    return "\n".join(lines)


def format_run_inspect(run: dict[str, Any] | None, identifier: str) -> str:
    if run is None:
        return f"No run found for: {identifier}"
    lines = [
        f"Run: {run.get('run_id', 'unknown')}",
        f"Task: {run.get('task_slug', 'unknown')}",
        f"Status: {run.get('status', 'unknown')}",
        f"Model: {run.get('model', 'unknown')}",
        f"Final score: {_display_value(run.get('final_score'))}",
        f"Hidden score: {_display_value(run.get('hidden_score'))}",
        f"Run directory: {run.get('run_dir')}",
        f"Run summary: {run.get('summary_path')}",
        f"Trace: {run.get('trace_path')}",
        f"Adopted specialist: {run.get('adopted_specialist_path') or 'none'}",
    ]
    return "\n".join(lines)


def read_trace_events(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path or not Path(trace_path).exists():
        return []
    events: list[dict[str, Any]] = []
    with Path(trace_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def _safe_metrics(spec: TaskSpec, outputs: list[dict[str, Any]], *, split: str = "gold") -> dict[str, Any]:
    try:
        return evaluate_outputs(spec, outputs, split=split)
    except Exception as exc:
        return {"task_score": None, "error": str(exc)}


def _hidden_gate(result: StemAgentRunResult, events: list[dict[str, Any]]) -> dict[str, Any] | None:
    if isinstance(result.evolution.get("hidden_validation"), dict):
        return result.evolution["hidden_validation"]
    for record in reversed(events):
        if record.get("event") == "hidden_validation_gate_completed":
            return record.get("payload") or {}
    return None


def _adopted_specialist_path(result: StemAgentRunResult, events: list[dict[str, Any]]) -> str | None:
    for record in reversed(events):
        payload = record.get("payload") or {}
        if record.get("event") == "specialist_adopted" and payload.get("adopted_dir"):
            return str(payload["adopted_dir"])
        if record.get("event") == "adopted_specialist_reused" and payload.get("specialization_id"):
            candidate = ADOPTED_SPECIALISTS_DIR / str(payload["specialization_id"])
            return str(candidate) if candidate.exists() else None
    specialization_id = result.evolution.get("specialization_id")
    if specialization_id:
        candidate = ADOPTED_SPECIALISTS_DIR / str(specialization_id)
        return str(candidate) if candidate.exists() else None
    return None


def _candidate_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for record in events:
        event = record.get("event")
        payload = record.get("payload") or {}
        if event == "candidate_specialist_synthesized":
            name = str(payload.get("specialist_name") or "candidate")
            attempt = int(payload.get("attempt", 0) or 0)
            row = rows.setdefault((name, attempt), {"name": name, "attempt": attempt})
            phenotype = payload.get("phenotype") if isinstance(payload.get("phenotype"), dict) else {}
            row.update(
                {
                    "architecture": phenotype.get("architecture") or "",
                    "stage": "synthesized",
                    "passed": "",
                    "score": "",
                    "reason": "candidate generated",
                }
            )
        elif event == "candidate_organism_pool_created":
            for item in payload.get("organisms", []):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "candidate")
                attempt = int(item.get("attempt", 0) or 0)
                row = rows.setdefault((name, attempt), {"name": name, "attempt": attempt})
                row.update({"architecture": item.get("architecture") or row.get("architecture", ""), "stage": "pooled"})
        elif event in {"candidate_organism_evaluated", "candidate_organism_rejected"}:
            name = str(payload.get("candidate") or "candidate")
            attempt = int(payload.get("attempt", 0) or 0)
            row = rows.setdefault((name, attempt), {"name": name, "attempt": attempt})
            gate = payload.get("gate") if isinstance(payload.get("gate"), dict) else {}
            row.update(
                {
                    "architecture": payload.get("architecture") or row.get("architecture", ""),
                    "stage": payload.get("stage") or row.get("stage", event),
                    "passed": payload.get("passed", False),
                    "score": _metric_score(gate.get("candidate_metrics") or {}),
                    "reason": _short(gate.get("reason") or payload.get("traceback") or "rejected"),
                }
            )
        elif event == "candidate_organism_selected":
            name = str(payload.get("candidate") or "candidate")
            attempt = int(payload.get("attempt", 0) or 0)
            row = rows.setdefault((name, attempt), {"name": name, "attempt": attempt})
            row.update(
                {
                    "architecture": payload.get("architecture") or row.get("architecture", ""),
                    "stage": "selected",
                    "passed": True,
                    "reason": _short(payload.get("reason") or "selected by hidden gate"),
                }
            )
    return sorted(rows.values(), key=lambda item: (int(item.get("attempt", 0)), str(item.get("name", ""))))


def _timeline(events: list[dict[str, Any]]) -> list[str]:
    items: list[str] = []
    for record in events:
        event = record.get("event")
        payload = record.get("payload") or {}
        if event == "fsm_state_transition":
            items.append(
                "{from_state} -> {to_state}".format(
                    from_state=payload.get("from_state", "?"),
                    to_state=payload.get("to_state", "?"),
                )
            )
        elif event == "fsm_route_decision":
            reason = _short(payload.get("reason") or "validation route selected")
            items.append(f"{payload.get('from_state', '?')} -> {payload.get('to_state', '?')}: {reason}")
        elif event == "stem_agent_finished":
            items.append(f"finished: {payload.get('status', 'unknown')}")
    return items or ["No FSM transitions recorded."]


def _key_files(run_dir: Path, trace_path: Path, adopted_path: str | None) -> list[str]:
    files = [str(trace_path), str(run_dir / "run_summary.md")]
    for path in sorted(run_dir.glob("candidate_*")):
        if path.is_dir():
            files.append(str(path))
    artifacts = run_dir / "artifacts"
    if artifacts.exists():
        files.append(str(artifacts))
    if adopted_path:
        files.append(adopted_path)
    return files


def _metrics_table(before: dict[str, Any], after: dict[str, Any]) -> str:
    keys = ["task_score", "schema_validity", "field_accuracy", "exact_record_accuracy"]
    lines = ["| Metric | Before | After |", "| --- | ---: | ---: |"]
    for key in keys:
        lines.append(f"| `{key}` | {_display_value(before.get(key))} | {_display_value(after.get(key))} |")
    return "\n".join(lines)


def _hidden_metrics_block(gate: dict[str, Any] | None) -> str:
    if not gate:
        return "No hidden validation metrics recorded."
    baseline = gate.get("baseline_metrics") or {}
    candidate = gate.get("candidate_metrics") or {}
    lines = [
        f"- Passed: `{gate.get('passed')}`",
        f"- Reason: {_short(gate.get('reason') or 'none')}",
        f"- Baseline score: {_display_value(gate.get('baseline_score') or _metric_score(baseline))}",
        f"- Candidate score: {_display_value(gate.get('candidate_score') or _metric_score(candidate))}",
        "",
        _metrics_table(baseline, candidate),
    ]
    return "\n".join(lines)


def _candidate_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No candidate records found in trace."
    lines = [
        "| Name | Candidate ID | Architecture | Stage | Passed | Score | Reason |",
        "| --- | ---: | --- | --- | --- | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {name} | {attempt} | {architecture} | {stage} | {passed} | {score} | {reason} |".format(
                name=_escape_table(row.get("name")),
                attempt=row.get("attempt", ""),
                architecture=_escape_table(row.get("architecture")),
                stage=_escape_table(row.get("stage")),
                passed=_escape_table(row.get("passed")),
                score=_display_value(row.get("score")),
                reason=_escape_table(_short(row.get("reason"))),
            )
        )
    return "\n".join(lines)


def _event_ts(events: list[dict[str, Any]], *, first: bool) -> str | None:
    if not events:
        return None
    record = events[0] if first else events[-1]
    return record.get("ts")


def _run_id_from_trace(trace_path: Path, events: list[dict[str, Any]]) -> str:
    for record in events:
        if record.get("run_id"):
            return str(record["run_id"])
    return trace_path.parent.name


def _metric_score(metrics: dict[str, Any]) -> Any:
    if not isinstance(metrics, dict):
        return None
    return metrics.get("task_score", metrics.get("score"))


def _display_value(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _evaluation_interpretation(spec: TaskSpec) -> str:
    has_gold = (spec.dataset_dir / "gold.jsonl").exists() or (spec.dataset_dir / "hidden_gold.jsonl").exists()
    if spec.kind == "ad_hoc" and not has_gold:
        return (
            "This is an ad-hoc prompt without gold answers. Numeric before/after "
            "scores are placeholders from the generic evaluator; adoption is based "
            "on sandbox execution, declared output/artifact contract checks, and "
            "the specialist's validation checks. Use dataset-backed tasks for "
            "quantitative before/after claims."
        )
    return (
        "This is a dataset-backed task. Visible metrics compare execution outputs "
        "against the visible gold split; hidden validation uses the hidden split "
        "for adoption without printing hidden gold labels."
    )


def _short(value: Any, limit: int = 140) -> str:
    if value is None:
        return ""
    if is_dataclass(value):
        value = asdict(value)
    text = str(value).replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _escape_table(value: Any) -> str:
    return _display_value(value).replace("|", "\\|").replace("\n", " ")
