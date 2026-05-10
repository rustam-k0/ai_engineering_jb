from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

class HumanProgressLogger:
    """Compact terminal logger for Stem Agent execution."""

    STEP_LABELS = {
        "baseline": (1, "baseline"),
        "analyze": (2, "analyze"),
        "research": (3, "research"),
        "design_candidates": (4, "synthesize"),
        "validate": (5, "sandbox + hidden gate"),
        "assimilate": (7, "adopt"),
        "execute": (8, "execute"),
        "rollback": (7, "rollback"),
    }

    def __init__(
        self,
        *,
        run_id: str | None = None,
        task_slug: str | None = None,
        model: str | None = None,
        run_dir: Path | None = None,
    ) -> None:
        self.start_time = datetime.now()
        self.last_node = None
        self.run_id = run_id
        self.task_slug = task_slug
        self.model = model
        self.run_dir = run_dir
        self._printed_header = False

    def log_event(self, event: str, payload: dict[str, Any]) -> None:
        if event == "stem_agent_started":
            self._print_header(payload)
        elif event == "baseline_probe_completed":
            print(f"[1/8] baseline OK - {payload.get('cases', 0)} cases probed")
        elif event == "fsm_state_transition":
            from_state = payload.get("from_state", "?")
            to_state = payload.get("to_state", "?")
            print(f"      {from_state} -> {to_state}")
        elif event == "state_diff":
            node = payload.get("node")
            if node and node != self.last_node:
                self.last_node = node
                step, label = self.STEP_LABELS.get(node, (0, str(node)))
                prefix = f"[{step}/8]" if step else "[*/8]"
                changed = ", ".join(str(item) for item in payload.get("changed_keys", [])[:4])
                reason = f" - updated {changed}" if changed else ""
                print(f"{prefix} {label}{reason}")
        elif event == "analysis_completed":
            profile = payload.get("analysis", {}).get("task_profile") or payload.get("analysis", {}).get("problem_class")
            print(f"      analysis: {self._short(profile or 'task profile ready')}")
        elif event == "scout_queries_selected":
            queries = payload.get("queries", [])
            print(f"      research queries: {self._short(', '.join(queries[:3]))}")
        elif event == "candidate_specialist_synthesized":
            name = payload.get("specialist_name", "specialist")
            candidate_id = payload.get("attempt", 0)
            phenotype = payload.get("phenotype") if isinstance(payload.get("phenotype"), dict) else {}
            architecture = phenotype.get("architecture") or "unknown architecture"
            print(f"      candidate: {name} id={candidate_id} arch={architecture}")
        elif event == "candidate_sandbox_validation_completed":
            status = str(payload.get("status", "unknown"))
            marker = "OK" if status == "sandbox_validated" else "FAIL"
            print(f"      sandbox {marker} candidate_id={payload.get('attempt')} dir={payload.get('candidate_dir')}")
        elif event == "candidate_organism_evaluated":
            gate = payload.get("gate") if isinstance(payload.get("gate"), dict) else {}
            marker = "OK" if payload.get("passed") else "FAIL"
            score = gate.get("candidate_score")
            before = gate.get("baseline_score")
            print(
                "      hidden gate {marker} candidate={candidate} before={before} after={after} reason={reason}".format(
                    marker=marker,
                    candidate=payload.get("candidate"),
                    before=self._score(before),
                    after=self._score(score),
                    reason=self._short(gate.get("reason")),
                )
            )
        elif event == "candidate_organism_selected":
            name = payload.get("candidate")
            print(f"      selected: {name} arch={payload.get('architecture', 'unknown')} reason={self._short(payload.get('reason'))}")
        elif event == "fsm_route_decision":
            print(
                "      route: {from_state} -> {to_state} reason={reason}".format(
                    from_state=payload.get("from_state", "?"),
                    to_state=payload.get("to_state", "?"),
                    reason=self._short(payload.get("reason") or "gate passed"),
                )
            )
        elif event == "mutation_applied":
            sid = payload.get("specialization_id", "specialist")
            print(f"[7/8] adopt OK - {sid}")
        elif event == "candidate_rolled_back":
            print(f"[7/8] rollback FAIL - {self._short(payload.get('reason'))}")
        elif event == "specialist_execution_completed":
            print(f"[8/8] execute OK - {payload.get('cases', 0)} cases")
        elif event == "artifacts_materialized":
            paths = payload.get("materialized_paths", [])
            if paths:
                print(f"      artifacts: {len(paths)} materialized")
        elif event == "sandbox_failure_reflected":
            lesson = payload.get("lesson", "Unknown error")
            print(f"      reflection: {self._short(lesson)}")
        elif event == "llm_generation":
            usage = payload.get("usage") or {}
            total = usage.get("total_tokens") or usage.get("input_tokens") or usage.get("prompt_tokens")
            suffix = f" tokens={total}" if total else ""
            print(f"      llm: {payload.get('name', payload.get('observation_name', 'generation'))}{suffix}")
        elif event == "tool_call":
            status = "FAIL" if payload.get("failed") else "OK"
            print(f"      tool {status}: {payload.get('name', payload.get('observation_name', 'tool'))}")
        elif event == "stem_agent_finished":
            print(f"Final status: {payload.get('status', 'unknown')}")

    def _print_header(self, payload: dict[str, Any]) -> None:
        if self._printed_header:
            return
        self._printed_header = True
        task = payload.get("task_profile") if isinstance(payload.get("task_profile"), dict) else {}
        title = task.get("title") or self.task_slug or "ad-hoc task"
        slug = task.get("slug") or self.task_slug or "unknown"
        print("Stem Agent run")
        print(f"  run id: {self.run_id or 'unknown'}")
        print(f"  task: {slug} - {title}")
        print(f"  model: {self.model or 'unknown'}")
        print(f"  run directory: {self.run_dir or 'unknown'}")
        print("  flow: baseline -> analyze -> research -> synthesize -> sandbox -> hidden gate -> adopt/rollback -> execute")

    @staticmethod
    def _short(value: Any, limit: int = 120) -> str:
        if value is None:
            return "n/a"
        text = str(value).replace("\n", " ").strip()
        return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."

    @staticmethod
    def _score(value: Any) -> str:
        if value is None:
            return "n/a"
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return str(value)

def print_final_summary(result: Any, run_dir: Path, run_record: dict[str, Any] | None = None) -> None:
    """Print a user-friendly summary of the run results."""
    status = result.evolution.get("status", "unknown")
    hidden_gate = result.evolution.get("hidden_validation") or {}
    before = run_record.get("before_score") if run_record else None
    after = run_record.get("final_score") if run_record else None
    hidden = run_record.get("hidden_score") if run_record else None
    print("\nFinal summary")
    print(f"  Final status: {status}")
    print(f"  Before score: {_display_score(before)}")
    print(f"  After score: {_display_score(after)}")
    print(f"  Hidden score: {_display_score(hidden)}")
    print(f"  Run summary: {(run_record or {}).get('summary_path', run_dir / 'run_summary.md')}")
    print(f"  Trace: {result.trace_path}")
    print(f"  Adopted specialist: {(run_record or {}).get('adopted_specialist_path') or 'none'}")
    if status == "rolled_back":
        reason = hidden_gate.get("reason") or result.evolution.get("error") or "validation failed"
        print(f"  Rollback reason: {HumanProgressLogger._short(reason)}")
        print(f"  Sandbox traceback: {run_dir}/candidate_*/sandbox_result.json or trace.jsonl")


def _display_score(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)
