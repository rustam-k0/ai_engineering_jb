from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from stem_agent.core.manifest import AgentGenome


@dataclass(frozen=True)
class TaskSpec:
    slug: str
    title: str
    kind: str
    objective: str
    dataset_dir: Path
    expected_capabilities: list[str]
    success_metrics: list[str]
    adoption_gate: dict[str, Any] | None = None

    def as_prompt(self) -> str:
        return (
            f"Task class: {self.title}\n"
            f"Objective: {self.objective}\n"
            f"Expected capabilities: {', '.join(self.expected_capabilities)}\n"
            f"Success metrics: {', '.join(self.success_metrics)}"
        )


@dataclass(frozen=True)
class ToolCandidate:
    name: str
    description: str
    code: str
    test_code: str
    required_output_keys: list[str]
    output_contract: str
    attempt: int
    genome: AgentGenome | None = None
    architecture_candidates: list[dict[str, Any]] | None = None
    specialization_id: str | None = None
    phenotype: Any | None = None
    capability_packages: list[dict[str, Any]] | None = None
    genome_diff: dict[str, Any] | None = None


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    traceback: str
    attempt: int


@dataclass
class AgentRunResult:
    task_slug: str
    agent_kind: str
    outputs: list[dict[str, Any]]
    trace_path: Path


@dataclass
class StemAgentRunResult:
    task_slug: str
    baseline_outputs: list[dict[str, Any]]
    final_outputs: list[dict[str, Any]]
    evolution: dict[str, Any]
    trace_path: Path
    run_dir: Path
    run_record: dict[str, Any] | None = None


class StemAgentState(TypedDict, total=False):
    """LangGraph state passed through the finite-state runtime.

    The state intentionally carries opaque dictionaries for analysis and scout
    context. Hard-coded semantic branches would reintroduce GOFAI-style routing.
    """

    spec: TaskSpec
    raw_prompt: str
    cases: list[dict[str, Any]]
    hidden_cases: list[dict[str, Any]]
    baseline_outputs: list[dict[str, Any]]
    baseline_hidden_outputs: list[dict[str, Any]]
    final_outputs: list[dict[str, Any]]
    analysis: dict[str, Any]
    scout_results: list[dict[str, Any]]
    scout_context: str
    proposal: ToolCandidate
    candidate_pool: list[ToolCandidate]
    candidate_evaluations: list[dict[str, Any]]
    sandbox_result: SandboxResult
    candidate_callable: Any
    validation_gate: dict[str, Any]
    phenotype: Any
    tools: dict[str, Any]
    retry_count: int
    max_retries: int
    errors: list[str]
    failure_constraints: list[str]
    evolution: dict[str, Any]
    run_dir: Path
    trace: Any
    journal: Any
    _current_state: str
