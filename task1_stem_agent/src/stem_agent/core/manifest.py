from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class AgentGenome:
    architecture: str
    capabilities: list[str]
    tool_plan: list[str]
    memory_policy: str
    execution_policy: str
    verification_policy: str
    stop_rule: str
    rationale: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "AgentGenome":
        data = payload or {}
        return cls(
            architecture=str(data.get("architecture") or "single_function_specialist"),
            capabilities=[str(item) for item in data.get("capabilities", [])],
            tool_plan=[str(item) for item in data.get("tool_plan", [])],
            memory_policy=str(data.get("memory_policy") or "stateless; use only the input case"),
            execution_policy=str(data.get("execution_policy") or "run deterministically in a sandboxed subprocess"),
            verification_policy=str(data.get("verification_policy") or "validate JSON structure and hidden split improvement"),
            stop_rule=str(data.get("stop_rule") or "stop after sandbox pass and hidden score improvement"),
            rationale=str(data.get("rationale") or "A compact specialist is easier to validate and roll back."),
        )

    @classmethod
    def load(cls, path: Path) -> "AgentGenome":
        return cls.from_payload(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


@dataclass
class SpecialistManifest:
    specialization_id: str
    task_slug: str
    task_kind: str
    name: str
    description: str
    entrypoint: str
    genome_path: str
    phenotype_path: str | None
    generated_for: str
    validation_status: str
    adopted: bool = False
    required_output_keys: list[str] | None = None
    output_contract: str | None = None
    attempt: int = 0
    architecture_candidates: list[dict[str, Any]] | None = None
    hidden_validation: dict[str, Any] | None = None
    role: dict[str, Any] | None = None
    architecture: Any | None = None
    execution_graph: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    capability_packages: list[dict[str, Any]] | None = None
    genome_diff: dict[str, Any] | None = None
    memory_policy: dict[str, Any] | None = None
    execution_policy: dict[str, Any] | None = None
    evaluation_policy: dict[str, Any] | None = None
    adoption_gate: dict[str, Any] | None = None
    rollback_plan: dict[str, Any] | None = None
    version: int = 1

    @classmethod
    def load(cls, path: Path) -> "SpecialistManifest":
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("phenotype_path", None)
        return cls(**data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


@dataclass
class ToolManifest:
    task_slug: str
    tool_name: str
    entrypoint: str
    generated_for: str
    validation_status: str
    adopted: bool = False
    required_output_keys: list[str] | None = None
    output_contract: str | None = None
    attempt: int = 0
    hidden_validation: dict | None = None

    @classmethod
    def load(cls, path: Path) -> "ToolManifest":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
