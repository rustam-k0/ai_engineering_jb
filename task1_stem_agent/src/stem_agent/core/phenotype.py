from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from stem_agent.core.state import TaskSpec


PermissionProfile = str

CapabilityKind = Literal[
    "python",
    "llm",
    "web_search",
    "validator",
    "memory",
    "external_tool",
    "unsupported",
]

EvaluatorKind = Literal[
    "exact_json",
    "generic_json",
    "fuzzy_semantic",
    "rubric_llm_judge",
    "artifact_validation",
    "unit_tests",
    "browser_verification",
    "security_checklist",
    "image_prompt_artifact",
    "synthetic_eval",
    "unsupported",
]


class CapabilityManifest(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(default="run", min_length=1)
    kind: CapabilityKind = "python"
    purpose: str = Field(default="Executable capability acquired by the specialist.")
    source: str = "synthesized"
    install: dict[str, Any] = Field(default_factory=lambda: {"method": "none"})
    use: dict[str, Any] = Field(default_factory=lambda: {"entrypoint": "run"})
    permissions: list[PermissionProfile] = Field(default_factory=lambda: ["code_execution"])
    inputs: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    outputs: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    validation: dict[str, Any] = Field(default_factory=dict)
    rollback: dict[str, Any] = Field(default_factory=lambda: {"remove_artifacts": True})

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        cleaned = value.strip().replace("-", "_").replace(" ", "_")
        return cleaned or "run"

    @field_validator("permissions", mode="before")
    @classmethod
    def normalize_permissions(cls, value: Any) -> list[str]:
        return _normalize_permissions(value, default=["code_execution"])


class MemoryPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

    scope: str = "stateless"
    retained_fields: list[str] = Field(default_factory=list)
    persistence: str = "none"
    rationale: str = "No cross-case memory is retained unless the manifest validates it."


class ExecutionPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

    permission_profile: list[PermissionProfile] = Field(default_factory=lambda: ["no_io", "code_execution"])
    timeout_seconds: float = Field(default=4.0, ge=0.1, le=60.0)
    sandbox: dict[str, Any] = Field(default_factory=lambda: {"subprocess": True, "network": False, "file_write": False})

    @model_validator(mode="after")
    def reject_unvalidated_expansion(self) -> "ExecutionPolicy":
        validation_gate = self.sandbox.get("permission_expansion_gate")
        expanded = set(self.permission_profile) - {"no_io", "read_only", "code_execution"}
        if expanded and not validation_gate:
            raise ValueError(
                "permission expansion requires an explicit manifest sandbox.permission_expansion_gate"
            )
        return self

    @field_validator("permission_profile", mode="before")
    @classmethod
    def normalize_permission_profile(cls, value: Any) -> list[str]:
        return _normalize_permissions(value, default=["no_io", "code_execution"])


class EvaluationPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: EvaluatorKind = "generic_json"
    required_output_keys: list[str] = Field(default_factory=lambda: ["id"])
    visible_eval: dict[str, Any] = Field(default_factory=dict)
    hidden_eval: dict[str, Any] = Field(default_factory=dict)
    synthetic_eval: dict[str, Any] = Field(default_factory=dict)
    rubric: list[str] = Field(default_factory=list)

    @field_validator("required_output_keys")
    @classmethod
    def normalize_required_keys(cls, values: list[str]) -> list[str]:
        keys = [str(value) for value in values if str(value)]
        return sorted(set(keys)) or ["id"]


class AdoptionGate(BaseModel):
    model_config = ConfigDict(extra="allow")

    require_strict_improvement: bool = True
    min_absolute_score: float = Field(default=0.55, ge=0.0, le=1.0)
    min_schema_validity: float = Field(default=1.0, ge=0.0, le=1.0)
    min_hidden_cases: int = Field(default=2, ge=0)
    require_exact_record_accuracy: bool = False
    experimental: bool = False


class RollbackPlan(BaseModel):
    model_config = ConfigDict(extra="allow")

    revert_manifest: bool = True
    revert_capabilities: bool = True
    revert_memory: bool = True
    revert_index: bool = True
    notes: str = "Leave the active organism unchanged and mark candidate artifacts rolled back."


class SpecialistPhenotype(BaseModel):
    """Open-ended specialist organism described by a manifest, not an enum.

    The core runtime treats architecture as an arbitrary manifest label plus an
    execution graph. Safety lives in permission/eval gates, not in a whitelist of
    possible identities.
    """

    model_config = ConfigDict(extra="allow")

    organism_name: str = "runtime_specialist"
    architecture: dict[str, Any] = Field(
        default_factory=lambda: {
            "name": "manifest_graph_specialist",
            "topology": "single callable node inside a sandbox",
        }
    )
    capabilities: list[CapabilityManifest] = Field(default_factory=lambda: [CapabilityManifest()])
    prompts: dict[str, Any] = Field(default_factory=dict)
    code: dict[str, Any] = Field(default_factory=lambda: {"entrypoint": "generated_specialist.py", "function": "run"})
    dependencies: list[dict[str, Any]] = Field(default_factory=list)
    memory_policy: MemoryPolicy = Field(default_factory=MemoryPolicy)
    execution_graph: dict[str, Any] = Field(default_factory=dict)
    execution_policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    evaluation_policy: EvaluationPolicy = Field(default_factory=EvaluationPolicy)
    adoption_gate: AdoptionGate = Field(default_factory=AdoptionGate)
    rollback_plan: RollbackPlan = Field(default_factory=RollbackPlan)
    reflection_policy: dict[str, Any] = Field(
        default_factory=lambda: {
            "may_change": [
                "architecture",
                "capabilities",
                "dependencies",
                "evaluator",
                "memory",
                "permission_profile",
                "entire_design",
            ]
        }
    )
    rationale: str = "Selected from task analysis, web research, and validation evidence."
    alternatives_considered: list[dict[str, Any]] = Field(default_factory=list)
    research_influence: list[str] = Field(default_factory=list)
    genome_diff: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def fill_graph_and_capability_aliases(self) -> "SpecialistPhenotype":
        if not self.execution_graph:
            self.execution_graph = default_execution_graph(self.architecture_name)
        if not self.capabilities:
            self.capabilities = [CapabilityManifest()]
        return self

    @property
    def architecture_name(self) -> str:
        if isinstance(self.architecture, dict):
            return str(self.architecture.get("name") or self.architecture.get("topology") or "manifest_graph")
        return str(self.architecture or "manifest_graph")

    @property
    def tools(self) -> list[CapabilityManifest]:
        return self.capabilities

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any] | None,
        *,
        spec: TaskSpec,
        required_output_keys: list[str],
        architecture_candidates: list[dict[str, Any]] | None = None,
    ) -> "SpecialistPhenotype":
        data = dict(payload or {})
        architecture = data.get("architecture") or data.get("selected_architecture")
        if isinstance(architecture, str):
            architecture = {"name": architecture, "topology": architecture}
        if not isinstance(architecture, dict):
            architecture = {
                "name": data.get("architecture_name") or "manifest_graph_specialist",
                "topology": data.get("topology") or "manifest-driven execution graph",
            }

        capabilities = data.get("capabilities") or data.get("tools") or data.get("capability_packages")
        if not isinstance(capabilities, list) or not capabilities:
            capabilities = [
                {
                    "name": "run",
                    "kind": "python",
                    "purpose": "Generated executable capability package.",
                    "source": "synthesized",
                    "use": {"entrypoint": "run"},
                    "permissions": ["code_execution"],
                    "outputs": {"type": "object", "required": required_output_keys},
                }
            ]
        else:
            capabilities = [_normalize_capability_payload(item) for item in capabilities if isinstance(item, dict)]

        evaluation_policy = _policy_payload(data.get("evaluation_policy"))
        if "mode" in evaluation_policy and "kind" not in evaluation_policy:
            evaluation_policy["kind"] = _evaluation_kind_alias(evaluation_policy.pop("mode"))
        evaluation_policy.setdefault("required_output_keys", required_output_keys)
        if spec.kind == "ad_hoc":
            evaluation_policy.setdefault("kind", "synthetic_eval")
            evaluation_policy.setdefault(
                "synthetic_eval",
                {
                    "created_by": "minimal_core",
                    "reason": "No gold split was supplied; the organism must create a visible rubric before adoption.",
                },
            )

        adoption_gate = _policy_payload(data.get("adoption_gate"))
        if spec.kind == "ad_hoc":
            adoption_gate.setdefault("experimental", True)
            adoption_gate.setdefault("min_absolute_score", 0.0)
            adoption_gate.setdefault("min_schema_validity", 0.0)
        else:
            adoption_gate = _normalize_model_authored_gate(adoption_gate, spec.adoption_gate)

        execution_policy = _policy_payload(data.get("execution_policy"))
        if "allow_network" in execution_policy or "allow_file_io" in execution_policy:
            profile = ["code_execution"]
            if execution_policy.get("allow_network"):
                profile.append("network_allowed")
            if execution_policy.get("allow_file_io"):
                profile.append("file_write")
            execution_policy.setdefault("permission_profile", profile)
        execution_policy["permission_profile"] = _normalize_permissions(
            execution_policy.get("permission_profile"),
            default=["no_io", "code_execution"],
        )
        expanded_permissions = set(execution_policy["permission_profile"]) - {"no_io", "read_only", "code_execution"}
        if spec.kind == "ad_hoc" and expanded_permissions:
            sandbox = _policy_payload(execution_policy.get("sandbox"))
            sandbox.setdefault(
                "permission_expansion_gate",
                {
                    "reason": "ad-hoc task requires runtime capabilities beyond pure sandboxed Python",
                    "permissions": sorted(expanded_permissions),
                },
            )
            execution_policy["sandbox"] = sandbox

        normalized = {
            "organism_name": _organism_name(data),
            "architecture": architecture,
            "capabilities": capabilities,
            "prompts": _policy_payload(data.get("prompts")),
            "code": _policy_payload(data.get("code")) or {"entrypoint": "generated_specialist.py", "function": "run"},
            "dependencies": data.get("dependencies") if isinstance(data.get("dependencies"), list) else [],
            "memory_policy": _memory_payload(data.get("memory_policy")),
            "execution_graph": data.get("execution_graph") or default_execution_graph(str(architecture.get("name"))),
            "execution_policy": execution_policy or {},
            "evaluation_policy": evaluation_policy,
            "adoption_gate": adoption_gate,
            "rollback_plan": _policy_payload(data.get("rollback_plan")),
            "reflection_policy": _policy_payload(data.get("reflection_policy")),
            "rationale": str(data.get("rationale") or "Selected from task profile, research, and validation risk."),
            "alternatives_considered": architecture_candidates or data.get("alternatives_considered") or [],
            "research_influence": [str(item) for item in data.get("research_influence", [])],
            "genome_diff": _policy_payload(data.get("genome_diff")),
        }
        return cls.model_validate(normalized)

    def manifest_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def default_execution_graph(architecture: Any) -> dict[str, Any]:
    name = str(architecture or "manifest_graph_specialist")
    return {
        "nodes": [
            {"id": "prepare", "action": "prepare_case"},
            {"id": "invoke_specialist", "action": "tool_call", "capability": "run"},
            {"id": "validate_output", "action": "validate_contract"},
            {"id": "return_output", "action": "return"},
        ],
        "edges": [
            ["prepare", "invoke_specialist"],
            ["invoke_specialist", "validate_output"],
            ["validate_output", "return_output"],
        ],
        "topology": name,
    }


def _normalize_model_authored_gate(
    adoption_gate: dict[str, Any],
    task_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep generated organisms from weakening dataset-backed adoption rules.

    Dataset-backed tasks need meaningful competence, not merely a non-empty
    improvement over the blank baseline. Task JSON may override the default
    threshold, while model-authored phenotype manifests can only strengthen it.
    """

    normalized = {
        "require_strict_improvement": True,
        "min_absolute_score": 0.55,
        "min_schema_validity": 1.0,
        "min_hidden_cases": 2,
        **(task_gate or {}),
    }
    model_authored = dict(adoption_gate)
    normalized["require_strict_improvement"] = bool(
        normalized.get("require_strict_improvement", True)
        or model_authored.get("require_strict_improvement", False)
    )
    normalized["min_hidden_cases"] = max(
        int(normalized.get("min_hidden_cases", 2) or 0),
        int(model_authored.get("min_hidden_cases", 0) or 0),
    )
    normalized["min_absolute_score"] = _merged_numeric_gate(
        task_gate=task_gate or {},
        model_gate=model_authored,
        key="min_absolute_score",
        default=0.55,
    )
    normalized["min_schema_validity"] = _merged_numeric_gate(
        task_gate=task_gate or {},
        model_gate=model_authored,
        key="min_schema_validity",
        default=1.0,
    )
    if model_authored.get("require_exact_record_accuracy"):
        normalized["require_exact_record_accuracy"] = True
    if model_authored.get("experimental"):
        normalized["experimental"] = True
    return normalized


def _merged_numeric_gate(
    *,
    task_gate: dict[str, Any],
    model_gate: dict[str, Any],
    key: str,
    default: float,
) -> float:
    task_value = _float_gate_value(task_gate.get(key), default) if key in task_gate else default
    if key in task_gate:
        return task_value
    return max(task_value, _float_gate_value(model_gate.get(key), 0.0))


def _float_gate_value(value: Any, default: float) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return default


def _policy_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return {"scope": value}
    return {}


def _memory_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        if "kind" in value and "scope" not in value:
            value = {**value, "scope": value["kind"]}
        return value
    if isinstance(value, str):
        return {"scope": value}
    return {}


def _organism_name(data: dict[str, Any]) -> str:
    if data.get("organism_name"):
        return str(data["organism_name"])
    role = data.get("role")
    if isinstance(role, dict) and role.get("name"):
        return str(role["name"])
    if data.get("specialist_name"):
        return str(data["specialist_name"])
    return "runtime_specialist"


def _evaluation_kind_alias(value: Any) -> str:
    raw = str(value or "generic_json").strip().lower()
    aliases = {
        "strict_exact_match": "exact_json",
        "rubric_fuzzy": "fuzzy_semantic",
        "generic_json": "generic_json",
        "unsupported": "unsupported",
    }
    return aliases.get(raw, raw)


def _normalize_capability_payload(value: dict[str, Any]) -> dict[str, Any]:
    data = dict(value)
    if "type" in data and "kind" not in data:
        data["kind"] = data.pop("type")
    if "entrypoint" in data and "use" not in data:
        data["use"] = {"entrypoint": data["entrypoint"]}
    data.setdefault("kind", "python")
    data.setdefault("source", "synthesized")
    if data["kind"] == "python":
        data.setdefault("permissions", ["code_execution"])
    elif data["kind"] == "web_search":
        data.setdefault("permissions", ["network_allowed"])
    elif data["kind"] == "llm":
        data.setdefault("permissions", ["api_calling"])
    else:
        data.setdefault("permissions", [])
    data["permissions"] = _normalize_permissions(data.get("permissions"), default=data["permissions"])
    return data


def _normalize_permissions(value: Any, *, default: list[str]) -> list[str]:
    if value is None:
        values = list(default)
    elif isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = [str(item) for item in value if str(item)]
    else:
        values = list(default)
    aliases = {
        "artifact_write": "file_write",
        "artifact_writing": "file_write",
        "write_artifacts": "file_write",
        "filesystem_write": "file_write",
        "model_inference": "api_calling",
        "llm_call": "api_calling",
        "llm_calls": "api_calling",
        "image_generation": "api_calling",
        "pdf_generation": "file_write",
        "network": "network_allowed",
        "network_io": "network_allowed",
        "code": "code_execution",
        "execute_code": "code_execution",
    }
    normalized: list[str] = []
    for item in values:
        cleaned = item.strip().lower().replace("-", "_").replace(" ", "_")
        cleaned = aliases.get(cleaned, cleaned)
        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)
    return normalized or list(default)
