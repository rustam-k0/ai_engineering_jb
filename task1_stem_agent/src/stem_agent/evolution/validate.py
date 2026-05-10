from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from stem_agent.core.manifest import SpecialistManifest, ToolManifest
from stem_agent.core.phenotype import AdoptionGate
from stem_agent.core.state import SandboxResult, TaskSpec
from stem_agent.evaluation.benchmark import evaluate_outputs, has_hidden_split
from stem_agent.tracing import TraceLogger


@dataclass(frozen=True)
class ValidationGateResult:
    passed: bool
    baseline_score: float
    candidate_score: float
    baseline_metrics: dict[str, Any]
    candidate_metrics: dict[str, Any]
    candidate_outputs: list[dict[str, Any]]
    reason: str
    rejection_reasons: list[str] | None = None
    weakest_fields: list[dict[str, Any]] | None = None
    field_mismatch_counts: dict[str, int] | None = None
    visible_mismatch_examples: list[dict[str, Any]] | None = None


def validate_candidate(candidate_dir: Path, sandbox_result: SandboxResult, trace: TraceLogger) -> bool:
    manifest_path = candidate_dir / "manifest.json"
    manifest = ToolManifest.load(manifest_path)
    manifest.validation_status = "sandbox_validated" if sandbox_result.ok else "sandbox_failed"
    manifest.save(manifest_path)
    specialist_manifest_path = candidate_dir / "specialist_manifest.json"
    if specialist_manifest_path.exists():
        specialist_manifest = SpecialistManifest.load(specialist_manifest_path)
        specialist_manifest.validation_status = manifest.validation_status
        specialist_manifest.save(specialist_manifest_path)
    trace.event(
        "candidate_sandbox_validation_completed",
        candidate_dir=str(candidate_dir),
        status=manifest.validation_status,
        attempt=sandbox_result.attempt,
    )
    return sandbox_result.ok


def validate_hidden_improvement(
    *,
    spec: TaskSpec,
    baseline_outputs: list[dict[str, Any]],
    hidden_cases: list[dict[str, Any]],
    candidate_dir: Path,
    candidate_callable: Callable[[dict[str, Any]], dict[str, Any]],
    trace: TraceLogger,
    adoption_gate: AdoptionGate | dict[str, Any] | None = None,
) -> ValidationGateResult:
    candidate_outputs: list[dict[str, Any]] = []
    for case in hidden_cases:
        try:
            output = candidate_callable(case)
            trace.tool_call("hidden_validation_candidate", case, output)
        except Exception as exc:
            output = {"id": case.get("id"), "error": str(exc)}
            trace.tool_call("hidden_validation_candidate", case, output, failed=True)
        candidate_outputs.append(output)

    validation_split = "hidden" if has_hidden_split(spec) else "gold"
    dataset_backed = _has_gold_dataset(spec)
    include_visible_examples = validation_split != "hidden"
    baseline_metrics = evaluate_outputs(spec, baseline_outputs, split=validation_split)
    candidate_metrics = evaluate_outputs(
        spec,
        candidate_outputs,
        split=validation_split,
        include_mismatch_examples=include_visible_examples,
    )
    baseline_score = _primary_score(baseline_metrics)
    candidate_score = _primary_score(candidate_metrics)
    gate_policy = _adoption_gate(spec, adoption_gate)
    rejection_reasons = _gate_rejection_reasons(
        gate_policy=gate_policy,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        candidate_metrics=candidate_metrics,
        hidden_case_count=len(hidden_cases),
        dataset_backed=dataset_backed,
    )
    if not dataset_backed and spec.kind == "ad_hoc":
        rejection_reasons.extend(_ad_hoc_contract_rejections(spec, candidate_outputs))
    passed = not rejection_reasons
    reason = _gate_reason(
        passed,
        baseline_score,
        candidate_score,
        rejection_reasons,
        ad_hoc_without_gold=spec.kind == "ad_hoc" and not dataset_backed,
    )
    gate = ValidationGateResult(
        passed=passed,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        candidate_outputs=candidate_outputs,
        reason=reason,
        rejection_reasons=rejection_reasons,
        weakest_fields=candidate_metrics.get("weakest_fields") or [],
        field_mismatch_counts=candidate_metrics.get("field_mismatch_counts") or {},
        visible_mismatch_examples=candidate_metrics.get("mismatch_examples") if include_visible_examples else [],
    )

    manifest_path = candidate_dir / "manifest.json"
    if manifest_path.exists():
        manifest = ToolManifest.load(manifest_path)
        manifest.validation_status = "hidden_validated" if passed else "hidden_failed"
        manifest.hidden_validation = asdict(gate)
        manifest.save(manifest_path)
    specialist_manifest_path = candidate_dir / "specialist_manifest.json"
    if specialist_manifest_path.exists():
        specialist_manifest = SpecialistManifest.load(specialist_manifest_path)
        specialist_manifest.validation_status = "hidden_validated" if passed else "hidden_failed"
        specialist_manifest.hidden_validation = asdict(gate)
        specialist_manifest.save(specialist_manifest_path)
    trace.event(
        "hidden_validation_gate_completed",
        candidate_dir=str(candidate_dir),
        validation_split=validation_split,
        thresholds=gate_policy.model_dump(mode="json"),
        **asdict(gate),
    )
    return gate


def _primary_score(metrics: dict[str, Any]) -> float:
    value = metrics.get("task_score", metrics.get("score", 0.0))
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _adoption_gate(spec: TaskSpec, value: AdoptionGate | dict[str, Any] | None) -> AdoptionGate:
    if not _has_gold_dataset(spec):
        return AdoptionGate(
            require_strict_improvement=False,
            min_absolute_score=0.0,
            min_schema_validity=0.0,
            min_hidden_cases=0,
            experimental=True,
        )
    if isinstance(value, AdoptionGate):
        return _dataset_backed_gate(spec, value.model_dump(mode="json"))
    if isinstance(value, dict):
        return _dataset_backed_gate(spec, value)
    return _dataset_backed_gate(spec, {})


def _dataset_backed_gate(spec: TaskSpec, value: dict[str, Any]) -> AdoptionGate:
    task_gate = spec.adoption_gate or {}
    merged = {
        "require_strict_improvement": True,
        "min_absolute_score": 0.55,
        "min_schema_validity": 1.0,
        "min_hidden_cases": 2,
        **task_gate,
    }
    merged["require_strict_improvement"] = bool(
        merged.get("require_strict_improvement", True)
        or value.get("require_strict_improvement", False)
    )
    merged["min_absolute_score"] = _merged_numeric_gate(
        task_gate=task_gate,
        model_gate=value,
        key="min_absolute_score",
        default=0.55,
    )
    merged["min_schema_validity"] = _merged_numeric_gate(
        task_gate=task_gate,
        model_gate=value,
        key="min_schema_validity",
        default=1.0,
    )
    merged["min_hidden_cases"] = max(
        int(merged.get("min_hidden_cases", 2) or 0),
        int(value.get("min_hidden_cases", 0) or 0),
    )
    if value.get("require_exact_record_accuracy"):
        merged["require_exact_record_accuracy"] = True
    if value.get("experimental"):
        merged["experimental"] = True
    return AdoptionGate.model_validate(merged)


def _merged_numeric_gate(
    *,
    task_gate: dict[str, Any],
    model_gate: dict[str, Any],
    key: str,
    default: float,
) -> float:
    task_value = _bounded_float(task_gate.get(key), default) if key in task_gate else default
    if key in task_gate:
        return task_value
    return max(task_value, _bounded_float(model_gate.get(key), 0.0))


def _bounded_float(value: Any, default: float) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return default


def _gate_rejection_reasons(
    *,
    gate_policy: AdoptionGate,
    baseline_score: float,
    candidate_score: float,
    candidate_metrics: dict[str, Any],
    hidden_case_count: int,
    dataset_backed: bool,
) -> list[str]:
    reasons: list[str] = []
    if gate_policy.require_strict_improvement and candidate_score <= baseline_score:
        reasons.append(f"strict_improvement: candidate {candidate_score:.4f} <= baseline {baseline_score:.4f}")
    if dataset_backed and candidate_score < gate_policy.min_absolute_score:
        reasons.append(f"min_absolute_score: candidate {candidate_score:.4f} < {gate_policy.min_absolute_score:.4f}")
    schema_validity = _metric_float(candidate_metrics, "schema_validity")
    if schema_validity < gate_policy.min_schema_validity:
        reasons.append(f"schema_validity: candidate {schema_validity:.4f} < {gate_policy.min_schema_validity:.4f}")
    if gate_policy.require_exact_record_accuracy and _metric_float(candidate_metrics, "exact_record_accuracy") < 1.0:
        reasons.append("exact_record_accuracy: candidate did not reach 1.0000")
    if hidden_case_count < gate_policy.min_hidden_cases and not gate_policy.experimental:
        reasons.append(f"hidden_case_count: {hidden_case_count} < required {gate_policy.min_hidden_cases}")
    return reasons


def _ad_hoc_contract_rejections(spec: TaskSpec, outputs: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    objective = spec.objective.lower()
    artifact_requested = any(token in objective for token in ("pdf", "image", "изображ", "иллюстрац", "документ"))
    markdown_requested = "markdown" in objective or "report" in objective or "отчет" in objective or "отчёт" in objective
    json_requested = "json" in objective or "structured" in objective or "структур" in objective
    visual_requested = any(token in objective for token in ("chart", "visual", "artifact", "diagram", "график", "визуал"))
    count_10_requested = "10" in objective or "десять" in objective
    for index, output in enumerate(outputs):
        if _contains_blocked_status(output):
            reasons.append(f"ad_hoc_contract: output {index} reports blocked/incomplete status")
        false_checks = _false_validation_checks(output)
        if false_checks:
            reasons.append(f"ad_hoc_contract: output {index} failed checks {false_checks}")
        if markdown_requested and not str(_artifact_value(output, "report_markdown_path") or _artifact_value(output, "source_document_path") or "").strip():
            reasons.append(f"ad_hoc_contract: output {index} missing report_markdown_path/source_document_path")
        if json_requested and not str(_artifact_value(output, "structured_json_path") or "").strip():
            reasons.append(f"ad_hoc_contract: output {index} missing structured_json_path")
        if visual_requested and not _has_declared_visual_artifact(output):
            reasons.append(f"ad_hoc_contract: output {index} missing visual/chart artifact path")
        if artifact_requested:
            if not str(_artifact_value(output, "source_document_path") or "").strip():
                reasons.append(f"ad_hoc_contract: output {index} missing source_document_path")
            if not str(_artifact_value(output, "pdf_path") or "").strip():
                reasons.append(f"ad_hoc_contract: output {index} missing pdf_path")
            image_paths = _artifact_value(output, "image_paths")
            if not isinstance(image_paths, list) or not image_paths:
                reasons.append(f"ad_hoc_contract: output {index} missing image_paths")
        if count_10_requested:
            landmarks = output.get("landmarks")
            image_paths = _artifact_value(output, "image_paths")
            if isinstance(landmarks, list) and len(landmarks) != 10:
                reasons.append(f"ad_hoc_contract: output {index} has {len(landmarks)} landmarks, expected 10")
            if isinstance(image_paths, list) and len(image_paths) not in (0, 10):
                reasons.append(f"ad_hoc_contract: output {index} has {len(image_paths)} images, expected 10")
    return reasons


def _has_declared_visual_artifact(output: dict[str, Any]) -> bool:
    image_paths = _artifact_value(output, "image_paths")
    if isinstance(image_paths, list) and any(str(path).strip() for path in image_paths):
        return True
    artifact_paths = _artifact_value(output, "artifact_paths")
    if isinstance(artifact_paths, dict):
        if any("chart" in str(key).lower() and str(value).strip() for key, value in artifact_paths.items()):
            return True
        return any(str(value).strip().lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".txt", ".csv")) for value in artifact_paths.values())
    plan = _artifact_value(output, "artifact_plan")
    if isinstance(plan, dict):
        assets = plan.get("assets")
        if isinstance(assets, list):
            return any(
                isinstance(asset, dict)
                and str(asset.get("path") or "").strip()
                and str(asset.get("type") or "").lower() in {"chart", "text_chart", "image", "png", "svg", "csv"}
                for asset in assets
            )
    return False


def _artifact_value(output: dict[str, Any], key: str) -> Any:
    if key in output:
        return output.get(key)
    artifacts = output.get("artifacts")
    if isinstance(artifacts, dict):
        return artifacts.get(key)
    return None


def _contains_blocked_status(value: Any) -> bool:
    if isinstance(value, dict):
        if str(value.get("status", "")).lower() in {"blocked", "failed", "incomplete"}:
            return True
        return any(_contains_blocked_status(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_blocked_status(item) for item in value)
    return False


def _false_validation_checks(output: dict[str, Any]) -> list[str]:
    checks: dict[str, Any] = {}
    for key in ("validation", "validation_report"):
        value = output.get(key)
        if isinstance(value, dict) and isinstance(value.get("checks"), dict):
            checks.update(value["checks"])
    failed = [str(key) for key, value in checks.items() if value is False]
    validation_checks = output.get("validation_checks")
    if isinstance(validation_checks, list):
        for index, item in enumerate(validation_checks):
            if not isinstance(item, dict):
                continue
            passed = item.get("passed")
            if passed is False:
                failed.append(str(item.get("name") or item.get("check") or f"validation_checks[{index}]"))
    return failed


def _has_gold_dataset(spec: TaskSpec) -> bool:
    return (spec.dataset_dir / "gold.jsonl").exists() or (spec.dataset_dir / "hidden_gold.jsonl").exists()


def _metric_float(metrics: dict[str, Any], key: str) -> float:
    try:
        return float(metrics.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _gate_reason(
    passed: bool,
    baseline_score: float,
    candidate_score: float,
    rejection_reasons: list[str],
    *,
    ad_hoc_without_gold: bool = False,
) -> str:
    if passed:
        if ad_hoc_without_gold:
            return (
                "experimental ad-hoc contract passed without gold metrics; "
                f"score fields remain {candidate_score:.4f} because no target answers were supplied"
            )
        return (
            f"hidden task_score improved from {baseline_score:.4f} to {candidate_score:.4f} "
            "and all adoption thresholds passed"
        )
    return "adoption gate rejected candidate: " + "; ".join(rejection_reasons)
