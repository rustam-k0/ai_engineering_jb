from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stem_agent.core.state import TaskSpec
from stem_agent.evolution.validate import validate_hidden_improvement


class DummyTrace:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.tool_calls: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = []

    def event(self, name: str, **payload: Any) -> None:
        self.events.append((name, payload))

    def tool_call(self, name: str, input_payload: dict[str, Any], output_payload: dict[str, Any], failed: bool = False) -> None:
        self.tool_calls.append((name, input_payload, output_payload, failed))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _dataset_spec(dataset_dir: Path) -> TaskSpec:
    return TaskSpec(
        slug="research_triage",
        title="Research Triage",
        kind="dataset",
        objective="Classify research notes",
        dataset_dir=dataset_dir,
        expected_capabilities=["classification"],
        success_metrics=["hidden task_score"],
        adoption_gate={"min_absolute_score": 0.8, "min_hidden_cases": 2},
    )


def _deep_research_spec(dataset_dir: Path) -> TaskSpec:
    return TaskSpec(
        slug="deep_research_brief_builder",
        title="Deep Research Brief Builder",
        kind="deep_research",
        objective="Synthesize structured research briefs.",
        dataset_dir=dataset_dir,
        expected_capabilities=["research synthesis"],
        success_metrics=["hidden task_score", "schema validity"],
        adoption_gate={
            "require_strict_improvement": True,
            "min_absolute_score": 0.2,
            "min_schema_validity": 1.0,
            "min_hidden_cases": 2,
            "experimental": True,
        },
    )


def _security_spec(dataset_dir: Path) -> TaskSpec:
    return TaskSpec(
        slug="security_patch_review_agent",
        title="Security Patch Review Agent",
        kind="security_review",
        objective="Review PR snippets against security policy and distinguish true findings from false positives.",
        dataset_dir=dataset_dir,
        expected_capabilities=["security review", "policy grounding"],
        success_metrics=["hidden task_score", "schema validity"],
        adoption_gate={
            "require_strict_improvement": True,
            "min_absolute_score": 0.2,
            "min_schema_validity": 1.0,
            "min_hidden_cases": 2,
            "experimental": True,
        },
    )


def _brief(case_id: str, *, summary: str = "Evidence supports a scoped pilot.") -> dict[str, Any]:
    return {
        "id": case_id,
        "research_question": "Should the team pilot the capability?",
        "key_findings": [
            "Internal evidence is the strongest positive signal.",
            "Source freshness is the main adoption risk.",
        ],
        "source_quality_assessment": {
            "trusted_sources": ["Internal logs are stronger than vendor claims."],
            "limitations": ["Vendor claims lack disclosed methodology."],
        },
        "open_questions": ["We do not know hidden failure rates."],
        "recommended_next_steps": ["Run a two-week shadow pilot."],
        "executive_summary": summary,
    }


def _security_finding(
    case_id: str,
    *,
    finding_type: str = "sql_injection",
    risk_level: str = "high",
    violated_policy: str = "SEC-SQL-01",
    evidence: dict[str, str] | None = None,
    recommended_fix: str = "parameterize_query",
    needs_blocking_review: bool = True,
) -> dict[str, Any]:
    return {
        "id": case_id,
        "finding_type": finding_type,
        "risk_level": risk_level,
        "violated_policy": violated_policy,
        "evidence": evidence or {"primary_cue": "CUE_SQL_TAINT", "secondary_cue": "CUE_NO_BIND"},
        "recommended_fix": recommended_fix,
        "needs_blocking_review": needs_blocking_review,
    }


def test_hidden_validation_adopts_strictly_better_candidate(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "hidden_gold.jsonl",
        [
            {"id": "a", "severity": "high", "owner": "ops"},
            {"id": "b", "severity": "low", "owner": "support"},
        ],
    )
    _write_jsonl(tmp_path / "hidden_cases.jsonl", [{"id": "a"}, {"id": "b"}])

    trace = DummyTrace()
    result = validate_hidden_improvement(
        spec=_dataset_spec(tmp_path),
        baseline_outputs=[{"id": "a", "severity": "low", "owner": "ops"}, {"id": "b", "severity": "low", "owner": "ops"}],
        hidden_cases=[{"id": "a"}, {"id": "b"}],
        candidate_dir=tmp_path,
        candidate_callable=lambda case: {
            "id": case["id"],
            "severity": "high" if case["id"] == "a" else "low",
            "owner": "ops" if case["id"] == "a" else "support",
        },
        trace=trace,  # type: ignore[arg-type]
    )

    assert result.passed is True
    assert result.baseline_score < result.candidate_score
    assert result.candidate_score == 1.0
    assert result.rejection_reasons == []
    assert trace.events[-1][0] == "hidden_validation_gate_completed"


def test_hidden_validation_rejects_non_improving_candidate(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "hidden_gold.jsonl",
        [
            {"id": "a", "severity": "high"},
            {"id": "b", "severity": "low"},
        ],
    )
    _write_jsonl(tmp_path / "hidden_cases.jsonl", [{"id": "a"}, {"id": "b"}])

    result = validate_hidden_improvement(
        spec=_dataset_spec(tmp_path),
        baseline_outputs=[{"id": "a", "severity": "high"}, {"id": "b", "severity": "low"}],
        hidden_cases=[{"id": "a"}, {"id": "b"}],
        candidate_dir=tmp_path,
        candidate_callable=lambda case: {"id": case["id"], "severity": "low"},
        trace=DummyTrace(),  # type: ignore[arg-type]
    )

    assert result.passed is False
    assert "strict_improvement" in result.reason
    assert result.weakest_fields[0]["field"] == "severity"


def test_ad_hoc_contract_requires_requested_artifacts(tmp_path: Path) -> None:
    spec = TaskSpec(
        slug="research_artifact",
        title="Research Artifact",
        kind="ad_hoc",
        objective="Create a structured JSON Markdown report with a chart artifact.",
        dataset_dir=tmp_path,
        expected_capabilities=["reporting"],
        success_metrics=["contract pass"],
    )

    result = validate_hidden_improvement(
        spec=spec,
        baseline_outputs=[],
        hidden_cases=[{"id": "note-1"}],
        candidate_dir=tmp_path,
        candidate_callable=lambda case: {
            "id": case["id"],
            "report_markdown_path": "report.md",
            "structured_json_path": "report.json",
            "artifact_paths": {"chart": "chart.txt"},
            "validation_checks": [{"name": "paths_declared", "passed": True}],
        },
        trace=DummyTrace(),  # type: ignore[arg-type]
    )

    assert result.passed is True
    assert "experimental ad-hoc contract passed" in result.reason


def test_deep_research_gate_accepts_task_level_threshold(tmp_path: Path) -> None:
    gold_rows = [_brief("brief-a"), _brief("brief-b")]
    _write_jsonl(tmp_path / "hidden_gold.jsonl", gold_rows)
    _write_jsonl(tmp_path / "hidden_cases.jsonl", [{"id": "brief-a"}, {"id": "brief-b"}])

    result = validate_hidden_improvement(
        spec=_deep_research_spec(tmp_path),
        baseline_outputs=[{"id": "brief-a"}, {"id": "brief-b"}],
        hidden_cases=[{"id": "brief-a"}, {"id": "brief-b"}],
        candidate_dir=tmp_path,
        candidate_callable=lambda case: _brief(case["id"], summary="Evidence supports a scoped pilot."),
        trace=DummyTrace(),  # type: ignore[arg-type]
        adoption_gate={"min_absolute_score": 0.55},
    )

    assert result.passed is True
    assert result.candidate_score == 1.0
    assert "min_absolute_score" not in result.reason


def test_deep_research_gate_rejects_schema_invalid_brief(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "hidden_gold.jsonl", [_brief("brief-a"), _brief("brief-b")])
    _write_jsonl(tmp_path / "hidden_cases.jsonl", [{"id": "brief-a"}, {"id": "brief-b"}])

    result = validate_hidden_improvement(
        spec=_deep_research_spec(tmp_path),
        baseline_outputs=[{"id": "brief-a"}, {"id": "brief-b"}],
        hidden_cases=[{"id": "brief-a"}, {"id": "brief-b"}],
        candidate_dir=tmp_path,
        candidate_callable=lambda case: {
            "id": case["id"],
            "research_question": "Should the team pilot the capability?",
            "key_findings": [],
            "source_quality_assessment": {},
            "open_questions": [],
            "recommended_next_steps": [],
            "executive_summary": "Evidence supports a scoped pilot.",
        },
        trace=DummyTrace(),  # type: ignore[arg-type]
    )

    assert result.passed is False
    assert any(reason.startswith("schema_validity") for reason in result.rejection_reasons or [])


def test_security_gate_accepts_task_level_threshold_below_runtime_default(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "hidden_gold.jsonl",
        [
            _security_finding("sec-a", evidence={"primary_cue": "CUE_SQL_TAINT", "secondary_cue": "CUE_NO_BIND"}),
            _security_finding(
                "sec-b",
                finding_type="authz_bypass",
                risk_level="high",
                violated_policy="SEC-AUTHZ-01",
                evidence={"primary_cue": "CUE_IDOR", "secondary_cue": "CUE_CROSS_TENANT_OBJECT"},
                recommended_fix="add_owner_check",
                needs_blocking_review=True,
            ),
        ],
    )
    _write_jsonl(tmp_path / "hidden_cases.jsonl", [{"id": "sec-a"}, {"id": "sec-b"}])

    def partially_correct(case: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": case["id"],
            "finding_type": "sql_injection",
            "risk_level": "high",
            "violated_policy": "SEC-SQL-01",
            "evidence": {"primary_cue": "WRONG_CUE", "secondary_cue": "WRONG_CUE_2"},
            "recommended_fix": "wrong_fix",
            "needs_blocking_review": True,
        }

    result = validate_hidden_improvement(
        spec=_security_spec(tmp_path),
        baseline_outputs=[{"id": "sec-a"}, {"id": "sec-b"}],
        hidden_cases=[{"id": "sec-a"}, {"id": "sec-b"}],
        candidate_dir=tmp_path,
        candidate_callable=partially_correct,
        trace=DummyTrace(),  # type: ignore[arg-type]
        adoption_gate={"min_absolute_score": 0.55},
    )

    assert result.passed is True
    assert 0.2 <= result.candidate_score < 0.55
    assert result.candidate_metrics["schema_validity"] == 1.0
    assert "min_absolute_score" not in result.reason


def test_security_gate_rejects_empty_or_useless_baseline_like_output(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "hidden_gold.jsonl",
        [
            _security_finding("sec-a", evidence={"primary_cue": "CUE_SQL_TAINT", "secondary_cue": "CUE_NO_BIND"}),
            _security_finding(
                "sec-b",
                finding_type="authz_bypass",
                risk_level="high",
                violated_policy="SEC-AUTHZ-01",
                evidence={"primary_cue": "CUE_IDOR", "secondary_cue": "CUE_CROSS_TENANT_OBJECT"},
                recommended_fix="add_owner_check",
                needs_blocking_review=True,
            ),
        ],
    )
    _write_jsonl(tmp_path / "hidden_cases.jsonl", [{"id": "sec-a"}, {"id": "sec-b"}])

    result = validate_hidden_improvement(
        spec=_security_spec(tmp_path),
        baseline_outputs=[{"id": "sec-a"}, {"id": "sec-b"}],
        hidden_cases=[{"id": "sec-a"}, {"id": "sec-b"}],
        candidate_dir=tmp_path,
        candidate_callable=lambda case: {
            "id": case["id"],
            "finding_type": "false_positive",
            "risk_level": "none",
            "violated_policy": "none",
            "evidence": {"primary_cue": "", "secondary_cue": ""},
            "recommended_fix": "no_blocking_fix",
            "needs_blocking_review": False,
        },
        trace=DummyTrace(),  # type: ignore[arg-type]
    )

    assert result.passed is False
    assert any(reason.startswith("min_absolute_score") for reason in result.rejection_reasons or [])
