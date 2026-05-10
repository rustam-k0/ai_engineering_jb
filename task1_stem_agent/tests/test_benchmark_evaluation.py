from __future__ import annotations

import json
from pathlib import Path

from stem_agent.core.state import TaskSpec
from stem_agent.evaluation.benchmark import (
    describe_gold_contract,
    evaluate_outputs,
    has_hidden_split,
    infer_required_output_keys,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _spec(dataset_dir: Path) -> TaskSpec:
    return TaskSpec(
        slug="support_actions",
        title="Support Actions",
        kind="dataset",
        objective="Extract support actions",
        dataset_dir=dataset_dir,
        expected_capabilities=["structured extraction"],
        success_metrics=["field accuracy", "schema validity"],
    )


def test_evaluate_outputs_scores_recursive_json_contract(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "gold.jsonl",
        [
            {"id": "a", "owner": "ops", "actions": [{"task": "restart", "urgent": True}]},
            {"id": "b", "owner": "sec", "actions": [{"task": "patch", "urgent": False}]},
        ],
    )

    metrics = evaluate_outputs(
        _spec(tmp_path),
        [
            {"id": "a", "owner": "ops", "actions": [{"task": "restart", "urgent": True}]},
            {"id": "b", "owner": "sec", "actions": [{"task": "triage", "urgent": False}]},
        ],
    )

    assert metrics["record_total"] == 2
    assert metrics["record_correct"] == 1
    assert metrics["schema_validity"] == 1.0
    assert metrics["field_accuracy"] == 0.875
    assert metrics["task_score"] == 0.6875
    assert metrics["field_mismatch_counts"]["actions"] == 1
    assert metrics["weakest_fields"][0]["field"] == "actions"


def test_evaluate_outputs_reports_missing_ids_and_examples(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "gold.jsonl",
        [
            {"id": "a", "owner": "ops", "severity": 2},
            {"id": "b", "owner": "sec", "severity": 1},
        ],
    )

    metrics = evaluate_outputs(
        _spec(tmp_path),
        [{"id": "a", "owner": "ops", "severity": "2"}],
        include_mismatch_examples=True,
    )

    assert metrics["missing_ids"] == ["b"]
    assert metrics["schema_validity"] == 0.0
    assert metrics["mismatch_examples"][0] == {
        "id": "a",
        "field": "severity",
        "candidate": "2",
        "expected": 2,
    }
    assert any(example["id"] == "b" for example in metrics["mismatch_examples"])


def test_gold_contract_is_inferred_from_visible_gold(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "gold.jsonl", [{"id": "a", "risk": {"level": "high"}, "actions": []}])

    spec = _spec(tmp_path)

    assert infer_required_output_keys(spec) == ["actions", "id", "risk"]
    contract = describe_gold_contract(spec)
    assert "actions, id, risk" in contract
    assert '"risk": {"level": "str"}' in contract


def test_deep_research_brief_contract_is_evaluated_from_dataset() -> None:
    dataset_dir = PROJECT_ROOT / "datasets" / "deep_research_brief_builder"
    spec = TaskSpec(
        slug="deep_research_brief_builder",
        title="Deep Research Brief Builder",
        kind="deep_research",
        objective="Build structured research briefs from messy requests.",
        dataset_dir=dataset_dir,
        expected_capabilities=["research synthesis"],
        success_metrics=["field accuracy", "schema validity"],
    )

    first_gold = json.loads((dataset_dir / "gold.jsonl").read_text(encoding="utf-8").splitlines()[0])
    metrics = evaluate_outputs(
        spec,
        [
            first_gold,
            {
                "id": "dr_visible_002",
                "research_question": "wrong",
                "key_findings": [],
                "source_quality_assessment": {"trusted_sources": [], "limitations": []},
                "open_questions": [],
                "recommended_next_steps": [],
                "executive_summary": "wrong",
            },
        ],
        include_mismatch_examples=True,
    )

    assert infer_required_output_keys(spec) == [
        "executive_summary",
        "id",
        "key_findings",
        "open_questions",
        "recommended_next_steps",
        "research_question",
        "source_quality_assessment",
    ]
    assert metrics["record_total"] == 6
    assert metrics["record_correct"] == 1
    assert metrics["schema_validity"] == 0.1667
    assert metrics["field_mismatch_counts"]["executive_summary"] == 5
    assert any(example["field"] == "research_question" for example in metrics["mismatch_examples"])


def test_security_patch_review_contract_is_evaluated_from_dataset() -> None:
    dataset_dir = PROJECT_ROOT / "datasets" / "security_patch_review_agent"
    spec = TaskSpec(
        slug="security_patch_review_agent",
        title="Security Patch Review Agent",
        kind="security_review",
        objective="Review PR snippets against security policy.",
        dataset_dir=dataset_dir,
        expected_capabilities=["security review", "policy grounding"],
        success_metrics=["field accuracy", "schema validity", "hidden improvement"],
        adoption_gate={"min_absolute_score": 0.2, "min_schema_validity": 1.0, "min_hidden_cases": 2},
    )

    visible_gold = [
        json.loads(line)
        for line in (dataset_dir / "gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hidden_gold = [
        json.loads(line)
        for line in (dataset_dir / "hidden_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert has_hidden_split(spec) is True
    assert len(visible_gold) == 6
    assert len(hidden_gold) >= 2
    assert infer_required_output_keys(spec) == [
        "evidence",
        "finding_type",
        "id",
        "needs_blocking_review",
        "recommended_fix",
        "risk_level",
        "violated_policy",
    ]

    perfect_metrics = evaluate_outputs(spec, visible_gold)
    assert perfect_metrics["task_score"] == 1.0
    assert perfect_metrics["schema_validity"] == 1.0

    partial_metrics = evaluate_outputs(
        spec,
        [
            {
                **visible_gold[0],
                "risk_level": "none",
                "needs_blocking_review": False,
            },
            {
                "id": "sec_visible_002",
                "finding_type": "xss",
                "risk_level": "medium",
                "violated_policy": "SEC-XSS-02",
                "evidence": {"primary_cue": "CUE_SCANNER_XSS", "secondary_cue": "CUE_NO_RAW_HTML"},
                "recommended_fix": "sanitize_html",
                "needs_blocking_review": True,
            },
        ],
        include_mismatch_examples=True,
    )

    assert partial_metrics["record_total"] == 6
    assert partial_metrics["schema_validity"] == 0.3333
    assert partial_metrics["field_mismatch_counts"]["risk_level"] >= 5
    assert any(example["field"] == "needs_blocking_review" for example in partial_metrics["mismatch_examples"])


def test_obsolete_demo_domains_are_not_present_but_deep_research_is_preserved() -> None:
    obsolete_slugs = [
        "adaptive_incident_commander",
        "policy_security_patch_reviewer",
    ]

    for slug in obsolete_slugs:
        assert not (PROJECT_ROOT / "task_classes" / f"{slug}.json").exists()
        assert not (PROJECT_ROOT / "datasets" / slug).exists()

    assert (PROJECT_ROOT / "task_classes" / "deep_research_brief_builder.json").exists()
    assert (PROJECT_ROOT / "datasets" / "deep_research_brief_builder").exists()
    assert (PROJECT_ROOT / "evidence" / "deep_research_brief_builder_run_summary.md").exists()


def test_security_evidence_records_trace_artifact_and_adoption_checks() -> None:
    evidence_path = PROJECT_ROOT / "evidence" / "security_patch_review_agent_run_summary.md"
    evidence = evidence_path.read_text(encoding="utf-8")
    adopted_index = json.loads((PROJECT_ROOT / "adopted_specialists" / "index.json").read_text(encoding="utf-8"))
    adopted_ids = {item.get("specialization_id") for item in adopted_index.get("specialists", [])}

    assert "policy_context_analysis" in evidence
    assert "hidden_validation_gate_completed" in evidence
    assert "run_summary.md" in evidence
    assert "candidate_rolled_back" in evidence
    assert any(str(item).startswith("security_patch_review_agent_") for item in adopted_ids)
    assert "deep_research_brief_builder_0_46ecc0c4" in adopted_ids
