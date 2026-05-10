from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stem_agent.core.state import TaskSpec
from stem_agent.evaluation.metrics import ratio, safe_equal


@dataclass(frozen=True)
class ComparisonStats:
    correct_fields: int = 0
    total_fields: int = 0
    schema_valid: bool = False
    exact: bool = False


@dataclass(frozen=True)
class FieldStats:
    correct: int = 0
    total: int = 0


def evaluate_outputs(
    spec: TaskSpec,
    outputs: list[dict[str, Any]],
    *,
    split: str = "gold",
    include_mismatch_examples: bool = False,
) -> dict[str, Any]:
    """Evaluate arbitrary JSONL benchmark outputs against the gold split.

    The evaluator deliberately learns the contract from the gold records instead
    of branching on benchmark kind. A candidate earns schema validity when the
    output preserves the record id and contains the same recursive JSON shape as
    gold. Field accuracy is measured over every scalar leaf in the gold record,
    including leaves nested inside lists and dictionaries.
    """

    gold = _load_gold(_gold_path(spec.dataset_dir, split))
    output_by_id = {
        output.get("id"): output
        for output in outputs
        if isinstance(output, dict) and output.get("id") is not None
    }

    total_records = len(gold)
    schema_valid = 0
    exact_records = 0
    correct_fields = 0
    total_fields = 0
    missing_ids: list[Any] = []
    top_level_fields: dict[str, FieldStats] = {}
    mismatch_examples: list[dict[str, Any]] = []

    for record_id, expected in gold.items():
        candidate = output_by_id.get(record_id)
        if candidate is None:
            missing_ids.append(record_id)
            total_fields += _leaf_count(expected)
            _add_top_level_field_stats(top_level_fields, candidate, expected)
            if include_mismatch_examples:
                _add_mismatch_examples(mismatch_examples, record_id, candidate, expected)
            continue

        stats = _compare_json(candidate, expected)
        schema_valid += int(stats.schema_valid)
        exact_records += int(stats.exact)
        correct_fields += stats.correct_fields
        total_fields += stats.total_fields
        _add_top_level_field_stats(top_level_fields, candidate, expected)
        if include_mismatch_examples:
            _add_mismatch_examples(mismatch_examples, record_id, candidate, expected)

    field_accuracy = ratio(correct_fields, total_fields)
    exact_record_accuracy = ratio(exact_records, total_records)
    schema_validity = ratio(schema_valid, total_records)
    field_metrics = _field_metric_summary(top_level_fields)
    return {
        "task_score": round((field_accuracy + exact_record_accuracy) / 2, 4),
        "schema_validity": schema_validity,
        "field_accuracy": field_accuracy,
        "exact_record_accuracy": exact_record_accuracy,
        "field_correct": correct_fields,
        "field_total": total_fields,
        "record_correct": exact_records,
        "record_total": total_records,
        "missing_ids": missing_ids,
        "top_level_field_accuracy": field_metrics["accuracy"],
        "field_mismatch_counts": field_metrics["mismatch_counts"],
        "weakest_fields": field_metrics["weakest_fields"],
        "mismatch_examples": mismatch_examples[:8],
    }


def has_hidden_split(spec: TaskSpec) -> bool:
    return (spec.dataset_dir / "hidden_cases.jsonl").exists() and (
        spec.dataset_dir / "hidden_gold.jsonl"
    ).exists()


def load_cases(dataset_dir: Path, *, split: str = "cases") -> list[dict[str, Any]]:
    path = dataset_dir / ("hidden_cases.jsonl" if split == "hidden" else "cases.jsonl")
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def infer_required_output_keys(spec: TaskSpec, *, split: str = "gold") -> list[str]:
    """Infer top-level required keys from visible gold when available."""

    path = _gold_path(spec.dataset_dir, split)
    if not path.exists():
        return ["id"]
    keys: set[str] = set()
    for record in _load_gold(path).values():
        if isinstance(record, dict):
            keys.update(str(key) for key in record)
    return sorted(keys) or ["id"]


def describe_gold_contract(spec: TaskSpec, *, split: str = "gold") -> str:
    path = _gold_path(spec.dataset_dir, split)
    if not path.exists():
        return "Return JSON-serializable dictionaries that preserve id when present."

    records = list(_load_gold(path).values())
    if not records:
        return "Return JSON-serializable dictionaries that preserve id when present."

    keys = infer_required_output_keys(spec, split=split)
    schema = _schema_signature(records[0])
    return (
        "Return one JSON-serializable dict per input case. Preserve the input id. "
        f"The visible gold split uses top-level keys: {', '.join(keys)}. "
        "Match the recursive JSON structure and scalar values expected by the gold records. "
        f"Example schema signature: {json.dumps(schema, ensure_ascii=False, sort_keys=True)}"
    )


def _gold_path(dataset_dir: Path, split: str) -> Path:
    return dataset_dir / ("hidden_gold.jsonl" if split == "hidden" else "gold.jsonl")


def _load_gold(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {
            item["id"]: item
            for item in (json.loads(line) for line in handle if line.strip())
            if isinstance(item, dict) and "id" in item
        }


def _compare_json(candidate: Any, expected: Any) -> ComparisonStats:
    correct, total = _field_counts(candidate, expected)
    return ComparisonStats(
        correct_fields=correct,
        total_fields=total,
        schema_valid=_same_shape(candidate, expected),
        exact=_json_equal(candidate, expected),
    )


def _field_counts(candidate: Any, expected: Any) -> tuple[int, int]:
    if isinstance(expected, dict):
        correct = 0
        total = 0
        candidate_dict = candidate if isinstance(candidate, dict) else {}
        for key, expected_value in expected.items():
            sub_correct, sub_total = _field_counts(candidate_dict.get(key), expected_value)
            correct += sub_correct
            total += sub_total
        return correct, total

    if isinstance(expected, list):
        total = 0
        correct = 0
        candidate_list = candidate if isinstance(candidate, list) else []
        for index, expected_item in enumerate(expected):
            candidate_item = candidate_list[index] if index < len(candidate_list) else None
            sub_correct, sub_total = _field_counts(candidate_item, expected_item)
            correct += sub_correct
            total += sub_total
        return correct, total

    return int(_json_equal(candidate, expected)), 1


def _add_top_level_field_stats(
    field_stats: dict[str, FieldStats],
    candidate: Any,
    expected: dict[str, Any],
) -> None:
    candidate_dict = candidate if isinstance(candidate, dict) else {}
    for key, expected_value in expected.items():
        current = field_stats.get(str(key), FieldStats())
        field_stats[str(key)] = FieldStats(
            correct=current.correct + int(_json_equal(candidate_dict.get(key), expected_value)),
            total=current.total + 1,
        )


def _field_metric_summary(field_stats: dict[str, FieldStats]) -> dict[str, Any]:
    accuracy = {
        key: ratio(stats.correct, stats.total)
        for key, stats in sorted(field_stats.items())
    }
    mismatch_counts = {
        key: max(stats.total - stats.correct, 0)
        for key, stats in sorted(field_stats.items())
    }
    weakest_fields = sorted(
        (
            {
                "field": key,
                "accuracy": accuracy[key],
                "mismatches": mismatch_counts[key],
                "total": stats.total,
            }
            for key, stats in field_stats.items()
            if mismatch_counts[key] > 0
        ),
        key=lambda item: (item["accuracy"], -item["mismatches"], item["field"]),
    )
    return {
        "accuracy": accuracy,
        "mismatch_counts": mismatch_counts,
        "weakest_fields": weakest_fields[:5],
    }


def _add_mismatch_examples(
    examples: list[dict[str, Any]],
    record_id: Any,
    candidate: Any,
    expected: dict[str, Any],
) -> None:
    if len(examples) >= 8:
        return
    candidate_dict = candidate if isinstance(candidate, dict) else {}
    for key, expected_value in expected.items():
        if len(examples) >= 8:
            return
        candidate_value = candidate_dict.get(key)
        if not _json_equal(candidate_value, expected_value):
            examples.append(
                {
                    "id": record_id,
                    "field": str(key),
                    "candidate": candidate_value,
                    "expected": expected_value,
                }
            )


def _leaf_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_leaf_count(item) for item in value.values())
    if isinstance(value, list):
        return sum(_leaf_count(item) for item in value)
    return 1


def _same_shape(candidate: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(candidate, dict):
            return False
        return all(key in candidate and _same_shape(candidate[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        if not isinstance(candidate, list) or len(candidate) != len(expected):
            return False
        return all(_same_shape(left, right) for left, right in zip(candidate, expected, strict=True))
    return _scalar_type_compatible(candidate, expected)


def _scalar_type_compatible(candidate: Any, expected: Any) -> bool:
    if expected is None:
        return candidate is None
    if isinstance(expected, bool):
        return isinstance(candidate, bool)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(candidate, (int, float)) and not isinstance(candidate, bool)
    if isinstance(expected, str):
        return isinstance(candidate, str)
    return type(candidate) is type(expected)


def _json_equal(candidate: Any, expected: Any) -> bool:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and safe_equal(
            float(candidate),
            float(expected),
        )
    return safe_equal(candidate, expected)


def _schema_signature(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _schema_signature(item) for key, item in value.items()}
    if isinstance(value, list):
        if not value:
            return []
        return [_schema_signature(value[0])]
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "str"
    return type(value).__name__
