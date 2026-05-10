from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

from stem_agent.core.manifest import SpecialistManifest, ToolManifest
from stem_agent.core.state import ToolCandidate
from stem_agent.paths import ADOPTED_SPECIALISTS_DIR


class ToolInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    case: dict[str, Any]


class ToolOutput(BaseModel):
    result: dict[str, Any]


@dataclass
class RuntimeTool:
    name: str
    description: str
    func: Callable[[dict[str, Any]], dict[str, Any]]
    required_output_keys: list[str]
    input_schema: type[BaseModel] = ToolInput
    output_schema: type[BaseModel] = ToolOutput

    def __call__(self, case: dict[str, Any]) -> dict[str, Any]:
        validated_input = self.input_schema.model_validate({"case": case})
        raw_result = self.func(validated_input.case)
        validated_output = self.output_schema.model_validate({"result": raw_result})
        missing = [key for key in self.required_output_keys if key not in validated_output.result]
        if missing:
            raise AssertionError(f"runtime tool output missing required keys: {missing}")
        return validated_output.result

    def schemas(self) -> dict[str, Any]:
        return {
            "input": self.input_schema.model_json_schema(),
            "output": self.output_schema.model_json_schema(),
            "required_output_keys": self.required_output_keys,
        }


def assimilate_candidate_tool(
    *,
    candidate: ToolCandidate,
    candidate_dir: Path,
    run_callable: Callable[[dict[str, Any]], dict[str, Any]],
    trace: Any,
    validation: dict[str, Any] | None = None,
) -> RuntimeTool:
    manifest_path = candidate_dir / "manifest.json"
    manifest = ToolManifest.load(manifest_path)
    manifest.adopted = True
    manifest.validation_status = "assimilated"
    manifest.hidden_validation = validation or manifest.hidden_validation
    manifest.save(manifest_path)

    specialist_manifest_path = candidate_dir / "specialist_manifest.json"
    if specialist_manifest_path.exists():
        specialist_manifest = SpecialistManifest.load(specialist_manifest_path)
        specialist_manifest.adopted = True
        specialist_manifest.validation_status = "assimilated"
        specialist_manifest.hidden_validation = validation or specialist_manifest.hidden_validation
        specialist_manifest.save(specialist_manifest_path)

    tool = RuntimeTool(
        name=candidate.name,
        description=candidate.description,
        func=run_callable,
        required_output_keys=candidate.required_output_keys,
    )
    adopted_dir = persist_adopted_specialist(
        candidate=candidate,
        candidate_dir=candidate_dir,
        validation=validation or {},
        trace=trace,
    )
    trace.event(
        "candidate_assimilated_in_memory",
        tool=tool.name,
        candidate_dir=str(candidate_dir),
        adopted_dir=str(adopted_dir),
        schemas=tool.schemas(),
    )
    return tool


def persist_adopted_specialist(
    *,
    candidate: ToolCandidate,
    candidate_dir: Path,
    validation: dict[str, Any],
    trace: Any,
) -> Path:
    manifest_path = candidate_dir / "specialist_manifest.json"
    manifest = SpecialistManifest.load(manifest_path)
    manifest.adopted = True
    manifest.validation_status = "adopted"
    manifest.hidden_validation = validation or manifest.hidden_validation

    adopted_root = ADOPTED_SPECIALISTS_DIR
    adopted_root.mkdir(parents=True, exist_ok=True)
    specialization_id = candidate.specialization_id or manifest.specialization_id
    adopted_dir = adopted_root / specialization_id
    adopted_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(candidate_dir / "genome.json", adopted_dir / "genome.json")
    if (candidate_dir / "phenotype.json").exists():
        shutil.copyfile(candidate_dir / "phenotype.json", adopted_dir / "phenotype.json")
    if (candidate_dir / "capabilities.json").exists():
        shutil.copyfile(candidate_dir / "capabilities.json", adopted_dir / "capabilities.json")
    if (candidate_dir / "genome_diff.json").exists():
        shutil.copyfile(candidate_dir / "genome_diff.json", adopted_dir / "genome_diff.json")
    shutil.copyfile(candidate_dir / "generated_specialist.py", adopted_dir / "generated_specialist.py")
    manifest.entrypoint = "generated_specialist.py"
    manifest.genome_path = "genome.json"
    manifest.phenotype_path = "phenotype.json" if (adopted_dir / "phenotype.json").exists() else manifest.phenotype_path
    manifest.capability_packages = candidate.capability_packages or manifest.capability_packages
    manifest.genome_diff = candidate.genome_diff or manifest.genome_diff
    manifest.save(adopted_dir / "specialist_manifest.json")
    (adopted_dir / "validation.json").write_text(
        json.dumps(validation or {}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _update_index(adopted_root / "index.json", manifest, adopted_dir)
    trace.event(
        "specialist_adopted",
        specialization_id=specialization_id,
        adopted_dir=str(adopted_dir),
        validation=validation,
    )
    return adopted_dir


def list_adopted_specialists(root: Path = ADOPTED_SPECIALISTS_DIR) -> dict[str, Any]:
    index_path = root / "index.json"
    if not index_path.exists():
        return {"specialists": []}
    return json.loads(index_path.read_text(encoding="utf-8"))


def inspect_adopted_specialist(
    specialization_id: str,
    root: Path = ADOPTED_SPECIALISTS_DIR,
) -> dict[str, Any]:
    specialist_dir = root / specialization_id
    manifest_path = specialist_dir / "specialist_manifest.json"
    genome_path = specialist_dir / "genome.json"
    phenotype_path = specialist_dir / "phenotype.json"
    validation_path = specialist_dir / "validation.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"adopted specialist not found: {specialization_id}")
    payload = {
        "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
        "genome": json.loads(genome_path.read_text(encoding="utf-8")) if genome_path.exists() else None,
        "phenotype": json.loads(phenotype_path.read_text(encoding="utf-8")) if phenotype_path.exists() else None,
        "capabilities": json.loads((specialist_dir / "capabilities.json").read_text(encoding="utf-8"))
        if (specialist_dir / "capabilities.json").exists()
        else None,
        "genome_diff": json.loads((specialist_dir / "genome_diff.json").read_text(encoding="utf-8"))
        if (specialist_dir / "genome_diff.json").exists()
        else None,
        "validation": json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else None,
    }
    return payload


def compatible_adopted_specialists(
    spec_kind: str,
    required_output_keys: list[str],
    root: Path | None = None,
) -> list[dict[str, Any]]:
    if spec_kind == "ad_hoc":
        return []
    root = root or ADOPTED_SPECIALISTS_DIR
    index = list_adopted_specialists(root)
    required = set(required_output_keys)
    matches: list[dict[str, Any]] = []
    for record in index.get("specialists", []):
        if not isinstance(record, dict):
            continue
        specialist_dir = Path(str(record.get("path", "")))
        manifest_path = specialist_dir / "specialist_manifest.json"
        if not manifest_path.exists():
            continue
        manifest = SpecialistManifest.load(manifest_path)
        manifest_keys = set(manifest.required_output_keys or [])
        if manifest.task_kind == spec_kind or (required and required.issubset(manifest_keys)):
            matches.append({**record, "manifest": manifest})
    return matches


def _update_index(index_path: Path, manifest: SpecialistManifest, adopted_dir: Path) -> None:
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index = {"specialists": []}

    record = {
        "specialization_id": manifest.specialization_id,
        "task_slug": manifest.task_slug,
        "task_kind": manifest.task_kind,
        "name": manifest.name,
        "description": manifest.description,
        "path": str(adopted_dir),
        "validation_status": manifest.validation_status,
        "adopted_at": datetime.now(timezone.utc).isoformat(),
        "attempt": manifest.attempt,
        "architecture": manifest.architecture,
        "role": manifest.role,
        "required_output_keys": manifest.required_output_keys or [],
        "capability_kinds": sorted(
            {
                str(item.get("kind", "python"))
                for item in (manifest.capability_packages or manifest.tools or [])
                if isinstance(item, dict)
            }
        ),
        "version": manifest.version,
    }
    specialists = [
        item
        for item in index.get("specialists", [])
        if item.get("specialization_id") != manifest.specialization_id
    ]
    specialists.append(record)
    index["specialists"] = sorted(specialists, key=lambda item: item["specialization_id"])
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
