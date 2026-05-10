from __future__ import annotations

from pathlib import Path

from stem_agent.core.manifest import SpecialistManifest, ToolManifest
from stem_agent.tracing import TraceLogger


def rollback_candidate(candidate_dir: Path, reason: str, trace: TraceLogger) -> None:
    marker = candidate_dir / "ROLLED_BACK.txt"
    marker.write_text(reason, encoding="utf-8")
    manifest_path = candidate_dir / "manifest.json"
    if manifest_path.exists():
        manifest = ToolManifest.load(manifest_path)
        manifest.validation_status = "rolled_back"
        manifest.adopted = False
        manifest.save(manifest_path)
    specialist_manifest_path = candidate_dir / "specialist_manifest.json"
    if specialist_manifest_path.exists():
        specialist_manifest = SpecialistManifest.load(specialist_manifest_path)
        specialist_manifest.validation_status = "rolled_back"
        specialist_manifest.adopted = False
        specialist_manifest.save(specialist_manifest_path)
    trace.event("candidate_rolled_back", candidate_dir=str(candidate_dir), reason=reason)
