from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class WriteupJournal:
    """Optional human note appender.

    Runtime traces belong in JSONL/Langfuse. The write-up is a curated human
    document, so automatic appends are disabled unless explicitly requested.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("# Stem Agent Validation Report\n", encoding="utf-8")

    def log(self, title: str, **sections: Any) -> None:
        if os.getenv("STEM_APPEND_WRITEUP_NOTES") != "1":
            return
        timestamp = datetime.now(timezone.utc).isoformat()
        lines = [f"\n## {timestamp} - {title}\n"]
        for key, value in sections.items():
            label = key.replace("_", " ").title()
            lines.append(f"**{label}:**\n")
            if isinstance(value, (dict, list)):
                lines.append("```json\n")
                lines.append(_to_json(value))
                lines.append("\n```\n")
            elif value:
                lines.append(f"{_compact_text(str(value))}\n")
            else:
                lines.append("None\n")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines))


def _to_json(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _compact_text(value: str) -> str:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if not lines:
        return ""
    if lines[0].startswith("Traceback"):
        return lines[-1][:500]
    return " ".join(lines)[:1000]
