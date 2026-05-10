from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class TraceContext:
    run_id: str
    run_name: str = "stem-agent-run"
    task_slug: str | None = None
    model: str | None = None
    status: str = "running"

    def metadata(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


class TraceLogger:
    """Durable JSONL trace with optional Langfuse mirroring."""

    def __init__(
        self,
        path: Path,
        *,
        run_name: str = "stem-agent-run",
        run_id: str | None = None,
        task_slug: str | None = None,
        model: str | None = None,
        status: str = "running",
    ) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.context = TraceContext(
            run_id=run_id or os.getenv("STEM_RUN_ID") or uuid.uuid4().hex,
            run_name=run_name,
            task_slug=task_slug,
            model=model,
            status=status,
        )
        self._langfuse = LangfuseMirror(self.context)
        self.listeners: list[Any] = []

    @property
    def run_id(self) -> str:
        return self.context.run_id

    def add_listener(self, listener: Any) -> None:
        self.listeners.append(listener)

    def set_context(
        self,
        *,
        task_slug: str | None = None,
        model: str | None = None,
        status: str | None = None,
    ) -> None:
        if task_slug is not None:
            self.context.task_slug = task_slug
        if model is not None:
            self.context.model = model
        if status is not None:
            self.context.status = status

    def event(self, name: str, **payload: Any) -> None:
        record = self._write_record(name, payload)
        self._mirror_safe(
            name=name,
            as_type="span",
            input_payload=record["payload"],
            output_payload=None,
            metadata={"event": name},
        )
        for listener in self.listeners:
            if hasattr(listener, "log_event"):
                listener.log_event(name, payload)

    def transition(self, from_state: str, to_state: str, **payload: Any) -> None:
        self.event("fsm_state_transition", from_state=from_state, to_state=to_state, **payload)

    def generation(self, name: str, prompt: str, output: str, **payload: Any) -> None:
        record = self._write_record(
            "llm_generation",
            {
                "observation_name": name,
                "prompt": prompt,
                "output": output,
                **payload,
            },
        )
        self._mirror_safe(
            name=name,
            as_type="generation",
            input_payload={"prompt": prompt, **payload, **self.context.metadata()},
            output_payload={"text": output},
            metadata={"event": "llm_generation", **record["metadata"]},
        )
        for listener in self.listeners:
            if hasattr(listener, "log_event"):
                listener.log_event("llm_generation", {"name": name, **payload})

    def tool_call(self, name: str, tool_input: Any, tool_output: Any, **payload: Any) -> None:
        record = self._write_record(
            "tool_call",
            {
                "observation_name": name,
                "tool_input": tool_input,
                "tool_output": tool_output,
                **payload,
            },
        )
        self._mirror_safe(
            name=name,
            as_type="tool",
            input_payload=tool_input,
            output_payload=tool_output,
            metadata={**payload, **record["metadata"], "event": "tool_call"},
        )
        for listener in self.listeners:
            if hasattr(listener, "log_event"):
                listener.log_event("tool_call", {"name": name, "input": tool_input, "output": tool_output, **payload})

    def flush(self) -> None:
        self._langfuse.flush()

    def _write_record(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.context.run_id,
            "event": name,
            "metadata": self.context.metadata(),
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def _mirror_safe(
        self,
        *,
        name: str,
        as_type: str,
        input_payload: Any,
        output_payload: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        error = self._langfuse.mirror(
            name=name,
            as_type=as_type,
            input_payload=input_payload,
            output_payload=output_payload,
            metadata=metadata,
        )
        if error is not None:
            self._write_record("langfuse_mirror_failed", {"error": error})


class LangfuseMirror:
    def __init__(self, context: TraceContext) -> None:
        self.context = context
        self.client = self._load_langfuse()
        self.failed = False

    def mirror(
        self,
        *,
        name: str,
        as_type: str,
        input_payload: Any,
        output_payload: Any,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        if self.client is None:
            return None
        merged_metadata = {
            **self.context.metadata(),
            **(metadata or {}),
        }
        try:
            starter = getattr(self.client, "start_as_current_observation", None)
            if callable(starter):
                with starter(name=name, as_type=as_type) as observation:
                    updater = getattr(observation, "update", None)
                    if callable(updater):
                        updater(
                            output=output_payload,
                            **self._observation_update_kwargs(as_type, input_payload, merged_metadata),
                        )
                return None

            creator = getattr(self.client, "create_event", None)
            if callable(creator):
                creator(name=name, input=input_payload, output=output_payload, metadata=merged_metadata)
        except Exception as exc:
            self.failed = True
            return str(exc)
        return None

    def flush(self) -> None:
        if self.client is None:
            return
        for method_name in ("flush", "shutdown"):
            method = getattr(self.client, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass

    @staticmethod
    def _load_langfuse() -> Any | None:
        if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
            return None
        try:
            from langfuse import get_client

            return get_client()
        except Exception:
            try:
                from langfuse import Langfuse

                return Langfuse()
            except Exception:
                return None

    @staticmethod
    def _observation_update_kwargs(
        as_type: str,
        input_payload: Any,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"input": input_payload, "metadata": metadata}
        if as_type != "generation" or not isinstance(input_payload, dict):
            return kwargs

        for key in ("model", "usage_details"):
            value = input_payload.get(key) or metadata.get(key)
            if value:
                kwargs[key] = value
        return kwargs
