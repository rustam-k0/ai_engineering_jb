from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResult:
    text: str
    model: str
    parsed_json: dict[str, Any] | None = None


class LLMClient:
    """OpenAI SDK adapter with an explicit Responses-to-Chat fallback."""

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4")
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")

    def complete(self, *, system: str, user: str, trace: Any, name: str, json_mode: bool = False) -> LLMResult:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for runtime synthesis")

        client = self._make_client()
        prompt = f"SYSTEM:\n{system}\n\nUSER:\n{user}"
        provider = "responses"
        usage: dict[str, Any] = {}
        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "input": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if json_mode:
                kwargs["text"] = {"format": {"type": "json_object"}}
            response = client.responses.create(**kwargs)
            text = str(getattr(response, "output_text", ""))
            usage = _usage_to_dict(getattr(response, "usage", None))
        except Exception as exc:
            if not _is_missing_responses_scope(exc):
                _trace_provider_error(trace, "openai_responses_failed", exc, name=name, model=self.model)
                raise
            provider = "chat.completions"
            trace.event(
                "openai_responses_fallback",
                observation_name=name,
                model=self.model,
                reason="missing api.responses.write scope",
                error=str(exc),
            )
            kwargs = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**kwargs)
            text = response.choices[0].message.content or ""
            usage = _usage_to_dict(getattr(response, "usage", None))

        trace.generation(
            name,
            prompt,
            text,
            model=self.model,
            provider="openai",
            openai_endpoint=provider,
            usage=usage,
            usage_details=_langfuse_usage_details(usage),
        )
        return LLMResult(text=text, model=self.model)

    def complete_json(self, *, system: str, user: str, trace: Any, name: str) -> LLMResult:
        result = self.complete(system=system, user=user, trace=trace, name=name, json_mode=True)
        result.parsed_json = parse_json_object(result.text)
        return result

    def _make_client(self) -> Any:
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": self.api_key}
        base_url = os.getenv("OPENAI_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()

    def _try_load(s: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(s, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            # Try to fix common invalid escapes like \p or single backslashes in code
            # We look for a backslash NOT followed by one of the valid JSON escape chars
            fixed = re.sub(r"\\(?![\\\"/bfnrtu])", r"\\\\", s)
            try:
                parsed = json.loads(fixed, strict=False)
                if isinstance(parsed, dict):
                    return parsed
            except (json.JSONDecodeError, ValueError):
                pass
        return None

    # Try full text
    result = _try_load(stripped)
    if result is not None:
        return result

    # Try finding the largest {...} block
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        result = _try_load(stripped[start : end + 1])
        if result is not None:
            return result

    # If all failed, throw the original error (or similar)
    try:
        json.loads(stripped, strict=False)
    except Exception:
        raise

    raise ValueError("OpenAI response must be a JSON object")


def _is_missing_responses_scope(exc: Exception) -> bool:
    message = str(exc)
    return "api.responses.write" in message or ("responses" in message.lower() and "scope" in message.lower())


def _trace_provider_error(trace: Any, event: str, exc: Exception, **payload: Any) -> None:
    try:
        trace.event(event, error=str(exc), provider="openai", **payload)
    except Exception:
        pass


def _usage_to_dict(raw_usage: Any) -> dict[str, Any]:
    if raw_usage is None:
        return {}
    if hasattr(raw_usage, "model_dump"):
        return raw_usage.model_dump()
    if isinstance(raw_usage, dict):
        return raw_usage
    data: dict[str, Any] = {}
    for key in ("input_tokens", "output_tokens", "total_tokens", "prompt_tokens", "completion_tokens"):
        value = getattr(raw_usage, key, None)
        if value is not None:
            data[key] = value
    return data


def _langfuse_usage_details(usage: dict[str, Any]) -> dict[str, int]:
    input_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
    output_tokens = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)
    details = {
        "input": input_tokens,
        "output": output_tokens,
        "total": total_tokens,
    }
    return {key: value for key, value in details.items() if value}
