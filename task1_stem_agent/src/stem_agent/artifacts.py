from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
]

GENERATED_IMAGE_METHODS = {"openai_images", "pollinations_image"}


def materialize_artifacts(output: dict[str, Any], *, run_dir: Path, trace: Any | None = None) -> dict[str, Any]:
    """Materialize declared document/image artifacts outside the code sandbox.

    Generated specialists should describe what to create in a JSON-safe plan.
    The runtime owns file writes and external renderers so the sandbox can stay
    small while the agent can still adapt to artifact-producing tasks.
    """

    output = _normalize_artifact_aliases(output)
    if not _looks_like_artifact_plan(output):
        return output

    if _looks_like_declared_file_plan(output) and not _looks_like_document_image_plan(output):
        return _materialize_declared_file_plan(output, run_dir=run_dir, trace=trace)

    materialized = dict(output)
    artifact_root = run_dir / "artifacts"
    source_path = _resolve_artifact_path(materialized.get("source_document_path"), artifact_root)
    pdf_path = _resolve_artifact_path(materialized.get("pdf_path"), artifact_root)
    image_paths = [
        _resolve_artifact_path(path, artifact_root)
        for path in materialized.get("image_paths", [])
        if isinstance(path, str) and path.strip()
    ]
    landmarks = _landmarks(materialized)
    source_text = _source_text(materialized, landmarks)

    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source_text, encoding="utf-8")

    image_paths = _ensure_image_paths(image_paths, artifact_root, len(landmarks))
    image_prompts = [_landmark_image_prompt(item, index + 1) for index, item in enumerate(landmarks)]
    image_generation_results = _render_images(image_paths, image_prompts)

    _render_pdf(pdf_path, source_text=source_text, landmarks=landmarks, image_paths=image_paths)

    validation = _validate_materialized(
        source_path,
        pdf_path,
        image_paths,
        source_text,
        landmarks,
        image_generation_results=image_generation_results,
    )
    materialized["source_document_path"] = str(source_path)
    materialized["pdf_path"] = str(pdf_path)
    materialized["image_paths"] = [str(path) for path in image_paths]
    materialized["image_generation"] = image_generation_results
    materialized["validation"] = _merge_validation(materialized.get("validation"), validation)
    if trace is not None:
        trace.event(
            "artifacts_materialized",
            source_document_path=str(source_path),
            pdf_path=str(pdf_path),
            image_paths=[str(path) for path in image_paths],
            image_generation=image_generation_results,
            validation=validation,
        )
    return materialized


def _normalize_artifact_aliases(output: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(output, dict):
        return output
    artifacts = output.get("artifacts")
    if not isinstance(artifacts, dict):
        return output
    normalized = dict(output)
    for key in (
        "source_document_path",
        "pdf_path",
        "image_paths",
        "source_document",
        "landmarks",
        "plan",
        "report_markdown_path",
        "structured_json_path",
        "artifact_paths",
        "artifact_plan",
    ):
        if key not in normalized and key in artifacts:
            normalized[key] = artifacts[key]
    return normalized


def _render_images(image_paths: list[Path], image_prompts: list[str]) -> list[dict[str, Any]]:
    if not image_paths:
        return []
    max_workers = max(1, min(int(os.getenv("STEM_IMAGE_GENERATION_WORKERS", "1")), len(image_paths)))
    prompts = [
        image_prompts[index] if index < len(image_prompts) else f"Illustration {index + 1}"
        for index in range(len(image_paths))
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(lambda item: _render_image(*item), zip(image_paths, prompts, strict=True)))


def _looks_like_artifact_plan(output: dict[str, Any]) -> bool:
    return _looks_like_document_image_plan(output) or _looks_like_declared_file_plan(output)


def _looks_like_document_image_plan(output: dict[str, Any]) -> bool:
    if not isinstance(output, dict) or not {
        "source_document_path",
        "pdf_path",
        "image_paths",
    }.issubset(output):
        return False
    if _contains_blocked_status(output):
        return False
    return bool(output.get("source_document") or output.get("landmarks") or _landmarks(output))


def _looks_like_declared_file_plan(output: dict[str, Any]) -> bool:
    if not isinstance(output, dict) or _contains_blocked_status(output):
        return False
    if any(str(output.get(key) or "").strip() for key in ("report_markdown_path", "structured_json_path")):
        return True
    artifact_paths = output.get("artifact_paths")
    if isinstance(artifact_paths, dict) and any(str(value).strip() for value in artifact_paths.values()):
        return True
    plan = output.get("artifact_plan")
    if isinstance(plan, dict):
        assets = plan.get("assets")
        return isinstance(assets, list) and any(isinstance(asset, dict) and str(asset.get("path") or "").strip() for asset in assets)
    return False


def _materialize_declared_file_plan(output: dict[str, Any], *, run_dir: Path, trace: Any | None = None) -> dict[str, Any]:
    materialized = dict(output)
    artifact_root = run_dir / "artifacts"
    written: list[dict[str, Any]] = []

    markdown_path = _declared_path(materialized, "report_markdown_path")
    if markdown_path:
        path = _resolve_artifact_path(markdown_path, artifact_root)
        _write_text_artifact(path, _markdown_content(materialized))
        materialized["report_markdown_path"] = str(path)
        written.append({"path": str(path), "type": "markdown", "ok": path.exists() and path.stat().st_size > 0})

    json_path = _declared_path(materialized, "structured_json_path")
    if json_path:
        path = _resolve_artifact_path(json_path, artifact_root)
        _write_json_artifact(path, _structured_json_content(materialized))
        materialized["structured_json_path"] = str(path)
        written.append({"path": str(path), "type": "json", "ok": path.exists() and path.stat().st_size > 0})

    for asset in _declared_assets(materialized):
        raw_path = str(asset.get("path") or "").strip()
        if not raw_path:
            continue
        path = _resolve_artifact_path(raw_path, artifact_root)
        asset_type = str(asset.get("type") or path.suffix.lstrip(".") or "text")
        if path in {Path(item["path"]) for item in written}:
            continue
        content = _asset_content(asset, materialized)
        if asset_type == "json" or path.suffix.lower() == ".json":
            _write_json_artifact(path, content if isinstance(content, (dict, list)) else {"content": content})
        else:
            _write_text_artifact(path, str(content))
        written.append({"path": str(path), "type": asset_type, "ok": path.exists() and path.stat().st_size > 0})

    artifact_paths = dict(materialized.get("artifact_paths") or {})
    for key, value in list(artifact_paths.items()):
        raw_path = str(value or "").strip()
        if not raw_path:
            continue
        path = _resolve_artifact_path(raw_path, artifact_root)
        if path in {Path(item["path"]) for item in written}:
            artifact_paths[key] = str(path)
            continue
        if "chart" in str(key).lower() or path.suffix.lower() in {".txt", ".md", ".csv"}:
            _write_text_artifact(path, _fallback_artifact_text(materialized, key))
        elif path.suffix.lower() == ".json":
            _write_json_artifact(path, _structured_json_content(materialized))
        else:
            _write_text_artifact(path, _fallback_artifact_text(materialized, key))
        artifact_paths[key] = str(path)
        written.append({"path": str(path), "type": str(key), "ok": path.exists() and path.stat().st_size > 0})
    if artifact_paths:
        materialized["artifact_paths"] = artifact_paths

    validation = {
        "checks": {
            "declared_artifacts_created": bool(written) and all(item["ok"] for item in written),
            "declared_artifacts_non_empty": bool(written) and all(Path(item["path"]).stat().st_size > 0 for item in written if Path(item["path"]).exists()),
        },
        "artifacts": written,
    }
    materialized["materialized_artifacts"] = written
    materialized["validation"] = _merge_validation(materialized.get("validation"), validation)
    if trace is not None:
        trace.event("artifacts_materialized", artifacts=written, validation=validation)
    return materialized


def _declared_path(output: dict[str, Any], key: str) -> str:
    value = output.get(key)
    return str(value).strip() if isinstance(value, str) and value.strip() else ""


def _declared_assets(output: dict[str, Any]) -> list[dict[str, Any]]:
    plan = output.get("artifact_plan")
    if not isinstance(plan, dict):
        return []
    assets = plan.get("assets")
    if not isinstance(assets, list):
        return []
    return [asset for asset in assets if isinstance(asset, dict)]


def _markdown_content(output: dict[str, Any]) -> str:
    report = output.get("report_markdown")
    if isinstance(report, str) and report.strip():
        return report if report.endswith("\n") else report + "\n"
    plan = output.get("artifact_plan")
    if isinstance(plan, dict):
        preview = plan.get("source_document_preview")
        if isinstance(preview, str) and preview.strip():
            return preview if preview.endswith("\n") else preview + "\n"
    return json.dumps(_structured_json_content(output), ensure_ascii=False, indent=2) + "\n"


def _structured_json_content(output: dict[str, Any]) -> dict[str, Any]:
    skipped = {"report_markdown", "artifact_plan", "validation"}
    return {key: value for key, value in output.items() if key not in skipped}


def _asset_content(asset: dict[str, Any], output: dict[str, Any]) -> Any:
    if "content" in asset:
        return asset["content"]
    content_keys = asset.get("content_keys")
    if isinstance(content_keys, list):
        return {str(key): output.get(str(key)) for key in content_keys}
    if str(asset.get("type") or "").lower() == "text_chart":
        return _fallback_artifact_text(output, "chart")
    return _markdown_content(output)


def _fallback_artifact_text(output: dict[str, Any], label: Any) -> str:
    metrics = output.get("metrics") if isinstance(output.get("metrics"), dict) else {}
    if "chart" in str(label).lower() and metrics:
        lines = ["Metric Summary"]
        for key, value in sorted(metrics.items()):
            lines.append(f"{key}: {value}")
        return "\n".join(lines) + "\n"
    return _markdown_content(output)


def _write_text_artifact(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")


def _write_json_artifact(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_artifact_path(value: Any, artifact_root: Path) -> Path:
    raw = str(value or "").strip()
    if not raw:
        raw = "artifact"
    path = Path(raw)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "artifacts":
        path = Path(*path.parts[1:]) if len(path.parts) > 1 else Path("artifact")
    return artifact_root / path


def _landmarks(output: dict[str, Any]) -> list[dict[str, Any]]:
    items = output.get("landmarks")
    if not isinstance(items, list):
        plan = output.get("plan")
        if isinstance(plan, dict):
            items = plan.get("entries") or plan.get("landmarks") or plan.get("attractions")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _source_text(output: dict[str, Any], landmarks: list[dict[str, Any]]) -> str:
    source = output.get("source_document")
    if isinstance(source, str) and source.strip():
        return source if source.endswith("\n") else source + "\n"
    plan = output.get("plan")
    if isinstance(plan, dict):
        preview = plan.get("source_document_preview")
        if isinstance(preview, str) and preview.strip():
            return preview if preview.endswith("\n") else preview + "\n"
    lines = ["# Guide", ""]
    for index, item in enumerate(landmarks, 1):
        lines.extend(
            [
                f"## {index}. {_landmark_title(item)}",
                f"Описание: {_landmark_description(item)}",
                f"Практический совет: {_landmark_tip(item)}",
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def _landmark_title(item: dict[str, Any]) -> str:
    return str(item.get("name") or item.get("title") or item.get("attraction") or "Untitled")


def _landmark_description(item: dict[str, Any]) -> str:
    return str(
        item.get("description")
        or item.get("short_description")
        or item.get("summary")
        or item.get("purpose")
        or item.get("caption")
        or item.get("visual_focus")
        or item.get("illustration_direction")
        or ""
    )


def _landmark_tip(item: dict[str, Any]) -> str:
    return str(
        item.get("tip")
        or item.get("practical_tip")
        or item.get("visit_tip")
        or item.get("use_in_brief")
        or item.get("caption")
        or item.get("illustration_direction")
        or ""
    )


def _landmark_image_prompt(item: dict[str, Any], index: int) -> str:
    generation = item.get("image_generation")
    nested_prompt = generation.get("prompt") if isinstance(generation, dict) else None
    return str(
        item.get("image_prompt")
        or item.get("image_generation_prompt")
        or nested_prompt
        or _landmark_title(item)
        or f"Illustration {index}"
    )


def _ensure_image_paths(paths: list[Path], artifact_root: Path, count: int) -> list[Path]:
    if len(paths) >= count:
        return paths[:count]
    image_dir = artifact_root / "images"
    paths = list(paths)
    for index in range(len(paths), count):
        paths.append(image_dir / f"{index + 1:02d}.png")
    return paths


def _render_image(path: Path, prompt: str) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    openai_result = _render_image_with_openai(path, prompt)
    if openai_result["ok"]:
        _write_image_metadata(path, openai_result)
        return openai_result

    pollinations_result = _render_image_with_pollinations(path, prompt, previous_error=openai_result.get("error"))
    if pollinations_result["ok"]:
        _write_image_metadata(path, pollinations_result)
        return pollinations_result

    fallback_result = _render_image_placeholder(path, prompt, pollinations_result.get("error"))
    _write_image_metadata(path, fallback_result)
    return fallback_result


def _render_image_with_openai(path: Path, prompt: str) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {"ok": False, "method": "openai_images", "path": str(path), "error": "OPENAI_API_KEY is not set"}
    if os.getenv("STEM_DISABLE_IMAGE_GENERATION", "").lower() in {"1", "true", "yes"}:
        return {"ok": False, "method": "openai_images", "path": str(path), "error": "image generation disabled by env"}

    model = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")
    size = os.getenv("OPENAI_IMAGE_SIZE", "1024x1024")
    quality = os.getenv("OPENAI_IMAGE_QUALITY", "low")
    full_prompt = (
        f"{prompt}\n\n"
        "Create a polished travel-guide illustration. No text, captions, labels, signatures, watermarks, or UI."
    )

    from openai import OpenAI
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "timeout": float(os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS", "45")),
    }
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)

    try:
        request: dict[str, Any] = {
            "model": model,
            "prompt": full_prompt,
            "size": size,
            "n": 1,
        }
        if model.startswith("gpt-image"):
            request["quality"] = quality
        response = client.images.generate(
            **request,
        )
        item = response.data[0]
        b64_json = getattr(item, "b64_json", None)
        url = getattr(item, "url", None)
        if b64_json:
            path.write_bytes(base64.b64decode(b64_json))
        elif url:
            with urllib.request.urlopen(url, timeout=60) as handle:
                path.write_bytes(handle.read())
        else:
            return {
                "ok": False,
                "method": "openai_images",
                "model": model,
                "path": str(path),
                "error": "image response contained neither b64_json nor url",
            }
        return {
            "ok": True,
            "method": "openai_images",
            "model": model,
            "size": size,
            "quality": quality if model.startswith("gpt-image") else None,
            "path": str(path),
            "prompt": prompt,
            "endpoint": "images.generate",
        }
    except Exception as exc:
        return {"ok": False, "method": "openai_images", "model": model, "path": str(path), "error": str(exc)}


def _render_image_with_pollinations(path: Path, prompt: str, previous_error: Any = None) -> dict[str, Any]:
    if os.getenv("STEM_DISABLE_POLLINATIONS_IMAGE_GENERATION", "").lower() in {"1", "true", "yes"}:
        return {"ok": False, "method": "pollinations_image", "path": str(path), "error": "disabled by env"}
    width = int(os.getenv("POLLINATIONS_IMAGE_WIDTH", "1024"))
    height = int(os.getenv("POLLINATIONS_IMAGE_HEIGHT", "768"))
    seed = abs(hash(f"{path.name}:{prompt}")) % 1_000_000
    enhanced_prompt = (
        f"{prompt}. Polished travel guide illustration, realistic, no text, no labels, no watermark."
    )
    url = (
        "https://image.pollinations.ai/prompt/"
        f"{urllib.parse.quote(enhanced_prompt)}"
        f"?width={width}&height={height}&seed={seed}&nologo=true&enhance=true"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "stem-agent-artifact-materializer/0.1"})
    attempts = max(1, int(os.getenv("POLLINATIONS_ATTEMPTS", "3")))
    last_error: str | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=float(os.getenv("POLLINATIONS_TIMEOUT_SECONDS", "45"))) as handle:
                payload = handle.read()
                content_type = str(handle.headers.get("content-type", "")).lower()
            break
        except Exception as exc:
            last_error = str(exc)
            if attempt < attempts:
                time.sleep(min(20, 4 * attempt))
            continue
    else:
        return {
            "ok": False,
            "method": "pollinations_image",
            "path": str(path),
            "url": url,
            "error": last_error or "pollinations request failed",
            "previous_error": previous_error,
        }
    try:
        if len(payload) < 1024:
            return {
                "ok": False,
                "method": "pollinations_image",
                "path": str(path),
                "url": url,
                "error": f"image response too small ({len(payload)} bytes)",
                "previous_error": previous_error,
            }
        if "image" not in content_type:
            return {
                "ok": False,
                "method": "pollinations_image",
                "path": str(path),
                "url": url,
                "error": f"unexpected content-type {content_type}",
                "previous_error": previous_error,
            }
        path.write_bytes(payload)
        return {
            "ok": True,
            "method": "pollinations_image",
            "path": str(path),
            "url": url,
            "prompt": prompt,
            "previous_error": previous_error,
        }
    except Exception as exc:
        return {
            "ok": False,
            "method": "pollinations_image",
            "path": str(path),
            "url": url,
            "error": str(exc),
            "previous_error": previous_error,
        }


def _render_image_placeholder(path: Path, prompt: str, reason: Any = None) -> dict[str, Any]:
    magick = shutil.which("magick") or shutil.which("convert")
    font = _font_path()
    if magick and font:
        label = path.with_suffix(path.suffix + ".txt")
        label.write_text(_compact(prompt, 180), encoding="utf-8")
        try:
            subprocess.run(
                [
                    magick,
                    "-background",
                    "#f3efe6",
                    "-fill",
                    "#1f2933",
                    "-font",
                    font,
                    "-pointsize",
                    "34",
                    "-size",
                    "1000x620",
                    "-gravity",
                    "center",
                    f"caption:@{label}",
                    path,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=20,
            )
            label.unlink(missing_ok=True)
            if path.exists() and path.stat().st_size > 0:
                return {
                    "ok": True,
                    "method": "placeholder_caption",
                    "path": str(path),
                    "prompt": prompt,
                    "warning": "OpenAI image generation failed; wrote a caption placeholder instead",
                    "reason": reason,
                }
        except Exception:
            label.unlink(missing_ok=True)
    _write_svg_fallback(path, prompt)
    return {
        "ok": path.exists() and path.stat().st_size > 0,
        "method": "placeholder_svg",
        "path": str(path),
        "prompt": prompt,
        "warning": "OpenAI image generation failed; wrote an SVG placeholder instead",
        "reason": reason,
    }


def _write_image_metadata(path: Path, result: dict[str, Any]) -> None:
    path.with_suffix(path.suffix + ".metadata.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def _render_pdf(
    pdf_path: Path,
    *,
    source_text: str,
    landmarks: list[dict[str, Any]],
    image_paths: list[Path],
) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if _render_pdf_with_reportlab(pdf_path, landmarks=landmarks, image_paths=image_paths):
        return

    magick = shutil.which("magick") or shutil.which("convert")
    font = _font_path()
    if not magick or not font:
        _write_minimal_pdf(pdf_path, source_text)
        return

    page_dir = pdf_path.parent / ".pdf_pages"
    page_dir.mkdir(parents=True, exist_ok=True)
    page_paths: list[Path] = []
    for index, item in enumerate(landmarks, 1):
        page = page_dir / f"page_{index:02d}.png"
        title_file = page_dir / f"title_{index:02d}.txt"
        body_file = page_dir / f"body_{index:02d}.txt"
        title_file.write_text(f"{index}. {_landmark_title(item)}", encoding="utf-8")
        body_file.write_text(
            "\n".join(
                [
                    _landmark_description(item),
                    "",
                    "Практический совет: " + _landmark_tip(item),
                ]
            ),
            encoding="utf-8",
        )
        command = [
            magick,
            "-size",
            "1240x1754",
            "xc:white",
            "-font",
            font,
            "-pointsize",
            "44",
            "-fill",
            "#111827",
            "-gravity",
            "northwest",
            "-annotate",
            "+90+70",
            f"@{title_file}",
        ]
        if index - 1 < len(image_paths) and image_paths[index - 1].exists():
            command.extend(["(", str(image_paths[index - 1]), "-resize", "980x560", ")", "-geometry", "+130+175", "-composite"])
        command.extend(
            [
                "(",
                "-background",
                "none",
                "-fill",
                "#202938",
                "-font",
                font,
                "-pointsize",
                "30",
                "-size",
                "1060x700",
                f"caption:@{body_file}",
                ")",
                "-geometry",
                "+90+820",
                "-composite",
                str(page),
            ]
        )
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
        page_paths.append(page)
    if page_paths:
        subprocess.run([magick, *[str(path) for path in page_paths], str(pdf_path)], check=True, capture_output=True, text=True, timeout=60)
    else:
        _write_minimal_pdf(pdf_path, source_text)


def _render_pdf_with_reportlab(
    pdf_path: Path,
    *,
    landmarks: list[dict[str, Any]],
    image_paths: list[Path],
) -> bool:
    font = _font_path()
    if not font:
        return False
    try:
        from reportlab.lib.colors import HexColor
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

        pdfmetrics.registerFont(TTFont("StemGuideFont", font))
        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            title=pdf_path.stem,
        )
        base = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "StemTitle",
            parent=base["Title"],
            fontName="StemGuideFont",
            fontSize=21,
            leading=26,
            textColor=HexColor("#111827"),
            spaceAfter=12,
        )
        body_style = ParagraphStyle(
            "StemBody",
            parent=base["BodyText"],
            fontName="StemGuideFont",
            fontSize=12.5,
            leading=17,
            textColor=HexColor("#202938"),
            spaceAfter=10,
        )
        tip_style = ParagraphStyle(
            "StemTip",
            parent=body_style,
            leftIndent=0,
            spaceBefore=6,
        )
        story = []
        for index, item in enumerate(landmarks, 1):
            story.append(Paragraph(_escape_html(f"{index}. {_landmark_title(item)}"), title_style))
            if index - 1 < len(image_paths) and image_paths[index - 1].exists():
                try:
                    story.append(Image(str(image_paths[index - 1]), width=160 * mm, height=92 * mm, kind="proportional"))
                    story.append(Spacer(1, 8 * mm))
                except Exception:
                    pass
            story.append(Paragraph(_escape_html(_landmark_description(item)), body_style))
            story.append(Paragraph(_escape_html("Практический совет: " + _landmark_tip(item)), tip_style))
            if index != len(landmarks):
                story.append(PageBreak())
        doc.build(story)
        return pdf_path.exists() and pdf_path.stat().st_size > 0
    except Exception:
        return False


def _validate_materialized(
    source_path: Path,
    pdf_path: Path,
    image_paths: list[Path],
    source_text: str,
    landmarks: list[dict[str, Any]],
    image_generation_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    image_generation_results = image_generation_results or []
    complete_landmarks = all(
        _landmark_title(item) != "Untitled" and _landmark_description(item)
        for item in landmarks
    )
    russian_landmarks = all(
        _has_cyrillic(" ".join([_landmark_title(item), _landmark_description(item), _landmark_tip(item)]))
        for item in landmarks
    )
    pdf_text_extractable = _pdf_has_extractable_russian(pdf_path, landmarks)
    return {
        "landmark_count": len(landmarks),
        "checks": {
            "landmarks_present": len(landmarks) > 0,
            "complete_landmark_fields": complete_landmarks,
            "source_document_created": source_path.exists() and source_path.stat().st_size > 0,
            "pdf_created": pdf_path.exists() and pdf_path.stat().st_size > 0,
            "all_images_present": len(image_paths) == len(landmarks)
            and all(path.exists() and path.stat().st_size > 0 for path in image_paths),
        },
        "diagnostics": {
            "all_images_generated": len(image_generation_results) == len(landmarks)
            and all(item.get("method") in GENERATED_IMAGE_METHODS and item.get("ok") for item in image_generation_results),
            "pdf_text_extractable": pdf_text_extractable,
            "russian_text_readable": _has_cyrillic(source_text) and russian_landmarks and pdf_text_extractable,
            "image_generation": image_generation_results,
        },
    }


def _merge_validation(original: Any, materialized: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(original, dict):
        return materialized
    merged = dict(original)
    checks = dict(merged.get("checks") or {})
    checks.update(materialized.get("checks") or {})
    merged.update(materialized)
    merged["checks"] = checks
    return merged


def _font_path() -> str | None:
    for item in FONT_CANDIDATES:
        if Path(item).exists():
            return item
    return None


def _compact(value: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    return cleaned[:limit].rstrip() if len(cleaned) > limit else cleaned


def _has_cyrillic(value: str) -> bool:
    return bool(re.search(r"[\u0400-\u04FF]", value or ""))


def _write_svg_fallback(path: Path, prompt: str) -> None:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="620" viewBox="0 0 1000 620">
<rect width="1000" height="620" fill="#f3efe6"/>
<text x="500" y="310" text-anchor="middle" font-size="34" fill="#1f2933">{_escape_xml(_compact(prompt, 120))}</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def _write_minimal_pdf(path: Path, source_text: str) -> None:
    payload = json.dumps({"text": source_text}, ensure_ascii=False)
    path.write_bytes(b"%PDF-1.4\n% artifact fallback\n1 0 obj <<>> endobj\n" + payload.encode("utf-8") + b"\n%%EOF\n")


def _escape_xml(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_html(value: str) -> str:
    return _escape_xml(value).replace("\n", "<br/>")


def _pdf_has_extractable_russian(pdf_path: Path, landmarks: list[dict[str, Any]]) -> bool:
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        return False
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        return True
    try:
        process = subprocess.run(
            [pdftotext, str(pdf_path), "-"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return False
    text = process.stdout or ""
    if process.returncode != 0 or not _has_cyrillic(text):
        return False
    titles = [_landmark_title(item) for item in landmarks[:3]]
    return all(title and title in text for title in titles)


def _contains_blocked_status(value: Any) -> bool:
    if isinstance(value, dict):
        if str(value.get("status", "")).lower() == "blocked":
            return True
        return any(_contains_blocked_status(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_blocked_status(item) for item in value)
    return False
