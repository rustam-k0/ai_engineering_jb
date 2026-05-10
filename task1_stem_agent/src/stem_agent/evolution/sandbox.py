from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stem_agent.core.state import SandboxResult, ToolCandidate


DEFAULT_TIMEOUT_SECONDS = float(os.getenv("STEM_SANDBOX_TIMEOUT_SECONDS", "4"))
DEFAULT_MEMORY_MB = int(os.getenv("STEM_SANDBOX_MEMORY_MB", "256"))


@dataclass(frozen=True)
class SandboxedToolInvoker:
    """Callable proxy for a generated tool that always executes out-of-process."""

    candidate_dir: Path
    required_output_keys: list[str]
    capability_packages: list[dict[str, Any]] | None = None
    name: str = "sandboxed_candidate"
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    memory_mb: int = DEFAULT_MEMORY_MB

    def __call__(self, case: dict[str, Any]) -> dict[str, Any]:
        outputs = _run_sandbox_subprocess(
            candidate_dir=self.candidate_dir,
            cases=[case],
            required_output_keys=self.required_output_keys,
            mode="run",
            capability_packages=self.capability_packages,
            timeout_seconds=self.timeout_seconds,
            memory_mb=self.memory_mb,
        )
        return outputs[0]


def run_candidate_in_sandbox(
    *,
    candidate: ToolCandidate,
    candidate_dir: Path,
    mock_cases: list[dict[str, Any]],
    trace: Any,
) -> tuple[SandboxResult, SandboxedToolInvoker | None]:
    """Validate generated code in a locked-down subprocess before adoption."""

    cases = mock_cases or [{"id": "mock"}]
    try:
        outputs = _run_sandbox_subprocess(
            candidate_dir=candidate_dir,
            cases=cases,
            required_output_keys=candidate.required_output_keys,
            mode="validate",
            capability_packages=candidate.capability_packages,
            test_code=candidate.test_code,
            timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
            memory_mb=DEFAULT_MEMORY_MB,
        )
        sandbox_result = SandboxResult(
            ok=True,
            stdout=json.dumps({"outputs": outputs}, ensure_ascii=False),
            stderr="",
            traceback="",
            attempt=candidate.attempt,
        )
        trace.tool_call(
            "subprocess_sandbox",
            {
                "candidate_dir": str(candidate_dir),
                "attempt": candidate.attempt,
                "timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
                "memory_mb": DEFAULT_MEMORY_MB,
                "mode": "validate",
            },
            {"ok": True, "validated_cases": len(cases)},
        )
        return (
            sandbox_result,
            SandboxedToolInvoker(
                candidate_dir,
                candidate.required_output_keys,
                candidate.capability_packages,
                candidate.name,
            ),
        )
    except Exception as exc:
        error = str(exc)
        sandbox_result = SandboxResult(
            ok=False,
            stdout="",
            stderr="",
            traceback=error,
            attempt=candidate.attempt,
        )
        (candidate_dir / "SANDBOX_TRACEBACK.txt").write_text(error, encoding="utf-8")
        trace.tool_call(
            "subprocess_sandbox",
            {
                "candidate_dir": str(candidate_dir),
                "attempt": candidate.attempt,
                "timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
                "memory_mb": DEFAULT_MEMORY_MB,
                "mode": "validate",
            },
            {"ok": False, "traceback": error},
            failed=True,
        )
        return sandbox_result, None


def _run_sandbox_subprocess(
    *,
    candidate_dir: Path,
    cases: list[dict[str, Any]],
    required_output_keys: list[str],
    mode: str,
    timeout_seconds: float,
    memory_mb: int,
    capability_packages: list[dict[str, Any]] | None = None,
    test_code: str = "",
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="stem-agent-sandbox-") as raw_workdir:
        workdir = Path(raw_workdir)
        source = (
            candidate_dir / "generated_specialist.py"
            if (candidate_dir / "generated_specialist.py").exists()
            else candidate_dir / "generated_tool.py"
        )
        shutil.copyfile(source, workdir / "generated_tool.py")
        (workdir / "sandbox_runner.py").write_text(_SANDBOX_RUNNER, encoding="utf-8")
        (workdir / "sandbox_request.json").write_text(
            json.dumps(
                {
                    "cases": cases,
                    "required_output_keys": required_output_keys,
                    "mode": mode,
                    "timeout_seconds": timeout_seconds,
                    "memory_mb": memory_mb,
                    "allow_network": any(
                        str(p.get("kind")) in ("network", "web_search")
                        or str(p.get("name")) in ("network", "web_search")
                        for p in (capability_packages or [])
                        if isinstance(p, dict)
                    ),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        if mode == "validate":
            (workdir / "sandbox_test_entry.py").write_text(
                _test_entry_source(test_code, cases),
                encoding="utf-8",
            )

        env = {
            "PATH": os.getenv("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        compile_process = subprocess.run(
            [sys.executable, "-m", "py_compile", "generated_tool.py"],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if compile_process.returncode != 0:
            message = "preflight py_compile failed for generated_tool.py"
            if compile_process.stdout:
                message = f"{message}\nSTDOUT:\n{compile_process.stdout}".strip()
            if compile_process.stderr:
                message = f"{message}\nSTDERR:\n{compile_process.stderr}".strip()
            raise RuntimeError(message)

        if mode == "validate":
            compile_test_process = subprocess.run(
                [sys.executable, "-m", "py_compile", "sandbox_test_entry.py"],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            if compile_test_process.returncode != 0:
                message = "preflight py_compile failed for sandbox_test_entry.py"
                if compile_test_process.stdout:
                    message = f"{message}\nSTDOUT:\n{compile_test_process.stdout}".strip()
                if compile_test_process.stderr:
                    message = f"{message}\nSTDERR:\n{compile_test_process.stderr}".strip()
                raise RuntimeError(message)

        try:
            process = subprocess.run(
                [sys.executable, "sandbox_runner.py"],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds + 1,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"sandbox timed out after {timeout_seconds:.1f}s") from exc

        result_path = workdir / "sandbox_result.json"
        result: dict[str, Any] | None = None
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))

        if process.returncode != 0 or not result or not result.get("ok"):
            message = result.get("traceback", "") if result else ""
            if result and result.get("outputs"):
                message = (
                    f"{message}\nCandidate outputs before failure:\n"
                    f"{json.dumps(result['outputs'], ensure_ascii=False, indent=2)}"
                ).strip()
            if process.stdout:
                message = f"{message}\nSTDOUT:\n{process.stdout}".strip()
            if process.stderr:
                message = f"{message}\nSTDERR:\n{process.stderr}".strip()
            if not message:
                message = f"sandbox subprocess exited with code {process.returncode}"
            raise RuntimeError(message)

        outputs = result.get("outputs", [])
        if not isinstance(outputs, list):
            raise TypeError("sandbox runner returned non-list outputs")
        return outputs


def _test_entry_source(test_code: str, cases: list[dict[str, Any]]) -> str:
    return (
        "from generated_tool import run\n"
        f"mock_cases = {json.dumps(cases, ensure_ascii=False)!r}\n"
        "import json as _json\n"
        "mock_cases = _json.loads(mock_cases)\n"
        f"{test_code}\n"
    )


_SANDBOX_RUNNER = r'''
from __future__ import annotations

import builtins
import importlib
import io
import json
import os
import pathlib
import resource
import socket
import subprocess
import sys
import traceback
import urllib.request

SAFE_OPEN = builtins.open
SAFE_IMPORT = builtins.__import__


def main() -> int:
    result_path = pathlib.Path("sandbox_result.json")
    outputs = []
    try:
        with SAFE_OPEN("sandbox_request.json", encoding="utf-8") as handle:
            request = json.load(handle)
        _install_limits(request["memory_mb"], request["timeout_seconds"])
        _preload_common_modules()
        _install_guards(allow_network=request.get("allow_network", False))

        generated_tool = importlib.import_module("generated_tool")
        run = getattr(generated_tool, "run", None)
        if not callable(run):
            raise TypeError("generated tool must define callable run(case: dict) -> dict")

        for index, case in enumerate(request["cases"]):
            output = run(case)
            _validate_contract(output, request["required_output_keys"], index)
            outputs.append(output)

        if request["mode"] == "validate":
            importlib.import_module("sandbox_test_entry")

        _write_result(result_path, {"ok": True, "outputs": outputs})
        return 0
    except BaseException:
        _write_result(result_path, {"ok": False, "traceback": traceback.format_exc(), "outputs": outputs})
        return 1


def _write_result(path: pathlib.Path, payload: dict) -> None:
    with SAFE_OPEN(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)


def _install_limits(memory_mb: int, timeout_seconds: float) -> None:
    memory_bytes = max(64, int(memory_mb)) * 1024 * 1024
    cpu_seconds = max(1, int(float(timeout_seconds)))
    for limit_name in ("RLIMIT_AS", "RLIMIT_DATA"):
        limit = getattr(resource, limit_name, None)
        if limit is None:
            continue
        try:
            resource.setrlimit(limit, (memory_bytes, memory_bytes))
        except (OSError, ValueError):
            pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except (OSError, ValueError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    except (OSError, ValueError):
        pass


def _preload_common_modules() -> None:
    for name in (
        "ast",
        "collections",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "functools",
        "html",
        "html.parser",
        "itertools",
        "json",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
        "unicodedata",
    ):
        try:
            importlib.import_module(name)
        except Exception:
            pass


def _install_guards(allow_network: bool = False) -> None:
    blocked_import_roots = {
        "asyncio",
        "ftplib",
        "http",
        "importlib",
        "multiprocessing",
        "openai",
        "requests",
        "socket",
        "subprocess",
        "tavily",
        "telnetlib",
        "urllib",
        "webbrowser",
    }
    if allow_network:
        blocked_import_roots.difference_update({"http", "requests", "socket", "urllib", "tavily"})

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".", 1)[0]
        if root in blocked_import_roots:
            raise ImportError(f"sandbox forbids importing {name!r}")
        return SAFE_IMPORT(name, globals, locals, fromlist, level)

    def deny_file_io(*args, **kwargs):
        raise PermissionError("sandbox forbids file I/O")

    def deny_network(*args, **kwargs):
        raise PermissionError("sandbox forbids network I/O")

    def deny_process(*args, **kwargs):
        raise PermissionError("sandbox forbids subprocess/process creation")

    builtins.__import__ = guarded_import
    builtins.open = deny_file_io
    io.open = deny_file_io
    pathlib.Path.open = deny_file_io
    pathlib.Path.read_text = deny_file_io
    pathlib.Path.read_bytes = deny_file_io
    pathlib.Path.write_text = deny_file_io
    pathlib.Path.write_bytes = deny_file_io

    for name in (
        "open",
        "remove",
        "unlink",
        "mkdir",
        "makedirs",
        "rmdir",
        "rename",
        "replace",
        "listdir",
        "scandir",
    ):
        if hasattr(os, name):
            setattr(os, name, deny_file_io)

    if not allow_network:
        socket.socket = deny_network
        socket.create_connection = deny_network
        urllib.request.urlopen = deny_network

    subprocess.Popen = deny_process
    subprocess.run = deny_process
    subprocess.call = deny_process
    subprocess.check_call = deny_process
    subprocess.check_output = deny_process
    os.system = deny_process
    os.popen = deny_process


def _validate_contract(output, required_output_keys, index: int) -> None:
    if not isinstance(output, dict):
        raise TypeError(f"mock case {index} returned {type(output).__name__}, expected dict")
    missing = [key for key in required_output_keys if key not in output]
    if missing:
        raise AssertionError(f"mock case {index} missing required output keys: {missing}")
    json.dumps(output)


if __name__ == "__main__":
    raise SystemExit(main())
'''
