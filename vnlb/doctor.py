"""Environment diagnostics for VNLB."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

STATUS_OK = "OK"
STATUS_WARNING = "WARNING"
STATUS_ERROR = "ERROR"


def run_doctor(cwd: str | Path | None = None) -> dict[str, Any]:
    """Run environment diagnostics and return a structured report."""

    root = Path(cwd or Path.cwd()).resolve()
    checks: list[dict[str, Any]] = []
    checks.append(_python_check())
    checks.append(
        {
            "name": "platform",
            "status": STATUS_OK,
            "details": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "architecture": platform.architecture()[0],
            },
        }
    )

    ffmpeg = _executable_check("ffmpeg")
    ffprobe = _executable_check("ffprobe")
    checks.extend([ffmpeg, ffprobe])

    for module_name in ("numpy", "pyloudnorm", "pandas"):
        checks.append(_module_check(module_name, required=True))
    checks.append(_any_module_check(["scipy", "soundfile"], required=True, label="scipy_or_soundfile"))

    for module_name in ("gradio", "matplotlib"):
        checks.append(_module_check(module_name, required=False, group="ui"))
    for module_name in ("torch", "silero_vad", "pyannote.audio", "inaSpeechSegmenter", "whisperx", "demucs"):
        checks.append(_module_check(module_name, required=False, group="optional_ml"))

    checks.append(
        {"name": "HF_TOKEN", "status": STATUS_OK, "details": {"state": "set" if os.getenv("HF_TOKEN") else "not set"}}
    )
    checks.append(_writable_check("current_directory", root))
    outputs_dir = root / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    checks.append(_writable_check("outputs_directory", outputs_dir))

    status = _overall_status(checks)
    return {
        "status": status,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "checks": checks,
        "fixes": _fix_suggestions(),
        "notes": [
            "HF_TOKEN is only reported as set/not set; the token value is never printed.",
            "Missing optional ML dependencies do not block baseline local processing.",
            "If ffmpeg is missing, WAV-only renderer unit tests can still run, but media extraction and muxing cannot.",
        ],
    }


def doctor_exit_code(report: dict[str, Any]) -> int:
    """Return a process exit code for a doctor report."""

    return 0 if report.get("status") != STATUS_ERROR else 1


def format_doctor_text(report: dict[str, Any]) -> str:
    """Format a doctor report for CLI and UI display."""

    lines = [
        f"VNLB doctor status: {report['status']}",
        f"Python: {report['python']}",
        f"Platform: {report['platform']}",
        "",
    ]
    for check in report["checks"]:
        details = check.get("details")
        if isinstance(details, dict):
            detail_text = ", ".join(f"{key}={value}" for key, value in details.items())
        else:
            detail_text = str(details) if details else ""
        suffix = f" ({detail_text})" if detail_text else ""
        lines.append(f"[{check['status']}] {check['name']}{suffix}")
    lines.append("")
    lines.append("FFmpeg install suggestions:")
    for system, suggestion in report["fixes"].items():
        lines.append(f"- {system}: {suggestion}")
    if report.get("notes"):
        lines.append("")
        lines.extend(f"Note: {note}" for note in report["notes"])
    return "\n".join(lines)


def format_doctor_json(report: dict[str, Any]) -> str:
    """Return pretty JSON for machine-readable diagnostics."""

    return json.dumps(report, indent=2, ensure_ascii=False)


def _python_check() -> dict[str, Any]:
    """Check the running Python version."""

    version = sys.version_info
    supported = (3, 10) <= (version.major, version.minor) < (3, 13)
    return {
        "name": "python_version",
        "status": STATUS_OK if supported else STATUS_ERROR,
        "details": {"version": sys.version.split()[0], "required": ">=3.10,<3.13"},
    }


def _executable_check(name: str) -> dict[str, Any]:
    """Check an executable and capture its version first line."""

    path = shutil.which(name)
    if not path:
        return {"name": name, "status": STATUS_ERROR, "details": {"path": "not found"}}
    try:
        completed = subprocess.run(
            [name, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        first_line = (completed.stdout or completed.stderr or "").splitlines()[0]
    except Exception as exc:
        return {"name": name, "status": STATUS_ERROR, "details": {"path": path, "error": str(exc)}}
    return {"name": name, "status": STATUS_OK, "details": {"path": path, "version": first_line}}


def _module_check(module_name: str, required: bool, group: str = "base") -> dict[str, Any]:
    """Check whether a Python module can be found without importing heavy code."""

    found = _module_found(module_name)
    if found:
        status = STATUS_OK
    elif required:
        status = STATUS_ERROR
    else:
        status = STATUS_WARNING
    return {
        "name": module_name,
        "status": status,
        "details": {"installed": found, "required": required, "group": group},
    }


def _any_module_check(module_names: list[str], required: bool, label: str) -> dict[str, Any]:
    """Check that at least one module from a list is installed."""

    found = {name: _module_found(name) for name in module_names}
    installed_any = any(found.values())
    return {
        "name": label,
        "status": STATUS_OK if installed_any else (STATUS_ERROR if required else STATUS_WARNING),
        "details": {"installed": found, "required": required},
    }


def _writable_check(name: str, path: Path) -> dict[str, Any]:
    """Check whether a directory is writable."""

    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix="vnlb-doctor-", dir=path, delete=True) as handle:
            handle.write(b"ok")
        return {"name": name, "status": STATUS_OK, "details": {"path": str(path), "writable": True}}
    except Exception as exc:
        return {
            "name": name,
            "status": STATUS_ERROR,
            "details": {"path": str(path), "writable": False, "error": str(exc)},
        }


def _overall_status(checks: list[dict[str, Any]]) -> str:
    """Compute overall doctor status."""

    if any(check.get("status") == STATUS_ERROR for check in checks):
        return STATUS_ERROR
    if any(check.get("status") == STATUS_WARNING for check in checks):
        return STATUS_WARNING
    return STATUS_OK


def _fix_suggestions() -> dict[str, str]:
    """Return short FFmpeg install suggestions."""

    return {
        "Windows": "Install FFmpeg with `winget install Gyan.FFmpeg`, `choco install ffmpeg`, or a manual build, then add ffmpeg/bin to PATH.",
        "macOS": "Install FFmpeg with `brew install ffmpeg`.",
        "Ubuntu/Debian": "Install FFmpeg with `sudo apt-get update && sudo apt-get install -y ffmpeg`.",
    }


def _module_found(module_name: str) -> bool:
    """Return whether a module spec exists, treating missing parent packages as absent."""

    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False
