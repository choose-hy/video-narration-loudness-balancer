"""Repository readiness checks for public alpha publishing."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "THIRD_PARTY_NOTICES.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
]
MEDIA_SUFFIXES = {".mp4", ".mov", ".mkv", ".wav", ".mp3", ".aac", ".flac"}
SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
]


def main() -> int:
    results: list[tuple[str, str]] = []
    results.extend(_required_files())
    results.extend(_version_check())
    results.extend(_tracked_file_checks())
    results.extend(_secret_scan())
    results.extend(_command_checks())

    for status, message in results:
        print(f"[{status}] {message}")
    return 1 if any(status == "FAIL" for status, _ in results) else 0


def _required_files() -> list[tuple[str, str]]:
    return [("PASS" if (ROOT / name).exists() else "FAIL", f"required file: {name}") for name in REQUIRED_FILES]


def _version_check() -> list[tuple[str, str]]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    version = data.get("project", {}).get("version")
    return [("PASS" if version == "0.1.0a1" else "FAIL", f"pyproject version is {version}")]


def _tracked_file_checks() -> list[tuple[str, str]]:
    git_root = _git(["rev-parse", "--show-toplevel"])
    if not git_root or Path(git_root[0]).resolve() != ROOT:
        return [("WARN", "this directory is not an independent git root; skipping tracked-file checks")]
    tracked = _git(["ls-files"])
    if tracked is None:
        return [("WARN", "git ls-files unavailable; skipping tracked-file checks")]
    results: list[tuple[str, str]] = []
    env_tracked = [
        path for path in tracked if path != ".env.example" and (Path(path).name == ".env" or path.startswith(".env."))
    ]
    media_tracked = [path for path in tracked if Path(path).suffix.lower() in MEDIA_SUFFIXES]
    outputs_tracked = [
        path
        for path in tracked
        if path not in {"outputs/.gitkeep"} and (path == "outputs" or path.startswith("outputs/"))
    ]
    synthetic_generated_tracked = [
        path
        for path in tracked
        if path.startswith("examples/synthetic/")
        and path not in {"examples/synthetic/.gitkeep", "examples/synthetic/README.md"}
    ]
    results.append(("FAIL" if env_tracked else "PASS", f"tracked .env files: {env_tracked or 'none'}"))
    results.append(("FAIL" if media_tracked else "PASS", f"tracked media files: {media_tracked or 'none'}"))
    results.append(("FAIL" if outputs_tracked else "PASS", f"tracked outputs files: {outputs_tracked or 'none'}"))
    results.append(
        (
            "FAIL" if synthetic_generated_tracked else "PASS",
            f"tracked generated synthetic files: {synthetic_generated_tracked or 'none'}",
        )
    )
    return results


def _secret_scan() -> list[tuple[str, str]]:
    hits: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or _skip_path(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                hits.append(str(path.relative_to(ROOT)))
    return [("FAIL" if hits else "PASS", f"secret-like token scan: {hits or 'none'}")]


def _command_checks() -> list[tuple[str, str]]:
    checks = [
        ("vnlb help", [sys.executable, "-m", "vnlb.cli", "--help"]),
        ("pytest", [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]),
    ]
    results = []
    for name, command in checks:
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        results.append(("PASS" if completed.returncode == 0 else "FAIL", f"{name} exit code {completed.returncode}"))
    return results


def _git(args: list[str]) -> list[str] | None:
    git = _git_executable()
    if not git:
        return None
    try:
        completed = subprocess.run(
            [git, "-c", f"safe.directory={ROOT.as_posix()}", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if completed.returncode != 0:
        return None
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def _git_executable() -> str | None:
    path_git = shutil.which("git")
    if path_git:
        return path_git
    vs_git = Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE"
        r"\CommonExtensions\Microsoft\TeamFoundation\Team Explorer\Git\cmd\git.exe"
    )
    return str(vs_git) if vs_git.exists() else None


def _skip_path(path: Path) -> bool:
    parts = set(path.relative_to(ROOT).parts)
    return bool(
        parts
        & {
            ".git",
            ".venv",
            "venv",
            "outputs",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "dist",
            "build",
        }
    ) or any(part.startswith("pytest-cache-files-") or part.endswith(".egg-info") for part in parts)


if __name__ == "__main__":
    raise SystemExit(main())
