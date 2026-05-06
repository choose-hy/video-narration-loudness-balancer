from __future__ import annotations

import shutil
from pathlib import Path

from vnlb.doctor import STATUS_ERROR, STATUS_OK, doctor_exit_code, run_doctor


def test_doctor_missing_ffmpeg_returns_error(monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    report = run_doctor(Path.cwd())
    assert report["status"] == STATUS_ERROR
    assert doctor_exit_code(report) == 1
    assert any(check["name"] == "ffmpeg" and check["status"] == STATUS_ERROR for check in report["checks"])


def test_doctor_ffmpeg_present_can_be_ok_or_warn(monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    class Completed:
        stdout = "ffmpeg version test\n"
        stderr = ""

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: Completed())
    report = run_doctor(Path.cwd())
    ffmpeg = next(check for check in report["checks"] if check["name"] == "ffmpeg")
    assert ffmpeg["status"] == STATUS_OK
    assert report["status"] in {STATUS_OK, STATUS_ERROR, "WARNING"}
