"""Tests for scripts/run_smoke_tests.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

from scripts import run_smoke_tests as smoke


def test_run_pytest_uses_active_interpreter_even_without_path_pytest(monkeypatch):
    """Unactivated venv invocations (venv/bin/python scripts/run_smoke_tests.py) must still run pytest."""
    calls: list[list[str]] = []

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pytest" else None)
    monkeypatch.setattr(smoke.shutil, "which", lambda _name: None)

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="436 passed in 2.00s\n", stderr="")

    monkeypatch.setattr(smoke.subprocess, "run", fake_run)

    runner = smoke.SmokeTestRunner()
    runner.run_pytest_if_available()

    assert calls == [[sys.executable, "-m", "pytest", "-q"]]
    assert len(runner.results) == 1
    assert runner.results[0].status == "PASS"
    assert "436 passed" in runner.results[0].detail
    assert runner.exit_code() == 0


def test_run_pytest_warns_when_pytest_not_installed(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    runner = smoke.SmokeTestRunner()
    runner.run_pytest_if_available()

    assert len(runner.results) == 1
    assert runner.results[0].status == "WARNING"
    assert "not installed" in runner.results[0].detail
    assert runner.exit_code() == 0


def test_run_pytest_fails_on_nonzero_exit(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pytest" else None)

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="1 failed\n", stderr="")

    monkeypatch.setattr(smoke.subprocess, "run", fake_run)

    runner = smoke.SmokeTestRunner()
    runner.run_pytest_if_available()

    assert len(runner.results) == 1
    assert runner.results[0].status == "FAIL"
    assert "1 failed" in runner.results[0].detail
    assert runner.exit_code() == 1


def test_compile_targets_include_all_cli_scripts_and_compile_cleanly():
    targets = smoke.compile_targets(smoke.PROJECT_ROOT)
    script_names = {p.name for p in targets if p.parent == smoke.PROJECT_ROOT / "scripts"}

    expected_scripts = {
        p.name for p in (smoke.PROJECT_ROOT / "scripts").glob("*.py")
    }
    assert expected_scripts.issubset(script_names)
    for required in ("run_paper_daily.py", "paper_status.py", "paper_backup.py", "paper_weekly_review.py"):
        assert required in script_names
    assert (smoke.PROJECT_ROOT / "src" / "operations" / "health.py") in targets

    runner = smoke.SmokeTestRunner()
    runner.compile_python_files(targets)
    assert runner.results == [
        smoke.CheckResult("Python compile checks", "PASS", "key scripts compiled successfully")
    ]
