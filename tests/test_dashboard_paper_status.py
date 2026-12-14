"""The dashboard Paper Account tab shows the current paper status, not a stale snapshot.

``results/paper/status.json`` is only rewritten by a paper run, gate decision,
alert or ``make paper-status``. Run freshness depends on the last closed NYSE
session, so a snapshot written before sessions were missed can say OK. The tab
recomputes the summary read-only, like ``make health`` does. Simulated paper
trading only; all files live under tmp_path.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import dashboard.data as dashboard_data
from src.operations.paper_ops import PaperOpsPaths
from src.operations.paper_status import build_paper_status

ROOT = Path(__file__).resolve().parents[1]


def _paper_account(tmp_path: Path, signal_date: str = "2026-11-06") -> PaperOpsPaths:
    paths = PaperOpsPaths(tmp_path / "results" / "paper")
    run = paths.run_dir(signal_date)
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"signal_date": signal_date, "status": "COMPLETED"}))
    paths.journal_csv.write_text(
        "signal_date,nav_end,pnl_since_previous,trades_filled,drawdown,drawdown_halted,reconciliation_status\n"
        f"{signal_date},94793.69,-5.57,10,-0.0505,False,NO_PREVIOUS_RUN\n"
    )
    return paths


def test_stale_saved_snapshot_is_replaced_by_current_status(tmp_path, monkeypatch) -> None:
    paths = _paper_account(tmp_path)
    # A snapshot written right after the run, when the account was current.
    paths.status_json.write_text(json.dumps({
        "generated_at": "2026-11-09T17:13:38+00:00", "overall_status": "OK",
        "completed_runs": 1, "active_alerts": [],
    }))
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paths.root)

    status = dashboard_data.load_paper_status()
    current = build_paper_status(paths)
    assert status["overall_status"] == current["overall_status"]
    assert status["active_alerts"] == current["active_alerts"]
    assert status["generated_at"] != "2026-11-09T17:13:38+00:00"
    # Read-only: the saved snapshot is not rewritten.
    assert json.loads(paths.status_json.read_text())["overall_status"] == "OK"


def test_missed_sessions_show_even_without_saved_snapshot(tmp_path, monkeypatch) -> None:
    paths = _paper_account(tmp_path, "2020-01-02")
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paths.root)
    status = dashboard_data.load_paper_status()
    assert status["overall_status"] == "ERROR"
    assert any(a["check"] == "paper_run_stale" for a in status["active_alerts"])


def test_saved_snapshot_is_used_when_recompute_fails(tmp_path, monkeypatch) -> None:
    paths = _paper_account(tmp_path)
    saved = {"overall_status": "WARNING", "active_alerts": []}
    paths.status_json.write_text(json.dumps(saved))
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paths.root)

    import src.operations.paper_status as paper_status

    def boom(*_args, **_kwargs):
        raise RuntimeError("unreadable paper state")

    monkeypatch.setattr(paper_status, "build_paper_status", boom)
    assert dashboard_data.load_paper_status() == saved


def test_no_paper_account_keeps_empty_state(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", tmp_path / "results" / "paper")
    assert dashboard_data.load_paper_status() == {}


def test_status_can_be_built_from_another_working_directory(tmp_path, monkeypatch) -> None:
    # Streamlit can be started outside the checkout; config paths are relative.
    paths = _paper_account(tmp_path, "2020-01-02")
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paths.root)
    monkeypatch.chdir(tmp_path)
    status = dashboard_data.load_paper_status()
    assert any(a["check"] == "paper_run_stale" for a in status["active_alerts"])


def test_platform_config_loads_from_another_working_directory(tmp_path, monkeypatch) -> None:
    from src.operations.configuration import load_platform_config

    expected = load_platform_config()
    monkeypatch.chdir(tmp_path)
    assert load_platform_config() == expected


def test_working_directory_config_still_wins(tmp_path, monkeypatch) -> None:
    from src.operations.configuration import load_platform_config

    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "platform_config.json", tmp_path / "config" / "platform_config.json")
    config_path = tmp_path / "config" / "platform_config.json"
    config = json.loads(config_path.read_text())
    config["simulation"]["starting_capital"] = 12345.0
    config_path.write_text(json.dumps(config))
    monkeypatch.chdir(tmp_path)
    assert load_platform_config()["simulation"]["starting_capital"] == 12345.0


def test_dashboard_loader_does_not_write_status() -> None:
    assert "write_paper_status" not in (ROOT / "dashboard" / "data.py").read_text()
