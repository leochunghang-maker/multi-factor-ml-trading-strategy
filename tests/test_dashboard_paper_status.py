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


def test_paper_status_summary_extracts_operational_fields() -> None:
    status = {
        "overall_status": "WARNING",
        "latest_run": {
            "signal_date": "2026-11-06",
            "nav_end": 94793.69,
            "pnl_since_previous": -5.57,
            "drawdown": -0.0505,
            "trades_filled": 10,
            "reconciliation_status": "OK",
            "drawdown_halted": False,
        },
        "run_freshness": {
            "latest_signal_date": "2026-11-06",
            "last_closed_session": "2026-11-10",
            "sessions_behind": 2,
        },
        "backup_freshness": {
            "last_attempt_status": "ok",
            "last_success_at": "2026-11-06T22:00:00+00:00",
            "last_success_session": "2026-11-06",
            "last_closed_session": "2026-11-10",
            "sessions_behind": 2,
            "findings": [],
        },
        "latest_run_catchup": {
            "previous_signal_date": "2026-11-03",
            "sessions_skipped": 2,
            "skipped_sessions": ["2026-11-04", "2026-11-05"],
        },
        "latest_tracking": {
            "signal_date": "2026-11-06",
            "status": "OK",
            "hold_gap_bps": -1.25,
            "cost_ratio": 1.05,
            "weight_deviation": 0.012,
        },
        "last_gate": {
            "blocked": False,
            "status": "WARNING",
            "as_of": "2026-11-06",
            "data_dir": "data/paper",
        },
        "last_failure": {
            "cleared": False,
            "step": "Refresh data",
            "failed_at": "2026-11-07T22:00:00+00:00",
            "message": "timeout",
        },
    }
    summary = dashboard_data.paper_status_summary(status)
    assert summary["latest_run"]["nav_end"] == 94793.69
    assert summary["latest_run"]["trades_filled"] == 10
    assert summary["latest_run"]["drawdown_halted"] is False
    assert "2 sessions behind" in summary["run_freshness"]
    assert "2 sessions behind" in summary["backup_freshness"]
    assert "2 skipped NYSE sessions" in summary["catchup"]
    assert "-1.2 bps" in summary["tracking"] or "-1.3 bps" in summary["tracking"]
    assert "passed (WARNING)" in summary["last_gate"]
    assert "Refresh data" in summary["last_failure"]


def test_paper_status_summary_handles_backup_edge_cases_and_partial_snapshots() -> None:
    empty = dashboard_data.paper_status_summary({})
    assert all(v is None for v in empty.values())

    # Minimal saved snapshot with only top-level keys and cleared failure
    minimal = dashboard_data.paper_status_summary({
        "overall_status": "OK",
        "last_failure": {"cleared": True, "step": "Paper run", "message": "old"},
    })
    assert minimal["latest_run"] is None
    assert minimal["last_failure"] is None

    # Backup edge cases: unrecorded, unreadable, missing, corrupt, failed-no-success, current
    unrecorded = dashboard_data.paper_status_summary({
        "backup_freshness": {
            "findings": [("WARNING", "paper_backup_unrecorded", "msg")],
            "unrecorded_archives": ["a.tar.gz", "b.tar.gz"],
        },
    })
    assert "2 archives on disk" in unrecorded["backup_freshness"]

    unreadable = dashboard_data.paper_status_summary({
        "backup_freshness": {"findings": [("WARNING", "paper_backup_record_unreadable", "msg")]},
    })
    assert "unreadable" in unreadable["backup_freshness"]

    missing = dashboard_data.paper_status_summary({
        "backup_freshness": {
            "last_attempt_status": "ok",
            "last_success_archive": "backups/paper/x.tar.gz",
            "findings": [("ERROR", "paper_backup_missing", "msg")],
        },
    })
    assert "missing" in missing["backup_freshness"]

    corrupt = dashboard_data.paper_status_summary({
        "backup_freshness": {
            "last_attempt_status": "ok",
            "last_success_archive": "backups/paper/x.tar.gz",
            "findings": [("ERROR", "paper_backup_corrupt", "msg")],
        },
    })
    assert "failed integrity check" in corrupt["backup_freshness"]

    failed = dashboard_data.paper_status_summary({
        "backup_freshness": {
            "last_attempt_status": "failed",
            "last_attempt_at": "2026-11-06T22:00:00+00:00",
            "findings": [],
        },
    })
    assert "no successful backup yet" in failed["backup_freshness"]

    current = dashboard_data.paper_status_summary({
        "backup_freshness": {
            "last_attempt_status": "ok",
            "last_success_session": "2026-11-06",
            "last_closed_session": "2026-11-06",
            "sessions_behind": 0,
            "findings": [],
        },
    })
    assert current["backup_freshness"].startswith("Current")


def test_dashboard_paper_tab_renders_kpis_and_ops_summary(tmp_path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    paths = _paper_account(tmp_path, "2026-11-06")
    (paths.run_dir("2026-11-06") / "run.json").write_text(json.dumps({
        "signal_date": "2026-11-06",
        "status": "COMPLETED",
        "catchup": {
            "previous_signal_date": "2026-11-03",
            "sessions_skipped": 2,
            "skipped_sessions": ["2026-11-04", "2026-11-05"],
        },
    }))
    paths.gate.write_text(json.dumps({
        "blocked": False,
        "status": "OK",
        "as_of": "2026-11-06",
        "data_dir": "data/paper",
    }))
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paths.root)

    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception, app.exception
    metric_by_label = {m.label: m.value for m in app.metric}
    assert metric_by_label["Paper NAV"] == "$94,793.69"
    assert metric_by_label["Paper Drawdown"] == "-5.05%"
    assert metric_by_label["Latest Signal Date"] == "2026-11-06"
    assert metric_by_label["Trades Filled"] == "10"
    markdown_text = "\n".join(m.value for m in app.markdown)
    assert "Run freshness:" in markdown_text
    assert "Last data gate:" in markdown_text
    info_text = "\n".join(i.value for i in app.info)
    assert "Catch-up gap:" in info_text
