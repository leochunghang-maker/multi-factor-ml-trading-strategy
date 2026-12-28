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
    source = (ROOT / "dashboard" / "data.py").read_text()
    assert "write_paper_status" not in source
    assert "write_weekly_review" not in source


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


def test_load_paper_weekly_reviews_missing_dir_returns_empty(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", tmp_path / "results" / "paper")
    assert dashboard_data.load_paper_weekly_reviews().empty


def test_load_paper_weekly_reviews_sorts_and_handles_legacy_and_corrupt(tmp_path, monkeypatch) -> None:
    reviews_dir = tmp_path / "results" / "paper" / "reviews"
    reviews_dir.mkdir(parents=True)

    # Older schema: no sessions / missed_sessions / gate_warnings fields
    (reviews_dir / "weekly-2026-W45.json").write_text(json.dumps({
        "week": "2026-W45",
        "start": "2026-11-02",
        "end": "2026-11-08",
        "runs": 1,
        "pnl": -5.57,
        "return": -0.000058,
        "trades_filled": 10,
        "turnover_total": 0.12,
        "max_drawdown": -0.0505,
        "gate_checks": 1,
        "gate_blocked": 0,
        "alerts_total": 0,
        "reconciliation_mismatches": 0,
        "tracking": {"cum_gap_bps": None},
    }))
    # Current schema with >5 missed sessions to test truncation and tracking gap
    (reviews_dir / "weekly-2026-W46.json").write_text(json.dumps({
        "week": "2026-W46",
        "start": "2026-11-09",
        "end": "2026-11-15",
        "runs": 0,
        "sessions": ["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-14"],
        "missed_sessions": ["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-14"],
        "pnl": None,
        "return": None,
        "trades_filled": 0,
        "turnover_total": 0.0,
        "max_drawdown": None,
        "gate_checks": 2,
        "gate_blocked": 1,
        "gate_warnings": 1,
        "alerts_total": 1,
        "reconciliation_mismatches": 0,
        "tracking": {"cum_gap_bps": -3.5},
    }))
    # Corrupt JSON, non-dict JSON, and unrelated file must all be ignored cleanly
    (reviews_dir / "weekly-2026-W47.json").write_text("{not valid json")
    (reviews_dir / "weekly-2026-W48.json").write_text("[1, 2, 3]")
    (reviews_dir / "notes.json").write_text(json.dumps({"week": "ignored"}))

    monkeypatch.setattr(dashboard_data, "PAPER_DIR", tmp_path / "results" / "paper")
    frame = dashboard_data.load_paper_weekly_reviews()
    assert list(frame["week"]) == ["2026-W46", "2026-W45"]

    newest = frame.iloc[0]
    assert newest["runs"] == 0
    assert newest["sessions"] == 6
    assert newest["missed_sessions"] == 6
    assert "and 1 more" in newest["missed_dates"]
    assert newest["gate_blocked"] == 1
    assert newest["gate_warnings"] == 1
    assert newest["cum_gap_bps"] == -3.5

    older = frame.iloc[1]
    assert older["runs"] == 1
    assert older["pnl"] == -5.57
    assert older["missed_dates"] == ""


def test_dashboard_paper_tab_renders_weekly_reviews(tmp_path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    paths = _paper_account(tmp_path, "2026-11-06")
    paths.reviews.mkdir(parents=True)
    (paths.reviews / "weekly-2026-W46.json").write_text(json.dumps({
        "week": "2026-W46",
        "start": "2026-11-09",
        "end": "2026-11-15",
        "runs": 0,
        "sessions": ["2026-11-09", "2026-11-10"],
        "missed_sessions": ["2026-11-09", "2026-11-10"],
        "pnl": None,
        "return": None,
        "trades_filled": 0,
        "gate_checks": 1,
        "gate_blocked": 0,
        "gate_warnings": 0,
        "alerts_total": 0,
        "tracking": {"cum_gap_bps": None},
    }))
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paths.root)

    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception, app.exception
    subheaders = [s.value for s in app.subheader]
    assert "Weekly Reviews" in subheaders
    review_frames = [df.value for df in app.dataframe if "week" in df.value.columns]
    assert len(review_frames) == 1
    assert list(review_frames[0]["week"]) == ["2026-W46"]
    assert list(review_frames[0]["missed_sessions"]) == [2]


def test_load_paper_tracking_and_gate_history_missing_empty_or_corrupt(tmp_path, monkeypatch) -> None:
    paper_dir = tmp_path / "results" / "paper"
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paper_dir)
    assert dashboard_data.load_paper_tracking().empty
    assert dashboard_data.load_paper_gate_history().empty

    paper_dir.mkdir(parents=True)
    # Empty files (0-byte and header-only)
    (paper_dir / "tracking.csv").write_text("")
    (paper_dir / "gate_history.csv").write_text("checked_at,as_of,status,blocked,errors,run_id\n")
    assert dashboard_data.load_paper_tracking().empty
    assert dashboard_data.load_paper_gate_history().empty

    # Corrupt CSV
    (paper_dir / "tracking.csv").write_text('signal_date,status\n"unclosed')
    assert dashboard_data.load_paper_tracking().empty


def test_load_paper_tracking_and_gate_history_sort_and_legacy_schema(tmp_path, monkeypatch) -> None:
    paper_dir = tmp_path / "results" / "paper"
    paper_dir.mkdir(parents=True)
    (paper_dir / "tracking.csv").write_text(
        "signal_date,prev_signal_date,status,paper_hold_return,shadow_hold_return,hold_gap_bps,"
        "missing_target_weight,traded_fraction,realized_cost_bps_traded,modeled_cost_bps_traded,"
        "cost_ratio,weight_deviation,halted\n"
        "2026-11-05,,FIRST_RUN,,,,,0.03,17.0,17.0,1.0,0.01,False\n"
        "2026-11-06,2026-11-05,OK,0.005,0.0051,-1.0,0.0,0.02,18.0,17.0,1.06,0.012,False\n"
    )
    # Legacy gate_history.csv without the warnings column
    (paper_dir / "gate_history.csv").write_text(
        "checked_at,as_of,status,blocked,errors,run_id\n"
        "2026-11-05T22:00:00+00:00,2026-11-05,WARNING,False,0,run_1\n"
        "2026-11-06T22:00:00+00:00,2026-11-06,OK,False,0,run_2\n"
    )
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paper_dir)

    tracking = dashboard_data.load_paper_tracking()
    assert list(tracking["signal_date"]) == ["2026-11-06", "2026-11-05"]
    assert tracking.iloc[0]["hold_gap_bps"] == -1.0
    assert list(tracking.columns) == dashboard_data.PAPER_TRACKING_COLUMNS

    gates = dashboard_data.load_paper_gate_history()
    assert list(gates["run_id"]) == ["run_2", "run_1"]
    assert list(gates.columns) == dashboard_data.PAPER_GATE_HISTORY_COLUMNS
    assert gates["warnings"].isna().all()


def test_dashboard_paper_tab_renders_tracking_and_gate_history(tmp_path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    paths = _paper_account(tmp_path, "2026-11-06")
    (paths.root / "tracking.csv").write_text(
        "signal_date,prev_signal_date,status,paper_hold_return,shadow_hold_return,hold_gap_bps,"
        "missing_target_weight,traded_fraction,realized_cost_bps_traded,modeled_cost_bps_traded,"
        "cost_ratio,weight_deviation,halted\n"
        "2026-11-06,2026-11-05,OK,0.005,0.0051,-1.0,0.0,0.02,18.0,17.0,1.06,0.012,False\n"
    )
    (paths.root / "gate_history.csv").write_text(
        "checked_at,as_of,status,blocked,errors,warnings,run_id\n"
        "2026-11-06T22:00:00+00:00,2026-11-06,OK,False,0,0,run_2\n"
    )
    monkeypatch.setattr(dashboard_data, "PAPER_DIR", paths.root)

    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception, app.exception
    subheaders = [s.value for s in app.subheader]
    assert "Paper vs Backtest Tracking" in subheaders
    assert "Data Gate History" in subheaders

    tracking_frames = [df.value for df in app.dataframe if "hold_gap_bps" in df.value.columns]
    assert len(tracking_frames) == 1
    assert list(tracking_frames[0]["signal_date"]) == ["2026-11-06"]
    assert list(tracking_frames[0]["hold_gap_bps"]) == [-1.0]

    gate_frames = [df.value for df in app.dataframe if "checked_at" in df.value.columns and "run_id" in df.value.columns]
    assert len(gate_frames) == 1
    assert list(gate_frames[0]["run_id"]) == ["run_2"]
    assert list(gate_frames[0]["warnings"]) == [0]
