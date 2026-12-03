"""Paper-run freshness: a missed close is visible in status, health and the weekly review."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.operations.paper_ops import (
    PaperOpsPaths,
    missed_paper_sessions,
    paper_health_findings,
    paper_run_freshness,
)
from src.operations.paper_review import build_weekly_review, render_weekly_review
from src.operations.paper_status import build_paper_status, render_paper_status


def _journal(paths: PaperOpsPaths, days: list[str]) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"signal_date": days, "nav_end": [100_000.0] * len(days)}).to_csv(
        paths.journal_csv, index=False
    )


def test_no_paper_history_is_silent(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    info = paper_run_freshness(paths, last_closed="2026-12-02")
    assert info["status"] == "NONE" and info["finding"] is None
    assert info["last_closed_session"] == "2026-12-02"
    assert paper_health_findings(paths, last_closed="2026-12-02") == []


def test_current_run_is_ok(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _journal(paths, ["2026-12-01", "2026-12-02"])
    info = paper_run_freshness(paths, last_closed="2026-12-02")
    assert info["status"] == "OK" and info["sessions_behind"] == 0 and info["finding"] is None
    assert paper_health_findings(paths, last_closed="2026-12-02") == []
    status = build_paper_status(paths)
    # Wall-clock last close may be later; render uses whatever freshness was stored
    # only after write. build_paper_status recomputes from the wall clock, so call the
    # helper path directly:
    rendered = render_paper_status({
        **{k: status[k] for k in status if k != "run_freshness"},
        "run_freshness": info,
        "active_alerts": [],
        "overall_status": "OK",
    })
    assert "is current with last closed NYSE session 2026-12-02" in rendered


def test_one_missed_session_is_a_warning(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _journal(paths, ["2026-12-01"])
    info = paper_run_freshness(paths, last_closed="2026-12-02")
    assert info["status"] == "WARNING" and info["sessions_behind"] == 1
    assert info["missed_sessions"] == ["2026-12-02"]
    severity, check, message = info["finding"]
    assert (severity, check) == ("WARNING", "paper_run_stale")
    assert "1 session behind" in message and "2026-12-02" in message
    assert ("WARNING", "paper_run_stale") in [
        (s, c) for s, c, _ in paper_health_findings(paths, last_closed="2026-12-02")
    ]
    # A stale finding is not an alerts.jsonl event (same as warning-only data gates).
    from src.operations.paper_alerts import read_alerts

    assert read_alerts(paths) == []


def test_three_missed_sessions_are_an_error(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _journal(paths, ["2026-11-25"])  # Wednesday; Thu 26 is Thanksgiving
    # Closed sessions after 2026-11-25 through 2026-11-30: 27, 30 (28-29 weekend).
    # Wait, we need 3 missed sessions. After Wed 11-25: Fri 11-27, Mon 11-30, Tue 12-01 = 3.
    info = paper_run_freshness(paths, last_closed="2026-12-01")
    assert info["sessions_behind"] == 3
    assert info["missed_sessions"] == ["2026-11-27", "2026-11-30", "2026-12-01"]
    assert info["status"] == "ERROR" and info["finding"][0] == "ERROR"
    assert "3 sessions behind" in info["finding"][2]


def test_weekend_after_a_friday_run_is_current(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _journal(paths, ["2026-11-27"])  # Friday after Thanksgiving (early close)
    info = paper_run_freshness(paths, last_closed="2026-11-27")
    assert info["status"] == "OK" and info["finding"] is None
    # Saturday/Sunday are not sessions; last closed stays Friday.
    assert missed_paper_sessions(paths, "2026-11-28", "2026-11-29", last_closed="2026-11-27") == []


def test_days_before_the_first_run_are_not_missed(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _journal(paths, ["2026-11-03", "2026-11-05"])
    missed = missed_paper_sessions(paths, "2026-11-02", "2026-11-08", last_closed="2026-11-08")
    assert missed == [date(2026, 11, 4), date(2026, 11, 6)]


def test_weekly_review_lists_missed_sessions(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    paths.root.mkdir(parents=True)
    pd.DataFrame([
        {"signal_date": "2026-10-30", "nav_end": 100_000.0, "pnl_since_previous": 0.0, "turnover": 0.0,
         "trades_filled": 0, "orders_rejected": 0, "drawdown": 0.0, "drawdown_halted": False,
         "capacity_clipped_positions": 0, "order_adv_clips": 0, "reconciliation_status": "OK", "forced": False},
        {"signal_date": "2026-11-03", "nav_end": 101_000.0, "pnl_since_previous": 1_000.0, "turnover": 0.0,
         "trades_filled": 0, "orders_rejected": 0, "drawdown": 0.0, "drawdown_halted": False,
         "capacity_clipped_positions": 0, "order_adv_clips": 0, "reconciliation_status": "OK", "forced": False},
        {"signal_date": "2026-11-05", "nav_end": 99_000.0, "pnl_since_previous": -2_000.0, "turnover": 0.0,
         "trades_filled": 0, "orders_rejected": 0, "drawdown": 0.0, "drawdown_halted": False,
         "capacity_clipped_positions": 0, "order_adv_clips": 0, "reconciliation_status": "OK", "forced": False},
    ]).to_csv(paths.journal_csv, index=False)
    review = build_weekly_review(paths, "2026-11-06", last_closed="2026-11-08")
    assert review["sessions"] == ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"]
    assert review["missed_sessions"] == ["2026-11-02", "2026-11-04", "2026-11-06"]
    text = render_weekly_review(review)
    assert "| Sessions / missed | 5 / 3 |" in text
    assert "2026-11-02, 2026-11-04, 2026-11-06" in text


def test_weekly_review_of_an_unstarted_book_has_no_missed_sessions(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    review = build_weekly_review(paths, "2026-11-06", last_closed="2026-11-08")
    assert review["runs"] == 0 and review["missed_sessions"] == []
    assert review["sessions"] == ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"]


def test_error_threshold_is_read_from_config(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _journal(paths, ["2026-12-01"])
    info = paper_run_freshness(
        paths,
        last_closed="2026-12-02",
        config={"paper_trading": {"stale_run_severity": "WARNING", "stale_run_error_after_sessions": 1}},
    )
    assert info["sessions_behind"] == 1 and info["status"] == "ERROR"
