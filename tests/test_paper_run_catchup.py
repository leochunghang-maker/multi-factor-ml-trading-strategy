"""Catch-up gap: a completed run that skipped NYSE sessions records it once.

Simulated paper trading only; everything runs in pytest temp dirs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.operations.paper_alerts import ALERT_KINDS, read_alerts
from src.operations.paper_ops import (
    PaperOpsPaths,
    paper_health_findings,
    paper_run_catchup,
    paper_run_freshness,
    run_paper_day,
)
from src.operations.paper_status import build_paper_status, render_paper_status
from tests.test_paper_ops import FakeSimulation


@pytest.fixture(autouse=True)
def _freeze_last_closed_session(monkeypatch):
    monkeypatch.setattr(
        "src.data.market_calendar.last_completed_session",
        lambda now=None, calendar="NYSE", settle_minutes=30: pd.Timestamp("2026-11-06"),
    )


@pytest.fixture()
def env(tmp_path):
    sim_root = tmp_path / "simulation"
    sim_root.mkdir()
    return PaperOpsPaths(tmp_path / "paper"), FakeSimulation(sim_root)


def _run(paths, fake, day, **kwargs):
    return run_paper_day(day, fake, paths=paths, sim=fake.files, prices={"AAA": fake.price},
                         price_date=day, data_gate={"status": "OK"}, log=lambda _: None, **kwargs)


def _meta(paths: PaperOpsPaths, day: str) -> dict:
    return json.loads((paths.run_dir(day) / "run.json").read_text())


def _catchup_alerts(paths) -> list[dict]:
    return [a for a in read_alerts(paths) if a["kind"] == "paper_run_catchup"]


def test_catchup_kind_is_a_warning() -> None:
    assert ALERT_KINDS["paper_run_catchup"] == "WARNING"


def test_first_run_has_no_catchup(env) -> None:
    paths, fake = env
    out = _run(paths, fake, "2026-11-02")
    assert out["status"] == "COMPLETED"
    assert "catchup" not in _meta(paths, "2026-11-02")
    assert _catchup_alerts(paths) == []
    assert build_paper_status(paths)["latest_run_catchup"] is None


def test_consecutive_sessions_have_no_catchup(env) -> None:
    paths, fake = env
    _run(paths, fake, "2026-11-02")
    _run(paths, fake, "2026-11-03")
    assert "catchup" not in _meta(paths, "2026-11-03")
    assert _catchup_alerts(paths) == []


def test_weekend_between_friday_and_monday_is_not_a_gap(env) -> None:
    paths, fake = env
    _run(paths, fake, "2026-11-06")  # Friday
    _run(paths, fake, "2026-11-09")  # Monday
    assert "catchup" not in _meta(paths, "2026-11-09")
    assert _catchup_alerts(paths) == []


def test_run_after_skipped_sessions_records_gap_and_one_warning(env) -> None:
    paths, fake = env
    _run(paths, fake, "2026-11-02")
    out = _run(paths, fake, "2026-11-05")
    assert out["status"] == "COMPLETED"
    expected = {
        "previous_signal_date": "2026-11-02",
        "sessions_skipped": 2,
        "skipped_sessions": ["2026-11-03", "2026-11-04"],
    }
    assert _meta(paths, "2026-11-05")["catchup"] == expected
    assert "catchup" not in _meta(paths, "2026-11-02")

    alerts = _catchup_alerts(paths)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["severity"] == "WARNING" and alert["signal_date"] == "2026-11-05"
    assert alert["details"] == expected
    assert "2026-11-02" in alert["message"] and "2 NYSE sessions skipped" in alert["message"]
    assert "2026-11-03, 2026-11-04" in alert["message"]
    assert "stay unmarked in the journal" in alert["message"]

    # The stale finding has cleared (latest run is the last closed session), and the
    # catch-up is not a persistent health finding.
    fresh = paper_run_freshness(paths, last_closed="2026-11-05")
    assert fresh["status"] == "OK"
    checks = [c for _s, c, _m in paper_health_findings(paths, last_closed="2026-11-05")]
    assert "paper_run_catchup" not in checks
    status = build_paper_status(paths)
    assert not any(a["check"] == "paper_run_catchup" for a in status["active_alerts"])

    # Status: recent alerts list the WARNING, and a concise note under the latest run.
    assert status["latest_run_catchup"] == expected
    rendered = render_paper_status(status)
    assert "`paper_run_catchup`" in rendered
    assert ("- Catch-up: latest run 2026-11-05 followed previous completed signal date 2026-11-02 "
            "after 2 skipped NYSE sessions (2026-11-03, 2026-11-04)") in rendered


def test_journal_only_history_counts_as_previous_run(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    paths.root.mkdir(parents=True)
    pd.DataFrame({"signal_date": ["2026-10-30"], "nav_end": [100_000.0]}).to_csv(paths.journal_csv, index=False)
    assert paper_run_catchup(paths, "2026-11-03") == {
        "previous_signal_date": "2026-10-30",
        "sessions_skipped": 1,
        "skipped_sessions": ["2026-11-02"],
    }
    assert paper_run_catchup(paths, "2026-10-30") is None


def test_force_replacement_keeps_catchup_without_a_second_alert(env) -> None:
    paths, fake = env
    _run(paths, fake, "2026-11-02")
    _run(paths, fake, "2026-11-05")
    out = _run(paths, fake, "2026-11-05", force=True)
    assert out["action"] == "replace"
    assert _meta(paths, "2026-11-05")["catchup"]["skipped_sessions"] == ["2026-11-03", "2026-11-04"]
    assert len(_catchup_alerts(paths)) == 1


def test_next_consecutive_run_after_catchup_clears_status_note(env) -> None:
    paths, fake = env
    _run(paths, fake, "2026-11-02")
    _run(paths, fake, "2026-11-05")
    _run(paths, fake, "2026-11-06")
    status = build_paper_status(paths)
    assert status["latest_run_catchup"] is None
    assert "- Catch-up:" not in render_paper_status(status)
    assert len(_catchup_alerts(paths)) == 1  # history stays in alerts.jsonl


def test_stale_message_says_one_run_marks_only_the_latest_closed_session(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    paths.root.mkdir(parents=True)
    pd.DataFrame({"signal_date": ["2026-11-02"], "nav_end": [100_000.0]}).to_csv(paths.journal_csv, index=False)
    info = paper_run_freshness(paths, last_closed="2026-11-05")
    message = info["finding"][2]
    assert "latest closed session only" in message
    assert "earlier missed sessions stay unmarked in the journal" in message
    assert "weekly reviews" in message
    assert "mark the book through the last close" not in message
