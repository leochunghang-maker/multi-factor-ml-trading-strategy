"""Paper-backup freshness: a failed or stale backup is visible in status, health and the weekly review."""

from __future__ import annotations

import json
from pathlib import Path

from src.operations.paper_backup import paper_backup_freshness, record_backup_result
from src.operations.paper_ops import PaperOpsPaths, paper_health_findings
from src.operations.paper_review import build_weekly_review, render_weekly_review
from src.operations.paper_status import build_paper_status, render_paper_status


WED_AFTER_CLOSE = "2026-12-02T22:00:00+00:00"  # Wednesday 17:00 New York
ARCHIVE = "backups/paper/paper-daily-20261202T220000Z.tar.gz"


def _write_record(paths: PaperOpsPaths, **fields) -> dict:
    paths.root.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "ok",
        "created_at": WED_AFTER_CLOSE,
        "archive": ARCHIVE,
        "files": 3,
        "message": None,
        "git_commit": None,
        "last_success_at": WED_AFTER_CLOSE,
        "last_success_archive": ARCHIVE,
    }
    payload.update(fields)
    paths.last_backup.write_text(json.dumps(payload))
    return payload


def test_no_backup_record_is_silent(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    info = paper_backup_freshness(paths, last_closed="2026-12-02")
    assert info["status"] == "NONE" and info["findings"] == []
    assert info["last_closed_session"] == "2026-12-02"
    assert paper_health_findings(paths, last_closed="2026-12-02") == []


def test_current_backup_is_ok(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _write_record(paths)
    info = paper_backup_freshness(paths, last_closed="2026-12-02")
    assert info["status"] == "OK" and info["sessions_behind"] == 0 and info["findings"] == []
    assert info["last_success_session"] == "2026-12-02"
    assert paper_health_findings(paths, last_closed="2026-12-02") == []
    rendered = render_paper_status({
        **build_paper_status(paths),
        "backup_freshness": info,
        "run_freshness": {},
        "active_alerts": [],
        "overall_status": "OK",
    })
    assert "latest successful backup covers NYSE session 2026-12-02" in rendered
    assert "is current with last closed session 2026-12-02" in rendered


def test_one_missed_backup_session_is_a_warning(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _write_record(paths)
    info = paper_backup_freshness(paths, last_closed="2026-12-03")
    assert info["status"] == "WARNING" and info["sessions_behind"] == 1
    assert info["last_success_session"] == "2026-12-02"
    severity, check, message = info["findings"][0]
    assert (severity, check) == ("WARNING", "paper_backup_stale")
    assert "1 session behind" in message and "2026-12-03" in message
    assert ("WARNING", "paper_backup_stale") in [
        (s, c) for s, c, _ in paper_health_findings(paths, last_closed="2026-12-03")
    ]
    from src.operations.paper_alerts import read_alerts

    assert read_alerts(paths) == []


def test_three_missed_backup_sessions_are_an_error(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    # Wednesday 11-25 after the close; through 2026-12-01: Fri 27, Mon 30, Tue 12-01.
    after_wed = "2026-11-25T22:00:00+00:00"
    _write_record(paths, created_at=after_wed, last_success_at=after_wed)
    info = paper_backup_freshness(paths, last_closed="2026-12-01")
    assert info["sessions_behind"] == 3
    assert info["status"] == "ERROR" and info["findings"][0][0] == "ERROR"
    assert info["findings"][0][1] == "paper_backup_stale"
    assert "3 sessions behind" in info["findings"][0][2]


def test_weekend_after_a_friday_backup_is_current(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    # Day after Thanksgiving: early close 13:00 NY, settle 13:30 → 18:30 UTC.
    after_early_close = "2026-11-27T19:00:00+00:00"
    _write_record(paths, created_at=after_early_close, last_success_at=after_early_close)
    info = paper_backup_freshness(paths, last_closed="2026-11-27")
    assert info["status"] == "OK" and info["findings"] == [] and info["sessions_behind"] == 0
    assert info["last_success_session"] == "2026-11-27"


def test_failed_attempt_with_a_current_success_is_a_warning(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _write_record(
        paths,
        status="failed",
        created_at="2026-12-02T23:00:00+00:00",
        archive=None,
        files=None,
        message="disk full",
        last_success_at=WED_AFTER_CLOSE,
        last_success_archive=ARCHIVE,
    )
    info = paper_backup_freshness(paths, last_closed="2026-12-02")
    assert info["status"] == "WARNING" and info["sessions_behind"] == 0
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_failed"]
    assert "disk full" in info["findings"][0][2]
    rendered = render_paper_status({
        **build_paper_status(paths),
        "backup_freshness": info,
        "run_freshness": {},
        "active_alerts": [],
        "overall_status": "WARNING",
    })
    assert "is current with last closed session 2026-12-02, but the last attempt failed" in rendered


def test_failed_first_attempt_has_no_stale_finding(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _write_record(
        paths,
        status="failed",
        created_at=WED_AFTER_CLOSE,
        archive=None,
        files=None,
        message="nothing to back up",
        last_success_at=None,
        last_success_archive=None,
    )
    info = paper_backup_freshness(paths, last_closed="2026-12-03")
    assert info["sessions_behind"] == 0
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_failed"]
    assert "nothing to back up" in info["findings"][0][2]


def test_failed_and_stale_backup_emits_both_findings(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _write_record(
        paths,
        status="failed",
        created_at="2026-12-03T22:00:00+00:00",
        message="permission denied",
        last_success_at=WED_AFTER_CLOSE,
        last_success_archive=ARCHIVE,
    )
    info = paper_backup_freshness(paths, last_closed="2026-12-03")
    assert info["sessions_behind"] == 1
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_failed", "paper_backup_stale"]


def test_record_backup_result_preserves_last_success_on_failure(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    ok = record_backup_result(paths, "ok", archive=ARCHIVE, files=4, git_commit="abc123")
    assert ok["status"] == "ok" and ok["last_success_archive"] == ARCHIVE
    failed = record_backup_result(paths, "failed", message="disk full")
    assert failed["status"] == "failed"
    assert failed["last_success_archive"] == ARCHIVE
    assert failed["last_success_at"] == ok["last_success_at"]
    assert failed["message"] == "disk full"


def test_error_threshold_is_read_from_config(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _write_record(paths)
    info = paper_backup_freshness(
        paths,
        last_closed="2026-12-03",
        config={"paper_trading": {"stale_backup_severity": "WARNING", "stale_backup_error_after_sessions": 1}},
    )
    assert info["sessions_behind"] == 1 and info["status"] == "ERROR"
    assert info["findings"][0][0] == "ERROR"


def test_weekly_review_lists_a_stale_backup(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    _write_record(paths)
    review = build_weekly_review(paths, "2026-12-04", last_closed="2026-12-04")
    # Thu 12-03 and Fri 12-04 are two sessions behind Wednesday's backup.
    assert review["backup"]["sessions_behind"] == 2
    assert review["backup"]["status"] == "WARNING"
    text = render_weekly_review(review)
    assert "## Backup" in text and "paper_backup_stale" in text
