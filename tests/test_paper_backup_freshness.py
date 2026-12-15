"""Paper-backup freshness: a failed, stale, missing or corrupt backup is visible in status, health and the weekly review."""

from __future__ import annotations

import json
from pathlib import Path

from src.operations.paper_backup import create_backup, paper_backup_freshness, record_backup_result
from src.operations.paper_ops import PaperOpsPaths, paper_health_findings
from src.operations.paper_review import build_weekly_review, render_weekly_review
from src.operations.paper_status import build_paper_status, render_paper_status


WED_AFTER_CLOSE = "2026-12-02T22:00:00+00:00"  # Wednesday 17:00 New York


def _valid_archive(tmp_path: Path, rel: str = "backups/paper/paper-daily-20261202T220000Z.tar.gz") -> Path:
    payload = tmp_path / "acct" / "state.txt"
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_text("ok")
    out = tmp_path / rel
    archive, _ = create_backup(out, sources=["acct/"], root=tmp_path, force=True)
    return archive.resolve()


def _write_record(paths: PaperOpsPaths, archive: str | Path | None = None, **fields) -> dict:
    paths.root.mkdir(parents=True, exist_ok=True)
    archive_s = str(archive) if archive is not None else None
    payload = {
        "status": "ok",
        "created_at": WED_AFTER_CLOSE,
        "archive": archive_s,
        "files": 3,
        "message": None,
        "git_commit": None,
        "last_success_at": WED_AFTER_CLOSE,
        "last_success_archive": archive_s,
    }
    payload.update(fields)
    paths.last_backup.write_text(json.dumps(payload))
    return payload


def test_no_backup_record_is_silent(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=tmp_path)
    assert info["status"] == "NONE" and info["findings"] == []
    assert info["last_closed_session"] == "2026-12-02"
    assert info["archive_exists"] is None and info["archive_verified"] is None
    assert paper_health_findings(paths, last_closed="2026-12-02") == []


def test_current_backup_is_ok(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    _write_record(paths, archive)
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=tmp_path)
    assert info["status"] == "OK" and info["sessions_behind"] == 0 and info["findings"] == []
    assert info["last_success_session"] == "2026-12-02"
    assert info["archive_exists"] is True and info["archive_verified"] is True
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


def test_relative_archive_is_resolved_from_root(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    rel = "backups/paper/paper-daily-relative.tar.gz"
    _valid_archive(tmp_path, rel)
    _write_record(paths, rel)
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=tmp_path)
    assert info["status"] == "OK" and info["findings"] == []
    assert info["archive_verified"] is True
    assert info["resolved_archive"].endswith(rel)


def test_one_missed_backup_session_is_a_warning(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    _write_record(paths, archive)
    info = paper_backup_freshness(paths, last_closed="2026-12-03", root=tmp_path)
    assert info["status"] == "WARNING" and info["sessions_behind"] == 1
    assert info["last_success_session"] == "2026-12-02"
    assert info["archive_verified"] is True
    severity, check, message = info["findings"][0]
    assert (severity, check) == ("WARNING", "paper_backup_stale")
    assert "1 session behind" in message and "2026-12-03" in message
    # health findings go through default cwd; use the absolute archive path so they still verify.
    assert ("WARNING", "paper_backup_stale") in [
        (s, c) for s, c, _ in paper_health_findings(paths, last_closed="2026-12-03")
    ]
    from src.operations.paper_alerts import read_alerts

    assert read_alerts(paths) == []


def test_three_missed_backup_sessions_are_an_error(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    # Wednesday 11-25 after the close; through 2026-12-01: Fri 27, Mon 30, Tue 12-01.
    after_wed = "2026-11-25T22:00:00+00:00"
    _write_record(paths, archive, created_at=after_wed, last_success_at=after_wed)
    info = paper_backup_freshness(paths, last_closed="2026-12-01", root=tmp_path)
    assert info["sessions_behind"] == 3
    assert info["status"] == "ERROR" and info["findings"][0][0] == "ERROR"
    assert info["findings"][0][1] == "paper_backup_stale"
    assert "3 sessions behind" in info["findings"][0][2]


def test_weekend_after_a_friday_backup_is_current(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    # Day after Thanksgiving: early close 13:00 NY, settle 13:30 → 18:30 UTC.
    after_early_close = "2026-11-27T19:00:00+00:00"
    _write_record(paths, archive, created_at=after_early_close, last_success_at=after_early_close)
    info = paper_backup_freshness(paths, last_closed="2026-11-27", root=tmp_path)
    assert info["status"] == "OK" and info["findings"] == [] and info["sessions_behind"] == 0
    assert info["last_success_session"] == "2026-11-27"


def test_failed_attempt_with_a_current_success_is_a_warning(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    _write_record(
        paths,
        archive,
        status="failed",
        created_at="2026-12-02T23:00:00+00:00",
        files=None,
        message="disk full",
    )
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=tmp_path)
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
        None,
        status="failed",
        created_at=WED_AFTER_CLOSE,
        files=None,
        message="nothing to back up",
        last_success_at=None,
        last_success_archive=None,
    )
    info = paper_backup_freshness(paths, last_closed="2026-12-03", root=tmp_path)
    assert info["sessions_behind"] == 0
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_failed"]
    assert "nothing to back up" in info["findings"][0][2]
    assert info["archive_exists"] is None


def test_failed_and_stale_backup_emits_both_findings(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    _write_record(
        paths,
        archive,
        status="failed",
        created_at="2026-12-03T22:00:00+00:00",
        message="permission denied",
    )
    info = paper_backup_freshness(paths, last_closed="2026-12-03", root=tmp_path)
    assert info["sessions_behind"] == 1
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_failed", "paper_backup_stale"]


def test_missing_success_archive_is_an_error(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    missing = tmp_path / "backups/paper/paper-daily-missing.tar.gz"
    _write_record(paths, missing)
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=tmp_path)
    assert info["status"] == "ERROR" and info["sessions_behind"] == 0
    assert info["archive_exists"] is False and info["archive_verified"] is False
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_missing"]
    assert "not a recoverable snapshot" in info["findings"][0][2]
    assert ("ERROR", "paper_backup_missing") in [
        (s, c) for s, c, _ in paper_health_findings(paths, last_closed="2026-12-02")
    ]
    from src.operations.paper_alerts import read_alerts

    assert read_alerts(paths) == []
    rendered = render_paper_status({
        **build_paper_status(paths),
        "backup_freshness": info,
        "run_freshness": {},
        "active_alerts": [{"severity": s, "check": c, "message": m} for s, c, m in info["findings"]],
        "overall_status": "ERROR",
    })
    assert "is missing" in rendered and "last closed session is 2026-12-02" in rendered
    assert "is current with last closed session" not in rendered


def test_corrupt_success_archive_is_an_error(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    archive.write_bytes(b"not a tar.gz archive")
    _write_record(paths, archive)
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=tmp_path)
    assert info["status"] == "ERROR" and info["sessions_behind"] == 0
    assert info["archive_exists"] is True and info["archive_verified"] is False
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_corrupt"]
    assert "failed verification" in info["findings"][0][2]
    rendered = render_paper_status({
        **build_paper_status(paths),
        "backup_freshness": info,
        "run_freshness": {},
        "active_alerts": [{"severity": s, "check": c, "message": m} for s, c, m in info["findings"]],
        "overall_status": "ERROR",
    })
    assert "failed integrity verification" in rendered
    from src.operations.paper_alerts import read_alerts

    assert read_alerts(paths) == []


def test_missing_and_stale_backup_emits_both_findings(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    missing = tmp_path / "backups/paper/paper-daily-gone.tar.gz"
    _write_record(paths, missing)
    info = paper_backup_freshness(paths, last_closed="2026-12-03", root=tmp_path)
    assert info["sessions_behind"] == 1
    assert [c for _, c, _ in info["findings"]] == ["paper_backup_missing", "paper_backup_stale"]
    assert info["status"] == "ERROR"


def test_record_backup_result_preserves_last_success_on_failure(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = str(tmp_path / "backups/paper/paper-daily-20261202T220000Z.tar.gz")
    ok = record_backup_result(paths, "ok", archive=archive, files=4, git_commit="abc123")
    assert ok["status"] == "ok" and ok["last_success_archive"] == archive
    failed = record_backup_result(paths, "failed", message="disk full")
    assert failed["status"] == "failed"
    assert failed["last_success_archive"] == archive
    assert failed["last_success_at"] == ok["last_success_at"]
    assert failed["message"] == "disk full"


def test_error_threshold_is_read_from_config(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    _write_record(paths, archive)
    info = paper_backup_freshness(
        paths,
        last_closed="2026-12-03",
        config={"paper_trading": {"stale_backup_severity": "WARNING", "stale_backup_error_after_sessions": 1}},
        root=tmp_path,
    )
    assert info["sessions_behind"] == 1 and info["status"] == "ERROR"
    assert info["findings"][0][0] == "ERROR"
    assert info["findings"][0][1] == "paper_backup_stale"


def test_weekly_review_lists_a_stale_backup(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    archive = _valid_archive(tmp_path)
    _write_record(paths, archive)
    review = build_weekly_review(paths, "2026-12-04", last_closed="2026-12-04")
    # Thu 12-03 and Fri 12-04 are two sessions behind Wednesday's backup.
    assert review["backup"]["sessions_behind"] == 2
    assert review["backup"]["status"] == "WARNING"
    assert review["backup"]["archive_verified"] is True
    text = render_weekly_review(review)
    assert "## Backup" in text and "paper_backup_stale" in text


def test_weekly_review_lists_a_missing_backup(tmp_path: Path) -> None:
    paths = PaperOpsPaths(tmp_path / "paper")
    missing = tmp_path / "backups/paper/paper-daily-missing.tar.gz"
    _write_record(paths, missing)
    review = build_weekly_review(paths, "2026-12-02", last_closed="2026-12-02")
    assert review["backup"]["status"] == "ERROR"
    text = render_weekly_review(review)
    assert "## Backup" in text and "paper_backup_missing" in text


def test_restore_record_points_at_the_restored_archive(tmp_path: Path) -> None:
    """A restore brings back the older last_backup.json inside the archive; the record is repointed."""
    from src.operations.paper_backup import record_restored_backup, restore_backup

    root = tmp_path / "repo"
    paths = PaperOpsPaths(root / "results/paper")
    paths.root.mkdir(parents=True)
    (paths.root / "ledger.csv").write_text("signal_date\n2026-11-06\n")

    # Older backup, recorded as the last success at the time.
    older, _ = create_backup(root / "backups/paper/paper-daily-20200101T000000Z.tar.gz",
                             sources=["results/paper/"], root=root)
    record_backup_result(paths, "ok", archive=older)
    # Newer backup: its embedded last_backup.json still names the older archive.
    newer, manifest = create_backup(root / "backups/paper/paper-daily-20261202T220000Z.tar.gz",
                                    sources=["results/paper/"], root=root)

    result = restore_backup(newer, root=root, force=True)
    embedded = json.loads(paths.last_backup.read_text())
    assert Path(embedded["last_success_archive"]) == older

    record_restored_backup(paths, newer, result)
    updated = json.loads(paths.last_backup.read_text())
    assert updated["status"] == "ok"
    assert Path(updated["last_success_archive"]) == newer
    assert updated["last_success_at"] == manifest["created_at"]


def _account(root: Path) -> PaperOpsPaths:
    paths = PaperOpsPaths(root / "results/paper")
    paths.root.mkdir(parents=True, exist_ok=True)
    (paths.root / "ledger.csv").write_text("signal_date\n2026-11-06\n")
    return paths


def test_archives_without_a_backup_record_are_a_warning(tmp_path: Path) -> None:
    """Archives exist but last_backup.json does not: freshness used to be silently skipped."""
    root = tmp_path / "repo"
    paths = _account(root)
    archive, _ = create_backup(root / "backups/paper/paper-daily-20261109T171338Z.tar.gz",
                               sources=["results/paper/"], root=root)
    assert not paths.last_backup.exists()

    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=root)
    assert info["status"] == "WARNING"
    assert [c for _s, c, _m in info["findings"]] == ["paper_backup_unrecorded"]
    assert info["findings"][0][0] == "WARNING"
    assert info["unrecorded_archives"] == [str(archive)]
    # The archive is listed, not adopted as the recorded recover point.
    assert info["last_success_archive"] is None and not paths.last_backup.exists()

    checks = [c for _s, c, _m in paper_health_findings(paths, last_closed="2026-12-02")]
    # health resolves the backup folder from the paper directory, not the working directory
    assert "paper_backup_unrecorded" in checks

    rendered = render_paper_status({
        **build_paper_status(paths),
        "backup_freshness": info,
        "run_freshness": {},
    })
    assert "- Backup freshness: no backup record, but 1 archive exist" in rendered
    assert "paper_backup_unrecorded" in rendered

    review = build_weekly_review(paths, "2026-12-02", last_closed="2026-12-02")
    assert "paper_backup_unrecorded" in render_weekly_review(review)


def test_no_record_and_no_archives_stays_silent(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    paths = _account(root)
    (root / "backups/paper").mkdir(parents=True)
    (root / "backups/paper/notes.txt").write_text("not an archive")
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=root)
    assert info["status"] == "NONE" and info["findings"] == []


def test_unreadable_backup_record_is_a_warning(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    paths = _account(root)
    paths.last_backup.write_text("{not json")
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=root)
    assert info["status"] == "WARNING"
    assert [c for _s, c, _m in info["findings"]] == ["paper_backup_record_unreadable"]
    assert paths.last_backup.read_text() == "{not json"


def test_recorded_backup_is_unaffected_by_other_archives(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    paths = _account(root)
    archive, _ = create_backup(root / "backups/paper/paper-daily-20261202T220000Z.tar.gz",
                               sources=["results/paper/"], root=root)
    record_backup_result(paths, "ok", archive=archive, recorded_at=WED_AFTER_CLOSE)
    create_backup(root / "backups/paper/pre-restore-20261203T000000Z-abcdef.tar.gz",
                  sources=["results/paper/"], root=root)
    info = paper_backup_freshness(paths, last_closed="2026-12-02", root=root)
    assert info["status"] == "OK" and info["findings"] == []
