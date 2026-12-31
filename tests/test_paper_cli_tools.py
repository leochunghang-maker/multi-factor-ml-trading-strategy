"""CLI tests for scripts/paper_status.py and scripts/paper_weekly_review.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import paper_status as paper_status_cli
from scripts import paper_weekly_review as paper_weekly_review_cli
from src.config import PAPER_OPS_DIR
from src.operations.paper_ops import PaperOpsPaths, record_workflow_failure, write_json_atomic


def _seed_completed_run(paths: PaperOpsPaths, signal_date: str) -> None:
    run_dir = paths.run_dir(signal_date)
    write_json_atomic(run_dir / "run.json", {"signal_date": signal_date, "status": "COMPLETED"})


def test_paper_ops_paths_for_root(tmp_path: Path) -> None:
    assert PaperOpsPaths.for_root(None) == PaperOpsPaths.default()
    assert PaperOpsPaths.for_root(tmp_path) == PaperOpsPaths(tmp_path / PAPER_OPS_DIR)


def test_paper_status_cli_default_writes_under_root(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    rc = paper_status_cli.main(["--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "# Paper Account Status (simulated)" in out
    assert "Written to " in out
    assert paths.status_md.is_file()
    assert paths.status_json.is_file()
    payload = json.loads(paths.status_json.read_text())
    assert payload["overall_status"] == "OK"
    assert payload["completed_runs"] == 0


def test_paper_status_cli_no_write_leaves_disk_untouched(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    rc = paper_status_cli.main(["--root", str(tmp_path), "--no-write"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "# Paper Account Status (simulated)" in out
    assert "Written to " not in out
    assert not paths.status_md.exists()
    assert not paths.status_json.exists()


def test_paper_status_cli_json_stdout_is_valid_json(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    rc = paper_status_cli.main(["--root", str(tmp_path), "--no-write", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["overall_status"] == "OK"
    assert payload["paper_dir"] == str(paths.root)
    assert not paths.status_json.exists()


def test_paper_status_cli_strict_exits_one_on_error(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    record_workflow_failure(paths, step="Data refresh", message="network timeout", log=lambda _: None)

    rc_default = paper_status_cli.main(["--root", str(tmp_path), "--no-write", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_default == 0
    assert payload["overall_status"] == "ERROR"

    rc_strict = paper_status_cli.main(["--root", str(tmp_path), "--no-write", "--strict", "--json"])
    payload_strict = json.loads(capsys.readouterr().out)
    assert rc_strict == 1
    assert payload_strict["overall_status"] == "ERROR"


def test_paper_weekly_review_cli_default_writes_and_backfills_under_root(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    _seed_completed_run(paths, "2026-10-19")  # ISO week 2026-W43

    rc = paper_weekly_review_cli.main(["--root", str(tmp_path), "--week-of", "2026-10-30"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "# Paper Account Weekly Review 2026-W44 (simulated)" in out
    assert "Written to " in out
    assert "Rewrote 1 earlier weekly review(s): 2026-W43" in out
    assert (paths.reviews / "weekly-2026-W44.md").is_file()
    assert (paths.reviews / "weekly-2026-W44.json").is_file()
    assert (paths.reviews / "weekly-2026-W43.md").is_file()
    assert (paths.reviews / "weekly-2026-W43.json").is_file()


def test_paper_weekly_review_cli_no_write_leaves_disk_untouched(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    _seed_completed_run(paths, "2026-10-19")

    rc = paper_weekly_review_cli.main(["--root", str(tmp_path), "--week-of", "2026-10-30", "--no-write"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "# Paper Account Weekly Review 2026-W44 (simulated)" in out
    assert "Written to " not in out
    assert not paths.reviews.exists()


def test_paper_weekly_review_cli_json_stdout_is_valid_json(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    rc = paper_weekly_review_cli.main(
        ["--root", str(tmp_path), "--week-of", "2026-10-30", "--no-write", "--json"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["week"] == "2026-W44"
    assert payload["start"] == "2026-10-26"
    assert payload["end"] == "2026-11-01"
    assert not paths.reviews.exists()


def test_paper_weekly_review_cli_invalid_week_of_exits_one(tmp_path: Path, capsys) -> None:
    paths = PaperOpsPaths.for_root(tmp_path)
    rc = paper_weekly_review_cli.main(["--root", str(tmp_path), "--week-of", "not-a-date", "--no-write"])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "invalid --week-of" in captured.err
    assert not paths.reviews.exists()
