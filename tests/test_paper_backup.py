"""Backup / verify / restore of the paper account (temp dirs only)."""

import io
import json
import tarfile
from pathlib import Path

import pytest

from src.operations.paper_backup import (
    MANIFEST_NAME,
    BackupError,
    collect_files,
    create_backup,
    prune_backups,
    record_backup_result,
    restore_backup,
    verify_backup,
)
from src.operations.run_lock import RunLock

SOURCES = ["results/paper/", "data/paper/", "results/simulation/*"]


def _make_state(root: Path, nav: str = "100000") -> dict[str, bytes]:
    files = {
        "results/paper/ledger.csv": f"signal_date,nav_end\n2026-11-06,{nav}\n".encode(),
        "results/paper/runs/2026-11-06/run.json": b'{"status": "COMPLETED"}',
        "data/paper/price_data.csv": b"Date,AAA\n2026-11-06,10\n",
        "results/simulation/broker_state.json": f'{{"cash": {nav}}}'.encode(),
        "results/simulation/multi_day/keep.csv": b"not part of the paper account\n",
        "results/paper/runs/.staging-2026-11-07-x/run.json": b"in flight",
    }
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    return files


def _snapshot(root: Path) -> dict[str, bytes]:
    return {name: path.read_bytes() for name, path in collect_files(SOURCES, root).items()}


def test_backup_round_trip_into_empty_root(tmp_path) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    _make_state(src)
    archive, manifest = create_backup(tmp_path / "b.tar.gz", sources=SOURCES, root=src)
    assert set(manifest["files"]) == {
        "results/paper/ledger.csv", "results/paper/runs/2026-11-06/run.json",
        "data/paper/price_data.csv", "results/simulation/broker_state.json",
    }  # staging folders and nested multi_day/ are excluded
    assert verify_backup(archive)["files"] == manifest["files"]
    dst.mkdir()
    result = restore_backup(archive, root=dst)
    assert result["restored_files"] == 4 and result["safety_backup"] is None
    assert _snapshot(dst) == _snapshot(src)


def test_backup_refuses_existing_output_without_force(tmp_path) -> None:
    _make_state(tmp_path)
    out = tmp_path / "b.tar.gz"
    create_backup(out, sources=SOURCES, root=tmp_path)
    with pytest.raises(BackupError, match="already exists"):
        create_backup(out, sources=SOURCES, root=tmp_path)
    create_backup(out, sources=SOURCES, root=tmp_path, force=True)


def test_restore_refuses_overwrite_then_force_saves_safety_backup(tmp_path) -> None:
    _make_state(tmp_path, nav="100000")
    archive, _ = create_backup(tmp_path / "old.tar.gz", sources=SOURCES, root=tmp_path)
    old = _snapshot(tmp_path)
    _make_state(tmp_path, nav="95000")
    (tmp_path / "results/paper/runs/2026-11-07").mkdir()
    (tmp_path / "results/paper/runs/2026-11-07/run.json").write_text("{}")
    newer = _snapshot(tmp_path)

    with pytest.raises(BackupError, match="refusing to overwrite"):
        restore_backup(archive, root=tmp_path)
    assert _snapshot(tmp_path) == newer  # untouched

    result = restore_backup(archive, root=tmp_path, force=True, safety_backup_dir=tmp_path / "safety")
    assert _snapshot(tmp_path) == old
    assert not (tmp_path / "results/paper/runs/2026-11-07").exists()
    assert (tmp_path / "results/simulation/multi_day/keep.csv").exists()  # outside the account
    safety = Path(result["safety_backup"])
    assert set(verify_backup(safety)["files"]) == set(newer)


def _rewrite_archive(src: Path, dst: Path, mutate) -> None:
    with tarfile.open(src, "r:gz") as tin, tarfile.open(dst, "w:gz") as tout:
        for m in tin.getmembers():
            data = tin.extractfile(m).read()
            m, data = mutate(m, data)
            if m is None:
                continue
            m.size = len(data)
            tout.addfile(m, io.BytesIO(data))


def test_verify_detects_tampering_missing_files_and_unsafe_paths(tmp_path) -> None:
    _make_state(tmp_path)
    archive, _ = create_backup(tmp_path / "b.tar.gz", sources=SOURCES, root=tmp_path)

    def tamper(m, data):
        return m, (data + b"x" if m.name == "results/simulation/broker_state.json" else data)

    def drop(m, data):
        return (None, data) if m.name == "data/paper/price_data.csv" else (m, data)

    def traverse(m, data):
        if m.name == "results/paper/ledger.csv":
            m.name = "results/paper/../../etc/ledger.csv"
        return m, data

    def extra(m, data):
        if m.name == MANIFEST_NAME:
            manifest = json.loads(data)
            manifest["files"]["../evil"] = {"sha256": "0", "size": 1}
            return m, json.dumps(manifest).encode()
        return m, data

    for mutate, pattern in [(tamper, "hash mismatch"), (drop, "missing from the archive"),
                            (traverse, "unsafe or out-of-scope"), (extra, "missing from the archive")]:
        bad = tmp_path / f"bad-{mutate.__name__}.tar.gz"
        _rewrite_archive(archive, bad, mutate)
        with pytest.raises(BackupError, match=pattern):
            verify_backup(bad)
        with pytest.raises(BackupError):
            restore_backup(bad, root=tmp_path / "fresh")
        assert not (tmp_path / "fresh" / "results").exists()

    (tmp_path / "junk.tar.gz").write_bytes(b"not an archive")
    with pytest.raises(BackupError, match="not a readable"):
        verify_backup(tmp_path / "junk.tar.gz")


def test_backup_with_nothing_to_save_fails(tmp_path) -> None:
    with pytest.raises(BackupError, match="nothing to back up"):
        create_backup(tmp_path / "b.tar.gz", sources=SOURCES, root=tmp_path)


def _load_script(name: str):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hold_lock(monkeypatch, lock_path: Path):
    """Point the shared paper lock at ``lock_path`` and return a live holder."""
    import src.operations.paper_daily as paper_daily

    real = paper_daily.paper_lock
    monkeypatch.setattr(
        paper_daily, "paper_lock",
        lambda settings=None, log=print: real({**(settings or paper_daily.daily_settings()),
                                               "lock_path": str(lock_path)}, log=log),
    )
    return RunLock(lock_path).acquire()


def test_restore_cli_repoints_the_backup_record(tmp_path) -> None:
    from src.operations.paper_ops import PaperOpsPaths

    root = tmp_path / "repo"
    _make_state(root)
    paths = PaperOpsPaths(root / "results/paper")
    older, _ = create_backup(root / "backups/paper/older.tar.gz", sources=SOURCES, root=root)
    record_backup_result(paths, "ok", archive=older)
    newer, manifest = create_backup(root / "backups/paper/newer.tar.gz", sources=SOURCES, root=root)

    cli = _load_script("paper_backup.py")
    # --root keeps the restore (and its safety backup) inside tmp_path, not the checkout.
    assert cli.main(["restore", str(newer), "--force", "--root", str(root)]) == 0
    record = json.loads(paths.last_backup.read_text())
    assert Path(record["last_success_archive"]) == newer
    assert record["last_success_at"] == manifest["created_at"]


def test_backup_and_restore_cli_respect_the_paper_lock(tmp_path, monkeypatch) -> None:
    from src.operations.paper_alerts import read_alerts
    from src.operations.paper_daily import LOCKED_EXIT_CODE
    from src.operations.paper_ops import PaperOpsPaths

    root = tmp_path / "repo"
    _make_state(root)
    paths = PaperOpsPaths(root / "results/paper")
    archive, _ = create_backup(root / "backups/paper/a.tar.gz", sources=SOURCES, root=root)
    before = _snapshot(root)

    cli = _load_script("paper_backup.py")
    holder = _hold_lock(monkeypatch, tmp_path / "daily.lock")
    try:
        assert cli.main(["backup", "--out", str(root / "backups/paper/b.tar.gz"), "--root", str(root)]) == LOCKED_EXIT_CODE
        assert cli.main(["restore", str(archive), "--force", "--root", str(root)]) == LOCKED_EXIT_CODE
        assert cli.main(["verify", str(archive)]) == 0  # read-only: no lock needed
    finally:
        holder.release()
    assert not (root / "backups/paper/b.tar.gz").exists()
    after = _snapshot(root)
    # The refused commands only record a run_blocked alert and refresh the status summary.
    bookkeeping = {"results/paper/alerts.jsonl", "results/paper/status.json", "results/paper/status.md"}
    assert {k: v for k, v in after.items() if k not in bookkeeping} == before
    assert [a["details"]["command"] for a in read_alerts(paths)] == ["backup", "restore"]

    assert cli.main(["backup", "--out", str(root / "backups/paper/b.tar.gz"), "--root", str(root)]) == 0
    assert (root / "backups/paper/b.tar.gz").exists()
    assert not (tmp_path / "daily.lock").exists()


def test_paper_data_cli_respects_the_paper_lock(tmp_path, monkeypatch, capsys) -> None:
    import src.data_loader as data_loader
    from src.operations.paper_daily import LOCKED_EXIT_CODE

    def must_not_run(*args, **kwargs):
        raise AssertionError("paper data must not be refreshed while the lock is held")

    monkeypatch.setattr(data_loader, "refresh_paper_data", must_not_run)
    monkeypatch.setattr(data_loader, "seed_paper_data_from_research", must_not_run)
    # The run_blocked alert and status refresh must land in tmp_path, not the checkout.
    import src.operations.paper_ops as paper_ops

    monkeypatch.setattr(paper_ops.PaperOpsPaths, "default",
                        classmethod(lambda cls: paper_ops.PaperOpsPaths(tmp_path / "results" / "paper")))
    holder = _hold_lock(monkeypatch, tmp_path / "daily.lock")
    try:
        assert data_loader.main(["--paper"]) == LOCKED_EXIT_CODE
        assert data_loader.main(["--paper", "--seed-from-research"]) == LOCKED_EXIT_CODE
    finally:
        holder.release()
    assert "Not starting" in capsys.readouterr().out
    alerts = (tmp_path / "results" / "paper" / "alerts.jsonl").read_text().splitlines()
    assert len(alerts) == 2 and all('"run_blocked"' in line for line in alerts)


def test_list_describes_each_archive_and_flags_invalid_ones(tmp_path, capsys) -> None:
    """`list` used to print only names, which do not say which state an archive holds."""
    root = tmp_path / "repo"
    _make_state(root)
    (root / "results/paper/journal.csv").write_text(
        "signal_date,nav_end\n2026-11-05,100000\n2026-11-06,99990\n"
    )
    (root / "data/paper/price_data.csv").write_text("Date,AAA,BBB\n2026-11-06,10,20\n")
    full, _ = create_backup(root / "backups/paper/paper-daily-20261109T171338Z.tar.gz",
                            sources=SOURCES, root=root)
    # A safety copy of a different, smaller state (no journal), as left by the old test leak.
    other = tmp_path / "other"
    _make_state(other)
    small, _ = create_backup(root / "backups/paper/pre-restore-20261209T170630Z-48af39.tar.gz",
                             sources=SOURCES, root=other)
    broken = root / "backups/paper/paper-backup-broken.tar.gz"
    broken.write_bytes(b"not a tar archive")
    before = {p: p.read_bytes() for p in (root / "backups/paper").iterdir()}

    cli = _load_script("paper_backup.py")
    assert cli.main(["list", "--root", str(root)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith("(Comparison with the current paper state")
    lines = lines[:-1]  # trailing note on what the current-state comparison covers
    assert len(lines) == 3
    by_name = {Path(line.split("  ")[0]).name: line for line in lines}
    assert "OK" in by_name[full.name] and "journal through 2026-11-06" in by_name[full.name]
    assert "5 files" in by_name[full.name] and "2 price columns" in by_name[full.name]
    assert "4 files" in by_name[small.name] and "1 price column" in by_name[small.name]
    assert "no journal; ledger through 2026-11-06" in by_name[small.name]
    assert by_name[broken.name].split("  ", 1)[1].startswith("INVALID:")
    # Listing is read-only.
    assert {p: p.read_bytes() for p in (root / "backups/paper").iterdir()} == before
    assert not (root / "results/paper/last_backup.json").exists()


def test_list_with_no_archives_says_so(tmp_path, capsys) -> None:
    cli = _load_script("paper_backup.py")
    assert cli.main(["list", "--root", str(tmp_path)]) == 0
    assert "No backups under backups/paper/." in capsys.readouterr().out


def test_list_compares_each_archive_with_the_current_state(tmp_path, capsys) -> None:
    """Two archives can look alike by date and columns; `list` says which holds the current state."""
    root = tmp_path / "repo"
    _make_state(root)
    (root / "results/paper/journal.csv").write_text("signal_date,nav_end\n2026-11-06,99990\n")
    (root / "results/paper/status.md").write_text("# status at backup time\n")
    same, _ = create_backup(root / "backups/paper/paper-daily-20261109T171338Z.tar.gz",
                            sources=SOURCES, root=root)
    other = tmp_path / "other"
    _make_state(other)
    dummy, _ = create_backup(root / "backups/paper/pre-restore-20261209T170630Z-48af39.tar.gz",
                             sources=SOURCES, root=other)
    # Later, only the regenerated status view and the backup record change on disk.
    (root / "results/paper/status.md").write_text("# status rewritten later\n")
    (root / "results/paper/last_backup.json").write_text('{"status": "ok"}')
    # One account file changes after the backup.
    (root / "results/simulation/broker_state.json").write_text('{"cash": 99999}')
    before_archives = {p: p.read_bytes() for p in (root / "backups/paper").iterdir()}

    cli = _load_script("paper_backup.py")
    assert cli.main(["list", "--root", str(root)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    by_name = {Path(line.split("  ")[0]).name: line for line in lines if "  " in line}
    assert by_name[same.name].endswith("[differs from current state: 1 changed]")
    assert "differs from current state" in by_name[dummy.name]

    # Restore the account file: the archive is the current state again, although the
    # status view and backup record differ.
    (root / "results/simulation/broker_state.json").write_text('{"cash": 100000}')
    assert cli.main(["list", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    by_name = {Path(line.split("  ")[0]).name: line for line in out.strip().splitlines() if "  " in line}
    assert by_name[same.name].endswith("[same as current state]")
    assert by_name[dummy.name].endswith("]") and "differs from current state" in by_name[dummy.name]
    assert "leaves out" in out.splitlines()[-1]

    # Listing is read-only.
    assert {p: p.read_bytes() for p in (root / "backups/paper").iterdir()} == before_archives
    assert (root / "results/paper/status.md").read_text() == "# status rewritten later\n"


def test_list_without_current_state_says_so(tmp_path, capsys) -> None:
    src = tmp_path / "src"
    _make_state(src)
    root = tmp_path / "empty"
    archive, _ = create_backup(root / "backups/paper/paper-backup-x.tar.gz", sources=SOURCES, root=src)
    cli = _load_script("paper_backup.py")
    assert cli.main(["list", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert archive.name in out and "[no current paper state to compare]" in out


def _other_state(root: Path) -> None:
    """A different, smaller account (as in the pre-restore-* copies of the dummy test state)."""
    _make_state(root, nav="1")
    (root / "data/paper/price_data.csv").write_text("Date,AAA\n2026-11-06,11\n")


def test_restore_refusal_says_how_the_archive_compares(tmp_path) -> None:
    root = tmp_path / "repo"
    _make_state(root)
    same, _ = create_backup(root / "backups/paper/same.tar.gz", sources=SOURCES, root=root)
    other = tmp_path / "other"
    _other_state(other)
    dummy, _ = create_backup(root / "backups/paper/dummy.tar.gz", sources=SOURCES, root=other)
    # Only a regenerated status view changes: still the same paper state.
    (root / "results/paper/status.md").write_text("# status rewritten later\n")
    before = _snapshot(root)

    with pytest.raises(BackupError, match="refusing to overwrite.*the archive holds a different paper state: "):
        restore_backup(dummy, root=root)
    with pytest.raises(BackupError, match="refusing to overwrite.*the archive holds the same paper state as the current state"):
        restore_backup(same, root=root)
    assert _snapshot(root) == before  # the refusal changes nothing


def test_forced_restore_reports_the_replaced_state(tmp_path) -> None:
    root = tmp_path / "repo"
    _make_state(root)
    same, _ = create_backup(root / "backups/paper/same.tar.gz", sources=SOURCES, root=root)
    other = tmp_path / "other"
    _other_state(other)
    dummy, _ = create_backup(root / "backups/paper/dummy.tar.gz", sources=SOURCES, root=other)

    result = restore_backup(dummy, root=root, force=True)
    assert result["previous_state_comparison"].startswith("differs from current state")
    assert result["safety_backup"]
    # Restoring the safety copy brings the account back; it differs from the dummy state now on disk.
    back = restore_backup(result["safety_backup"], root=root, force=True)
    assert back["previous_state_comparison"].startswith("differs from current state")
    again = restore_backup(same, root=root, force=True)
    assert again["previous_state_comparison"] == "same as current state"

    empty = tmp_path / "empty"
    empty.mkdir()
    assert restore_backup(same, root=empty)["previous_state_comparison"] == "no current paper state to compare"


def test_restore_cli_warns_when_the_archive_held_a_different_state(tmp_path, capsys) -> None:
    root = tmp_path / "repo"
    _make_state(root)
    same, _ = create_backup(root / "backups/paper/same.tar.gz", sources=SOURCES, root=root)
    other = tmp_path / "other"
    _other_state(other)
    dummy, _ = create_backup(root / "backups/paper/dummy.tar.gz", sources=SOURCES, root=other)
    cli = _load_script("paper_backup.py")

    assert cli.main(["restore", str(dummy), "--root", str(root)]) == 1
    assert "the archive holds a different paper state:" in capsys.readouterr().err

    assert cli.main(["restore", str(dummy), "--force", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "Previous state saved to" in out
    assert "WARNING: the restored archive differed from the replaced state:" in out
    assert "restore the safety backup above" in out

    assert cli.main(["restore", str(dummy), "--force", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "WARNING" not in out
    assert "The restored archive held the same paper state as the one it replaced." in out
    assert same.exists()


def test_restore_cli_refreshes_paper_status(tmp_path, capsys) -> None:
    root = tmp_path / "repo"
    _make_state(root)
    stale_md = "# stale pre-backup status\n"
    stale_json = '{"overall_status": "STALE_SENTINEL"}'
    (root / "results/paper/status.md").write_text(stale_md)
    (root / "results/paper/status.json").write_text(stale_json)
    archive, _ = create_backup(root / "backups/paper/paper-backup-20261223T000000Z.tar.gz", sources=SOURCES, root=root)
    cli = _load_script("paper_backup.py")

    assert cli.main(["restore", str(archive), "--force", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "Paper status refreshed:" in out

    # Status views were regenerated from the restored state + repointed last_backup.json,
    # rather than leaving the pre-backup snapshot from inside the archive on disk.
    refreshed_md = (root / "results/paper/status.md").read_text()
    refreshed_json = json.loads((root / "results/paper/status.json").read_text())
    assert refreshed_md != stale_md and "# Paper Account Status" in refreshed_md
    assert refreshed_json["overall_status"] != "STALE_SENTINEL"
    assert refreshed_json["backup_freshness"]["last_success_archive"] == str(archive)
    assert refreshed_json["backup_freshness"]["archive_verified"] is True

    # Refreshing status views does not alter the state comparison in `list`.
    assert cli.main(["list", "--root", str(root)]) == 0
    list_out = capsys.readouterr().out
    lines = [line for line in list_out.splitlines() if archive.name in line]
    assert len(lines) == 1 and lines[0].endswith("[same as current state]")


def test_restore_cli_refusal_does_not_rewrite_paper_status(tmp_path, capsys) -> None:
    root = tmp_path / "repo"
    _make_state(root)
    archive, _ = create_backup(root / "backups/paper/paper-backup-20261223T000000Z.tar.gz", sources=SOURCES, root=root)
    sentinel_md = "# untouched status\n"
    sentinel_json = '{"overall_status": "UNTOUCHED"}'
    (root / "results/paper/status.md").write_text(sentinel_md)
    (root / "results/paper/status.json").write_text(sentinel_json)
    cli = _load_script("paper_backup.py")

    assert cli.main(["restore", str(archive), "--root", str(root)]) == 1
    _ = capsys.readouterr()
    assert (root / "results/paper/status.md").read_text() == sentinel_md
    assert (root / "results/paper/status.json").read_text() == sentinel_json


def test_prune_backups_dry_run_and_protected_archive(tmp_path) -> None:
    for stamp in ("20261101T000000Z", "20261102T000000Z", "20261103T000000Z", "20261104T000000Z"):
        (tmp_path / f"pre-restore-{stamp}-aaaaaa.tar.gz").write_bytes(b"x")
    untouched = tmp_path / "paper-daily-20261101T000000Z.tar.gz"
    untouched.write_bytes(b"y")
    protected = tmp_path / "pre-restore-20261101T000000Z-aaaaaa.tar.gz"

    preview = prune_backups(tmp_path, keep=1, prefix="pre-restore-", protected=[protected], dry_run=True)
    assert [p.name for p in preview] == [
        "pre-restore-20261102T000000Z-aaaaaa.tar.gz",
        "pre-restore-20261103T000000Z-aaaaaa.tar.gz",
    ]
    assert all(p.exists() for p in preview)

    removed = prune_backups(tmp_path, keep=1, prefix="pre-restore-", protected=[protected])
    assert removed == preview
    assert protected.exists()
    assert (tmp_path / "pre-restore-20261104T000000Z-aaaaaa.tar.gz").exists()
    assert untouched.exists()
    assert not any(p.exists() for p in removed)


def test_prune_cli_dry_run_then_delete_and_protect_recorded_backup(tmp_path, capsys) -> None:
    from src.operations.paper_ops import PaperOpsPaths

    root = tmp_path / "repo"
    _make_state(root)
    bdir = root / "backups/paper"
    bdir.mkdir(parents=True)
    pre = [bdir / f"pre-restore-2026120{i}T000000Z-00000{i}.tar.gz" for i in range(1, 5)]
    for p in pre:
        p.write_bytes(b"dummy")
    daily = bdir / "paper-daily-20261109T000000Z.tar.gz"
    daily.write_bytes(b"daily")

    # Record the oldest pre-restore archive in last_backup.json so prune must protect it.
    paths = PaperOpsPaths(root / "results/paper")
    record_backup_result(paths, "ok", archive=pre[0], files=4)

    cli = _load_script("paper_backup.py")
    assert cli.main(["prune", "--kind", "pre-restore", "--keep", "1", "--dry-run", "--root", str(root)]) == 0
    dry_out = capsys.readouterr().out
    assert "Dry run: would delete 2 archive(s)" in dry_out
    assert pre[1].name in dry_out and pre[2].name in dry_out
    assert "Protected (referenced by last_backup.json, not deleted):" in dry_out
    assert pre[0].name in dry_out
    assert all(p.exists() for p in pre)

    assert cli.main(["prune", "--kind", "pre-restore", "--keep", "1", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "Pruned 2 archive(s)" in out
    assert pre[0].exists() and pre[3].exists() and daily.exists()
    assert not pre[1].exists() and not pre[2].exists()

    # Second run has nothing left to delete (only newest + protected remain).
    assert cli.main(["prune", "--kind", "pre-restore", "--keep", "1", "--root", str(root)]) == 0
    again = capsys.readouterr().out
    assert "Nothing to prune" in again
    assert "Protected (referenced by last_backup.json, not deleted):" in again


def test_prune_cli_rejects_keep_below_one(tmp_path, capsys) -> None:
    root = tmp_path / "repo"
    bdir = root / "backups/paper"
    bdir.mkdir(parents=True)
    archive = bdir / "paper-daily-20261109T000000Z.tar.gz"
    archive.write_bytes(b"x")
    cli = _load_script("paper_backup.py")

    assert cli.main(["prune", "--keep", "0", "--root", str(root)]) == 1
    assert "keep must be at least 1" in capsys.readouterr().err
    assert archive.exists()


def test_prune_cli_respects_lock_except_dry_run(tmp_path, capsys) -> None:
    from src.operations.paper_daily import LOCKED_EXIT_CODE

    root = tmp_path / "repo"
    _make_state(root)
    bdir = root / "backups/paper"
    bdir.mkdir(parents=True)
    a1 = bdir / "pre-restore-20261201T000000Z-aaaaaa.tar.gz"
    a2 = bdir / "pre-restore-20261202T000000Z-bbbbbb.tar.gz"
    a1.write_bytes(b"1")
    a2.write_bytes(b"2")
    cli = _load_script("paper_backup.py")

    lock_path = Path(cli.lock_settings_for_root(str(root))["lock_path"])
    with RunLock(lock_path):
        assert cli.main(["prune", "--kind", "pre-restore", "--keep", "1", "--root", str(root)]) == LOCKED_EXIT_CODE
        _ = capsys.readouterr()
        assert a1.exists() and a2.exists()

        # --dry-run is read-only and does not take the paper run lock.
        assert cli.main(["prune", "--kind", "pre-restore", "--keep", "1", "--dry-run", "--root", str(root)]) == 0
        assert a1.name in capsys.readouterr().out
        assert a1.exists() and a2.exists()
