"""Restore swaps the whole paper account or puts the previous state back."""

import importlib.util
import os
from pathlib import Path

import pytest

from src.operations.paper_backup import (
    BackupError,
    create_backup,
    restore_backup,
    verify_backup,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["results/paper/", "data/paper/", "results/simulation/*"]


def _write(root: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def _tree(root: Path, *, ignore_backups: bool = False) -> dict[str, bytes | None]:
    tree: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if ignore_backups and (rel == "backups" or rel.startswith("backups/")):
            continue
        if path.is_symlink():
            tree[rel] = b"symlink:" + os.readlink(path).encode()
        elif path.is_dir():
            tree[rel] = None
        else:
            tree[rel] = path.read_bytes()
    return tree


@pytest.fixture
def accounts(tmp_path):
    src, root = tmp_path / "src", tmp_path / "root"
    _write(src, {
        "results/paper/ledger.csv": b"signal_date,nav_end\n2026-11-06,100000\n",
        "data/paper/price_data.csv": b"Date,AAA\n2026-11-06,10\n",
        "results/simulation/broker_state.json": b'{"cash": 100000}',
        "results/simulation/trades.csv": b"restored trades\n",
    })
    _write(root, {
        "results/paper/ledger.csv": b"signal_date,nav_end\n2026-11-07,95000\n",
        "results/paper/last_backup.json": b"{}",
        "results/paper/status.md": b"current status",
        "results/paper/runs/.staging-x/run.json": b"excluded from backup but still present",
        "data/paper/price_data.csv": b"Date,AAA\n2026-11-07,11\n",
        "results/simulation/broker_state.json": b'{"cash": 95000}',
        "results/simulation/old.csv": b"old top-level file",
        "results/simulation/multi_day/keep.csv": b"outside the account",
    })
    (root / "results/paper/empty").mkdir()
    (root / "results/simulation/link.json").symlink_to("broker_state.json")
    archive, _ = create_backup(tmp_path / "saved.tar.gz", sources=SOURCES, root=src)
    return src, root, archive


def _is_swap_move(src: Path, dst: Path, root: Path) -> bool:
    """Moves into or out of the root during a swap; not backup or extraction writes."""
    try:
        rel_src = src.relative_to(root).as_posix()
        rel_dst = dst.relative_to(root).as_posix()
    except ValueError:
        return False
    return (rel_src.startswith(".paper-restore-") or rel_dst.startswith(".paper-restore-previous-"))


def _fail_on_swap(monkeypatch, root: Path, *, step: int | None = None,
                  predicate=None, error: BaseException | None = None):
    real = os.replace
    calls: list[tuple[Path, Path]] = []
    failed = []

    def replace(src, dst, *args, **kwargs):
        a, b = Path(src), Path(dst)
        if _is_swap_move(a, b, root):
            calls.append((a, b))
            if not failed and ((step is not None and len(calls) == step)
                               or (predicate is not None and predicate(a, b))):
                failed.append((a, b))
                raise error if error is not None else OSError("simulated restore failure")
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    return calls, failed


def test_successful_restore_replaces_state_and_removes_temporary_folders(accounts, monkeypatch) -> None:
    src, root, archive = accounts
    calls, _ = _fail_on_swap(monkeypatch, root)
    restore_backup(archive, root=root, force=True)
    expected = _tree(src)
    actual = _tree(root, ignore_backups=True)
    del actual["results/simulation/multi_day"]
    del actual["results/simulation/multi_day/keep.csv"]
    assert actual == expected
    assert (root / "results/simulation/multi_day/keep.csv").read_bytes() == b"outside the account"
    assert not list(root.glob(".paper-restore-*"))
    assert len(calls) == 9  # every swap step is covered by the failure test below


@pytest.mark.parametrize("step", range(1, 10))
def test_failure_at_every_swap_step_restores_the_previous_state(accounts, monkeypatch, step) -> None:
    _, root, archive = accounts
    before = _tree(root)
    calls, failed = _fail_on_swap(monkeypatch, root, step=step)

    with pytest.raises(BackupError, match="previous paper state restored") as exc:
        restore_backup(archive, root=root, force=True)

    assert failed
    assert isinstance(exc.value.__cause__, OSError)
    assert _tree(root, ignore_backups=True) == before
    safety = list((root / "backups/paper").glob("pre-restore-*.tar.gz"))
    assert len(safety) == 1
    assert str(safety[0]) in str(exc.value)
    verify_backup(safety[0])

    monkeypatch.undo()
    restore_backup(archive, root=root, force=True)
    assert (root / "results/simulation/broker_state.json").read_bytes() == b'{"cash": 100000}'
    assert not list(root.glob(".paper-restore-*"))


@pytest.mark.parametrize("step", range(1, 5))
def test_failed_restore_into_empty_root_removes_newly_created_paths(accounts, tmp_path, monkeypatch, step) -> None:
    _, _, archive = accounts
    root = tmp_path / "empty"
    root.mkdir()
    _, failed = _fail_on_swap(monkeypatch, root, step=step)
    with pytest.raises(BackupError, match="previous paper state restored"):
        restore_backup(archive, root=root)
    assert failed
    assert _tree(root) == {}


def test_failed_restore_returns_previously_removed_sources(accounts, tmp_path, monkeypatch) -> None:
    """An archive missing some sources removes them; a later failure must bring them back."""
    _, root, _ = accounts
    partial = tmp_path / "partial"
    _write(partial, {"results/simulation/broker_state.json": b'{"cash": 1}'})
    archive, _ = create_backup(tmp_path / "partial.tar.gz", sources=SOURCES, root=partial)
    before = _tree(root)
    _fail_on_swap(
        monkeypatch, root,
        predicate=lambda a, b: b == root / "results/simulation/broker_state.json",
    )
    with pytest.raises(BackupError, match="previous paper state restored"):
        restore_backup(archive, root=root, force=True)
    assert _tree(root, ignore_backups=True) == before

    monkeypatch.undo()
    restore_backup(archive, root=root, force=True)
    assert not (root / "results/paper").exists()
    assert not (root / "data/paper").exists()
    assert (root / "results/simulation/broker_state.json").read_bytes() == b'{"cash": 1}'
    assert (root / "results/simulation/multi_day/keep.csv").exists()
    assert not list(root.glob(".paper-restore-*"))


@pytest.mark.parametrize("fail_second", [False, True])
def test_single_file_sources_are_restored_or_rolled_back(tmp_path, monkeypatch, fail_second) -> None:
    src, root = tmp_path / "src", tmp_path / "root"
    sources = ["custom/first.json", "nested/deep/second.json", "custom/absent.json"]
    _write(src, {"custom/first.json": b"new first", "nested/deep/second.json": b"new second"})
    _write(root, {"custom/first.json": b"old first", "custom/absent.json": b"old absent"})
    archive, _ = create_backup(tmp_path / "files.tar.gz", sources=sources, root=src)
    before = _tree(root)
    if fail_second:
        # The second file is the last installed file; fail after moving the first one.
        _fail_on_swap(monkeypatch, root, step=3)
        with pytest.raises(BackupError, match="previous paper state restored"):
            restore_backup(archive, root=root, force=True)
        assert _tree(root, ignore_backups=True) == before
    else:
        restore_backup(archive, root=root, force=True)
        assert (root / "custom/first.json").read_bytes() == b"new first"
        assert (root / "nested/deep/second.json").read_bytes() == b"new second"
        assert not (root / "custom/absent.json").exists()
        assert not list(root.glob(".paper-restore-*"))


def test_single_file_restore_failure_removes_created_parent_directories(tmp_path, monkeypatch) -> None:
    src, root = tmp_path / "src", tmp_path / "root"
    sources = ["nested/deep/first.json", "nested/deep/second.json"]
    _write(src, {"nested/deep/first.json": b"1", "nested/deep/second.json": b"2"})
    archive, _ = create_backup(tmp_path / "files.tar.gz", sources=sources, root=src)
    root.mkdir()
    _fail_on_swap(monkeypatch, root, step=2)
    with pytest.raises(BackupError, match="previous paper state restored"):
        restore_backup(archive, root=root)
    assert _tree(root) == {}


def test_interrupted_restore_rolls_back_and_propagates_interrupt(accounts, monkeypatch) -> None:
    _, root, archive = accounts
    before = _tree(root)
    _fail_on_swap(
        monkeypatch, root,
        predicate=lambda a, b: b == root / "data/paper",
        error=KeyboardInterrupt(),
    )
    with pytest.raises(KeyboardInterrupt):
        restore_backup(archive, root=root, force=True)
    assert _tree(root, ignore_backups=True) == before


def test_interrupt_just_after_a_move_is_also_rolled_back(accounts, monkeypatch) -> None:
    _, root, archive = accounts
    before = _tree(root)
    real = os.replace

    def replace(src, dst):
        real(src, dst)
        if (Path(dst) == root / "data/paper" and ".paper-restore-" in str(src)
                and ".paper-restore-previous-" not in str(src)):
            raise KeyboardInterrupt()

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        restore_backup(archive, root=root, force=True)
    assert _tree(root, ignore_backups=True) == before


def test_failed_rollback_keeps_previous_state_and_safety_backup(accounts, monkeypatch) -> None:
    _, root, archive = accounts
    real = os.replace

    def replace(src, dst):
        if Path(dst) == root / "data/paper":
            raise OSError("simulated install or rollback failure")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(BackupError, match="rollback incomplete") as exc:
        restore_backup(archive, root=root, force=True)

    kept = list(root.glob(".paper-restore-previous-*"))
    assert len(kept) == 1
    assert list(root.glob(".paper-restore-*")) == kept
    saved = list(kept[0].rglob("price_data.csv"))
    assert len(saved) == 1
    assert saved[0].read_bytes() == b"Date,AAA\n2026-11-07,11\n"
    safety = list((root / "backups/paper").glob("pre-restore-*.tar.gz"))
    assert len(safety) == 1
    assert str(kept[0]) in str(exc.value)
    assert str(safety[0]) in str(exc.value)
    verify_backup(safety[0])
    # Other sources were still rolled back.
    assert (root / "results/paper/status.md").read_bytes() == b"current status"


def _cli():
    spec = importlib.util.spec_from_file_location("paper_backup_rollback_cli", ROOT / "scripts/paper_backup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_reports_rolled_back_restore_and_keeps_status_and_record(accounts, monkeypatch, capsys) -> None:
    _, root, archive = accounts
    before = _tree(root)
    _fail_on_swap(monkeypatch, root, predicate=lambda a, b: b == root / "results/simulation/trades.csv")
    cli = _cli()
    assert cli.main(["restore", str(archive), "--force", "--root", str(root)]) == 1
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err
    assert "previous paper state restored" in captured.err
    assert "Restored " not in captured.out
    after = _tree(root, ignore_backups=True)
    after = {k: v for k, v in after.items()
             if k != "results/operations" and not k.startswith("results/operations/")}
    assert after == before
    assert not (root / "results/operations/paper_daily.lock").exists()
