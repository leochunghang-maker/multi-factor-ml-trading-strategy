"""Backup / verify / restore of the simulated paper account (local files only).

A backup is a ``.tar.gz`` holding ``BACKUP_MANIFEST.json`` plus every file of:

- ``results/paper/``       run snapshots, ledger, journal, alerts, status
- ``data/paper/``          paper market data + its manifest
- ``results/simulation/``  top-level simulated broker state files (broker_state.json,
                           trade history, snapshots ...). Needed for continuity: the
                           next run reconciles its starting state against the last
                           run's end state, so restoring results/paper/ without the
                           broker state would be flagged as a mismatch.

The manifest records the SHA-256 and size of each file. ``verify`` checks the
archive against it (and refuses absolute paths, ``..``, links and members that
are not listed). ``restore`` verifies first, refuses to overwrite existing state
unless ``force=True`` (then it saves a safety backup of the current state
first), extracts into a staging folder, re-checks every hash, and only then
swaps the folders into place. The previous state is kept aside until every
source is installed and is put back if the swap fails.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import pandas as pd

BACKUP_FORMAT = 1
MANIFEST_NAME = "BACKUP_MANIFEST.json"
DEFAULT_BACKUP_DIR = "backups/paper"


class BackupError(RuntimeError):
    """The archive is invalid, or a restore would overwrite state without --force."""


def default_sources() -> list[str]:
    """Directories (trailing ``/``) and files that make up the paper account."""
    from src.config import PAPER_OPS_DIR
    from src.data.paths import DataPaths

    return [f"{PAPER_OPS_DIR}/", f"{DataPaths.paper().root}/", "results/simulation/*"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _skip(rel: PurePosixPath) -> bool:
    # In-flight staging folders and temp files are not part of a consistent state.
    return any(p.startswith((".staging-", ".replaced-")) or p.endswith((".tmp", ".restore")) for p in rel.parts)


def collect_files(sources: list[str], root: str | Path = ".") -> dict[str, Path]:
    """Map archive name (posix, relative to root) -> file path for every source."""
    root = Path(root)
    files: dict[str, Path] = {}
    for source in sources:
        if source.endswith("/*"):
            base = root / source[:-2]
            candidates = sorted(p for p in base.glob("*") if p.is_file()) if base.exists() else []
        elif source.endswith("/"):
            base = root / source.rstrip("/")
            candidates = sorted(p for p in base.rglob("*") if p.is_file()) if base.exists() else []
        else:
            candidates = [root / source] if (root / source).is_file() else []
        for path in candidates:
            try:
                rel = PurePosixPath(path.relative_to(root).as_posix())
            except ValueError as exc:
                raise BackupError(f"{path} is outside {root}; back up a paper dir inside the repo") from exc
            if not _skip(rel) and not path.is_symlink():
                files[str(rel)] = path
    return files


def _git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def default_backup_path(root: str | Path = ".") -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(root) / DEFAULT_BACKUP_DIR / f"paper-backup-{stamp}.tar.gz"


def create_backup(
    out: str | Path | None = None,
    sources: list[str] | None = None,
    root: str | Path = ".",
    force: bool = False,
) -> tuple[Path, dict[str, Any]]:
    root = Path(root)
    sources = sources or default_sources()
    out = Path(out) if out else default_backup_path(root)
    if out.exists() and not force:
        raise BackupError(f"{out} already exists; pass --force to overwrite it")
    files = collect_files(sources, root)
    if not files:
        raise BackupError(f"nothing to back up under {', '.join(sources)}")
    manifest = {
        "format": BACKUP_FORMAT,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(root),
        "sources": sources,
        "files": {name: {"sha256": _sha256(p), "size": p.stat().st_size} for name, p in files.items()},
        "note": "Simulated paper-trading state only; restore with scripts/paper_backup.py restore.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex}.tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        payload = json.dumps(manifest, indent=2, sort_keys=True).encode()
        info = tarfile.TarInfo(MANIFEST_NAME)
        info.size = len(payload)
        info.mtime = int(datetime.now(UTC).timestamp())
        tar.addfile(info, io.BytesIO(payload))
        for name, path in files.items():
            tar.add(path, arcname=name, recursive=False)
    verify_backup(tmp)
    os.replace(tmp, out)
    return out, manifest


def _safe_name(name: str) -> bool:
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and name not in ("", ".")


def _covered(name: str, sources: list[str]) -> bool:
    for source in sources:
        if source.endswith("/*") and str(PurePosixPath(name).parent) == source[:-2]:
            return True
        if source.endswith("/") and name.startswith(source):
            return True
        if name == source:
            return True
    return False


def verify_backup(archive: str | Path) -> dict[str, Any]:
    """Return the manifest if every member is safe, listed and matches its hash."""
    archive = Path(archive)
    if not archive.is_file():
        raise BackupError(f"{archive} not found")
    try:
        tar = tarfile.open(archive, "r:gz")
    except (tarfile.TarError, OSError) as exc:
        raise BackupError(f"{archive} is not a readable .tar.gz: {exc}") from exc
    with tar:
        try:
            member = tar.getmember(MANIFEST_NAME)
            manifest = json.loads(tar.extractfile(member).read())
        except (KeyError, json.JSONDecodeError, AttributeError) as exc:
            raise BackupError(f"{archive} has no valid {MANIFEST_NAME}") from exc
        if manifest.get("format") != BACKUP_FORMAT:
            raise BackupError(f"unsupported backup format {manifest.get('format')!r}")
        recorded = manifest.get("files") or {}
        sources = list(manifest.get("sources") or [])
        seen = set()
        for m in tar.getmembers():
            if m.name == MANIFEST_NAME:
                continue
            if not m.isfile():
                raise BackupError(f"unexpected non-file member {m.name!r}")
            if not _safe_name(m.name) or not _covered(m.name, sources):
                raise BackupError(f"unsafe or out-of-scope member path {m.name!r}")
            if m.name not in recorded:
                raise BackupError(f"member {m.name!r} is not listed in the manifest")
            digest = hashlib.sha256(tar.extractfile(m).read()).hexdigest()
            if digest != recorded[m.name]["sha256"]:
                raise BackupError(f"hash mismatch for {m.name!r}: archive is corrupt or was modified")
            seen.add(m.name)
        missing = sorted(set(recorded) - seen)
        if missing:
            raise BackupError(f"manifest lists files missing from the archive: {', '.join(missing[:5])}")
    return manifest


def _existing_state(sources: list[str], root: Path) -> list[str]:
    return sorted(collect_files(sources, root))


class _RollbackIncomplete(BackupError):
    pass


def _swap_restored_state(
    root: Path,
    staging: Path,
    previous: Path,
    sources: list[str],
    safety: Path | None,
) -> None:
    """Install staged state, keeping the previous state until every source is installed.

    Whole directories for "dir/" sources, top-level files for "dir/*". On failure
    the installed state is removed and the previous state is moved back in reverse
    order. A failed swap raises BackupError.
    """
    undo: list[tuple[str, Path, Path | None]] = []

    def present(path: Path) -> bool:
        return path.exists() or path.is_symlink()

    def make_parents(directory: Path) -> None:
        missing: list[Path] = []
        current = directory
        while not current.exists() and current != current.parent:
            missing.append(current)
            current = current.parent
        try:
            directory.mkdir(parents=True, exist_ok=True)
        finally:
            for created in reversed(missing):
                if created.is_dir():
                    undo.append(("directory", created, None))

    def set_aside(target: Path) -> None:
        try:
            relative = target.relative_to(root)
        except ValueError:
            relative = Path(target.name)
        saved = previous / str(len(undo)) / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(target, saved)
        finally:
            if present(saved):
                undo.append(("saved", target, saved))

    def install(incoming: Path, target: Path) -> None:
        make_parents(target.parent)
        try:
            os.replace(incoming, target)
        finally:
            if not present(incoming) and present(target):
                undo.append(("installed", target, incoming))

    def remove_file(target: Path) -> None:
        if target.is_dir() and not target.is_symlink():
            target.unlink()  # preserve the original error for a file path occupied by a directory
        set_aside(target)

    try:
        for source in sources:
            if source.endswith("/"):
                target = root / source.rstrip("/")
                incoming = staging / source.rstrip("/")
                if target.exists():
                    if target.is_symlink() or not target.is_dir():
                        shutil.rmtree(target)  # preserve the original error; never removes a non-directory
                    else:
                        set_aside(target)
                if incoming.exists():
                    install(incoming, target)
            elif source.endswith("/*"):
                base = root / source[:-2]
                for old in (sorted(p for p in base.glob("*") if p.is_file()) if base.exists() else []):
                    remove_file(old)
                incoming = staging / source[:-2]
                if incoming.exists():
                    make_parents(base)
                    for f in sorted(p for p in incoming.glob("*") if p.is_file()):
                        install(f, base / f.name)
            else:
                incoming = staging / source
                target = root / source
                if target.exists():
                    remove_file(target)
                if incoming.exists():
                    install(incoming, target)
    except BaseException as exc:
        failures: list[str] = []
        for kind, target, other in reversed(undo):
            try:
                if kind == "installed":
                    assert other is not None
                    other.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(target, other)
                elif kind == "saved":
                    assert other is not None
                    if present(target):
                        raise OSError(f"{target} is still occupied")
                    os.replace(other, target)
                elif kind == "directory":
                    target.rmdir()
            except BaseException as rollback_exc:
                failures.append(f"{target}: {rollback_exc}")
        if failures:
            safety_note = f"; safety backup: {safety}" if safety is not None else ""
            saved_note = f"; previous state kept in {previous}" if previous.exists() else ""
            raise _RollbackIncomplete(
                f"restore failed while installing the archive: {exc}; rollback incomplete "
                f"({'; '.join(failures)}){saved_note}{safety_note}"
            ) from exc
        shutil.rmtree(previous, ignore_errors=True)
        if not isinstance(exc, Exception):
            raise
        safety_note = f"; safety backup: {safety}" if safety is not None else ""
        raise BackupError(
            f"restore failed while installing the archive: {exc}; previous paper state restored{safety_note}"
        ) from exc


def restore_backup(
    archive: str | Path,
    root: str | Path = ".",
    force: bool = False,
    safety_backup_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify, then replace the paper state with the archive's content.

    Without ``force`` any existing file under the archive's sources aborts the
    restore. With ``force`` the current state is first saved as a safety backup.

    Before anything is written, the archive is compared with the paper state on
    disk (the same SHA-256 comparison ``list`` shows, see
    ``compare_with_current_state``). The phrase is returned as
    ``previous_state_comparison`` and, when the restore is refused without
    ``force``, appended to the error, so a forced restore of a different state
    (for example a ``pre-restore-*`` safety copy of another account) is visible
    at the moment it happens. The comparison never blocks a restore: replacing
    the current state with an older or different one can be intended.

    The previous state stays in a hidden sibling folder until every source has
    been installed. If installing any source fails, that previous state is
    restored; if the rollback itself fails, the folder is kept for recovery.
    """
    root = Path(root)
    manifest = verify_backup(archive)
    sources = list(manifest["sources"])
    existing = _existing_state(sources, root)
    safety = None
    previous = compare_with_current_state({
        "state_in_archive": _archive_state_files(manifest),
        "current_state": current_state_files(root, sources),
    })
    if existing:
        if not force:
            compared = f"; {describe_against_current_state(previous)}" if previous else ""
            raise BackupError(
                f"refusing to overwrite {len(existing)} existing paper-state file(s) "
                f"(e.g. {existing[0]}); pass --force to replace them (a safety backup is taken first)"
                f"{compared}"
            )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target_dir = Path(safety_backup_dir) if safety_backup_dir else root / DEFAULT_BACKUP_DIR
        safety, _ = create_backup(target_dir / f"pre-restore-{stamp}-{uuid.uuid4().hex[:6]}.tar.gz",
                                  sources=sources, root=root)

    restore_id = uuid.uuid4().hex
    staging = root / f".paper-restore-{restore_id}"
    previous_dir = root / f".paper-restore-previous-{restore_id}"
    keep_previous = False
    staging.mkdir(parents=True)
    try:
        with tarfile.open(archive, "r:gz") as tar:
            for m in tar.getmembers():
                if m.name == MANIFEST_NAME:
                    continue
                dest = staging / m.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
        for name, meta in manifest["files"].items():
            if _sha256(staging / name) != meta["sha256"]:
                raise BackupError(f"hash mismatch after extraction for {name!r}; nothing was changed")

        _swap_restored_state(root, staging, previous_dir, sources, safety)
    except _RollbackIncomplete:
        keep_previous = True  # it still holds state that could not be moved back
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if not keep_previous:
            shutil.rmtree(previous_dir, ignore_errors=True)
    return {"restored_files": len(manifest["files"]), "created_at": manifest.get("created_at"),
            "git_commit": manifest.get("git_commit"), "safety_backup": str(safety) if safety else None,
            "previous_state_comparison": previous}


def record_restored_backup(paths, archive: str | Path, result: dict[str, Any]) -> dict[str, Any]:
    """Point ``last_backup.json`` at the archive a restore just installed.

    The archive holds the ``last_backup.json`` of the moment it was written, which
    describes an *earlier* backup (or none). After a restore, status and health
    would otherwise judge backup freshness by that older record and could report a
    stale or missing backup right after a good archive was restored. The restored
    archive exists and was verified (``restore_backup`` verifies it first), so it is the
    recoverable snapshot of the restored state. Its own ``created_at`` is the
    success time, so restoring an old archive still reads as stale.
    The caller must hold the paper run lock, as the restore command does.
    """
    return record_backup_result(
        paths,
        "ok",
        archive=archive,
        files=result.get("restored_files"),
        git_commit=result.get("git_commit"),
        recorded_at=result.get("created_at"),
    )


def list_backups(root: str | Path = ".") -> list[Path]:
    base = Path(root) / DEFAULT_BACKUP_DIR
    return sorted(base.glob("*.tar.gz")) if base.exists() else []


JOURNAL_MEMBER = "results/paper/journal.csv"
LEDGER_MEMBER = "results/paper/ledger.csv"
PRICES_MEMBER = "data/paper/price_data.csv"


def _last_signal_date(tar: tarfile.TarFile, member: str) -> str | None:
    """Latest ``signal_date`` in a CSV member of an opened archive (None if absent)."""
    import csv

    try:
        raw = tar.extractfile(member).read().decode("utf-8", errors="replace")
    except KeyError:
        return None
    dates = [row["signal_date"] for row in csv.DictReader(io.StringIO(raw)) if row.get("signal_date")]
    return max(dates) if dates else None


def describe_backup(archive: str | Path, root: str | Path | None = None) -> dict[str, Any]:
    """Read-only summary of one archive for ``paper_backup.py list``.

    ``list`` used to print only file names. On a checkout whose ``backups/paper/``
    also holds ``pre-restore-*`` safety copies of a different (for example test)
    state, the names do not say which archive holds the real account, and the
    newest name can be such a copy. The summary verifies the archive (SHA-256
    manifest) and reports the manifest's ``created_at``, the file count and the
    latest journal (or ledger) signal date and the number of price columns, so
    archives can be told apart before a restore. Nothing is extracted or written.

    When ``root`` is given, ``state_in_archive`` and ``current_state`` hold the
    SHA-256 of each paper-state file in the archive and on disk now (leaving out
    the status views and the backup record, see ``STATUS_EXCLUDED_MEMBERS``), so
    the listing can say whether the archive is the current state.
    """
    archive = Path(archive)
    info: dict[str, Any] = {
        "archive": str(archive),
        "verified": False,
        "created_at": None,
        "files": None,
        "last_signal_date": None,
        "journal": None,
        "price_columns": None,
        "error": None,
        "state_in_archive": None,
        "current_state": None,
    }
    try:
        manifest = verify_backup(archive)
    except BackupError as exc:
        info["error"] = str(exc)
        return info
    info["verified"] = True
    info["created_at"] = manifest.get("created_at")
    info["files"] = len(manifest.get("files") or {})
    try:
        with tarfile.open(archive, "r:gz") as tar:
            names = set(tar.getnames())
            if JOURNAL_MEMBER in names:
                info["journal"] = True
                info["last_signal_date"] = _last_signal_date(tar, JOURNAL_MEMBER)
            else:
                info["journal"] = False
                if LEDGER_MEMBER in names:
                    info["last_signal_date"] = _last_signal_date(tar, LEDGER_MEMBER)
            if PRICES_MEMBER in names:
                header = tar.extractfile(PRICES_MEMBER).readline().decode("utf-8", errors="replace")
                info["price_columns"] = max(len([c for c in header.strip().split(",") if c]) - 1, 0)
            info["state_in_archive"] = _archive_state_files(manifest)
    except (tarfile.TarError, OSError) as exc:  # pragma: no cover - verified above
        info["error"] = str(exc)
        return info
    if root is not None and info["state_in_archive"] is not None:
        info["current_state"] = current_state_files(root, list(manifest.get("sources") or []))
    return info


BACKUP_RECORD_MEMBER = "results/paper/last_backup.json"
STATUS_EXCLUDED_MEMBERS = frozenset((
    "results/paper/status.json",
    "results/paper/status.md",
    BACKUP_RECORD_MEMBER,
))


def _is_state_member(name: str) -> bool:
    """Paper-state files compared with the current state (status views and record left out)."""
    return name not in STATUS_EXCLUDED_MEMBERS


def _archive_state_files(manifest: dict[str, Any]) -> dict[str, str]:
    return {name: meta["sha256"] for name, meta in (manifest.get("files") or {}).items()
            if _is_state_member(name)}


def current_state_files(root: str | Path, sources: list[str] | None = None) -> dict[str, str]:
    """SHA-256 of the paper-state files on disk under ``root`` (read-only)."""
    files = collect_files(sources or default_sources(), root)
    return {name: _sha256(path) for name, path in files.items() if _is_state_member(name)}


def describe_against_current_state(comparison: str) -> str:
    """``compare_with_current_state`` phrase as a sentence about the archive (for restore messages)."""
    if comparison == "same as current state":
        return "the archive holds the same paper state as the current state"
    if comparison.startswith("differs from current state"):
        return "the archive " + comparison.replace("differs from current state", "holds a different paper state",
                                                    1).replace("only in current state", "only in the current state")
    return comparison  # "no current paper state to compare"


def compare_with_current_state(info: dict[str, Any]) -> str | None:
    """Short phrase comparing a verified archive with the current paper state."""
    archived, current = info.get("state_in_archive"), info.get("current_state")
    if archived is None or current is None:
        return None
    if not current:
        return "no current paper state to compare"
    changed = sorted(n for n in archived.keys() & current.keys() if archived[n] != current[n])
    only_archive = sorted(archived.keys() - current.keys())
    only_current = sorted(current.keys() - archived.keys())
    if not (changed or only_archive or only_current):
        return "same as current state"
    parts = []
    if changed:
        parts.append(f"{len(changed)} changed")
    if only_archive:
        parts.append(f"{len(only_archive)} only in archive")
    if only_current:
        parts.append(f"{len(only_current)} only in current state")
    return "differs from current state: " + ", ".join(parts)


def format_backup_listing(archives: list[Path], root: str | Path | None = None) -> str:
    """One line per archive: path, integrity, created time, files, latest signal date.

    With ``root``, each line also says whether the archive's paper state is the
    current state under ``root`` (status views and backup record not compared).
    """
    lines = []
    for archive in archives:
        info = describe_backup(archive, root=root)
        if not info["verified"]:
            lines.append(f"{info['archive']}  INVALID: {info['error']}")
            continue
        if info["journal"]:
            journal = f"journal through {info['last_signal_date'] or 'n/a'}"
        elif info["last_signal_date"]:
            journal = f"no journal; ledger through {info['last_signal_date']}"
        else:
            journal = "no journal"
        prices = ""
        if info["price_columns"] is not None:
            noun = "price column" if info["price_columns"] == 1 else "price columns"
            prices = f"  {info['price_columns']} {noun}"
        comparison = compare_with_current_state(info)
        suffix = f"  [{comparison}]" if comparison else ""
        lines.append(
            f"{info['archive']}  OK  created {info['created_at'] or 'unknown'}  "
            f"{info['files']} files  {journal}{prices}{suffix}"
        )
    if root is not None and lines:
        lines.append(
            "(Comparison with the current paper state uses SHA-256 of each state file and leaves out "
            "the regenerated status views results/paper/status.json and status.md, and the backup "
            "record results/paper/last_backup.json.)"
        )
    return "\n".join(lines)


BACKUP_PREFIXES: dict[str, str] = {
    "daily": "paper-daily-",
    "manual": "paper-backup-",
    "pre-restore": "pre-restore-",
}


def protected_backup_paths(paths, root: str | Path = ".") -> set[Path]:
    """Resolved archive path(s) referenced by ``results/paper/last_backup.json``."""
    record = _read_backup_record(paths)
    if not record:
        return set()
    protected: set[Path] = set()
    for key in ("last_success_archive", "archive"):
        value = record.get(key)
        if value and (key == "last_success_archive" or record.get("status") == "ok"):
            protected.add(resolve_backup_archive(value, root, paths).resolve())
    return protected


def prune_backups(
    directory: str | Path,
    keep: int,
    prefix: str = "paper-daily-",
    *,
    protected: Iterable[str | Path] | None = None,
    dry_run: bool = False,
) -> list[Path]:
    """Delete all but the newest ``keep`` archives named ``<prefix>*.tar.gz`` (others untouched).

    Any path in ``protected`` (matched by resolved path) is skipped even when it
    falls outside the newest ``keep`` archives, so pruning cannot delete the
    archive currently referenced by ``results/paper/last_backup.json``. With
    ``dry_run=True``, returns the candidate paths without deleting anything.
    """
    if keep < 1:
        raise ValueError("keep must be at least 1")
    archives = sorted(Path(directory).glob(f"{prefix}*.tar.gz")) if Path(directory).exists() else []
    candidates = archives[:-keep] if len(archives) > keep else []
    protected_resolved = {Path(p).resolve() for p in (protected or ())}
    removed = [p for p in candidates if p.resolve() not in protected_resolved]
    if not dry_run:
        for path in removed:
            path.unlink()
    return removed


DEFAULT_BACKUP_FRESHNESS = {
    "stale_backup_severity": "WARNING",
    "stale_backup_error_after_sessions": 3,
}


def backup_freshness_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Backup freshness knobs from ``paper_trading`` (fixed a priori, not tuned)."""
    if config is None:
        from src.operations.configuration import load_platform_config

        config = load_platform_config()
    return {**DEFAULT_BACKUP_FRESHNESS, **(config.get("paper_trading") or {})}


def backup_record_path(paths) -> Path:
    return Path(paths.root) / "last_backup.json"


def _read_backup_record(paths) -> dict[str, Any] | None:
    path = backup_record_path(paths)
    try:
        payload = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _record_state(paths) -> str:
    """``missing``, ``unreadable`` (present but not a JSON object) or ``present``."""
    path = backup_record_path(paths)
    if not path.exists():
        return "missing"
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return "unreadable"
    return "present" if isinstance(payload, dict) else "unreadable"


def backup_dir_for(paths, root: str | Path = ".") -> Path:
    """``backups/paper`` of the checkout that holds ``paths`` (``results/paper``).

    The default layout keeps the paper state at ``<checkout>/results/paper``, so the
    checkout is two levels up, which also works when the command or the dashboard
    runs from another working directory. Any other layout (tests use
    ``<tmp>/paper``) looks for ``backups/paper`` next to the paper directory, so a
    temporary account never picks up the checkout's own archives through ``root``.
    """
    ops = Path(paths.root)
    if ops.name == "paper" and ops.parent.name == "results":
        return ops.parent.parent / DEFAULT_BACKUP_DIR
    return ops.parent / DEFAULT_BACKUP_DIR


def unrecorded_backup_archives(paths, root: str | Path = ".") -> list[Path]:
    """Archives under the checkout's ``backups/paper/`` (read-only listing)."""
    base = backup_dir_for(paths, root)
    return sorted(base.glob("*.tar.gz")) if base.is_dir() else []


def record_backup_result(
    paths,
    status: str,
    *,
    archive: str | Path | None = None,
    message: str | None = None,
    files: int | None = None,
    git_commit: str | None = None,
    recorded_at: str | None = None,
) -> dict[str, Any]:
    """Record the latest operational backup attempt under ``results/paper/last_backup.json``.

    A successful record keeps ``last_success_at`` / ``last_success_archive``.
    A failed attempt preserves the previous successful archive so freshness
    can still measure how far the last good backup has lagged.
    ``recorded_at`` overrides the attempt timestamp; a restore uses the restored
    archive's own creation time so freshness reflects the age of that snapshot.
    """
    from src.operations.paper_ops import write_json_atomic

    if status not in {"ok", "failed"}:
        raise ValueError(f"unknown backup record status {status!r}")
    previous = _read_backup_record(paths) or {}
    now = recorded_at or datetime.now(UTC).isoformat(timespec="seconds")
    archive_s = str(archive) if archive is not None else None
    if status == "ok":
        last_success_at, last_success_archive = now, archive_s
    else:
        last_success_at = previous.get("last_success_at")
        last_success_archive = previous.get("last_success_archive")
    payload: dict[str, Any] = {
        "status": status,
        "created_at": now,
        "archive": archive_s,
        "files": files,
        "message": message,
        "git_commit": git_commit,
        "last_success_at": last_success_at,
        "last_success_archive": last_success_archive,
    }
    write_json_atomic(backup_record_path(paths), payload)
    return payload



def resolve_backup_archive(
    archive: str | Path,
    root: str | Path = ".",
    paths=None,
) -> Path:
    """Resolve a recorded archive path against ``root`` (repo root by default).

    Absolute paths are used as-is. A relative path is first tried under
    ``root`` (the working directory when status is run from the repo, as
    ``make paper-status`` does). If that file is missing and ``paths`` is the
    default ``results/paper`` layout, also try the repo root inferred as
    ``paths.root/../..``.
    """
    path = Path(archive)
    if path.is_absolute():
        return path
    root_path = Path(root)
    candidate = root_path / path
    if candidate.is_file():
        return candidate
    if paths is not None:
        inferred = Path(paths.root).resolve().parent.parent / path
        if inferred.is_file():
            return inferred
    return candidate


def inspect_backup_archive(
    archive: str | Path,
    root: str | Path = ".",
    paths=None,
) -> dict[str, Any]:
    """Check that a recorded archive still exists and passes ``verify_backup``."""
    path = resolve_backup_archive(archive, root, paths)
    if not path.is_file():
        return {"path": path, "exists": False, "verified": False, "error": f"{path} not found"}
    try:
        verify_backup(path)
    except BackupError as exc:
        return {"path": path, "exists": True, "verified": False, "error": str(exc)}
    return {"path": path, "exists": True, "verified": True, "error": None}


def paper_backup_freshness(
    paths=None,
    *,
    last_closed=None,
    config: dict[str, Any] | None = None,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Compare the last successful paper backup with the last closed NYSE session.

    No record and no archive under ``backups/paper/`` (backup system never used
    on this machine) is silent. No record while archives exist is a WARNING
    (``paper_backup_unrecorded``), and an unreadable record is a WARNING
    (``paper_backup_record_unreadable``). A failed
    last attempt is a WARNING (``paper_backup_failed``). One or two sessions
    since the last good backup use ``stale_backup_severity`` (default WARNING);
    three or more (``stale_backup_error_after_sessions``, fixed a priori as
    more than half a five-session week without a good archive) is ERROR so
    ``paper-status --strict`` fails. A recorded last successful archive that is
    missing (``paper_backup_missing``) or fails ``verify_backup``
    (``paper_backup_corrupt``) is an ERROR: the record is not a recoverable
    snapshot. Those usability findings, and the stale finding, are not written
    to alerts.jsonl; they clear once a later successful, verifiable backup is
    current. A failed attempt also raises a one-time ``backup_failed`` alert at
    the caller.
    """
    from src.data.market_calendar import last_completed_session, trading_days_between
    from src.operations.paper_ops import PaperOpsPaths

    paths = paths or PaperOpsPaths.default()
    settings = backup_freshness_settings(config)
    closed = pd.Timestamp(last_closed).date() if last_closed is not None else last_completed_session().date()
    record = _read_backup_record(paths)
    payload: dict[str, Any] = {
        "status": "NONE",
        "last_attempt_at": None,
        "last_attempt_status": None,
        "archive": None,
        "last_success_at": None,
        "last_success_archive": None,
        "last_success_session": None,
        "last_closed_session": closed.isoformat(),
        "sessions_behind": 0,
        "archive_exists": None,
        "archive_verified": None,
        "resolved_archive": None,
        "findings": [],
        "record": record,
    }
    if not record:
        return _unrecorded_backup_findings(paths, root, payload, record)

    payload["last_attempt_at"] = record.get("created_at")
    payload["last_attempt_status"] = record.get("status")
    payload["archive"] = record.get("archive")
    payload["last_success_at"] = record.get("last_success_at")
    payload["last_success_archive"] = record.get("last_success_archive")
    findings: list[tuple[str, str, str]] = []

    if record.get("status") == "failed":
        when = record.get("created_at") or "unknown time"
        message = record.get("message") or "unknown error"
        findings.append((
            "WARNING",
            "paper_backup_failed",
            f"Last paper backup attempt failed at {when}: {message}. "
            "Run `make paper-backup` or `make paper-daily` to write a verified archive.",
        ))

    success_archive = record.get("last_success_archive")
    if success_archive:
        inspection = inspect_backup_archive(success_archive, root, paths)
        payload["resolved_archive"] = str(inspection["path"])
        payload["archive_exists"] = inspection["exists"]
        payload["archive_verified"] = inspection["verified"]
        if not inspection["exists"]:
            findings.append((
                "ERROR",
                "paper_backup_missing",
                f"Last successful paper backup {success_archive} is missing "
                f"({inspection['error']}). The last_backup.json record is not a recoverable "
                "snapshot. Run `make paper-backup` or `make paper-daily` to write a verified archive.",
            ))
        elif not inspection["verified"]:
            findings.append((
                "ERROR",
                "paper_backup_corrupt",
                f"Last successful paper backup {success_archive} failed verification: "
                f"{inspection['error']}. The recorded recover point is unusable. "
                "Run `make paper-backup` or `make paper-daily` to write a verified archive.",
            ))

    success_at = record.get("last_success_at")
    if success_at:
        covered = last_completed_session(pd.Timestamp(success_at)).date()
        payload["last_success_session"] = covered.isoformat()
        lag = int(trading_days_between(covered, closed))
        payload["sessions_behind"] = lag
        if lag > 0:
            severity = str(settings.get("stale_backup_severity", "WARNING"))
            error_after = int(settings.get("stale_backup_error_after_sessions", 3))
            if lag >= error_after:
                severity = "ERROR"
            session_word = "session" if lag == 1 else "sessions"
            archive = record.get("last_success_archive") or "unknown archive"
            findings.append((
                severity,
                "paper_backup_stale",
                f"Latest successful paper backup is {archive} at {success_at}, covering "
                f"NYSE session {covered.isoformat()}; last closed session is {closed.isoformat()} "
                f"({lag} {session_word} behind). Run `make paper-backup` or `make paper-daily`.",
            ))
        elif record.get("status") != "failed":
            payload["status"] = "OK"
    elif record.get("status") != "failed":
        findings.append((
            "WARNING",
            "paper_backup_failed",
            "Paper backup record exists but has no successful archive timestamp; "
            "run `make paper-backup` or `make paper-daily` to write a verified archive.",
        ))

    if findings:
        worst = "ERROR" if any(s == "ERROR" for s, _, _ in findings) else "WARNING"
        payload["status"] = worst
    payload["findings"] = findings
    return payload


def _unrecorded_backup_findings(paths, root, payload: dict[str, Any], record) -> dict[str, Any]:
    """Findings when ``last_backup.json`` is absent or unreadable.

    ``record`` is None (no file) or {} (unreadable). No record and no archive is a
    machine that never used the backup commands: silent. No record while archives
    exist under ``backups/paper/`` is ``paper_backup_unrecorded``: the freshness,
    missing and corrupt checks all read the record, so they were silently skipped
    even though backups had been written (for example after restoring an archive
    written before ``last_backup.json`` existed). An unreadable record is
    ``paper_backup_record_unreadable``. Both are WARNING. The archives are only
    listed, not adopted as the recover point: ``pre-restore-*`` safety copies and
    archives of other states may sit in the same folder.
    """
    state = _record_state(paths)
    if state == "missing" and record is None:
        archives = unrecorded_backup_archives(paths, root)
        if not archives:
            return payload
        payload["unrecorded_archives"] = [str(p) for p in archives]
        count = len(archives)
        noun = "archive" if count == 1 else "archives"
        payload["findings"] = [(
            "WARNING",
            "paper_backup_unrecorded",
            f"No paper backup record ({backup_record_path(paths)}) but {count} {noun} exist under "
            f"{backup_dir_for(paths, root)}/ (newest by name: {archives[-1].name}; names alone do not show "
            "which state an archive holds, see `python scripts/paper_backup.py list`). Backup freshness and "
            "integrity are not checked without the record. Run `make paper-backup` or `make paper-daily` "
            "to write a verified archive and record it.",
        )]
    elif state == "unreadable" or (record == {} and state == "present"):
        payload["findings"] = [(
            "WARNING",
            "paper_backup_record_unreadable",
            f"Paper backup record {backup_record_path(paths)} is not a readable JSON object, so backup "
            "freshness and integrity are not checked. Run `make paper-backup` or `make paper-daily` "
            "to write a verified archive and record it.",
        )]
    else:
        return payload
    payload["status"] = "WARNING"
    return payload
