"""Back up, verify and restore the simulated paper account (local files only).

    python scripts/paper_backup.py backup                 # -> backups/paper/paper-backup-<UTC>.tar.gz
    python scripts/paper_backup.py backup --out FILE      # refuses an existing FILE without --force
    python scripts/paper_backup.py verify FILE            # integrity check (SHA-256 per file)
    python scripts/paper_backup.py restore FILE           # refuses to overwrite existing state
                                                          # (the refusal says how the archive compares)
    python scripts/paper_backup.py restore FILE --force   # safety backup of current state, then replace;
                                                          # warns if the archive held a different state
    python scripts/paper_backup.py list                 # one line per archive: integrity, created, files, latest signal date,
                                                        # and whether it holds the current paper state

--root DIR (backup / restore / verify / list) is the checkout that holds results/paper/,
data/paper/, results/simulation/ and backups/paper/ (default: the current
directory). Tests pass a temporary directory so they never touch the checkout.

Covers results/paper/, data/paper/ and the top-level results/simulation/ broker state.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.operations.paper_alerts import raise_alert  # noqa: E402
from src.operations.paper_backup import (  # noqa: E402
    BackupError,
    create_backup,
    format_backup_listing,
    list_backups,
    record_backup_result,
    record_restored_backup,
    restore_backup,
    verify_backup,
)
from src.operations.paper_daily import LOCKED_EXIT_CODE, hold_paper_lock  # noqa: E402
from src.operations.paper_ops import PaperOpsPaths  # noqa: E402
from src.operations.paper_status import write_paper_status  # noqa: E402
from src.operations.run_lock import LockHeld  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("backup", help="Write a verified .tar.gz of the paper state.")
    b.add_argument("--out", default=None, help="Archive path (default backups/paper/paper-backup-<UTC>.tar.gz).")
    b.add_argument("--force", action="store_true", help="Overwrite --out if it exists.")
    v = sub.add_parser("verify", help="Check an archive against its manifest.")
    v.add_argument("archive")
    r = sub.add_parser("restore", help="Verify, then restore an archive.")
    r.add_argument("archive")
    r.add_argument("--force", action="store_true",
                   help="Replace existing paper state (a safety backup of it is written first).")
    lst = sub.add_parser("list", help="List archives under backups/paper/.")
    root_help = ("Checkout holding the paper state (results/paper/, data/paper/, results/simulation/, "
                 "backups/paper/) and the run lock (default: current directory).")
    for sp in (b, v, r, lst):
        sp.add_argument("--root", default=None, help=root_help)
    args = parser.parse_args(argv)

    paths = ops_paths_for_root(getattr(args, "root", None))
    if args.command in ("backup", "restore"):
        # Same lock as the paper run: never back up or restore while a run is writing state.
        try:
            with hold_paper_lock(lock_settings_for_root(args.root)):
                return _dispatch(args, paths)
        except LockHeld as exc:
            print(f"Not starting: {exc}", file=sys.stderr)
            raise_alert(paths, "run_blocked", f"{args.command} not started: {exc}",
                        details={"reason": "lock_held", "command": args.command})
            write_paper_status(paths)
            return LOCKED_EXIT_CODE
    return _dispatch(args, paths)


def ops_paths_for_root(root: str | None) -> PaperOpsPaths:
    """`results/paper` under `root` (the usual default layout when `root` is None)."""
    if root is None:
        return PaperOpsPaths.default()
    from src.config import PAPER_OPS_DIR

    return PaperOpsPaths(Path(root) / PAPER_OPS_DIR)


def lock_settings_for_root(root: str | None) -> dict | None:
    """Paper-daily settings with a relative lock path moved under `root`."""
    if root is None:
        return None
    from src.operations.paper_daily import daily_settings

    settings = daily_settings()
    lock_path = Path(settings["lock_path"])
    if not lock_path.is_absolute():
        settings["lock_path"] = str(Path(root) / lock_path)
    return settings


def _dispatch(args: argparse.Namespace, paths: PaperOpsPaths) -> int:
    root = args.root if args.root is not None else "."
    try:
        if args.command == "backup":
            try:
                out, manifest = create_backup(args.out, root=root, force=args.force)
            except BackupError as exc:
                record_backup_result(paths, "failed", message=str(exc))
                raise_alert(paths, "backup_failed", str(exc), details={"reason": "backup_error"})
                write_paper_status(paths)
                raise
            record_backup_result(
                paths, "ok", archive=out, files=len(manifest["files"]),
                git_commit=manifest.get("git_commit"),
            )
            write_paper_status(paths)
            print(f"Backup written and verified: {out} ({len(manifest['files'])} files)")
        elif args.command == "verify":
            manifest = verify_backup(args.archive)
            print(f"OK: {args.archive} ({len(manifest['files'])} files, created {manifest['created_at']}, "
                  f"commit {manifest.get('git_commit') or 'unknown'})")
        elif args.command == "restore":
            result = restore_backup(args.archive, root=root, force=args.force)
            print(f"Restored {result['restored_files']} files from {args.archive} "
                  f"(backup created {result['created_at']}).")
            if result["safety_backup"]:
                print(f"Previous state saved to {result['safety_backup']}")
            comparison = result.get("previous_state_comparison")
            if comparison and comparison.startswith("differs from current state"):
                replaced = comparison.replace("differs from current state", "differed from the replaced state", 1)
                print(f"WARNING: the restored archive {replaced} (status views and backup record not "
                      "compared). If this was not intended, restore the safety backup above.")
            elif comparison == "same as current state":
                print("The restored archive held the same paper state as the one it replaced.")
            record_restored_backup(paths, args.archive, result)
            status = write_paper_status(paths)
            print(f"Paper status refreshed: {status['overall_status']} -> {paths.status_md}")
            print("Next: inspect the status above (or make paper-status); the next paper run reconciles against the restored state.")
        else:
            backups = list_backups(root)
            print(format_backup_listing(backups, root=root) if backups else "No backups under backups/paper/.")
    except BackupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
