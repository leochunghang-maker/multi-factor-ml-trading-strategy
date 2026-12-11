"""``make paper-daily``: one scheduled paper day, end to end, never overlapping.

Order: take the lock -> paper run (refresh -> data gate -> paper day, via
scripts/run_daily_paper_trading.py) -> rotating backup (keep the newest N
``paper-daily-*`` archives) -> status summary -> weekly review
(plus a rewrite of the earlier weeks' reviews) -> release the lock.
Backup, status and review are written even when the run was blocked, so the
operator sees why. The backup comes before status and the review so both
describe the backup this run just wrote, not the previous one. Simulated paper
trading only; local files only.

Exit codes: the paper run's code (0 ok/skipped, 2 blocked, 1 failed), or 3 when
another run holds the lock.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from src.operations.paper_alerts import raise_alert
from src.operations.run_lock import LockHeld, RunLock

LOCKED_EXIT_CODE = 3
DEFAULT_SETTINGS = {
    "backup_keep": 10,
    "backup_dir": "backups/paper",
    "lock_path": "results/operations/paper_daily.lock",
    "lock_stale_hours": 6,
}


def daily_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    if config is None:
        from src.operations.configuration import load_platform_config

        config = load_platform_config()
    return {**DEFAULT_SETTINGS, **(config.get("paper_trading") or {})}


def paper_lock(settings: dict[str, Any] | None = None, log: Callable[[str], None] = print) -> RunLock:
    settings = settings or daily_settings()
    return RunLock(Path(settings["lock_path"]), float(settings["lock_stale_hours"]) * 3600, log=log)


@contextmanager
def hold_paper_lock(
    settings: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> Iterator[RunLock]:
    """Hold the paper run lock for a command that changes paper state outside a run.

    ``make paper-data``, ``paper_backup.py backup`` and ``paper_backup.py restore``
    rewrite ``data/paper/`` or the paper account. Without the shared lock they could
    overlap a scheduled ``make paper-daily`` and leave a backup or a restored state
    that mixes files from two moments. Raises ``LockHeld`` if a live run holds it.
    """
    lock = paper_lock(settings, log=log)
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()


def run_paper_daily(
    run_paper: Callable[[list[str]], int],
    runner_args: list[str] | None = None,
    *,
    paths=None,
    settings: dict[str, Any] | None = None,
    backup: bool = True,
    backup_sources: list[str] | None = None,
    backup_root: str | Path = ".",
    week_of=None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    from src.operations.paper_backup import BackupError, create_backup, prune_backups, record_backup_result
    from src.operations.paper_ops import PaperOpsPaths
    from src.operations.paper_review import write_weekly_reviews
    from src.operations.paper_status import write_paper_status

    paths = paths or PaperOpsPaths.default()
    settings = settings or daily_settings()
    lock = paper_lock(settings, log=log)
    try:
        lock.acquire()
    except LockHeld as exc:
        raise_alert(paths, "run_blocked", str(exc), log=log, details={"reason": "lock_held"})
        write_paper_status(paths)
        return {"status": "LOCKED", "exit_code": LOCKED_EXIT_CODE, "message": str(exc)}

    result: dict[str, Any] = {"status": "DONE"}
    try:
        log("== paper run ==")
        try:
            code = int(run_paper(list(runner_args or [])))
        except Exception as exc:  # keep going: status/backup still useful
            log(f"paper run failed: {exc}")
            code = 1
            try:
                from src.operations.paper_ops import record_workflow_failure

                record_workflow_failure(paths, step="Paper run", message=str(exc), log=log)
            except Exception as rec_exc:  # pragma: no cover - defensive
                log(f"warning: could not record workflow failure: {rec_exc}")
        result["exit_code"] = code

        if backup:
            log("== backup ==")
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup_dir = Path(backup_root) / settings["backup_dir"]
            try:
                out, manifest = create_backup(backup_dir / f"paper-daily-{stamp}.tar.gz",
                                              sources=backup_sources, root=backup_root)
                removed = prune_backups(backup_dir, int(settings["backup_keep"]))
                result["backup"] = str(out)
                result["pruned"] = [str(p) for p in removed]
                log(f"backup {out} ({len(manifest['files'])} files); kept newest {settings['backup_keep']}, "
                    f"pruned {len(removed)}")
                record_backup_result(
                    paths, "ok", archive=out, files=len(manifest["files"]),
                    git_commit=manifest.get("git_commit"),
                )
            except BackupError as exc:
                result["backup_error"] = str(exc)
                log(f"backup skipped: {exc}")
                record_backup_result(paths, "failed", message=str(exc))
                raise_alert(paths, "backup_failed", str(exc), log=log, details={"reason": "backup_error"})
        log("== status ==")
        status = write_paper_status(paths)
        result["overall_status"] = status["overall_status"]
        log(f"paper status {status['overall_status']} -> {paths.status_md}")

        log("== weekly review ==")
        review_path, _, earlier = write_weekly_reviews(paths, week_of)
        result["review"] = str(review_path)
        result["reviews_rewritten"] = [str(p) for p in earlier]
        log(f"weekly review -> {review_path}"
            + (f" (rewrote {len(earlier)} earlier week(s))" if earlier else ""))

    finally:
        lock.release()
    return result
