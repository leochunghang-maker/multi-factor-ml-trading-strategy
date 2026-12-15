"""One-page status of the simulated paper account (``make paper-status``).

Written to ``results/paper/status.md`` and ``status.json`` after every run,
gate decision and alert, and on demand. Local files only.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.operations.paper_alerts import read_alerts

SEVERITY_RANK = {"OK": 0, "INFO": 0, "WARNING": 1, "ERROR": 2}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _latest_tracking(paths) -> dict[str, Any] | None:
    from src.operations.paper_ops import read_csv_safe
    from src.operations.paper_tracking import TRACKING_COLUMNS, tracking_path

    frame = read_csv_safe(tracking_path(paths), TRACKING_COLUMNS)
    if frame.empty:
        return None
    row = frame.iloc[-1].to_dict()
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()}


def build_paper_status(paths=None, recent_alerts: int = 10, journal_rows: int = 5) -> dict[str, Any]:
    from src.operations.paper_ops import (
        JOURNAL_COLUMNS,
        PaperOpsPaths,
        completed_runs,
        paper_health_findings,
        paper_run_freshness,
        read_csv_safe,
    )

    paths = paths or PaperOpsPaths.default()
    freshness = paper_run_freshness(paths)
    from src.operations.paper_backup import paper_backup_freshness

    backup = paper_backup_freshness(paths)
    active = [{"severity": s, "check": c, "message": m} for s, c, m in paper_health_findings(paths)]
    journal = read_csv_safe(paths.journal_csv, JOURNAL_COLUMNS)
    latest = None
    if not journal.empty:
        row = journal.sort_values("signal_date").iloc[-1].to_dict()
        latest = {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()}
        if str(latest.get("drawdown_halted")).lower() in ("true", "1"):
            active.append({
                "severity": "WARNING", "check": "drawdown_halt",
                "message": f"Latest run {latest['signal_date']} was halted at drawdown "
                           f"{float(latest.get('drawdown') or 0.0):.2%} (rebalance skipped).",
            })
    try:
        from src.operations.paper_tracking import latest_tracking_findings

        active += [{"severity": s, "check": c, "message": m}
                   for s, c, m in latest_tracking_findings(paths) if s in ("WARNING", "ERROR")]
    except Exception as exc:  # pragma: no cover - defensive
        active.append({"severity": "WARNING", "check": "tracking", "message": f"tracking check failed: {exc}"})
    overall = "OK"
    for item in active:
        if SEVERITY_RANK[item["severity"]] > SEVERITY_RANK[overall]:
            overall = item["severity"]
    runs = completed_runs(paths)
    latest_catchup = None
    if runs:
        latest_catchup = (_read_json(paths.run_dir(runs[-1]) / "run.json") or {}).get("catchup") or None
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "overall_status": overall,
        "paper_dir": str(paths.root),
        "completed_runs": len(runs),
        "first_run": runs[0] if runs else None,
        "latest_run": latest,
        "latest_run_catchup": latest_catchup,
        "run_freshness": freshness,
        "backup_freshness": backup,
        "last_gate": _read_json(paths.gate),
        "last_failure": _read_json(paths.failure),
        "last_reconciliation": _read_json(paths.reconciliation),
        "latest_tracking": _latest_tracking(paths),
        "active_alerts": active,
        "recent_alerts": read_alerts(paths, recent_alerts)[::-1],
        "journal_tail": journal.sort_values("signal_date").tail(journal_rows).to_dict("records")
        if not journal.empty else [],
    }


def render_paper_status(status: dict[str, Any]) -> str:
    lines = [
        "# Paper Account Status (simulated)",
        "",
        f"- Generated at: {status['generated_at']}",
        f"- Overall status: **{status['overall_status']}**",
        f"- Paper state: `{status['paper_dir']}/` · completed runs: {status['completed_runs']}"
        + (f" (since {status['first_run']})" if status["first_run"] else ""),
    ]
    gate = status.get("last_gate")
    if gate:
        files = gate.get("files") or {}
        last_dates = ", ".join(
            f"{name} {info['last_date']}" for name, info in files.items() if isinstance(info, dict)
        )
        lines.append(
            f"- Last data gate: {'BLOCKED' if gate.get('blocked') else 'passed'} ({gate.get('status')}) as of "
            f"{gate.get('as_of')} on `{gate.get('data_dir', '?')}/`" + (f"; last dates: {last_dates}" if last_dates else "")
        )
    else:
        lines.append("- Last data gate: none recorded")
    failure = status.get("last_failure")
    if failure and not failure.get("cleared"):
        lines.append(
            f"- Last workflow failure: {failure.get('step')} at {failure.get('failed_at')}: "
            f"{failure.get('message')}"
        )
    latest = status.get("latest_run")
    if latest:
        lines.append(
            f"- Latest run: {latest['signal_date']} · NAV {float(latest['nav_end']):,.2f} · PnL vs previous "
            f"{float(latest.get('pnl_since_previous') or 0.0):,.2f} · trades {int(latest.get('trades_filled') or 0)} · "
            f"drawdown {float(latest.get('drawdown') or 0.0):.2%} · reconciliation {latest.get('reconciliation_status')}"
        )
    else:
        lines.append("- Latest run: none")
    catchup = status.get("latest_run_catchup") or {}
    skipped = int(catchup.get("sessions_skipped") or 0)
    if skipped > 0:
        word = "session" if skipped == 1 else "sessions"
        skipped_dates = [str(d) for d in catchup.get("skipped_sessions") or []]
        shown = ", ".join(skipped_dates[:5]) + (f" and {len(skipped_dates) - 5} more" if len(skipped_dates) > 5 else "")
        latest_day_c = ((status.get("run_freshness") or {}).get("latest_signal_date")
                       or (status.get("latest_run") or {}).get("signal_date") or "the latest run")
        lines.append(
            f"- Catch-up: latest run {latest_day_c} followed previous completed signal date "
            f"{catchup.get('previous_signal_date')} after {skipped} skipped NYSE {word} ({shown}); "
            "those sessions stay unmarked in the journal"
        )
    freshness = status.get("run_freshness") or {}
    closed = freshness.get("last_closed_session")
    latest_day = freshness.get("latest_signal_date")
    if closed:
        if latest_day is None:
            lines.append(f"- Run freshness: no completed paper run yet; last closed NYSE session is {closed}")
        elif int(freshness.get("sessions_behind") or 0) == 0:
            lines.append(
                f"- Run freshness: latest completed signal date {latest_day} is current with "
                f"last closed NYSE session {closed}"
            )
        else:
            lag = int(freshness["sessions_behind"])
            word = "session" if lag == 1 else "sessions"
            lines.append(
                f"- Run freshness: latest completed signal date {latest_day} is {lag} {word} behind "
                f"last closed NYSE session {closed}"
            )
    backup = status.get("backup_freshness") or {}
    unrecorded = next(
        (c for _s, c, _m in (backup.get("findings") or [])
         if c in ("paper_backup_unrecorded", "paper_backup_record_unreadable")),
        None,
    )
    if unrecorded == "paper_backup_unrecorded":
        count = len(backup.get("unrecorded_archives") or [])
        noun, verb = ("archive", "exists") if count == 1 else ("archives", "exist")
        lines.append(
            f"- Backup freshness: no backup record, but {count} {noun} {verb} under the backup folder; "
            "backup freshness and integrity are not checked. Run `make paper-backup` or `make paper-daily`."
        )
    elif unrecorded == "paper_backup_record_unreadable":
        lines.append(
            "- Backup freshness: the backup record is not readable; backup freshness and integrity "
            "are not checked. Run `make paper-backup` or `make paper-daily`."
        )
    elif backup.get("last_attempt_status") or backup.get("last_success_at"):
        closed_b = backup.get("last_closed_session")
        success_session = backup.get("last_success_session")
        attempt = backup.get("last_attempt_status")
        unusable = next(
            (c for _s, c, _m in (backup.get("findings") or []) if c in ("paper_backup_missing", "paper_backup_corrupt")),
            None,
        )
        if unusable:
            archive = backup.get("last_success_archive") or backup.get("archive") or "the recorded archive"
            reason = "is missing" if unusable == "paper_backup_missing" else "failed integrity verification"
            lines.append(
                f"- Backup freshness: recorded archive `{archive}` {reason}; "
                f"last closed session is {closed_b}. Run `make paper-backup` or `make paper-daily`."
            )
        elif attempt == "failed" and not success_session:
            lines.append(
                f"- Backup freshness: last attempt failed at {backup.get('last_attempt_at')}; "
                "no successful paper backup recorded yet"
            )
        elif int(backup.get("sessions_behind") or 0) == 0 and attempt != "failed":
            lines.append(
                f"- Backup freshness: latest successful backup covers NYSE session {success_session} "
                f"and is current with last closed session {closed_b}"
            )
        elif int(backup.get("sessions_behind") or 0) == 0:
            lines.append(
                f"- Backup freshness: latest successful backup covers NYSE session {success_session} "
                f"and is current with last closed session {closed_b}, but the last attempt failed"
            )
        else:
            lag_b = int(backup["sessions_behind"])
            word_b = "session" if lag_b == 1 else "sessions"
            lines.append(
                f"- Backup freshness: latest successful backup covers NYSE session {success_session} "
                f"and is {lag_b} {word_b} behind last closed session {closed_b}"
                + ("; last attempt failed" if attempt == "failed" else "")
            )
    tracking = status.get("latest_tracking")
    if tracking:
        gap = tracking.get("hold_gap_bps")
        ratio = tracking.get("cost_ratio")
        dev = tracking.get("weight_deviation")
        lines.append(
            f"- Tracking vs frictionless backtest ({tracking['signal_date']}, {tracking['status']}): holding gap "
            + (f"{gap:+.1f} bps" if gap is not None else "n/a")
            + " · cost ratio " + (f"{ratio:.2f}" if ratio is not None else "n/a")
            + " · weight deviation " + (f"{dev:.1%}" if dev is not None else "n/a")
        )
    lines += ["", "## Active alerts", ""]
    if status["active_alerts"]:
        lines += [f"- **{a['severity']}** `{a['check']}`: {a['message']}" for a in status["active_alerts"]]
    else:
        lines.append("- None.")
    lines += ["", "## Recent alerts (newest first, from alerts.jsonl)", ""]
    if status["recent_alerts"]:
        lines += [
            f"- {a['timestamp']} **{a['severity']}** `{a['kind']}`"
            + (f" [{a['signal_date']}]" if a.get("signal_date") else "")
            + f": {a['message']}"
            for a in status["recent_alerts"]
        ]
    else:
        lines.append("- None.")
    lines += ["", "## Journal (latest rows)", ""]
    if status["journal_tail"]:
        lines += ["| Signal date | NAV | PnL | Trades | Drawdown | Halt | Data | Recon |",
                  "|---|---:|---:|---:|---:|---|---|---|"]
        for r in status["journal_tail"]:
            halted = str(r.get("drawdown_halted")).lower() in ("true", "1")
            lines.append(
                f"| {r['signal_date']} | {float(r['nav_end']):,.2f} | {float(r.get('pnl_since_previous') or 0.0):,.2f} | "
                f"{int(r.get('trades_filled') or 0)} | {float(r.get('drawdown') or 0.0):.2%} | "
                f"{'yes' if halted else 'no'} | {r.get('data_check_status')} | {r.get('reconciliation_status')} |"
            )
    else:
        lines.append("- No runs yet.")
    lines += ["", "Simulated paper trading only; alerts are local files and log lines, not messages.", ""]
    return "\n".join(lines)


def write_paper_status(paths=None) -> dict[str, Any]:
    from src.operations.paper_ops import PaperOpsPaths, write_json_atomic, write_text_atomic

    paths = paths or PaperOpsPaths.default()
    status = build_paper_status(paths)
    write_json_atomic(paths.status_json, status)
    write_text_atomic(paths.status_md, render_paper_status(status))
    return status
