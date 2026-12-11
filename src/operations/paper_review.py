"""Weekly review of the simulated paper account, built from local files only.

Sources (all under ``results/paper/``): ``journal.csv`` (one row per signal
date), ``alerts.jsonl`` and ``gate_history.csv``. Output:
``results/paper/reviews/weekly-<ISO year>-W<week>.md`` and ``.json``.

Weeks are ISO weeks (Monday-Sunday). Runs are assigned by signal date; alerts
and gate checks by the UTC date of their timestamp. PnL for the week is the
change from the last NAV before the week (or the first run's starting NAV) to
the last NAV in the week, so it includes costs.

``write_weekly_reviews`` also rewrites the reviews of earlier ISO weeks (from
the account's first completed run up to the reviewed week), so a week in which
no run happened still gets a review that lists its missed sessions.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from src.operations.paper_alerts import read_alerts


def week_bounds(day=None) -> tuple[date, date]:
    d = pd.Timestamp(day or datetime.now(UTC).date()).date()
    start = d - timedelta(days=d.weekday())
    return start, start + timedelta(days=6)


def _utc_date(value) -> date:
    ts = pd.Timestamp(value)
    return (ts.tz_convert("UTC") if ts.tzinfo else ts).date()


def _truthy(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def build_weekly_review(paths=None, week_of=None, last_closed=None) -> dict[str, Any]:
    from src.data.market_calendar import last_completed_session, trading_days
    from src.operations.paper_ops import (
        GATE_HISTORY_COLUMNS,
        JOURNAL_COLUMNS,
        PaperOpsPaths,
        missed_paper_sessions,
        read_csv_safe,
    )

    paths = paths or PaperOpsPaths.default()
    start, end = week_bounds(week_of)
    iso = start.isocalendar()
    closed = pd.Timestamp(last_closed).date() if last_closed is not None else last_completed_session().date()
    session_end = min(end, closed)
    sessions = [ts.date().isoformat() for ts in trading_days(start, session_end)] if session_end >= start else []
    missed = [d.isoformat() for d in missed_paper_sessions(paths, start, end, last_closed=closed)]
    journal = read_csv_safe(paths.journal_csv, JOURNAL_COLUMNS)
    if not journal.empty:
        journal = journal.assign(_d=pd.to_datetime(journal["signal_date"]).dt.date).sort_values("_d")
        week = journal[(journal["_d"] >= start) & (journal["_d"] <= end)]
        before = journal[journal["_d"] < start]
    else:
        week = before = journal

    runs = int(len(week))
    nav_end = float(week["nav_end"].iloc[-1]) if runs else None
    if not before.empty:
        nav_start = float(before["nav_end"].iloc[-1])
    elif runs:
        first = week.iloc[0]
        nav_start = float(first["nav_end"]) - float(first.get("pnl_since_previous") or 0.0)
    else:
        nav_start = None
    pnl = (nav_end - nav_start) if runs and nav_start is not None else None
    ret = (pnl / nav_start) if pnl is not None and nav_start else None

    alerts = [
        a for a in read_alerts(paths)
        if start <= _utc_date(a.get("timestamp")) <= end
    ]
    by_kind: dict[str, int] = {}
    for a in alerts:
        by_kind[a["kind"]] = by_kind.get(a["kind"], 0) + 1

    gates = read_csv_safe(paths.gate_history, GATE_HISTORY_COLUMNS)
    if not gates.empty:
        gdates = pd.to_datetime(gates["checked_at"], utc=True).dt.date
        gates = gates[(gdates >= start) & (gdates <= end)]
    gate_checks = int(len(gates))
    gate_blocked = int(gates["blocked"].map(_truthy).sum()) if gate_checks else 0
    if gate_checks and "warnings" in gates.columns:
        warning_counts = pd.to_numeric(gates["warnings"], errors="coerce").fillna(0)
        gate_warnings = int((warning_counts > 0).sum())
    else:
        gate_warnings = 0

    from src.operations.paper_backup import paper_backup_freshness
    from src.operations.paper_tracking import TRACKING_COLUMNS, tracking_path, weekly_tracking

    tracking = weekly_tracking(read_csv_safe(tracking_path(paths), TRACKING_COLUMNS), start, end)

    def col_sum(name: str) -> float:
        return float(pd.to_numeric(week[name], errors="coerce").fillna(0).sum()) if runs else 0.0

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "week": f"{iso.year}-W{iso.week:02d}",
        "start": str(start),
        "end": str(end),
        "runs": runs,
        "signal_dates": [str(d) for d in week["_d"]] if runs else [],
        "sessions": sessions,
        "missed_sessions": missed,
        "last_closed_session": closed.isoformat(),
        "nav_start": nav_start,
        "nav_end": nav_end,
        "pnl": pnl,
        "return": ret,
        "trades_filled": int(col_sum("trades_filled")),
        "orders_rejected": int(col_sum("orders_rejected")),
        "turnover_total": col_sum("turnover"),
        "turnover_avg": col_sum("turnover") / runs if runs else 0.0,
        "max_drawdown": float(pd.to_numeric(week["drawdown"], errors="coerce").min()) if runs else None,
        "drawdown_halts": int(week["drawdown_halted"].map(_truthy).sum()) if runs else 0,
        "reconciliation_mismatches": int((week["reconciliation_status"] == "MISMATCH").sum()) if runs else 0,
        "adv_clips": int(col_sum("capacity_clipped_positions") + col_sum("order_adv_clips")),
        "forced_runs": int(week["forced"].map(_truthy).sum()) if runs else 0,
        "alerts_total": len(alerts),
        "alerts_by_kind": dict(sorted(by_kind.items())),
        "gate_checks": gate_checks,
        "gate_blocked": gate_blocked,
        "gate_warnings": gate_warnings,
        "gate_block_rate": (gate_blocked / gate_checks) if gate_checks else None,
        "alerts": alerts[-20:],
        "tracking": tracking,
        "backup": paper_backup_freshness(paths, last_closed=closed),
    }


def _fmt(value, kind: str = "num") -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value:.2%}"
    return f"{value:,.2f}"


def render_weekly_review(r: dict[str, Any]) -> str:
    rate = "n/a" if r["gate_block_rate"] is None else f"{r['gate_block_rate']:.0%}"
    lines = [
        f"# Paper Account Weekly Review {r['week']} (simulated)",
        "",
        f"Week {r['start']} → {r['end']} · generated {r['generated_at']} from `results/paper/` "
        "(journal.csv, alerts.jsonl, gate_history.csv).",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Completed runs | {r['runs']} |",
        f"| Sessions / missed | {len(r.get('sessions') or [])} / {len(r.get('missed_sessions') or [])} |",
        f"| NAV start → end | {_fmt(r['nav_start'])} → {_fmt(r['nav_end'])} |",
        f"| PnL (incl. costs) | {_fmt(r['pnl'])} |",
        f"| Return | {_fmt(r['return'], 'pct')} |",
        f"| Trades filled / rejected | {r['trades_filled']} / {r['orders_rejected']} |",
        f"| Turnover total / avg per run | {r['turnover_total']:.2%} / {r['turnover_avg']:.2%} |",
        f"| Worst drawdown | {_fmt(r['max_drawdown'], 'pct')} |",
        f"| Drawdown-halted runs | {r['drawdown_halts']} |",
        f"| Reconciliation mismatches | {r['reconciliation_mismatches']} |",
        f"| ADV clips (weights + orders) | {r['adv_clips']} |",
        f"| Forced reruns | {r['forced_runs']} |",
        f"| Data gate checks / blocked / with warnings | {r['gate_checks']} / {r['gate_blocked']} / {r['gate_warnings']} ({rate}) |",
        f"| Alerts | {r['alerts_total']} |",
        "",
        "## Alerts by kind",
        "",
    ]
    lines += [f"- `{k}`: {v}" for k, v in r["alerts_by_kind"].items()] or ["- None."]
    t = r.get("tracking") or {}
    if t:
        lines += [
            "", "## Paper vs frictionless backtest", "",
            "Shadow = previous run's target weights at the two runs' prices, no costs; thresholds are fixed "
            "(`paper_tracking` in the platform config).", "",
            "| Metric | Value |", "|---|---:|",
            f"| Intervals compared / skipped | {t['intervals']} / {t['skipped']} |",
            f"| Cumulative holding gap | {_fmt(t['cum_gap_bps'])} bps |",
            f"| Tracking error (std of gaps) | {_fmt(t['tracking_error_bps'])} bps |",
            f"| Largest absolute gap | {_fmt(t['max_abs_gap_bps'])} bps |",
            f"| Mean cost ratio (realized / modeled) | {_fmt(t['mean_cost_ratio'])} |",
            f"| Largest weight deviation | {_fmt(t['max_weight_deviation'], 'pct')} |",
            "",
        ]
        lines += [f"- **{f['severity']}** `{f['check']}`: {f['message']}" for f in t["findings"]] or [
            "- Within thresholds."]
    lines += ["", "## Runs", ""]
    lines.append(", ".join(r["signal_dates"]) if r["signal_dates"] else "No completed runs this week.")
    missed = r.get("missed_sessions") or []
    if missed:
        lines += ["", "## Missed sessions", "", ", ".join(missed)]
    elif r.get("sessions"):
        lines += ["", "## Missed sessions", "", "None."]
    backup = r.get("backup") or {}
    backup_findings = backup.get("findings") or []
    # A review rewritten after its week has passed is built from the backup record
    # as it is now, which says nothing about that past week: leave the section out.
    if r.get("backfilled"):
        backup_findings = []
    elif backup_findings:
        lines += ["", "## Backup", ""]
        lines += [f"- **{s_}** `{c}`: {m}" for s_, c, m in backup_findings]
    elif backup.get("last_success_session") and not r.get("backfilled"):
        lines += [
            "", "## Backup", "",
            f"Latest successful backup covers NYSE session {backup['last_success_session']} "
            f"(last closed session {backup.get('last_closed_session')}).",
        ]
    if r["alerts"]:
        lines += ["", "## Alert log (latest 20)", ""]
        lines += [f"- {a['timestamp']} **{a['severity']}** `{a['kind']}`: {a['message']}" for a in r["alerts"]]
    lines += ["", "Simulated paper trading only.", ""]
    return "\n".join(lines)


def _write_review(paths, review: dict[str, Any]) -> Path:
    from src.operations.paper_ops import write_json_atomic, write_text_atomic

    base = paths.reviews / f"weekly-{review['week']}"
    write_json_atomic(base.with_suffix(".json"), review)
    write_text_atomic(base.with_suffix(".md"), render_weekly_review(review))
    return base.with_suffix(".md")


def write_weekly_review(paths=None, week_of=None) -> tuple[Path, dict[str, Any]]:
    from src.operations.paper_ops import PaperOpsPaths

    paths = paths or PaperOpsPaths.default()
    review = build_weekly_review(paths, week_of)
    return _write_review(paths, review), review


def earlier_review_weeks(paths, week_of=None) -> list[date]:
    """Mondays of the ISO weeks from the first completed run's week up to (not including) the reviewed week."""
    from src.operations.paper_ops import first_completed_signal_date

    first = first_completed_signal_date(paths)
    if first is None:
        return []
    target, _ = week_bounds(week_of)
    start, _ = week_bounds(first)
    weeks = []
    while start < target:
        weeks.append(start)
        start += timedelta(days=7)
    return weeks


def write_weekly_reviews(paths=None, week_of=None, last_closed=None) -> tuple[Path, dict[str, Any], list[Path]]:
    """Write the reviewed week's review and rewrite the reviews of the earlier ISO weeks.

    ``make paper-daily`` and ``make paper-review`` used to write only the reviewed
    (normally current) week. A week in which the scheduled run never happened got
    no review at all, yet the stale-run note and the catch-up record say that
    missed sessions "remain listed as missed in the weekly reviews for their
    weeks". Each earlier week from the account's first completed run is rebuilt
    from the journal, alerts and gate history, so its missed sessions are listed.
    Returns ``(reviewed week's .md path, that review, earlier .md paths)``.
    """
    from src.operations.paper_ops import PaperOpsPaths

    paths = paths or PaperOpsPaths.default()
    review = build_weekly_review(paths, week_of, last_closed=last_closed)
    path = _write_review(paths, review)
    earlier: list[Path] = []
    for monday in earlier_review_weeks(paths, week_of):
        past = build_weekly_review(paths, monday, last_closed=last_closed)
        past["backfilled"] = True
        past.pop("backup", None)  # current backup record, not that week's
        earlier.append(_write_review(paths, past))
    return path, review, earlier
