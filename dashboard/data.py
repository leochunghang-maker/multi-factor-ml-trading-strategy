import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
SIMULATION_DIR = RESULTS_DIR / "simulation"
LIVE_DIR = RESULTS_DIR / "live"
PAPER_DIR = RESULTS_DIR / "paper"


def read_csv(path: Path, date_columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    for column in date_columns or []:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    if "Unnamed: 0" in frame.columns:
        frame = frame.rename(columns={"Unnamed: 0": "date"})
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame


def load_summary_metrics() -> dict[str, float]:
    frame = read_csv(REPORTS_DIR / "summary_report.csv")
    if frame.empty or not {"metric", "value"}.issubset(frame.columns):
        return {}
    return dict(zip(frame["metric"], frame["value"]))


# The two research books quoted in README "Results Summary" (checked by doc metrics).
RESEARCH_BOOKS = {
    "Multi-factor (month-end L/S)": "multi_factor_results.csv",
    "Walk-forward ML (month-end L/S)": "walk_forward_period_returns.csv",
}


def load_strategy_returns(file_name: str = "multi_factor_results.csv") -> pd.DataFrame:
    return read_csv(RESULTS_DIR / file_name, ["date"])


def book_headline_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """Headline metrics of a research book, computed exactly as README's doc metrics.

    Monthly net returns annualized with x12 / sqrt(12); turnover is the one-way
    average of ``traded_gross_exposure / 2`` after the first rebalance.
    """
    if frame.empty or "portfolio_return" not in frame.columns:
        return {}
    from src.reporting.metrics import calculate_performance_metrics

    returns = frame["portfolio_return"].astype(float).dropna()
    metrics = {key: float(value) for key, value in calculate_performance_metrics(returns).items()}
    metrics["cumulative_return"] = float((1.0 + returns).prod() - 1.0)
    metrics["months"] = float(len(returns))
    if "traded_gross_exposure" in frame.columns and len(frame) > 1:
        metrics["average_one_way_turnover"] = float(frame["traded_gross_exposure"].astype(float).iloc[1:].mean() / 2.0)
    return metrics


def load_rolling_risk() -> pd.DataFrame:
    return read_csv(REPORTS_DIR / "rolling_risk_report.csv", ["date"])


def load_turnover() -> pd.DataFrame:
    return read_csv(REPORTS_DIR / "turnover_report.csv", ["date"])


def load_portfolio_exposure() -> pd.DataFrame:
    return read_csv(REPORTS_DIR / "portfolio_exposure_report.csv", ["date"])


def load_sector_exposure() -> pd.DataFrame:
    return read_csv(REPORTS_DIR / "sector_exposures.csv", ["date"])


def load_live_signals() -> pd.DataFrame:
    return read_csv(LIVE_DIR / "latest_signals.csv", ["date"])


def load_execution_log() -> pd.DataFrame:
    return read_csv(SIMULATION_DIR / "execution_log.csv", ["timestamp"])


def load_trade_history() -> pd.DataFrame:
    frame = read_csv(SIMULATION_DIR / "trade_history.csv", ["timestamp"])
    if "decision_price" not in frame.columns and "price" in frame.columns:
        frame = frame.rename(columns={"price": "decision_price"})
    return frame


def load_position_snapshot() -> pd.DataFrame:
    return read_csv(SIMULATION_DIR / "latest_position_snapshot.csv", ["timestamp"])


def _saved_paper_status() -> dict:
    import json

    path = PAPER_DIR / "status.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def load_paper_status() -> dict:
    """Current simulated paper account status, recomputed without writing ({} if there is no account).

    ``results/paper/status.json`` is a snapshot written by the last paper run,
    gate decision, alert or ``make paper-status``. Run and backup freshness are
    measured against the last closed NYSE session, so a snapshot left behind
    while scheduled runs were missed kept showing the old status and lag (for
    example OK) until someone rewrote it, while ``make health`` recomputed the
    findings. The tab now builds the same summary ``make paper-status`` would
    write, from the local paper files, and writes nothing. If that fails, or the
    paper directory is absent, the saved snapshot is shown instead.
    """
    saved = _saved_paper_status()
    if not PAPER_DIR.is_dir():
        return saved
    try:
        from src.operations.paper_ops import PaperOpsPaths
        from src.operations.paper_status import build_paper_status

        return build_paper_status(PaperOpsPaths(PAPER_DIR))
    except Exception:  # keep the read-only view rendering with the last written snapshot
        return saved


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    num = _optional_float(value)
    return int(num) if num is not None else None


def _format_run_freshness(freshness: dict[str, Any] | None) -> str | None:
    if not freshness:
        return None
    closed = freshness.get("last_closed_session")
    if not closed:
        return None
    latest_day = freshness.get("latest_signal_date")
    if latest_day is None:
        return f"No completed run yet (last closed NYSE session {closed})"
    lag = _optional_int(freshness.get("sessions_behind")) or 0
    if lag == 0:
        return f"Current with last closed NYSE session ({latest_day})"
    word = "session" if lag == 1 else "sessions"
    return f"{lag} {word} behind (latest {latest_day}, last closed {closed})"


def _format_backup_freshness(backup: dict[str, Any] | None) -> str | None:
    if not backup:
        return None
    findings = backup.get("findings") or []
    finding_codes = [c for _s, c, _m in findings if isinstance(c, str)]
    if "paper_backup_unrecorded" in finding_codes:
        count = len(backup.get("unrecorded_archives") or [])
        noun = "archive" if count == 1 else "archives"
        return f"Unrecorded ({count} {noun} on disk; run make paper-backup)"
    if "paper_backup_record_unreadable" in finding_codes:
        return "Backup record unreadable (run make paper-backup)"
    if not (backup.get("last_attempt_status") or backup.get("last_success_at")):
        return None
    closed = backup.get("last_closed_session")
    success_session = backup.get("last_success_session")
    attempt = backup.get("last_attempt_status")
    for code, reason in (("paper_backup_missing", "missing"), ("paper_backup_corrupt", "failed integrity check")):
        if code in finding_codes:
            archive = backup.get("last_success_archive") or backup.get("archive") or "recorded archive"
            return f"Recorded archive {archive} {reason}"
    if attempt == "failed" and not success_session:
        return f"Last attempt failed at {backup.get('last_attempt_at')} (no successful backup yet)"
    lag = _optional_int(backup.get("sessions_behind")) or 0
    if lag == 0:
        suffix = "; last attempt failed" if attempt == "failed" else ""
        return f"Current (covers {success_session}, last closed {closed}{suffix})"
    word = "session" if lag == 1 else "sessions"
    suffix = "; last attempt failed" if attempt == "failed" else ""
    return f"{lag} {word} behind (covers {success_session}, last closed {closed}{suffix})"


def _format_catchup(status: dict[str, Any]) -> str | None:
    catchup = status.get("latest_run_catchup") or {}
    skipped = _optional_int(catchup.get("sessions_skipped")) or 0
    if skipped <= 0:
        return None
    word = "session" if skipped == 1 else "sessions"
    skipped_dates = [str(d) for d in catchup.get("skipped_sessions") or []]
    shown = ", ".join(skipped_dates[:5]) + (f" and {len(skipped_dates) - 5} more" if len(skipped_dates) > 5 else "")
    latest_day = (
        (status.get("run_freshness") or {}).get("latest_signal_date")
        or (status.get("latest_run") or {}).get("signal_date")
        or "the latest run"
    )
    return (
        f"Catch-up gap: {latest_day} followed {catchup.get('previous_signal_date')} after "
        f"{skipped} skipped NYSE {word} ({shown}); those sessions stay unmarked in the journal."
    )


def _format_tracking(tracking: dict[str, Any] | None) -> str | None:
    if not tracking:
        return None
    gap = _optional_float(tracking.get("hold_gap_bps"))
    ratio = _optional_float(tracking.get("cost_ratio"))
    dev = _optional_float(tracking.get("weight_deviation"))
    gap_text = f"{gap:+.1f} bps" if gap is not None else "n/a"
    ratio_text = f"{ratio:.2f}" if ratio is not None else "n/a"
    dev_text = f"{dev:.1%}" if dev is not None else "n/a"
    return (
        f"{tracking.get('signal_date')} ({tracking.get('status')}): "
        f"holding gap {gap_text} · cost ratio {ratio_text} · weight deviation {dev_text}"
    )


def _format_gate(gate: dict[str, Any] | None) -> str | None:
    if not gate:
        return None
    outcome = "BLOCKED" if gate.get("blocked") else "passed"
    return f"{outcome} ({gate.get('status')}) as of {gate.get('as_of')} on {gate.get('data_dir', '?')}/"


def _format_failure(failure: dict[str, Any] | None) -> str | None:
    if not failure or failure.get("cleared"):
        return None
    return f"{failure.get('step')} at {failure.get('failed_at')}: {failure.get('message')}"


def paper_status_summary(status: dict[str, Any] | None) -> dict[str, Any]:
    """Read-only display summary of ``build_paper_status()`` for the Paper Account tab."""
    if not status:
        return {
            "latest_run": None,
            "run_freshness": None,
            "backup_freshness": None,
            "catchup": None,
            "tracking": None,
            "last_gate": None,
            "last_failure": None,
        }
    raw_latest = status.get("latest_run") or None
    latest_run = None
    if isinstance(raw_latest, dict) and raw_latest:
        latest_run = {
            "signal_date": raw_latest.get("signal_date"),
            "nav_end": _optional_float(raw_latest.get("nav_end")),
            "pnl_since_previous": _optional_float(raw_latest.get("pnl_since_previous")),
            "drawdown": _optional_float(raw_latest.get("drawdown")),
            "trades_filled": _optional_int(raw_latest.get("trades_filled")),
            "reconciliation_status": raw_latest.get("reconciliation_status"),
            "drawdown_halted": str(raw_latest.get("drawdown_halted")).lower() in ("true", "1"),
        }
    return {
        "latest_run": latest_run,
        "run_freshness": _format_run_freshness(status.get("run_freshness")),
        "backup_freshness": _format_backup_freshness(status.get("backup_freshness")),
        "catchup": _format_catchup(status),
        "tracking": _format_tracking(status.get("latest_tracking")),
        "last_gate": _format_gate(status.get("last_gate")),
        "last_failure": _format_failure(status.get("last_failure")),
    }


WEEKLY_REVIEW_COLUMNS = [
    "week",
    "start",
    "end",
    "runs",
    "sessions",
    "missed_sessions",
    "missed_dates",
    "pnl",
    "return",
    "trades_filled",
    "turnover_total",
    "max_drawdown",
    "gate_checks",
    "gate_blocked",
    "gate_warnings",
    "alerts_total",
    "cum_gap_bps",
    "reconciliation_mismatches",
]


def _format_missed_dates(missed: Any, limit: int = 5) -> str:
    if not isinstance(missed, list) or not missed:
        return ""
    dates = [str(item) for item in missed if str(item).strip()]
    if not dates:
        return ""
    shown = ", ".join(dates[:limit])
    extra = len(dates) - limit
    return f"{shown} and {extra} more" if extra > 0 else shown


def load_paper_weekly_reviews(paper_dir: Path | None = None) -> pd.DataFrame:
    """Read-only summary table of saved weekly reviews (newest ISO week first).

    Reads ``results/paper/reviews/weekly-*.json`` written by ``make paper-daily``
    or ``make paper-review``. Handles older review schemas that predate
    ``sessions``/``missed_sessions``/``gate_warnings`` and skips corrupt files.
    """
    reviews_dir = (paper_dir or PAPER_DIR) / "reviews"
    if not reviews_dir.is_dir():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for path in sorted(reviews_dir.glob("weekly-*.json")):
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        sessions_list = raw.get("sessions")
        missed_list = raw.get("missed_sessions")
        tracking = raw.get("tracking") if isinstance(raw.get("tracking"), dict) else {}
        rows.append({
            "week": str(raw.get("week") or path.stem.removeprefix("weekly-")),
            "start": str(raw.get("start") or ""),
            "end": str(raw.get("end") or ""),
            "runs": _optional_int(raw.get("runs")),
            "sessions": len(sessions_list) if isinstance(sessions_list, list) else None,
            "missed_sessions": len(missed_list) if isinstance(missed_list, list) else None,
            "missed_dates": _format_missed_dates(missed_list),
            "pnl": _optional_float(raw.get("pnl")),
            "return": _optional_float(raw.get("return")),
            "trades_filled": _optional_int(raw.get("trades_filled")),
            "turnover_total": _optional_float(raw.get("turnover_total")),
            "max_drawdown": _optional_float(raw.get("max_drawdown")),
            "gate_checks": _optional_int(raw.get("gate_checks")),
            "gate_blocked": _optional_int(raw.get("gate_blocked")),
            "gate_warnings": _optional_int(raw.get("gate_warnings")),
            "alerts_total": _optional_int(raw.get("alerts_total")),
            "cum_gap_bps": _optional_float(tracking.get("cum_gap_bps")),
            "reconciliation_mismatches": _optional_int(raw.get("reconciliation_mismatches")),
        })
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows, columns=WEEKLY_REVIEW_COLUMNS)
    return frame.sort_values(["start", "week"], ascending=False).reset_index(drop=True)


PAPER_TRACKING_COLUMNS = [
    "signal_date",
    "prev_signal_date",
    "status",
    "paper_hold_return",
    "shadow_hold_return",
    "hold_gap_bps",
    "missing_target_weight",
    "traded_fraction",
    "realized_cost_bps_traded",
    "modeled_cost_bps_traded",
    "cost_ratio",
    "weight_deviation",
    "halted",
]

PAPER_GATE_HISTORY_COLUMNS = [
    "checked_at",
    "as_of",
    "status",
    "blocked",
    "errors",
    "warnings",
    "run_id",
]


def _read_paper_csv(path: Path, columns: list[str], sort_column: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    if frame.empty:
        return pd.DataFrame()
    frame = frame.reindex(columns=columns)
    order = frame[sort_column].fillna("").astype(str)
    return frame.iloc[order.argsort(kind="mergesort")[::-1]].reset_index(drop=True)


def load_paper_tracking(paper_dir: Path | None = None) -> pd.DataFrame:
    """Read-only per-run paper-vs-backtest tracking history (newest signal date first).

    Reads ``results/paper/tracking.csv`` written by ``make paper-daily`` or
    ``make paper-status``. Handles missing, empty, legacy, or corrupt files.
    """
    return _read_paper_csv((paper_dir or PAPER_DIR) / "tracking.csv", PAPER_TRACKING_COLUMNS, "signal_date")


def load_paper_gate_history(paper_dir: Path | None = None) -> pd.DataFrame:
    """Read-only pre-run NYSE data-gate history (newest check first).

    Reads ``results/paper/gate_history.csv`` written by ``make paper-daily``.
    Handles older schemas that predate the ``warnings`` column as well as
    missing, empty, or corrupt files.
    """
    return _read_paper_csv((paper_dir or PAPER_DIR) / "gate_history.csv", PAPER_GATE_HISTORY_COLUMNS, "checked_at")


def load_paper_journal() -> pd.DataFrame:
    return read_csv(PAPER_DIR / "journal.csv", ["signal_date"])


def latest_row(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=float)
    return frame.dropna(how="all").iloc[-1]
