"""Daily paper-run operations: idempotency, dated snapshots, reconciliation, journal, data gate.

Simulated paper trading only; nothing here talks to a broker.

Layout (``results/paper/``, gitignored operator-local state)::

    runs/<signal_date>/          one folder per completed run (written atomically)
        run.json                 run id, dates, status, data gate, reconciliation, forced
        start_state.json         simulated broker cash + positions before the run
        end_state.json           ... after the run
        positions_start.csv      symbol, quantity, price, market_value
        positions_end.csv
        orders.csv fills.csv rejected.csv
        pre_run_state/           copies of results/simulation state before the run
                                 (used to replace the run with --force and for audit)
    ledger.csv                   one row per signal date (upserted, never duplicated)
    journal.csv / journal.md     concise daily journal (upserted / re-rendered)
    latest_reconciliation.json   pre-run reconciliation result (read by health)
    last_gate.json               last pre-run data gate result (read by health; blocks and warnings)
    last_failure.json            last unexpected workflow failure (read by health; cleared after a later success)
    last_backup.json             last operational backup attempt (read by health; success or failure)
    gate_history.csv             one row per pre-run data gate decision, including warning counts (weekly review)
    reviews/weekly-<YYYY>-W<ww>.md/.json   weekly review (src/operations/paper_review.py)
    tracking.csv                 paper vs frictionless target-weight backtest, one row per
                                 interval between runs (src/operations/paper_tracking.py)
    runs/<date>/targets.csv, prices.csv   implemented signal file and the run's prices
    alerts.jsonl                 local alerts: gate block, reconciliation mismatch,
                                 drawdown halt, catch-up after skipped sessions
                                 (src/operations/paper_alerts.py)
    status.md / status.json      summary written by ``make paper-status`` and after
                                 every run or alert (src/operations/paper_status.py)

Idempotency key: the signal date. A second run for a completed signal date is
skipped with a log line; ``force=True`` replaces it atomically (only the most
recent run can be replaced, because later runs would build on it).
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.operations.paper_alerts import raise_alert

CASH_TOLERANCE = 0.01
QUANTITY_TOLERANCE = 1e-6

LEDGER_COLUMNS = [
    "signal_date", "price_date", "run_id", "status", "started_at", "finished_at", "forced",
    "nav_start", "nav_end", "cash_end", "positions_end", "trades_filled", "orders_rejected",
    "turnover", "rebalance_pnl", "data_check_status", "reconciliation_status",
]
JOURNAL_COLUMNS = [
    "signal_date", "nav_end", "pnl_since_previous", "return_since_previous", "rebalance_pnl",
    "trades_filled", "orders_rejected", "turnover", "positions_end", "cash_end", "drawdown",
    "drawdown_halted", "vol_scale", "capacity_clipped_positions", "order_adv_clips",
    "data_check_status", "reconciliation_status", "forced",
]


class PaperRunBlocked(RuntimeError):
    """Raised when a pre-run gate (data checks, reconciliation, ordering) blocks a paper run."""


@dataclass(frozen=True)
class PaperOpsPaths:
    root: Path

    @classmethod
    def default(cls) -> "PaperOpsPaths":
        from src.config import PAPER_OPS_DIR

        return cls(Path(PAPER_OPS_DIR))

    @classmethod
    def for_root(cls, root: str | Path | None = None) -> "PaperOpsPaths":
        """`results/paper` under ``root`` (or the default layout when ``root`` is None)."""
        if root is None:
            return cls.default()
        from src.config import PAPER_OPS_DIR

        return cls(Path(root) / PAPER_OPS_DIR)

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def run_dir(self, signal_date) -> Path:
        return self.runs / _date_str(signal_date)

    @property
    def ledger(self) -> Path:
        return self.root / "ledger.csv"

    @property
    def journal_csv(self) -> Path:
        return self.root / "journal.csv"

    @property
    def journal_md(self) -> Path:
        return self.root / "journal.md"

    @property
    def reconciliation(self) -> Path:
        return self.root / "latest_reconciliation.json"

    @property
    def gate(self) -> Path:
        return self.root / "last_gate.json"

    @property
    def failure(self) -> Path:
        return self.root / "last_failure.json"

    @property
    def last_backup(self) -> Path:
        return self.root / "last_backup.json"

    @property
    def gate_history(self) -> Path:
        return self.root / "gate_history.csv"

    @property
    def reviews(self) -> Path:
        return self.root / "reviews"

    @property
    def alerts(self) -> Path:
        return self.root / "alerts.jsonl"

    @property
    def status_md(self) -> Path:
        return self.root / "status.md"

    @property
    def status_json(self) -> Path:
        return self.root / "status.json"


def _date_str(value) -> str:
    return str(pd.Timestamp(value).date())


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ----------------------------------------------------------------- file helpers


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    write_text_atomic(path, frame.to_csv(index=False))


def read_csv_safe(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)


def upsert_row(path: Path, row: dict[str, Any], key: str, columns: list[str]) -> pd.DataFrame:
    """Insert or replace the row whose ``key`` matches, sorted by key; atomic write."""
    frame = read_csv_safe(path, columns)
    if not frame.empty and key in frame.columns:
        frame = frame[frame[key].astype(str) != str(row[key])]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    frame = frame.reindex(columns=list(dict.fromkeys([*columns, *frame.columns])))
    frame = frame.sort_values(key).reset_index(drop=True)
    write_csv_atomic(path, frame)
    return frame


def capture_state(files: list[str | Path], dest: Path) -> None:
    """Copy the listed files (if present) into ``dest`` and record which existed."""
    dest.mkdir(parents=True, exist_ok=True)
    index = {}
    for i, f in enumerate(files):
        src = Path(f)
        if src.exists():
            target = dest / f"{i:02d}_{src.name}"
            shutil.copy2(src, target)
            index[str(f)] = target.name
        else:
            index[str(f)] = None
    (dest / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True))


def restore_state(dest: Path) -> None:
    """Undo everything since ``capture_state``: restore copies, delete files that did not exist."""
    index = json.loads((dest / "index.json").read_text())
    for original, saved in index.items():
        target = Path(original)
        if saved is None:
            if target.exists():
                target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.restore")
        shutil.copy2(dest / saved, tmp)
        os.replace(tmp, target)


# ------------------------------------------------------------------ run history


def completed_runs(paths: PaperOpsPaths) -> list[str]:
    if not paths.runs.exists():
        return []
    dates = []
    for child in paths.runs.iterdir():
        meta = child / "run.json"
        if child.is_dir() and not child.name.startswith(".") and meta.exists():
            if json.loads(meta.read_text()).get("status") == "COMPLETED":
                dates.append(child.name)
    return sorted(dates)


def plan_run(paths: PaperOpsPaths, signal_date, force: bool = False) -> str:
    """Return ``run`` | ``skip`` | ``replace`` for this signal date, or raise PaperRunBlocked."""
    day = _date_str(signal_date)
    done = completed_runs(paths)
    if day in done:
        if not force:
            return "skip"
        if day != done[-1]:
            raise PaperRunBlocked(
                f"--force can only replace the most recent run ({done[-1]}); {day} has later runs built on it."
            )
        return "replace"
    if done and day < done[-1]:
        raise PaperRunBlocked(
            f"signal date {day} is older than the latest completed run {done[-1]}; refusing to run out of order."
        )
    return "run"


# ---------------------------------------------------------------- broker state


def broker_state(path: str | Path) -> dict[str, Any]:
    """Cash and positions of the simulated broker (defaults when no state exists)."""
    from src.execution.simulated_broker import SimulatedBroker

    broker = SimulatedBroker.load(str(path))
    return {"cash": float(broker.cash), "positions": {k: float(v) for k, v in broker.positions.items()}}


def positions_frame(state: dict[str, Any], prices: dict[str, float] | None = None) -> pd.DataFrame:
    rows = []
    for symbol, qty in sorted(state.get("positions", {}).items()):
        price = (prices or {}).get(symbol)
        rows.append({
            "symbol": symbol,
            "quantity": qty,
            "price": price,
            "market_value": qty * price if price is not None else None,
        })
    return pd.DataFrame(rows, columns=["symbol", "quantity", "price", "market_value"])


def replay_fills(start: dict[str, Any], fills: pd.DataFrame) -> dict[str, Any]:
    """Apply filled orders to a starting state (same cash rules as the simulated broker)."""
    cash = float(start.get("cash", 0.0))
    positions = dict(start.get("positions", {}))
    for _, fill in fills.iterrows():
        if str(fill.get("status", "FILLED")) != "FILLED":
            continue
        qty = float(fill["quantity"])
        notional = float(fill["notional"])
        cost = float(fill.get("transaction_cost", 0.0))
        symbol = str(fill["symbol"])
        if str(fill["side"]).upper() == "BUY":
            cash -= notional + cost
            positions[symbol] = positions.get(symbol, 0.0) + qty
        else:
            cash += notional - cost
            remaining = positions.get(symbol, 0.0) - qty
            if remaining <= 1e-9:
                positions.pop(symbol, None)
            else:
                positions[symbol] = remaining
    return {"cash": cash, "positions": positions}


def compare_states(expected: dict[str, Any], actual: dict[str, Any], label: str) -> list[str]:
    issues = []
    cash_gap = float(actual.get("cash", 0.0)) - float(expected.get("cash", 0.0))
    if abs(cash_gap) > CASH_TOLERANCE:
        issues.append(f"{label}: cash {actual.get('cash'):.2f} vs expected {expected.get('cash'):.2f} ({cash_gap:+.2f})")
    exp_pos, act_pos = expected.get("positions", {}), actual.get("positions", {})
    for symbol in sorted(set(exp_pos) | set(act_pos)):
        gap = float(act_pos.get(symbol, 0.0)) - float(exp_pos.get(symbol, 0.0))
        if abs(gap) > QUANTITY_TOLERANCE:
            issues.append(
                f"{label}: {symbol} quantity {act_pos.get(symbol, 0.0):.6f} vs expected "
                f"{exp_pos.get(symbol, 0.0):.6f} ({gap:+.6f})"
            )
    return issues


def reconcile_start(paths: PaperOpsPaths, start: dict[str, Any], before: str | None = None) -> dict[str, Any]:
    """Compare today's starting state with the previous run's end state and fills.

    1. Continuity: start == previous ``end_state.json``.
    2. Fills replay: previous ``start_state.json`` + previous ``fills.csv`` == previous end state.
    ``before`` limits "previous" to runs dated strictly before it (used by --force).
    """
    done = [d for d in completed_runs(paths) if before is None or d < before]
    result: dict[str, Any] = {"checked_at": _now(), "previous_run": done[-1] if done else None, "issues": []}
    if not done:
        result["status"] = "NO_PREVIOUS_RUN"
        return result
    prev = paths.run_dir(done[-1])
    prev_end = json.loads((prev / "end_state.json").read_text())
    prev_start = json.loads((prev / "start_state.json").read_text())
    fills = read_csv_safe(prev / "fills.csv")
    issues = compare_states(prev_end, start, "start vs previous end")
    issues += compare_states(prev_end, replay_fills(prev_start, fills), "previous start + fills vs previous end")
    result["issues"] = issues
    result["status"] = "MISMATCH" if issues else "OK"
    return result


# -------------------------------------------------------------------- data gate


def paper_data_gate(
    as_of=None,
    config: dict[str, Any] | None = None,
    root: str | Path = ".",
    data_paths=None,
    now=None,
) -> dict[str, Any]:
    """Data checks with paper severities: staleness is ``paper_stale_severity`` (ERROR).

    Without ``as_of`` (the daily run) freshness is measured against the last closed
    NYSE session and a partial intraday bar (a row dated after it) is an ERROR.

    ``data_paths`` is the paper data dir (``DataPaths.paper()``); its dated inputs are
    checked against its own manifest. ``None`` checks the research ``data/`` files.
    """
    from src.data.quality import data_check_settings, overall_status, run_data_checks

    settings = data_check_settings(config)
    paper_config = dict(config or {})
    if config is None:
        from src.operations.configuration import load_platform_config

        paper_config = load_platform_config()
    paper_config = {
        **paper_config,
        # The paper gate is always measured against the last closed session, never the
        # frozen research snapshot end.
        "data_checks": {**settings, "stale_severity": settings.get("paper_stale_severity", "ERROR"),
                        "research_snapshot_end": None},
    }
    findings, summary = run_data_checks(
        as_of=as_of, config=paper_config, root=root, data_paths=data_paths, now=now
    )
    errors = [f"{f.file}: {f.message}" for f in findings if f.severity == "ERROR"]
    return {
        "checked_at": _now(),
        "as_of": summary["as_of"],
        "last_closed_session": summary.get("last_closed_session"),
        "calendar": summary.get("calendar"),
        "data_dir": summary.get("data_dir"),
        "files": summary.get("files"),
        "status": overall_status(findings),
        "blocked": bool(errors),
        "errors": errors,
        "warnings": [f"{f.file}: {f.message}" for f in findings if f.severity == "WARNING"],
    }


def enforce_data_gate(
    paths: PaperOpsPaths, gate: dict[str, Any], run_id: str | None = None, log: Callable[[str], None] | None = None
) -> None:
    write_json_atomic(paths.gate, gate)
    _append_gate_history(paths, gate, run_id)
    if gate["blocked"]:
        message = (
            "data checks failed for the paper run (staleness is an ERROR on this path): "
            + "; ".join(gate["errors"])
            + ". Refresh the paper data (python src/data_loader.py --paper) and retry."
        )
        raise_alert(paths, "data_gate_blocked", message, run_id=run_id, log=log,
                    details={"as_of": gate.get("as_of"), "errors": gate["errors"]})
        _refresh_status(paths)
        raise PaperRunBlocked(message)
    _refresh_status(paths)


GATE_HISTORY_COLUMNS = ["checked_at", "as_of", "status", "blocked", "errors", "warnings", "run_id"]


def _gate_warning_list(gate: dict[str, Any]) -> list[str]:
    raw = gate.get("warnings") or []
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    return []


def _append_gate_history(paths: PaperOpsPaths, gate: dict[str, Any], run_id: str | None) -> None:
    row = {
        "checked_at": gate.get("checked_at") or _now(), "as_of": gate.get("as_of"), "status": gate.get("status"),
        "blocked": bool(gate.get("blocked")), "errors": len(gate.get("errors") or []),
        "warnings": len(_gate_warning_list(gate)), "run_id": run_id,
    }
    frame = read_csv_safe(paths.gate_history, GATE_HISTORY_COLUMNS)
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    write_csv_atomic(paths.gate_history, frame.reindex(columns=GATE_HISTORY_COLUMNS))


# -------------------------------------------------------------------- journal


def render_journal_markdown(journal: pd.DataFrame) -> str:
    lines = [
        "# Paper Trading Journal (auto-generated)",
        "",
        "One row per signal date, written by `scripts/run_daily_paper_trading.py`. Simulated paper",
        "trading only. Reruns for the same signal date replace the row instead of adding one.",
        "",
        "| Signal date | NAV | PnL vs prev | Return | Trades | Rejected | Turnover | Drawdown | Halt | Vol scale | ADV clips | Data | Recon |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|",
    ]
    for _, r in journal.iterrows():
        adv = f"{int(r.get('capacity_clipped_positions', 0) or 0)}/{int(r.get('order_adv_clips', 0) or 0)}"
        lines.append(
            f"| {r['signal_date']} | {float(r['nav_end']):,.2f} | {float(r['pnl_since_previous']):+,.2f} | "
            f"{float(r['return_since_previous']):+.2%} | {int(r['trades_filled'])} | {int(r['orders_rejected'])} | "
            f"{float(r['turnover']):.2%} | {float(r['drawdown']):.2%} | {'yes' if bool(r['drawdown_halted']) else 'no'} | "
            f"{float(r['vol_scale']):.2f} | {adv} | {r['data_check_status']} | {r['reconciliation_status']}"
            f"{' (forced)' if bool(r.get('forced', False)) else ''} |"
        )
    lines += ["", "ADV clips = target weights clipped by the ADV participation cap / orders clipped at fill."]
    return "\n".join(lines) + "\n"


def _journal_row(signal_date: str, snapshot: dict[str, Any], previous_nav: float | None,
                 data_status: str, recon_status: str, forced: bool) -> dict[str, Any]:
    nav = float(snapshot.get("portfolio_value", snapshot.get("ending_portfolio_value", 0.0)))
    base = previous_nav if previous_nav else float(snapshot.get("starting_portfolio_value", nav) or nav)
    return {
        "signal_date": signal_date,
        "nav_end": nav,
        "pnl_since_previous": nav - base,
        "return_since_previous": nav / base - 1 if base else 0.0,
        "rebalance_pnl": float(snapshot.get("pnl", 0.0)),
        "trades_filled": int(snapshot.get("trades_filled", 0)),
        "orders_rejected": int(snapshot.get("orders_rejected", 0)),
        "turnover": float(snapshot.get("turnover", 0.0)),
        "positions_end": int(snapshot.get("number_of_positions", 0)),
        "cash_end": float(snapshot.get("cash", 0.0)),
        "drawdown": float(snapshot.get("drawdown", 0.0)),
        "drawdown_halted": bool(snapshot.get("drawdown_halted", False)),
        "vol_scale": float(snapshot.get("vol_scale", 1.0)),
        "capacity_clipped_positions": int(snapshot.get("capacity_clipped_positions", 0) or 0),
        "order_adv_clips": int(snapshot.get("order_adv_clips", 0) or 0),
        "data_check_status": data_status,
        "reconciliation_status": recon_status,
        "forced": bool(forced),
    }


# ------------------------------------------------------------------ orchestrator


@dataclass
class SimulationFiles:
    """Where the simulated broker keeps state and writes per-run outputs."""

    broker_state: Path
    orders: Path
    fills: Path
    rejected: Path
    state_files: list[Path]
    targets: Path | None = None  # signal file the run implemented (copied as targets.csv)

    @classmethod
    def default(cls) -> "SimulationFiles":
        from src import config as c

        state = [
            c.SIMULATED_BROKER_STATE_PATH, c.SIMULATED_TRADE_HISTORY_PATH, c.SIMULATED_REJECTED_ORDERS_PATH,
            c.SIMULATED_PORTFOLIO_HISTORY_PATH, c.SIMULATED_DAILY_PERFORMANCE_PATH,
            c.SIMULATED_EXECUTION_LOG_PATH, c.SIMULATED_LATEST_SNAPSHOT_PATH,
            c.SIMULATED_POSITION_SNAPSHOT_PATH, c.ALLOCATION_SUMMARY_PATH,
            c.REALIZED_VS_TARGET_WEIGHTS_PATH, c.SIMULATED_LATEST_ORDERS_PATH, c.SIMULATED_LATEST_FILLS_PATH,
            c.SIMULATED_LATEST_REJECTED_PATH, c.PAPER_TRADING_STATUS_REPORT_PATH,
        ]
        return cls(
            broker_state=Path(c.SIMULATED_BROKER_STATE_PATH),
            orders=Path(c.SIMULATED_LATEST_ORDERS_PATH),
            fills=Path(c.SIMULATED_LATEST_FILLS_PATH),
            rejected=Path(c.SIMULATED_LATEST_REJECTED_PATH),
            state_files=[Path(p) for p in state],
            targets=Path(c.LIVE_SIGNALS_PATH),
        )


def run_paper_day(
    signal_date,
    execute: Callable[[], dict[str, Any]],
    *,
    paths: PaperOpsPaths | None = None,
    sim: SimulationFiles | None = None,
    prices: dict[str, float] | None = None,
    price_date=None,
    force: bool = False,
    allow_reconciliation_mismatch: bool = False,
    data_gate: dict[str, Any] | None = None,
    run_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run ``execute`` once per signal date with snapshots, reconciliation and journal.

    Returns a summary dict with ``status`` in {COMPLETED, SKIPPED}. Raises
    PaperRunBlocked for gate/order/reconciliation blocks; any exception raised inside
    ``execute`` or while persisting the run folder restores the simulation state files and
    any previous run folder, and removes the staging folders.
    """
    paths = paths or PaperOpsPaths.default()
    sim = sim or SimulationFiles.default()
    day = _date_str(signal_date)
    run_id = run_id or uuid.uuid4().hex[:12]
    action = plan_run(paths, day, force=force)
    if action == "skip":
        log(f"Paper run for signal date {day} already completed "
            f"({paths.run_dir(day)}); skipping. Use --force to replace it.")
        return {"status": "SKIPPED", "signal_date": day, "run_dir": str(paths.run_dir(day))}

    paths.runs.mkdir(parents=True, exist_ok=True)
    staging = paths.runs / f".staging-{day}-{run_id}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    current_backup = staging / "state_before_this_invocation"
    capture_state(sim.state_files, current_backup)

    try:
        if action == "replace":
            log(f"Replacing paper run for {day} (--force): restoring the state from before that run.")
            restore_state(paths.run_dir(day) / "pre_run_state")

        start = broker_state(sim.broker_state)
        recon = reconcile_start(paths, start, before=day)
        write_json_atomic(paths.reconciliation, {**recon, "signal_date": day})
        if recon["status"] == "MISMATCH":
            message = "reconciliation mismatch before the run: " + "; ".join(recon["issues"])
            raise_alert(paths, "reconciliation_mismatch", message, signal_date=day, run_id=run_id, log=log,
                        details={"stage": "pre_run", "issues": recon["issues"],
                                 "continued": allow_reconciliation_mismatch})
            if not allow_reconciliation_mismatch:
                _refresh_status(paths)
                raise PaperRunBlocked(message + " (investigate, or rerun with --allow-reconciliation-mismatch)")
            log(f"WARNING {message} (continuing: --allow-reconciliation-mismatch)")

        capture_state(sim.state_files, staging / "pre_run_state")
        started = _now()
        snapshot = execute()
        finished = _now()
    except BaseException:
        restore_state(current_backup)
        shutil.rmtree(staging, ignore_errors=True)
        raise

    rollback = current_backup
    retired: Path | None = None
    try:
        end = broker_state(sim.broker_state)
        fills = read_csv_safe(sim.fills)
        post_issues = compare_states(end, replay_fills(start, fills), "start + fills vs end")
        for name, src in [("orders.csv", sim.orders), ("fills.csv", sim.fills), ("rejected.csv", sim.rejected)]:
            if Path(src).exists():
                shutil.copy2(src, staging / name)
            else:
                (staging / name).write_text("")
        # Inputs for the paper-vs-backtest tracking check (src/operations/paper_tracking.py).
        if sim.targets is not None and Path(sim.targets).exists():
            shutil.copy2(sim.targets, staging / "targets.csv")
        if prices:
            write_csv_atomic(staging / "prices.csv", pd.DataFrame(
                sorted(prices.items()), columns=["symbol", "price"]))
        write_json_atomic(staging / "start_state.json", start)
        write_json_atomic(staging / "end_state.json", end)
        write_csv_atomic(staging / "positions_start.csv", positions_frame(start, prices))
        write_csv_atomic(staging / "positions_end.csv", positions_frame(end, prices))
        recon_status = "MISMATCH" if (recon["status"] == "MISMATCH" or post_issues) else recon["status"]
        meta = {
            "run_id": run_id,
            "signal_date": day,
            "price_date": _date_str(price_date) if price_date is not None else str(snapshot.get("price_date")),
            "status": "COMPLETED",
            "started_at": started,
            "finished_at": finished,
            "forced": action == "replace",
            "data_gate": data_gate,
            "reconciliation_pre_run": recon,
            "reconciliation_post_run": {"status": "MISMATCH" if post_issues else "OK", "issues": post_issues},
            "nav_start": float(snapshot.get("starting_portfolio_value", 0.0)),
            "nav_end": float(snapshot.get("portfolio_value", 0.0)),
            "cash_end": end["cash"],
            "snapshot": {k: v for k, v in snapshot.items() if not isinstance(v, (list, dict))},
        }
        # Catch-up: the run folder for ``day`` is still the old one here (replace) or absent
        # (new run), so only dates strictly before ``day`` count as the previous run.
        catchup = paper_run_catchup(paths, day)
        if catchup is not None:
            meta["catchup"] = catchup
        write_json_atomic(staging / "run.json", meta)
        # Keep the rollback copy out of the published run, but retain it until the
        # new run folder is in place. Hidden .staging- folders are excluded from backups.
        rollback_copy = paths.runs / f".staging-rollback-{day}-{run_id}"
        os.replace(current_backup, rollback_copy)
        rollback = rollback_copy

        final = paths.run_dir(day)
        if final.exists():
            retired_path = paths.runs / f".replaced-{day}-{run_id}"
            os.replace(final, retired_path)
            retired = retired_path
        os.replace(staging, final)
    except BaseException:
        # Persisting failed after the simulation ran: restore the previous run folder
        # (if this was a replacement) and roll the simulation back too.
        try:
            if rollback.exists():
                restore_state(rollback)
        finally:
            if retired is not None:
                os.replace(retired, final)
        shutil.rmtree(staging, ignore_errors=True)
        if rollback != current_backup:
            shutil.rmtree(rollback, ignore_errors=True)
        raise

    if retired is not None:
        shutil.rmtree(retired, ignore_errors=True)
    shutil.rmtree(rollback, ignore_errors=True)

    if post_issues:
        write_json_atomic(paths.reconciliation, {
            "checked_at": _now(), "signal_date": day, "status": "MISMATCH",
            "previous_run": recon.get("previous_run"), "issues": post_issues,
        })
        raise_alert(paths, "reconciliation_mismatch",
                    "fills do not explain the end state: " + "; ".join(post_issues),
                    signal_date=day, run_id=run_id, log=log, details={"stage": "post_run", "issues": post_issues})
    if bool(snapshot.get("drawdown_halted", False)):
        raise_alert(
            paths, "drawdown_halt",
            f"drawdown {float(snapshot.get('drawdown', 0.0)):.2%} breached the halt threshold; "
            "rebalance skipped (book frozen) for this signal date",
            signal_date=day, run_id=run_id, log=log,
            details={"drawdown": snapshot.get("drawdown"), "nav": snapshot.get("portfolio_value")},
        )

    if catchup is not None and action == "run":
        # One-time alert per new signal date: a --force replacement of the same date
        # rewrites run.json (with the same catchup) but does not alert again.
        n = int(catchup["sessions_skipped"])
        word = "session" if n == 1 else "sessions"
        raise_alert(
            paths, "paper_run_catchup",
            f"Paper run for signal date {day} caught up after previous completed signal date "
            f"{catchup['previous_signal_date']} ({n} NYSE {word} skipped: "
            f"{_format_missed([_as_date(d) for d in catchup['skipped_sessions']])}). This run marks only "
            f"{day}; the skipped sessions stay unmarked in the journal and remain listed as missed in "
            "the weekly reviews for their weeks.",
            signal_date=day, run_id=run_id, log=log, details=dict(catchup),
        )

    data_status = (data_gate or {}).get("status", "UNKNOWN")
    upsert_row(paths.ledger, {
        "signal_date": day, "price_date": meta["price_date"], "run_id": run_id, "status": "COMPLETED",
        "started_at": started, "finished_at": finished, "forced": action == "replace",
        "nav_start": meta["nav_start"], "nav_end": meta["nav_end"], "cash_end": end["cash"],
        "positions_end": len(end["positions"]), "trades_filled": int(snapshot.get("trades_filled", 0)),
        "orders_rejected": int(snapshot.get("orders_rejected", 0)),
        "turnover": float(snapshot.get("turnover", 0.0)), "rebalance_pnl": float(snapshot.get("pnl", 0.0)),
        "data_check_status": data_status, "reconciliation_status": recon_status,
    }, key="signal_date", columns=LEDGER_COLUMNS)

    journal = read_csv_safe(paths.journal_csv, JOURNAL_COLUMNS)
    earlier = journal[journal["signal_date"].astype(str) < day] if not journal.empty else journal
    previous_nav = float(earlier.sort_values("signal_date")["nav_end"].iloc[-1]) if not earlier.empty else None
    journal = upsert_row(
        paths.journal_csv,
        _journal_row(day, snapshot, previous_nav, data_status, recon_status, action == "replace"),
        key="signal_date", columns=JOURNAL_COLUMNS,
    )
    write_text_atomic(paths.journal_md, render_journal_markdown(journal))
    _check_tracking(paths, day, run_id, log)
    clear_workflow_failure(paths)
    _refresh_status(paths)
    log(f"Paper run for signal date {day} {'replaced' if action == 'replace' else 'completed'}: "
        f"{paths.run_dir(day)} (reconciliation {recon_status})")
    return {"status": "COMPLETED", "action": action, "signal_date": day, "run_dir": str(paths.run_dir(day)),
            "reconciliation_status": recon_status, "run_id": run_id}


# ----------------------------------------------------------------------- health


def record_workflow_failure(
    paths: PaperOpsPaths | None = None,
    *,
    step: str,
    message: str,
    run_id: str | None = None,
    log: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Record an unexpected paper-workflow failure for status, health and alerts.

    Data-gate blocks and lock/out-of-order refusals have their own alerts and are
    not recorded here. The finding stays active until ``clear_workflow_failure``.
    """
    paths = paths or PaperOpsPaths.default()
    payload = {
        "failed_at": _now(),
        "step": step,
        "message": str(message),
        "run_id": run_id,
        "cleared": False,
    }
    write_json_atomic(paths.failure, payload)
    raise_alert(
        paths,
        "run_failed",
        f"{step} failed: {message}",
        run_id=run_id,
        log=log,
        details={"step": step},
    )
    _refresh_status(paths)
    return payload


def clear_workflow_failure(
    paths: PaperOpsPaths | None = None,
    *,
    step: str | None = None,
) -> None:
    """Mark the recorded workflow failure as cleared, if one is active.

    If ``step`` is given, only a failure of that step is cleared, so a later
    successful refresh does not hide a still-relevant later-step failure.
    """
    paths = paths or PaperOpsPaths.default()
    if not paths.failure.exists() or paths.failure.stat().st_size == 0:
        return
    try:
        payload = json.loads(paths.failure.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if payload.get("cleared"):
        return
    if step is not None and str(payload.get("step") or "") != step:
        return
    payload["cleared"] = True
    payload["cleared_at"] = _now()
    write_json_atomic(paths.failure, payload)


DEFAULT_RUN_FRESHNESS = {
    "stale_run_severity": "WARNING",
    "stale_run_error_after_sessions": 3,
}


def run_freshness_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Paper-run freshness knobs from ``paper_trading`` (fixed a priori, not tuned)."""
    if config is None:
        from src.operations.configuration import load_platform_config

        config = load_platform_config()
    return {**DEFAULT_RUN_FRESHNESS, **(config.get("paper_trading") or {})}


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


def completed_signal_dates(paths: PaperOpsPaths) -> list[date]:
    """Completed paper signal dates from run folders, else journal, else ledger."""
    done = completed_runs(paths)
    if done:
        return [_as_date(d) for d in done]
    for table, columns in ((paths.journal_csv, JOURNAL_COLUMNS), (paths.ledger, LEDGER_COLUMNS)):
        frame = read_csv_safe(table, columns)
        if not frame.empty and "signal_date" in frame.columns:
            days = sorted({_as_date(v) for v in frame["signal_date"].dropna()})
            if days:
                return days
    return []


def latest_completed_signal_date(paths: PaperOpsPaths) -> date | None:
    days = completed_signal_dates(paths)
    return days[-1] if days else None


def first_completed_signal_date(paths: PaperOpsPaths) -> date | None:
    days = completed_signal_dates(paths)
    return days[0] if days else None


def _closed_session(last_closed=None) -> date:
    if last_closed is not None:
        return _as_date(last_closed)
    from src.data.market_calendar import last_completed_session

    return _as_date(last_completed_session())


def missed_paper_sessions(
    paths: PaperOpsPaths,
    start,
    end,
    *,
    last_closed=None,
) -> list[date]:
    """NYSE sessions in ``[start, end]`` after the first completed run, on or
    before the last closed session, that have no completed paper run.

    Days before the account's first completed run are not missed (the book did
    not exist yet). With no completed run at all, the list is empty so a fresh
    checkout is not a permanent finding.
    """
    from src.data.market_calendar import trading_days

    first = first_completed_signal_date(paths)
    if first is None:
        return []
    start_d, end_d = _as_date(start), _as_date(end)
    closed = _closed_session(last_closed)
    window_start = max(start_d, first + timedelta(days=1))
    window_end = min(end_d, closed)
    if window_end < window_start:
        return []
    done = set(completed_signal_dates(paths))
    return [ts.date() for ts in trading_days(window_start, window_end) if ts.date() not in done]


def _format_missed(days: list[date], limit: int = 5) -> str:
    shown = ", ".join(d.isoformat() for d in days[:limit])
    extra = len(days) - limit
    if extra > 0:
        shown += f" and {extra} more"
    return shown


def paper_run_catchup(paths: PaperOpsPaths, signal_date) -> dict[str, Any] | None:
    """Gap between the previous completed paper run and ``signal_date``, if any.

    Returns ``{"previous_signal_date", "sessions_skipped", "skipped_sessions"}`` when one or
    more NYSE sessions lie strictly between the latest completed signal date before
    ``signal_date`` and ``signal_date`` itself; ``None`` for a first run or a run on the next
    session. Call before the run folder for ``signal_date`` is written (or rely on the
    strict "before" filter, which also handles a --force replacement of that date).
    """
    from src.data.market_calendar import trading_days

    day = _as_date(signal_date)
    earlier = [d for d in completed_signal_dates(paths) if d < day]
    if not earlier:
        return None
    previous = earlier[-1]
    start, end = previous + timedelta(days=1), day - timedelta(days=1)
    if end < start:
        return None
    skipped = [ts.date() for ts in trading_days(start, end)]
    if not skipped:
        return None
    return {
        "previous_signal_date": previous.isoformat(),
        "sessions_skipped": len(skipped),
        "skipped_sessions": [d.isoformat() for d in skipped],
    }


def paper_run_freshness(
    paths: PaperOpsPaths | None = None,
    *,
    last_closed=None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare the latest completed paper run with the last closed NYSE session.

    A machine with no paper history is silent (same as other operational files).
    One or two missed closes use ``stale_run_severity`` (default WARNING). Three
    or more (``stale_run_error_after_sessions``, fixed a priori as more than
    half a five-session week without marking the book) is ERROR so
    ``paper-status --strict`` fails. Not written to alerts.jsonl; the finding
    clears once a later run (or a skip of an already-completed date) brings the
    journal current. That later run marks only the latest closed session: sessions skipped
    in between stay unmarked in the journal. The catch-up gap is recorded once, as a
    ``catchup`` object in that run's ``run.json`` and a one-time ``paper_run_catchup``
    WARNING in alerts.jsonl (see ``paper_run_catchup``), not as a persistent finding here.
    """
    from src.data.market_calendar import trading_days_between

    paths = paths or PaperOpsPaths.default()
    settings = run_freshness_settings(config)
    closed = _closed_session(last_closed)
    latest = latest_completed_signal_date(paths)
    first = first_completed_signal_date(paths)
    payload: dict[str, Any] = {
        "first_signal_date": first.isoformat() if first else None,
        "latest_signal_date": latest.isoformat() if latest else None,
        "last_closed_session": closed.isoformat(),
        "sessions_behind": 0,
        "missed_sessions": [],
        "status": "OK",
        "finding": None,
    }
    if latest is None:
        payload["status"] = "NONE"
        return payload
    if latest >= closed:
        return payload
    lag = int(trading_days_between(latest, closed))
    missed = missed_paper_sessions(paths, latest + timedelta(days=1), closed, last_closed=closed)
    severity = str(settings.get("stale_run_severity", "WARNING"))
    error_after = int(settings.get("stale_run_error_after_sessions", 3))
    if lag >= error_after:
        severity = "ERROR"
    missed_text = _format_missed(missed) if missed else "none listed"
    session_word = "session" if lag == 1 else "sessions"
    message = (
        f"Latest completed paper run is {latest.isoformat()}; last closed NYSE session is "
        f"{closed.isoformat()} ({lag} {session_word} behind, missed {missed_text}). "
        "Run `make paper-daily` to mark the book for the latest closed session only; earlier missed "
        "sessions stay unmarked in the journal and remain listed as missed in the weekly reviews for "
        "their weeks."
    )
    payload.update({
        "sessions_behind": lag,
        "missed_sessions": [d.isoformat() for d in missed],
        "status": severity,
        "finding": (severity, "paper_run_stale", message),
    })
    return payload


def paper_health_findings(paths: PaperOpsPaths | None = None, *, last_closed=None) -> list[tuple[str, str, str]]:
    """(severity, check, message) for health: run failure, stale run, backup failure/staleness/missing/corrupt archive, reconciliation ERROR, gate block or warnings, ledger dupes."""
    paths = paths or PaperOpsPaths.default()
    findings: list[tuple[str, str, str]] = []
    if paths.failure.exists() and paths.failure.stat().st_size > 0:
        try:
            failure = json.loads(paths.failure.read_text())
        except (OSError, json.JSONDecodeError):
            failure = {}
        if failure and not failure.get("cleared"):
            step = failure.get("step") or "Paper workflow"
            when = failure.get("failed_at") or "unknown time"
            message = failure.get("message") or "unknown error"
            findings.append((
                "ERROR",
                "paper_run_failed",
                f"{step} failed at {when}: {message}",
            ))
    if paths.reconciliation.exists():
        recon = json.loads(paths.reconciliation.read_text())
        if recon.get("status") == "MISMATCH":
            findings.append(("ERROR", "paper_reconciliation",
                             f"Signal date {recon.get('signal_date')}: " + "; ".join(recon.get("issues", [])[:5])))
    done = completed_runs(paths)
    if done:
        meta = json.loads((paths.run_dir(done[-1]) / "run.json").read_text())
        post = meta.get("reconciliation_post_run", {})
        if post.get("status") == "MISMATCH":
            findings.append(("ERROR", "paper_reconciliation",
                             f"Run {done[-1]} fills do not explain its end state: " + "; ".join(post.get("issues", [])[:5])))
    if paths.gate.exists():
        gate = json.loads(paths.gate.read_text())
        if gate.get("blocked"):
            findings.append(("WARNING", "paper_data_gate",
                             f"Last paper run (as of {gate.get('as_of')}) was blocked by data checks: "
                             + "; ".join(gate.get("errors", [])[:3])))
        else:
            warnings = _gate_warning_list(gate)
            if warnings:
                findings.append(("WARNING", "paper_data_gate",
                                 f"Last paper run (as of {gate.get('as_of')}) passed with "
                                 f"{len(warnings)} data-check warning(s): " + "; ".join(warnings[:3])))
    ledger = read_csv_safe(paths.ledger, LEDGER_COLUMNS)
    if not ledger.empty and ledger["signal_date"].duplicated().any():
        dupes = sorted(ledger.loc[ledger["signal_date"].duplicated(), "signal_date"].astype(str).unique())
        findings.append(("ERROR", "paper_ledger", f"Duplicate ledger rows for signal date(s): {', '.join(dupes)}"))
    finding = paper_run_freshness(paths, last_closed=last_closed).get("finding")
    if finding:
        findings.append(finding)
    from src.operations.paper_backup import paper_backup_freshness

    findings.extend(paper_backup_freshness(paths, last_closed=last_closed).get("findings") or [])
    return findings


def _check_tracking(paths: PaperOpsPaths, day: str, run_id: str, log: Callable[[str], None]) -> None:
    """Paper-vs-backtest tracking for the interval ending at ``day``; WARNING/ERROR -> alert."""
    try:
        from src.operations.paper_tracking import latest_tracking_findings, write_tracking

        write_tracking(paths)
        for severity, check, message in latest_tracking_findings(paths):
            if severity in ("WARNING", "ERROR"):
                raise_alert(paths, "tracking_breach", f"{check}: {message}", severity=severity,
                            signal_date=day, run_id=run_id, log=log, details={"check": check})
    except Exception as exc:  # pragma: no cover - defensive: never fail a completed run
        log(f"warning: tracking check failed: {exc}")


def _refresh_status(paths: PaperOpsPaths) -> None:
    """Rewrite status.md/status.json; never let a summary failure break a run."""
    try:
        from src.operations.paper_status import write_paper_status

        write_paper_status(paths)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"warning: could not write paper status summary: {exc}")
