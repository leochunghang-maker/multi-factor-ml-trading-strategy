# Operational Workflow

This project is designed for local research, simulated paper trading, and operational validation. It does not enable live-money trading.

## Configuration

Use `config/platform_config.json` as the deployment-facing configuration file. It groups:

- strategy parameters,
- transaction costs,
- slippage assumptions,
- rebalance frequency,
- risk limits,
- simulation settings,
- monitoring thresholds.

Optional machine-specific overrides can live in `config/platform_config.local.json`.

## Daily Workflow

Run:

```bash
python scripts/run_daily_paper_trading.py
```

The workflow performs:

1. data refresh into the paper data dir `data/paper/` (`src/data_loader.py --paper`: prices, volume
   and SPY through the last closed NYSE session, i.e. the New York close (16:00, or 13:00 on an
   early-close day) + 30 min settle, plus a paper
   manifest and a paper-local membership file). The download is staged and replaces the previous
   snapshot only after it validates; a failed or truncated response leaves the last good files in
   place (skip with `--skip-data-refresh`). Membership history from the research snapshot is kept,
   and later month-end S&P 500 snapshots are appended; a constituents fetch failure keeps the last
   good paper (or research) copy. The checked-in research membership file is not modified.
2. pre-run data gate on `data/paper/` (staleness in NYSE trading days, a partial intraday bar dated
   after the last closed session, and any other data ERROR block the run; exit code 2). WARNINGs
   such as a stale paper-local membership snapshot or restated Yahoo history
   (`data/paper/history_revisions.json`, 0.5% threshold) do not block; they are recorded in
   `gate_history.csv`, shown by `make paper-status` and `make health`, and counted in the weekly
   review,
3. idempotency check (a completed signal date is skipped; `--force` replaces the latest run),
4. feature generation (factor files and ML dataset written to `data/paper/`),
5. signal generation (from the gated paper prices and paper ML dataset; the saved Random Forest in
   `results/live/latest_model.pkl` is reused only if `latest_model.meta.json` matches the current
   dataset hash, features, target, model parameters and scikit-learn version, otherwise it is
   retrained, so a refreshed dataset is never scored by a stale model),
6. signal and portfolio safety checks,
7. simulated broker execution with reconciliation against the previous run, a dated snapshot in
   `results/paper/runs/<date>/`, and ledger/journal rows in `results/paper/` (if execution or
   publishing the dated snapshot fails, the simulation state from before this invocation is restored,
   together with the previous run folder when a `--force` replacement fails),
8. risk report generation,
9. dashboard/report update and system health status update (reconciliation mismatches are ERROR).

Alerts (gate blocked, reconciliation mismatch, drawdown halt, out-of-order run, failed workflow
step, catch-up after skipped sessions) are written to
`results/paper/alerts.jsonl` and the event log only; `make paper-status` shows them with the latest
run in `results/paper/status.md`. A failed data refresh (the last good snapshot is kept) or a later
step failure is an active ERROR until a subsequent workflow completes or skips an already-completed
date after a passing gate. Non-blocking data-check warnings stay on the last gate and in
status/health; they are not appended to `alerts.jsonl` every day. A failed operational backup is recorded, raises a one-time `backup_failed` alert, and is a WARNING in status and health; a successful backup that has lagged the last closed NYSE session is a WARNING or ERROR, and a recorded archive that is missing or fails verification is an ERROR (see README, Backup freshness). Those freshness and usability findings are not re-appended to `alerts.jsonl` on every status check. A stale-run finding clears once a later run brings the latest completed signal date up to the last closed session, but that one run marks only the latest closed session: earlier missed sessions stay unmarked in the journal and remain listed as missed in the weekly reviews for their weeks. The catch-up run therefore records the gap as `catchup` in its `run.json` and raises one `paper_run_catchup` WARNING, which `make paper-status` also notes under the latest run. Back up the account with `make paper-backup` and restore with
`python scripts/paper_backup.py restore FILE` (refuses to overwrite without `--force`, and the refusal says whether the archive holds the same or a different paper state; with `--force` a restore that installs a different state prints a `WARNING` and names the `pre-restore-*` safety backup of the replaced state; `--root DIR` selects another checkout holding the paper state). If a restore fails while installing the archive, the previous paper state is put back automatically; if that rollback also fails, the error names the hidden folder and safety backup retained for recovery. A successful restore repoints `last_backup.json` at the restored archive and refreshes `results/paper/status.md` / `status.json` before releasing the lock. Check `python scripts/paper_backup.py list` before restoring. Prune older `paper-daily-*`, `paper-backup-*` or `pre-restore-*` archives with `python scripts/paper_backup.py prune --kind pre-restore --keep N --dry-run` (omit `--dry-run` to delete; the archive referenced by `last_backup.json` is never deleted).

Paper-run state under `results/paper/` and paper data under `data/paper/` are local and
gitignored. The checked-in research snapshot under `data/` is never written by this workflow, so
no restore step is needed before `make research`. See README, "Paper-run operations".

Offline demo without downloading: `python src/data_loader.py --paper --seed-from-research`, then
`python scripts/run_daily_paper_trading.py --skip-data-refresh --as-of 2026-10-30`.

`make signals` (or `python src/live/generate_live_signals.py`) is the same local-only path: it
reads `data/paper/` when those prices exist, otherwise the research snapshot, and never
downloads. Refresh with `make paper-data` for the last closed NYSE session. A leftover
partial intraday bar is rejected.

## Scheduling the Paper Day (examples, not installed)

`make paper-daily` (`scripts/run_paper_daily.py`) runs one complete simulated paper day:
lock → data refresh → data gate → paper day → rotating backup (keeps
the newest `paper_trading.backup_keep` `paper-daily-*.tar.gz`; manual and `pre-restore-*`
backups are never pruned) → status → weekly review → unlock. The backup runs before
status and the weekly review, so both describe the backup written in the same run. The weekly
review step also rewrites the reviews of the earlier ISO weeks since the first completed run, so
weeks without a run list their missed sessions. A failed backup is recorded and shown in status; the paper-run exit code is unchanged. Exit codes: 0 ok or already done, 1 failed, 2 blocked
(see `results/paper/status.md`), 3 another run holds the lock. Nothing is sent anywhere; check
`make paper-status`, `results/paper/alerts.jsonl` and `results/operations/platform_events.jsonl`.

Run it after the US close once Yahoo has the day's bar, e.g. 18:30 New York time, Monday-Friday
(NYSE holidays are harmless: the run finds no new signal date and skips, or the gate blocks).
Adjust `/path/to/repo`; the repo's virtualenv is assumed at `.venv/`.

cron (`crontab -e`; `CRON_TZ` is supported by cronie and most Linux crons; otherwise convert the
time to the machine's zone, e.g. 06:30 or 07:30 Hong Kong time Tue-Sat depending on US DST):

```cron
CRON_TZ=America/New_York
30 18 * * 1-5  cd /path/to/repo && .venv/bin/python scripts/run_paper_daily.py >> results/operations/paper_daily.log 2>&1
0 10 * * 6     cd /path/to/repo && .venv/bin/python scripts/paper_weekly_review.py --week-of "$(date -d yesterday +\%F)" >> results/operations/paper_daily.log 2>&1
```

systemd (user units in `~/.config/systemd/user/`, then `systemctl --user daemon-reload &&
systemctl --user enable --now paper-daily.timer`):

```ini
# paper-daily.service
[Unit]
Description=Simulated paper-trading day (local files only)

[Service]
Type=oneshot
WorkingDirectory=/path/to/repo
ExecStart=/path/to/repo/.venv/bin/python scripts/run_paper_daily.py
# 2 = blocked by the data gate, 3 = locked: expected outcomes, not unit failures
SuccessExitStatus=2 3
TimeoutStartSec=1h
```

```ini
# paper-daily.timer
[Unit]
Description=Run the simulated paper day after the US close

[Timer]
OnCalendar=Mon..Fri 18:30 America/New_York
Persistent=true

[Install]
WantedBy=timers.target
```

The lock makes overlapping triggers safe (a manual `make paper` during a scheduled run exits with
code 3). `make paper-data` and `paper_backup.py backup` / `restore` / `prune` (without `--dry-run`) use the same lock and exit with
code 3 if a run holds it. A crashed run leaves a stale lock that the next run removes automatically (dead pid on
the same host, or older than `paper_trading.lock_stale_hours`).

## Paper vs Backtest Tracking

Every completed paper run updates `results/paper/tracking.csv`: the paper account versus a
frictionless backtest of the previous run's target weights (holding gap), realized versus modeled
cost per traded dollar, and realized versus target weights. Thresholds are fixed in
`paper_tracking` (see README, "Paper-run operations") and were chosen from the simulator design
before any tracking result existed; do not tune them on results. Breaches are `tracking_breach`
alerts (local files only), appear in `make paper-status`, and are summarised in the weekly
review.

## Simulation Workflow

Run:

```bash
python src/simulation/run_multi_day_simulation.py
```

Use this to test whether the operating process remains stable through many dates, not to optimize returns.

## Monitoring

Run:

```bash
python src/operations/health.py                         # local view -> results/operations/local_system_status.md
python src/operations/health.py --checkout              # committed checkout view -> reports/system_status.md
python src/operations/health.py --checkout --no-write --strict  # read-only check; exit 1 on WARNING or ERROR
python src/operations/health.py --no-write --json       # print the status payload as JSON without writing files
```

`health.py` exits `1` on `ERROR` (and also on `WARNING` when `--strict` is passed), matching `src/check_data.py`.

For read-only inspection or scripting of the paper account status and weekly review (without touching files under `results/paper/`):

```bash
python scripts/paper_status.py --no-write --strict           # read-only check; exit 1 on active ERROR
python scripts/paper_status.py --no-write --json             # print the paper status payload as JSON
python scripts/paper_weekly_review.py --no-write --json      # print the current week's review as JSON
```

Both scripts also accept `--root DIR` to inspect `results/paper/` in another checkout, matching `scripts/paper_backup.py`.

The monitor checks stale data, missing files, a missed paper close after the latest completed run, abnormal turnover, abnormal exposure, excessive drawdown, concentration, and execution failures. `make health` (no `--checkout`) does not overwrite the committed checkout report.

## Reproducibility

Every operational workflow saves:

- run metadata,
- config hash,
- config snapshot,
- structured JSONL logs,
- git commit when available,
- deterministic random seed.

Reproducibility matters because a reviewable research process must be able to explain which data, settings, and code state produced each run.

## Operational Safety

Operational safety matters because failures in quant systems are often mundane: stale files, missing prices, duplicate signals, bad cash accounting, unexpected turnover, or silently changed settings. Monitoring makes these problems visible before capital is at risk.
