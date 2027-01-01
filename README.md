# Quantitative Trading Research and Paper-Trading Platform

This repository is a modular quantitative equity research and paper-trading platform built around
cross-sectional factor research, machine learning validation, portfolio construction, risk controls,
execution simulation, and reporting.

The project is designed to demonstrate a reproducible research workflow and a local simulated
paper-trading process. It is not a live-money trading system, and it does not enable real-money order
execution.

## At a Glance

- What it is: a Python research and simulated paper-trading platform for cross-sectional equity
  strategies.
- Why it matters: it shows how a signal moves through data preparation, validation, portfolio
  construction, risk checks, simulated execution, reporting, and monitoring.
- Skills demonstrated: factor research, return-label hygiene, machine learning ranking,
  walk-forward validation, transaction-cost-aware backtesting, portfolio constraints, execution
  simulation, dashboards, documentation, and tests.
- Fastest local check: run `python scripts/run_smoke_tests.py` or `make smoke`.
- Full workflow entry points: see `How to Run the Full Workflow` and `Command Shortcuts` below.
- Safety boundary: all trading workflows are local or simulated by default; results are research
  outputs, not investment promises.

## Project Highlights

- End-to-end quant workflow covering data ingestion, factor engineering, ML ranking, walk-forward
  validation, portfolio construction, execution simulation, and reporting.
- Cross-sectional equity strategy using momentum, short-term return, volatility, and
  machine-learning features across an S&P 100-style universe.
- Transaction-cost-aware backtesting with benchmark comparison, drawdown analytics, turnover
  tracking, and volatility-aware risk controls.
- Long-only simulated paper-trading system with cash accounting, positions, fills, rejected orders,
  stale-signal checks, and execution logs.
- Portfolio constraint layer covering max weights, exposure diagnostics, concentration, turnover,
  liquidity checks, and no-shorting behavior.
- Streamlit dashboard, Markdown reports, CSV outputs, operational logs, configuration snapshots, and
  automated tests for reviewability.
- Built as a local research and simulated paper-trading platform; no live-money execution is enabled.

## Recruiter Summary

This project presents a quantitative research and engineering workflow in Python, with emphasis
on defensible validation, transparent assumptions, reproducible outputs, and operational controls.
It demonstrates practical skills relevant to quant research, systematic trading, and financial
engineering interviews: feature design, return-label hygiene, walk-forward testing, transaction-cost
modeling, risk management, execution simulation, monitoring, reporting, and test coverage.

The repository is intentionally structured like a lightweight research platform rather
than a single notebook. Code is modular, outputs are documented, and limitations are stated directly
so reviewers can evaluate both the technical implementation and the research discipline behind it.

## Quick Links

- Research report: `reports/quant_research_report.md`
- Paper-trading status: `results/paper/status.md` (`make paper-status`; local, gitignored). Pointer: `reports/paper_trading_status.md`
- System health report: `reports/system_status.md` (checkout view). Local: `results/operations/local_system_status.md` (`make health`)
- Multi-day simulation report: `reports/multi_day_simulation_report.md`
- Dashboard: `dashboard/app.py`
- Daily paper-trading runner: `scripts/run_daily_paper_trading.py`
- Paper-trading checklist: `docs/paper_trading_checklist.md`
- Paper-trading journal template: `docs/paper_trading_journal_template.md`
- Paper-trading risk review: `docs/paper_trading_risk_review.md`
- Operational workflow: `docs/operational_workflow.md`
- Quant interview guide: `docs/quant_interview_guide.md`
- Central configuration: `config/platform_config.json`

Generated CSVs, charts, model files, execution logs, and operational JSONL logs are written under
`results/` or generated report folders. Selected report snapshots and charts are committed for
review; regenerated artifacts and local operator outputs are ignored where practical so the
repository stays focused on reproducible code, configuration, documentation, and lightweight evidence.

## System Architecture

The platform is organized as a research-to-operations pipeline: market data flows into feature
generation, model validation, portfolio construction, simulated execution, risk analytics, reporting,
and operational monitoring.

### Architecture Overview

```mermaid
flowchart TD
    A["Market Data<br/>Yahoo Finance / local CSVs"] --> B["Feature Pipeline<br/>returns, momentum, volatility"]
    B --> C["Research Models<br/>factor scores, Random Forest, XGBoost entrypoint"]
    C --> D["Validation<br/>walk-forward testing, diagnostics, baselines"]
    D --> E["Portfolio Construction<br/>weights, constraints, turnover controls"]
    E --> F["Simulated Execution<br/>cash, positions, slippage, rejected orders"]
    F --> G["Risk & Analytics<br/>exposures, beta, drawdown, Sharpe, turnover"]
    G --> H["Reports & Dashboard<br/>Markdown, CSVs, charts, Streamlit"]
    H --> I["Operational Monitoring<br/>health checks, logs, metadata, config snapshots"]
```

### Visual Output Map

| Research Layer | Review Artifact (committed unless noted) |
|---|---|
| Strategy backtesting | `results/strategy_vs_benchmark.png`, `results/multi_factor_results.csv` |
| Walk-forward ML chart | `results/walk_forward_ml_strategy.png` (metrics CSV not committed) |
| Risk analytics | Generated locally by `make report` under `results/reports/` (gitignored) |
| Paper trading status | Local: `results/paper/status.md` (`make paper-status`; gitignored). Pointer: `reports/paper_trading_status.md` |
| Monitoring | `reports/system_status.md` (checkout view). Local: `results/operations/local_system_status.md` |

## Repository Structure

```text
algorithmic-trading-project/
├── config/                       # Central platform configuration
├── dashboard/                    # Streamlit reporting dashboard
├── docs/                         # Operator checklists and workflow notes
├── reports/                      # Lightweight Markdown report snapshots
├── research/                     # Trial log (DSR N) and one-off diagnostics; see research/README.md
├── scripts/                      # Daily paper-trading workflow runner
├── src/
│   ├── backtests/                # Strategy and benchmark backtest engines
│   ├── data/                     # Reusable data loading helpers
│   ├── execution/                # Simulated broker and paper execution tools
│   ├── features/                 # Factor and ML feature generation
│   ├── live/                     # Local signal generation for paper trading
│   ├── models/                   # ML training and validation utilities
│   ├── operations/               # Config loading, structured logging, health checks
│   ├── portfolio/                # Allocation, constraints, and portfolio utilities
│   ├── reporting/                # Metrics, analytics, charts, and summary reports
│   ├── risk/                     # Exposure and volatility utilities
│   └── simulation/               # Multi-day paper-trading simulation
├── tests/                        # Automated correctness and safety tests
├── requirements.txt              # Direct dependencies (hand-edited spec)
├── requirements.lock             # Full pinned + hashed lock (CI and `make install`)
└── README.md
```

## How to Run the Full Workflow

Install dependencies (exact locked versions, same as CI):

```bash
pip install --require-hashes -r requirements.lock   # or: make install
```

`requirements.txt` is the hand-edited list of direct dependencies; `requirements.lock` pins every
package, including transitive ones, with sha256 hashes for Python 3.12+ on Linux/macOS/Windows.
To change a dependency: edit `requirements.txt`, run `make lock` (= `uv pip compile requirements.txt
--python-version 3.12 --universal --generate-hashes -o requirements.lock`; `pip install uv` first),
run the tests, and commit both files. `tests/test_dependency_lock.py` fails if a direct dependency's
version in the lock differs from `requirements.txt` or a locked package has no hash, and CI
regenerates the lock with the pinned `uv==0.13.7` and fails if the file changes.

Run the data pipeline:

```bash
python src/data_loader.py            # research snapshot: prices + data/volume_data.csv (to END_DATE)
# python src/data_loader.py --volume-only  # refresh volume without touching prices
python src/factors.py
python src/ml_dataset.py
```

Regenerate every committed research artifact from the checked-in data, in dependency order
(no download, no trading; about 2 minutes), and verify the numbers quoted in the docs:

```bash
make research                                    # = python scripts/run_research_pipeline.py
python scripts/run_research_pipeline.py --list   # show the 14 steps and their outputs
python scripts/run_research_pipeline.py --from significance
```

The steps are: data checks → factors → ML dataset → momentum IC → momentum backtest → ML
baseline → ML backtest → multi-factor → risk-managed → walk-forward (nested) → multi-day sim →
significance + benchmark-relative (using the walk-forward returns just written) → beta diagnosis
→ doc-metric check. On an unchanged checkout the tracked CSVs come back identical (ML
predictions can differ in the last floating-point digit); review `git diff --stat` after a run.

**Quoted numbers are checked.** Current-result numbers in `README.md` and
`reports/quant_research_report.md` are wrapped in invisible HTML-comment markers (an opening
`m:KEY` comment before the value and a closing `/m` comment after it; format in
`src/reporting/doc_metrics.py`). `python src/check_doc_metrics.py` recomputes every key from
the committed result files (`--list` prints them) and fails on any mismatch, on unknown keys, or
when a required headline metric is no longer marked in the README; `--fix` rewrites mismatched
values. `tests/test_doc_metrics.py` runs the same check in CI. Historical "before" numbers are
deliberately left unmarked. When editing results text, wrap new current-result numbers the
same way.

Or run research backtests and model validation step by step:

```bash
python src/train_ml_model.py
python src/train_xgboost_model.py
python src/multi_factor_backtest.py
python src/walk_forward_ml_backtest.py
python src/risk_managed_backtest.py
python src/generate_report.py
```

Run live signal generation for the simulated paper-trading workflow:

```bash
python src/live/generate_live_signals.py
```

This reads local prices only (prefers `data/paper/` when present, otherwise the checked-in
research snapshot under `data/`). It does not download. Refresh paper data first with
`make paper-data` if you want the latest closed session. A row dated after the last closed
NYSE session is rejected, so a leftover partial intraday bar cannot be scored.

The saved model (`results/live/latest_model.pkl`) is reused only while its metadata file
(`latest_model.meta.json`: dataset SHA-256, features, target, Random Forest parameters,
scikit-learn version, last label date) matches the current ML dataset; otherwise it is retrained.
The daily paper run rebuilds the dataset first, so the model now follows the data instead of
staying frozen at its first training run.

Run simulated paper trading:

```bash
python scripts/run_daily_paper_trading.py
python src/simulation/run_multi_day_simulation.py
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

Run tests:

```bash
pytest -q
```

Run the end-to-end smoke test runner:

```bash
python scripts/run_smoke_tests.py
```

Run a syntax smoke test across the source tree:

```bash
python -m compileall src scripts dashboard tests
```

## Command Shortcuts

The repository includes a `Makefile` with simple reproducibility shortcuts. These commands wrap
existing scripts only and are safe by default: they support local research, reporting, simulated
paper trading, and dashboard review. They do not enable live-money trading.

| Command | Purpose |
|---|---|
| `make install` | Install the exact locked environment: `pip install --require-hashes -r requirements.lock` (what CI uses). |
| `make install-loose` | Install only the direct dependencies from `requirements.txt` (pip resolves the rest). |
| `make lock` | Regenerate `requirements.lock` after editing `requirements.txt` (needs `pip install uv`). |
| `make test` | Run the automated test suite with `pytest -q`. |
| `make smoke` | Run the lightweight end-to-end smoke test runner. |
| `make signals` | Generate the paper-trading signal file from local prices (`data/paper/` if present, else the research snapshot). Does not download. |
| `make paper` | Run the local simulated paper-trading workflow with data refresh skipped (uses `data/paper/`). |
| `make paper-data` | Refresh the paper data dir `data/paper/` (prices, volume, SPY through the last closed session). Replaces the previous snapshot only after the download validates; never touches `data/`. |
| `make paper-data-check` | Data checks on `data/paper/` against its own manifest. |
| `make paper-status` | Print and write the paper account summary `results/paper/status.md` (active and recent alerts, last gate including non-blocking warnings, latest run, journal tail). |
| `make paper-daily` | Scheduled paper day: lock → refresh → data gate → paper day → rotating backup (keeps the newest `paper_trading.backup_keep` = 10) → status → weekly review. Exit 0 ok/skipped, 1 failed, 2 blocked, 3 locked. |
| `make paper-review` | Write this week's review to `results/paper/reviews/weekly-<YYYY>-W<ww>.md/.json` (`--week-of DATE` for another week), and rewrite the reviews of the earlier ISO weeks since the first completed run. |
| `make paper-backup` | Write a verified backup of the paper account to `backups/paper/` (restore: `python scripts/paper_backup.py restore FILE`). |
| `make dashboard` | Start the Streamlit dashboard. |
| `make report` | Regenerate research and risk summary reports. |
| `make health` | Run the operational health check (includes the data checks below; scores local paper/sim outputs when present). Writes `results/operations/local_system_status.md`; does not overwrite the committed checkout report. |
| `make health-checkout` | Write the committed checkout health report (`reports/system_status.md`; gitignored paper/sim outputs counted as absent). |
| `make research` | Regenerate every committed research artifact in dependency order, then verify the numbers quoted in the docs. |
| `make doc-metrics` | Only verify quoted numbers in `README.md` / `reports/quant_research_report.md` against the result files. |
| `make data-check` | Data freshness, alignment, quality and manifest checks; writes the snapshot-stable `reports/data_quality_report.md` and the live lag to `results/operations/local_data_quality_report.md`. |

## Paper Trading Workflow

The paper-trading workflow is local and simulated by default. It refreshes data, runs a pre-run
data gate, rebuilds features, generates signals, applies safety checks, routes orders through the
simulated broker, snapshots and reconciles the result, appends the journal, updates risk reports,
and refreshes dashboard inputs. Nothing is sent to any real broker.

Paper and research data are separate directories:

| Directory | Used by | Written by |
|---|---|---|
| `data/` (checked in) | `make research`, multi-day simulation, reports, doc-metric checks | only an explicit `python src/data_loader.py` without `--paper` (research re-download) |
| `data/paper/` (gitignored) | the daily paper workflow: gate, features, ML dataset, signals, simulated fills | `python src/data_loader.py --paper` / the daily runner's refresh |

The paper dir is `paper_trading.data_dir` in `config/platform_config.json`, overridable with
`$PAPER_DATA_DIR` or `--data-dir`; it is refused if it resolves to `data/`. Each paper refresh
downloads into a staging folder and replaces the current price, volume, benchmark and manifest
files only after the panel is non-empty and aligned, the last date is the last NYSE session
before the exclusive end, and already-held history is still present. Already-held Yahoo
auto-adjusted closes (prices and the SPY benchmark) that changed by more than 0.5%
(data_checks.history_revision_threshold, fixed a priori) are recorded in
data/paper/history_revisions.json and shown as a non-blocking data-gate WARNING, because
a restatement for dividends, splits or vendor corrections is not rewritten into past paper
NAV and can look like a holding-period gap. The new snapshot is still installed. A failed
or truncated Yahoo response leaves the previous snapshot in place; derived feature files are
not touched.
The same refresh writes a paper-local membership file (`data/paper/universe_sp500_membership.csv`)
by keeping the checked-in research history and appending later month-end S&P 500 snapshots from
the same constituents source; a fetch failure keeps the last good paper (or research) copy.
The research membership file under `data/` is never rewritten. Signals and the data gate use the
paper-local file when it exists. The new snapshot writes `data/paper/data_manifest.json` (SHA-256
of the three dated inputs), so the gate's manifest check catches a paper file edited after the
refresh, and every run's `run.json` records the files and dates the gate saw. The risk-report
step still summarises the research backtest from `data/` (read-only).

Run the daily workflow (full refresh of price, volume and SPY through today into `data/paper/`
with `src/data_loader.py`, then the paper day):

```bash
python scripts/run_daily_paper_trading.py
```

Run the same workflow without downloading fresh data (`make paper`):

```bash
python scripts/run_daily_paper_trading.py --skip-data-refresh
```

### Paper-run operations

| Safeguard | Behaviour |
|---|---|
| Pre-run data gate | Runs the data checks with staleness raised to **ERROR** (`data_checks.paper_stale_severity`); any data ERROR blocks the run before features/signals/orders, prints the reasons and exits with code 2. `make data-check`, `make health` and research keep staleness at WARNING. `--as-of YYYY-MM-DD` sets the freshness reference date (default: the last closed NYSE session in New York time). Without `--as-of`, a row dated after that session (a partial intraday bar from a refresh during US market hours) is an ERROR (`data_checks.incomplete_session_severity`). |
| Idempotency | The key is the signal date (latest local price date). A rerun for a completed date logs `already completed …; skipping` and trades nothing. `--force` replaces only the most recent run: its pre-run state is restored first, so the day is re-simulated once, not stacked. Dates older than the latest completed run are refused. Any failure before the run folder is published restores `results/simulation/*` and leaves no new run folder; a failed `--force` replacement restores the previous run folder. |
| Dated snapshot | `results/paper/runs/<signal date>/`: `run.json` (metadata, NAV, data-gate and reconciliation results, and a `catchup` object when the run skipped sessions since the previous completed run), `start_state.json` / `end_state.json` (cash + positions), `positions_start.csv` / `positions_end.csv`, `orders.csv`, `fills.csv`, `rejected.csv`, and `pre_run_state/` (copy of the simulation files used by `--force`). Written to a staging folder and moved into place atomically; the rollback copy of the simulation state is kept until that move succeeds. |
| Reconciliation | Before trading: starting cash/positions must equal the previous run's `end_state.json`, and the previous `start_state.json` + `fills.csv` must reproduce that end state (cash ± $0.01, quantity ± 1e-6). A mismatch blocks the run (override: `--allow-reconciliation-mismatch`) and is an **ERROR** in `make health` (`paper_reconciliation`) until a clean run. After trading the same replay checks the new run. |
| Alerts | Local only: appended to `results/paper/alerts.jsonl`, mirrored to `results/operations/platform_events.jsonl` (`paper_alert`) and printed as `ALERT [...]` lines; nothing is emailed or messaged. Kinds: `data_gate_blocked` (ERROR), `reconciliation_mismatch` (ERROR, pre- or post-run), `drawdown_halt` (WARNING, rebalance skipped), `run_blocked` (WARNING, e.g. out-of-order date), `run_failed` (ERROR, a workflow step such as data refresh failed; the last good paper snapshot is left in place), `backup_failed` (WARNING, an operational backup attempt failed; the last good archive is kept), `paper_run_catchup` (WARNING, a completed run skipped one or more NYSE sessions since the previous completed run; one-time, recorded again as `catchup` in that run's `run.json`). |
| Status summary | `results/paper/status.md` / `status.json`, rewritten after every gate decision, run, alert, failed step, backup and restore, and by `make paper-status` (`python scripts/paper_status.py --strict` exits 1 on an active ERROR). Active alerts reflect the current state (last gate, including non-blocking data-check warnings such as stale paper membership or restated Yahoo history, last uncleared workflow failure, last reconciliation, latest run's halt flag, and a missed close after the latest completed paper run) and clear after a clean run or a later successful skip of an already-completed date; warning-only gates, a stale-run finding and a stale, missing or corrupt backup finding are not written to `alerts.jsonl`, whose history stays for blocks, mismatches, halts, failed steps, failed backups and tracking breaches. A failed refresh that kept the last good snapshot used to leave only `results/paper/latest_run.md` and the process exit code, so `make paper-status` and `make health` could still look OK. |
| Run freshness | After a local paper history exists, `make paper-status`, `make health` and the weekly review compare the latest completed signal date with the last closed NYSE session. One or two missed closes is a WARNING (`paper_trading.stale_run_severity`); three or more (`paper_trading.stale_run_error_after_sessions`, fixed a priori as more than half a five-session week without marking the book) is an ERROR, so `paper-status --strict` fails. A fresh checkout with no journal or run folders is silent. The finding is not written to `alerts.jsonl` and clears once `make paper-daily` (or a skip of an already-completed date after a passing gate) brings the latest completed signal date up to the last closed session. That one run marks only the latest closed session: any earlier missed sessions stay unmarked in the journal and remain listed as missed in the weekly reviews for their weeks. So that the jump is not silent, a run that completes after skipping one or more NYSE sessions since the previous completed run stores a `catchup` object in its `run.json` (`previous_signal_date`, `sessions_skipped`, `skipped_sessions`) and raises one `paper_run_catchup` WARNING in `alerts.jsonl`; `make paper-status` notes the catch-up under the latest run. A first run has no previous run and no catch-up, and a `--force` replacement of the same date does not alert again. |
| Backup freshness | After an operational backup has been written (`make paper-daily` or `make paper-backup`), `make paper-status`, `make health` and the weekly review compare the last successful archive with the last closed NYSE session (`results/paper/last_backup.json`) and check that the recorded file still exists and passes `verify_backup`. A failed last attempt is a WARNING and a one-time `backup_failed` alert. One or two missed backup sessions is a WARNING (`paper_trading.stale_backup_severity`); three or more (`paper_trading.stale_backup_error_after_sessions`, fixed a priori as more than half a five-session week without a recoverable snapshot) is an ERROR, so `paper-status --strict` fails. A recorded last successful archive that is missing (`paper_backup_missing`) or fails its SHA-256 manifest check (`paper_backup_corrupt`) is an ERROR: the record is not a recoverable snapshot. A machine that has never used the backup commands (no record and no archive under `backups/paper/`) is silent. If `results/paper/last_backup.json` is missing while archives exist under `backups/paper/` (for example after restoring an archive written before the record existed, or after the record was deleted), the freshness, missing and corrupt checks have nothing to read and used to be skipped silently; this is now a WARNING `paper_backup_unrecorded`. The archives are only listed, not adopted as the recover point, because `pre-restore-*` safety copies and archives of other states can sit in the same folder. A record that exists but is not a readable JSON object is a WARNING `paper_backup_record_unreadable`. Both clear once `make paper-backup` or `make paper-daily` writes a verified archive and records it. The stale, missing and corrupt findings are not written to `alerts.jsonl` and clear once a later successful, verifiable backup is current. A backup-only failure does not change the paper-run exit code. |
| Lock | Every paper run (`scripts/run_daily_paper_trading.py`, `make paper`, `make paper-daily`) takes `results/operations/paper_daily.lock` (atomic create; pid, host, start time). A second run exits with code 3, a `run_blocked` alert and no trading. `make paper-data` (`python src/data_loader.py --paper`, including `--seed-from-research`) and `python scripts/paper_backup.py backup` / `restore` / `prune` take the same lock, so they cannot swap `data/paper/` or the paper account (or delete archives) while a run is writing it; if the lock is held they exit with code 3 without changing anything (and record a `run_blocked` alert). `verify`, `list` and `prune --dry-run` are read-only and do not take it. A stale lock (pid gone on this host, older than `paper_trading.lock_stale_hours` = 6, or unreadable for > 30 s) is removed with a log line. |
| Weekly review | `results/paper/reviews/weekly-<ISO week>.md/.json` from `journal.csv`, `alerts.jsonl` and `gate_history.csv` (one row per gate decision, with error and warning counts): runs, NYSE sessions in the week through the last closed session / missed sessions after the first completed run, NAV start → end, PnL incl. costs, return, trades/rejections, turnover total and per run, worst drawdown, halts, reconciliation mismatches, ADV clips, forced reruns, alerts by kind, and gate checks / blocks / with-warning counts / block rate. Runs count by signal date; alerts and gate checks by UTC timestamp. Days before the account's first run are not counted as missed. A failed, stale, missing or corrupt operational backup is listed when a backup record exists. Written by `make paper-daily` and `make paper-review`, which also rewrite the reviews of every earlier ISO week from the first completed run up to the reviewed week. A week in which no run happened used to get no review at all, so its missed sessions were listed nowhere once the stale-run finding cleared; the rewritten reviews list them. A rewritten earlier week leaves out the backup section, because the backup record describes the account now, not that week. |
| Backup / restore | `python scripts/paper_backup.py backup [--out FILE] [--force]`, `verify FILE`, `restore FILE [--force]`, `list`, `prune [--kind daily|manual|pre-restore] [--keep N] [--dry-run]` (deletes all but the newest `N` matching archives under `backups/paper/` while never deleting the archive referenced by `results/paper/last_backup.json`; `--dry-run` previews without deleting or taking the lock), (one line per archive under `backups/paper/`: integrity check, creation time, file count, latest journal or ledger signal date and price-column count, so a `pre-restore-*` safety copy of another state can be told apart from the account's own archives before a restore; read-only). Each verified archive is also compared with the current paper state under the root by SHA-256 of every state file, and marked `[same as current state]` or `[differs from current state: …]` (changed files, files only in the archive, files only in the current state). On this checkout the two archives of the real account, `paper-daily-20261109T171338Z.tar.gz` and the safety copy `pre-restore-20261208T170342Z-98591e.tar.gz`, have the same latest signal date and price-column count, so those details alone did not show which archives hold the current account. The comparison leaves out `results/paper/status.json` and `status.md`, which every status check rewrites (both real-account archives differ from disk only in those two files), and `results/paper/last_backup.json`, which is written after a backup is taken. Each takes `--root DIR`, default the current directory, for the checkout holding the paper state). The `.tar.gz` holds `results/paper/`, `data/paper/` and the top-level `results/simulation/` broker state (needed so the next run reconciles), plus `BACKUP_MANIFEST.json` with SHA-256 and size per file. Verify rejects modified, missing, unlisted, absolute or `..` members. Restore verifies first, refuses to overwrite existing state without `--force`, writes a `pre-restore-*.tar.gz` safety backup when forced, extracts to a staging folder, re-checks every hash, then swaps the folders in. The previous state is moved aside and kept until every source is installed; if installing the archive fails, the previous state is put back automatically (if that rollback also fails, the error names the hidden folder and safety backup retained for recovery). Before anything is written, restore also compares the archive with the paper state it is about to replace (the same comparison as `list`): the refusal without `--force` says whether the archive holds the same or a different paper state, and a forced restore that installs a different state prints a `WARNING` naming the `pre-restore-*` safety backup of the replaced state. The warning does not block the restore, because going back to an older or different state can be intended. After a successful restore, `last_backup.json` is repointed at the restored archive, dated with that archive's own `created_at`: the archive carries the `last_backup.json` of the moment it was written, which names an earlier backup, so without this a restore could be followed by a stale or missing backup finding. Restore then immediately refreshes `results/paper/status.md` and `status.json` under the lock so the status views reflect the restored account and updated backup record instead of the pre-backup snapshot inside the archive. A failed, stale, missing or corrupt operational backup is visible in `make paper-status` and `make health` (see Backup freshness). `backups/` is gitignored. |
| Rebalance order | Each paper rebalance executes all sells first, then sizes buys from the cash on hand after those sells (pro-rata scale-down with a `BUYS_SCALED_TO_CASH` warning only if the existing allocation and fill buffers are not enough). Cash never goes negative and buys are not rejected just because exits had not filled. The multi-day simulation now runs the same shared helper (`execute_rebalance_orders` in `src/execution/simulated_broker.py`; trial log row 45, increment 0). It already sorted sells first and never needed a buy scale-down, so its outputs are byte-identical and its checked-in numbers are unchanged. |
| Tracking vs backtest | After every run, `results/paper/tracking.csv` compares the paper account with a frictionless backtest of the same signals (each run now stores `targets.csv` and `prices.csv`): **holding gap** = paper return between runs (`nav_start_i / nav_end_{i-1} - 1`) minus the previous run's target weights at the two runs' prices; **cost ratio** = realized rebalance cost per traded dollar / modeled commission + slippage + half-spread (17 bps; impact not modeled); **weight deviation** = Σ\|realized − target\| after the rebalance. Fixed thresholds (`paper_tracking`, set 2026-11-09 from the simulator design before any result was computed; not tuned): gap > 50 bps WARNING, > 200 bps ERROR; weekly cumulative gap > 100 bps WARNING; weight deviation > 10% of NAV WARNING; cost ratio outside 0.75–2.0 WARNING (only when traded ≥ 0.5% of NAV). Intervals after a drawdown halt, without targets, or with > 5% of target weight unpriced are skipped. Breaches raise a `tracking_breach` alert and show in `status.md`; the weekly review adds cumulative gap, tracking error (std of gaps), largest gap, mean cost ratio and largest weight deviation. Engineering check only; not a strategy trial and no research output changes. |
| Journal | `results/paper/journal.csv` and `results/paper/journal.md`: one row per signal date with NAV, PnL vs previous run, return, trades, rejected orders, turnover, drawdown, drawdown-halt flag, vol scale, ADV clips (target weights clipped / orders clipped), data-check status and reconciliation status. `results/paper/ledger.csv` is the run ledger. Reruns replace rows instead of duplicating them; duplicate ledger rows are a health ERROR. |

Snapshots, ledger and journal are **not committed**: `results/` is gitignored because this is
operator-local state that changes every trading day (committing it would churn history and mix
one machine's paper account into the research repo). Back up `results/paper/` if you want to keep
the paper account across machines. `reports/paper_trading_journal.md` stays as the place for
manual review notes.

End-to-end paper day after refreshing data with the loader:

```bash
python src/data_loader.py --paper                         # data/paper/: prices + volume + SPY through today
python src/check_data.py --paper                          # paper checks (staleness WARNING here, ERROR in the gate)
python scripts/run_daily_paper_trading.py --skip-data-refresh
cat results/paper/journal.md
make paper-status                                         # summary + alerts -> results/paper/status.md
python scripts/run_daily_paper_trading.py --skip-data-refresh   # rerun: "already completed ... skipping"
python scripts/run_daily_paper_trading.py --skip-data-refresh --force   # replace that day once
make health
make paper-backup                                         # backups/paper/paper-backup-<UTC>.tar.gz
python scripts/paper_backup.py verify backups/paper/paper-backup-<UTC>.tar.gz
```

Scheduling examples (cron and a systemd timer; not installed by this repo) are in
`docs/operational_workflow.md`. The dashboard's "Paper Account" tab shows the current paper status (recomputed read-only
from `results/paper/`, like `make paper-status`, not the last written `status.json`), the
journal NAV and recent alerts.

Paper refreshes run yfinance without its progress bar and do not request excluded symbols
(BK), so paper logs show one summary line per file instead of the download bar. Staging
folders (`.refresh-*` under the paper dir) are removed after each attempt, including leftovers
from a crashed run.

`git status` stays clean: the refresh, features and ML dataset all go to `data/paper/`, so
`make research` keeps reading the checked-in snapshot without any restore step. Offline demo:
`python src/data_loader.py --paper --seed-from-research` copies the checked-in inputs into
`data/paper/`; their last date is 2026-10-30, so add `--as-of 2026-10-30` to the paper run (the
gate blocks otherwise).

Run a multi-day operating-loop simulation:

```bash
python src/simulation/run_multi_day_simulation.py
```

Useful simulation options:

```bash
python src/simulation/run_multi_day_simulation.py --rebalance-frequency daily
python src/simulation/run_multi_day_simulation.py --start 2025-08-01 --end 2025-12-31
```

The simulated broker tracks:

- Cash and portfolio value.
- Long-only positions.
- Trade history and rejected orders.
- Slippage-adjusted fill prices.
- Transaction costs.
- Portfolio snapshots and execution logs.
- Stale signal and missing price diagnostics.

The workflow never submits orders anywhere: there is no broker connection or broker API client in
the repository (an unused Alpaca paper-API executor was removed), and
`tests/test_no_broker_connection.py` fails if one is added. The only network access is the Yahoo
price download in `src/data_loader.py`.

## Strategy And Validation

The research stack combines transparent factor models with machine-learning ranking:

- 12-month momentum: `Price(t) / Price(t - 252) - 1`.
- Short-term momentum: `Price(t) / Price(t - 21) - 1`.
- 21-day rolling volatility.
- Random Forest return-ranking model using 1-month forward returns as labels.
- XGBoost training entrypoint for comparison experiments.
- Expanding-window walk-forward validation with **nested / anchored model selection**.

The reported outer walk-forward schedule is:

| Train Period | Test Period |
|---|---|
| 2018-2021 | 2022 |
| 2018-2022 | 2023 |
| 2018-2023 | 2024 |
| 2018-2024 | 2025 |
| 2018-2025 | 2026 (through 2026-09-30) |

**Nested selection (default on):** for each outer year fold, a small candidate menu
(`ridge_1`, `rf_shallow`, `rf_default`) is scored on **inner** expanding year folds that use
only the purged outer training sample (month-end subset for speed). The winner is refit on the
full outer train set and then applied to the outer test year. Purge/embargo (21-day labels)
apply to both outer and inner folds.

Default **inner score** is `cost_aware_sharpe` (`research.nested_inner_score`): annualized Sharpe
of equal-weight long/short month-end returns after `turnover × transaction_cost` and stock-borrow /
financing on the signed weight book. Alternatives: `icir` = mean(IC)/std(IC), and legacy
`rank_ic`. Inner books use the **same construction as the outer research book**: sector-demeaned
ranking, sector net caps, gross P&L as `sum(w·r)` on those capped weights, and (with
`research.nested_inner_vol_targeting: true`, default) the same causal EWMA vol-target scale,
estimated only from each candidate's *earlier* inner-validation net returns — never the outer
test fold. This reduces hyperparameter peeking into the test year; it does **not** remove bias
from the candidate menu itself or from repeated research iteration. Selection log:
`results/reports/nested_model_selection.csv`. Disable with `research.nested_walk_forward: false`.

**Selection rule (decided a priori, before regenerating results).** Inner cost-aware Sharpe
scores for the three candidates are typically negative and within a few tenths of each other,
estimated from only 12–60 inner months. Taking the argmax of such noisy scores lets sampling
noise pick the model each year. The default rule is therefore the cross-validation **one-SE
rule** (`research.nested_selection_rule: one_se_fallback`): a pre-declared default model
(`research.nested_default_model: rf_default`, the production model used by the non-nested path)
is kept unless the best inner candidate beats it by more than
`research.nested_selection_se_threshold` (1.0) standard errors of the **paired per-month
difference** in inner net returns (per-date IC differences for `rank_ic`/`icir`). We chose a
fallback over an ensemble as the primary rule because it keeps a single, auditable production
model and changes nothing unless there is evidence; the threshold (1 SE) is the textbook value,
not tuned. Alternatives behind config: `best` (legacy argmax) and `ensemble_equal` (equal-weight
blend of all candidates, each z-scored with its own *training-set* prediction mean/std). The rule
was fixed before looking at the regenerated walk-forward numbers; switching rules because of the
outer-test result would be test-set selection.

**Inner borrow.** With `research.nested_inner_name_level_borrow: true` (default), inner shorts are
charged from the same point-in-time HTB tier panel as the outer book (ADV$ + volatility proxy
from data on/before each inner date, plus static overrides), instead of the flat GC rate.

**Beta-neutral long/short construction (design fixed a priori, before any backtest; trial log
rows 41–42).** The benchmark-relative tests showed the walk-forward L/S book carried β ≈ 0.5
despite being dollar-neutral. Research L/S books (walk-forward ML, multi-factor, and the nested
inner scorer) therefore balance *beta* rather than dollars by default
(`research.beta_neutral: true`):

- **Benchmark: SPY** (`data/benchmark_prices.csv`). It is investable (the natural hedge), a
  standard market proxy, and independent of our survivorship-biased ticker list; the
  equal-weight universe would contain each stock itself and inherit the universe bias.
- **Per-name beta:** OLS slope of daily returns on SPY over the trailing
  `beta_lookback_days = 252` trading days ending at the rebalance date's close (data available
  at that date only), requiring `beta_min_obs = 126`; names with too little history get β = 1.
  Betas are **Blume-shrunk** toward 1: `β = 2/3·β_raw + 1/3` (`beta_shrinkage = 1/3`), the
  classic adjustment for mean reversion and estimation noise in betas.
- **Leg scaling:** with long gross L, short gross S and leg betas B_L = Σ w_i β_i (longs),
  B_S = Σ |w_j| β_j (shorts), scale the long leg by `a` and the short leg by `b` so
  `a·B_L = b·B_S` while `a·L + b·S` keeps the book's gross. The long/short gross ratio is
  bounded to `[1/beta_neutral_max_leg_ratio, beta_neutral_max_leg_ratio]` with ratio 2.0; if
  the bound binds, the residual beta is accepted and reported.
- **Constraint interaction:** leg scaling and the sector net caps are applied alternately
  (up to 5 rounds) so both hold approximately; vol targeting then scales the whole book
  uniformly (beta stays ≈ 0); turnover and name-level borrow are charged on the final weights;
  eligibility/ADV filters are upstream and unchanged.
- Momentum-only and the long-only paper/sim paths are unchanged.

**EWMA beta estimator (design fixed a priori, before any backtest; trial log row 43 — one
trial).** The 252-day equal-weight OLS beta reacts slowly, and the multi-factor book kept a
realized SPY beta ≈ -0.2 with ex-ante beta ≈ 0 (diagnosis in
`reports/quant_research_report.md`, "Beta-Neutral Construction"). The beta estimator is now a
config choice, `research.beta_estimator: ols | ewma`, with **`ewma` the declared default**:

- **Weighted OLS slope** of daily stock returns on SPY with exponentially decaying weights
  `w_k ∝ 0.5^(k / h)` (k = trading days before the rebalance close, k = 0 is the rebalance day),
  **half-life `h = beta_ewma_half_life_days = 63`** (one quarter). Rationale: a quarter is the
  usual horizon over which factor-portfolio composition and sector/style betas drift, it is a
  quarter of the 252-day window (so the estimate still averages ≈ 180 effective days —
  `(1+λ)/(1-λ)` with `λ = 0.5^(1/63)` — and is not dominated by noise), and it is the
  RiskMetrics-style choice used for medium-horizon equity risk models. It was not tuned; no
  other half-life is run.
- Same window (`beta_lookback_days = 252`, weights renormalised within it; the 252-day-old
  observation keeps 0.5^4 ≈ 6% of the newest weight), same `beta_min_obs = 126`, same Blume
  shrinkage toward 1 (`beta_shrinkage = 1/3`), same β = 1 fallback, still causal (only closes
  on/before the rebalance date).
- Applied consistently: multi-factor, walk-forward ML outer book, and the nested inner scorer
  all read the same panel. `beta_estimator: ols` reproduces fe8b173 exactly.
- Default stays `ewma` whatever the outcome: reverting because the outer test got worse would
  be test-set selection. The walk-forward re-run under the new estimator is reported as part of
  this single trial, not as a separate variant.

Forward returns are used only as labels or realized outcomes. They are not used to form live
signals.

## Quant Research Concepts Demonstrated

- Factor research: momentum, short-term return, volatility, and ML-derived ranking features.
- IC testing: rank information coefficient analysis for factor quality review.
- Walk-forward validation: expanding-window training, nested/anchored inner model selection, and out-of-sample test periods.
- Transaction-cost-aware backtesting: turnover and cost assumptions included in strategy evaluation.
- Volatility targeting: volatility-adjusted sizing utilities and risk-managed backtest outputs.
- Portfolio constraints: long-only weights, max position sizing, exposure diagnostics,
  concentration checks, and liquidity-aware controls where data is available.
- Execution simulation: simulated broker with cash, positions, fills, slippage, transaction costs,
  rejected orders, and paper-trading logs.
- Operational monitoring: structured logs, run metadata, config snapshots, health reports, and stale
  signal checks.

## Risk Controls
- Drawdown halt (paper/sim): when portfolio drawdown reaches `risk_limits.max_drawdown_warning` (default **-10%**), the paper/sim rebalance is **skipped** (book frozen) so the process does not add risk or rotate into cash during the breach. Health monitoring emits a WARNING at the same threshold.

The platform includes reusable controls and diagnostics intended to make portfolio behavior more
auditable:

- Max position sizing.
- Sector exposure tracking and limits.
- Gross and net exposure tracking.
- Concentration metrics and top-holdings reports.
- Turnover-aware transaction cost calculations.
- Volatility-adjusted sizing utilities.
- Liquidity and average daily dollar volume filters when volume data is available.
- Rolling volatility, rolling Sharpe, rolling drawdown, and rolling beta analytics.
- Long-only paper-trading mode by default.
- No-shorting and no-leverage checks in the simulated broker.
- Missing price, stale signal, duplicate ticker, and abnormal target-weight checks.
- Structured operational logs, run metadata, config snapshots, and health monitoring.

These controls are designed to make unrealistic assumptions visible. They are not presented as a
complete production risk system.

## Results Summary

Headline multi-factor metrics below are recomputed from the committed artifact
`results/multi_factor_results.csv` (`portfolio_return` column) using the project's
`calculate_performance_metrics` helper, with the PIT eligibility filter, **HTB borrow tiers**,
**sector-neutral construction**, **beta-neutral legs** (SPY, EWMA betas with 63-day half-life,
see design above), and **EWMA
volatility targeting** (`research.vol_estimator=ewma`, target 15% ann. vol, half-life 3 periods, scale clipped to
[0.5, 1.5]; `realized` remains available). Sample window:
**2019-01-31 → 2026-09-30** (<!--m:mf.n-->93<!--/m--> month-end observations). Ending wealth in
`results/multi_factor_equity_curve.csv` is **<!--m:mf.ending_wealth-->1.2529<!--/m-->**, matching **<!--m:mf.cumulative-->25.29%<!--/m-->** cumulative return.
Regenerating with `make report` writes the same family of numbers to local
`results/reports/summary_report.md` / `.csv` (gitignored).

| Metric | Value from `results/multi_factor_results.csv` |
|---|---:|
| Annual return | <!--m:mf.annual_return-->4.76%<!--/m--> |
| Annual volatility | <!--m:mf.annual_volatility-->19.27%<!--/m--> |
| Sharpe ratio | <!--m:mf.sharpe-->0.25<!--/m--> |
| Max drawdown | <!--m:mf.max_drawdown-->-41.35%<!--/m--> |
| Cumulative return | <!--m:mf.cumulative-->25.29%<!--/m--> |
| Average one-way turnover (rebalance log, after first) | <!--m:mf.turnover_avg-->123.91%<!--/m--> |
| Mean vol scale | <!--m:mf.vol_scale-->0.89<!--/m--> |

History: dollar-neutral (e433b15) 6.43% / 20.88% vol / Sharpe 0.31 / -42.40% / +38.82%;
beta-neutral with 252-day OLS betas (fe8b173) 4.98% / 19.33% / 0.26 / -41.04% / +27.29%.
Ex-ante SPY beta is ≈ 0 on <!--m:mf.ex_ante_neutral_count-->91<!--/m--> of <!--m:mf.n-->93<!--/m--> rebalances (the 2:1 leg ratio bound binds twice), but the
**realized** beta stays ≈ <!--m:rel.mf.spy.beta-->-0.19<!--/m--> (SPY) / <!--m:rel.mf.ew.beta-->-0.30<!--/m--> (EW) with either estimator. The diagnosis
(`research/diagnose_multi_factor_beta.py`, written up in the report) points to a **horizon
mismatch**, not beta drift: on daily data the held names' betas — even measured with look-ahead
over the following year — net to ≈ +0.07, but on monthly returns the short leg (recent winners,
weak 12-month momentum) moves 1.13× the market and the long leg 0.97×. The EWMA estimator
(trial 43) targets drift, so as the diagnosis predicted it barely changed the realized beta; the
default stays `ewma` because it was declared before the run.

These are research outputs from the current committed backtest series, not forward-looking
claims. Interpret them with the limitations below (residual survivorship bias, static sector map,
simplified transaction costs, idealized execution).

### Walk-forward ML (regenerated 2026-11-09, beta-neutral legs with EWMA betas + one-SE nested selection)

From `results/walk_forward_metrics.csv`, regenerated with month-end rebalancing, purge/embargo,
research L/S gross 2.0 (base, before vol scale), PIT eligibility, HTB tiers, sector neutrality,
**beta-neutral legs** (SPY, EWMA betas with 63-day half-life; the nested inner scorer uses the
same panel), **EWMA vol targeting**, and nested `cost_aware_sharpe` under the pre-declared **`one_se_fallback`** rule
(see "Selection rule" above). Distinct from paper `MAX_GROSS_EXPOSURE=1.0`.
Sample: **2022-01-31 → 2026-09-30** (<!--m:wf.n-->57<!--/m--> periods). Mean research vol scale ≈ **<!--m:wf.vol_scale-->1.14<!--/m-->**.

| Metric | β-neutral, EWMA betas (current) | β-neutral, OLS betas (fe8b173) | Dollar-neutral (147723c) |
|---|---:|---:|---:|
| Annual return | <!--m:wf.annual_return-->6.30%<!--/m--> | 5.97% | 11.62% |
| Annual volatility | <!--m:wf.annual_volatility-->14.05%<!--/m--> | 13.98% | 16.29% |
| Sharpe ratio | <!--m:wf.sharpe-->0.45<!--/m--> | 0.43 | 0.71 |
| Max drawdown | <!--m:wf.max_drawdown-->-14.59%<!--/m--> | -15.94% | -20.08% |
| Cumulative return | <!--m:wf.cumulative-->28.84%<!--/m--> | 26.84% | 62.96% |
| Realized beta vs SPY (HAC regression) | <!--m:rel.wf.spy.beta-->0.11<!--/m--> | 0.14 | 0.54 |

The EWMA estimator moved walk-forward numbers only slightly (Sharpe 0.43 → 0.45, realized SPY
beta 0.14 → 0.11); differences this small are noise at T = 57. Beta-neutral legs (fe8b173) cut
realized SPY beta from 0.54 to 0.14 (ex-ante beta ≈ 0 at every
rebalance) and lowered volatility and drawdown, but **halved the return and Sharpe**: much of the
dollar-neutral book's performance was market exposure in a rising market, as the
benchmark-relative tests had suggested. **Every outer year still chose `rf_default`** (fallback
in 2022, 2023, 2025; `rf_default` was the inner-best in 2024 and 2026). The
`paired_mean_diff` / `paired_se` columns in `results/reports/nested_model_selection.csv` show the
challenger was always well within one standard error.

Honest caveats:
- The designs were fixed and logged (trial log rows 41–42, then 43 for EWMA betas) before running; we keep it as the
  default even though Sharpe fell, because switching back on the basis of these outer-test
  numbers would be test-set selection, and market-neutral alpha is the research question.
- Pre-beta-neutral history for this section: the improvement of the one-SE rule versus the
  previous argmax snapshot (0.63% / Sharpe 0.04 / -22.46% /
  -4.18%) comes from **not switching models on noise**, not from new predictive signal.
- `rf_default` is itself a researcher choice made after earlier iterations on this same
  history, so the one-SE anchor inherits that research-iteration bias.
- Sensitivity only (not used to choose the default): legacy `best` gives 0.63% / Sharpe 0.04 /
  -22.46% / -4.18% (identical with or without inner HTB borrow — name-level borrow shifts inner
  scores by ~0.01 but does not change any argmax); `ensemble_equal` gives 12.45% / 17.69% vol /
  Sharpe 0.70 / -17.20% / +67.75%.
- A 57-month Sharpe has a wide confidence interval (roughly ±0.85 at 95%), and the
  survivorship, static-sector and simplified-cost limitations below still apply.

### How much could be luck? (significance, regenerated 2026-11-09)

`python src/run_significance_report.py` (or `make significance`) writes
`results/significance_report.csv` (absolute Sharpe) and `results/benchmark_relative_report.csv`
(alpha / beta / information ratio). Code: `src/reporting/significance.py`,
`src/reporting/trial_log.py`; settings: `config/platform_config.json` → `significance`.

- **Stationary block bootstrap** (Politis–Romano) 95% percentile CI of the annualized Sharpe:
  5,000 resamples, seed 42, mean block length 4 months (monthly) / 13 days (daily) ≈ T^(1/3).
  `bootstrap_method: circular` is also available.
- **Probabilistic Sharpe Ratio** PSR(0) (Bailey & López de Prado 2012): probability the true
  Sharpe is > 0 given T, sample skewness and (non-excess) kurtosis.
- **Deflated Sharpe Ratio** (Bailey & López de Prado 2014): PSR measured against SR0, the
  expected best Sharpe of `n_trials` skill-less trials with cross-trial Sharpe variance V[SR].

#### Trial log and the number of trials

`research/trial_log.csv` lists every research variant whose result was observed (date, commit,
family, description, `trial_increment`, `reported_sharpe`), backfilled from git history and the
README/report snapshots. **Rule: append the row before running a new variant or test** (use
`commit=pending` until it is committed), then fill in `reported_sharpe` if one is observed.
Never delete rows for variants that "didn't work". Full rules (increments, pre-logging steps,
how N feeds the DSR): [`research/README.md`](research/README.md).

`n_trials = Σ trial_increment + significance.trial_padding` = **<!--m:trials.logged-->43<!--/m--> logged + <!--m:trials.padding-->14<!--/m--> padding = <!--m:trials.n-->57<!--/m-->**.
The 43 rows: 18 walk-forward ML variants (two whose Sharpe was seen but not recorded), 10
multi-factor, 1 momentum-only, 4 ML baseline models, 3 nested candidates, 5 multi-day sim
variants, and 2 benchmark-relative tests; the beta-neutral rows (41–42) and the EWMA-beta row (43, one
trial covering the multi-factor book and the walk-forward re-run under the same estimator) were
logged before running. The fixed
padding of 14 covers unrecorded pre-2026-11 iterations and never-swept researcher choices
(long/short counts, lookbacks, target vol, half-lives, thresholds). This is probably still an
undercount, so `significance_report.csv` also gives DSR at N = 15, 50, 100 and 200.

**V[SR]** is the sample variance of each family's logged `reported_sharpe` values: stdev of
annualized Sharpe ≈ <!--m:trials.wf.sd-->0.26<!--/m--> (walk-forward), <!--m:trials.mf.sd-->0.28<!--/m--> (multi-factor), <!--m:trials.sim.sd-->0.05<!--/m--> (multi-day sim; the sim
variants are near-duplicates, so this understates the search). `deflated_sharpe_ratio_pooled_var`
repeats DSR with the variance pooled over all <!--m:trials.pooled_count-->32<!--/m--> logged Sharpes (stdev ≈ <!--m:trials.pooled_sd-->0.29<!--/m-->) as a more
conservative check. The trials are not independent; the standard DSR treatment as independent
errs toward a larger SR0.

| Series (N = <!--m:trials.n-->57<!--/m-->) | T | Sharpe | 95% block-bootstrap CI | P(boot SR ≤ 0) | PSR(0) | SR0 | DSR | DSR (pooled V) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Walk-forward ML, beta-neutral (monthly, 2022-01 → 2026-09) | <!--m:sig.wf.n_obs-->57<!--/m--> | <!--m:sig.wf.sharpe-->0.45<!--/m--> | <!--m:sig.wf.ci-->[-0.41, 1.27]<!--/m--> | <!--m:sig.wf.p_le_zero-->14.6%<!--/m--> | <!--m:sig.wf.psr-->0.84<!--/m--> | <!--m:sig.wf.sr0-->0.59<!--/m--> | **<!--m:sig.wf.dsr-->0.37<!--/m-->** | <!--m:sig.wf.dsr_pooled-->0.32<!--/m--> |
| Multi-factor L/S, beta-neutral (monthly, 2019-01 → 2026-09) | <!--m:sig.mf.n_obs-->93<!--/m--> | <!--m:sig.mf.sharpe-->0.25<!--/m--> | <!--m:sig.mf.ci-->[-0.38, 0.89]<!--/m--> | <!--m:sig.mf.p_le_zero-->21.3%<!--/m--> | <!--m:sig.mf.psr-->0.75<!--/m--> | <!--m:sig.mf.sr0-->0.65<!--/m--> | **<!--m:sig.mf.dsr-->0.13<!--/m-->** | <!--m:sig.mf.dsr_pooled-->0.13<!--/m--> |
| Multi-day paper sim, long-only (daily, 2019-01-03 → 2026-10-30) | <!--m:sig.sim.n_obs-->1968<!--/m--> | <!--m:sig.sim.sharpe-->0.88<!--/m--> | <!--m:sig.sim.ci-->[0.32, 1.50]<!--/m--> | <!--m:sig.sim.p_le_zero-->0.1%<!--/m--> | <!--m:sig.sim.psr-->0.99<!--/m--> | <!--m:sig.sim.sr0-->0.11<!--/m--> | <!--m:sig.sim.dsr-->0.98<!--/m--> | **<!--m:sig.sim.dsr_pooled-->0.72<!--/m-->** |
| Reference: daily-rebalanced equal-weight universe (same window) | <!--m:sig.ref.n_obs-->1968<!--/m--> | <!--m:sig.ref.sharpe-->1.08<!--/m--> | <!--m:sig.ref.ci-->[0.41, 1.86]<!--/m--> | <!--m:sig.ref.p_le_zero-->0.1%<!--/m--> | <!--m:sig.ref.psr-->1.00<!--/m--> | — | — | — |

The multi-day sim Sharpe here (from 2019-01-03, after the 2018 warm-up year in which the
eligibility filter leaves the book in cash) differs from the simulation report's full-window
daily Sharpe (<!--m:sim.sharpe-->0.827<!--/m-->, which includes the warm-up); both are computed from the same NAV.

Before beta-neutral legs (e433b15, N = 54): walk-forward 0.71 / DSR 0.59; multi-factor 0.31 /
DSR 0.13. Beta-neutral with OLS betas (fe8b173, N = 56): walk-forward 0.43 / DSR 0.36;
multi-factor 0.26 / DSR 0.12. (Multi-factor DSR rose 0.12 → 0.13 despite a lower Sharpe because
the new logged Sharpe slightly lowered that family's V[SR] and so SR0.)

(The equal-weight reference is rebalanced daily to equal weights over the names with a price
that day; an earlier version of this README called it "buy-and-hold", which was inaccurate.)

#### Benchmark-relative tests

Benchmarks, both from checked-in data: (1) the daily-rebalanced **equal-weight universe**
from `data/price_data.csv` (same survivorship-biased ticker list as the strategies), and (2)
**SPY** adjusted close in `data/benchmark_prices.csv`, downloaded with the existing loader
(`python src/data_loader.py --benchmark-only`, yfinance `auto_adjust=True`, provenance in
`data/benchmark_source.json`; Yahoo can revise adjusted history, so a re-download may differ
slightly). Monthly strategies are compared with month-end → next-month-end benchmark returns
indexed at the entry date (same convention as the research P&L).

Per series: OLS `r_s = a + b·r_b` with **Newey–West HAC** standard errors (Bartlett kernel,
lags = floor(4·(T/100)^(2/9)) → 3 monthly / 7 daily; cross-checked against `statsmodels`),
annualized alpha `a × periods/year`, **information ratio** (annualized Sharpe of `r_s − r_b`)
with the same block bootstrap, PSR and DSR (N = <!--m:trials.n-->57<!--/m-->, pooled V[SR] because no IR history
exists), and a **beta-hedged** Sharpe: in-sample (full-sample beta, look-ahead, descriptive)
and **causal** (`r_s − β_{t−1}·r_b`, β from the trailing 36 months / 252 days only), also
deflated.

| Series | Benchmark | α (ann.) | α t (HAC) | β | IR | IR 95% CI | IR DSR | Hedged SR (in-sample) | Hedged SR (causal) | Causal hedged DSR |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Walk-forward ML (β-neutral) | EW universe | <!--m:rel.wf.ew.alpha-->5.7%<!--/m--> | <!--m:rel.wf.ew.alpha_t-->0.91<!--/m--> | <!--m:rel.wf.ew.beta-->0.04<!--/m--> | <!--m:rel.wf.ew.ir-->-0.49<!--/m--> | <!--m:rel.wf.ew.ir_ci-->[-1.21, 0.17]<!--/m--> | <!--m:rel.wf.ew.ir_dsr-->0.01<!--/m--> | <!--m:rel.wf.ew.hedged_is-->0.41<!--/m--> | <!--m:rel.wf.ew.hedged_causal-->0.44<!--/m--> | <!--m:rel.wf.ew.hedged_causal_dsr-->0.34<!--/m--> |
| Walk-forward ML (β-neutral) | SPY | <!--m:rel.wf.spy.alpha-->4.8%<!--/m--> | <!--m:rel.wf.spy.alpha_t-->0.76<!--/m--> | <!--m:rel.wf.spy.beta-->0.11<!--/m--> | <!--m:rel.wf.spy.ir-->-0.37<!--/m--> | <!--m:rel.wf.spy.ir_ci-->[-1.11, 0.32]<!--/m--> | <!--m:rel.wf.spy.ir_dsr-->0.01<!--/m--> | <!--m:rel.wf.spy.hedged_is-->0.34<!--/m--> | <!--m:rel.wf.spy.hedged_causal-->0.40<!--/m--> | <!--m:rel.wf.spy.hedged_causal_dsr-->0.32<!--/m--> |
| Multi-factor L/S (β-neutral) | EW universe | <!--m:rel.mf.ew.alpha-->10.5%<!--/m--> | <!--m:rel.mf.ew.alpha_t-->1.76<!--/m--> | <!--m:rel.mf.ew.beta-->-0.30<!--/m--> | <!--m:rel.mf.ew.ir-->-0.52<!--/m--> | <!--m:rel.mf.ew.ir_ci-->[-1.03, 0.00]<!--/m--> | <!--m:rel.mf.ew.ir_dsr-->0.00<!--/m--> | <!--m:rel.mf.ew.hedged_is-->0.56<!--/m--> | <!--m:rel.mf.ew.hedged_causal-->0.43<!--/m--> | <!--m:rel.mf.ew.hedged_causal_dsr-->0.28<!--/m--> |
| Multi-factor L/S (β-neutral) | SPY | <!--m:rel.mf.spy.alpha-->7.9%<!--/m--> | <!--m:rel.mf.spy.alpha_t-->1.35<!--/m--> | <!--m:rel.mf.spy.beta-->-0.19<!--/m--> | <!--m:rel.mf.spy.ir-->-0.42<!--/m--> | <!--m:rel.mf.spy.ir_ci-->[-0.95, 0.11]<!--/m--> | <!--m:rel.mf.spy.ir_dsr-->0.00<!--/m--> | <!--m:rel.mf.spy.hedged_is-->0.41<!--/m--> | <!--m:rel.mf.spy.hedged_causal-->0.32<!--/m--> | <!--m:rel.mf.spy.hedged_causal_dsr-->0.20<!--/m--> |
| Multi-day sim (long-only) | EW universe | <!--m:rel.sim.ew.alpha-->2.3%<!--/m--> | <!--m:rel.sim.ew.alpha_t-->0.49<!--/m--> | <!--m:rel.sim.ew.beta-->0.81<!--/m--> | <!--m:rel.sim.ew.ir-->-0.10<!--/m--> | <!--m:rel.sim.ew.ir_ci-->[-0.73, 0.52]<!--/m--> | <!--m:rel.sim.ew.ir_dsr-->0.02<!--/m--> | <!--m:rel.sim.ew.hedged_is-->0.15<!--/m--> | <!--m:rel.sim.ew.hedged_causal-->0.20<!--/m--> | <!--m:rel.sim.ew.hedged_causal_dsr-->0.10<!--/m--> |
| Multi-day sim (long-only) | SPY | <!--m:rel.sim.spy.alpha-->4.2%<!--/m--> | <!--m:rel.sim.spy.alpha_t-->0.91<!--/m--> | <!--m:rel.sim.spy.beta-->0.85<!--/m--> | <!--m:rel.sim.spy.ir-->0.11<!--/m--> | <!--m:rel.sim.spy.ir_ci-->[-0.54, 0.72]<!--/m--> | <!--m:rel.sim.spy.ir_dsr-->0.06<!--/m--> | <!--m:rel.sim.spy.hedged_is-->0.29<!--/m--> | <!--m:rel.sim.spy.hedged_causal-->0.37<!--/m--> | <!--m:rel.sim.spy.hedged_causal_dsr-->0.21<!--/m--> |

Before beta-neutral legs (e433b15) vs SPY: walk-forward α t 0.63, β 0.54, causal hedged SR 0.19
(DSR 0.19); multi-factor α t 1.52, β -0.19, causal hedged SR 0.42 (DSR 0.27). With OLS
betas (fe8b173) vs SPY: walk-forward α t 0.65, β 0.14; multi-factor α t 1.39, β -0.20.

Interpretation:
- **No series has statistically significant alpha.** Every HAC alpha t-stat is below 1.96 even
  before any multiple-testing adjustment, and every deflated IR / hedged DSR is far below 0.95.
- **Walk-forward ML**: the dollar-neutral book had β ≈ 0.5; beta-neutral legs bring realized
  β to <!--m:rel.wf.ew.beta-->0.04<!--/m-->–<!--m:rel.wf.spy.beta-->0.11<!--/m--> and the strategy's own Sharpe to <!--m:wf.sharpe-->0.45<!--/m--> — about what the earlier hedged
  estimates implied. Alpha t-stats are <!--m:rel.wf.spy.alpha_t-->0.76<!--/m-->–<!--m:rel.wf.ew.alpha_t-->0.91<!--/m-->; nothing significant.
- **Multi-factor L/S** keeps a realized β ≈ -0.2/-0.3 even with ex-ante beta ≈ 0, with OLS or
  EWMA betas: daily-return betas understate the short leg's (recent winners') monthly market
  sensitivity (see the diagnosis in the report). Its alpha t-stat (1.4–1.8) is the
  strongest here but not significant, and deflated hedged Sharpe is <!--m:rel.mf.spy.hedged_causal_dsr-->0.20<!--/m-->–<!--m:rel.mf.ew.hedged_causal_dsr-->0.28<!--/m-->. Its IR versus a long-only benchmark mostly measures "short the market" and
  is not a meaningful skill test for an L/S book; use the alpha / hedged rows.
- **Multi-day sim** (long-only, β ≈ 0.8–0.85) earns its Sharpe from equity beta. Versus SPY
  the IR is ≈ 0.1 with a CI spanning zero; versus the equal-weight universe it is negative.
- Absolute PSR/DSR in the first table should be read together with this one: high absolute
  significance for the sim does not imply skill.
- All results inherit residual survivorship bias, static sectors and simplified costs, which
  bias performance upward.

### Older narrative snapshot (not reproduced by current artifacts)

`reports/quant_research_report.md` previously led with a different multi-factor snapshot
(annual return **24.92%**, Sharpe **1.16**, cumulative return **196.10%**, beta **-0.42**,
turnover **137.41%**) and walk-forward ML figures (**23.1%** annual return, Sharpe **0.88**).
Those figures are **not** reproduced by the committed `results/multi_factor_results.csv` in
this checkout, The corrected walk-forward metrics now live in `results/walk_forward_metrics.csv` (below).

### Paper-trading and system status (committed reports)

Live paper-account numbers (NAV, positions, alerts) are local and gitignored. After a run,
`make paper-status` writes `results/paper/status.md` and `status.json`; the latest rebalance
snapshot (top holdings, rejections) is `results/paper/latest_run.md`. The committed
`reports/paper_trading_status.md` is only a pointer to those files, so a local paper day does
not leave machine-specific NAV in the GitHub tree. (A May 2026 snapshot previously lived in
that path and was quoted here; it was older than the research data and was not a research result.)

`reports/system_status.md` is rewritten only by `python src/operations/health.py --checkout`
/ `make health-checkout` (and `make research`, which calls that). `make health`, paper runs and
the multi-day simulation write the local view to `results/operations/local_system_status.md`
instead, so machine-specific portfolio numbers cannot overwrite the committed checkout report.
The committed file is the **checkout** view: it scores only committed artifacts and treats
gitignored paper/sim outputs as absent. In this checkout it reports overall status **`OK`**.
Missing local operational files (`results/live/latest_signals.csv`, `results/simulation/*`
snapshots, `results/reports/summary_report.csv`) are **INFO**, not ERROR, so a fresh clone is
not a permanent ERROR. Data checks on the frozen research snapshot are clean through 2026-10-30
(see "Data Checks"; `BK` is INFO, by decision). A local `python src/operations/health.py`
(no `--checkout`) also scores those artifacts when they exist on the machine. (An earlier version
of this paragraph described a permanent `ERROR` from treating those gitignored files as required,
plus a staleness WARNING that the 2026-11-13 snapshot-end fix already removed, and quoted a May
2026 paper-account snapshot from the committed status file.)

## Screenshots / Outputs

### Strategy vs Benchmark

![Strategy vs benchmark equity curve](results/strategy_vs_benchmark.png)

### Walk-forward ML strategy

![Walk-forward ML strategy equity curve](results/walk_forward_ml_strategy.png)

### Dashboard

![Streamlit dashboard overview](docs/assets/dashboard_screenshot.png)

_Screenshot regenerated 2026-11-09 from the committed result files (headline cards match "Results Summary")._

The dashboard can be opened locally with:

```bash
streamlit run dashboard/app.py
```

Key **committed** outputs for GitHub review:

- Strategy vs benchmark chart: [`results/strategy_vs_benchmark.png`](results/strategy_vs_benchmark.png)
- Walk-forward ML strategy chart: [`results/walk_forward_ml_strategy.png`](results/walk_forward_ml_strategy.png)
- Multi-factor backtest results: [`results/multi_factor_results.csv`](results/multi_factor_results.csv)
- Multi-factor equity curve levels: [`results/multi_factor_equity_curve.csv`](results/multi_factor_equity_curve.csv)
- Momentum IC results: [`results/momentum_ic_results.csv`](results/momentum_ic_results.csv)
- Dashboard screenshot: [`docs/assets/dashboard_screenshot.png`](docs/assets/dashboard_screenshot.png)

Primary written reports:

- Quant research report: [`reports/quant_research_report.md`](reports/quant_research_report.md)
- Paper-trading status pointer: [`reports/paper_trading_status.md`](reports/paper_trading_status.md) (live account: `make paper-status` → `results/paper/status.md`)
- System status: [`reports/system_status.md`](reports/system_status.md)
- Multi-day simulation report:
  [`reports/multi_day_simulation_report.md`](reports/multi_day_simulation_report.md)

Local-only generated paths (produced by `make report`, paper-trading, or simulation runners;
gitignored under `results/*`, so they are not on GitHub). The research charts and CSVs
listed above are committed via `.gitignore` exceptions.

- `results/reports/summary_report.md`, `summary_report.csv`, drawdown / rolling Sharpe charts
- `results/live/latest_signals.csv`
- `results/simulation/execution_log.csv`, `latest_account_snapshot.csv`
- `results/simulation/multi_day/` charts and histories

## Reporting And Dashboard

The reporting layer produces:

- Equity curve and drawdown reports.
- Rolling Sharpe and rolling volatility.
- Rolling beta when benchmark data is available.
- Portfolio exposure reports.
- Sector exposure reports.
- Turnover reports.
- Risk constraint summaries.
- Paper-constraint binding report (`reports/paper_constraint_binding_report.md`): how often and by
  how much each guardrail (liquidity, volatility sizing, position, sector, gross, turnover, ADV
  participation) binds on the reported multi-factor book, and the same guardrails with the
  per-name volatility-sizing step skipped. Descriptive only.
- ML baseline comparison and prediction stability reports.
- Monthly return heatmap.
- Paper-trading and multi-day simulation status reports.

The dashboard (`streamlit run dashboard/app.py`) is a read-only local view, with no broker
connection and no orders. Its headline cards show the multi-factor and walk-forward books from the
committed result files, computed the same way as "Results Summary" (`tests/test_dashboard.py`
checks this and renders the app headlessly). The turnover and exposure charts come from the held
weights of the reported multi-factor book (`results/reports/`, `make report`). The paper sections read the
simulated broker (`results/simulation/`) and the simulated paper account (`results/paper/`). See
[`dashboard/README.md`](dashboard/README.md).

## Operational Controls

Workflow settings live in `config/platform_config.json`, including:

- Strategy parameters.
- Transaction costs and slippage assumptions.
- Rebalance frequency.
- Risk limits.
- Simulation settings.
- Monitoring thresholds.

`tests/test_config_keys.py` statically checks that every config key read in `src/` exists in
`config/platform_config.json` and that every key in the file is read somewhere (descriptive
`*note` keys, `strategy.universe_name` and `execution.mode` excepted), so a typo cannot fall back to
a silent code default. `execution.mode` must stay `local_simulated_paper_only`.

Missing inputs fail with one line naming the file and the command that creates it, exit code 2,
no traceback (`src/data/required.py`), e.g.
``ERROR: Missing input file data/ml_dataset.csv; create it with `python src/ml_dataset.py`.``
Checked-in research data is restored with `git checkout -- <file>` rather than re-downloaded.

Operational runs save:

- Structured JSONL events.
- Run metadata.
- Configuration snapshots.
- Deterministic random seed information.
- Latest system health status.

Run the health monitor directly:

```bash
python src/operations/health.py              # local view (includes paper/sim outputs when present)
python src/operations/health.py --checkout   # committed checkout view (make health-checkout)
```

`monitoring.required_files` (currently `data/price_data.csv`) must exist in a checkout or health
is ERROR. `monitoring.operational_files` are gitignored local paper/sim/report artifacts; missing
ones are INFO and do not change overall status. `make health`, paper runs and the multi-day
simulation write the local view to `results/operations/local_system_status.md`. Only
`make health-checkout` (and `make research`, which calls it) rewrites the committed
`reports/system_status.md`, so a local simulation run cannot leave machine-specific portfolio
numbers in the file that is reviewed on GitHub. The checkout report omits a "Generated at"
timestamp so regenerating it does not create a diff when the findings are unchanged.

### Data checks (freshness, alignment, quality, manifest)

`python src/check_data.py` (or `make data-check`, which also writes the
snapshot-stable `reports/data_quality_report.md` plus a local
`results/operations/local_data_quality_report.md`) runs read-only checks on `data/price_data.csv`,
`data/volume_data.csv` and `data/benchmark_prices.csv`; thresholds are in
`config/platform_config.json` → `data_checks`. The same findings appear in `make health` and as a
smoke-test line (FAIL on any ERROR, WARNING otherwise).

- **Freshness:** last date more than `max_stale_trading_days = 5` NYSE trading days before the
  last closed NYSE session (or `--as-of`) → `stale_severity` (WARNING by default). The checked-in
  research `data/` is a frozen snapshot, so without `--as-of` it is measured against the last
  session before `data_checks.research_snapshot_end` (`2026-11-01`, exclusive; a test keeps it equal
  to `END_DATE` in `src/config.py`), i.e. 2026-10-30: a truncated snapshot is still flagged, but
  the snapshot no longer turns into a permanent, growing WARNING in the smoke test, `make health`
  and the data report. An INFO `snapshot` finding in the committed report records that freshness
  is measured against the snapshot's last session. The live gap to the last closed session is an
  INFO `snapshot_lag` finding, printed by `python src/check_data.py` and written only to
  `results/operations/local_data_quality_report.md` (gitignored), so `make data-check` /
  `make research` do not rewrite the committed report every session. `data/paper/` and the
  paper gate always use the last closed session.
  The daily paper runner uses `paper_stale_severity` (ERROR) instead and blocks on any
  data ERROR. Trading days come from `data_checks.calendar = "NYSE"`
  (`src/data/market_calendar.py`): weekends, the ten regular NYSE holidays with NYSE observance
  rules (e.g. Thanksgiving, Good Friday, Juneteenth from 2022) and a checked-in list of one-off
  closures (e.g. 2018-12-05, 2025-01-09) are not counted; early closes count as trading days.
  No new dependency; a test checks that the calendar reproduces every date in the checked-in
  price history (2018-01-02 → 2026-10-30). `"weekdays"` restores plain weekday counting.
  Membership freshness is measured against the last calendar month-end on or before the same as-of date (`membership_stale_severity`, WARNING). The frozen research file is current through 2026-11-01, so it stays clean when measured against the snapshot end; paper checks use the last closed session and the paper-local copy when present.
  `python src/check_data.py --paper` runs the same checks on `data/paper/` against its own
  manifest.
- **Closed sessions only:** "today" means the latest NYSE session whose New York close
  (16:00, or 13:00 on an early-close day) plus `data_checks.session_settle_minutes = 30` has
  passed (`last_completed_session` in `src/data/market_calendar.py`), taken in New York time
  rather than the local date. The paper refresh (`src/data_loader.py --paper`, default `--end
  today`) downloads only through that session, and without `--as-of` the checks flag any row
  dated after it as a partial intraday bar (`incomplete_session_severity = ERROR`, so the
  paper gate blocks). Before this, a run during US market hours (for example 01:00 in Hong
  Kong is midday in New York) filled and marked the paper book at that day's intraday price
  and keyed the run by that date, so the rerun after the close was skipped. Early closes
  follow the published NYSE half-day rules (day after Thanksgiving; 3 July when that date is
  a trading day; 24 December when that date is a trading day) so a complete 1:00 p.m. bar is
  accepted after 13:30 New York time, not held until 16:30.
- **Alignment (ERROR):** volume and benchmark start/end dates and their date sets must match
  `price_data.csv` exactly (`max_end_date_gap_trading_days = 0`, `max_missing_aligned_dates = 0`).
- **History revisions (paper only, WARNING):** after a paper refresh, already-held Yahoo auto-adjusted closes in the price and benchmark files are compared with the previous snapshot. A relative change above data_checks.history_revision_threshold (0.5%, fixed a priori, around a typical large-cap quarterly dividend and well above quote rounding) is recorded in data/paper/history_revisions.json and shown by the data gate, make paper-status and make health. It does not block the install or the paper run. The research snapshot is frozen and is checked only by the manifest hashes.
- **Quality:** unparseable / duplicate / unsorted dates and non-positive prices or negative
  volumes (ERROR); weekend dates, calendar gaps > 4 days, dates with > 50% of listed names missing,
  NaN holes inside a name's listed history, all-NaN columns, histories ending early, ≥ 5 identical
  consecutive closes, zero volume, and **split-like jumps** (|move| ≥ 40% with price ratio within
  3% of 1/k or k, k ∈ {1.5, 2, 3, 4, 5, 8, 10, 20}) (WARNING); late listings and other moves ≥ 25%
  (INFO, report only).
- **Manifest:** `data/data_manifest.json` records SHA-256 (CRLF normalised to LF), rows,
  columns and date range of the data inputs. Any difference is a WARNING;
  `python src/data_loader.py` prints the comparison after every download. After reviewing a
  re-download, run `make research` and then `python src/check_data.py --update-manifest`.
  `tests/test_data_quality.py` fails if the checked-in data no longer match the manifest.

Nothing in these checks modifies data. Snapshot-stable findings are in
`reports/data_quality_report.md`; the live lag versus the last closed session is in
`results/operations/local_data_quality_report.md`.

Findings on the checked-in snapshot (2018-01-02 → 2026-10-30, 2,220 rows): **no errors**;
price, volume and SPY files are exactly aligned; no calendar gaps, holes inside listed histories,
flat-price runs, zero volumes or split-like jumps. **No warnings:** the snapshot is complete
through 2026-10-30, its last session before `research_snapshot_end` (before 2026-11-13 the check
measured it against the wall clock and reported a growing staleness WARNING). **`BK` is an all-NaN column** in both price and
volume files (failed Yahoo download; the eligibility mask drops empty columns, so research runs on
100 names). Decision (2026-11-09): **keep BK excluded and do not re-download it**, because adding
it would change the research universe and results, i.e. count as a new trial. The decision and
reason are recorded in `config/platform_config.json` → `data_checks.excluded_symbols`, in
`data/data_manifest.json` and in `reports/data_quality_report.md`; the data check reports the
empty column as INFO (`excluded_symbols`), and `src/data_loader.py` blanks excluded symbols
after every download so refreshes keep the same universe. INFO: UBER, PLTR and GEV start late (IPO / spin-off) and 15
daily moves of 25–38% (none split-like; not verified against news).

## Known Limitations

- The base ticker list is still today's S&P 100-style snapshot, so names that left the index and
  are absent from `TICKERS` remain missing (residual survivorship bias).
- Research and paper/sim construction now apply a point-in-time **eligibility** filter
  (`src/data/universe.py`): valid price + `min_universe_history_days` (63) + month-end **S&P 500**
  membership from `data/universe_sp500_membership.csv` (S&P 100 subset proxy; source metadata in
  `data/universe_membership_source.json`). Official S&P 100 PIT constituents are not used.
  Research membership is frozen with the snapshot (last date 2026-11-01). The daily paper
  refresh keeps a paper-local copy under `data/paper/` and appends later month-ends; if that
  copy lags the last month-end on or before the as-of date, data checks raise
  `membership_stale_severity` (WARNING) instead of silently carrying the last snapshot forward.
- Empty Yahoo columns (e.g. failed downloads) are dropped at data load; trailing all-NaN stretches
  after a last valid print are treated as delisted for eligibility.
- Yahoo Finance data is convenient for research but not institutional-grade market data.
- Transaction costs and slippage are simplified assumptions.
- Research long/short books charge **name-level borrow tiers** when
  `execution.borrow_tiering_enabled` is true: GC / elevated / HTB / special rates from an
  ADV$ + realized-vol proxy, plus demo overrides in `data/borrow_tier_overrides.csv`
  (PLTR=htb, TSLA/GEV=elevated). Latest snapshot: `data/borrow_tier_map.csv`. This is a
  **transparent proxy, not a live locate / prime-broker HTB feed**. Flat
  `annual_borrow_bps` (100) remains the GC rate; rebate/cash financing default to 0.
- Paper/sim is long-only, so short borrow is usually **0** there; daily accrual still runs on
  any short market value and on margin debit `max(0, -cash)`.
- Live locate failures, prime-broker schedules, and taxes are still not modeled; HTB tiers are a
  proxy only (see `data/borrow_tier_map.csv`).
- Simulated fills (paper/sim only) pay fixed slippage (5 bps) + half-spread (`half_spread_bps`, 2 bps)
  + square-root impact `impact_coefficient_bps * sqrt(notional / 63-day ADV$)` (100 bps coefficient),
  all set in `config/platform_config.json` `execution`. Full-history monthly multi-day simulation
  with drawdown halt (skip rebalance at/below −10%) **and** PIT eligibility filter
  (2018-01-02 → 2026-10-30, <!--m:sim.days-->2220<!--/m--> days, <!--m:sim.trades-->1406<!--/m--> trades, <!--m:sim.drawdown_halts-->9<!--/m--> DRAWDOWN_HALT events; regenerated
  2026-11-09 with vol targeting + ADV participation cap): final NAV **$<!--m:sim.final_nav-->367,063.49<!--/m-->**, CAGR
  **<!--m:sim.cagr-->15.88%<!--/m-->**, daily Sharpe **<!--m:sim.sharpe-->0.827<!--/m-->**, MDD **<!--m:sim.max_drawdown-->-27.01%<!--/m-->** at $100k scale (earlier PIT run without
  those: $366,120.57 / 15.84% / 0.819).
  Prior drawdown-halt-only run (no PIT filter) was final NAV $459,706.56 / CAGR 18.91% /
  Sharpe 0.928. Research backtests use a flat `transaction_cost`, the same eligibility filter, and monthly stock-borrow on short gross (`annual_borrow_bps=100`).
- Intraday execution, queue position, partial fills and venue selection are not modeled; ADV uses
  the rebalance day's own volume in its 63-day window.
- Liquidity filtering uses `data/volume_data.csv` (Yahoo share volume). With it, the 63-day ADV
  filter (`MIN_AVERAGE_DAILY_DOLLAR_VOLUME = $25M`) is active on all 93 month-end rebalances
  (2019-01-31 → 2026-09-30); universe names below the threshold were flagged on 62 rebalances
  (max 3 names), none of them held by the reported book. How often each guardrail binds on the
  reported book, and by how much, is in
  [`reports/paper_constraint_binding_report.md`](reports/paper_constraint_binding_report.md).
- **Capacity / ADV participation**: `risk_limits.max_adv_participation` (default **5%**) caps
  each name's rebalance trade so `|Δw| * NAV ≤ participation * 63-day ADV$`. Research constraint
  diagnostics use `simulation.starting_capital` as the NAV scale; paper/sim uses live portfolio
  value and also clips broker orders before fill. Leftover weight stays in cash (no
  redistribution onto other names). At the default $100k scale this rarely binds on liquid
  S&P 100-style names; it is meant for capacity realism and larger notional assumptions.
- Sector classifications are a **static** map in `data/sector_map.csv` (exported from
  `src/config.py` `SECTOR_MAP`; metadata in `data/sector_map_source.json`). Research L/S demeans
  scores within sector before ranking (`research.sector_neutral`) and caps absolute net sector
  exposure (`research.max_sector_net_exposure`, default 0.15), restoring gross only when feasible.
  This is **not** point-in-time historical GICS — sector migrations and reconstitutions are not modeled.
- **Volatility targeting** scales research L/S weights by `target_vol / forecast_vol`.
  Default `research.vol_estimator=ewma` uses EWMA variance with
  `vol_ewma_half_life=3` month-end periods (`lambda = 0.5^(1/half_life)`); set
  `vol_estimator=realized` for trailing sample stdev over `vol_lookback_periods=6`.
  Target 15%, scale clipped to [0.5, 1.5]. Only returns *before* the rebalance enter the
  estimate (no look-ahead). Paper/sim defaults to EWMA with half-life 21 daily NAV returns
  (`risk_limits.vol_ewma_half_life`) and `vol_max_scale=1.0` (no leverage). Nested inner
  `cost_aware_sharpe` applies the same causal vol scale and sector-capped weights
  (`research.nested_inner_vol_targeting`).
- Nested walk-forward reduces hyperparameter peeking into each outer test year, but the candidate
  menu is still researcher-chosen and repeated research iteration can still overfit the process.
- Walk-forward validation is stronger than a static split, but it does not remove all model-selection
  or research-iteration bias.
- The platform is designed for local research and simulated paper trading, not production deployment
  or live-money execution.

## Testing

The test suite focuses on correctness and safety:

- Factor formula calculations.
- Drawdown circuit-breaker helpers and config agreement.
- Portfolio weight construction.
- Max-position constraints.
- Long-only and no-shorting behavior.
- Simulated broker cash and position accounting.
- Stale and future signal rejection.
- Sharpe, drawdown, and turnover calculations.

Run:

```bash
pytest -q
```

`pytest.ini` turns every warning into a test failure, so deprecations are fixed at the root cause
instead of piling up (a third-party warning that cannot be fixed gets a narrow, commented
`ignore:` line there). Pytest also blocks outbound internet access (socket, urllib, requests,
and curl_cffi / yfinance) so a test cannot quietly download prices; loopback and Unix sockets
still work. Status on 2026-12-24: 449 passed, 0 warnings; `python
scripts/run_smoke_tests.py` also runs the suite plus the doc-metric check.

## Recruiting-Relevant Skills Demonstrated

- Quantitative research workflow design.
- Factor engineering and return-label hygiene.
- Walk-forward model validation.
- Portfolio construction and risk controls.
- Transaction-cost-aware backtesting.
- Paper-trading simulation and execution logging.
- Operational monitoring and reproducibility tooling.
- Modular Python architecture.
- Automated testing for financial software safety checks.
