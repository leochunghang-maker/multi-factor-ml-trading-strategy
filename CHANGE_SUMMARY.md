# Change Summary

What changed in this repository, grouped by area, as of `main` on 2026-12-22. Commit hashes are
given so each item can be checked. Current performance numbers live in `README.md` and
`reports/quant_research_report.md`. They are checked against the result files by
`python src/check_doc_metrics.py`, so this file does not repeat them.

**Bottom line.** None of the strategies shows statistically significant alpha. Every HAC alpha
t-stat is below 1.96, and every deflated IR or hedged Deflated Sharpe is far below 0.95. Paper
trading is local and simulated only. There is no live-money execution path.

## Research correctness (Nov 2026)

- **Walk-forward ML** now uses month-end, non-overlapping holding-period returns
  (`069d595`). The earlier daily overlapping 21-day returns overstated results. Training uses
  purged and embargoed splits (`486f202`). Full-history data and metrics were regenerated
  (`ed838d3`, `7776399`).
- Research long/short gross exposure is explicit (2.0) and separate from the paper cap of 1.0
  (`7fcdf2d`).
- **Costs:** half-spread and square-root market impact (`6ad2d61`). Short borrow and financing
  (`6152dd3`), plus name-level hard-to-borrow fee tiers from an ADV/volatility proxy (`8173d69`).
  An ADV participation cap applies to research and paper/sim (`d385979`). Volume data comes from
  Yahoo, so the ADV filter is active (`619b9a0`).
- **Universe:** point-in-time eligibility (tradability plus a month-end S&P 500 membership
  overlay) reduces survivorship bias without removing it (`530d8bd`). BK is excluded; the
  decision is recorded with the loader's `--end`/`--with-benchmark` options (`5627193`).
- **Model selection:** nested anchored walk-forward (`f761cd4`). Inner scoring is cost-aware and
  consistent with the outer book, with an ICIR option (`40c2ab1`, `2c6d681`). A one-SE selection
  rule and name-level borrow in inner scoring (`147723c`).
- **Construction:** sector-neutral long/short with net exposure caps (`9ab703f`). Volatility
  targeting, realized or EWMA (`6369768`, `b517457`). Beta-neutral legs by construction
  (`fe8b173`), then an EWMA beta estimator, plus a descriptive diagnosis of the multi-factor
  book's residual beta (`1d81457`, `research/diagnose_multi_factor_beta.py`).
- **Significance:** stationary block-bootstrap Sharpe CI, PSR and Deflated Sharpe (`c6dd1e6`).
  Benchmark-relative alpha, beta, IR and hedged tests against SPY and the equal-weight universe
  (`e433b15`).
- **Trial log:** `research/trial_log.csv` is checked in and feeds the DSR's number of trials,
  `N = Σ trial_increment + padding` (`e433b15`). Rows are pre-logged before running. The rules
  are in `research/README.md` (`19e251b`).
- **Reproducibility:** `make research` regenerates every committed artifact in dependency order.
  Numbers quoted in the README and reports carry markers, and a test fails if they drift from
  the result files (`7ca79e0`, `650855a`).
- **Data checks:** freshness on the NYSE calendar, alignment, quality (flat runs, large or split
  moves) and a checked-in data manifest with hashes (`1b26493`, `018b99b`).

## Simulated paper trading (Nov 2026)

- Drawdown circuit breaker: the rebalance is frozen at or below the threshold (`75796fa`).
- **Operations:**
  - idempotent runs keyed by signal date, with dated snapshots, start-state reconciliation, a
    journal and a pre-run data gate where staleness is an ERROR (`10b7066`)
  - a separate `data/paper/` directory, so the research snapshot is never rewritten (`018b99b`)
  - alerts and a status summary (`60947ef`)
  - backup and restore with integrity checks, and quiet refreshes (`8b07352`)
  - `make paper-daily` with a run lock, rotating backups and a weekly review (`a961a48`)
  - a read-only Paper Account tab in the dashboard (`192952b`)
- **Tracking check:** each run is compared with a frictionless backtest of the same signals
  (holding gap, cost ratio, weight deviation). Thresholds were fixed a priori. Breaches raise
  alerts and appear in status and the weekly review (`754bdc3`).
- **Closed sessions only:** the paper refresh downloads through the last NYSE session whose
  New York close + 30 min has passed, and the data gate blocks any row dated after it. A run
  during US market hours used to trade and mark the book at a partial intraday bar and then skip
  the after-close rerun for that date. Freshness is measured from the last closed session in New
  York time instead of the local date. Research numbers are unaffected.
- **Live model staleness:** the signal step used to load `results/live/latest_model.pkl` forever
  once it existed, so the dataset rebuilt by each daily run was never used for training. The model
  now carries a metadata file (dataset hash, features, target, parameters, scikit-learn version)
  and is retrained when any of them changes. Research numbers are unaffected.
- **Rebalance bug fix:** sells now execute before buys, and buys are sized from the cash left
  after the sells. Before this, exits listed after the buys caused insufficient-cash rejections
  (`5102ebe`). No checked-in number changed.

## Engineering and robustness

- **Research snapshot freshness:** the frozen research `data/` (END_DATE 2026-11-01) was measured
  against the wall clock, so the smoke test, `make health` and `reports/data_quality_report.md`
  showed a permanent staleness WARNING that grew every day and could hide a real one. With
  `data_checks.research_snapshot_end` it is now measured against its last session (2026-10-30); a
  truncated snapshot is still flagged, the gap to the last closed session is an INFO line, and
  `data/paper/` and the paper gate keep the last closed session. Research numbers are unaffected.
- **No broker client:** the unused Alpaca paper-API executor (`src/execution/paper_trade_executor.py`,
  never called by any workflow, untested, contradicting `execution.mode: local_simulated_paper_only`),
  its `.env.example` and its three config paths were removed. `tests/test_no_broker_connection.py`
  fails if a broker SDK, HTTP client or broker endpoint appears in `src/`, `scripts/` or
  `dashboard/`. Research numbers are unaffected.
- **Local-only standalone signals:** `make signals` / `python src/live/generate_live_signals.py`
  used to download recent Yahoo prices itself, so a run during US market hours could score a
  partial intraday bar even though the paper data path already refused those bars. It now reads
  `data/paper/` when present, otherwise the checked-in research snapshot, and rejects any row
  after the last closed NYSE session. `src/backtests/benchmark.py` no longer falls back to a
  live download when the local snapshot is missing; it tells you to restore or refresh the
  file. `tests/test_no_broker_connection.py` fails if any module other than `src/data_loader.py`
  imports yfinance. Research numbers are unaffected: with the committed snapshot present the
  benchmark path already used local files.
- Config: risk, execution and simulation settings come from `config/platform_config.json`
  (`2d89585`). `tests/test_config_keys.py` checks that keys read in `src/` and keys in the file
  match (`e781fe7`).
- A missing input fails with one line naming the file and the command that creates it, with exit
  code 2 (`src/data/required.py`, `e781fe7`).
- Dependencies: `requirements.txt` lists the direct dependencies. `requirements.lock` pins
  everything with hashes, and CI installs from it (`dabf444`, `733338b`).
- CI runs pytest and the smoke tests on every push to `main` (`e468f4e`). `pytest.ini` turns
  warnings into failures, and the suite has 0 warnings (`8d9e481`).
- **Checkout health:** `make health` used to treat gitignored paper/sim artifacts
  (`results/live/latest_signals.csv`, `results/simulation/*`, `results/reports/summary_report.csv`)
  as required, so a fresh clone and the committed `reports/system_status.md` were a permanent
  ERROR (and, before 2026-11-13, also carried a growing snapshot-staleness WARNING). Those
  paths are now `monitoring.operational_files` (missing = INFO). `monitoring.required_files` is
  the committed `data/price_data.csv`. Overall status ignores INFO. `python src/operations/health.py
  --checkout` / `make health-checkout` scores only committed artifacts, even when this machine
  has local paper/sim outputs; `make research` writes that checkout view. Research numbers are
  unaffected.
- **Local reports stay local:** `make health`, paper runs and the multi-day simulation used to
  overwrite the committed `reports/system_status.md` with this machine's paper/sim NAV, and each
  paper rebalance wrote live holdings into the tracked `reports/paper_trading_status.md` (a stale
  May 2026 snapshot was quoted in the README). Local health now writes
  `results/operations/local_system_status.md`; only `--checkout` writes `reports/system_status.md`.
  The run snapshot is `results/paper/latest_run.md`, and the committed paper-status file is a
  pointer to `make paper-status` / `results/paper/status.md`. Research numbers are unaffected.
- **Checkout reports stay snapshot-stable:** `make data-check` / `make research` wrote the
  wall-clock last closed NYSE session (and the growing trading-day lag) into the committed
  `reports/data_quality_report.md`, and `make health-checkout` stamped `reports/system_status.md`
  with "Generated at", so both files changed on every regeneration even when the frozen
  snapshot and findings were unchanged. The committed data-quality report now omits that lag
  (an INFO `snapshot_lag` finding goes to stdout and `results/operations/local_data_quality_report.md`);
  the checkout health report omits the timestamp. Research numbers are unaffected.
- **Committed research artifacts stay visible to git:** `.gitignore` used to ignore all of
  `data/*.csv` and the `results/` directory, so the checked-in research snapshot and the
  result files that back the README numbers only stayed in the tree because they had been
  `git add -f`'d. A later `git add data/` or `git add results/` could silently skip a
  regenerated or new artifact. The research snapshot under `data/` is now tracked normally
  (`data/paper/` remains ignored). `results/*` still ignores local paper/sim/operations
  outputs, with explicit exceptions for the committed research files. A test fails if a
  tracked file in those trees is hidden by the ignore rules, or if local paper/sim paths
  become visible. Research numbers are unaffected.
- **NYSE early closes use the 13:00 close:** `last_completed_session` treated every trading
  day as a 16:00 New York close, including half days. After a 1:00 p.m. close, a complete bar
  (day after Thanksgiving, Christmas Eve, or 3 July when that date is a trading day) could be
  delayed until 16:30 and, if already present in `data/paper/`, rejected by the paper data gate
  as a partial intraday session. The calendar now uses 13:00 + the 30-minute settle buffer on
  those days. Research numbers are unaffected.
- **Tests cannot reach the internet:** pytest now blocks outbound network access, including
  yfinance's curl_cffi path, so a regression that reintroduces a live download fails the suite
  instead of hitting Yahoo. Loopback and Unix sockets stay allowed. The paper-run failure path
  also dropped deprecated `pd.Timestamp.utcnow()` (Pandas 3.1 warns, and warnings fail the
  suite) in favour of `datetime.now(UTC)`, and a test checks that a failed step writes
  `results/paper/latest_run.md` rather than the committed paper-status pointer. Research
  numbers are unaffected.

- **Interview guide matches the current platform:** `docs/quant_interview_guide.md` still
  described the earlier stack (no point-in-time eligibility, no explicit cost/borrow/impact
  model, no nested selection or trial log). It now matches the code and README, including
  residual-survivorship language, the trial-aware significance discussion, and the conclusion
  that none of the current strategies shows significant alpha. A test fails if the stale
  claims return. Research numbers are unaffected.
- **Paper refresh is staged:** `python src/data_loader.py --paper` / `make paper-data` used to write
  prices, volume and the benchmark directly into `data/paper/`. A failed Yahoo call after the price
  file was written, or a truncated panel, could leave a half-updated or shorter snapshot for the
  next data gate and paper run. The refresh now downloads into a staging folder, checks that the
  files are non-empty and aligned, that the last date is the last NYSE session before the exclusive
  end, and that already-held history is still present, then replaces the previous snapshot (rolling
  back if the install itself fails). Derived feature files are not touched. Research numbers are
  unaffected.

- **Paper membership stays current without touching research:** the daily paper path used the
  frozen `data/universe_sp500_membership.csv` (last snapshot 2026-11-01) for eligibility, and
  after the next month-end that file would be carried forward with no warning. `make paper-data`
  now writes a paper-local copy under `data/paper/`, keeps the research history, and appends later
  month-end S&P 500 snapshots from the same constituents source (a fetch failure leaves the last
  good copy in place). Live signals use that file when it exists. Data checks warn when the last
  snapshot is before the last month-end on or before the as-of date; research is still measured
  against its frozen end, so the committed data-quality report is unchanged. Research numbers are
  unaffected.
- **Data-gate warnings are visible to the operator:** a paper run still proceeds when the data
  gate has only WARNINGs (for example a stale paper-local membership snapshot after a month-end).
  Those warnings used to sit in `last_gate.json` while `make paper-status`, health, and the weekly
  review only mentioned the gate if it had blocked the run. The last gate's warnings now appear as
  active status/health findings (and clear once the next gate is clean), `gate_history.csv` records
  the warning count, and the weekly review reports how many checks had warnings. Warning-only
  gates are not written to `alerts.jsonl`. Research numbers are unaffected.
- **Failed paper-run steps are visible to the operator:** a data refresh that keeps the last good
  snapshot, or a later feature/signal/execution failure, used to write only
  `results/paper/latest_run.md` and exit 1. `make paper-status`, health and the weekly review could
  still look OK because they read the last successful gate and journal. The failure is now recorded
  in `last_failure.json`, raised as a `run_failed` alert, and shown as an active ERROR until a later
  workflow completes (or skips an already-completed date after a passing gate). A subsequent
  successful refresh clears only a previous refresh failure, so a later-step failure is not hidden.
  Research numbers are unaffected.

- **Paper refresh flags restated Yahoo history:** a new paper download used to check only that
  already-held dates and tickers were still present, so a silent restatement of auto-adjusted
  closes (dividends, splits or vendor corrections) could move paper NAV versus the journal
  without a finding. The refresh now compares the new price and benchmark files with the
  previous snapshot. Relative changes above `data_checks.history_revision_threshold` (0.5%,
  fixed a priori) are written to `data/paper/history_revisions.json` and shown as a
  non-blocking data-gate WARNING in `make paper-status`, health and the weekly review. The new
  snapshot is still installed; a failed refresh leaves the previous snapshot and report in
  place. Research numbers are unaffected.

- **A missed paper close is visible to the operator:** `make paper-status`, health and the
  weekly review used to look at the last successful journal, gate and failure file, so a day
  that was never run (cron missed, laptop closed, operator skipped) could still look OK.
  Once a local paper history exists, the latest completed signal date is compared with the
  last closed NYSE session. One or two missed closes is a WARNING
  (`paper_trading.stale_run_severity`); three or more
  (`paper_trading.stale_run_error_after_sessions`, fixed a priori as more than half a
  five-session week without marking the book) is an ERROR. The weekly review also lists the
  week's sessions and any missed dates after the first completed run. A fresh checkout with
  no journal is silent; the finding is not written to `alerts.jsonl` and clears once a later
  run (or a skip of an already-completed date) is current. Research numbers are unaffected.
- **A failed or stale paper backup is visible to the operator:** `make paper-daily` used to log a
  skipped backup and keep the paper-run exit code, and `make paper-status` / `make health` never
  looked at whether a verified archive existed. A failed operational backup (`make paper-daily`
  or `make paper-backup`) is now recorded in `results/paper/last_backup.json`, raises a one-time
  `backup_failed` alert, and is a WARNING in status, health and the weekly review. Once a good
  backup has been written, one or two closed NYSE sessions without a newer successful archive is a
  WARNING (`paper_trading.stale_backup_severity`); three or more
  (`paper_trading.stale_backup_error_after_sessions`, fixed a priori as more than half a
  five-session week without a recoverable snapshot) is an ERROR, so `paper-status --strict` fails.
  A machine that has never used the backup commands stays silent. The stale finding is not written
  to `alerts.jsonl` and clears once a later successful backup is current. The paper-run exit code
  is unchanged when only the backup step fails. Research numbers are unaffected.
- **A recorded paper backup is checked for recoverability:** `last_backup.json` used to be enough for
  status and health to treat a backup as current, even if the archive had been deleted, pruned out of
  band, or corrupted. `make paper-status`, `make health` and the weekly review now resolve the last
  successful archive and run `verify_backup` on it. A missing file is `paper_backup_missing`; a failed
  SHA-256 manifest check is `paper_backup_corrupt`. Both are ERROR, so `paper-status --strict` fails.
  The findings are not written to `alerts.jsonl` and clear once a later successful, verifiable backup
  is current. A machine that has never used the backup commands stays silent. Research numbers are
  unaffected.
- **Paper backup records stay consistent after `make paper-daily` and after a restore, and
  side commands share the run lock:** `make paper-daily` wrote status and the weekly review
  *before* its rotating backup, so the saved weekly review could list a stale-backup ERROR for
  the previous archive even though the same run had just written a current one (status was
  rewritten after the backup and was right). The backup now runs before status and the weekly
  review. A restore replaces `results/paper/` with the archive's content, including the
  `last_backup.json` from the moment the archive was written, which names an *earlier* backup;
  after restoring a good archive, status could therefore report a stale or missing backup. The
  restore command now repoints `last_backup.json` at the restored archive, dated with that
  archive's own `created_at`, so restoring an old archive still reads as stale. Separately,
  `make paper-data` and `paper_backup.py backup` / `restore` did not take the paper run lock,
  so they could overlap a scheduled run and back up or replace files mid-write. They now take
  the same lock and exit with code 3 (plus a `run_blocked` alert) if a run holds it; `verify`
  and `list` stay lock-free. Research numbers are unaffected.
- **Tests no longer overwrite the local paper account:** the backup/restore CLI tests added in
  `74c26b4` called `paper_backup.py restore --force` without a root, and the command resolves
  `results/paper/`, `data/paper/` and `results/simulation/` against the working directory. Run from
  the checkout, pytest therefore restored a dummy test archive (one ticker `AAA`, a one-row ledger)
  over the operator-local paper account and left `last_backup.json` pointing at a deleted pytest
  temp archive; the paper-data lock test also appended `run_blocked` alerts to the checkout's
  `alerts.jsonl`, and a failed-step test appended to `results/operations/platform_events.jsonl`.
  `paper_backup.py backup` / `restore` / `verify` / `list` now accept `--root DIR` (default: the
  current directory, unchanged behaviour), which moves the paper state, the backup folder, the
  backup record and the run lock under `DIR`. The tests pass a temporary `--root`, the paper-data
  lock test points the paper ops directory at `tmp_path`, and a failed step is logged to the
  structured event log only for the checkout's own `results/paper`. A session-scoped test guard
  fails the run if any test changes files under `results/paper/`, `data/paper/`,
  `results/simulation/`, `backups/` or `results/operations/`. Research numbers are unaffected.

- **A paper run that catches up after missed sessions records the gap:** the stale-run finding
  told the operator to run `make paper-daily` to mark the book through the last close, but one
  run only writes a journal and ledger row for its own signal date. After the jump the stale
  finding cleared, and nothing recorded that sessions in between had been skipped. A completed
  run that follows one or more NYSE sessions without a completed run now stores a `catchup`
  object in its `run.json` (previous completed signal date, number of skipped sessions and the
  dates) and raises one `paper_run_catchup` WARNING in `alerts.jsonl`. `make paper-status` notes
  the catch-up under the latest run. It is not a persistent health finding; a first run and a
  `--force` replacement of the same date raise no catch-up alert. The stale-run message now says
  that one run marks only the latest closed session and that earlier missed sessions stay
  unmarked in the journal and remain listed as missed in the weekly reviews for their weeks.
  Stale-run thresholds and severities are unchanged. Research numbers are unaffected.

- **Weekly reviews of earlier weeks are rewritten, so missed sessions are listed:** `make paper-daily`
  and `make paper-review` wrote only the reviewed (normally current) week's review. A week in which the
  scheduled run never happened therefore got no review, and a week reviewed mid-week kept that snapshot.
  The stale-run note and the catch-up record (`7206577`) say that missed sessions "remain listed as
  missed in the weekly reviews for their weeks", which was not true for such weeks; on this checkout the
  only review was `weekly-2026-W46`, written on 2026-11-09 with no missed sessions, while every session
  since has been missed. Both commands now also rewrite the review of every earlier ISO week from the
  account's first completed run up to the reviewed week, rebuilt from the journal, alerts and gate
  history. A rewritten earlier week leaves out the backup section, because the backup record describes
  the account now, not that week. Paper state, thresholds and research numbers are unaffected.

- **The dashboard Paper Account tab shows the current status, not the last written snapshot:** the tab
  read `results/paper/status.json`, which is only rewritten by a paper run, gate decision, alert or
  `make paper-status`. Run and backup freshness are measured against the last closed NYSE session, so
  when scheduled runs stopped, the snapshot kept its old overall status and lag until someone rewrote
  it, while `make health` recomputed the findings. The tab now builds the same summary
  `make paper-status` would write from the local paper files, without writing anything; if that fails
  it falls back to the saved snapshot, and a checkout with no `results/paper/` still shows the empty
  state. Separately, `load_platform_config` resolved `config/platform_config.json` against the working
  directory only, so the dashboard or a command started from another directory failed with
  FileNotFoundError. A relative config path that does not exist in the working directory now falls
  back to the repository root; a file in the working directory still wins. Paper state, thresholds
  and research numbers are unaffected.

- **Backups without a backup record are visible:** every backup check (failed attempt, staleness,
  missing or corrupt archive) reads `results/paper/last_backup.json`, and a missing record was
  treated as "backup system never used", so no finding was raised. On this checkout
  `results/paper/last_backup.json` is absent while `backups/paper/` holds archives, because the
  account was restored from an archive written before the record existed; status, health and the
  weekly review therefore said nothing about backups. A missing record while archives exist under
  `backups/paper/` is now a WARNING `paper_backup_unrecorded` in status, health and the weekly
  review, and a record that is not a readable JSON object is a WARNING
  `paper_backup_record_unreadable`. The backup folder is located from the paper directory
  (`results/paper` → the checkout's `backups/paper`), not the working directory. The archives are
  only listed, never adopted as the recorded recover point, and nothing is written to the paper
  state. No record and no archive stays silent. Paper state, thresholds and research numbers are
  unaffected.

- **`paper_backup.py list` shows what each archive holds:** `list` printed only archive names.
  On this checkout `backups/paper/` holds 11 archives, 9 of which are `pre-restore-*` safety
  copies of the dummy test state (one ticker `AAA`, no journal) written when the old test leak
  restored test archives over the local account before `1b356ec`; the `paper_backup_unrecorded`
  warning names the newest by name, which is one of those copies. `list` now verifies each
  archive and prints its creation time, file count, latest journal (or ledger) signal date and
  price-column count, and marks an unreadable or corrupt archive `INVALID`. The unrecorded-backup
  warning now points to `python scripts/paper_backup.py list`. Listing is read-only; archives are
  not deleted, adopted or restored. Paper state, thresholds and research numbers are unaffected.

- **`paper_backup.py list` compares each archive with the current paper state:** the listing added
  in `b0471d8` shows each archive's latest signal date and price-column count. On this checkout the
  two archives of the real account (`paper-daily-20261109T171338Z.tar.gz` and the safety copy
  `pre-restore-20261208T170342Z-98591e.tar.gz`) agree on both, so the operator still had to open
  archives to see which ones hold the current account. Each verified line now ends with
  `[same as current state]` or `[differs from current state: …]`, counting files whose SHA-256
  differs, files only in the archive and files only in the current state, followed by a note on what
  is compared. The comparison leaves out `results/paper/status.json` and `status.md` (rewritten by
  every status check; both real-account archives differ from disk only there) and
  `results/paper/last_backup.json` (written after a backup). Listing stays read-only. Paper state,
  thresholds and research numbers are unaffected.

- **Smoke tests run pytest under the active Python interpreter and compile every CLI script:**
  `scripts/run_smoke_tests.py` looked up `pytest` via `shutil.which("pytest")`, so invoking it
  with an unactivated virtualenv (e.g. `venv/bin/python scripts/run_smoke_tests.py`) silently
  skipped the test suite with a `WARNING` even when `pytest` was installed in that environment
  (or picked up a different environment's `pytest` from `PATH`). It now checks
  `importlib.util.find_spec("pytest")` and runs `sys.executable -m pytest -q`. Its compile check
  also covers every `scripts/*.py` entry point (including `run_paper_daily.py`, `paper_status.py`,
  `paper_backup.py` and `paper_weekly_review.py`) rather than only the original subset. Paper
  state, thresholds and research numbers are unaffected.

- **`paper_backup.py restore` says whether the archive holds a different paper state:** `list`
  compares each archive with the current state (`b0f1947`), but `restore` itself said nothing.
  On this checkout 9 of the 11 archives are `pre-restore-*` safety copies of the dummy test state,
  so `restore FILE --force` with the wrong file replaced the account without any sign that the
  installed state was a different one (the replaced state is kept as a safety backup, but only if
  the operator notices). Before anything is written, restore now runs the same SHA-256 comparison
  as `list`. Without `--force` the refusal to overwrite adds, for example,
  `the archive holds a different paper state: 4 changed, 1 only in archive, 51 only in the current state`.
  With `--force`, a restore that installs a different state prints
  `WARNING: the restored archive differed from the replaced state: …` and points to the safety
  backup of the replaced state; restoring the same state says so. The warning does not block or
  change the restore, the exit code or the backup record, because going back to an older or
  different state can be intended. Paper state, thresholds and research numbers are unaffected.

- **`paper_backup.py restore` refreshes `results/paper/status.md` and `status.json`:**
  After a successful restore, `scripts/paper_backup.py restore` repointed `last_backup.json`
  at the restored archive but did not regenerate `status.md` / `status.json`, leaving the
  pre-backup status views from inside the archive on disk until `make paper-status` was run
  separately. Restore now calls `write_paper_status(paths)` under the paper run lock right
  after `record_restored_backup`, prints the refreshed overall status, and leaves status views
  untouched when a restore is refused or fails. Because `status.md` and `status.json` are
  excluded from state comparison, `paper_backup.py list` still marks the restored archive
  `[same as current state]`. Paper state, thresholds and research numbers are unaffected.

- **`paper_backup.py prune` subcommand with `--dry-run` and recorded-backup protection:**
  `make paper-daily` rotated `paper-daily-*` archives, but manual `paper-backup-*` archives
  and `pre-restore-*` safety copies (accumulated by forced restores) had no CLI pruning path,
  and `prune_backups` had no safeguard against deleting an archive currently referenced by
  `results/paper/last_backup.json`. Added `prune_backups(..., protected=..., dry_run=...)`,
  `protected_backup_paths`, and `python scripts/paper_backup.py prune [--kind daily|manual|pre-restore]
  [--keep N] [--dry-run] [--root DIR]`. Real prunes hold the paper run lock; `--dry-run` is
  read-only and skips the lock; any archive referenced by `last_backup.json` is never deleted.
  Paper state, thresholds and research numbers are unaffected.

## Original structural refactor (May 2026)

- `src/config.py` centralizes the universe, paths, features, split dates, costs and risk
  settings. Shared modules: `src/data/io.py`, `src/features/factors.py`, `src/models/ml.py`,
  `src/portfolio/portfolio.py`, `src/reporting/{metrics,analytics,charts,summary}.py`,
  `src/backtests/{factor_backtests,ml_backtests,benchmark}.py` and `src/risk/volatility.py`.
- Scripts became import-safe `main()` entry points. The embedded ML block was removed from
  `src/multi_factor_backtest.py`. Compatibility wrappers remain in `src/metrics.py` and
  `src/portfolio.py`.
- The first platform layer was built: paper-trading simulator, risk analytics, portfolio
  constraints, monitoring, dashboard and docs (`6550f39`, `ebd8ba8`, `0bd6275`).
- The original May narrative figures (23.1% / 24.92% annual) are not reproducible. They are
  logged as trials 1–2 and described in the README's "Older narrative snapshot".
