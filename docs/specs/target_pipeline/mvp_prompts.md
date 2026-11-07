# MVP Worker Payloads（供 Gemini Flash 3.8 执行）

> **调度说明**
> - 本文件基于 `lead-worker-orchestrator` 规范与唯一真值源 `docs/specs/target_pipeline/spec.md` 生成。
> - DAG 已通过 `validate_dag.py` 读写双互斥校验（`Wave 1`: MVP-01 → `Wave 2`: MVP-02 / MVP-03 / MVP-04 可并行 → `Wave 3`: MVP-05 → `Wave 4`: MVP-06）。
> - 向 Gemini Flash 3.8 投喂时，**每次只复制对应 MVP 的代码块**，不要附带历史聊天记录。同一 Wave 内的 MVP 可在多个并行会话或 Worktree 中同时执行。

---

## 全局调度表 (Disjoint-Scope DAG Schedule)

| MVP_ID | 所属批次 (Wave) | 前置依赖 | 只读依赖路径 (`Read_Scope`) | 独占可写路径 (`Write_Scope`) | 单步验证门禁 (`Gate`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `MVP-01` | Wave 1 | `[]` | `docs/specs/target_pipeline/spec.md` | `src/software_team_performance/target_pipeline/__init__.py`<br>`src/software_team_performance/target_pipeline/config.py`<br>`src/software_team_performance/target_pipeline/contracts.py`<br>`tests/target_pipeline/__init__.py`<br>`tests/target_pipeline/conftest.py`<br>`tests/target_pipeline/test_contracts.py` | `uv run pytest tests/target_pipeline/test_contracts.py -q` |
| `MVP-02` | Wave 2 | `MVP-01` | `docs/specs/target_pipeline/spec.md`<br>`.../target_pipeline/config.py`<br>`.../target_pipeline/contracts.py`<br>`tests/target_pipeline/conftest.py` | `src/software_team_performance/target_pipeline/preflight.py`<br>`src/software_team_performance/target_pipeline/flags.py`<br>`src/software_team_performance/target_pipeline/cleaning.py`<br>`tests/target_pipeline/test_preflight_and_cleaning.py` | `uv run pytest tests/target_pipeline/test_preflight_and_cleaning.py -q` |
| `MVP-03` | Wave 2 | `MVP-01` | `docs/specs/target_pipeline/spec.md`<br>`.../target_pipeline/config.py`<br>`.../target_pipeline/contracts.py`<br>`tests/target_pipeline/conftest.py` | `src/software_team_performance/target_pipeline/signals.py`<br>`src/software_team_performance/target_pipeline/calendar.py`<br>`src/software_team_performance/target_pipeline/weekly.py`<br>`tests/target_pipeline/test_signals_and_weekly.py` | `uv run pytest tests/target_pipeline/test_signals_and_weekly.py -q` |
| `MVP-04` | Wave 2 | `MVP-01` | `docs/specs/target_pipeline/spec.md`<br>`.../target_pipeline/config.py`<br>`.../target_pipeline/contracts.py`<br>`tests/target_pipeline/conftest.py` | `src/software_team_performance/target_pipeline/targets.py`<br>`tests/target_pipeline/test_targets.py` | `uv run pytest tests/target_pipeline/test_targets.py -q` |
| `MVP-05` | Wave 3 | `MVP-03`, `MVP-04` | `docs/specs/target_pipeline/spec.md`<br>`.../config.py`, `contracts.py`, `signals.py`, `calendar.py`, `weekly.py`, `targets.py`<br>`tests/target_pipeline/conftest.py` | `src/software_team_performance/target_pipeline/comparison.py`<br>`src/software_team_performance/target_pipeline/sensitivity.py`<br>`src/software_team_performance/target_pipeline/assertions.py`<br>`tests/target_pipeline/test_comparison_and_sensitivity.py` | `uv run pytest tests/target_pipeline/test_comparison_and_sensitivity.py -q` |
| `MVP-06` | Wave 4 | `MVP-02..05` | `docs/specs/target_pipeline/spec.md`<br>`.../target_pipeline/*.py`<br>`tests/target_pipeline/conftest.py` | `src/software_team_performance/target_pipeline/report.py`<br>`src/software_team_performance/target_pipeline/io.py`<br>`src/software_team_performance/target_pipeline/pipeline.py`<br>`scripts/run_target_pipeline.py`<br>`tests/target_pipeline/test_pipeline_e2e.py` | `uv run pytest tests/target_pipeline -q` |

---

## Wave 1

### Prompt for `MVP-01`

````markdown
### [MVP-01]: Freeze Config, Schema Contracts, and Synthetic Test Fixtures

- **Wave & Checkpoint Ref**: `Wave 1` | Baseline Snapshot: `HEAD (33476d3)`
- **Role & Objective**: Implement strictly the deliverable scoped below and verify via the falsifiable gate.
- **Read-Only Upstream Contracts (`Read_Scope`)**:
  - `docs/specs/target_pipeline/spec.md` (Sections 4, 5, and 7: `PipelineConfig`, `TpsWeights`, all `*_SCHEMA` dictionaries, `validate_columns`, `assert_exact_schema`, and synthetic test fixtures)
- **Exclusive Write Lock (`Write_Scope`)**:
  - `src/software_team_performance/target_pipeline/__init__.py`
  - `src/software_team_performance/target_pipeline/config.py`
  - `src/software_team_performance/target_pipeline/contracts.py`
  - `tests/target_pipeline/__init__.py`
  - `tests/target_pipeline/conftest.py`
  - `tests/target_pipeline/test_contracts.py`
- **Actionable Implementation Steps**:
  1. Read `docs/specs/target_pipeline/spec.md` Sections 4, 5, and 7 in full.
  2. In `config.py`, implement `TpsWeights`, `PipelineConfig` (with `__post_init__` validation raising `PipelineContractError` from `contracts.py` or `ValueError` subclass), and all module constants (`BOT_CONFIRMED_LOGINS`, `BOT_SUSPECTED_REGEX`, `AUTOMATION_BRANCH_PREFIXES`, `AUTOMATION_TITLE_REGEX`, `AUTOMATION_BODY_REGEX`, `COMMENT_PLACEHOLDERS`, `SENTINEL_TIMESTAMPS`, `TIMESTAMP_FORMAT`).
  3. In `contracts.py`, define `PipelineContractError(ValueError)` and `PipelineAssertionError(AssertionError)`, `ATOMIC_SIGNALS`, `COMPONENT_COLS`, `RAW_REQUIRED_COLS`, `RAW_OPTIONAL_COLS`, `CLEANED_EVENTS_SCHEMA`, `SIGNAL_EVENTS_SCHEMA`, `REPO_WEEK_SIGNALS_SCHEMA`, `GLOBAL_WEEK_SIGNALS_SCHEMA`, `REPO_WEEK_TARGETS_SCHEMA`, `GLOBAL_WEEK_TARGETS_SCHEMA`, `DIAGNOSTICS_TOP_KEYS`, plus `validate_columns(schema, required, *, context)` and `assert_exact_schema(df, expected, *, context)`.
  4. In `tests/target_pipeline/conftest.py`, provide deterministic pytest fixtures for a 20-week window (`2022-01-03` to `2022-05-16`):
     - `small_cfg`: `PipelineConfig(window_start=date(2022, 1, 3), window_end=date(2022, 5, 16), m_min_hist=10)`
     - `synthetic_week_coverage`: 20-week `pl.DataFrame` where week 10 (`2022-03-07`) has `hours_present = 100` (incomplete) and all other 19 weeks have `hours_present = 168`.
     - `synthetic_repo_alias`: maps `old/beta` -> `org/beta` with `migrated_at = date(2022, 2, 7)`.
     - `synthetic_raw_events`: raw event `pl.DataFrame` covering `org/alpha` (weeks 1..20), `old/beta` + `org/beta` (weeks 1..20), `org/gamma` (starting week 5), `org/excluded` (in excluded list), cross-week PR merge, duplicate events, missing `merged_at` when `merged=True`, bot actor reviews, and invalid short/placeholder comments.
     - `synthetic_cleaned_events`, `synthetic_repo_week_signals`, and `synthetic_global_week_signals` fixtures matching exact schemas in `contracts.py` so Wave 2 tasks can test independently.
  5. In `tests/target_pipeline/test_contracts.py`, test config validation failure cases, `validate_columns`, `assert_exact_schema` (missing col, extra col, wrong col order, wrong dtype), and verify all `conftest.py` fixtures satisfy their schemas.
- **Hard Prohibitions**:
  - Do NOT create, modify, rename, or delete any file outside `Write_Scope`.
  - Do NOT import `pandas` or use `.to_pandas()`, `.to_numpy()`, `.map_elements()`.
  - Do NOT use placeholder stubs (`TODO`, `pass`, mock constants) in production paths.
- **Falsifiable Verification Gate**:
  - Command / Assertion: `uv run pytest tests/target_pipeline/test_contracts.py -q`
  - Required Return Evidence: Modified file list + raw command exit status and stdout/stderr excerpt.
````

---

## Wave 2（MVP-02、MVP-03、MVP-04 读写完全互斥，可并行下发）

### Prompt for `MVP-02`

````markdown
### [MVP-02]: Implement Step 0 Preflight, Pure Expression Flags, and Step 1 Raw Event Cleaning

- **Wave & Checkpoint Ref**: `Wave 2` | Baseline Snapshot: `<Wave-1-Verified-SHA>`
- **Role & Objective**: Implement strictly the deliverable scoped below and verify via the falsifiable gate.
- **Read-Only Upstream Contracts (`Read_Scope`)**:
  - `docs/specs/target_pipeline/spec.md` (Sections 5.1–5.4, 6.1–6.3)
  - `src/software_team_performance/target_pipeline/config.py`
  - `src/software_team_performance/target_pipeline/contracts.py`
  - `tests/target_pipeline/conftest.py`
- **Exclusive Write Lock (`Write_Scope`)**:
  - `src/software_team_performance/target_pipeline/preflight.py`
  - `src/software_team_performance/target_pipeline/flags.py`
  - `src/software_team_performance/target_pipeline/cleaning.py`
  - `tests/target_pipeline/test_preflight_and_cleaning.py`
- **Actionable Implementation Steps**:
  1. Read `docs/specs/target_pipeline/spec.md` Sections 6.1, 6.2, and 6.3 (`REQ-PRE-01..05`, `REQ-FLG-01..05`, `REQ-CLN-01..09`).
  2. In `preflight.py`, implement `preflight_repo_checks(df_raw, df_repo_alias=None, excluded_repos=(), cfg=PipelineConfig()) -> dict`. Project only `repo_name, created_at` on a LazyFrame; check chained aliases; raise `PipelineContractError` if a window-migrated alias (`migrated_at > cfg.window_start`) has 0 events in window.
  3. In `flags.py`, implement pure Polars expression builders: `normalize_login_expr`, `classify_bot_level_expr`, `automation_branch_expr`, `automation_template_expr`, and `valid_comment_expr`. Use Rust-compatible regexes (`(?s)<!--.*?-->`, `(?s)```.*?````, `https?://\S+`) without lookarounds.
  4. In `cleaning.py`, implement `clean_raw_events(df_raw, df_repo_alias=None, excluded_repos=(), cfg=PipelineConfig()) -> tuple[pl.LazyFrame, dict]`. Validate required columns, filter `excluded_repos`, map aliases to `repo_key` (lowercase) and canonical `repo_name`, replace `SENTINEL_TIMESTAMPS` with null, parse UTC timestamps (`strict=False`), drop null `created_at`, compute `week_start_date` and `merged_week_start_date`, normalize `merged` to `pl.Int8`, compute bot/automation/comment flags, drop `title, body, ref, head_ref`, and align columns/dtypes to `CLEANED_EVENTS_SCHEMA`.
  5. In `tests/target_pipeline/test_preflight_and_cleaning.py`, test:
     - Chained alias error and missing in-window alias `PipelineContractError`.
     - Sentinel timestamp replacement, unparseable timestamp counting, `date` mismatch counting, `year/week` mismatch counting.
     - Bot level classification (`confirmed`, `suspected`, `none`, `missing`), automation branch/template flags, and HTML/code/URL stripping + placeholder filtering in `valid_comment_expr`.
     - Exact schema match of `clean_raw_events(...)[0].collect()` against `CLEANED_EVENTS_SCHEMA`.
- **Hard Prohibitions**:
  - Do NOT create, modify, rename, or delete any file outside `Write_Scope`.
  - Do NOT alter frozen upstream signatures in `Read_Scope`.
  - Do NOT import `pandas` or use `.to_pandas()`, `.to_numpy()`, `.map_elements()`.
  - Do NOT use placeholder stubs (`TODO`, `pass`, mock constants) in production paths.
- **Falsifiable Verification Gate**:
  - Command / Assertion: `uv run pytest tests/target_pipeline/test_preflight_and_cleaning.py -q`
  - Required Return Evidence: Modified file list + raw command exit status and stdout/stderr excerpt.
````

### Prompt for `MVP-03`

````markdown
### [MVP-03]: Implement Step 2 Signal Deduplication, Week Spine, Repo Tenure, and Weekly Signal Tables

- **Wave & Checkpoint Ref**: `Wave 2` | Baseline Snapshot: `<Wave-1-Verified-SHA>`
- **Role & Objective**: Implement strictly the deliverable scoped below and verify via the falsifiable gate.
- **Read-Only Upstream Contracts (`Read_Scope`)**:
  - `docs/specs/target_pipeline/spec.md` (Sections 5.5, 5.8, 6.4, 6.5)
  - `src/software_team_performance/target_pipeline/config.py`
  - `src/software_team_performance/target_pipeline/contracts.py`
  - `tests/target_pipeline/conftest.py`
- **Exclusive Write Lock (`Write_Scope`)**:
  - `src/software_team_performance/target_pipeline/signals.py`
  - `src/software_team_performance/target_pipeline/calendar.py`
  - `src/software_team_performance/target_pipeline/weekly.py`
  - `tests/target_pipeline/test_signals_and_weekly.py`
- **Actionable Implementation Steps**:
  1. Read `docs/specs/target_pipeline/spec.md` Sections 6.4 and 6.5 (`REQ-SIG-01..04`, `REQ-CAL-01..05`).
  2. In `signals.py`, implement:
     - `extract_signal_events(df_cleaned, cfg=PipelineConfig()) -> tuple[pl.DataFrame, dict]`: extract all 9 atomic signals according to `REQ-SIG-01..03`. Assign `pr_merged` to `merged_week_start_date` (exclude and count records where `merged==1` and `merged_week_start_date` is null; never fall back to `created_at` week). Deduplicate entity signals (`pr_opened`, `issue_opened`, `pr_merged`, `review_comments_valid`) and transition/review signals (`pr_closed`, `issue_closed`, `issue_reopened`, `review_events`, `review_changes_requested`), recording `dedup_mode`, `pr_merged_conflict_count`, `pr_merge_dedup_inflation_pct`, and `review_comment_invalid_pct`. Return DataFrame matching `SIGNAL_EVENTS_SCHEMA`.
     - `count_weekly_signals(df_signal_events, include_bots_in_reviews=False) -> pl.DataFrame`: count signals per `(repo_key, week_start_date)`; when `include_bots_in_reviews=False`, filter review signals (`review_events`, `review_changes_requested`, `review_comments_valid`) to `bot_level == "none"`.
  3. In `calendar.py`, implement `build_week_spine(cfg)`, `build_week_coverage(df_week_coverage, cfg)`, and `build_repo_week_frame(df_cleaned, df_week_cov, cfg)` enforcing `first_week`, optional `dormant_exit_weeks`, and `coverage_complete == True` for repo-week rows.
  4. In `weekly.py`, implement `extract_weekly_atomic_signals(df_cleaned, df_week_coverage, cfg=PipelineConfig()) -> tuple[pl.DataFrame, pl.DataFrame, dict]` returning `(repo_week_signals, global_week_signals, step2_diag)` matching `REPO_WEEK_SIGNALS_SCHEMA` and `GLOBAL_WEEK_SIGNALS_SCHEMA`. Ensure incomplete weeks in `global_week_signals` have `eligible_repos = null` and all 9 signals as `null` (never 0).
  5. In `tests/target_pipeline/test_signals_and_weekly.py`, test T3 (incomplete week excluded from repo-week and null in global-week), T4 (cross-week `pr_merged`归属 and missing `merged_at` exclusion), T5 (deduplication and `dedup_mode == "approximate"`), T6 (`first_week` tenure start and alias merging), and bot vs non-bot review signal filtering.
- **Hard Prohibitions**:
  - Do NOT create, modify, rename, or delete any file outside `Write_Scope`.
  - Do NOT alter frozen upstream signatures in `Read_Scope`.
  - Do NOT import `pandas` or use `.to_pandas()`, `.to_numpy()`, `.map_elements()`.
  - Do NOT use placeholder stubs (`TODO`, `pass`, mock constants) in production paths.
- **Falsifiable Verification Gate**:
  - Command / Assertion: `uv run pytest tests/target_pipeline/test_signals_and_weekly.py -q`
  - Required Return Evidence: Modified file list + raw command exit status and stdout/stderr excerpt.
````

---

### Prompt for `MVP-04`

````markdown
### [MVP-04]: Implement Step 3 Fixed-Bound Components and Causal Next-Week Dual Targets

- **Wave & Checkpoint Ref**: `Wave 2` | Baseline Snapshot: `<Wave-1-Verified-SHA>`
- **Role & Objective**: Implement strictly the deliverable scoped below and verify via the falsifiable gate.
- **Read-Only Upstream Contracts (`Read_Scope`)**:
  - `docs/specs/target_pipeline/spec.md` (Sections 5.6–5.8, 6.6)
  - `src/software_team_performance/target_pipeline/config.py`
  - `src/software_team_performance/target_pipeline/contracts.py`
  - `tests/target_pipeline/conftest.py`
- **Exclusive Write Lock (`Write_Scope`)**:
  - `src/software_team_performance/target_pipeline/targets.py`
  - `tests/target_pipeline/test_targets.py`
- **Actionable Implementation Steps**:
  1. Read `docs/specs/target_pipeline/spec.md` Section 6.6 (`REQ-TGT-01` and `REQ-TGT-02`).
  2. In `targets.py`, implement `compute_components(df_weekly, cfg=PipelineConfig(), weights=None, k_min_denom=None) -> pl.DataFrame`:
     - Mask any component whose denominator `< k` (`k = k_min_denom if k_min_denom is not None else cfg.k_min_denom`) to `None`.
     - Compute `review_coverage`, `review_depth = d / (1 + d)`, `quality`, `review_rejection`, `issue_reopen = min(issue_reopened / issue_closed, 1)`, `rework`, `inflow_pressure`, `tps_raw`, and `tps_norm = ((tps_raw + w.b_inflow) / (1.0 + w.b_inflow)).clip(0.0, 1.0)`.
     - If any of `quality`, `rework`, `inflow_pressure` is null, `tps_norm` MUST be null.
  3. In `targets.py`, implement `build_targets(repo_week_signals, global_week_signals, cfg=PipelineConfig()) -> tuple[pl.DataFrame, pl.DataFrame]`:
     - Compute `next_week_start_date = pl.col("week_start_date") + pl.duration(days=7)`.
     - Join `t+1` values using explicit self left-join on `["repo_key", "next_week_start_date"] == ["repo_key", "week_start_date"]` (for repo-week) and `"next_week_start_date" == "week_start_date"` restricted to `coverage_status == "complete"` (for global-week). NEVER use `.shift()`.
     - Compute `target_pr_merged_per_repo_next_wk` on global-week and `target_composite_class_next_wk` using `cfg.tau_fixed`.
     - Validate outputs with `assert_exact_schema` against `REPO_WEEK_TARGETS_SCHEMA` and `GLOBAL_WEEK_TARGETS_SCHEMA`.
  4. In `tests/target_pipeline/test_targets.py`, test T2 (no cross-repo leakage at repo boundaries), T3 (week before an incomplete week has null `target_*_next_wk`), T7 (small denominator `< k_min_denom` yields null `target_composite_tps_next_wk` while `target_pr_merged_next_wk` remains valid), and custom `TpsWeights` scaling bounds.
- **Hard Prohibitions**:
  - Do NOT create, modify, rename, or delete any file outside `Write_Scope`.
  - Do NOT alter frozen upstream signatures in `Read_Scope`.
  - Do NOT use `.shift()` to compute next-week targets.
  - Do NOT import `pandas` or use `.to_pandas()`, `.to_numpy()`, `.map_elements()`.
- **Falsifiable Verification Gate**:
  - Command / Assertion: `uv run pytest tests/target_pipeline/test_targets.py -q`
  - Required Return Evidence: Modified file list + raw command exit status and stdout/stderr excerpt.
````

---

## Wave 3

### Prompt for `MVP-05`

````markdown
### [MVP-05]: Implement Step 4 Target Comparison, S1-S5 Sensitivity Suite, and Invariant Assertions

- **Wave & Checkpoint Ref**: `Wave 3` | Baseline Snapshot: `<Wave-2-Verified-SHA>`
- **Role & Objective**: Implement strictly the deliverable scoped below and verify via the falsifiable gate.
- **Read-Only Upstream Contracts (`Read_Scope`)**:
  - `docs/specs/target_pipeline/spec.md` (Sections 6.7, 6.8, 6.9)
  - `src/software_team_performance/target_pipeline/config.py`
  - `src/software_team_performance/target_pipeline/contracts.py`
  - `src/software_team_performance/target_pipeline/signals.py`
  - `src/software_team_performance/target_pipeline/calendar.py`
  - `src/software_team_performance/target_pipeline/weekly.py`
  - `src/software_team_performance/target_pipeline/targets.py`
  - `tests/target_pipeline/conftest.py`
- **Exclusive Write Lock (`Write_Scope`)**:
  - `src/software_team_performance/target_pipeline/comparison.py`
  - `src/software_team_performance/target_pipeline/sensitivity.py`
  - `src/software_team_performance/target_pipeline/assertions.py`
  - `tests/target_pipeline/test_comparison_and_sensitivity.py`
- **Actionable Implementation Steps**:
  1. Read `docs/specs/target_pipeline/spec.md` Sections 6.7, 6.8, and 6.9 (`REQ-CMP-01..04`, `REQ-SEN-01..05`, Assertions `A1..A8`).
  2. In `comparison.py`, implement `compute_signal_distributions`, `compute_series_diagnostics` (using calendar-date self-join `week_start_date + 7*k days` for Lag-1/2/4 ACF so gaps are never bridged), `compare_global_targets` (including `divergence_cases`), and `compare_repo_targets` (per-repo metrics summarized by P25/Median/P75 across repos; never concatenate repos for ACF).
  3. In `sensitivity.py`, implement `run_sensitivity_suite(...)`:
     - **S1**: Causal historical pooled normalization per origin week `t` using only rows with `week_start_date <= t` (`L = min`, `U = quantile(0.95, "linear")`, null when valid count `< cfg.m_min_hist`). Also expose helper `compute_s1_pooled_params(repo_week_signals, cfg) -> pl.DataFrame` for perturbation testing.
     - **S2**: Historical quantile threshold `tau_t = quantile(cfg.tau_hist_q, "linear")` on `<= t` pooled `tps_norm` (also expose helper `compute_s2_thresholds(repo_week_signals, cfg) -> pl.DataFrame`).
     - **S3**: Recompute weekly signals with `include_bots_in_reviews=True` and compare with primary TPS.
     - **S4**: Sensitivity across `cfg.k_sensitivity_values` `(1, 3, 5)`.
     - **S5**: Single-factor weight grid (20 runs), joint random weights (`cfg.n_random_weights` runs seeded by `cfg.sensitivity_seed`), equal weights, and single-component baselines; report Spearman `rho`, class agreement, Cohen's `kappa`, positive rate, and Top/Bottom 10% Jaccard overlap.
  4. In `assertions.py`, implement `run_all_assertions(...)` checking `A1..A8` (including `A8` perturbation check that multiplying `week_start_date > t0` signals by 10 leaves `L_{S,t0}, U_{S,t0}, tau_{t0}` identical) and raising `PipelineAssertionError` on any failure when `raise_on_fail=True`.
  5. In `tests/target_pipeline/test_comparison_and_sensitivity.py`, test T1/A8 (causal non-leakage under future perturbation), gap-safe ACF, S1–S5 output structure, and `run_all_assertions`.
- **Hard Prohibitions**:
  - Do NOT create, modify, rename, or delete any file outside `Write_Scope`.
  - Do NOT alter frozen upstream signatures in `Read_Scope`.
  - Do NOT import `pandas` or use `.to_pandas()`, `.to_numpy()`, `.map_elements()`.
- **Falsifiable Verification Gate**:
  - Command / Assertion: `uv run pytest tests/target_pipeline/test_comparison_and_sensitivity.py -q`
  - Required Return Evidence: Modified file list + raw command exit status and stdout/stderr excerpt.
````

---

## Wave 4

### Prompt for `MVP-06`

````markdown
### [MVP-06]: Implement Diagnostics Assembly, Verified Parquet/JSON IO, End-to-End Orchestrator, and CLI

- **Wave & Checkpoint Ref**: `Wave 4` | Baseline Snapshot: `<Wave-3-Verified-SHA>`
- **Role & Objective**: Implement strictly the deliverable scoped below and verify via the falsifiable gate.
- **Read-Only Upstream Contracts (`Read_Scope`)**:
  - `docs/specs/target_pipeline/spec.md` (Sections 5.9, 6.10, 7, 8)
  - `src/software_team_performance/target_pipeline/config.py`
  - `src/software_team_performance/target_pipeline/contracts.py`
  - `src/software_team_performance/target_pipeline/preflight.py`
  - `src/software_team_performance/target_pipeline/flags.py`
  - `src/software_team_performance/target_pipeline/cleaning.py`
  - `src/software_team_performance/target_pipeline/signals.py`
  - `src/software_team_performance/target_pipeline/calendar.py`
  - `src/software_team_performance/target_pipeline/weekly.py`
  - `src/software_team_performance/target_pipeline/targets.py`
  - `src/software_team_performance/target_pipeline/comparison.py`
  - `src/software_team_performance/target_pipeline/sensitivity.py`
  - `src/software_team_performance/target_pipeline/assertions.py`
  - `tests/target_pipeline/conftest.py`
- **Exclusive Write Lock (`Write_Scope`)**:
  - `src/software_team_performance/target_pipeline/report.py`
  - `src/software_team_performance/target_pipeline/io.py`
  - `src/software_team_performance/target_pipeline/pipeline.py`
  - `scripts/run_target_pipeline.py`
  - `tests/target_pipeline/test_pipeline_e2e.py`
- **Actionable Implementation Steps**:
  1. Read `docs/specs/target_pipeline/spec.md` Sections 5.9, 6.10, 7, and 8.
  2. In `report.py`, implement `run_sanity_check_and_comparison(...) -> dict` assembling the exact 12 top-level keys required by `DIAGNOSTICS_TOP_KEYS` (`meta, preflight, cleaning, signals, coverage, bot, distribution, global_target_comparison, repo_target_comparison, divergence_cases, sensitivity, assertions`) and sanitizing all values (`date` -> ISO str, `NaN/inf` -> `None`) for JSON serialization.
  3. In `io.py`, implement `write_outputs(repo_week_targets, global_week_targets, diagnostics, out_dir) -> dict[str, Path]` writing `repo_week_targets.parquet`, `global_week_targets.parquet`, and `diagnostics.json`, then immediately reading back both parquet files to verify `assert_exact_schema` and row counts, and reading back `diagnostics.json` to verify all 12 top-level keys.
  4. In `pipeline.py`, implement `run_pipeline(...) -> tuple[pl.DataFrame, pl.DataFrame, dict]` chaining Step 0 -> Step 1 -> Step 2 -> Step 3 -> Step 4 -> `write_outputs` (when `out_dir` is provided).
  5. In `scripts/run_target_pipeline.py`, implement a CLI (`argparse`) supporting `--events-parquet` (one or more paths), `--audit-csv` (default `data/raw/repo_identity_audit.csv` to parse aliases and 404 exclusions), `--week-coverage` or `--assume-full-coverage`, and `--out-dir` (default `data/processed/target_pipeline`).
  6. In `tests/target_pipeline/test_pipeline_e2e.py`, run end-to-end tests covering `run_pipeline` and `write_outputs` in `tmp_path`, verifying T1–T7, parquet round-trip integrity, and JSON schema completeness.
- **Hard Prohibitions**:
  - Do NOT create, modify, rename, or delete any file outside `Write_Scope`.
  - Do NOT alter frozen upstream signatures in `Read_Scope`.
  - Do NOT import `pandas` or use `.to_pandas()`, `.to_numpy()`, `.map_elements()`.
- **Falsifiable Verification Gate**:
  - Command / Assertion: `uv run pytest tests/target_pipeline -q`
  - Required Return Evidence: Modified file list + raw command exit status and stdout/stderr excerpt.
````
