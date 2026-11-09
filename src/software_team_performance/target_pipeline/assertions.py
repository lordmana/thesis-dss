"""Step 4c: Invariant assertions A1 through A8 verifying causal, schema, and calendar integrity."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import polars as pl

from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    PipelineAssertionError,
    assert_exact_schema,
)
from software_team_performance.target_pipeline.sensitivity import (
    compute_s1_pooled_params,
    compute_s2_thresholds,
)


def run_all_assertions(
    repo_week_targets: pl.DataFrame,
    global_week_targets: pl.DataFrame,
    df_week_cov: pl.DataFrame,
    df_signal_events: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
    raise_on_fail: bool = True,
    repo_week_signals: pl.DataFrame | None = None,
) -> dict[str, dict[str, str]]:
    """Verify runtime invariants A1 through A8.

    Adheres strictly to Section 6.9:
    - A1: Exact schema closure for repo and global targets tables.
    - A2: Unique keys and strict monotonic ordering.
    - A3: Monday ISO alignment and exact 7-day next-week step.
    - A4: Complete isolation of incomplete coverage weeks.
    - A5: Gap-safe next-week target nullification at boundaries and missing weeks.
    - A6: Bounded normalization in [0.0, 1.0] and binary classification in {0, 1}.
    - A7: Small-denominator masking consistency (k_min_denom).
    - A8: Future perturbation causal non-leakage invariant.
    """
    results: dict[str, dict[str, str]] = {}

    def _record(key: str, passed: bool, detail: str) -> None:
        status = "PASS" if passed else "FAIL"
        results[key] = {"status": status, "detail": detail}
        if not passed and raise_on_fail:
            raise PipelineAssertionError(f"Invariant [{key}] violated: {detail}")

    # -------------------------------------------------------------
    # A1: Exact Schema Closure
    # -------------------------------------------------------------
    try:
        assert_exact_schema(
            repo_week_targets,
            REPO_WEEK_TARGETS_SCHEMA,
            context="A1.repo_week_targets",
        )
        assert_exact_schema(
            global_week_targets,
            GLOBAL_WEEK_TARGETS_SCHEMA,
            context="A1.global_week_targets",
        )
        _record("A1", True, "Exact schemas verified with zero extra/missing/out-of-order columns.")
    except Exception as exc:
        _record("A1", False, str(exc))

    # -------------------------------------------------------------
    # A2: Key Uniqueness and Strict Ordering
    # -------------------------------------------------------------
    try:
        # repo_week_targets uniqueness on (repo_key, week_start_date)
        n_repo_rows = repo_week_targets.height
        n_unique_repo_keys = repo_week_targets.select(["repo_key", "week_start_date"]).n_unique()
        if n_repo_rows != n_unique_repo_keys:
            raise AssertionError(f"Duplicate (repo_key, week_start_date) rows detected ({n_repo_rows} != {n_unique_repo_keys}).")

        # Global-week uniqueness, expected week count, and ordering
        n_global_rows = global_week_targets.height
        n_unique_global = global_week_targets.select("week_start_date").n_unique()
        if n_global_rows != n_unique_global:
            raise AssertionError("Duplicate week_start_date in global_week_targets.")
        expected_weeks = (cfg.window_end - cfg.window_start).days // 7 + 1
        if n_global_rows > 0 and n_global_rows != expected_weeks:
            raise AssertionError(
                f"global_week_targets height ({n_global_rows}) != expected_weeks ({expected_weeks})."
            )

        # Check sorting
        repo_sorted = repo_week_targets.sort(["repo_key", "week_start_date"])
        if not repo_week_targets.equals(repo_sorted):
            raise AssertionError("repo_week_targets is not strictly sorted by (repo_key, week_start_date).")

        global_sorted = global_week_targets.sort("week_start_date")
        if not global_week_targets.equals(global_sorted):
            raise AssertionError("global_week_targets is not strictly sorted by week_start_date.")

        _record("A2", True, "Keys are strictly unique and sorted.")
    except Exception as exc:
        _record("A2", False, str(exc))

    # -------------------------------------------------------------
    # A3: Monday Alignment and 7-Day Step
    # -------------------------------------------------------------
    try:
        if repo_week_targets.height > 0:
            repo_mondays = repo_week_targets.select(
                (pl.col("week_start_date").dt.weekday() == 1).all().alias("m1"),
                (pl.col("next_week_start_date").dt.weekday() == 1).all().alias("m2"),
                (
                    (pl.col("next_week_start_date") - pl.col("week_start_date"))
                    == pl.duration(days=7)
                )
                .all()
                .alias("step_7"),
            )
            if not repo_mondays["m1"][0] or not repo_mondays["m2"][0] or not repo_mondays["step_7"][0]:
                raise AssertionError("Non-Monday or non-7-day step in repo_week_targets.")

        if global_week_targets.height > 0:
            global_mondays = global_week_targets.select(
                (pl.col("week_start_date").dt.weekday() == 1).all().alias("m1"),
                (pl.col("next_week_start_date").dt.weekday() == 1).all().alias("m2"),
                (
                    (pl.col("next_week_start_date") - pl.col("week_start_date"))
                    == pl.duration(days=7)
                )
                .all()
                .alias("step_7"),
            )
            if not global_mondays["m1"][0] or not global_mondays["m2"][0] or not global_mondays["step_7"][0]:
                raise AssertionError("Non-Monday or non-7-day step in global_week_targets.")

        _record("A3", True, "All dates aligned to Monday and next_week step is exactly 7 days.")
    except Exception as exc:
        _record("A3", False, str(exc))

    # -------------------------------------------------------------
    # A4: Incomplete Week Isolation
    # -------------------------------------------------------------
    try:
        if "coverage_status" in df_week_cov.columns:
            incomplete_filter = (pl.col("hours_present") < cfg.min_hours) | (
                pl.col("coverage_status") == "incomplete"
            )
        else:
            incomplete_filter = pl.col("hours_present") < cfg.min_hours

        incomplete_weeks = set(
            df_week_cov.filter(incomplete_filter)["week_start_date"].to_list()
        )

        # repo_week_targets must contain zero incomplete weeks
        if repo_week_targets.height > 0:
            repo_weeks = set(repo_week_targets["week_start_date"].to_list())
            overlap = repo_weeks & incomplete_weeks
            if overlap:
                raise AssertionError(f"Incomplete weeks present in repo_week_targets: {overlap}")

        # global_week_targets incomplete rows must have null signals and null targets
        if global_week_targets.height > 0:
            inc_global = global_week_targets.filter(pl.col("coverage_status") == "incomplete")
            if inc_global.height > 0:
                for sig in ATOMIC_SIGNALS:
                    if not inc_global[sig].is_null().all():
                        raise AssertionError(f"Atomic signal '{sig}' is not null in incomplete global weeks.")
                target_cols = [
                    "target_pr_merged_next_wk",
                    "target_pr_merged_per_repo_next_wk",
                    "target_composite_tps_next_wk",
                    "target_composite_class_next_wk",
                    "target_quality_norm_next_wk",
                    "target_rework_norm_next_wk",
                    "target_inflow_pressure_norm_next_wk",
                ]
                for tc in target_cols:
                    if not inc_global[tc].is_null().all():
                        raise AssertionError(f"Target '{tc}' is not null in incomplete global weeks.")

        _record("A4", True, "Incomplete weeks completely isolated from repo-week and nulled in global-week.")
    except Exception as exc:
        _record("A4", False, str(exc))

    # -------------------------------------------------------------
    # A5: Cross-Gap and Final Week Target Nullification
    # -------------------------------------------------------------
    try:
        # If (repo_key, next_week_start_date) not in (repo_key, week_start_date), targets must be null
        if repo_week_targets.height > 0:
            right_keys = repo_week_targets.select(
                pl.col("repo_key").alias("_r_key"),
                pl.col("week_start_date").alias("_r_week"),
                pl.lit(True).alias("_exists"),
            )
            joined_check = repo_week_targets.join(
                right_keys,
                left_on=["repo_key", "next_week_start_date"],
                right_on=["_r_key", "_r_week"],
                how="left",
            ).filter(pl.col("_exists").is_null())

            if joined_check.height > 0:
                target_cols = [
                    "target_pr_merged_next_wk",
                    "target_composite_tps_next_wk",
                    "target_composite_class_next_wk",
                    "target_quality_norm_next_wk",
                    "target_rework_norm_next_wk",
                    "target_inflow_pressure_norm_next_wk",
                ]
                for tc in target_cols:
                    if not joined_check[tc].is_null().all():
                        raise AssertionError(f"Target '{tc}' is non-null when target week does not exist in repo_week_targets.")

        _record("A5", True, "Missing next-week targets strictly set to null.")
    except Exception as exc:
        _record("A5", False, str(exc))

    # -------------------------------------------------------------
    # A6: Target Value Boundedness
    # -------------------------------------------------------------
    try:
        float_target_cols = [
            "target_composite_tps_next_wk",
            "target_quality_norm_next_wk",
            "target_rework_norm_next_wk",
            "target_inflow_pressure_norm_next_wk",
        ]
        for df_chk in [repo_week_targets, global_week_targets]:
            if df_chk.height == 0:
                continue
            for col in float_target_cols:
                vals = df_chk[col].drop_nulls()
                if vals.len() > 0:
                    min_v = float(vals.min())
                    max_v = float(vals.max())
                    if min_v < -1e-9 or max_v > 1.0 + 1e-9:
                        raise AssertionError(f"Target '{col}' out of bounds [0.0, 1.0]: min={min_v}, max={max_v}")

            classes = df_chk["target_composite_class_next_wk"].drop_nulls()
            if classes.len() > 0:
                unique_classes = set(classes.unique().to_list())
                if not unique_classes.issubset({0, 1}):
                    raise AssertionError(f"Class values not in {{0, 1}}: {unique_classes}")

        _record("A6", True, "All continuous targets bounded in [0.0, 1.0]; class values in {0, 1}.")
    except Exception as exc:
        _record("A6", False, str(exc))

    # -------------------------------------------------------------
    # A7: Small Denominator Masking Consistency
    # -------------------------------------------------------------
    try:
        # For any row t, if t+1 has denominator < cfg.k_min_denom, t's target_composite_tps_next_wk must be null
        if repo_week_targets.height > 0:
            right_denoms = repo_week_targets.select(
                pl.col("repo_key").alias("_r_key"),
                pl.col("week_start_date").alias("_r_week"),
                pl.col("pr_opened").alias("_next_pr_opened"),
                pl.col("review_events").alias("_next_review_events"),
                pl.col("issue_closed").alias("_next_issue_closed"),
                (pl.col("pr_opened") + pl.col("issue_opened")).alias("_next_inflow"),
            )
            chk_a7 = (
                repo_week_targets.join(
                    right_denoms,
                    left_on=["repo_key", "next_week_start_date"],
                    right_on=["_r_key", "_r_week"],
                    how="inner",
                )
                .filter(
                    (pl.col("_next_pr_opened") < cfg.k_min_denom)
                    | (pl.col("_next_review_events") < cfg.k_min_denom)
                    | (pl.col("_next_issue_closed") < cfg.k_min_denom)
                    | (pl.col("_next_inflow") < cfg.k_min_denom)
                )
            )
            if chk_a7.height > 0:
                if not chk_a7["target_composite_tps_next_wk"].is_null().all():
                    raise AssertionError("target_composite_tps_next_wk is non-null despite denominator < k_min_denom in repo_week_targets.")

        if global_week_targets.height > 0:
            right_g_denoms = global_week_targets.select(
                pl.col("week_start_date").alias("_r_week"),
                pl.col("pr_opened").alias("_next_pr_opened"),
                pl.col("review_events").alias("_next_review_events"),
                pl.col("issue_closed").alias("_next_issue_closed"),
                (pl.col("pr_opened") + pl.col("issue_opened")).alias("_next_inflow"),
            )
            chk_g_a7 = (
                global_week_targets.join(
                    right_g_denoms,
                    left_on="next_week_start_date",
                    right_on="_r_week",
                    how="inner",
                )
                .filter(
                    (pl.col("_next_pr_opened") < cfg.k_min_denom)
                    | (pl.col("_next_review_events") < cfg.k_min_denom)
                    | (pl.col("_next_issue_closed") < cfg.k_min_denom)
                    | (pl.col("_next_inflow") < cfg.k_min_denom)
                )
            )
            if chk_g_a7.height > 0:
                if not chk_g_a7["target_composite_tps_next_wk"].is_null().all():
                    raise AssertionError("target_composite_tps_next_wk is non-null despite denominator < k_min_denom in global_week_targets.")

        _record("A7", True, "Small denominator masking is consistent with component definitions.")
    except Exception as exc:
        _record("A7", False, str(exc))

    # -------------------------------------------------------------
    # A8: Causal Non-Leakage Future Perturbation
    # -------------------------------------------------------------
    try:
        if repo_week_signals is None:
            signals_base = repo_week_targets.select(list(REPO_WEEK_SIGNALS_SCHEMA.keys()))
        else:
            signals_base = repo_week_signals

        unique_weeks = signals_base["week_start_date"].unique().sort().to_list()
        if len(unique_weeks) >= 2:
            t0 = unique_weeks[len(unique_weeks) // 2]

            # Original parameters at t0
            p_s1_orig = compute_s1_pooled_params(signals_base, cfg).filter(
                pl.col("origin_week") == t0
            )
            p_s2_orig = compute_s2_thresholds(signals_base, cfg).filter(
                pl.col("origin_week") == t0
            )

            # Perturb future signals (week_start_date > t0) by multiplying by 10
            perturbed = signals_base.with_columns(
                [
                    pl.when(pl.col("week_start_date") > t0)
                    .then(pl.col(sig) * 10)
                    .otherwise(pl.col(sig))
                    .alias(sig)
                    for sig in ATOMIC_SIGNALS
                ]
            )

            p_s1_pert = compute_s1_pooled_params(perturbed, cfg).filter(
                pl.col("origin_week") == t0
            )
            p_s2_pert = compute_s2_thresholds(perturbed, cfg).filter(
                pl.col("origin_week") == t0
            )

            if not p_s1_orig.equals(p_s1_pert):
                raise AssertionError(f"S1 parameters at origin week {t0} changed under future perturbation.")
            if not p_s2_orig.equals(p_s2_pert):
                raise AssertionError(f"S2 threshold at origin week {t0} changed under future perturbation.")

        _record("A8", True, "Causal non-leakage invariant verified under future signal perturbation.")
    except Exception as exc:
        _record("A8", False, str(exc))

    return results
