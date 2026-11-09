"""Step 3 Fixed-Bound Components and Causal Next-Week Dual Targets.

Computes 8 component columns (review_coverage, review_depth, quality, review_rejection,
issue_reopen, rework, inflow_pressure, tps_norm) with small-denominator masking (k_min_denom)
and fixed-bound normalization. Generates causal next-week targets via explicit calendar
self left-joins without row shifting.
"""

from __future__ import annotations

import polars as pl

from software_team_performance.target_pipeline.config import PipelineConfig, TpsWeights
from software_team_performance.target_pipeline.contracts import (
    GLOBAL_WEEK_TARGETS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    PipelineContractError,
    assert_exact_schema,
)


def compute_components(
    df_weekly: pl.DataFrame | pl.LazyFrame,
    cfg: PipelineConfig = PipelineConfig(),
    weights: TpsWeights | None = None,
    k_min_denom: int | None = None,
) -> pl.DataFrame:
    """Compute 8 fixed-bound component metrics and normalized TPS score.

    Parameters
    ----------
    df_weekly : pl.DataFrame | pl.LazyFrame
        Weekly signals table containing atomic signals.
    cfg : PipelineConfig, optional
        Pipeline configuration (default PipelineConfig()).
    weights : TpsWeights, optional
        Component weights override (default None, uses cfg.weights).
    k_min_denom : int, optional
        Minimum denominator threshold override (default None, uses cfg.k_min_denom).

    Returns
    -------
    pl.DataFrame
        DataFrame with original columns plus 8 COMPONENT_COLS (all pl.Float64).
    """
    if isinstance(df_weekly, pl.LazyFrame):
        df_weekly = df_weekly.collect()

    w = weights if weights is not None else cfg.weights
    k = k_min_denom if k_min_denom is not None else cfg.k_min_denom
    if k < 1:
        raise PipelineContractError(f"k_min_denom must be >= 1, got {k}")

    # 1. review_coverage: min(review_events / pr_opened, 1.0) when pr_opened >= k
    rev_cov = (
        pl.when(
            pl.col("pr_opened").is_not_null()
            & pl.col("review_events").is_not_null()
            & (pl.col("pr_opened") >= k)
        )
        .then(
            pl.min_horizontal(
                pl.col("review_events").cast(pl.Float64)
                / pl.col("pr_opened").cast(pl.Float64),
                pl.lit(1.0),
            )
        )
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 2. review_depth: d / (1 + d) where d = review_comments_valid / review_events when review_events >= k
    d_expr = (
        pl.col("review_comments_valid").cast(pl.Float64)
        / pl.col("review_events").cast(pl.Float64)
    )
    rev_depth = (
        pl.when(
            pl.col("review_events").is_not_null()
            & pl.col("review_comments_valid").is_not_null()
            & (pl.col("review_events") >= k)
        )
        .then(d_expr / (pl.lit(1.0) + d_expr))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 3. quality: w.wq_cov * review_coverage + (1 - w.wq_cov) * review_depth
    quality = (
        pl.when(rev_cov.is_not_null() & rev_depth.is_not_null())
        .then(pl.lit(w.wq_cov) * rev_cov + pl.lit(1.0 - w.wq_cov) * rev_depth)
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 4. review_rejection: review_changes_requested / review_events when review_events >= k
    rev_rej = (
        pl.when(
            pl.col("review_events").is_not_null()
            & pl.col("review_changes_requested").is_not_null()
            & (pl.col("review_events") >= k)
        )
        .then(
            pl.col("review_changes_requested").cast(pl.Float64)
            / pl.col("review_events").cast(pl.Float64)
        )
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 5. issue_reopen: min(issue_reopened / issue_closed, 1.0) when issue_closed >= k
    iss_reop = (
        pl.when(
            pl.col("issue_closed").is_not_null()
            & pl.col("issue_reopened").is_not_null()
            & (pl.col("issue_closed") >= k)
        )
        .then(
            pl.min_horizontal(
                pl.col("issue_reopened").cast(pl.Float64)
                / pl.col("issue_closed").cast(pl.Float64),
                pl.lit(1.0),
            )
        )
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 6. rework: w.wr_rej * review_rejection + (1 - w.wr_rej) * issue_reopen
    rework = (
        pl.when(rev_rej.is_not_null() & iss_reop.is_not_null())
        .then(pl.lit(w.wr_rej) * rev_rej + pl.lit(1.0 - w.wr_rej) * iss_reop)
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 7. inflow_pressure: max(0, opened - closed) / opened when opened >= k
    opened_expr = pl.col("pr_opened") + pl.col("issue_opened")
    closed_expr = pl.col("pr_closed") + pl.col("issue_closed")
    inflow_pressure = (
        pl.when(
            pl.col("pr_opened").is_not_null()
            & pl.col("issue_opened").is_not_null()
            & pl.col("pr_closed").is_not_null()
            & pl.col("issue_closed").is_not_null()
            & (opened_expr >= k)
        )
        .then(
            pl.max_horizontal(pl.lit(0.0), (opened_expr - closed_expr).cast(pl.Float64))
            / opened_expr.cast(pl.Float64)
        )
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 8. tps_raw & tps_norm
    tps_raw = (
        quality * (pl.lit(1.0) - pl.lit(w.a_rework) * rework)
        - pl.lit(w.b_inflow) * inflow_pressure
    )
    tps_norm = (
        pl.when(
            quality.is_not_null()
            & rework.is_not_null()
            & inflow_pressure.is_not_null()
        )
        .then(
            ((tps_raw + pl.lit(w.b_inflow)) / pl.lit(1.0 + w.b_inflow)).clip(0.0, 1.0)
        )
        .otherwise(None)
        .cast(pl.Float64)
    )

    return df_weekly.with_columns(
        rev_cov.alias("review_coverage"),
        rev_depth.alias("review_depth"),
        quality.alias("quality"),
        rev_rej.alias("review_rejection"),
        iss_reop.alias("issue_reopen"),
        rework.alias("rework"),
        inflow_pressure.alias("inflow_pressure"),
        tps_norm.alias("tps_norm"),
    )


def build_targets(
    repo_week_signals: pl.DataFrame | pl.LazyFrame,
    global_week_signals: pl.DataFrame | pl.LazyFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate causal next-week targets via explicit calendar date left self-joins.

    Strictly avoids row shifting to prevent cross-repository leakage and gap bridging.

    Parameters
    ----------
    repo_week_signals : pl.DataFrame | pl.LazyFrame
        Repo-week signals conforming to REPO_WEEK_SIGNALS_SCHEMA.
    global_week_signals : pl.DataFrame | pl.LazyFrame
        Global-week signals conforming to GLOBAL_WEEK_SIGNALS_SCHEMA.
    cfg : PipelineConfig, optional
        Pipeline configuration (default PipelineConfig()).

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame]
        (repo_week_targets, global_week_targets) conforming exactly to
        REPO_WEEK_TARGETS_SCHEMA and GLOBAL_WEEK_TARGETS_SCHEMA.
    """
    if isinstance(repo_week_signals, pl.LazyFrame):
        repo_week_signals = repo_week_signals.collect()
    if isinstance(global_week_signals, pl.LazyFrame):
        global_week_signals = global_week_signals.collect()

    # Step 1: Compute components for both tables
    df_repo_comp = compute_components(repo_week_signals, cfg=cfg)
    df_global_comp = compute_components(global_week_signals, cfg=cfg)

    # Step 2: Repo-week causal next-week self left-join
    left_repo = df_repo_comp.with_columns(
        (pl.col("week_start_date") + pl.duration(days=7)).alias("next_week_start_date")
    )
    right_repo = df_repo_comp.select(
        pl.col("repo_key").alias("_right_repo_key"),
        pl.col("week_start_date").alias("_right_week_start_date"),
        pl.col("pr_merged").alias("target_pr_merged_next_wk"),
        pl.col("tps_norm").alias("target_composite_tps_next_wk"),
        pl.col("quality").alias("target_quality_norm_next_wk"),
        pl.col("rework").alias("target_rework_norm_next_wk"),
        pl.col("inflow_pressure").alias("target_inflow_pressure_norm_next_wk"),
    )
    repo_joined = left_repo.join(
        right_repo,
        left_on=["repo_key", "next_week_start_date"],
        right_on=["_right_repo_key", "_right_week_start_date"],
        how="left",
    )
    repo_targets = (
        repo_joined.with_columns(
            pl.when(pl.col("target_composite_tps_next_wk").is_not_null())
            .then((pl.col("target_composite_tps_next_wk") >= cfg.tau_fixed).cast(pl.Int8))
            .otherwise(None)
            .cast(pl.Int8)
            .alias("target_composite_class_next_wk")
        )
        .select(list(REPO_WEEK_TARGETS_SCHEMA.keys()))
        .sort(["repo_key", "week_start_date"])
    )
    assert_exact_schema(
        repo_targets,
        REPO_WEEK_TARGETS_SCHEMA,
        context="build_targets.repo_week_targets",
    )

    # Step 3: Global-week causal next-week self left-join (complete-only)
    left_global = df_global_comp.with_columns(
        (pl.col("week_start_date") + pl.duration(days=7)).alias("next_week_start_date")
    )
    right_global = (
        df_global_comp.filter(pl.col("coverage_status") == "complete")
        .select(
            pl.col("week_start_date").alias("_right_week_start_date"),
            pl.col("eligible_repos").alias("_next_eligible_repos"),
            pl.col("pr_merged").alias("_target_pr_merged_next_wk"),
            pl.col("tps_norm").alias("_target_composite_tps_next_wk"),
            pl.col("quality").alias("_target_quality_norm_next_wk"),
            pl.col("rework").alias("_target_rework_norm_next_wk"),
            pl.col("inflow_pressure").alias("_target_inflow_pressure_norm_next_wk"),
        )
    )
    global_joined = left_global.join(
        right_global,
        left_on="next_week_start_date",
        right_on="_right_week_start_date",
        how="left",
    )

    # Invariant A4: Incomplete global weeks must have all targets as null
    is_complete = pl.col("coverage_status") == "complete"

    target_pr_merged_next_wk = (
        pl.when(is_complete)
        .then(pl.col("_target_pr_merged_next_wk"))
        .otherwise(None)
        .cast(pl.Int64)
        .alias("target_pr_merged_next_wk")
    )
    target_pr_merged_per_repo_next_wk = (
        pl.when(
            is_complete
            & pl.col("_target_pr_merged_next_wk").is_not_null()
            & pl.col("_next_eligible_repos").is_not_null()
            & (pl.col("_next_eligible_repos") > 0)
        )
        .then(
            pl.col("_target_pr_merged_next_wk").cast(pl.Float64)
            / pl.col("_next_eligible_repos").cast(pl.Float64)
        )
        .otherwise(None)
        .cast(pl.Float64)
        .alias("target_pr_merged_per_repo_next_wk")
    )
    target_composite_tps_next_wk = (
        pl.when(is_complete)
        .then(pl.col("_target_composite_tps_next_wk"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("target_composite_tps_next_wk")
    )
    target_composite_class_next_wk = (
        pl.when(
            is_complete
            & pl.col("_target_composite_tps_next_wk").is_not_null()
        )
        .then((pl.col("_target_composite_tps_next_wk") >= cfg.tau_fixed).cast(pl.Int8))
        .otherwise(None)
        .cast(pl.Int8)
        .alias("target_composite_class_next_wk")
    )
    target_quality_norm_next_wk = (
        pl.when(is_complete)
        .then(pl.col("_target_quality_norm_next_wk"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("target_quality_norm_next_wk")
    )
    target_rework_norm_next_wk = (
        pl.when(is_complete)
        .then(pl.col("_target_rework_norm_next_wk"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("target_rework_norm_next_wk")
    )
    target_inflow_pressure_norm_next_wk = (
        pl.when(is_complete)
        .then(pl.col("_target_inflow_pressure_norm_next_wk"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("target_inflow_pressure_norm_next_wk")
    )

    global_targets = (
        global_joined.with_columns(
            target_pr_merged_next_wk,
            target_pr_merged_per_repo_next_wk,
            target_composite_tps_next_wk,
            target_composite_class_next_wk,
            target_quality_norm_next_wk,
            target_rework_norm_next_wk,
            target_inflow_pressure_norm_next_wk,
        )
        .select(list(GLOBAL_WEEK_TARGETS_SCHEMA.keys()))
        .sort("week_start_date")
    )
    assert_exact_schema(
        global_targets,
        GLOBAL_WEEK_TARGETS_SCHEMA,
        context="build_targets.global_week_targets",
    )

    return repo_targets, global_targets
