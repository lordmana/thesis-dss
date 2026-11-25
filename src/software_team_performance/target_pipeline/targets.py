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
    ATOMIC_SIGNALS,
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


def compute_causal_eb_priors(
    df_weekly: pl.DataFrame | pl.LazyFrame,
    cfg: PipelineConfig = PipelineConfig(),
    prior_mode: str = "fixed",
    m_prior: float = 3.0,
) -> pl.DataFrame:
    """Compute causal empirical Bayes prior parameters per origin week t.

    Adheres strictly to causal non-leakage (uses only week_start_date <= t).
    Supports prior_mode in {"fixed", "mom"}.
    """
    if isinstance(df_weekly, pl.LazyFrame):
        df_weekly = df_weekly.collect()

    if prior_mode not in ("fixed", "mom"):
        raise PipelineContractError(f"prior_mode must be 'fixed' or 'mom', got '{prior_mode}'")
    if m_prior <= 0:
        raise PipelineContractError(f"m_prior must be > 0, got {m_prior}")

    schema: dict[str, pl.DataType] = {
        "origin_week": pl.Date,
        "mu_cov": pl.Float64,
        "M_cov": pl.Float64,
        "mu_depth": pl.Float64,
        "M_depth": pl.Float64,
        "mu_rej": pl.Float64,
        "M_rej": pl.Float64,
        "mu_reop": pl.Float64,
        "M_reop": pl.Float64,
        "mu_inflow": pl.Float64,
        "M_inflow": pl.Float64,
        "valid_samples": pl.Int64,
    }
    if df_weekly.height == 0:
        return pl.DataFrame([], schema=schema)

    # Precompute row-level expressions
    x_cov = pl.min_horizontal("review_events", "pr_opened").cast(pl.Float64)
    n_cov = pl.col("pr_opened").cast(pl.Float64)

    x_depth = pl.col("review_comments_valid").cast(pl.Float64)
    n_depth = pl.col("review_events").cast(pl.Float64)

    x_rej = pl.col("review_changes_requested").cast(pl.Float64)
    n_rej = pl.col("review_events").cast(pl.Float64)

    x_reop = pl.min_horizontal("issue_reopened", "issue_closed").cast(pl.Float64)
    n_reop = pl.col("issue_closed").cast(pl.Float64)

    opened = (pl.col("pr_opened") + pl.col("issue_opened")).cast(pl.Float64)
    closed = (pl.col("pr_closed") + pl.col("issue_closed")).cast(pl.Float64)
    x_inflow = pl.max_horizontal(pl.lit(0.0), opened - closed)
    n_inflow = opened

    has_activity = (n_cov >= 1) | (n_depth >= 1) | (n_reop >= 1) | (n_inflow >= 1)

    tagged = df_weekly.with_columns(
        x_cov.alias("_xc"),
        n_cov.alias("_nc"),
        x_depth.alias("_xd"),
        n_depth.alias("_nd"),
        x_rej.alias("_xr"),
        n_rej.alias("_nr"),
        x_reop.alias("_xo"),
        n_reop.alias("_no"),
        x_inflow.alias("_xi"),
        n_inflow.alias("_ni"),
        has_activity.cast(pl.Int64).alias("_act"),
        pl.when(n_cov >= 3).then(x_cov / n_cov).otherwise(None).alias("_pc"),
        pl.when(n_rej >= 3).then(x_rej / n_rej).otherwise(None).alias("_pr"),
        pl.when(n_reop >= 3).then(x_reop / n_reop).otherwise(None).alias("_po"),
        pl.when(n_inflow >= 3).then(x_inflow / n_inflow).otherwise(None).alias("_pi"),
    )

    weekly = tagged.group_by("week_start_date").agg(
        pl.col("_xc").sum().alias("s_xc"),
        pl.col("_nc").sum().alias("s_nc"),
        pl.col("_xd").sum().alias("s_xd"),
        pl.col("_nd").sum().alias("s_nd"),
        pl.col("_xr").sum().alias("s_xr"),
        pl.col("_nr").sum().alias("s_nr"),
        pl.col("_xo").sum().alias("s_xo"),
        pl.col("_no").sum().alias("s_no"),
        pl.col("_xi").sum().alias("s_xi"),
        pl.col("_ni").sum().alias("s_ni"),
        pl.col("_act").sum().alias("s_act"),
        pl.col("_pc").drop_nulls().sum().alias("s_pc"),
        (pl.col("_pc").drop_nulls() ** 2).sum().alias("s_pc2"),
        pl.col("_pc").drop_nulls().len().alias("k_pc"),
        pl.col("_pr").drop_nulls().sum().alias("s_pr"),
        (pl.col("_pr").drop_nulls() ** 2).sum().alias("s_pr2"),
        pl.col("_pr").drop_nulls().len().alias("k_pr"),
        pl.col("_po").drop_nulls().sum().alias("s_po"),
        (pl.col("_po").drop_nulls() ** 2).sum().alias("s_po2"),
        pl.col("_po").drop_nulls().len().alias("k_po"),
        pl.col("_pi").drop_nulls().sum().alias("s_pi"),
        (pl.col("_pi").drop_nulls() ** 2).sum().alias("s_pi2"),
        pl.col("_pi").drop_nulls().len().alias("k_pi"),
    ).sort("week_start_date")

    cum = weekly.with_columns(
        pl.col("s_xc").cum_sum(),
        pl.col("s_nc").cum_sum(),
        pl.col("s_xd").cum_sum(),
        pl.col("s_nd").cum_sum(),
        pl.col("s_xr").cum_sum(),
        pl.col("s_nr").cum_sum(),
        pl.col("s_xo").cum_sum(),
        pl.col("s_no").cum_sum(),
        pl.col("s_xi").cum_sum(),
        pl.col("s_ni").cum_sum(),
        pl.col("s_act").cum_sum().alias("valid_samples"),
        pl.col("s_pc").cum_sum(),
        pl.col("s_pc2").cum_sum(),
        pl.col("k_pc").cum_sum(),
        pl.col("s_pr").cum_sum(),
        pl.col("s_pr2").cum_sum(),
        pl.col("k_pr").cum_sum(),
        pl.col("s_po").cum_sum(),
        pl.col("s_po2").cum_sum(),
        pl.col("k_po").cum_sum(),
        pl.col("s_pi").cum_sum(),
        pl.col("s_pi2").cum_sum(),
        pl.col("k_pi").cum_sum(),
    )

    is_valid = pl.col("valid_samples") >= cfg.m_min_hist

    mu_cov = pl.when(is_valid).then(
        pl.when(pl.col("s_nc") > 0).then(pl.col("s_xc") / pl.col("s_nc")).otherwise(0.5)
    ).otherwise(None).cast(pl.Float64)

    mu_depth = pl.when(is_valid).then(
        pl.when(pl.col("s_nd") > 0).then(pl.col("s_xd") / pl.col("s_nd")).otherwise(1.0)
    ).otherwise(None).cast(pl.Float64)

    mu_rej = pl.when(is_valid).then(
        pl.when(pl.col("s_nr") > 0).then(pl.col("s_xr") / pl.col("s_nr")).otherwise(0.05)
    ).otherwise(None).cast(pl.Float64)

    mu_reop = pl.when(is_valid).then(
        pl.when(pl.col("s_no") > 0).then(pl.col("s_xo") / pl.col("s_no")).otherwise(0.05)
    ).otherwise(None).cast(pl.Float64)

    mu_inflow = pl.when(is_valid).then(
        pl.when(pl.col("s_ni") > 0).then(pl.col("s_xi") / pl.col("s_ni")).otherwise(0.10)
    ).otherwise(None).cast(pl.Float64)

    if prior_mode == "fixed":
        m_val = pl.lit(float(m_prior), dtype=pl.Float64)
        M_cov = pl.when(is_valid).then(m_val).otherwise(None).cast(pl.Float64)
        M_depth = pl.when(is_valid).then(m_val).otherwise(None).cast(pl.Float64)
        M_rej = pl.when(is_valid).then(m_val).otherwise(None).cast(pl.Float64)
        M_reop = pl.when(is_valid).then(m_val).otherwise(None).cast(pl.Float64)
        M_inflow = pl.when(is_valid).then(m_val).otherwise(None).cast(pl.Float64)
    else:  # prior_mode == "mom"
        def _calc_mom_expr(k_col: str, sp_col: str, sp2_col: str) -> pl.Expr:
            k = pl.col(k_col).cast(pl.Float64)
            sp = pl.col(sp_col)
            sp2 = pl.col(sp2_col)
            p_mean = sp / k
            p_var = (sp2 - (sp ** 2) / k) / (k - 1.0)
            mom_m = (p_mean * (1.0 - p_mean) / p_var) - 1.0
            return (
                pl.when(is_valid)
                .then(
                    pl.when((k >= 10.0) & (p_var > 1e-7) & (p_var < p_mean * (1.0 - p_mean)))
                    .then(mom_m.clip(1.0, 50.0))
                    .otherwise(float(m_prior))
                )
                .otherwise(None)
                .cast(pl.Float64)
            )

        M_cov = _calc_mom_expr("k_pc", "s_pc", "s_pc2")
        M_depth = pl.when(is_valid).then(pl.lit(float(m_prior))).otherwise(None).cast(pl.Float64)
        M_rej = _calc_mom_expr("k_pr", "s_pr", "s_pr2")
        M_reop = _calc_mom_expr("k_po", "s_po", "s_po2")
        M_inflow = _calc_mom_expr("k_pi", "s_pi", "s_pi2")

    priors_df = cum.select(
        pl.col("week_start_date").alias("origin_week"),
        mu_cov.alias("mu_cov"),
        M_cov.alias("M_cov"),
        mu_depth.alias("mu_depth"),
        M_depth.alias("M_depth"),
        mu_rej.alias("mu_rej"),
        M_rej.alias("M_rej"),
        mu_reop.alias("mu_reop"),
        M_reop.alias("M_reop"),
        mu_inflow.alias("mu_inflow"),
        M_inflow.alias("M_inflow"),
        pl.col("valid_samples").cast(pl.Int64),
    )
    return priors_df


def compute_components_shrinkage(
    df_weekly: pl.DataFrame | pl.LazyFrame,
    df_priors: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
    weights: TpsWeights | None = None,
    activity_gate: str = "pr_or_review_active",
    prior_week_col: str = "week_start_date",
) -> pl.DataFrame:
    """Compute 8 component columns with causal Empirical Bayes shrinkage.

    Parameters
    ----------
    df_weekly : pl.DataFrame | pl.LazyFrame
        Weekly signals table containing atomic signals.
    df_priors : pl.DataFrame
        Causal EB priors table from compute_causal_eb_priors.
    cfg : PipelineConfig, optional
        Pipeline configuration (default PipelineConfig()).
    weights : TpsWeights, optional
        Component weights override (default None, uses cfg.weights).
    activity_gate : str, optional
        Gating condition for active weeks: "pr_or_review_active" (default),
        "strict_k3", "any_activity", or "none".
    prior_week_col : str, optional
        Column in df_weekly to join on origin_week in df_priors (default "week_start_date").

    Returns
    -------
    pl.DataFrame
        DataFrame with original columns plus 8 COMPONENT_COLS (all pl.Float64).
    """
    if isinstance(df_weekly, pl.LazyFrame):
        df_weekly = df_weekly.collect()

    w = weights if weights is not None else cfg.weights

    prior_cols = [
        "mu_cov", "M_cov", "mu_depth", "M_depth",
        "mu_rej", "M_rej", "mu_reop", "M_reop",
        "mu_inflow", "M_inflow",
    ]
    df_with_priors = df_weekly.join(
        df_priors.select(["origin_week"] + prior_cols),
        left_on=prior_week_col,
        right_on="origin_week",
        how="left",
    )

    if activity_gate == "strict_k3":
        k = cfg.k_min_denom
        opened = pl.col("pr_opened") + pl.col("issue_opened")
        gate_cond = (
            (pl.col("pr_opened") >= k)
            & (pl.col("review_events") >= k)
            & (pl.col("issue_closed") >= k)
            & (opened >= k)
        )
    elif activity_gate == "pr_or_review_active":
        gate_cond = (
            ((pl.col("pr_opened") >= 1) & (pl.col("review_events") >= 1))
            | ((pl.col("pr_opened") + pl.col("review_events")) >= cfg.k_min_denom)
        )
    elif activity_gate == "any_activity":
        total_signals = sum(pl.col(sig) for sig in ATOMIC_SIGNALS)
        gate_cond = total_signals >= cfg.k_min_denom
    elif activity_gate in (None, "none"):
        gate_cond = pl.lit(True)
    else:
        raise PipelineContractError(f"Unknown activity_gate: '{activity_gate}'")

    active = gate_cond & pl.col("mu_cov").is_not_null()

    # 1. review_coverage
    x_cov = pl.min_horizontal("review_events", "pr_opened").cast(pl.Float64)
    n_cov = pl.col("pr_opened").cast(pl.Float64)
    rev_cov = (
        pl.when(active)
        .then(((x_cov + pl.col("M_cov") * pl.col("mu_cov")) / (n_cov + pl.col("M_cov"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 2. review_depth
    x_dep = pl.col("review_comments_valid").cast(pl.Float64)
    n_dep = pl.col("review_events").cast(pl.Float64)
    d_hat = (x_dep + pl.col("M_depth") * pl.col("mu_depth")) / (n_dep + pl.col("M_depth"))
    rev_depth = (
        pl.when(active)
        .then((d_hat / (pl.lit(1.0) + d_hat)).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 3. quality
    quality = (
        pl.when(rev_cov.is_not_null() & rev_depth.is_not_null())
        .then(pl.lit(w.wq_cov) * rev_cov + pl.lit(1.0 - w.wq_cov) * rev_depth)
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 4. review_rejection
    x_rej = pl.col("review_changes_requested").cast(pl.Float64)
    n_rej = pl.col("review_events").cast(pl.Float64)
    rev_rej = (
        pl.when(active)
        .then(((x_rej + pl.col("M_rej") * pl.col("mu_rej")) / (n_rej + pl.col("M_rej"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 5. issue_reopen
    x_reop = pl.min_horizontal("issue_reopened", "issue_closed").cast(pl.Float64)
    n_reop = pl.col("issue_closed").cast(pl.Float64)
    iss_reop = (
        pl.when(active)
        .then(((x_reop + pl.col("M_reop") * pl.col("mu_reop")) / (n_reop + pl.col("M_reop"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 6. rework
    rework = (
        pl.when(rev_rej.is_not_null() & iss_reop.is_not_null())
        .then(pl.lit(w.wr_rej) * rev_rej + pl.lit(1.0 - w.wr_rej) * iss_reop)
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 7. inflow_pressure
    opened_expr = (pl.col("pr_opened") + pl.col("issue_opened")).cast(pl.Float64)
    closed_expr = (pl.col("pr_closed") + pl.col("issue_closed")).cast(pl.Float64)
    x_inf = pl.max_horizontal(pl.lit(0.0), opened_expr - closed_expr)
    inflow_pressure = (
        pl.when(active)
        .then(((x_inf + pl.col("M_inflow") * pl.col("mu_inflow")) / (opened_expr + pl.col("M_inflow"))).clip(0.0, 1.0))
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

    return df_with_priors.with_columns(
        rev_cov.alias("review_coverage"),
        rev_depth.alias("review_depth"),
        quality.alias("quality"),
        rev_rej.alias("review_rejection"),
        iss_reop.alias("issue_reopen"),
        rework.alias("rework"),
        inflow_pressure.alias("inflow_pressure"),
        tps_norm.alias("tps_norm"),
    ).drop(prior_cols)


def build_targets_shrinkage(
    repo_week_signals: pl.DataFrame | pl.LazyFrame,
    global_week_signals: pl.DataFrame | pl.LazyFrame,
    cfg: PipelineConfig = PipelineConfig(),
    prior_mode: str = "fixed",
    m_prior: float = 3.0,
    activity_gate: str = "pr_or_review_active",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate causal next-week targets via Beta-Binomial / Empirical Bayes shrinkage."""
    if isinstance(repo_week_signals, pl.LazyFrame):
        repo_week_signals = repo_week_signals.collect()
    if isinstance(global_week_signals, pl.LazyFrame):
        global_week_signals = global_week_signals.collect()

    df_priors = compute_causal_eb_priors(
        repo_week_signals, cfg=cfg, prior_mode=prior_mode, m_prior=m_prior
    )

    prior_cols = [
        "mu_cov", "M_cov", "mu_depth", "M_depth",
        "mu_rej", "M_rej", "mu_reop", "M_reop",
        "mu_inflow", "M_inflow",
    ]

    # --- 1. Repo-week causal next-week join with week t priors ---
    left_repo = repo_week_signals.with_columns(
        (pl.col("week_start_date") + pl.duration(days=7)).alias("next_week_start_date")
    ).join(
        df_priors.select(["origin_week"] + prior_cols),
        left_on="week_start_date",
        right_on="origin_week",
        how="left",
    )

    right_repo = repo_week_signals.select(
        pl.col("repo_key").alias("_r_key"),
        pl.col("week_start_date").alias("_r_week"),
        pl.col("pr_opened").alias("_n_po"),
        pl.col("pr_closed").alias("_n_pc"),
        pl.col("pr_merged").alias("_n_pm"),
        pl.col("issue_opened").alias("_n_io"),
        pl.col("issue_closed").alias("_n_ic"),
        pl.col("issue_reopened").alias("_n_ir"),
        pl.col("review_events").alias("_n_re"),
        pl.col("review_changes_requested").alias("_n_rcr"),
        pl.col("review_comments_valid").alias("_n_rcv"),
    )

    repo_joined = left_repo.join(
        right_repo,
        left_on=["repo_key", "next_week_start_date"],
        right_on=["_r_key", "_r_week"],
        how="left",
    )

    # Activity gate for target week t+1
    if activity_gate == "strict_k3":
        k = cfg.k_min_denom
        opened_t1 = pl.col("_n_po") + pl.col("_n_io")
        gate_cond = (
            (pl.col("_n_po") >= k)
            & (pl.col("_n_re") >= k)
            & (pl.col("_n_ic") >= k)
            & (opened_t1 >= k)
        )
    elif activity_gate == "pr_or_review_active":
        gate_cond = (
            ((pl.col("_n_po") >= 1) & (pl.col("_n_re") >= 1))
            | ((pl.col("_n_po") + pl.col("_n_re")) >= cfg.k_min_denom)
        )
    elif activity_gate == "any_activity":
        total_sig = (
            pl.col("_n_po") + pl.col("_n_pc") + pl.col("_n_pm")
            + pl.col("_n_io") + pl.col("_n_ic") + pl.col("_n_ir")
            + pl.col("_n_re") + pl.col("_n_rcr") + pl.col("_n_rcv")
        )
        gate_cond = total_sig >= cfg.k_min_denom
    elif activity_gate in (None, "none"):
        gate_cond = pl.lit(True)
    else:
        raise PipelineContractError(f"Unknown activity_gate: '{activity_gate}'")

    active_t1 = pl.col("_n_po").is_not_null() & gate_cond & pl.col("mu_cov").is_not_null()
    w = cfg.weights

    # 1. coverage
    xc = pl.min_horizontal("_n_re", "_n_po").cast(pl.Float64)
    nc = pl.col("_n_po").cast(pl.Float64)
    cov_t1 = (
        pl.when(active_t1)
        .then(((xc + pl.col("M_cov") * pl.col("mu_cov")) / (nc + pl.col("M_cov"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 2. depth
    xd = pl.col("_n_rcv").cast(pl.Float64)
    nd = pl.col("_n_re").cast(pl.Float64)
    d_hat = (xd + pl.col("M_depth") * pl.col("mu_depth")) / (nd + pl.col("M_depth"))
    dep_t1 = (
        pl.when(active_t1)
        .then((d_hat / (pl.lit(1.0) + d_hat)).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 3. quality
    quality_t1 = (
        pl.when(cov_t1.is_not_null() & dep_t1.is_not_null())
        .then(pl.lit(w.wq_cov) * cov_t1 + pl.lit(1.0 - w.wq_cov) * dep_t1)
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 4. rejection
    xr = pl.col("_n_rcr").cast(pl.Float64)
    nr = pl.col("_n_re").cast(pl.Float64)
    rej_t1 = (
        pl.when(active_t1)
        .then(((xr + pl.col("M_rej") * pl.col("mu_rej")) / (nr + pl.col("M_rej"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 5. reopen
    xo = pl.min_horizontal("_n_ir", "_n_ic").cast(pl.Float64)
    no = pl.col("_n_ic").cast(pl.Float64)
    reop_t1 = (
        pl.when(active_t1)
        .then(((xo + pl.col("M_reop") * pl.col("mu_reop")) / (no + pl.col("M_reop"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 6. rework
    rework_t1 = (
        pl.when(rej_t1.is_not_null() & reop_t1.is_not_null())
        .then(pl.lit(w.wr_rej) * rej_t1 + pl.lit(1.0 - w.wr_rej) * reop_t1)
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 7. inflow
    op = (pl.col("_n_po") + pl.col("_n_io")).cast(pl.Float64)
    cl = (pl.col("_n_pc") + pl.col("_n_ic")).cast(pl.Float64)
    xi = pl.max_horizontal(pl.lit(0.0), op - cl)
    inflow_t1 = (
        pl.when(active_t1)
        .then(((xi + pl.col("M_inflow") * pl.col("mu_inflow")) / (op + pl.col("M_inflow"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    # 8. tps
    tps_raw_t1 = quality_t1 * (pl.lit(1.0) - pl.lit(w.a_rework) * rework_t1) - pl.lit(w.b_inflow) * inflow_t1
    tps_norm_t1 = (
        pl.when(quality_t1.is_not_null() & rework_t1.is_not_null() & inflow_t1.is_not_null())
        .then(((tps_raw_t1 + pl.lit(w.b_inflow)) / pl.lit(1.0 + w.b_inflow)).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    repo_targets = (
        repo_joined.with_columns(
            pl.col("_n_pm").cast(pl.Int64).alias("target_pr_merged_next_wk"),
            tps_norm_t1.alias("target_composite_tps_next_wk"),
            pl.when(tps_norm_t1.is_not_null())
            .then((tps_norm_t1 >= cfg.tau_fixed).cast(pl.Int8))
            .otherwise(None)
            .cast(pl.Int8)
            .alias("target_composite_class_next_wk"),
            quality_t1.alias("target_quality_norm_next_wk"),
            rework_t1.alias("target_rework_norm_next_wk"),
            inflow_t1.alias("target_inflow_pressure_norm_next_wk"),
        )
        .select(list(REPO_WEEK_TARGETS_SCHEMA.keys()))
        .sort(["repo_key", "week_start_date"])
    )
    assert_exact_schema(
        repo_targets,
        REPO_WEEK_TARGETS_SCHEMA,
        context="build_targets_shrinkage.repo_week_targets",
    )

    # --- 2. Global-week causal next-week join with week t priors ---
    left_global = global_week_signals.with_columns(
        (pl.col("week_start_date") + pl.duration(days=7)).alias("next_week_start_date")
    ).join(
        df_priors.select(["origin_week"] + prior_cols),
        left_on="week_start_date",
        right_on="origin_week",
        how="left",
    )

    right_global = (
        global_week_signals.filter(pl.col("coverage_status") == "complete")
        .select(
            pl.col("week_start_date").alias("_r_week"),
            pl.col("eligible_repos").alias("_next_eligible_repos"),
            pl.col("pr_opened").alias("_n_po"),
            pl.col("pr_closed").alias("_n_pc"),
            pl.col("pr_merged").alias("_n_pm"),
            pl.col("issue_opened").alias("_n_io"),
            pl.col("issue_closed").alias("_n_ic"),
            pl.col("issue_reopened").alias("_n_ir"),
            pl.col("review_events").alias("_n_re"),
            pl.col("review_changes_requested").alias("_n_rcr"),
            pl.col("review_comments_valid").alias("_n_rcv"),
        )
    )

    global_joined = left_global.join(
        right_global,
        left_on="next_week_start_date",
        right_on="_r_week",
        how="left",
    )

    is_complete = pl.col("coverage_status") == "complete"
    active_gt1 = is_complete & pl.col("_n_po").is_not_null() & gate_cond & pl.col("mu_cov").is_not_null()

    g_xc = pl.min_horizontal("_n_re", "_n_po").cast(pl.Float64)
    g_nc = pl.col("_n_po").cast(pl.Float64)
    g_cov_t1 = (
        pl.when(active_gt1)
        .then(((g_xc + pl.col("M_cov") * pl.col("mu_cov")) / (g_nc + pl.col("M_cov"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_xd = pl.col("_n_rcv").cast(pl.Float64)
    g_nd = pl.col("_n_re").cast(pl.Float64)
    g_d_hat = (g_xd + pl.col("M_depth") * pl.col("mu_depth")) / (g_nd + pl.col("M_depth"))
    g_dep_t1 = (
        pl.when(active_gt1)
        .then((g_d_hat / (pl.lit(1.0) + g_d_hat)).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_quality_t1 = (
        pl.when(g_cov_t1.is_not_null() & g_dep_t1.is_not_null())
        .then(pl.lit(w.wq_cov) * g_cov_t1 + pl.lit(1.0 - w.wq_cov) * g_dep_t1)
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_xr = pl.col("_n_rcr").cast(pl.Float64)
    g_nr = pl.col("_n_re").cast(pl.Float64)
    g_rej_t1 = (
        pl.when(active_gt1)
        .then(((g_xr + pl.col("M_rej") * pl.col("mu_rej")) / (g_nr + pl.col("M_rej"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_xo = pl.min_horizontal("_n_ir", "_n_ic").cast(pl.Float64)
    g_no = pl.col("_n_ic").cast(pl.Float64)
    g_reop_t1 = (
        pl.when(active_gt1)
        .then(((g_xo + pl.col("M_reop") * pl.col("mu_reop")) / (g_no + pl.col("M_reop"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_rework_t1 = (
        pl.when(g_rej_t1.is_not_null() & g_reop_t1.is_not_null())
        .then(pl.lit(w.wr_rej) * g_rej_t1 + pl.lit(1.0 - w.wr_rej) * g_reop_t1)
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_op = (pl.col("_n_po") + pl.col("_n_io")).cast(pl.Float64)
    g_cl = (pl.col("_n_pc") + pl.col("_n_ic")).cast(pl.Float64)
    g_xi = pl.max_horizontal(pl.lit(0.0), g_op - g_cl)
    g_inflow_t1 = (
        pl.when(active_gt1)
        .then(((g_xi + pl.col("M_inflow") * pl.col("mu_inflow")) / (g_op + pl.col("M_inflow"))).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_tps_raw_t1 = g_quality_t1 * (pl.lit(1.0) - pl.lit(w.a_rework) * g_rework_t1) - pl.lit(w.b_inflow) * g_inflow_t1
    g_tps_norm_t1 = (
        pl.when(g_quality_t1.is_not_null() & g_rework_t1.is_not_null() & g_inflow_t1.is_not_null())
        .then(((g_tps_raw_t1 + pl.lit(w.b_inflow)) / pl.lit(1.0 + w.b_inflow)).clip(0.0, 1.0))
        .otherwise(None)
        .cast(pl.Float64)
    )

    g_target_pr_merged = (
        pl.when(is_complete).then(pl.col("_n_pm")).otherwise(None).cast(pl.Int64)
    )
    g_target_pr_merged_per_repo = (
        pl.when(
            is_complete
            & pl.col("_n_pm").is_not_null()
            & pl.col("_next_eligible_repos").is_not_null()
            & (pl.col("_next_eligible_repos") > 0)
        )
        .then(pl.col("_n_pm").cast(pl.Float64) / pl.col("_next_eligible_repos").cast(pl.Float64))
        .otherwise(None)
        .cast(pl.Float64)
    )

    global_targets = (
        global_joined.with_columns(
            g_target_pr_merged.alias("target_pr_merged_next_wk"),
            g_target_pr_merged_per_repo.alias("target_pr_merged_per_repo_next_wk"),
            g_tps_norm_t1.alias("target_composite_tps_next_wk"),
            pl.when(is_complete & g_tps_norm_t1.is_not_null())
            .then((g_tps_norm_t1 >= cfg.tau_fixed).cast(pl.Int8))
            .otherwise(None)
            .cast(pl.Int8)
            .alias("target_composite_class_next_wk"),
            g_quality_t1.alias("target_quality_norm_next_wk"),
            g_rework_t1.alias("target_rework_norm_next_wk"),
            g_inflow_t1.alias("target_inflow_pressure_norm_next_wk"),
        )
        .select(list(GLOBAL_WEEK_TARGETS_SCHEMA.keys()))
        .sort("week_start_date")
    )
    assert_exact_schema(
        global_targets,
        GLOBAL_WEEK_TARGETS_SCHEMA,
        context="build_targets_shrinkage.global_week_targets",
    )

    return repo_targets, global_targets

