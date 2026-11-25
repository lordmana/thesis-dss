"""Orchestrator for the Repo-Week feature aggregation pipeline."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

import polars as pl

from software_team_performance.feature_pipeline.contracts import (
    CANONICAL_PRIMARY_KEYS,
    CANONICAL_SPINE_COLS,
    FeatureContractError,
    FeatureTier,
    TIER_1_RAW_NATIVE_COLS,
    select_feature_tier,
    validate_spine_alignment,
)
from software_team_performance.feature_pipeline.extraction import (
    build_events_lazyframe,
    extract_feature_aggregations,
    prepare_cleaned_events_lazy,
)
from software_team_performance.feature_pipeline.rolling import compute_causal_rolling_features


def fill_inactive_week_nulls(df: pl.DataFrame) -> pl.DataFrame:
    """Enforce Section 2 Inactive Weeks missing value handling contract.

    - Count, sum, proportion, ratio, and indicator features fill_null with 0 / 0.0.
    - Conditional distributions (mean, median, max, std) retain null.
    """
    fill_exprs: list[pl.Expr] = []

    for col_name, dtype in df.schema.items():
        if col_name in CANONICAL_SPINE_COLS:
            continue

        # Zero-fill integer counts, sums, and binary flags
        if (
            col_name in TIER_1_RAW_NATIVE_COLS
            or col_name.startswith("cnt_")
            or col_name.startswith("sum_")
            or col_name.endswith("_sum")
            or col_name.startswith("unique_")
            or col_name.startswith("has_")
            or col_name in ("fe_total_events_cnt", "active_days_in_week", "new_members_added_cnt")
        ):
            fill_exprs.append(pl.col(col_name).fill_null(0))

        # Zero-fill floating proportions and ratios
        elif (
            col_name.startswith("prop_")
            or col_name.startswith("ratio_")
            or col_name in (
                "bot_event_ratio",
                "actor_hhi",
                "top1_actor_event_share",
                "weekend_event_ratio",
                "empty_body_ratio",
            )
        ):
            fill_exprs.append(pl.col(col_name).fill_null(0.0))

    if fill_exprs:
        return df.with_columns(fill_exprs)
    return df


def validate_null_and_inf_safety(df: pl.DataFrame) -> None:
    """Validate that counts and ratios contain zero NaN and zero Inf."""
    check_cols: list[str] = [
        c
        for c in df.columns
        if c in TIER_1_RAW_NATIVE_COLS
        or c.startswith("cnt_")
        or c.startswith("sum_")
        or c.endswith("_sum")
        or c.startswith("prop_")
        or c.startswith("ratio_")
        or c.startswith("unique_")
        or c in (
            "fe_total_events_cnt",
            "bot_event_ratio",
            "actor_hhi",
            "top1_actor_event_share",
            "active_days_in_week",
            "weekend_event_ratio",
            "repo_tenure_weeks_t",
        )
    ]

    for col in check_cols:
        col_series = df[col]
        # Check for NaN / Inf if floating
        if col_series.dtype == pl.Float64:
            nan_count = col_series.is_nan().sum()
            inf_count = col_series.is_infinite().sum()
            if nan_count > 0:
                raise FeatureContractError(f"Column '{col}' contains {nan_count} NaN values")
            if inf_count > 0:
                raise FeatureContractError(f"Column '{col}' contains {inf_count} Inf values")
        null_count = col_series.is_null().sum()
        if null_count > 0:
            raise FeatureContractError(
                f"Count/Ratio column '{col}' has {null_count} unhandled nulls"
            )

    # General NaN and Inf safety check for all floating-point columns
    for col_name, dtype in df.schema.items():
        if dtype == pl.Float64:
            nan_cnt = df[col_name].is_nan().sum()
            inf_cnt = df[col_name].is_infinite().sum()
            if nan_cnt > 0:
                raise FeatureContractError(f"Column '{col_name}' contains {nan_cnt} NaN values")
            if inf_cnt > 0:
                raise FeatureContractError(f"Column '{col_name}' contains {inf_cnt} Inf values")


def build_repo_week_features(
    raw_events: Sequence[str | Path] | pl.DataFrame | pl.LazyFrame,
    df_targets: pl.DataFrame | pl.LazyFrame | Path | str,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: Sequence[str] = (),
    window_start: date = date(2022, 1, 3),
    window_end: date | None = date(2025, 9, 22),
    expected_rows: int = 85_255,
    feature_tier: FeatureTier = "full",
) -> pl.DataFrame:
    """Build feature matrix strictly aligned 1-to-1 onto canonical Target Spine.

    Parameters
    ----------
    raw_events:
        Sequence of parquet file paths, DataFrame, or LazyFrame containing raw events.
    df_targets:
        Target table (repo_week_targets.parquet) or path to it.
    df_repo_alias:
        Optional repo alias DataFrame from parse_audit_csv.
    excluded_repos:
        Sequence of repo names to exclude.
    window_start:
        Start date (Monday). Defaults to 2022-01-03.
    window_end:
        End date (Monday). Defaults to 2025-09-22.
    expected_rows:
        Expected number of rows in Target Spine (85,255).
    feature_tier:
        Feature tier for progressive ablation study:
        - "raw_only": Tier 1 (strictly native column aggregations only).
        - "domain": Tier 1 + Tier 2 (native + cross-sectional domain features).
        - "full": Tier 1 + Tier 2 + Tier 3 (all features including causal rolling lags).

    Returns
    -------
    pl.DataFrame:
        Master feature matrix aligned 1-to-1 to Target Spine.
    """
    # 1. Resolve Target Spine
    if isinstance(df_targets, (str, Path)):
        df_tgt = pl.read_parquet(df_targets)
    elif isinstance(df_targets, pl.LazyFrame):
        df_tgt = df_targets.collect()
    else:
        df_tgt = df_targets

    spine = df_tgt.select(list(CANONICAL_SPINE_COLS)).sort(list(CANONICAL_PRIMARY_KEYS))

    # 2. Build LazyFrame for raw events & apply cleaning
    lf_raw = build_events_lazyframe(raw_events)
    lf_cleaned = prepare_cleaned_events_lazy(
        lf_raw,
        df_repo_alias=df_repo_alias,
        excluded_repos=excluded_repos,
        window_start=window_start,
        window_end=window_end,
    )

    # 3. Extract and aggregate weekly features
    df_extracted = extract_feature_aggregations(lf_cleaned, feature_tier=feature_tier)

    # 4. Left-Join onto Canonical Spine
    df_aligned = (
        spine.join(
            df_extracted,
            on=list(CANONICAL_PRIMARY_KEYS),
            how="left",
        )
        .sort(list(CANONICAL_PRIMARY_KEYS))
    )

    # 5. Inactive weeks null filling
    df_filled = fill_inactive_week_nulls(df_aligned)

    # 6. Causal rolling history features (<= t) if requested
    if feature_tier == "full":
        df_features = compute_causal_rolling_features(df_filled)
    else:
        df_features = df_filled

    # 7. Slice to requested feature tier
    df_features = select_feature_tier(df_features, tier=feature_tier, include_spine=True)

    # 8. Alignment & Safety Assertions
    validate_spine_alignment(df_features, df_tgt, expected_rows=expected_rows)
    validate_null_and_inf_safety(df_features)

    return df_features
