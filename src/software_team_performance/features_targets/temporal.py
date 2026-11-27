from __future__ import annotations

from typing import Sequence

import polars as pl

from software_team_performance.features_targets.schemas import build_temporal_feature_names
from software_team_performance.preparation.schemas import Step2PrunedSchemaArtifact


def resolve_temporal_base_columns(
    pruned_schema: Step2PrunedSchemaArtifact | None,
    configured_columns: Sequence[str],
    available_columns: Sequence[str],
) -> tuple[str, ...]:
    available_set = set(available_columns)
    if pruned_schema is not None:
        allowed_set = set(pruned_schema.kept_metric_columns) & available_set
    else:
        allowed_set = available_set
    resolved = tuple(col for col in configured_columns if col in allowed_set)
    if not resolved:
        raise ValueError("No valid temporal base columns resolved against Step 2 daily panel schema")
    return resolved


def build_causal_temporal_features(
    daily_panel: pl.DataFrame | pl.LazyFrame,
    spine_df: pl.DataFrame,
    base_columns: Sequence[str],
    *,
    lags: Sequence[int] = (3, 7, 10),
    rolling_windows: Sequence[int] = (7, 14),
) -> pl.DataFrame:
    if spine_df.is_empty():
        cols = ["org_name", "repo_name", "origin_date", *build_temporal_feature_names(base_columns, lags, rolling_windows)]
        schema = {
            "org_name": pl.String,
            "repo_name": pl.String,
            "origin_date": pl.Date,
            **{c: pl.Float64 for c in cols[3:]},
        }
        return pl.DataFrame(schema=schema)

    lf = daily_panel.lazy() if isinstance(daily_panel, pl.DataFrame) else daily_panel
    sorted_lf = lf.select(["org_name", "repo_name", "date", *base_columns]).sort(
        ["org_name", "repo_name", "date"]
    )

    with_runs = (
        sorted_lf.with_columns(
            (
                (pl.col("date") - pl.col("date").shift(1).over(["org_name", "repo_name"]))
                .dt.total_days()
                .fill_null(1)
                != 1
            )
            .cast(pl.Int64)
            .alias("_is_gap")
        )
        .with_columns(
            pl.col("_is_gap").cum_sum().over(["org_name", "repo_name"]).alias("_run_id")
        )
        .with_columns(
            pl.int_range(1, pl.len() + 1)
            .over(["org_name", "repo_name", "_run_id"])
            .cast(pl.Int64)
            .alias("_run_day_count")
        )
    )

    partition_keys = ["org_name", "repo_name", "_run_id"]
    temporal_exprs: list[pl.Expr] = []
    feature_names: list[str] = []

    for base_col in base_columns:
        val_expr = pl.col(base_col).cast(pl.Float64)
        for lag in lags:
            col_name = f"temporal_{base_col}_lag_{lag}d"
            feature_names.append(col_name)
            temporal_exprs.append(val_expr.shift(lag).over(partition_keys).alias(col_name))
        for window in rolling_windows:
            mean_name = f"temporal_{base_col}_roll_mean_{window}d"
            std_name = f"temporal_{base_col}_roll_std_{window}d"
            feature_names.extend([mean_name, std_name])
            temporal_exprs.append(
                val_expr.rolling_mean(window_size=window, min_samples=window)
                .over(partition_keys)
                .alias(mean_name)
            )
            temporal_exprs.append(
                val_expr.rolling_std(window_size=window, min_samples=window, ddof=1)
                .over(partition_keys)
                .alias(std_name)
            )

    daily_features_lf = with_runs.with_columns(temporal_exprs).select(
        ["org_name", "repo_name", "date", "_run_day_count", *feature_names]
    )

    origin_keys = spine_df.select(["org_name", "repo_name", "origin_date"]).lazy()
    joined = (
        origin_keys.join(
            daily_features_lf,
            left_on=["org_name", "repo_name", "origin_date"],
            right_on=["org_name", "repo_name", "date"],
            how="left",
        )
        .collect()
        .sort(["org_name", "repo_name", "origin_date"])
    )

    min_required_days = max([*lags, *rolling_windows])
    if joined["_run_day_count"].is_null().any():
        raise AssertionError("Temporal feature join produced missing origin_date matches")
    min_observed = int(joined["_run_day_count"].min())
    if min_observed < min_required_days:
        raise AssertionError(
            f"Incomplete history before origin_date: min_run_day_count={min_observed} < {min_required_days}"
        )

    for col_name in feature_names:
        null_cnt = int(joined[col_name].is_null().sum())
        if null_cnt > 0:
            raise AssertionError(f"Temporal feature '{col_name}' contains {null_cnt} null values")

    return joined.drop("_run_day_count")
