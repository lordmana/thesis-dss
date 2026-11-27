from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from software_team_performance.extraction.schemas import PRE_CUTOFF_END_UTC
from software_team_performance.features_targets.schemas import SPINE_METADATA_SCHEMA
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK, SplitRole
from software_team_performance.preparation.schemas import STEP2_DAILY_PANEL_KEY_SCHEMA


def _validate_daily_key_columns(df: pl.DataFrame | pl.LazyFrame) -> None:
    schema = df.collect_schema() if isinstance(df, pl.LazyFrame) else df.schema
    for col, expected_dtype in STEP2_DAILY_PANEL_KEY_SCHEMA.items():
        if col not in schema:
            raise KeyError(f"Daily panel missing required key column '{col}'")
        if schema[col] != expected_dtype:
            raise TypeError(
                f"Daily panel column '{col}' has dtype {schema[col]}, expected {expected_dtype}"
            )


def build_biweek_forecast_spine(
    daily_panel: pl.DataFrame | pl.LazyFrame,
    *,
    cutoff_date: date = PRE_CUTOFF_END_UTC.date(),
    bi_week_days: int = DAYS_PER_BI_WEEK,
) -> pl.DataFrame:
    _validate_daily_key_columns(daily_panel)
    lf = daily_panel.lazy() if isinstance(daily_panel, pl.DataFrame) else daily_panel

    biweeks = (
        lf.group_by(
            [
                "org_name",
                "repo_name",
                "partition_role",
                "split_role",
                "bi_week_index",
                "bi_week_id",
            ]
        )
        .agg(
            pl.col("date").min().alias("origin_start_date"),
            pl.col("date").max().alias("origin_date"),
            pl.len().cast(pl.Int64).alias("_n_days"),
            pl.col("date").n_unique().cast(pl.Int64).alias("_n_unique_dates"),
        )
        .filter(
            (pl.col("_n_days") == bi_week_days)
            & (pl.col("_n_unique_dates") == bi_week_days)
            & ((pl.col("origin_date") - pl.col("origin_start_date")).dt.total_days() == (bi_week_days - 1))
        )
        .sort(["org_name", "repo_name", "origin_start_date"])
        .collect()
    )

    if biweeks.is_empty():
        return pl.DataFrame(schema=SPINE_METADATA_SCHEMA)

    paired = biweeks.with_columns(
        pl.col("origin_start_date").shift(-1).over(["org_name", "repo_name"]).alias("target_start_date"),
        pl.col("origin_date").shift(-1).over(["org_name", "repo_name"]).alias("target_end_date"),
        pl.col("bi_week_index").shift(-1).over(["org_name", "repo_name"]).alias("target_bi_week_index"),
        pl.col("bi_week_id").shift(-1).over(["org_name", "repo_name"]).alias("target_bi_week_id"),
        pl.col("split_role").shift(-1).over(["org_name", "repo_name"]).alias("target_split_role"),
    ).rename(
        {
            "bi_week_index": "origin_bi_week_index",
            "bi_week_id": "origin_bi_week_id",
            "split_role": "origin_split_role",
        }
    )

    contiguous = (
        paired.filter(
            pl.col("target_start_date").is_not_null()
            & (pl.col("target_start_date") == (pl.col("origin_date") + timedelta(days=1)))
            & (pl.col("target_end_date") == (pl.col("origin_date") + timedelta(days=bi_week_days)))
        )
        .with_columns(
            (
                (pl.col("origin_date") < pl.lit(cutoff_date))
                & (pl.col("target_end_date") >= pl.lit(cutoff_date))
            ).alias("straddles_pre_cutoff")
        )
        .select(list(SPINE_METADATA_SCHEMA.keys()))
        .sort(["org_name", "repo_name", "origin_date"])
    )

    unique_keys = contiguous.select(["org_name", "repo_name", "origin_bi_week_id"]).n_unique()
    if unique_keys != contiguous.height:
        raise AssertionError(
            f"Duplicate spine keys detected: {unique_keys} unique != {contiguous.height} rows"
        )

    bad_oos = contiguous.filter(
        (pl.col("origin_split_role") == SplitRole.EXTERNAL_OOS_LOOKBACK.value)
        & (pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value)
    )
    if bad_oos.height > 0:
        raise AssertionError("External OOS lookback row leaked into core_train_val target")

    return contiguous
