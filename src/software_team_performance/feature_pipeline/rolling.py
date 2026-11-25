"""Causal rolling history, difference momentum, and repo tenure feature calculations."""

from __future__ import annotations

from typing import Sequence
import polars as pl

from software_team_performance.feature_pipeline.contracts import ROLLING_CORE_METRICS


def compute_causal_rolling_features(
    df: pl.DataFrame,
    core_metrics: Sequence[str] = ROLLING_CORE_METRICS,
) -> pl.DataFrame:
    """Compute strictly causal rolling means, lags, and tenure over repo_key.

    Adheres to Section 3 & 4 (Anti-Leakage & Feature Engineering Specification):
    - Must be executed after alignment onto canonical spine.
    - Sorted ascending by ["repo_key", "week_start_date"].
    - Rolling windows (4-week, 8-week) strictly look back over <= t (including current week t).
    - Momentum diff_1w = val_t - val_{t-1} (first observed week filled with 0.0).
    - repo_tenure_weeks_t computes the cumulative observed weeks for each repo.

    Parameters
    ----------
    df:
        DataFrame aligned to canonical spine, sorted by ["repo_key", "week_start_date"].
    core_metrics:
        Sequence of core metric column names to compute rolling features for.

    Returns
    -------
    pl.DataFrame:
        DataFrame augmented with causal rolling and tenure features.
    """
    df_sorted = df.sort(["repo_key", "week_start_date"])

    rolling_exprs: list[pl.Expr] = [
        pl.int_range(1, pl.len() + 1)
        .over("repo_key")
        .cast(pl.Int32)
        .alias("repo_tenure_weeks_t")
    ]

    for col in core_metrics:
        if col not in df_sorted.columns:
            continue

        c_expr = pl.col(col).cast(pl.Float64)

        # 4-week causal rolling mean
        rolling_exprs.append(
            c_expr.rolling_mean(window_size=4, min_samples=1)
            .over("repo_key")
            .alias(f"{col}_rolling_mean_4w")
        )
        # 8-week causal rolling mean
        rolling_exprs.append(
            c_expr.rolling_mean(window_size=8, min_samples=1)
            .over("repo_key")
            .alias(f"{col}_rolling_mean_8w")
        )
        # 1-week momentum difference: val_t - val_{t-1}
        rolling_exprs.append(
            (c_expr - c_expr.shift(1))
            .over("repo_key")
            .fill_null(0.0)
            .alias(f"{col}_diff_1w")
        )

    return df_sorted.with_columns(rolling_exprs)
