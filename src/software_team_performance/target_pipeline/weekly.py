"""Step 2c: Weekly signal aggregation conforming to REPO and GLOBAL schemas."""

from __future__ import annotations

import polars as pl

from software_team_performance.target_pipeline.calendar import (
    build_repo_week_frame,
    build_week_coverage,
)
from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    GLOBAL_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
    assert_exact_schema,
)
from software_team_performance.target_pipeline.signals import (
    count_weekly_signals,
    extract_signal_events,
)


def extract_weekly_atomic_signals(
    df_cleaned: pl.DataFrame | pl.LazyFrame,
    df_week_coverage: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Generate repo-week signals, global-week signals, and Step 2 diagnostics.

    Adheres strictly to REQ-CAL-05:
    - Extracts atomic signals and computes weekly counts per repo.
    - Conforms week coverage against spine.
    - Constructs dense repo-week frame bounded by repo tenure excluding incomplete weeks.
    - Assembles repo_week_signals (missing signals filled with 0, REPO_WEEK_SIGNALS_SCHEMA).
    - Assembles global_week_signals (incomplete weeks have null eligible_repos and null signals,
      GLOBAL_WEEK_SIGNALS_SCHEMA).
    - Returns (repo_week_signals, global_week_signals, diagnostics).
    """
    # 1. Signal extraction and counting
    df_signal_events, sig_diag = extract_signal_events(df_cleaned, cfg)
    df_weekly_counts = count_weekly_signals(
        df_signal_events, include_bots_in_reviews=False
    )

    # 2. Week coverage and repo tenure calendar
    df_cov, cov_diag = build_week_coverage(df_week_coverage, cfg)
    repo_week_frame, cal_diag = build_repo_week_frame(df_cleaned, df_cov, cfg)

    # 3. Assemble repo_week_signals
    if repo_week_frame.height > 0:
        repo_week_signals = (
            repo_week_frame.join(
                df_weekly_counts,
                on=["repo_key", "week_start_date"],
                how="left",
            )
            .with_columns(
                [pl.col(sig).fill_null(0).cast(pl.Int64) for sig in ATOMIC_SIGNALS]
            )
            .select(list(REPO_WEEK_SIGNALS_SCHEMA.keys()))
            .sort(["repo_key", "week_start_date"])
        )
    else:
        repo_week_signals = pl.DataFrame(schema=REPO_WEEK_SIGNALS_SCHEMA)

    assert_exact_schema(
        repo_week_signals,
        REPO_WEEK_SIGNALS_SCHEMA,
        context="extract_weekly_atomic_signals.repo_week_signals",
    )

    # 4. Assemble global_week_signals
    if repo_week_signals.height > 0:
        repo_aggs = repo_week_signals.group_by("week_start_date").agg(
            pl.len().cast(pl.Int64).alias("eligible_repos"),
            *[pl.col(sig).sum().cast(pl.Int64).alias(sig) for sig in ATOMIC_SIGNALS],
        )
    else:
        empty_agg_schema: dict[str, pl.DataType] = {
            "week_start_date": pl.Date,
            "eligible_repos": pl.Int64,
            **{sig: pl.Int64 for sig in ATOMIC_SIGNALS},
        }
        repo_aggs = pl.DataFrame(schema=empty_agg_schema)

    global_joined = df_cov.join(repo_aggs, on="week_start_date", how="left")

    global_week_signals = (
        global_joined.select(
            pl.col("iso_year").cast(pl.Int32),
            pl.col("iso_week").cast(pl.Int8),
            pl.col("week_start_date").cast(pl.Date),
            pl.col("hours_missing").cast(pl.Int16),
            pl.col("coverage_status").cast(pl.String),
            pl.when(pl.col("coverage_status") == "complete")
            .then(pl.col("eligible_repos").fill_null(0).cast(pl.Int64))
            .otherwise(pl.lit(None, dtype=pl.Int64))
            .alias("eligible_repos"),
            *[
                pl.when(pl.col("coverage_status") == "complete")
                .then(pl.col(sig).fill_null(0).cast(pl.Int64))
                .otherwise(pl.lit(None, dtype=pl.Int64))
                .alias(sig)
                for sig in ATOMIC_SIGNALS
            ],
        )
        .select(list(GLOBAL_WEEK_SIGNALS_SCHEMA.keys()))
        .sort("week_start_date")
    )

    assert_exact_schema(
        global_week_signals,
        GLOBAL_WEEK_SIGNALS_SCHEMA,
        context="extract_weekly_atomic_signals.global_week_signals",
    )

    # 5. Assemble diagnostics
    diagnostics = {
        "signals": sig_diag,
        "coverage": cov_diag,
        "calendar": cal_diag,
        **sig_diag,
        **cov_diag,
        **cal_diag,
    }

    return repo_week_signals, global_week_signals, diagnostics
