"""Step 2b: Calendar week spine, coverage conformance, and repo-week frame."""

from __future__ import annotations

import polars as pl

from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    CLEANED_EVENTS_SCHEMA,
    WEEK_COVERAGE_SCHEMA,
    PipelineContractError,
    validate_columns,
)


def build_week_spine(cfg: PipelineConfig = PipelineConfig()) -> pl.DataFrame:
    """Generate continuous sequence of Monday-start ISO weeks for [window_start, window_end].

    Adheres to REQ-CAL-01:
    - Interval '1w' from cfg.window_start to cfg.window_end.
    - Columns: iso_year (Int32), iso_week (Int8), week_start_date (Date).
    - Default window yields 195 rows.
    """
    weeks = pl.date_range(cfg.window_start, cfg.window_end, interval="1w", eager=True)
    return (
        pl.DataFrame({"week_start_date": weeks})
        .select(
            pl.col("week_start_date").dt.iso_year().cast(pl.Int32).alias("iso_year"),
            pl.col("week_start_date").dt.week().cast(pl.Int8).alias("iso_week"),
            pl.col("week_start_date").cast(pl.Date).alias("week_start_date"),
        )
        .sort("week_start_date")
    )


def build_week_coverage(
    df_week_coverage: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, dict]:
    """Validate coverage table, left-join to week spine, and derive coverage flags.

    Adheres to REQ-CAL-02:
    - Validates schema against WEEK_COVERAGE_SCHEMA.
    - Enforces Monday constraint on week_start_date (dt.weekday() == 1).
    - Enforces uniqueness of week_start_date.
    - Left-joins to week spine; unobserved weeks have hours_present filled with 0.
    - Derives hours_missing, coverage_complete, and coverage_status.
    - Returns coverage DataFrame and diagnostics dictionary.
    """
    validate_columns(df_week_coverage, WEEK_COVERAGE_SCHEMA, context="build_week_coverage")

    if not (df_week_coverage["week_start_date"].dt.weekday() == 1).all():
        raise PipelineContractError(
            "All week_start_date in df_week_coverage must be a Monday (weekday == 1)"
        )

    if df_week_coverage["week_start_date"].n_unique() != df_week_coverage.height:
        raise PipelineContractError(
            "df_week_coverage contains duplicate week_start_date values"
        )

    spine = build_week_spine(cfg)
    joined = spine.join(df_week_coverage, on="week_start_date", how="left")

    unobserved_weeks = joined.filter(pl.col("hours_present").is_null()).height

    hours_present_expr = pl.col("hours_present").fill_null(0).cast(pl.Int16)
    hours_missing_expr = (pl.lit(168, dtype=pl.Int16) - hours_present_expr).cast(pl.Int16)
    coverage_complete_expr = hours_present_expr >= cfg.min_hours
    coverage_status_expr = (
        pl.when(coverage_complete_expr)
        .then(pl.lit("complete"))
        .otherwise(pl.lit("incomplete"))
    )

    df_cov = (
        joined.select(
            pl.col("iso_year").cast(pl.Int32),
            pl.col("iso_week").cast(pl.Int8),
            pl.col("week_start_date").cast(pl.Date),
            hours_present_expr.alias("hours_present"),
            hours_missing_expr.alias("hours_missing"),
            coverage_complete_expr.alias("coverage_complete"),
            coverage_status_expr.alias("coverage_status"),
        )
        .sort("week_start_date")
    )

    complete_weeks = df_cov.filter(pl.col("coverage_complete")).height
    incomplete_weeks = df_cov.height - complete_weeks

    cov_diag = {
        "complete_weeks": complete_weeks,
        "incomplete_weeks": incomplete_weeks,
        "total_weeks": df_cov.height,
        "unobserved_weeks": unobserved_weeks,
    }
    for th in cfg.min_hours_report_values:
        cov_diag[f"complete_weeks_{th}"] = df_cov.filter(
            pl.col("hours_present") >= th
        ).height

    return df_cov, cov_diag


def build_repo_week_frame(
    df_cleaned: pl.DataFrame | pl.LazyFrame,
    df_week_cov: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, dict]:
    """Construct repo-week frame bounded by repo tenure and filtered to complete weeks.

    Adheres to REQ-CAL-03 and REQ-CAL-04:
    - first_week: earliest in-window event (created_at week or valid merged_week_start_date).
    - canonical repo_name: repo_name of latest in-window created event.
    - dormant exit: optional truncation if >= dormant_exit_weeks consecutive complete inactive weeks.
    - Incomplete coverage weeks (coverage_complete == False) MUST NOT appear in output.
    - Sorted by ["repo_key", "week_start_date"].
    """
    validate_columns(df_cleaned, CLEANED_EVENTS_SCHEMA, context="build_repo_week_frame")

    if isinstance(df_cleaned, pl.LazyFrame):
        df_events = df_cleaned.collect()
    else:
        df_events = df_cleaned

    # Filter to in-window events
    in_window_created = df_events.filter(
        (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )

    in_window_merged = df_events.filter(
        (pl.col("event_type") == "PullRequestEvent")
        & (pl.col("action") == "closed")
        & (pl.col("merged") == 1)
        & (pl.col("number") > 0)
        & pl.col("merged_week_start_date").is_not_null()
        & (pl.col("merged_week_start_date") >= cfg.window_start)
        & (pl.col("merged_week_start_date") <= cfg.window_end)
    )

    # Union candidate event weeks per repo_key to find first_week
    created_weeks = in_window_created.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date).alias("candidate_week"),
    )
    merged_weeks = in_window_merged.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("merged_week_start_date").cast(pl.Date).alias("candidate_week"),
    )

    all_candidate_weeks = pl.concat([created_weeks, merged_weeks], how="vertical")

    if all_candidate_weeks.height == 0:
        empty_schema: dict[str, pl.DataType] = {
            "repo_key": pl.String,
            "repo_name": pl.String,
            "iso_year": pl.Int32,
            "iso_week": pl.Int8,
            "week_start_date": pl.Date,
            "hours_missing": pl.Int16,
        }
        empty_diag = {
            "total_repos": 0,
            "total_repo_weeks": 0,
            "repo_tenures": {},
            "dormant_truncated_repos_count": 0,
        }
        return pl.DataFrame(schema=empty_schema), empty_diag

    # Determine first_week per repo_key
    first_weeks_df = (
        all_candidate_weeks.group_by("repo_key")
        .agg(pl.col("candidate_week").min().alias("first_week"))
    )
    first_weeks_map = dict(
        zip(
            first_weeks_df["repo_key"].to_list(),
            first_weeks_df["first_week"].to_list(),
        )
    )

    # Determine canonical repo_name per repo_key (latest in-window event by created_at)
    all_in_window_events = pl.concat(
        [
            in_window_created.select("repo_key", "repo_name", "created_at"),
            in_window_merged.select("repo_key", "repo_name", "created_at"),
        ],
        how="vertical",
    )
    canonical_names_df = (
        all_in_window_events.sort("created_at")
        .group_by("repo_key")
        .agg(pl.col("repo_name").last().alias("canonical_repo_name"))
    )
    canonical_names_map = dict(
        zip(
            canonical_names_df["repo_key"].to_list(),
            canonical_names_df["canonical_repo_name"].to_list(),
        )
    )

    # Active complete weeks list
    complete_weeks_df = df_week_cov.filter(
        pl.col("coverage_complete") == True  # noqa: E712
    ).sort("week_start_date")
    complete_weeks_list = complete_weeks_df["week_start_date"].to_list()

    # Precompute set of active weeks per repo_key
    active_weeks_per_repo: dict[str, set] = {}
    for rk in first_weeks_map:
        weeks_set = set(
            all_candidate_weeks.filter(pl.col("repo_key") == rk)["candidate_week"].to_list()
        )
        active_weeks_per_repo[rk] = weeks_set

    # Determine end_week per repo_key
    end_weeks_map: dict[str, pl.Date] = {}
    dormant_truncated_count = 0
    d_exit = cfg.dormant_exit_weeks

    for rk, fw in first_weeks_map.items():
        if d_exit is None:
            end_weeks_map[rk] = cfg.window_end
        else:
            repo_complete_weeks = [w for w in complete_weeks_list if w >= fw]
            active_set = active_weeks_per_repo.get(rk, set())

            consecutive_zeroes = 0
            truncated_end_week = None

            for idx, w in enumerate(repo_complete_weeks):
                if w not in active_set:
                    consecutive_zeroes += 1
                    if consecutive_zeroes >= d_exit:
                        # Truncate before the first week of this zero streak
                        first_zero_idx = idx - d_exit + 1
                        if first_zero_idx > 0:
                            truncated_end_week = repo_complete_weeks[first_zero_idx - 1]
                        else:
                            truncated_end_week = fw
                        break
                else:
                    consecutive_zeroes = 0

            if truncated_end_week is not None:
                end_weeks_map[rk] = truncated_end_week
                dormant_truncated_count += 1
            else:
                end_weeks_map[rk] = cfg.window_end

    # Build repo-week rows by crossing repos with complete coverage weeks within tenure
    repo_rows: list[dict] = []
    repo_tenures: dict[str, dict] = {}

    complete_weeks_dict = complete_weeks_df.to_dicts()

    for rk in sorted(first_weeks_map.keys()):
        fw = first_weeks_map[rk]
        ew = end_weeks_map[rk]
        r_name = canonical_names_map[rk]
        repo_week_count = 0

        for cov_row in complete_weeks_dict:
            w_date = cov_row["week_start_date"]
            if fw <= w_date <= ew:
                repo_rows.append(
                    {
                        "repo_key": rk,
                        "repo_name": r_name,
                        "iso_year": cov_row["iso_year"],
                        "iso_week": cov_row["iso_week"],
                        "week_start_date": w_date,
                        "hours_missing": cov_row["hours_missing"],
                    }
                )
                repo_week_count += 1

        repo_tenures[rk] = {
            "first_week": str(fw),
            "end_week": str(ew),
            "total_weeks": repo_week_count,
        }

    repo_week_frame = (
        pl.DataFrame(
            repo_rows,
            schema={
                "repo_key": pl.String,
                "repo_name": pl.String,
                "iso_year": pl.Int32,
                "iso_week": pl.Int8,
                "week_start_date": pl.Date,
                "hours_missing": pl.Int16,
            },
        ).sort(["repo_key", "week_start_date"])
        if repo_rows
        else pl.DataFrame(
            schema={
                "repo_key": pl.String,
                "repo_name": pl.String,
                "iso_year": pl.Int32,
                "iso_week": pl.Int8,
                "week_start_date": pl.Date,
                "hours_missing": pl.Int16,
            }
        )
    )

    cal_diag = {
        "total_repos": len(first_weeks_map),
        "total_repo_weeks": repo_week_frame.height,
        "repo_tenures": repo_tenures,
        "dormant_truncated_repos_count": dormant_truncated_count,
    }

    return repo_week_frame, cal_diag
