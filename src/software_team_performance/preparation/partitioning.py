from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import polars as pl

from software_team_performance.extraction.bot_filtering import normalize_login_value
from software_team_performance.extraction.schemas import PartitionRole
from software_team_performance.preparation.config import (
    DAYS_PER_BI_WEEK,
    DAYS_PER_WEEK,
    SplitRole,
    Step2Config,
)
from software_team_performance.preparation.schemas import OverlapMetrics


def assign_split_role(
    frame: pl.DataFrame | pl.LazyFrame,
    config: Step2Config = Step2Config(),
) -> pl.DataFrame | pl.LazyFrame:
    part_str = pl.col("partition_role").cast(pl.String)
    split_expr = (
        pl.when(
            (part_str == PartitionRole.CORE.value)
            & (pl.col("created_at") >= pl.lit(config.extraction_start_utc))
            & (pl.col("created_at") < pl.lit(config.pre_cutoff_end_utc))
        )
        .then(pl.lit(SplitRole.CORE_TRAIN_VAL.value))
        .when(
            (part_str == PartitionRole.CORE.value)
            & (pl.col("created_at") >= pl.lit(config.pre_cutoff_end_utc))
            & (pl.col("created_at") < pl.lit(config.extraction_end_utc))
        )
        .then(pl.lit(SplitRole.CORE_INTERNAL_TEST.value))
        .when(
            (part_str == PartitionRole.EXTERNAL_OOS.value)
            & (pl.col("created_at") >= pl.lit(config.external_oos_lookback_start_utc))
            & (pl.col("created_at") < pl.lit(config.pre_cutoff_end_utc))
        )
        .then(pl.lit(SplitRole.EXTERNAL_OOS_LOOKBACK.value))
        .when(
            (part_str == PartitionRole.EXTERNAL_OOS.value)
            & (pl.col("created_at") >= pl.lit(config.pre_cutoff_end_utc))
            & (pl.col("created_at") < pl.lit(config.extraction_end_utc))
        )
        .then(pl.lit(SplitRole.EXTERNAL_OOS_TEST.value))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("split_role")
    )
    return frame.with_columns(split_expr).filter(pl.col("split_role").is_not_null())


def compute_overlap_metrics(
    train_contributors: set[str],
    oos_contributors: set[str],
) -> OverlapMetrics:
    shared = len(train_contributors & oos_contributors)
    union = len(train_contributors | oos_contributors)
    jaccard = (shared / union) if union > 0 else 0.0
    containment = (shared / len(oos_contributors)) if oos_contributors else 0.0
    return OverlapMetrics(
        train_contributors=len(train_contributors),
        oos_contributors=len(oos_contributors),
        shared_contributors=shared,
        jaccard_similarity=jaccard,
        containment_oos=containment,
    )


def _extract_normalized_logins(frame: pl.DataFrame | pl.LazyFrame, login_col: str) -> set[str]:
    lf = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
    values = (
        lf.select(pl.col(login_col).cast(pl.String).str.strip_chars().str.to_lowercase().alias("login"))
        .filter(pl.col("login").is_not_null() & ~pl.col("login").is_in(["", "none", "null"]))
        .unique()
        .collect()["login"]
        .to_list()
    )
    return {norm for item in values if (norm := normalize_login_value(item)) is not None}


def audit_and_filter_contributor_overlap(
    train_frame: pl.DataFrame | pl.LazyFrame,
    oos_frame: pl.DataFrame | pl.LazyFrame,
    *,
    login_col: str = "actor_login",
    drop_zero_test_repos: bool = True,
) -> tuple[pl.DataFrame, dict[str, Any], pl.DataFrame, pl.DataFrame]:
    train_actors = _extract_normalized_logins(train_frame, login_col)
    oos_df = oos_frame.collect() if isinstance(oos_frame, pl.LazyFrame) else oos_frame
    oos_norm = oos_df.with_columns(
        pl.col(login_col).cast(pl.String).str.strip_chars().str.to_lowercase().alias("_norm_actor")
    )

    pre_oos_actors = {
        norm
        for v in oos_norm["_norm_actor"].unique().to_list()
        if (norm := normalize_login_value(v)) is not None
    }
    pre_metrics = compute_overlap_metrics(train_actors, pre_oos_actors)
    shared_actors = sorted(train_actors & pre_oos_actors)

    repo_rows: list[dict[str, Any]] = []
    for repo_row in (
        oos_norm.select(["org_name", "repo_name"]).unique().sort(["org_name", "repo_name"]).to_dicts()
    ):
        org_name = str(repo_row["org_name"])
        repo_name = str(repo_row["repo_name"])
        sub = oos_norm.filter(pl.col("repo_name") == repo_name)
        repo_actors = {
            norm
            for v in sub["_norm_actor"].unique().to_list()
            if (norm := normalize_login_value(v)) is not None
        }
        pre_repo = compute_overlap_metrics(train_actors, repo_actors)
        shared_events = sub.filter(pl.col("_norm_actor").is_in(shared_actors)).height
        remaining = sub.filter(~pl.col("_norm_actor").is_in(shared_actors))
        remaining_test_events = remaining.filter(
            pl.col("split_role").cast(pl.String) == SplitRole.EXTERNAL_OOS_TEST.value
        ).height
        post_repo_actors = {
            norm
            for v in remaining["_norm_actor"].unique().to_list()
            if (norm := normalize_login_value(v)) is not None
        }
        kept_repo = (not drop_zero_test_repos) or (remaining_test_events > 0)
        post_repo = compute_overlap_metrics(train_actors, post_repo_actors if kept_repo else set())
        repo_rows.append(
            {
                "org_name": org_name,
                "repo_name": repo_name,
                "pre_oos_contributors": pre_repo.oos_contributors,
                "pre_shared_contributors": pre_repo.shared_contributors,
                "pre_jaccard": pre_repo.jaccard_similarity,
                "pre_containment_oos": pre_repo.containment_oos,
                "pre_events": sub.height,
                "shared_actor_events": shared_events,
                "shared_event_share": (shared_events / sub.height) if sub.height > 0 else 0.0,
                "post_events": remaining.height if kept_repo else 0,
                "post_test_events": remaining_test_events if kept_repo else 0,
                "post_oos_contributors": post_repo.oos_contributors,
                "post_shared_contributors": post_repo.shared_contributors,
                "post_jaccard": post_repo.jaccard_similarity,
                "post_containment_oos": post_repo.containment_oos,
                "kept_in_oos_panel": kept_repo,
            }
        )

    repo_audit_df = pl.DataFrame(repo_rows).sort(["org_name", "repo_name"]) if repo_rows else pl.DataFrame()
    kept_repos = (
        repo_audit_df.filter(pl.col("kept_in_oos_panel"))["repo_name"].to_list()
        if repo_audit_df.height > 0
        else []
    )
    filtered_oos = oos_norm.filter(
        ~pl.col("_norm_actor").is_in(shared_actors) & pl.col("repo_name").is_in(kept_repos)
    ).drop("_norm_actor")

    org_rows: list[dict[str, Any]] = []
    for org_name in sorted({str(r["org_name"]) for r in repo_rows}):
        sub_pre = oos_norm.filter(pl.col("org_name") == org_name)
        org_pre_actors = {
            norm
            for v in sub_pre["_norm_actor"].unique().to_list()
            if (norm := normalize_login_value(v)) is not None
        }
        pre_org = compute_overlap_metrics(train_actors, org_pre_actors)
        sub_post = filtered_oos.filter(pl.col("org_name") == org_name)
        org_post_actors = {
            norm
            for v in sub_post[login_col].cast(pl.String).unique().to_list()
            if (norm := normalize_login_value(v)) is not None
        }
        post_org = compute_overlap_metrics(train_actors, org_post_actors)
        org_rows.append(
            {
                "org_name": org_name,
                "pre_oos_contributors": pre_org.oos_contributors,
                "pre_shared_contributors": pre_org.shared_contributors,
                "pre_jaccard": pre_org.jaccard_similarity,
                "pre_containment_oos": pre_org.containment_oos,
                "post_oos_contributors": post_org.oos_contributors,
                "post_shared_contributors": post_org.shared_contributors,
                "post_jaccard": post_org.jaccard_similarity,
                "post_containment_oos": post_org.containment_oos,
                "pre_events": sub_pre.height,
                "post_events": sub_post.height,
            }
        )
    org_audit_df = pl.DataFrame(org_rows).sort("org_name") if org_rows else pl.DataFrame()

    post_oos_actors = _extract_normalized_logins(filtered_oos, login_col)
    post_metrics = compute_overlap_metrics(train_actors, post_oos_actors)
    if post_metrics.containment_oos != 0.0 or post_metrics.jaccard_similarity != 0.0:
        raise AssertionError(
            f"Contributor leakage persists after overlap filter: J={post_metrics.jaccard_similarity}, C={post_metrics.containment_oos}"
        )

    summary = {
        "pre_filter": pre_metrics.model_dump(),
        "post_filter": post_metrics.model_dump(),
        "pre_oos_events": oos_df.height,
        "post_oos_events": filtered_oos.height,
        "dropped_shared_actor_events": oos_df.height - filtered_oos.height,
        "pre_oos_repos": oos_df["repo_name"].n_unique() if oos_df.height > 0 else 0,
        "post_oos_repos": filtered_oos["repo_name"].n_unique() if filtered_oos.height > 0 else 0,
        "excluded_zero_test_repos": sorted(
            {r["repo_name"] for r in repo_rows if not r["kept_in_oos_panel"]}
        ),
    }
    return filtered_oos, summary, repo_audit_df, org_audit_df


def compute_trimmed_span_bounds(
    span_start: date,
    span_end: date,
    *,
    is_lookback: bool = False,
    align_end: bool = False,
) -> tuple[date, date, int, int, int]:
    total_days = (span_end - span_start).days + 1
    if is_lookback:
        return span_start, span_end, total_days // DAYS_PER_WEEK, 0, 1
    complete_weeks = total_days // DAYS_PER_WEEK
    remainder_days = total_days % DAYS_PER_WEEK
    if complete_weeks < 2:
        return span_start, span_end, complete_weeks, 0, complete_weeks // 2
    aligned_start = span_start + timedelta(days=remainder_days) if align_end and remainder_days > 0 else span_start
    dropped_odd_weeks = 1 if (complete_weeks % 2 == 1) else 0
    kept_weeks = complete_weeks - dropped_odd_weeks
    kept_end = aligned_start + timedelta(days=kept_weeks * DAYS_PER_WEEK - 1)
    return aligned_start, kept_end, kept_weeks, dropped_odd_weeks, kept_weeks // 2


def trim_odd_weeks_and_assign_biweeks(
    frame: pl.DataFrame | pl.LazyFrame,
    *,
    date_col: str = "date",
    split_col: str = "split_role",
    span_overrides: dict[tuple[str, str], tuple[date, date]] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    df = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
    if df.is_empty():
        empty_out = df.with_columns(
            pl.lit(None, dtype=pl.Date).alias("week_start_date"),
            pl.lit(None, dtype=pl.Int64).alias("week_index"),
            pl.lit(None, dtype=pl.Int64).alias("bi_week_index"),
            pl.lit(None, dtype=pl.String).alias("bi_week_id"),
        )
        return empty_out, {
            "total_series": 0,
            "odd_week_trimmed_series": 0,
            "dropped_rows": 0,
            "kept_rows": 0,
        }

    group_cols = ["org_name", "repo_name", split_col] if split_col in df.columns else ["org_name", "repo_name"]
    bounds_df = df.group_by(group_cols).agg(
        pl.col(date_col).min().alias("_min_date"),
        pl.col(date_col).max().alias("_max_date"),
    )

    series_meta: list[dict[str, Any]] = []
    odd_trimmed_count = 0
    for row in bounds_df.sort(group_cols).to_dicts():
        org_name = str(row["org_name"])
        repo_name = str(row["repo_name"])
        split_val = str(row[split_col]) if split_col in row else "core_train_val"
        min_d: date = row["_min_date"]
        max_d: date = row["_max_date"]
        if span_overrides is not None and (repo_name, split_val) in span_overrides:
            min_d, max_d = span_overrides[(repo_name, split_val)]
        is_lookback = split_val == SplitRole.EXTERNAL_OOS_LOOKBACK.value
        align_end = split_val == SplitRole.CORE_TRAIN_VAL.value
        kept_start, kept_end, kept_weeks, dropped_odd, kept_biweeks = compute_trimmed_span_bounds(
            min_d,
            max_d,
            is_lookback=is_lookback,
            align_end=align_end,
        )
        odd_trimmed_count += dropped_odd
        series_meta.append(
            {
                "org_name": org_name,
                "repo_name": repo_name,
                **({split_col: split_val} if split_col in df.columns else {}),
                "_kept_start": kept_start,
                "_kept_end": kept_end,
                "_kept_weeks": kept_weeks,
                "_kept_biweeks": kept_biweeks,
                "_is_lookback": is_lookback,
            }
        )

    meta_df = pl.DataFrame(series_meta)
    joined = df.join(meta_df, on=group_cols, how="inner")
    trimmed = joined.filter(
        (pl.col(date_col) >= pl.col("_kept_start")) & (pl.col(date_col) <= pl.col("_kept_end"))
    )

    day_offset = (pl.col(date_col) - pl.col("_kept_start")).dt.total_days()
    week_idx_expr = (day_offset // DAYS_PER_WEEK).cast(pl.Int64).alias("week_index")
    bi_week_idx_expr = (
        pl.when(pl.col("_is_lookback"))
        .then(pl.lit(-1, dtype=pl.Int64))
        .otherwise((day_offset // DAYS_PER_BI_WEEK).cast(pl.Int64))
        .alias("bi_week_index")
    )
    bi_week_anchor_expr = (
        pl.when(pl.col("_is_lookback"))
        .then(pl.col("_kept_start"))
        .otherwise(
            pl.col("_kept_start")
            + pl.duration(days=(day_offset // DAYS_PER_BI_WEEK) * DAYS_PER_BI_WEEK)
        )
    )
    split_prefix = pl.col(split_col).cast(pl.String) if split_col in trimmed.columns else pl.lit("series")
    bi_week_id_expr = (
        split_prefix + pl.lit(":") + bi_week_anchor_expr.dt.strftime("%Y-%m-%d")
    ).alias("bi_week_id")

    result = (
        trimmed.with_columns(
            pl.col(date_col).dt.truncate("1w").cast(pl.Date).alias("week_start_date"),
            week_idx_expr,
            bi_week_idx_expr,
            bi_week_id_expr,
        )
        .drop(["_kept_start", "_kept_end", "_kept_weeks", "_kept_biweeks", "_is_lookback"])
    )
    bad_mondays = result.filter(pl.col("week_start_date").dt.weekday() != 1).height
    if bad_mondays > 0:
        raise AssertionError(f"Non-Monday week_start_date detected on {bad_mondays} rows")

    sort_cols = ["org_name", "repo_name", date_col]
    for extra in ("created_at", "event_type", "comment_id"):
        if extra in result.columns:
            sort_cols.append(extra)
    result = result.sort(sort_cols)

    stats = {
        "total_series": len(series_meta),
        "odd_week_trimmed_series": odd_trimmed_count,
        "dropped_rows": df.height - result.height,
        "kept_rows": result.height,
        "per_split": (
            result.group_by(split_col)
            .agg(
                pl.col("repo_name").n_unique().cast(pl.Int64).alias("repos"),
                pl.col("bi_week_id").n_unique().cast(pl.Int64).alias("bi_weeks"),
                pl.len().cast(pl.Int64).alias("rows"),
            )
            .sort(split_col)
            .to_dicts()
            if split_col in result.columns
            else []
        ),
    }
    return result, stats
