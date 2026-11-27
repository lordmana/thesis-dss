from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import polars as pl

from software_team_performance.extraction.consolidation import assert_exact_polars_schema
from software_team_performance.preparation.config import (
    DAYS_PER_BI_WEEK,
    DAYS_PER_WEEK,
    SplitRole,
    Step2Config,
)
from software_team_performance.preparation.partitioning import compute_trimmed_span_bounds
from software_team_performance.preparation.schemas import (
    STEP2_DAILY_FLOAT_METRICS,
    STEP2_DAILY_METRIC_COLUMNS,
    STEP2_DAILY_PANEL_FULL_SCHEMA,
)


def compute_repo_split_spans(
    events_df: pl.DataFrame | pl.LazyFrame,
    config: Step2Config = Step2Config(),
) -> pl.DataFrame:
    lf = events_df.lazy() if isinstance(events_df, pl.DataFrame) else events_df
    first_dates = (
        lf.group_by(["org_name", "repo_name", "partition_role"])
        .agg(pl.col("date").min().alias("first_active_date"))
        .collect()
    )
    active_splits = (
        lf.select(["repo_name", "split_role"])
        .unique()
        .collect()
        .to_dicts()
    )
    active_pair_set = {(str(r["repo_name"]), str(r["split_role"])) for r in active_splits}

    train_start = config.extraction_start_utc.date()
    train_end = config.pre_cutoff_end_utc.date() - timedelta(days=1)
    test_start = config.pre_cutoff_end_utc.date()
    test_end = config.extraction_end_utc.date() - timedelta(days=1)
    lookback_start = config.external_oos_lookback_start_utc.date()
    lookback_end = config.pre_cutoff_end_utc.date() - timedelta(days=1)

    rows: list[dict[str, Any]] = []
    for item in first_dates.sort(["org_name", "repo_name"]).to_dicts():
        org_name = str(item["org_name"])
        repo_name = str(item["repo_name"])
        part_role = str(item["partition_role"])
        first_active: date = item["first_active_date"]

        if part_role == "core":
            if (repo_name, SplitRole.CORE_TRAIN_VAL.value) in active_pair_set:
                raw_start = max(train_start, first_active)
                kept_start, kept_end, kept_weeks, dropped_odd, kept_biweeks = compute_trimmed_span_bounds(
                    raw_start,
                    train_end,
                    is_lookback=False,
                    align_end=True,
                )
                rows.append(
                    {
                        "org_name": org_name,
                        "repo_name": repo_name,
                        "partition_role": part_role,
                        "split_role": SplitRole.CORE_TRAIN_VAL.value,
                        "span_start": kept_start,
                        "span_end": kept_end,
                        "kept_weeks": kept_weeks,
                        "dropped_odd_weeks": dropped_odd,
                        "kept_biweeks": kept_biweeks,
                    }
                )
            if (repo_name, SplitRole.CORE_INTERNAL_TEST.value) in active_pair_set:
                raw_start = max(test_start, first_active)
                kept_start, kept_end, kept_weeks, dropped_odd, kept_biweeks = compute_trimmed_span_bounds(
                    raw_start,
                    test_end,
                    is_lookback=False,
                    align_end=False,
                )
                rows.append(
                    {
                        "org_name": org_name,
                        "repo_name": repo_name,
                        "partition_role": part_role,
                        "split_role": SplitRole.CORE_INTERNAL_TEST.value,
                        "span_start": kept_start,
                        "span_end": kept_end,
                        "kept_weeks": kept_weeks,
                        "dropped_odd_weeks": dropped_odd,
                        "kept_biweeks": kept_biweeks,
                    }
                )
        else:
            if (repo_name, SplitRole.EXTERNAL_OOS_LOOKBACK.value) in active_pair_set or (
                repo_name,
                SplitRole.EXTERNAL_OOS_TEST.value,
            ) in active_pair_set:
                kept_start, kept_end, kept_weeks, dropped_odd, kept_biweeks = compute_trimmed_span_bounds(
                    lookback_start,
                    lookback_end,
                    is_lookback=True,
                    align_end=False,
                )
                rows.append(
                    {
                        "org_name": org_name,
                        "repo_name": repo_name,
                        "partition_role": part_role,
                        "split_role": SplitRole.EXTERNAL_OOS_LOOKBACK.value,
                        "span_start": kept_start,
                        "span_end": kept_end,
                        "kept_weeks": kept_weeks,
                        "dropped_odd_weeks": dropped_odd,
                        "kept_biweeks": kept_biweeks,
                    }
                )
            if (repo_name, SplitRole.EXTERNAL_OOS_TEST.value) in active_pair_set:
                kept_start, kept_end, kept_weeks, dropped_odd, kept_biweeks = compute_trimmed_span_bounds(
                    test_start,
                    test_end,
                    is_lookback=False,
                    align_end=False,
                )
                rows.append(
                    {
                        "org_name": org_name,
                        "repo_name": repo_name,
                        "partition_role": part_role,
                        "split_role": SplitRole.EXTERNAL_OOS_TEST.value,
                        "span_start": kept_start,
                        "span_end": kept_end,
                        "kept_weeks": kept_weeks,
                        "dropped_odd_weeks": dropped_odd,
                        "kept_biweeks": kept_biweeks,
                    }
                )
    return pl.DataFrame(rows).sort(["org_name", "repo_name", "span_start"])


def build_daily_calendar_spine(spans_df: pl.DataFrame) -> pl.DataFrame:
    if spans_df.is_empty():
        return pl.DataFrame(
            schema={
                "org_name": pl.String,
                "repo_name": pl.String,
                "date": pl.Date,
                "partition_role": pl.String,
                "split_role": pl.String,
                "week_start_date": pl.Date,
                "week_index": pl.Int64,
                "bi_week_index": pl.Int64,
                "bi_week_id": pl.String,
            }
        )

    is_lookback = pl.col("split_role") == SplitRole.EXTERNAL_OOS_LOOKBACK.value
    expanded = spans_df.with_columns(
        pl.date_ranges(pl.col("span_start"), pl.col("span_end"), interval="1d").alias("date")
    ).explode("date")

    day_offset = (pl.col("date") - pl.col("span_start")).dt.total_days()
    bi_week_anchor = (
        pl.when(is_lookback)
        .then(pl.col("span_start"))
        .otherwise(
            pl.col("span_start")
            + pl.duration(days=(day_offset // DAYS_PER_BI_WEEK) * DAYS_PER_BI_WEEK)
        )
    )
    spine = expanded.select(
        pl.col("org_name").cast(pl.String),
        pl.col("repo_name").cast(pl.String),
        pl.col("date").cast(pl.Date),
        pl.col("partition_role").cast(pl.String),
        pl.col("split_role").cast(pl.String),
        pl.col("date").dt.truncate("1w").cast(pl.Date).alias("week_start_date"),
        (day_offset // DAYS_PER_WEEK).cast(pl.Int64).alias("week_index"),
        pl.when(is_lookback)
        .then(pl.lit(-1, dtype=pl.Int64))
        .otherwise((day_offset // DAYS_PER_BI_WEEK).cast(pl.Int64))
        .alias("bi_week_index"),
        (pl.col("split_role").cast(pl.String) + pl.lit(":") + bi_week_anchor.dt.strftime("%Y-%m-%d")).alias(
            "bi_week_id"
        ),
    ).sort(["org_name", "repo_name", "date"])
    return spine


def aggregate_point_in_time_daily_events(
    events_frame: pl.DataFrame | pl.LazyFrame,
) -> pl.DataFrame:
    lf = events_frame.lazy() if isinstance(events_frame, pl.DataFrame) else events_frame
    ev = pl.col("event_type").cast(pl.String)
    act = pl.col("action").cast(pl.String)
    rev_state = pl.col("review_state").cast(pl.String)
    is_pr = ev == "PullRequestEvent"
    is_issue = ev == "IssuesEvent"
    is_review = ev == "PullRequestReviewEvent"
    is_push = ev == "PushEvent"
    is_member = ev == "MemberEvent"

    epoch_utc = datetime(1970, 1, 2, 0, 0, 0)
    merged_pit_ok = pl.col("merged_at").is_null() | (pl.col("merged_at").dt.date() <= pl.col("date"))
    merged_at_valid_pit = (
        pl.col("merged_at").is_not_null()
        & (pl.col("merged_at").dt.replace_time_zone(None) >= pl.lit(epoch_utc))
        & (pl.col("merged_at").dt.date() <= pl.col("date"))
    )
    closed_pit_ok = pl.col("closed_at").is_null() | (pl.col("closed_at").dt.date() <= pl.col("date"))
    is_pr_closed_pit = is_pr & (act == "closed") & closed_pit_ok
    is_pr_merged_pit = (
        is_pr_closed_pit
        & (pl.col("merged").fill_null(False) | merged_at_valid_pit)
        & merged_pit_ok
    )
    is_issue_closed_pit = is_issue & (act == "closed") & closed_pit_ok

    agg_df = (
        lf.group_by(["org_name", "repo_name", "split_role", "date"])
        .agg(
            pl.len().cast(pl.Int64).alias("total_events_cnt"),
            is_push.sum().cast(pl.Int64).alias("push_events_cnt"),
            is_pr.sum().cast(pl.Int64).alias("pr_events_cnt"),
            (is_pr & (act == "opened")).sum().cast(pl.Int64).alias("pr_opened_cnt"),
            is_pr_closed_pit.sum().cast(pl.Int64).alias("pr_closed_cnt"),
            is_pr_merged_pit.sum().cast(pl.Int64).alias("pr_merged_cnt"),
            (is_pr & (act == "reopened")).sum().cast(pl.Int64).alias("pr_reopened_cnt"),
            (is_pr & (act == "labeled")).sum().cast(pl.Int64).alias("pr_labeled_cnt"),
            is_review.sum().cast(pl.Int64).alias("pr_review_events_cnt"),
            (is_review & (rev_state == "approved")).sum().cast(pl.Int64).alias("pr_review_approved_cnt"),
            (is_review & (rev_state == "changes_requested"))
            .sum()
            .cast(pl.Int64)
            .alias("pr_review_changes_requested_cnt"),
            (is_review & (rev_state == "commented")).sum().cast(pl.Int64).alias("pr_review_commented_cnt"),
            (ev == "PullRequestReviewCommentEvent").sum().cast(pl.Int64).alias("pr_review_comment_events_cnt"),
            is_issue.sum().cast(pl.Int64).alias("issues_events_cnt"),
            (is_issue & (act == "opened")).sum().cast(pl.Int64).alias("issue_opened_cnt"),
            is_issue_closed_pit.sum().cast(pl.Int64).alias("issue_closed_cnt"),
            (is_issue & (act == "reopened")).sum().cast(pl.Int64).alias("issue_reopened_cnt"),
            (is_issue & (act == "labeled")).sum().cast(pl.Int64).alias("issue_labeled_cnt"),
            (ev == "IssueCommentEvent").sum().cast(pl.Int64).alias("issue_comment_events_cnt"),
            (ev == "CommitCommentEvent").sum().cast(pl.Int64).alias("commit_comment_events_cnt"),
            (ev == "CreateEvent").sum().cast(pl.Int64).alias("create_events_cnt"),
            (ev == "DeleteEvent").sum().cast(pl.Int64).alias("delete_events_cnt"),
            (ev == "ReleaseEvent").sum().cast(pl.Int64).alias("release_events_cnt"),
            is_member.sum().cast(pl.Int64).alias("member_events_cnt"),
            pl.col("actor_login").drop_nulls().n_unique().cast(pl.Int64).alias("unique_actors_cnt"),
            pl.col("creator_user_login")
            .filter(is_pr)
            .drop_nulls()
            .n_unique()
            .cast(pl.Int64)
            .alias("unique_pr_creators_cnt"),
            pl.col("merged_by")
            .filter(is_pr_merged_pit)
            .drop_nulls()
            .n_unique()
            .cast(pl.Int64)
            .alias("unique_mergers_cnt"),
            pl.col("assignee").drop_nulls().n_unique().cast(pl.Int64).alias("unique_assignees_cnt"),
            pl.col("member_login")
            .filter(is_member)
            .drop_nulls()
            .n_unique()
            .cast(pl.Int64)
            .alias("unique_members_added_cnt"),
            pl.col("commits").filter(is_pr).fill_null(0).sum().cast(pl.Int64).alias("commits_sum"),
            pl.col("additions").filter(is_pr).fill_null(0).sum().cast(pl.Int64).alias("additions_sum"),
            pl.col("deletions").filter(is_pr).fill_null(0).sum().cast(pl.Int64).alias("deletions_sum"),
            pl.col("changed_files").filter(is_pr).fill_null(0).sum().cast(pl.Int64).alias("changed_files_sum"),
            pl.col("review_comments").filter(is_pr).fill_null(0).sum().cast(pl.Int64).alias("pr_review_comments_sum"),
            pl.col("comments").filter(is_pr | is_issue).fill_null(0).sum().cast(pl.Int64).alias("pr_issue_comments_sum"),
            pl.col("push_size").filter(is_push).fill_null(0).sum().cast(pl.Int64).alias("push_size_sum"),
            pl.col("push_distinct_size").filter(is_push).fill_null(0).sum().cast(pl.Int64).alias("push_distinct_size_sum"),
            pl.col("locked").fill_null(False).sum().cast(pl.Int64).alias("locked_events_cnt"),
            pl.col("maintainer_can_modify")
            .filter(is_pr)
            .fill_null(False)
            .sum()
            .cast(pl.Int64)
            .alias("maintainer_can_modify_cnt"),
            pl.col("title").is_not_null().sum().cast(pl.Int64).alias("title_present_cnt"),
            pl.col("body").is_not_null().sum().cast(pl.Int64).alias("body_present_cnt"),
            pl.col("labels").is_not_null().sum().cast(pl.Int64).alias("labels_present_cnt"),
            pl.col("assignees").is_not_null().sum().cast(pl.Int64).alias("assignees_present_cnt"),
            pl.col("requested_reviewers")
            .is_not_null()
            .sum()
            .cast(pl.Int64)
            .alias("requested_reviewers_present_cnt"),
            pl.col("requested_teams").is_not_null().sum().cast(pl.Int64).alias("requested_teams_present_cnt"),
            pl.col("body").str.len_chars().mean().cast(pl.Float64).alias("avg_body_len"),
            pl.col("additions").filter(is_pr).mean().cast(pl.Float64).alias("avg_additions_per_pr"),
            pl.col("changed_files").filter(is_pr).mean().cast(pl.Float64).alias("avg_changed_files_per_pr"),
        )
        .collect()
    )
    return agg_df


def build_point_in_time_daily_panel(
    events_frame: pl.DataFrame | pl.LazyFrame,
    config: Step2Config = Step2Config(),
    *,
    spans_df: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    resolved_spans = spans_df if spans_df is not None else compute_repo_split_spans(events_frame, config)
    spine_df = build_daily_calendar_spine(resolved_spans)
    daily_agg = aggregate_point_in_time_daily_events(events_frame)

    if spine_df.is_empty():
        return pl.DataFrame(schema=STEP2_DAILY_PANEL_FULL_SCHEMA), resolved_spans

    joined = spine_df.join(
        daily_agg,
        on=["org_name", "repo_name", "split_role", "date"],
        how="left",
    )
    fill_exprs: list[pl.Expr] = [
        (
            pl.col(col).cast(pl.Float64)
            if col in STEP2_DAILY_FLOAT_METRICS
            else pl.col(col).fill_null(0).cast(pl.Int64)
        ).alias(col)
        for col in STEP2_DAILY_METRIC_COLUMNS
    ]
    panel = (
        joined.with_columns(fill_exprs)
        .select(list(STEP2_DAILY_PANEL_FULL_SCHEMA.keys()))
        .sort(["org_name", "repo_name", "date"])
    )
    assert_exact_polars_schema(panel.schema, STEP2_DAILY_PANEL_FULL_SCHEMA, context="step2_daily_panel_full")
    return panel, resolved_spans
