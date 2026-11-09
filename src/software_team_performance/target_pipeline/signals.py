"""Step 2a: Atomic signal extraction, deduplication, and weekly aggregation."""

from __future__ import annotations

import polars as pl

from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    CLEANED_EVENTS_SCHEMA,
    SIGNAL_EVENTS_SCHEMA,
    assert_exact_schema,
    validate_columns,
)

REVIEW_SIGNALS: frozenset[str] = frozenset({
    "review_events",
    "review_changes_requested",
    "review_comments_valid",
})


def extract_signal_events(
    df_cleaned: pl.DataFrame | pl.LazyFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, dict]:
    """Extract, deduplicate, attribute, and classify all 9 atomic signals.

    Adheres strictly to REQ-SIG-01, REQ-SIG-02, and REQ-SIG-03:
    - Attribution window filtering against [cfg.window_start, cfg.window_end].
    - pr_merged attributes to merged_week_start_date (missing merged_at excluded).
    - Entity deduplication for opened PRs, opened issues, merged PRs, and review comments.
    - Stream deduplication using event_id (exact mode) or composite keys (approximate mode).
    - Bot level binding according to signal semantics.
    - Conforms to SIGNAL_EVENTS_SCHEMA.
    """
    validate_columns(df_cleaned, CLEANED_EVENTS_SCHEMA, context="extract_signal_events")

    if isinstance(df_cleaned, pl.LazyFrame):
        df_events = df_cleaned.collect()
    else:
        df_events = df_cleaned

    # Determine deduplication mode
    has_event_id = (
        df_events.filter(
            pl.col("event_id").is_not_null() & (pl.col("event_id") != "")
        ).height
        > 0
    )
    dedup_mode = "exact" if has_event_id else "approximate"

    # 1. pr_opened: PullRequestEvent, action == "opened", number > 0
    pr_opened_raw = df_events.filter(
        (pl.col("event_type") == "PullRequestEvent")
        & (pl.col("action") == "opened")
        & (pl.col("number") > 0)
        & (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )
    pr_opened_dedup = pr_opened_raw.sort("created_at").unique(
        subset=["repo_key", "number"], keep="first"
    )
    df_pr_opened = pr_opened_dedup.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("pr_opened").cast(pl.String).alias("signal"),
        pl.when(
            pl.col("creator_bot_level").is_not_null()
            & (pl.col("creator_bot_level") != "missing")
        )
        .then(pl.col("creator_bot_level"))
        .otherwise(pl.col("actor_bot_level"))
        .cast(pl.String)
        .alias("bot_level"),
    )

    # 2. issue_opened: IssuesEvent, action == "opened", number > 0
    issue_opened_raw = df_events.filter(
        (pl.col("event_type") == "IssuesEvent")
        & (pl.col("action") == "opened")
        & (pl.col("number") > 0)
        & (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )
    issue_opened_dedup = issue_opened_raw.sort("created_at").unique(
        subset=["repo_key", "number"], keep="first"
    )
    df_issue_opened = issue_opened_dedup.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("issue_opened").cast(pl.String).alias("signal"),
        pl.when(
            pl.col("creator_bot_level").is_not_null()
            & (pl.col("creator_bot_level") != "missing")
        )
        .then(pl.col("creator_bot_level"))
        .otherwise(pl.col("actor_bot_level"))
        .cast(pl.String)
        .alias("bot_level"),
    )

    # 3. pr_merged: PullRequestEvent, action == "closed", merged == 1, number > 0
    pr_merged_base = df_events.filter(
        (pl.col("event_type") == "PullRequestEvent")
        & (pl.col("action") == "closed")
        & (pl.col("merged") == 1)
        & (pl.col("number") > 0)
    )
    merged_missing_merged_at_count = pr_merged_base.filter(
        pl.col("merged_week_start_date").is_null()
    ).height

    pr_merged_in_window = pr_merged_base.filter(
        pl.col("merged_week_start_date").is_not_null()
        & (pl.col("merged_week_start_date") >= cfg.window_start)
        & (pl.col("merged_week_start_date") <= cfg.window_end)
    )
    raw_valid_merge_events = pr_merged_in_window.height
    merged_week_differs_from_event_week_count = pr_merged_in_window.filter(
        pl.col("merged_week_start_date") != pl.col("week_start_date")
    ).height

    # Conflict check: (repo_key, number) groups with > 1 distinct merged_at
    pr_merged_conflict_count = (
        pr_merged_in_window.group_by(["repo_key", "number"])
        .agg(pl.col("merged_at").n_unique().alias("n_distinct_merged_at"))
        .filter(pl.col("n_distinct_merged_at") > 1)
        .height
    )

    pr_merged_dedup = pr_merged_in_window.sort("merged_at").unique(
        subset=["repo_key", "number"], keep="first"
    )
    unique_merged_prs = pr_merged_dedup.height
    pr_merge_dedup_inflation_pct = float(
        (raw_valid_merge_events - unique_merged_prs)
        / max(unique_merged_prs, 1)
        * 100.0
    )

    df_pr_merged = pr_merged_dedup.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("merged_week_start_date").cast(pl.Date).alias("week_start_date"),
        pl.lit("pr_merged").cast(pl.String).alias("signal"),
        pl.col("actor_bot_level").cast(pl.String).alias("bot_level"),
    )

    # 4. review_comments_valid: PullRequestReviewCommentEvent, action == "created", comment_id > 0
    review_comments_base = df_events.filter(
        (pl.col("event_type") == "PullRequestReviewCommentEvent")
        & (pl.col("action") == "created")
        & (pl.col("comment_id") > 0)
        & (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )
    review_comments_dedup = review_comments_base.sort("created_at").unique(
        subset=["repo_key", "comment_id"], keep="first"
    )
    review_comment_total_created = review_comments_dedup.height

    review_comments_valid = review_comments_dedup.filter(
        pl.col("is_valid_comment") == True  # noqa: E712
    )
    review_comment_valid_count = review_comments_valid.height
    review_comment_invalid_pct = float(
        (review_comment_total_created - review_comment_valid_count)
        / max(review_comment_total_created, 1)
        * 100.0
    )

    df_review_comments_valid = review_comments_valid.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("review_comments_valid").cast(pl.String).alias("signal"),
        pl.col("actor_bot_level").cast(pl.String).alias("bot_level"),
    )

    # Stream signals deduplication helper
    def dedup_stream(
        df_stream: pl.DataFrame,
        approx_subset: list[str],
    ) -> pl.DataFrame:
        if dedup_mode == "exact":
            return df_stream.sort("created_at").unique(
                subset=["event_id"], keep="first"
            )
        return df_stream.sort("created_at").unique(
            subset=approx_subset, keep="first"
        )

    # 5. pr_closed: PullRequestEvent, action == "closed", number > 0
    pr_closed_raw = df_events.filter(
        (pl.col("event_type") == "PullRequestEvent")
        & (pl.col("action") == "closed")
        & (pl.col("number") > 0)
        & (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )
    pr_closed_dedup = dedup_stream(
        pr_closed_raw, ["repo_key", "number", "created_at", "actor_login"]
    )
    df_pr_closed = pr_closed_dedup.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("pr_closed").cast(pl.String).alias("signal"),
        pl.col("actor_bot_level").cast(pl.String).alias("bot_level"),
    )

    # 6. issue_closed: IssuesEvent, action == "closed", number > 0
    issue_closed_raw = df_events.filter(
        (pl.col("event_type") == "IssuesEvent")
        & (pl.col("action") == "closed")
        & (pl.col("number") > 0)
        & (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )
    issue_closed_dedup = dedup_stream(
        issue_closed_raw, ["repo_key", "number", "created_at", "actor_login"]
    )
    df_issue_closed = issue_closed_dedup.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("issue_closed").cast(pl.String).alias("signal"),
        pl.col("actor_bot_level").cast(pl.String).alias("bot_level"),
    )

    # 7. issue_reopened: IssuesEvent, action == "reopened", number > 0
    issue_reopened_raw = df_events.filter(
        (pl.col("event_type") == "IssuesEvent")
        & (pl.col("action") == "reopened")
        & (pl.col("number") > 0)
        & (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )
    issue_reopened_dedup = dedup_stream(
        issue_reopened_raw, ["repo_key", "number", "created_at", "actor_login"]
    )
    df_issue_reopened = issue_reopened_dedup.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("issue_reopened").cast(pl.String).alias("signal"),
        pl.col("actor_bot_level").cast(pl.String).alias("bot_level"),
    )

    # 8. review_events: PullRequestReviewEvent, action == "created", number > 0
    review_events_raw = df_events.filter(
        (pl.col("event_type") == "PullRequestReviewEvent")
        & (pl.col("action") == "created")
        & (pl.col("number") > 0)
        & (pl.col("week_start_date") >= cfg.window_start)
        & (pl.col("week_start_date") <= cfg.window_end)
    )
    review_events_dedup = dedup_stream(
        review_events_raw, ["repo_key", "number", "actor_login", "created_at"]
    )
    df_review_events = review_events_dedup.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("review_events").cast(pl.String).alias("signal"),
        pl.col("actor_bot_level").cast(pl.String).alias("bot_level"),
    )

    # 9. review_changes_requested: filtered from deduplicated review_events
    review_changes_requested_raw = review_events_dedup.filter(
        pl.col("review_state") == "changes_requested"
    )
    df_review_changes_requested = review_changes_requested_raw.select(
        pl.col("repo_key").cast(pl.String),
        pl.col("week_start_date").cast(pl.Date),
        pl.lit("review_changes_requested").cast(pl.String).alias("signal"),
        pl.col("actor_bot_level").cast(pl.String).alias("bot_level"),
    )

    # Combine all 9 signals
    signal_tables = [
        df_pr_opened,
        df_pr_closed,
        df_pr_merged,
        df_issue_opened,
        df_issue_closed,
        df_issue_reopened,
        df_review_events,
        df_review_changes_requested,
        df_review_comments_valid,
    ]
    df_signal_events = pl.concat(signal_tables, how="vertical").sort(
        ["repo_key", "week_start_date", "signal", "bot_level"]
    )

    assert_exact_schema(
        df_signal_events, SIGNAL_EVENTS_SCHEMA, context="extract_signal_events"
    )

    diagnostics = {
        "dedup_mode": dedup_mode,
        "merged_missing_merged_at_count": merged_missing_merged_at_count,
        "merged_week_differs_from_event_week_count": merged_week_differs_from_event_week_count,
        "pr_merged_conflict_count": pr_merged_conflict_count,
        "raw_valid_merge_events": raw_valid_merge_events,
        "unique_merged_prs": unique_merged_prs,
        "pr_merge_dedup_inflation_pct": pr_merge_dedup_inflation_pct,
        "review_comment_total_created": review_comment_total_created,
        "review_comment_valid_count": review_comment_valid_count,
        "review_comment_invalid_pct": review_comment_invalid_pct,
        "total_signal_events": df_signal_events.height,
    }

    return df_signal_events, diagnostics


def count_weekly_signals(
    df_signal_events: pl.DataFrame,
    include_bots_in_reviews: bool = False,
) -> pl.DataFrame:
    """Aggregate atomic signals into weekly counts per repo_key and week_start_date.

    Adheres strictly to REQ-SIG-04:
    - PR and Issue signals include all bot levels regardless of flag.
    - Review signals include only bot_level == "none" when include_bots_in_reviews=False.
    - Review signals include all bot levels when include_bots_in_reviews=True.
    - Resulting columns: repo_key, week_start_date, and all 9 ATOMIC_SIGNALS (Int64).
    """
    validate_columns(
        df_signal_events, SIGNAL_EVENTS_SCHEMA, context="count_weekly_signals"
    )

    if not include_bots_in_reviews:
        filtered = df_signal_events.filter(
            (~pl.col("signal").is_in(REVIEW_SIGNALS))
            | (pl.col("bot_level") == "none")
        )
    else:
        filtered = df_signal_events

    if filtered.height == 0:
        schema: dict[str, pl.DataType] = {
            "repo_key": pl.String,
            "week_start_date": pl.Date,
            **{sig: pl.Int64 for sig in ATOMIC_SIGNALS},
        }
        return pl.DataFrame(schema=schema)

    agg_exprs = [
        (pl.col("signal") == sig).sum().cast(pl.Int64).alias(sig)
        for sig in ATOMIC_SIGNALS
    ]

    weekly_counts = (
        filtered.group_by(["repo_key", "week_start_date"])
        .agg(agg_exprs)
        .sort(["repo_key", "week_start_date"])
    )

    return weekly_counts
