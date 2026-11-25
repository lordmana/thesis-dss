"""Feature extraction expressions, cleaning, and aggregation from raw GitHub events."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Final, Sequence

import polars as pl

from software_team_performance.feature_pipeline.contracts import (
    EVENT_TYPE_ACTION_SPECS,
    FeatureTier,
)
from software_team_performance.target_pipeline.config import (
    BOT_CONFIRMED_LOGINS,
    BOT_SUSPECTED_REGEX,
    SENTINEL_TIMESTAMPS,
    TIMESTAMP_FORMAT,
)

RAW_CORE_COLUMN_DTYPES: dict[str, pl.DataType] = {
    "repo_name": pl.String,
    "event_type": pl.String,
    "actor_login": pl.String,
    "created_at": pl.String,
    "date": pl.String,
    "action": pl.String,
    "number": pl.Int64,
    "comment_id": pl.Int64,
    "creator_user_login": pl.String,
    "author_association": pl.String,
    "merged": pl.Boolean,
    "merged_at": pl.String,
    "closed_at": pl.String,
    "merged_by": pl.String,
    "commits": pl.Int64,
    "additions": pl.Int64,
    "deletions": pl.Int64,
    "changed_files": pl.Int64,
    "review_comments": pl.Int64,
    "comments": pl.Int64,
    "state": pl.String,
    "labels": pl.String,
    "assignee": pl.String,
    "assignees": pl.String,
    "review_state": pl.String,
    "requested_reviewers": pl.String,
    "push_size": pl.Int64,
    "push_distinct_size": pl.Int64,
    "ref": pl.String,
    "ref_type": pl.String,
    "release_tag_name": pl.String,
    "member_login": pl.String,
    "commit_id": pl.String,
    "original_commit_id": pl.String,
    "head_sha": pl.String,
    "path": pl.String,
    "head_ref": pl.String,
    "base_ref": pl.String,
    "maintainer_can_modify": pl.Boolean,
    "requested_teams": pl.String,
    "locked": pl.Boolean,
}

RAW_CORE_COLUMNS: tuple[str, ...] = tuple(RAW_CORE_COLUMN_DTYPES.keys())


def _project_and_clean_scan(path_or_lf: Path | pl.LazyFrame) -> pl.LazyFrame:
    """Project all raw columns with safe fallbacks and compute text lengths upfront."""
    lf = pl.scan_parquet(path_or_lf) if isinstance(path_or_lf, Path) else path_or_lf

    schema = lf.collect_schema()
    cols_to_select: list[pl.Expr] = []

    for col_name, dtype in RAW_CORE_COLUMN_DTYPES.items():
        if col_name in schema:
            if schema[col_name] == pl.Null:
                cols_to_select.append(pl.col(col_name).cast(dtype).alias(col_name))
            else:
                cols_to_select.append(pl.col(col_name))
        else:
            cols_to_select.append(pl.lit(None, dtype=dtype).alias(col_name))

    # Precompute character lengths without loading text strings into memory
    if "title" in schema:
        cols_to_select.append(
            pl.col("title").str.len_chars().cast(pl.Int32).alias("title_len")
        )
    else:
        cols_to_select.append(pl.lit(None, dtype=pl.Int32).alias("title_len"))

    if "body" in schema:
        cols_to_select.append(
            pl.col("body").str.len_chars().cast(pl.Int32).alias("body_len")
        )
    else:
        cols_to_select.append(pl.lit(None, dtype=pl.Int32).alias("body_len"))

    return lf.select(cols_to_select)


def build_events_lazyframe(
    raw_events: Sequence[str | Path] | pl.DataFrame | pl.LazyFrame,
) -> pl.LazyFrame:
    """Standardize raw event inputs into a single LazyFrame with early projection pruning."""
    if isinstance(raw_events, pl.LazyFrame):
        return _project_and_clean_scan(raw_events)
    if isinstance(raw_events, pl.DataFrame):
        return _project_and_clean_scan(raw_events.lazy())

    paths = [Path(p) for p in raw_events]
    if not paths:
        raise ValueError("raw_events sequence cannot be empty")
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Raw event file not found: {p}")

    if len(paths) == 1:
        return _project_and_clean_scan(paths[0])
    return pl.concat([_project_and_clean_scan(p) for p in paths])


def prepare_cleaned_events_lazy(
    lf: pl.LazyFrame,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: Sequence[str] = (),
    window_start: date = date(2022, 1, 3),
    window_end: date | None = None,
) -> pl.LazyFrame:
    """Apply strictly causal cleaning, canonical alias mapping, and date parsing.

    Adheres to Section 2:
    - Excludes excluded_repos.
    - Maps canonical repo_name via df_repo_alias and produces lowercased repo_key.
    - Replaces sentinels and parses created_at as UTC Datetime("us", "UTC").
    - Truncates to ISO week Monday (week_start_date) and filters created_at >= window_start.
    """
    # 1. Excluded repos filter
    excluded_lower = [r.lower() for r in excluded_repos]
    if excluded_lower:
        lf = lf.filter(~pl.col("repo_name").str.to_lowercase().is_in(excluded_lower))

    # 2. Canonical alias mapping
    if df_repo_alias is not None and df_repo_alias.height > 0:
        alias_map = df_repo_alias.select(
            alias_lower=pl.col("alias_name").str.to_lowercase(),
            canonical_name_target=pl.col("canonical_name"),
        )
        lf = (
            lf.with_columns(repo_lower=pl.col("repo_name").str.to_lowercase())
            .join(
                alias_map.lazy(),
                left_on="repo_lower",
                right_on="alias_lower",
                how="left",
            )
            .with_columns(
                repo_name=pl.coalesce(
                    [pl.col("canonical_name_target"), pl.col("repo_name")]
                ),
            )
            .drop(["repo_lower", "canonical_name_target"])
        )

    # 3. Canonical repo_key
    lf = lf.with_columns(repo_key=pl.col("repo_name").str.to_lowercase())

    # 4. Sentinel replacement & UTC datetime parsing
    sentinels = list(SENTINEL_TIMESTAMPS)
    created_str = (
        pl.when(pl.col("created_at").is_null() | pl.col("created_at").is_in(sentinels))
        .then(None)
        .otherwise(pl.col("created_at"))
    )

    lf = (
        lf.with_columns(
            created_dt=created_str.str.to_datetime(
                format=TIMESTAMP_FORMAT, time_zone="UTC", strict=False
            )
        )
        .filter(pl.col("created_dt").is_not_null())
        .with_columns(
            week_start_date=pl.col("created_dt").dt.truncate("1w").dt.date()
        )
        .filter(pl.col("week_start_date") >= window_start)
    )

    if window_end is not None:
        lf = lf.filter(pl.col("week_start_date") <= window_end)

    # 5. Field cleaning and normalizations
    clean_action = pl.col("action").cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
    action_expr = (
        pl.when(clean_action.is_null() | clean_action.is_in(["", "none", "null"]))
        .then(None)
        .otherwise(clean_action)
        .alias("action_clean")
    )
    is_valid_action_expr = (
        clean_action.is_not_null() & ~clean_action.is_in(["", "none", "null"])
    ).cast(pl.Int8).alias("is_valid_action")

    clean_review_state = pl.col("review_state").cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
    review_state_expr = (
        pl.when(clean_review_state.is_null() | clean_review_state.is_in(["", "none", "null"]))
        .then(None)
        .otherwise(clean_review_state)
        .alias("review_state_clean")
    )
    is_valid_review_state_expr = (
        clean_review_state.is_not_null() & ~clean_review_state.is_in(["", "none", "null"])
    ).cast(pl.Int8).alias("is_valid_review_state")

    clean_auth = pl.col("author_association").cast(pl.String, strict=False).str.strip_chars().str.to_uppercase()
    author_assoc_expr = (
        pl.when(clean_auth.is_null() | clean_auth.is_in(["", "NONE", "NULL"]))
        .then(pl.lit("NONE"))
        .otherwise(clean_auth)
        .alias("author_assoc_clean")
    )
    is_valid_author_assoc_expr = (
        clean_auth.is_not_null() & ~clean_auth.is_in(["", "NONE", "NULL"])
    ).cast(pl.Int8).alias("is_valid_author_association")

    clean_state = pl.col("state").cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
    state_expr = (
        pl.when(clean_state.is_null() | clean_state.is_in(["", "none", "null"]))
        .then(None)
        .otherwise(clean_state)
        .alias("state_clean")
    )
    is_valid_state_expr = (
        clean_state.is_not_null() & ~clean_state.is_in(["", "none", "null"])
    ).cast(pl.Int8).alias("is_valid_state")

    clean_ref_type = pl.col("ref_type").cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
    ref_type_expr = (
        pl.when(clean_ref_type.is_null() | clean_ref_type.is_in(["", "none", "null"]))
        .then(None)
        .otherwise(clean_ref_type)
        .alias("ref_type_clean")
    )
    is_valid_ref_type_expr = (
        clean_ref_type.is_not_null() & ~clean_ref_type.is_in(["", "none", "null"])
    ).cast(pl.Int8).alias("is_valid_ref_type")

    clean_assignee = pl.col("assignee").cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
    assignee_clean_expr = (
        pl.when(clean_assignee.is_null() | clean_assignee.is_in(["", "none", "null"]))
        .then(None)
        .otherwise(clean_assignee)
        .alias("assignee_clean")
    )
    is_valid_assignee_expr = (
        clean_assignee.is_not_null() & ~clean_assignee.is_in(["", "none", "null"])
    ).cast(pl.Int8).alias("is_valid_assignee")

    is_valid_event_type_expr = (
        pl.col("event_type").is_not_null()
    ).cast(pl.Int8).alias("is_valid_event_type")

    def _norm_login(col_name: str, alias_name: str) -> pl.Expr:
        c = pl.col(col_name).cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
        return (
            pl.when(c.is_null() | c.is_in(["", "null", "none"]))
            .then(None)
            .otherwise(c)
            .alias(alias_name)
        )

    def _norm_str(col_name: str, alias_name: str) -> pl.Expr:
        c = pl.col(col_name).cast(pl.String, strict=False).str.strip_chars()
        return (
            pl.when(c.is_null() | c.str.to_lowercase().is_in(["", "null", "none"]))
            .then(None)
            .otherwise(c)
            .alias(alias_name)
        )

    # 6. Normalize merged, maintainer_can_modify, locked to Int8
    merged_schema = lf.collect_schema().get("merged")
    if merged_schema == pl.Boolean:
        merged_int_expr = (
            pl.when(pl.col("merged") == True)  # noqa: E712
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("merged_int")
        )
    elif merged_schema is not None and merged_schema.is_integer():
        merged_int_expr = (
            pl.when(pl.col("merged") == 1)
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("merged_int")
        )
    else:
        merged_str = pl.col("merged").cast(pl.String).str.strip_chars().str.to_lowercase()
        merged_int_expr = (
            pl.when(merged_str.is_in(["true", "1"]))
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("merged_int")
        )

    maintainer_can_modify_int_expr = (
        pl.when(pl.col("maintainer_can_modify") == True)  # noqa: E712
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("maintainer_can_modify_int")
    )

    locked_int_expr = (
        pl.when(pl.col("locked") == True)  # noqa: E712
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("locked_int")
    )

    # 7. Precompute governance flags & timestamp validity
    has_single_assignee_expr = is_valid_assignee_expr.alias("has_single_assignee")

    has_assignees_expr = (
        pl.col("assignees").is_not_null()
        & ~pl.col("assignees").cast(pl.String).str.strip_chars().str.to_lowercase().is_in(["", "[]", "none", "null"])
    ).cast(pl.Int8).alias("has_assignees")

    has_assignee_expr = (
        (is_valid_assignee_expr == 1)
        | (
            pl.col("assignees").is_not_null()
            & ~pl.col("assignees").cast(pl.String).str.strip_chars().str.to_lowercase().is_in(["", "[]", "none", "null"])
        )
    ).cast(pl.Int8).alias("has_assignee")

    has_reviewers_expr = (
        pl.col("requested_reviewers").is_not_null()
        & ~pl.col("requested_reviewers").cast(pl.String).str.strip_chars().str.to_lowercase().is_in(["", "[]", "none", "null"])
    ).cast(pl.Int8).alias("has_reviewers")

    has_requested_teams_expr = (
        pl.col("requested_teams").is_not_null()
        & ~pl.col("requested_teams").cast(pl.String).str.strip_chars().str.to_lowercase().is_in(["", "[]", "none", "null"])
    ).cast(pl.Int8).alias("has_requested_teams")

    has_labels_expr = (
        pl.col("labels").is_not_null()
        & ~pl.col("labels").cast(pl.String).str.strip_chars().str.to_lowercase().is_in(["", "[]", "none", "null"])
    ).cast(pl.Int8).alias("has_labels")

    is_valid_merged_at_expr = (
        pl.col("merged_at").is_not_null()
        & ~pl.col("merged_at").cast(pl.String).str.strip_chars().is_in(["", "1970-01-01 00:00:00"])
    ).cast(pl.Int8).alias("is_valid_merged_at")

    is_valid_closed_at_expr = (
        pl.col("closed_at").is_not_null()
        & ~pl.col("closed_at").cast(pl.String).str.strip_chars().is_in(["", "1970-01-01 00:00:00"])
    ).cast(pl.Int8).alias("is_valid_closed_at")

    actor_clean_expr = _norm_login("actor_login", "actor_login_clean")

    clean_cols = [
        action_expr,
        is_valid_action_expr,
        review_state_expr,
        is_valid_review_state_expr,
        author_assoc_expr,
        is_valid_author_assoc_expr,
        state_expr,
        is_valid_state_expr,
        ref_type_expr,
        is_valid_ref_type_expr,
        actor_clean_expr,
        _norm_login("creator_user_login", "creator_login_clean"),
        _norm_login("merged_by", "merged_by_clean"),
        _norm_login("member_login", "member_login_clean"),
        assignee_clean_expr,
        is_valid_assignee_expr,
        _norm_str("ref", "ref_clean"),
        _norm_str("release_tag_name", "release_tag_clean"),
        _norm_str("commit_id", "commit_id_clean"),
        _norm_str("original_commit_id", "original_commit_id_clean"),
        _norm_str("head_sha", "head_sha_clean"),
        _norm_str("path", "path_clean"),
        _norm_str("head_ref", "head_ref_clean"),
        _norm_str("base_ref", "base_ref_clean"),
        merged_int_expr,
        maintainer_can_modify_int_expr,
        locked_int_expr,
        has_single_assignee_expr,
        has_assignees_expr,
        has_assignee_expr,
        has_reviewers_expr,
        has_requested_teams_expr,
        has_labels_expr,
        is_valid_merged_at_expr,
        is_valid_closed_at_expr,
        is_valid_event_type_expr,
    ]

    lf = lf.with_columns(clean_cols)

    drop_raw_candidates = [
        "assignee",
        "assignees",
        "requested_reviewers",
        "requested_teams",
        "labels",
        "created_at",
        "action",
        "review_state",
        "author_association",
        "actor_login",
        "creator_user_login",
        "merged_by",
        "member_login",
        "merged",
        "maintainer_can_modify",
        "locked",
        "state",
        "ref_type",
        "ref",
        "release_tag_name",
        "commit_id",
        "original_commit_id",
        "head_sha",
        "path",
        "head_ref",
        "base_ref",
        "merged_at",
        "closed_at",
    ]
    cur_schema = lf.collect_schema()
    cols_to_drop = [c for c in drop_raw_candidates if c in cur_schema]
    lf = lf.drop(cols_to_drop)

    # 8. Bot detection expression
    is_bot_expr = (
        pl.col("actor_login_clean").str.ends_with("[bot]")
        | pl.col("actor_login_clean").is_in(list(BOT_CONFIRMED_LOGINS))
        | pl.col("actor_login_clean").str.contains(BOT_SUSPECTED_REGEX)
    ).fill_null(False)

    lf = lf.with_columns(is_bot=is_bot_expr).with_columns(
        is_human_event=~pl.col("is_bot") & pl.col("actor_login_clean").is_not_null()
    )

    return lf


def extract_actor_concentration(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate weekly human contributor concentration (HHI and Top-1 share)."""
    human_events = lf.filter(pl.col("is_human_event")).select(
        ["repo_key", "week_start_date", "actor_login_clean"]
    )

    actor_counts = human_events.group_by(
        ["repo_key", "week_start_date", "actor_login_clean"]
    ).agg(pl.len().alias("n_u"))

    return actor_counts.group_by(["repo_key", "week_start_date"]).agg(
        pl.len().cast(pl.Int64).alias("unique_human_actors_cnt"),
        ((pl.col("n_u") ** 2).sum() / (pl.col("n_u").sum() ** 2))
        .cast(pl.Float64)
        .alias("actor_hhi"),
        (pl.col("n_u").max() / pl.col("n_u").sum())
        .cast(pl.Float64)
        .alias("top1_actor_event_share"),
    )


RAW_ONLY_40_AGGS: Final[tuple[pl.Expr, ...]] = (
    # 1. event_type
    pl.col("is_valid_event_type").sum().cast(pl.Int64).alias("event_type"),
    # 2. actor_login
    pl.col("actor_login_clean").drop_nulls().n_unique().cast(pl.Int64).alias("actor_login"),
    # 3. action
    pl.col("is_valid_action").sum().cast(pl.Int64).alias("action"),
    # 4. number
    pl.when(pl.col("number") > 0).then(pl.col("number")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("number"),
    # 5. comment_id
    pl.when(pl.col("comment_id") > 0).then(pl.col("comment_id")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("comment_id"),
    # 6. creator_user_login
    pl.col("creator_login_clean").drop_nulls().n_unique().cast(pl.Int64).alias("creator_user_login"),
    # 7. author_association
    pl.col("is_valid_author_association").sum().cast(pl.Int64).alias("author_association"),
    # 8. merged (action == "closed" and merged == True)
    ((pl.col("action_clean") == "closed") & (pl.col("merged_int") == 1)).sum().cast(pl.Int64).alias("merged"),
    # 9. merged_at (action == "closed" and valid merged_at)
    ((pl.col("action_clean") == "closed") & (pl.col("is_valid_merged_at") == 1)).sum().cast(pl.Int64).alias("merged_at"),
    # 10. closed_at (action == "closed" and valid closed_at)
    ((pl.col("action_clean") == "closed") & (pl.col("is_valid_closed_at") == 1)).sum().cast(pl.Int64).alias("closed_at"),
    # 11. merged_by (action == "closed")
    pl.when(pl.col("action_clean") == "closed").then(pl.col("merged_by_clean")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("merged_by"),
    # 12. commits
    pl.col("commits").fill_null(0).sum().cast(pl.Int64).alias("commits"),
    # 13. additions
    pl.col("additions").fill_null(0).sum().cast(pl.Int64).alias("additions"),
    # 14. deletions
    pl.col("deletions").fill_null(0).sum().cast(pl.Int64).alias("deletions"),
    # 15. changed_files
    pl.col("changed_files").fill_null(0).sum().cast(pl.Int64).alias("changed_files"),
    # 16. review_comments
    pl.col("review_comments").fill_null(0).sum().cast(pl.Int64).alias("review_comments"),
    # 17. comments
    pl.col("comments").fill_null(0).sum().cast(pl.Int64).alias("comments"),
    # 18. state
    pl.col("is_valid_state").sum().cast(pl.Int64).alias("state"),
    # 19. labels
    pl.col("has_labels").sum().cast(pl.Int64).alias("labels"),
    # 20. assignee
    pl.col("is_valid_assignee").sum().cast(pl.Int64).alias("assignee"),
    # 21. assignees
    pl.col("has_assignees").sum().cast(pl.Int64).alias("assignees"),
    # 22. review_state
    pl.col("is_valid_review_state").sum().cast(pl.Int64).alias("review_state"),
    # 23. requested_reviewers
    pl.col("has_reviewers").sum().cast(pl.Int64).alias("requested_reviewers"),
    # 24. push_size
    pl.col("push_size").fill_null(0).sum().cast(pl.Int64).alias("push_size"),
    # 25. push_distinct_size
    pl.col("push_distinct_size").fill_null(0).sum().cast(pl.Int64).alias("push_distinct_size"),
    # 26. ref
    pl.col("ref_clean").drop_nulls().n_unique().cast(pl.Int64).alias("ref"),
    # 27. ref_type
    pl.col("is_valid_ref_type").sum().cast(pl.Int64).alias("ref_type"),
    # 28. release_tag_name
    pl.col("release_tag_clean").drop_nulls().n_unique().cast(pl.Int64).alias("release_tag_name"),
    # 29. member_login
    pl.col("member_login_clean").drop_nulls().n_unique().cast(pl.Int64).alias("member_login"),
    # 30. title (total character length across all events in the week)
    pl.col("title_len").fill_null(0).sum().cast(pl.Int64).alias("title"),
    # 31. body (total character length across all events in the week)
    pl.col("body_len").fill_null(0).sum().cast(pl.Int64).alias("body"),
    # 32. commit_id
    pl.col("commit_id_clean").drop_nulls().n_unique().cast(pl.Int64).alias("commit_id"),
    # 33. original_commit_id
    pl.col("original_commit_id_clean").drop_nulls().n_unique().cast(pl.Int64).alias("original_commit_id"),
    # 34. head_sha
    pl.col("head_sha_clean").drop_nulls().n_unique().cast(pl.Int64).alias("head_sha"),
    # 35. path
    pl.col("path_clean").drop_nulls().n_unique().cast(pl.Int64).alias("path"),
    # 36. head_ref
    pl.col("head_ref_clean").drop_nulls().n_unique().cast(pl.Int64).alias("head_ref"),
    # 37. base_ref
    pl.col("base_ref_clean").drop_nulls().n_unique().cast(pl.Int64).alias("base_ref"),
    # 38. maintainer_can_modify
    (pl.col("maintainer_can_modify_int") == 1).sum().cast(pl.Int64).alias("maintainer_can_modify"),
    # 39. requested_teams
    pl.col("has_requested_teams").sum().cast(pl.Int64).alias("requested_teams"),
    # 40. locked
    (pl.col("locked_int") == 1).sum().cast(pl.Int64).alias("locked"),
)


def extract_feature_aggregations(
    lf: pl.LazyFrame,
    feature_tier: FeatureTier = "full",
) -> pl.DataFrame:
    """Perform primary feature aggregations across all 6 families."""
    if feature_tier == "raw_only":
        return lf.group_by(["repo_key", "week_start_date"]).agg(list(RAW_ONLY_40_AGGS)).collect()

    # Pre-define condition masks for clean and causal evaluation
    is_pr_opened = (pl.col("event_type") == "PullRequestEvent") & (
        pl.col("action_clean") == "opened"
    )
    is_pr_closed_merged = (
        (pl.col("event_type") == "PullRequestEvent")
        & (pl.col("action_clean") == "closed")
        & (pl.col("merged_int") == 1)
    )
    is_push = pl.col("event_type") == "PushEvent"
    is_review = pl.col("event_type") == "PullRequestReviewEvent"
    is_pr_or_issue = pl.col("event_type").is_in(["PullRequestEvent", "IssuesEvent"])
    is_comment = pl.col("event_type").is_in(
        ["IssueCommentEvent", "PullRequestReviewCommentEvent", "CommitCommentEvent"]
    )
    is_human = pl.col("is_human_event")

    # Raw numeric columns on opened PRs
    additions_opened = pl.when(is_pr_opened).then(pl.col("additions")).otherwise(None)
    deletions_opened = pl.when(is_pr_opened).then(pl.col("deletions")).otherwise(None)
    changed_files_opened = pl.when(is_pr_opened).then(pl.col("changed_files")).otherwise(None)
    commits_opened = pl.when(is_pr_opened).then(pl.col("commits")).otherwise(None)
    review_comments_opened = pl.when(is_pr_opened).then(pl.col("review_comments")).otherwise(None)
    comments_opened = pl.when(is_pr_opened).then(pl.col("comments")).otherwise(None)
    churn_opened = pl.when(is_pr_opened).then(
        pl.col("additions") + pl.col("deletions")
    ).otherwise(None)
    net_churn_opened = pl.when(is_pr_opened).then(
        pl.col("additions") - pl.col("deletions")
    ).otherwise(None)

    # Raw numeric columns on closed & merged PRs
    additions_closed = pl.when(is_pr_closed_merged).then(pl.col("additions")).otherwise(None)
    deletions_closed = pl.when(is_pr_closed_merged).then(pl.col("deletions")).otherwise(None)
    changed_files_closed = pl.when(is_pr_closed_merged).then(pl.col("changed_files")).otherwise(None)
    commits_closed = pl.when(is_pr_closed_merged).then(pl.col("commits")).otherwise(None)
    review_comments_closed = pl.when(is_pr_closed_merged).then(pl.col("review_comments")).otherwise(None)
    comments_closed = pl.when(is_pr_closed_merged).then(pl.col("comments")).otherwise(None)
    churn_closed = pl.when(is_pr_closed_merged).then(
        pl.col("additions") + pl.col("deletions")
    ).otherwise(None)
    net_churn_closed = pl.when(is_pr_closed_merged).then(
        pl.col("additions") - pl.col("deletions")
    ).otherwise(None)

    # Push numeric expressions
    push_size_raw = pl.when(is_push).then(pl.col("push_size")).otherwise(None)
    push_dist_raw = pl.when(is_push).then(pl.col("push_distinct_size")).otherwise(None)

    # Temporal expressions
    created_hour = pl.col("created_dt").dt.hour()
    human_hour_expr = pl.when(is_human).then(created_hour).otherwise(None)

    # Text length expressions
    title_len_raw = pl.when(is_pr_or_issue).then(pl.col("title_len")).otherwise(None)
    body_len_raw = pl.when(is_pr_or_issue).then(pl.col("body_len")).otherwise(None)
    comment_body_len_raw = pl.when(is_comment).then(pl.col("body_len")).otherwise(None)

    # Primary aggregation list: includes 40 raw native aggregations + engineered aggregations
    aggs: list[pl.Expr] = list(RAW_ONLY_40_AGGS) + [
        # Family A: Total event count
        pl.len().cast(pl.Int64).alias("fe_total_events_cnt"),
    ]

    # 17 Fine-grained (event_type, action) counts
    for ev_type, act, out_col in EVENT_TYPE_ACTION_SPECS:
        if act == "none":
            expr = (pl.col("event_type") == ev_type).sum().cast(pl.Int64).alias(out_col)
        else:
            expr = (
                (pl.col("event_type") == ev_type) & (pl.col("action_clean") == act)
            ).sum().cast(pl.Int64).alias(out_col)
        aggs.append(expr)

    # Additional event type totals & state/lifecycle counts
    aggs.extend([
        (pl.col("event_type") == "IssuesEvent").sum().cast(pl.Int64).alias("cnt_issues_events_total"),
        (pl.col("event_type") == "PullRequestEvent").sum().cast(pl.Int64).alias("cnt_pull_request_events_total"),
        (pl.col("event_type") == "PullRequestReviewEvent").sum().cast(pl.Int64).alias("cnt_pull_request_review_events_total"),
        (pl.col("event_type") == "PullRequestReviewCommentEvent").sum().cast(pl.Int64).alias("cnt_pull_request_review_comment_events_total"),
        (pl.col("event_type") == "IssueCommentEvent").sum().cast(pl.Int64).alias("cnt_issue_comment_events_total"),
        (pl.col("event_type") == "ReleaseEvent").sum().cast(pl.Int64).alias("cnt_release_events_total"),
        (pl.col("event_type") == "MemberEvent").sum().cast(pl.Int64).alias("cnt_member_events_total"),
        is_pr_closed_merged.sum().cast(pl.Int64).alias("cnt_pr_closed_merged"),
        (is_pr_closed_merged & (pl.col("is_valid_merged_at") == 1)).sum().cast(pl.Int64).alias("cnt_valid_merged_at"),
        ((pl.col("action_clean") == "closed") & (pl.col("is_valid_closed_at") == 1)).sum().cast(pl.Int64).alias("cnt_valid_closed_at"),
        (is_pr_or_issue & (pl.col("state_clean") == "open")).sum().cast(pl.Int64).alias("cnt_state_open"),
        (is_pr_or_issue & (pl.col("state_clean") == "closed")).sum().cast(pl.Int64).alias("cnt_state_closed"),
    ])

    # PR opened numeric columns (6 columns * 5 stats)
    for name, col_expr in [
        ("additions", additions_opened),
        ("deletions", deletions_opened),
        ("changed_files", changed_files_opened),
        ("commits", commits_opened),
        ("review_comments", review_comments_opened),
        ("comments", comments_opened),
    ]:
        aggs.extend([
            col_expr.sum().cast(pl.Int64).alias(f"sum_{name}_opened"),
            col_expr.mean().cast(pl.Float64).alias(f"mean_{name}_opened"),
            col_expr.median().cast(pl.Float64).alias(f"median_{name}_opened"),
            col_expr.max().cast(pl.Int64).alias(f"max_{name}_opened"),
            col_expr.std().cast(pl.Float64).alias(f"std_{name}_opened"),
        ])

    # Tier 2 Churn opened
    aggs.extend([
        churn_opened.sum().cast(pl.Int64).alias("sum_churn_opened"),
        churn_opened.mean().cast(pl.Float64).alias("mean_churn_opened"),
        churn_opened.median().cast(pl.Float64).alias("median_churn_opened"),
        churn_opened.max().cast(pl.Int64).alias("max_churn_opened"),
        churn_opened.std().cast(pl.Float64).alias("std_churn_opened"),
        net_churn_opened.sum().cast(pl.Int64).alias("sum_net_churn_opened"),
        net_churn_opened.mean().cast(pl.Float64).alias("mean_net_churn_opened"),
        net_churn_opened.median().cast(pl.Float64).alias("median_net_churn_opened"),
        net_churn_opened.max().cast(pl.Int64).alias("max_net_churn_opened"),
        net_churn_opened.std().cast(pl.Float64).alias("std_net_churn_opened"),
        (is_pr_opened & ((churn_opened > 500) | (changed_files_opened > 20)))
        .sum()
        .cast(pl.Int64)
        .alias("cnt_large_pr_opened"),
    ])

    # PR closed & merged numeric columns (6 columns * 5 stats)
    for name, col_expr in [
        ("additions", additions_closed),
        ("deletions", deletions_closed),
        ("changed_files", changed_files_closed),
        ("commits", commits_closed),
        ("review_comments", review_comments_closed),
        ("comments", comments_closed),
    ]:
        aggs.extend([
            col_expr.sum().cast(pl.Int64).alias(f"sum_{name}_closed_merged"),
            col_expr.mean().cast(pl.Float64).alias(f"mean_{name}_closed_merged"),
            col_expr.median().cast(pl.Float64).alias(f"median_{name}_closed_merged"),
            col_expr.max().cast(pl.Int64).alias(f"max_{name}_closed_merged"),
            col_expr.std().cast(pl.Float64).alias(f"std_{name}_closed_merged"),
        ])

    # Tier 2 Churn closed & merged
    aggs.extend([
        churn_closed.sum().cast(pl.Int64).alias("sum_churn_closed_merged"),
        churn_closed.mean().cast(pl.Float64).alias("mean_churn_closed_merged"),
        churn_closed.median().cast(pl.Float64).alias("median_churn_closed_merged"),
        churn_closed.max().cast(pl.Int64).alias("max_churn_closed_merged"),
        churn_closed.std().cast(pl.Float64).alias("std_churn_closed_merged"),
        net_churn_closed.sum().cast(pl.Int64).alias("sum_net_churn_closed_merged"),
        net_churn_closed.mean().cast(pl.Float64).alias("mean_net_churn_closed_merged"),
        net_churn_closed.median().cast(pl.Float64).alias("median_net_churn_closed_merged"),
        net_churn_closed.max().cast(pl.Int64).alias("max_net_churn_closed_merged"),
        net_churn_closed.std().cast(pl.Float64).alias("std_net_churn_closed_merged"),
    ])

    # Push numerics (sum, mean, median, max, std)
    aggs.extend([
        pl.when(is_push).then(pl.col("push_size")).otherwise(0).sum().cast(pl.Int64).alias("sum_push_size"),
        push_size_raw.mean().cast(pl.Float64).alias("mean_push_size"),
        push_size_raw.median().cast(pl.Float64).alias("median_push_size"),
        push_size_raw.max().cast(pl.Int64).alias("max_push_size"),
        push_size_raw.std().cast(pl.Float64).alias("std_push_size"),
        pl.when(is_push).then(pl.col("push_distinct_size")).otherwise(0).sum().cast(pl.Int64).alias("sum_push_distinct_size"),
        push_dist_raw.mean().cast(pl.Float64).alias("mean_push_distinct_size"),
        push_dist_raw.median().cast(pl.Float64).alias("median_push_distinct_size"),
        push_dist_raw.max().cast(pl.Int64).alias("max_push_distinct_size"),
        push_dist_raw.std().cast(pl.Float64).alias("std_push_distinct_size"),
    ])

    # Metadata / categorical
    aggs.extend([
        ((pl.col("event_type") == "CreateEvent") & (pl.col("ref_type_clean") == "branch")).sum().cast(pl.Int64).alias("cnt_create_branch"),
        ((pl.col("event_type") == "CreateEvent") & (pl.col("ref_type_clean") == "tag")).sum().cast(pl.Int64).alias("cnt_create_tag"),
        ((pl.col("event_type") == "CreateEvent") & (pl.col("ref_type_clean") == "repository")).sum().cast(pl.Int64).alias("cnt_create_repository"),
        ((pl.col("event_type") == "DeleteEvent") & (pl.col("ref_type_clean") == "branch")).sum().cast(pl.Int64).alias("cnt_delete_branch"),
        ((pl.col("event_type") == "DeleteEvent") & (pl.col("ref_type_clean") == "tag")).sum().cast(pl.Int64).alias("cnt_delete_tag"),
        (is_review & (pl.col("review_state_clean") == "approved")).sum().cast(pl.Int64).alias("cnt_review_approved"),
        (is_review & (pl.col("review_state_clean") == "changes_requested")).sum().cast(pl.Int64).alias("cnt_review_changes_requested"),
        (is_review & (pl.col("review_state_clean") == "commented")).sum().cast(pl.Int64).alias("cnt_review_commented"),
        (is_review & (pl.col("review_state_clean") == "dismissed")).sum().cast(pl.Int64).alias("cnt_review_dismissed"),
        is_pr_or_issue.sum().cast(pl.Int64).alias("cnt_pr_or_issue_events"),
        (is_pr_or_issue & (pl.col("has_assignee") == 1)).sum().cast(pl.Int64).alias("cnt_has_assignee"),
        (is_pr_or_issue & (pl.col("has_single_assignee") == 1)).sum().cast(pl.Int64).alias("cnt_has_single_assignee"),
        (is_pr_or_issue & (pl.col("has_assignees") == 1)).sum().cast(pl.Int64).alias("cnt_has_assignees"),
        (is_pr_opened & (pl.col("has_reviewers") == 1)).sum().cast(pl.Int64).alias("cnt_has_requested_reviewers"),
        (is_pr_opened & (pl.col("has_requested_teams") == 1)).sum().cast(pl.Int64).alias("cnt_has_requested_teams"),
        (is_pr_or_issue & (pl.col("has_labels") == 1)).sum().cast(pl.Int64).alias("cnt_has_labels"),
        (is_pr_opened & (pl.col("maintainer_can_modify_int") == 1)).sum().cast(pl.Int64).alias("cnt_maintainer_can_modify"),
        (is_pr_or_issue & (pl.col("locked_int") == 1)).sum().cast(pl.Int64).alias("cnt_locked_events"),
    ])

    # Author association (native, all events)
    aggs.extend([
        (pl.col("author_assoc_clean") == "OWNER").sum().cast(pl.Int64).alias("cnt_assoc_owner"),
        (pl.col("author_assoc_clean") == "MEMBER").sum().cast(pl.Int64).alias("cnt_assoc_member"),
        (pl.col("author_assoc_clean") == "COLLABORATOR").sum().cast(pl.Int64).alias("cnt_assoc_collaborator"),
        (pl.col("author_assoc_clean") == "CONTRIBUTOR").sum().cast(pl.Int64).alias("cnt_assoc_contributor"),
        (pl.col("author_assoc_clean") == "FIRST_TIME_CONTRIBUTOR").sum().cast(pl.Int64).alias("cnt_assoc_first_time_contributor"),
        (pl.col("author_assoc_clean") == "FIRST_TIMER").sum().cast(pl.Int64).alias("cnt_assoc_first_timer"),
        (pl.col("author_assoc_clean") == "NONE").sum().cast(pl.Int64).alias("cnt_assoc_none"),
    ])

    # Entity unique counts
    aggs.extend([
        pl.col("actor_login_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_actors_cnt"),
        pl.col("creator_login_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_creators_cnt"),
        pl.when(pl.col("event_type") == "PullRequestEvent").then(pl.col("creator_login_clean")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_pr_creators_cnt"),
        pl.when(pl.col("event_type") == "IssuesEvent").then(pl.col("creator_login_clean")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_issue_creators_cnt"),
        pl.when(is_pr_closed_merged).then(pl.col("merged_by_clean")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_pr_mergers_cnt"),
        pl.when((pl.col("event_type") == "MemberEvent") & (pl.col("action_clean") == "added")).then(pl.col("member_login_clean")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_members_added_cnt"),
        pl.when(is_pr_or_issue).then(pl.col("assignee_clean")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_assignees_cnt"),
    ])

    # Git references, identifiers, and paths unique counts
    aggs.extend([
        pl.col("number").drop_nulls().n_unique().cast(pl.Int64).alias("unique_numbers_cnt"),
        pl.when(pl.col("event_type") == "PullRequestEvent").then(pl.col("number")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_pr_numbers_cnt"),
        pl.when(pl.col("event_type") == "IssuesEvent").then(pl.col("number")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_issue_numbers_cnt"),
        pl.col("comment_id").drop_nulls().n_unique().cast(pl.Int64).alias("unique_comment_ids_cnt"),
        pl.col("ref_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_refs_cnt"),
        pl.col("release_tag_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_release_tags_cnt"),
        pl.col("commit_id_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_commit_ids_cnt"),
        pl.col("original_commit_id_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_original_commit_ids_cnt"),
        pl.col("head_sha_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_head_shas_cnt"),
        pl.col("path_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_review_paths_cnt"),
        pl.col("head_ref_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_head_refs_cnt"),
        pl.col("base_ref_clean").drop_nulls().n_unique().cast(pl.Int64).alias("unique_base_refs_cnt"),
    ])

    # Bot & human event counts (Tier 2)
    aggs.extend([
        is_human.sum().cast(pl.Int64).alias("cnt_human_events"),
        (pl.col("is_bot") & pl.col("actor_login_clean").is_not_null()).sum().cast(pl.Int64).alias("cnt_bot_events"),
        pl.when(pl.col("is_bot")).then(pl.col("actor_login_clean")).otherwise(None).drop_nulls().n_unique().cast(pl.Int64).alias("unique_bot_actors_cnt"),
    ])

    # Temporal work rhythm (Tier 1 all events + Tier 2 human)
    aggs.extend([
        pl.col("created_dt").dt.date().n_unique().cast(pl.Int32).alias("active_days_in_week"),
        (pl.col("created_dt").dt.weekday() >= 6).sum().cast(pl.Int64).alias("cnt_weekend_events"),
        (created_hour < 8).sum().cast(pl.Int64).alias("cnt_events_utc_00_08"),
        ((created_hour >= 8) & (created_hour < 16)).sum().cast(pl.Int64).alias("cnt_events_utc_08_16"),
        (created_hour >= 16).sum().cast(pl.Int64).alias("cnt_events_utc_16_24"),
        created_hour.cast(pl.Float64).std().cast(pl.Float64).alias("std_event_hour"),
        (is_human & (pl.col("created_dt").dt.weekday() >= 6)).sum().cast(pl.Int64).alias("cnt_weekend_human_events"),
        (is_human & (created_hour < 8)).sum().cast(pl.Int64).alias("cnt_human_events_utc_00_08"),
        (is_human & (created_hour >= 8) & (created_hour < 16)).sum().cast(pl.Int64).alias("cnt_human_events_utc_08_16"),
        (is_human & (created_hour >= 16)).sum().cast(pl.Int64).alias("cnt_human_events_utc_16_24"),
        human_hour_expr.std().cast(pl.Float64).alias("std_human_event_hour"),
    ])

    # Text length summary statistics (Tier 1)
    aggs.extend([
        pl.when(is_pr_or_issue).then(pl.col("title_len")).otherwise(0).sum().cast(pl.Int64).alias("title_len_sum"),
        title_len_raw.mean().cast(pl.Float64).alias("title_len_mean"),
        title_len_raw.median().cast(pl.Float64).alias("title_len_median"),
        title_len_raw.max().cast(pl.Int64).alias("title_len_max"),
        title_len_raw.std().cast(pl.Float64).alias("title_len_std"),
        (is_pr_or_issue & (pl.col("title_len").is_null() | (pl.col("title_len") == 0))).sum().cast(pl.Int64).alias("cnt_empty_title"),
        pl.when(is_pr_or_issue).then(pl.col("body_len")).otherwise(0).sum().cast(pl.Int64).alias("body_len_sum"),
        body_len_raw.mean().cast(pl.Float64).alias("body_len_mean"),
        body_len_raw.median().cast(pl.Float64).alias("body_len_median"),
        body_len_raw.max().cast(pl.Int64).alias("body_len_max"),
        body_len_raw.std().cast(pl.Float64).alias("body_len_std"),
        (is_pr_or_issue & (pl.col("body_len").is_null() | (pl.col("body_len") == 0))).sum().cast(pl.Int64).alias("cnt_empty_body"),
        pl.when(is_comment).then(pl.col("body_len")).otherwise(0).sum().cast(pl.Int64).alias("comment_body_len_sum"),
        comment_body_len_raw.mean().cast(pl.Float64).alias("comment_body_len_mean"),
        comment_body_len_raw.median().cast(pl.Float64).alias("comment_body_len_median"),
        comment_body_len_raw.max().cast(pl.Int64).alias("comment_body_len_max"),
        comment_body_len_raw.std().cast(pl.Float64).alias("comment_body_len_std"),
    ])

    # Execute main weekly aggregation
    df_main = lf.group_by(["repo_key", "week_start_date"]).agg(aggs).collect()

    # Execute actor concentration (HHI) aggregation
    df_hhi = extract_actor_concentration(lf).collect()

    # Join main features with HHI metrics
    df_joined = df_main.join(
        df_hhi,
        on=["repo_key", "week_start_date"],
        how="left",
    )

    # Compute derived ratios, workflow counts, proportions, and indicators
    tot_events = pl.col("fe_total_events_cnt")
    pr_opened_cnt = pl.col("cnt_pull_request_opened_event")
    pr_closed_cnt = pl.col("cnt_pull_request_closed_event")
    pr_review_cnt = pl.col("cnt_pull_request_review_event")
    pr_review_comment_cnt = pl.col("cnt_pull_request_review_comment_event")
    issue_opened_cnt = pl.col("cnt_issues_opened_event")
    issue_closed_cnt = pl.col("cnt_issues_closed_event")
    issue_comment_cnt = pl.col("cnt_issue_comment_event")
    human_events_cnt = pl.col("cnt_human_events")
    pr_or_issue_cnt = pl.col("cnt_pr_or_issue_events")

    derived_exprs: list[pl.Expr] = [
        # Canonical workflow aliases
        pr_opened_cnt.alias("cnt_pr_opened"),
        pr_closed_cnt.alias("cnt_pr_closed"),
        issue_opened_cnt.alias("cnt_issue_opened"),
        issue_closed_cnt.alias("cnt_issue_closed"),
        pr_review_cnt.alias("cnt_pr_review"),
        pr_review_comment_cnt.alias("cnt_pr_review_comment"),
        issue_comment_cnt.alias("cnt_issue_comment"),
        pl.col("cnt_member_added_event").alias("new_members_added_cnt"),
        # Total Churn (sum_churn_opened + sum_churn_closed_merged)
        (
            pl.col("sum_churn_opened").fill_null(0)
            + pl.col("sum_churn_closed_merged").fill_null(0)
        )
        .cast(pl.Int64)
        .alias("sum_churn"),
        # Funnel & Balance Ratios
        (pr_closed_cnt.cast(pl.Float64) / (pr_opened_cnt.cast(pl.Float64) + 1.0)).alias(
            "ratio_pr_throughput"
        ),
        (issue_closed_cnt.cast(pl.Float64) / (issue_opened_cnt.cast(pl.Float64) + 1.0)).alias(
            "ratio_issue_throughput"
        ),
        (
            (pr_review_cnt.cast(pl.Float64) + pr_review_comment_cnt.cast(pl.Float64))
            / (pr_opened_cnt.cast(pl.Float64) + pr_closed_cnt.cast(pl.Float64) + 1.0)
        ).alias("ratio_review_density"),
        (
            issue_comment_cnt.cast(pl.Float64)
            / (issue_opened_cnt.cast(pl.Float64) + issue_closed_cnt.cast(pl.Float64) + 1.0)
        ).alias("ratio_discussion_density"),
        # Friction ratio
        (
            pl.col("cnt_review_changes_requested").cast(pl.Float64)
            / (
                pl.col("cnt_review_approved").cast(pl.Float64)
                + pl.col("cnt_review_changes_requested").cast(pl.Float64)
                + 1.0
            )
        ).alias("ratio_review_friction"),
        # Bot event ratio
        pl.when(tot_events > 0)
        .then(pl.col("cnt_bot_events").cast(pl.Float64) / tot_events.cast(pl.Float64))
        .otherwise(0.0)
        .alias("bot_event_ratio"),
        # Large PR proportion
        pl.when(pr_opened_cnt > 0)
        .then(pl.col("cnt_large_pr_opened").cast(pl.Float64) / pr_opened_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_large_pr_opened"),
        # Review proportions
        pl.when(pr_review_cnt > 0)
        .then(pl.col("cnt_review_approved").cast(pl.Float64) / pr_review_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_review_approved"),
        pl.when(pr_review_cnt > 0)
        .then(pl.col("cnt_review_changes_requested").cast(pl.Float64) / pr_review_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_review_changes_requested"),
        pl.when(pr_review_cnt > 0)
        .then(pl.col("cnt_review_commented").cast(pl.Float64) / pr_review_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_review_commented"),
        pl.when(pr_review_cnt > 0)
        .then(pl.col("cnt_review_dismissed").cast(pl.Float64) / pr_review_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_review_dismissed"),
        # Governance proportions
        pl.when(pr_or_issue_cnt > 0)
        .then(pl.col("cnt_has_assignee").cast(pl.Float64) / pr_or_issue_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_has_assignee"),
        pl.when(pr_opened_cnt > 0)
        .then(pl.col("cnt_has_requested_reviewers").cast(pl.Float64) / pr_opened_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_has_requested_reviewers"),
        pl.when(pr_or_issue_cnt > 0)
        .then(pl.col("cnt_has_labels").cast(pl.Float64) / pr_or_issue_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_has_labels"),
        pl.when(pr_opened_cnt > 0)
        .then(pl.col("cnt_maintainer_can_modify").cast(pl.Float64) / pr_opened_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_maintainer_can_modify"),
        # Author association proportions
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_assoc_owner").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_assoc_owner"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_assoc_member").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_assoc_member"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_assoc_collaborator").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_assoc_collaborator"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_assoc_contributor").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_assoc_contributor"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_assoc_first_time_contributor").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_assoc_first_time_contributor"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_assoc_none").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_assoc_none"),
        # Temporal rhythm proportions
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_weekend_human_events").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("weekend_event_ratio"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_human_events_utc_00_08").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_human_events_utc_00_08"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_human_events_utc_08_16").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_human_events_utc_08_16"),
        pl.when(human_events_cnt > 0)
        .then(pl.col("cnt_human_events_utc_16_24").cast(pl.Float64) / human_events_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("prop_human_events_utc_16_24"),
        # Empty body ratio
        pl.when(pr_or_issue_cnt > 0)
        .then(pl.col("cnt_empty_body").cast(pl.Float64) / pr_or_issue_cnt.cast(pl.Float64))
        .otherwise(0.0)
        .alias("empty_body_ratio"),
        # Binary activity indicators
        pl.when((pr_opened_cnt + pr_closed_cnt) > 0)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("has_pr_activity_wk"),
        pl.when(pr_opened_cnt > 0)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("has_pr_opened_wk"),
        pl.when(pl.col("cnt_pr_closed_merged") > 0)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("has_pr_closed_merged_wk"),
        pl.when(pl.col("cnt_push_event") > 0)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("has_push_activity_wk"),
        pl.when(pl.col("unique_human_actors_cnt").fill_null(0) > 0)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("has_human_activity_wk"),
    ]

    # Proportions of total events for all 17 event types
    for _, _, out_col in EVENT_TYPE_ACTION_SPECS:
        prop_col = out_col.replace("cnt_", "prop_")
        derived_exprs.append(
            pl.when(tot_events > 0)
            .then(pl.col(out_col).cast(pl.Float64) / tot_events.cast(pl.Float64))
            .otherwise(0.0)
            .alias(prop_col)
        )

    return df_joined.with_columns(derived_exprs)
