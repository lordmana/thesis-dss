from __future__ import annotations

from typing import Final

import polars as pl
from pydantic import BaseModel, ConfigDict

STEP2_ALLOWED_POLARS_DTYPES: Final[tuple[pl.DataType, ...]] = (
    pl.Int64,
    pl.Float64,
    pl.Boolean,
    pl.Date,
    pl.Datetime("us", "UTC"),
    pl.String,
)

STEP2_EVENTS_CLEANED_SCHEMA: Final[dict[str, pl.DataType]] = {
    "org_name": pl.String,
    "repo_name": pl.String,
    "raw_repo_name": pl.String,
    "partition_role": pl.String,
    "split_role": pl.String,
    "event_type": pl.String,
    "actor_login": pl.String,
    "created_at": pl.Datetime("us", "UTC"),
    "date": pl.Date,
    "week_start_date": pl.Date,
    "week_index": pl.Int64,
    "bi_week_index": pl.Int64,
    "bi_week_id": pl.String,
    "action": pl.String,
    "number": pl.Int64,
    "comment_id": pl.Int64,
    "creator_user_login": pl.String,
    "author_association": pl.String,
    "merged": pl.Boolean,
    "merged_at": pl.Datetime("us", "UTC"),
    "closed_at": pl.Datetime("us", "UTC"),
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
    "title": pl.String,
    "body": pl.String,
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

STEP2_DAILY_PANEL_KEY_SCHEMA: Final[dict[str, pl.DataType]] = {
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

STEP2_DAILY_METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "total_events_cnt",
    "push_events_cnt",
    "pr_events_cnt",
    "pr_opened_cnt",
    "pr_closed_cnt",
    "pr_merged_cnt",
    "pr_reopened_cnt",
    "pr_labeled_cnt",
    "pr_review_events_cnt",
    "pr_review_approved_cnt",
    "pr_review_changes_requested_cnt",
    "pr_review_commented_cnt",
    "pr_review_comment_events_cnt",
    "issues_events_cnt",
    "issue_opened_cnt",
    "issue_closed_cnt",
    "issue_reopened_cnt",
    "issue_labeled_cnt",
    "issue_comment_events_cnt",
    "commit_comment_events_cnt",
    "create_events_cnt",
    "delete_events_cnt",
    "release_events_cnt",
    "member_events_cnt",
    "unique_actors_cnt",
    "unique_pr_creators_cnt",
    "unique_mergers_cnt",
    "unique_assignees_cnt",
    "unique_members_added_cnt",
    "commits_sum",
    "additions_sum",
    "deletions_sum",
    "changed_files_sum",
    "pr_review_comments_sum",
    "pr_issue_comments_sum",
    "push_size_sum",
    "push_distinct_size_sum",
    "locked_events_cnt",
    "maintainer_can_modify_cnt",
    "title_present_cnt",
    "body_present_cnt",
    "labels_present_cnt",
    "assignees_present_cnt",
    "requested_reviewers_present_cnt",
    "requested_teams_present_cnt",
    "avg_body_len",
    "avg_additions_per_pr",
    "avg_changed_files_per_pr",
)

STEP2_DAILY_FLOAT_METRICS: Final[frozenset[str]] = frozenset({
    "avg_body_len",
    "avg_additions_per_pr",
    "avg_changed_files_per_pr",
})

STEP2_DAILY_PANEL_FULL_SCHEMA: Final[dict[str, pl.DataType]] = {
    **STEP2_DAILY_PANEL_KEY_SCHEMA,
    **{
        col: (pl.Float64 if col in STEP2_DAILY_FLOAT_METRICS else pl.Int64)
        for col in STEP2_DAILY_METRIC_COLUMNS
    },
}


class OverlapMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    train_contributors: int
    oos_contributors: int
    shared_contributors: int
    jaccard_similarity: float
    containment_oos: float


class Step2PrunedSchemaArtifact(BaseModel):
    model_config = ConfigDict(frozen=True)

    train_split_role: str
    max_null_rate: float
    min_nonzero_rate: float
    near_duplicate_abs_rho: float
    key_columns: list[str]
    kept_metric_columns: list[str]
    dropped_metric_columns: list[dict[str, str]]
    kept_all_columns: list[str]
    train_diagnostics: list[dict[str, object]]
