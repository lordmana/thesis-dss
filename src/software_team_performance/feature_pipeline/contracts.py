"""Contract definitions, column groupings, feature tiers, and schema specifications for feature_pipeline."""

from __future__ import annotations

from typing import Final, Literal, Sequence
import polars as pl


class FeatureContractError(Exception):
    """Raised when data contracts or invariants in feature_pipeline are violated."""


FeatureTier = Literal["raw_only", "domain", "full"]

CANONICAL_SPINE_COLS: Final[tuple[str, ...]] = (
    "repo_key",
    "repo_name",
    "iso_year",
    "iso_week",
    "week_start_date",
    "next_week_start_date",
)

CANONICAL_PRIMARY_KEYS: Final[tuple[str, ...]] = (
    "repo_key",
    "week_start_date",
)

# 17 Fine-grained (event_type, action) combinations
EVENT_TYPE_ACTION_SPECS: Final[tuple[tuple[str, str, str], ...]] = (
    ("CommitCommentEvent", "none", "cnt_commit_comment_event"),
    ("CreateEvent", "none", "cnt_create_event"),
    ("DeleteEvent", "none", "cnt_delete_event"),
    ("IssueCommentEvent", "created", "cnt_issue_comment_event"),
    ("IssuesEvent", "closed", "cnt_issues_closed_event"),
    ("IssuesEvent", "labeled", "cnt_issues_labeled_event"),
    ("IssuesEvent", "opened", "cnt_issues_opened_event"),
    ("IssuesEvent", "reopened", "cnt_issues_reopened_event"),
    ("MemberEvent", "added", "cnt_member_added_event"),
    ("PullRequestEvent", "closed", "cnt_pull_request_closed_event"),
    ("PullRequestEvent", "labeled", "cnt_pull_request_labeled_event"),
    ("PullRequestEvent", "opened", "cnt_pull_request_opened_event"),
    ("PullRequestEvent", "reopened", "cnt_pull_request_reopened_event"),
    ("PullRequestReviewCommentEvent", "created", "cnt_pull_request_review_comment_event"),
    ("PullRequestReviewEvent", "created", "cnt_pull_request_review_event"),
    ("PushEvent", "none", "cnt_push_event"),
    ("ReleaseEvent", "published", "cnt_release_event"),
)

# Core workflow counts used in ratios and rolling lags
WORKFLOW_COUNT_ALIASES: Final[tuple[tuple[str, str], ...]] = (
    ("cnt_pr_opened", "cnt_pull_request_opened_event"),
    ("cnt_pr_closed", "cnt_pull_request_closed_event"),
    ("cnt_issue_opened", "cnt_issues_opened_event"),
    ("cnt_issue_closed", "cnt_issues_closed_event"),
    ("cnt_pr_review", "cnt_pull_request_review_event"),
    ("cnt_pr_review_comment", "cnt_pull_request_review_comment_event"),
    ("cnt_issue_comment", "cnt_issue_comment_event"),
)

# Core metrics for causal rolling features (over <= t)
ROLLING_CORE_METRICS: Final[tuple[str, ...]] = (
    "fe_total_events_cnt",
    "unique_human_actors_cnt",
    "cnt_pr_opened",
    "cnt_pr_closed",
    "cnt_issue_opened",
    "cnt_issue_closed",
    "sum_churn",
)

# ============================================================================
# Progressive Feature Tiers for Ablation Study
# ============================================================================

RAW_43_COLUMNS: Final[tuple[str, ...]] = (
    "repo_name",
    "event_type",
    "actor_login",
    "created_at",
    "date",
    "action",
    "number",
    "comment_id",
    "creator_user_login",
    "author_association",
    "merged",
    "merged_at",
    "closed_at",
    "merged_by",
    "commits",
    "additions",
    "deletions",
    "changed_files",
    "review_comments",
    "comments",
    "state",
    "labels",
    "assignee",
    "assignees",
    "review_state",
    "requested_reviewers",
    "push_size",
    "push_distinct_size",
    "ref",
    "ref_type",
    "release_tag_name",
    "member_login",
    "title",
    "body",
    "commit_id",
    "original_commit_id",
    "head_sha",
    "path",
    "head_ref",
    "base_ref",
    "maintainer_can_modify",
    "requested_teams",
    "locked",
)

# Tier 1: Strictly 40 raw native column aggregations (1-to-1 matching original column names,
# no engineered combinations, no ratios/proportions, no bot regex heuristics, no HHI, no rolling windows).
TIER_1_RAW_NATIVE_COLS: Final[tuple[str, ...]] = (
    "event_type",
    "actor_login",
    "action",
    "number",
    "comment_id",
    "creator_user_login",
    "author_association",
    "merged",
    "merged_at",
    "closed_at",
    "merged_by",
    "commits",
    "additions",
    "deletions",
    "changed_files",
    "review_comments",
    "comments",
    "state",
    "labels",
    "assignee",
    "assignees",
    "review_state",
    "requested_reviewers",
    "push_size",
    "push_distinct_size",
    "ref",
    "ref_type",
    "release_tag_name",
    "member_login",
    "title",
    "body",
    "commit_id",
    "original_commit_id",
    "head_sha",
    "path",
    "head_ref",
    "base_ref",
    "maintainer_can_modify",
    "requested_teams",
    "locked",
)

RAW_43_COLUMNS_COVERAGE_MAP: Final[dict[str, tuple[str, ...]]] = {
    "repo_name": ("repo_name",),
    "created_at": ("week_start_date",),
    "date": ("week_start_date",),
    **{col: (col,) for col in TIER_1_RAW_NATIVE_COLS},
}

# Tier 2: Cross-sectional domain-engineered features (same-week <= t)
TIER_2_DOMAIN_ENGINEERED_COLS: Final[tuple[str, ...]] = (
    # Raw event & action counts
    "fe_total_events_cnt",
    "cnt_commit_comment_event",
    "cnt_create_event",
    "cnt_delete_event",
    "cnt_issue_comment_event",
    "cnt_issues_closed_event",
    "cnt_issues_labeled_event",
    "cnt_issues_opened_event",
    "cnt_issues_reopened_event",
    "cnt_member_added_event",
    "cnt_pull_request_closed_event",
    "cnt_pull_request_labeled_event",
    "cnt_pull_request_opened_event",
    "cnt_pull_request_reopened_event",
    "cnt_pull_request_review_comment_event",
    "cnt_pull_request_review_event",
    "cnt_push_event",
    "cnt_release_event",
    "cnt_issues_events_total",
    "cnt_pull_request_events_total",
    "cnt_pull_request_review_events_total",
    "cnt_pull_request_review_comment_events_total",
    "cnt_issue_comment_events_total",
    "cnt_release_events_total",
    "cnt_member_events_total",
    "cnt_pr_closed_merged",
    "cnt_valid_merged_at",
    "cnt_valid_closed_at",
    "cnt_state_open",
    "cnt_state_closed",
    # Raw numeric columns on opened PRs (additions, deletions, changed_files, commits, comments, review_comments)
    "sum_additions_opened",
    "mean_additions_opened",
    "median_additions_opened",
    "max_additions_opened",
    "std_additions_opened",
    "sum_deletions_opened",
    "mean_deletions_opened",
    "median_deletions_opened",
    "max_deletions_opened",
    "std_deletions_opened",
    "sum_changed_files_opened",
    "mean_changed_files_opened",
    "median_changed_files_opened",
    "max_changed_files_opened",
    "std_changed_files_opened",
    "sum_commits_opened",
    "mean_commits_opened",
    "median_commits_opened",
    "max_commits_opened",
    "std_commits_opened",
    "sum_review_comments_opened",
    "mean_review_comments_opened",
    "median_review_comments_opened",
    "max_review_comments_opened",
    "std_review_comments_opened",
    "sum_comments_opened",
    "mean_comments_opened",
    "median_comments_opened",
    "max_comments_opened",
    "std_comments_opened",
    # Raw numeric columns on closed & merged PRs
    "sum_additions_closed_merged",
    "mean_additions_closed_merged",
    "median_additions_closed_merged",
    "max_additions_closed_merged",
    "std_additions_closed_merged",
    "sum_deletions_closed_merged",
    "mean_deletions_closed_merged",
    "median_deletions_closed_merged",
    "max_deletions_closed_merged",
    "std_deletions_closed_merged",
    "sum_changed_files_closed_merged",
    "mean_changed_files_closed_merged",
    "median_changed_files_closed_merged",
    "max_changed_files_closed_merged",
    "std_changed_files_closed_merged",
    "sum_commits_closed_merged",
    "mean_commits_closed_merged",
    "median_commits_closed_merged",
    "max_commits_closed_merged",
    "std_commits_closed_merged",
    "sum_review_comments_closed_merged",
    "mean_review_comments_closed_merged",
    "median_review_comments_closed_merged",
    "max_review_comments_closed_merged",
    "std_review_comments_closed_merged",
    "sum_comments_closed_merged",
    "mean_comments_closed_merged",
    "median_comments_closed_merged",
    "max_comments_closed_merged",
    "std_comments_closed_merged",
    # Raw numeric columns on PushEvent
    "sum_push_size",
    "mean_push_size",
    "median_push_size",
    "max_push_size",
    "std_push_size",
    "sum_push_distinct_size",
    "mean_push_distinct_size",
    "median_push_distinct_size",
    "max_push_distinct_size",
    "std_push_distinct_size",
    # Raw categorical / metadata counts
    "cnt_create_branch",
    "cnt_create_tag",
    "cnt_create_repository",
    "cnt_delete_branch",
    "cnt_delete_tag",
    "cnt_review_approved",
    "cnt_review_changes_requested",
    "cnt_review_commented",
    "cnt_review_dismissed",
    "cnt_has_assignee",
    "cnt_has_single_assignee",
    "cnt_has_assignees",
    "cnt_has_requested_reviewers",
    "cnt_has_requested_teams",
    "cnt_has_labels",
    "cnt_maintainer_can_modify",
    "cnt_locked_events",
    # Raw author association counts (all events, native without bot heuristic)
    "cnt_assoc_owner",
    "cnt_assoc_member",
    "cnt_assoc_collaborator",
    "cnt_assoc_contributor",
    "cnt_assoc_first_time_contributor",
    "cnt_assoc_first_timer",
    "cnt_assoc_none",
    # Raw entity unique counts
    "unique_actors_cnt",
    "unique_creators_cnt",
    "unique_pr_creators_cnt",
    "unique_issue_creators_cnt",
    "unique_pr_mergers_cnt",
    "unique_members_added_cnt",
    "unique_assignees_cnt",
    # Git references, identifiers, and path unique counts
    "unique_numbers_cnt",
    "unique_pr_numbers_cnt",
    "unique_issue_numbers_cnt",
    "unique_comment_ids_cnt",
    "unique_refs_cnt",
    "unique_release_tags_cnt",
    "unique_commit_ids_cnt",
    "unique_original_commit_ids_cnt",
    "unique_head_shas_cnt",
    "unique_review_paths_cnt",
    "unique_head_refs_cnt",
    "unique_base_refs_cnt",
    # Temporal work rhythm (native, all events)
    "active_days_in_week",
    "cnt_weekend_events",
    "cnt_events_utc_00_08",
    "cnt_events_utc_08_16",
    "cnt_events_utc_16_24",
    "std_event_hour",
    # Text length summary statistics
    "title_len_sum",
    "title_len_mean",
    "title_len_median",
    "title_len_max",
    "title_len_std",
    "cnt_empty_title",
    "body_len_sum",
    "body_len_mean",
    "body_len_median",
    "body_len_max",
    "body_len_std",
    "cnt_empty_body",
    "comment_body_len_sum",
    "comment_body_len_mean",
    "comment_body_len_median",
    "comment_body_len_max",
    "comment_body_len_std",
    # Engineered code churn & complexity combinations
    "sum_churn_opened",
    "mean_churn_opened",
    "median_churn_opened",
    "max_churn_opened",
    "std_churn_opened",
    "sum_net_churn_opened",
    "mean_net_churn_opened",
    "median_net_churn_opened",
    "max_net_churn_opened",
    "std_net_churn_opened",
    "cnt_large_pr_opened",
    "sum_churn_closed_merged",
    "mean_churn_closed_merged",
    "median_churn_closed_merged",
    "max_churn_closed_merged",
    "std_churn_closed_merged",
    "sum_net_churn_closed_merged",
    "mean_net_churn_closed_merged",
    "median_net_churn_closed_merged",
    "max_net_churn_closed_merged",
    "std_net_churn_closed_merged",
    "sum_churn",
    # Workflow convenience aliases & composite counts
    "cnt_pr_or_issue_events",
    "cnt_pr_opened",
    "cnt_pr_closed",
    "cnt_issue_opened",
    "cnt_issue_closed",
    "cnt_pr_review",
    "cnt_pr_review_comment",
    "cnt_issue_comment",
    "new_members_added_cnt",
    # Bot heuristic & human role hierarchy counts
    "cnt_human_events",
    "cnt_bot_events",
    "unique_human_actors_cnt",
    "unique_bot_actors_cnt",
    # Concentration & Bus Factor (HHI)
    "actor_hhi",
    "top1_actor_event_share",
    # Temporal work rhythm & text length features (human-filtered)
    "cnt_weekend_human_events",
    "cnt_human_events_utc_00_08",
    "cnt_human_events_utc_08_16",
    "cnt_human_events_utc_16_24",
    "std_human_event_hour",
    # Funnel ratios, friction ratios, and proportions
    "ratio_pr_throughput",
    "ratio_issue_throughput",
    "ratio_review_density",
    "ratio_discussion_density",
    "ratio_review_friction",
    "bot_event_ratio",
    "prop_large_pr_opened",
    "prop_review_approved",
    "prop_review_changes_requested",
    "prop_review_commented",
    "prop_review_dismissed",
    "prop_has_assignee",
    "prop_has_requested_reviewers",
    "prop_has_labels",
    "prop_maintainer_can_modify",
    "prop_assoc_owner",
    "prop_assoc_member",
    "prop_assoc_collaborator",
    "prop_assoc_contributor",
    "prop_assoc_first_time_contributor",
    "prop_assoc_none",
    "weekend_event_ratio",
    "prop_human_events_utc_00_08",
    "prop_human_events_utc_08_16",
    "prop_human_events_utc_16_24",
    "empty_body_ratio",
    "prop_commit_comment_event",
    "prop_create_event",
    "prop_delete_event",
    "prop_issue_comment_event",
    "prop_issues_closed_event",
    "prop_issues_labeled_event",
    "prop_issues_opened_event",
    "prop_issues_reopened_event",
    "prop_member_added_event",
    "prop_pull_request_closed_event",
    "prop_pull_request_labeled_event",
    "prop_pull_request_opened_event",
    "prop_pull_request_reopened_event",
    "prop_pull_request_review_comment_event",
    "prop_pull_request_review_event",
    "prop_push_event",
    "prop_release_event",
    # Activity indicator flags
    "has_pr_activity_wk",
    "has_pr_opened_wk",
    "has_pr_closed_merged_wk",
    "has_push_activity_wk",
    "has_human_activity_wk",
)

# Tier 3: Causal historical rolling & momentum features (over <= t)
TIER_3_CAUSAL_TEMPORAL_COLS: Final[tuple[str, ...]] = (
    "repo_tenure_weeks_t",
    "fe_total_events_cnt_rolling_mean_4w",
    "fe_total_events_cnt_rolling_mean_8w",
    "fe_total_events_cnt_diff_1w",
    "unique_human_actors_cnt_rolling_mean_4w",
    "unique_human_actors_cnt_rolling_mean_8w",
    "unique_human_actors_cnt_diff_1w",
    "cnt_pr_opened_rolling_mean_4w",
    "cnt_pr_opened_rolling_mean_8w",
    "cnt_pr_opened_diff_1w",
    "cnt_pr_closed_rolling_mean_4w",
    "cnt_pr_closed_rolling_mean_8w",
    "cnt_pr_closed_diff_1w",
    "cnt_issue_opened_rolling_mean_4w",
    "cnt_issue_opened_rolling_mean_8w",
    "cnt_issue_opened_diff_1w",
    "cnt_issue_closed_rolling_mean_4w",
    "cnt_issue_closed_rolling_mean_8w",
    "cnt_issue_closed_diff_1w",
    "sum_churn_rolling_mean_4w",
    "sum_churn_rolling_mean_8w",
    "sum_churn_diff_1w",
)


def get_feature_columns_for_tier(
    tier: FeatureTier = "full",
    include_spine: bool = True,
) -> list[str]:
    """Return ordered list of column names for the requested feature tier.

    Parameters
    ----------
    tier:
        - "raw_only": Tier 1 (strictly native column aggregations only).
        - "domain": Tier 1 + Tier 2 (native + cross-sectional domain features).
        - "full": Tier 1 + Tier 2 + Tier 3 (all features including causal rolling lags).
    include_spine:
        Whether to prepend the 6 canonical spine columns.
    """
    prefix = list(CANONICAL_SPINE_COLS) if include_spine else []
    if tier == "raw_only":
        return prefix + list(TIER_1_RAW_NATIVE_COLS)
    if tier == "domain":
        return prefix + list(TIER_1_RAW_NATIVE_COLS) + list(TIER_2_DOMAIN_ENGINEERED_COLS)
    if tier == "full":
        return (
            prefix
            + list(TIER_1_RAW_NATIVE_COLS)
            + list(TIER_2_DOMAIN_ENGINEERED_COLS)
            + list(TIER_3_CAUSAL_TEMPORAL_COLS)
        )
    raise FeatureContractError(
        f"Invalid feature_tier '{tier}'; expected one of ('raw_only', 'domain', 'full')"
    )


def select_feature_tier(
    df: pl.DataFrame,
    tier: FeatureTier = "full",
    include_spine: bool = True,
) -> pl.DataFrame:
    """Slice an existing feature DataFrame down to the specified feature tier."""
    cols = get_feature_columns_for_tier(tier=tier, include_spine=include_spine)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise FeatureContractError(
            f"DataFrame is missing required columns for tier '{tier}': {missing}"
        )
    return df.select(cols)


def validate_spine_alignment(
    df_features: pl.DataFrame,
    df_targets: pl.DataFrame,
    expected_rows: int = 85_255,
) -> None:
    """Validate strict 1-to-1 alignment between features and targets."""
    if df_features.height != expected_rows:
        raise FeatureContractError(
            f"Feature table height {df_features.height} != expected {expected_rows}"
        )
    if df_targets.height != expected_rows:
        raise FeatureContractError(
            f"Target table height {df_targets.height} != expected {expected_rows}"
        )

    feat_keys = df_features.select(list(CANONICAL_PRIMARY_KEYS))
    tgt_keys = df_targets.select(list(CANONICAL_PRIMARY_KEYS))

    if not feat_keys.equals(tgt_keys):
        raise FeatureContractError(
            "Primary keys (repo_key, week_start_date) do not match targets exactly row-for-row"
        )
