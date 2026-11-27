"""Unit tests for repo-week feature aggregation pipeline.

Covers:
- T-FE1: 1-to-1 Spine Alignment Test (exact match with target spine)
- T-FE2: Causal Non-Leakage Perturbation Test (future events perturbation invariance)
- T-FE3: Null & Inf Safety Test (inactive weeks filled with 0, zero NaN/Inf)
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import polars as pl
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software_team_performance.feature_pipeline.contracts import (
    CANONICAL_PRIMARY_KEYS,
    CANONICAL_SPINE_COLS,
    RAW_43_COLUMNS,
    RAW_43_COLUMNS_COVERAGE_MAP,
    TIER_1_RAW_NATIVE_COLS,
    TIER_2_DOMAIN_ENGINEERED_COLS,
    TIER_3_CAUSAL_TEMPORAL_COLS,
    select_feature_tier,
    validate_spine_alignment,
)
from software_team_performance.extraction import EXPORT_COLUMNS
from software_team_performance.feature_pipeline.pipeline import (
    build_repo_week_features,
    validate_null_and_inf_safety,
)


def _make_synthetic_spine() -> pl.DataFrame:
    """Build a deterministic 4-week, 2-repo canonical spine (8 rows total)."""
    rows = [
        # repo 1: active in week 1, 2, 4; inactive in week 3
        {
            "repo_key": "org/repo-alpha",
            "repo_name": "org/repo-alpha",
            "iso_year": 2022,
            "iso_week": 1,
            "week_start_date": date(2022, 1, 3),
            "next_week_start_date": date(2022, 1, 10),
        },
        {
            "repo_key": "org/repo-alpha",
            "repo_name": "org/repo-alpha",
            "iso_year": 2022,
            "iso_week": 2,
            "week_start_date": date(2022, 1, 10),
            "next_week_start_date": date(2022, 1, 17),
        },
        {
            "repo_key": "org/repo-alpha",
            "repo_name": "org/repo-alpha",
            "iso_year": 2022,
            "iso_week": 3,
            "week_start_date": date(2022, 1, 17),
            "next_week_start_date": date(2022, 1, 24),
        },
        {
            "repo_key": "org/repo-alpha",
            "repo_name": "org/repo-alpha",
            "iso_year": 2022,
            "iso_week": 4,
            "week_start_date": date(2022, 1, 24),
            "next_week_start_date": date(2022, 1, 31),
        },
        # repo 2: completely inactive in week 1 and 2; active in week 3 and 4
        {
            "repo_key": "org/repo-beta",
            "repo_name": "org/repo-beta",
            "iso_year": 2022,
            "iso_week": 1,
            "week_start_date": date(2022, 1, 3),
            "next_week_start_date": date(2022, 1, 10),
        },
        {
            "repo_key": "org/repo-beta",
            "repo_name": "org/repo-beta",
            "iso_year": 2022,
            "iso_week": 2,
            "week_start_date": date(2022, 1, 10),
            "next_week_start_date": date(2022, 1, 17),
        },
        {
            "repo_key": "org/repo-beta",
            "repo_name": "org/repo-beta",
            "iso_year": 2022,
            "iso_week": 3,
            "week_start_date": date(2022, 1, 17),
            "next_week_start_date": date(2022, 1, 24),
        },
        {
            "repo_key": "org/repo-beta",
            "repo_name": "org/repo-beta",
            "iso_year": 2022,
            "iso_week": 4,
            "week_start_date": date(2022, 1, 24),
            "next_week_start_date": date(2022, 1, 31),
        },
    ]
    return pl.DataFrame(rows).sort(["repo_key", "week_start_date"])


def _make_base_raw_events() -> pl.DataFrame:
    """Build raw events conforming to all 43 raw ClickHouse / interim columns."""
    events = [
        # repo-alpha, week 1 (2022-01-03)
        {
            "repo_name": "org/repo-alpha",
            "event_type": "PullRequestEvent",
            "actor_login": "alice",
            "created_at": "2022-01-03 10:00:00",
            "date": "2022-01-03",
            "action": "opened",
            "number": 101,
            "comment_id": 0,
            "creator_user_login": "alice",
            "author_association": "MEMBER",
            "merged": False,
            "merged_at": None,
            "closed_at": None,
            "merged_by": None,
            "commits": 3,
            "additions": 150,
            "deletions": 50,
            "changed_files": 4,
            "review_comments": 1,
            "comments": 2,
            "state": "open",
            "labels": "['enhancement']",
            "assignee": "alice",
            "assignees": "['alice']",
            "review_state": None,
            "requested_reviewers": "['bob']",
            "push_size": 0,
            "push_distinct_size": 0,
            "ref": "refs/heads/feature",
            "ref_type": None,
            "release_tag_name": None,
            "member_login": None,
            "title": "Initial PR title",
            "body": "Initial PR description text",
            "commit_id": "c1a2",
            "original_commit_id": "c1a2",
            "head_sha": "h1a2",
            "path": "src/main.py",
            "head_ref": "feature",
            "base_ref": "main",
            "maintainer_can_modify": True,
            "requested_teams": "['core']",
            "locked": False,
        },
        {
            "repo_name": "org/repo-alpha",
            "event_type": "PushEvent",
            "actor_login": "alice",
            "created_at": "2022-01-04 14:00:00",
            "date": "2022-01-04",
            "action": "none",
            "number": 0,
            "comment_id": 0,
            "creator_user_login": None,
            "author_association": "MEMBER",
            "merged": False,
            "merged_at": None,
            "closed_at": None,
            "merged_by": None,
            "commits": 0,
            "additions": 0,
            "deletions": 0,
            "changed_files": 0,
            "review_comments": 0,
            "comments": 0,
            "state": None,
            "labels": None,
            "assignee": None,
            "assignees": None,
            "review_state": None,
            "requested_reviewers": None,
            "push_size": 2,
            "push_distinct_size": 2,
            "ref": "refs/heads/main",
            "ref_type": None,
            "release_tag_name": None,
            "member_login": None,
            "title": None,
            "body": None,
            "commit_id": None,
            "original_commit_id": None,
            "head_sha": None,
            "path": None,
            "head_ref": None,
            "base_ref": None,
            "maintainer_can_modify": False,
            "requested_teams": None,
            "locked": False,
        },
        # repo-alpha, week 2 (2022-01-10)
        {
            "repo_name": "org/repo-alpha",
            "event_type": "PullRequestReviewEvent",
            "actor_login": "bob",
            "created_at": "2022-01-11 09:30:00",
            "date": "2022-01-11",
            "action": "created",
            "number": 101,
            "comment_id": 0,
            "creator_user_login": None,
            "author_association": "COLLABORATOR",
            "merged": False,
            "merged_at": None,
            "closed_at": None,
            "merged_by": None,
            "commits": 0,
            "additions": 0,
            "deletions": 0,
            "changed_files": 0,
            "review_comments": 0,
            "comments": 0,
            "state": None,
            "labels": None,
            "assignee": None,
            "assignees": None,
            "review_state": "approved",
            "requested_reviewers": None,
            "push_size": 0,
            "push_distinct_size": 0,
            "ref": None,
            "ref_type": None,
            "release_tag_name": None,
            "member_login": None,
            "title": None,
            "body": "Looks good to me!",
            "commit_id": "c1a2",
            "original_commit_id": "c1a2",
            "head_sha": "h1a2",
            "path": "src/main.py",
            "head_ref": "feature",
            "base_ref": "main",
            "maintainer_can_modify": False,
            "requested_teams": None,
            "locked": False,
        },
        # Note: repo-alpha has ZERO events in week 3 (2022-01-17) -> quiet week!
        # repo-alpha, week 4 (2022-01-24)
        {
            "repo_name": "org/repo-alpha",
            "event_type": "PullRequestEvent",
            "actor_login": "charlie",
            "created_at": "2022-01-25 15:00:00",
            "date": "2022-01-25",
            "action": "closed",
            "number": 101,
            "comment_id": 0,
            "creator_user_login": "alice",
            "author_association": "OWNER",
            "merged": True,
            "merged_at": "2022-01-25 15:00:00",
            "closed_at": "2022-01-25 15:00:00",
            "merged_by": "charlie",
            "commits": 3,
            "additions": 150,
            "deletions": 50,
            "changed_files": 4,
            "review_comments": 2,
            "comments": 3,
            "state": "closed",
            "labels": None,
            "assignee": None,
            "assignees": None,
            "review_state": None,
            "requested_reviewers": None,
            "push_size": 0,
            "push_distinct_size": 0,
            "ref": "refs/heads/feature",
            "ref_type": None,
            "release_tag_name": None,
            "member_login": None,
            "title": "Initial PR title",
            "body": "Merged PR",
            "commit_id": "c1a2",
            "original_commit_id": "c1a2",
            "head_sha": "h1a2",
            "path": "src/main.py",
            "head_ref": "feature",
            "base_ref": "main",
            "maintainer_can_modify": False,
            "requested_teams": None,
            "locked": False,
        },
        # repo-beta, week 3 (2022-01-17)
        {
            "repo_name": "org/repo-beta",
            "event_type": "IssuesEvent",
            "actor_login": "dave",
            "created_at": "2022-01-18 11:00:00",
            "date": "2022-01-18",
            "action": "opened",
            "number": 201,
            "comment_id": 0,
            "creator_user_login": "dave",
            "author_association": "CONTRIBUTOR",
            "merged": False,
            "merged_at": None,
            "closed_at": None,
            "merged_by": None,
            "commits": 0,
            "additions": 0,
            "deletions": 0,
            "changed_files": 0,
            "review_comments": 0,
            "comments": 0,
            "state": "open",
            "labels": "['bug']",
            "assignee": None,
            "assignees": None,
            "review_state": None,
            "requested_reviewers": None,
            "push_size": 0,
            "push_distinct_size": 0,
            "ref": None,
            "ref_type": None,
            "release_tag_name": None,
            "member_login": None,
            "title": "Bug report",
            "body": "Found a bug in beta module",
            "commit_id": None,
            "original_commit_id": None,
            "head_sha": None,
            "path": None,
            "head_ref": None,
            "base_ref": None,
            "maintainer_can_modify": False,
            "requested_teams": None,
            "locked": False,
        },
        # repo-beta, week 4 (2022-01-24)
        {
            "repo_name": "org/repo-beta",
            "event_type": "IssueCommentEvent",
            "actor_login": "eve",
            "created_at": "2022-01-26 16:00:00",
            "date": "2022-01-26",
            "action": "created",
            "number": 201,
            "comment_id": 501,
            "creator_user_login": None,
            "author_association": "MEMBER",
            "merged": False,
            "merged_at": None,
            "closed_at": None,
            "merged_by": None,
            "commits": 0,
            "additions": 0,
            "deletions": 0,
            "changed_files": 0,
            "review_comments": 0,
            "comments": 0,
            "state": None,
            "labels": None,
            "assignee": None,
            "assignees": None,
            "review_state": None,
            "requested_reviewers": None,
            "push_size": 0,
            "push_distinct_size": 0,
            "ref": None,
            "ref_type": None,
            "release_tag_name": None,
            "member_login": None,
            "title": None,
            "body": "Fixing this in next release",
            "commit_id": None,
            "original_commit_id": None,
            "head_sha": None,
            "path": None,
            "head_ref": None,
            "base_ref": None,
            "maintainer_can_modify": False,
            "requested_teams": None,
            "locked": False,
        },
    ]
    return pl.DataFrame(events)


def test_t_fe1_spine_alignment():
    """T-FE1: Verify 100% 1-to-1 alignment between features and targets."""
    spine = _make_synthetic_spine()
    raw_events = _make_base_raw_events()

    df_features = build_repo_week_features(
        raw_events=raw_events,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
    )

    # 1. Height must match exactly
    assert df_features.height == spine.height == 8

    # 2. Primary keys must match row-for-row in order and type
    assert df_features.select(list(CANONICAL_PRIMARY_KEYS)).equals(
        spine.select(list(CANONICAL_PRIMARY_KEYS))
    )

    # 3. Canonical spine columns present and matched
    for col in CANONICAL_SPINE_COLS:
        assert col in df_features.columns
        assert df_features[col].to_list() == spine[col].to_list()


def test_t_fe2_causal_non_leakage_perturbation():
    """T-FE2: Perturb future events (t > t0) and assert t <= t0 features are bit-for-bit identical."""
    spine = _make_synthetic_spine()
    raw_events_base = _make_base_raw_events()

    # t0 cutoff week: 2022-01-17 (Week 3)
    t0 = date(2022, 1, 17)

    # Compute base features
    features_base = build_repo_week_features(
        raw_events=raw_events_base,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
    )

    # Construct perturbed raw events: drastically alter week 4 (t > t0)
    # Add 500 fake events in week 4, modify merged_at on opened PR to claim it merged in week 4
    perturbed_rows = raw_events_base.to_dicts()
    for row in perturbed_rows:
        if row["created_at"].startswith("2022-01-2"):
            # Alter week 4 events
            row["commits"] = (row["commits"] or 0) + 100
            row["additions"] = (row["additions"] or 0) + 9999
            row["body"] = "PERTURBED BODY WITH HEAVY MODIFICATIONS"

    # Append 50 new events in week 4
    for i in range(50):
        perturbed_rows.append({
            "repo_name": "org/repo-alpha",
            "event_type": "PushEvent",
            "action": "none",
            "created_at": "2022-01-28 10:00:00",
            "actor_login": f"future_bot_{i}[bot]",
            "creator_user_login": None,
            "merged_by": None,
            "author_association": "NONE",
            "merged": False,
            "commits": 10,
            "additions": 500,
            "deletions": 200,
            "changed_files": 15,
            "comments": 0,
            "review_comments": 0,
            "review_state": None,
            "push_size": 10,
            "push_distinct_size": 8,
            "ref_type": "branch",
            "maintainer_can_modify": False,
            "assignee": None,
            "assignees": None,
            "requested_reviewers": None,
            "labels": None,
            "title": f"Future event {i}",
            "body": f"Future event body {i}",
        })

    raw_events_perturbed = pl.DataFrame(perturbed_rows)

    features_perturbed = build_repo_week_features(
        raw_events=raw_events_perturbed,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
    )

    # Filter both to t <= t0
    sub_base = features_base.filter(pl.col("week_start_date") <= t0)
    sub_perturbed = features_perturbed.filter(pl.col("week_start_date") <= t0)

    assert sub_base.height == sub_perturbed.height == 6
    # Assert every single column and value is 100% bit-for-bit identical!
    assert sub_base.equals(sub_perturbed), (
        "Causal leakage detected: perturbation of t > t0 altered features for t <= t0!"
    )


def test_t_fe3_null_and_inf_safety():
    """T-FE3: Verify no NaN, no Inf, and proper 0 fill on inactive/quiet weeks."""
    spine = _make_synthetic_spine()
    raw_events = _make_base_raw_events()

    df_features = build_repo_week_features(
        raw_events=raw_events,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
    )

    # General safety validation
    validate_null_and_inf_safety(df_features)

    # Inactive week check: repo-alpha in week 3 (2022-01-17) has 0 events
    alpha_w3 = df_features.filter(
        (pl.col("repo_key") == "org/repo-alpha")
        & (pl.col("week_start_date") == date(2022, 1, 17))
    )
    assert alpha_w3.height == 1

    # Check counts are 0
    assert alpha_w3["fe_total_events_cnt"][0] == 0
    assert alpha_w3["cnt_pull_request_opened_event"][0] == 0
    assert alpha_w3["cnt_push_event"][0] == 0
    assert alpha_w3["unique_human_actors_cnt"][0] == 0
    assert alpha_w3["unique_bot_actors_cnt"][0] == 0
    assert alpha_w3["active_days_in_week"][0] == 0

    # Check ratios and proportions are 0.0
    assert alpha_w3["ratio_pr_throughput"][0] == 0.0
    assert alpha_w3["bot_event_ratio"][0] == 0.0
    assert alpha_w3["actor_hhi"][0] == 0.0
    assert alpha_w3["top1_actor_event_share"][0] == 0.0
    assert alpha_w3["prop_large_pr_opened"][0] == 0.0

    # Check activity flags are 0
    assert alpha_w3["has_pr_activity_wk"][0] == 0
    assert alpha_w3["has_human_activity_wk"][0] == 0
    assert alpha_w3["has_push_activity_wk"][0] == 0

    # Check that all 40 raw native columns are 0 in inactive week
    for col in TIER_1_RAW_NATIVE_COLS:
        assert alpha_w3[col][0] == 0, f"Raw column '{col}' is not 0 in inactive week"

    # Check conditional distribution stats are null
    assert alpha_w3["mean_additions_opened"][0] is None
    assert alpha_w3["median_churn_opened"][0] is None
    assert alpha_w3["std_additions_opened"][0] is None
    assert alpha_w3["title_len_mean"][0] is None


def test_t_fe4_progressive_feature_tiers():
    """T-FE4: Verify progressive feature tiers (raw_only, domain, full) partition cleanly."""
    # 1. Verify tiers are mutually exclusive
    s1 = set(TIER_1_RAW_NATIVE_COLS)
    s2 = set(TIER_2_DOMAIN_ENGINEERED_COLS)
    s3 = set(TIER_3_CAUSAL_TEMPORAL_COLS)
    assert s1.isdisjoint(s2)
    assert s1.isdisjoint(s3)
    assert s2.isdisjoint(s3)

    # 2. Verify raw_only contains zero engineered ratios, proportions, churn, or rolling features
    for col in TIER_1_RAW_NATIVE_COLS:
        assert not col.startswith("prop_")
        assert not col.startswith("ratio_")
        assert "churn" not in col
        assert "rolling" not in col
        assert "diff_1w" not in col
        assert "hhi" not in col
        assert "bot" not in col

    spine = _make_synthetic_spine()
    raw_events = _make_base_raw_events()

    df_raw_only = build_repo_week_features(
        raw_events=raw_events,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
        feature_tier="raw_only",
    )
    df_full = build_repo_week_features(
        raw_events=raw_events,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
        feature_tier="full",
    )

    # Assert exact tier properties
    assert len(TIER_1_RAW_NATIVE_COLS) == 40
    assert df_raw_only.shape == (spine.height, 46)
    assert set(TIER_1_RAW_NATIVE_COLS) == set(RAW_43_COLUMNS) - {"repo_name", "created_at", "date"}

    assert df_raw_only.columns == list(CANONICAL_SPINE_COLS) + list(TIER_1_RAW_NATIVE_COLS)
    assert select_feature_tier(df_full, tier="raw_only").equals(df_raw_only)


def test_all_43_raw_columns_mapped_and_aggregated():
    """Verify that all 43 raw columns in ClickHouse / interim parquets are mapped and aggregated into Tier 1."""
    # 1. Coverage map keys must match EXPORT_COLUMNS (43 columns) 100%
    assert set(RAW_43_COLUMNS_COVERAGE_MAP.keys()) == set(EXPORT_COLUMNS) == set(RAW_43_COLUMNS)
    assert len(RAW_43_COLUMNS_COVERAGE_MAP) == 43

    # 2. Every mapped feature column must exist in either CANONICAL_SPINE_COLS or TIER_1_RAW_NATIVE_COLS
    valid_cols = set(CANONICAL_SPINE_COLS) | set(TIER_1_RAW_NATIVE_COLS)
    for raw_col, feat_cols in RAW_43_COLUMNS_COVERAGE_MAP.items():
        assert len(feat_cols) > 0, f"Raw column '{raw_col}' has no mapped feature columns"
        for fc in feat_cols:
            assert fc in valid_cols, f"Mapped feature '{fc}' for raw column '{raw_col}' is missing from Tier 1 / Spine"

    # 3. Verify on generated DataFrame
    spine = _make_synthetic_spine()
    raw_events = _make_base_raw_events()
    df_raw_only = build_repo_week_features(
        raw_events=raw_events,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
        feature_tier="raw_only",
    )

    df_cols = set(df_raw_only.columns)
    for raw_col, feat_cols in RAW_43_COLUMNS_COVERAGE_MAP.items():
        for fc in feat_cols:
            assert fc in df_cols, f"Feature column '{fc}' from raw '{raw_col}' not found in df_raw_only"


def test_raw_only_aggregation_logic_and_leakage_safety():
    """Verify specific aggregation values and anti-leakage filters for 40 raw-only columns."""
    spine = _make_synthetic_spine()
    raw_events = _make_base_raw_events()
    df_raw = build_repo_week_features(
        raw_events=raw_events,
        df_targets=spine,
        window_start=date(2022, 1, 3),
        window_end=date(2022, 1, 31),
        expected_rows=spine.height,
        feature_tier="raw_only",
    )

    # Week 1: org/repo-alpha (opened PR + PushEvent)
    w1 = df_raw.filter(
        (pl.col("repo_key") == "org/repo-alpha")
        & (pl.col("week_start_date") == date(2022, 1, 3))
    )
    assert w1.height == 1
    assert w1["commits"][0] == 3
    assert w1["additions"][0] == 150
    assert w1["deletions"][0] == 50
    assert w1["changed_files"][0] == 4
    assert w1["comments"][0] == 2
    assert w1["review_comments"][0] == 1
    assert w1["push_size"][0] == 2
    assert w1["push_distinct_size"][0] == 2
    # merged must be 0 because action == 'opened', preventing snapshot leakage
    assert w1["merged"][0] == 0
    assert w1["maintainer_can_modify"][0] == 1
    assert w1["locked"][0] == 0
    assert w1["actor_login"][0] == 1  # alice
    assert w1["creator_user_login"][0] == 1  # alice
    assert w1["merged_by"][0] == 0  # not closed, merged_by is masked to None
    assert w1["number"][0] == 1  # 101 (>0)
    assert w1["comment_id"][0] == 0  # 0 is filtered out
    assert w1["title"][0] == len("Initial PR title")  # 16 chars
    assert w1["body"][0] == len("Initial PR description text")  # 27 chars
    assert w1["labels"][0] == 1
    assert w1["assignee"][0] == 1
    assert w1["assignees"][0] == 1
    assert w1["requested_reviewers"][0] == 1
    assert w1["requested_teams"][0] == 1
    assert w1["event_type"][0] == 2  # 2 events
    assert w1["action"][0] == 1  # 1 valid action ('opened')

    # Week 4: org/repo-alpha (closed and merged PR)
    w4 = df_raw.filter(
        (pl.col("repo_key") == "org/repo-alpha")
        & (pl.col("week_start_date") == date(2022, 1, 24))
    )
    assert w4["merged"][0] == 1  # action == 'closed' and merged == True
    assert w4["merged_at"][0] == 1
    assert w4["closed_at"][0] == 1
    assert w4["merged_by"][0] == 1  # charlie
    assert w4["state"][0] == 1  # 'closed'


@pytest.mark.skipif(
    not Path("notebooks/data/processed/target_pipeline/repo_week_targets.parquet").exists(),
    reason="Full targets parquet file not available for integration test",
)
def test_full_real_targets_alignment():
    """Integration test against actual 85,255 row targets parquet."""
    targets_path = Path("notebooks/data/processed/target_pipeline/repo_week_targets.parquet")
    df_targets = pl.read_parquet(targets_path)
    assert df_targets.height == 85_255
    validate_spine_alignment(df_targets, df_targets, expected_rows=85_255)
