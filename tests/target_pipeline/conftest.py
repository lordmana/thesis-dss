"""Pytest fixtures for the target_pipeline test suite."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import polars as pl
import pytest

from software_team_performance.target_pipeline.config import PipelineConfig, TpsWeights
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    CLEANED_EVENTS_SCHEMA,
    GLOBAL_WEEK_SIGNALS_SCHEMA,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    RAW_REQUIRED_COLS,
    REPO_ALIAS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    WEEK_COVERAGE_SCHEMA,
)


@pytest.fixture
def small_cfg() -> PipelineConfig:
    """Standard 20-week pipeline configuration for unit and integration tests."""
    return PipelineConfig(
        window_start=date(2022, 1, 3),
        window_end=date(2022, 5, 16),
        m_min_hist=10,
    )


@pytest.fixture
def synthetic_week_coverage() -> pl.DataFrame:
    """20-week coverage table where week 10 (2022-03-07) is incomplete (100 hours)."""
    start_date = date(2022, 1, 3)
    weeks = [start_date + timedelta(days=7 * i) for i in range(20)]
    hours = [100 if w == date(2022, 3, 7) else 168 for w in weeks]
    return pl.DataFrame(
        {
            "week_start_date": weeks,
            "hours_present": [int(h) for h in hours],
        },
        schema=WEEK_COVERAGE_SCHEMA,
    )


@pytest.fixture
def synthetic_repo_alias() -> pl.DataFrame:
    """Repository alias mapping old/beta -> org/beta migrating on 2022-02-07."""
    return pl.DataFrame(
        {
            "alias_name": ["old/beta"],
            "canonical_name": ["org/beta"],
            "migrated_at": [date(2022, 2, 7)],
        },
        schema=REPO_ALIAS_SCHEMA,
    )


@pytest.fixture
def synthetic_raw_events() -> pl.DataFrame:
    """Synthetic raw events covering all major pipeline edge cases.

    Covers:
    - org/alpha across weeks 1..20
    - old/beta (weeks 1..5) and org/beta (weeks 6..20)
    - org/gamma starting week 5
    - org/excluded (in excluded repo list)
    - cross-week PR merge (opened W02, merged W04)
    - duplicate event records
    - missing merged_at when merged=True
    - bot actor reviews
    - invalid comments (short/placeholder) vs valid comments
    """
    rows: list[dict[str, Any]] = []

    def make_event(
        repo_name: str,
        event_type: str,
        created_at: str,
        *,
        action: str | None = None,
        actor_login: str | None = "alice",
        creator_user_login: str | None = "alice",
        number: int | None = None,
        comment_id: int | None = None,
        author_association: str | None = "MEMBER",
        merged: bool | None = False,
        merged_at: str | None = None,
        closed_at: str | None = None,
        merged_by: str | None = None,
        review_state: str | None = None,
        ref: str | None = "refs/heads/main",
        head_ref: str | None = "refs/heads/feature-1",
        title: str | None = "Feature update",
        body: str | None = "Detailed description of PR changes.",
    ) -> dict[str, Any]:
        return {
            "repo_name": repo_name,
            "event_type": event_type,
            "actor_login": actor_login,
            "created_at": created_at,
            "date": created_at[:10],
            "action": action,
            "number": number,
            "comment_id": comment_id,
            "creator_user_login": creator_user_login,
            "author_association": author_association,
            "merged": merged,
            "merged_at": merged_at,
            "closed_at": closed_at,
            "merged_by": merged_by,
            "review_state": review_state,
            "ref": ref,
            "head_ref": head_ref,
            "title": title,
            "body": body,
        }

    # 1. org/alpha events
    # W01 (2022-01-03): PR #1 opened, reviewed, merged
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestEvent",
            "2022-01-03 10:00:00",
            action="opened",
            number=1,
            title="feat: init alpha",
            body="Initial release",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestReviewEvent",
            "2022-01-04 11:00:00",
            action="created",
            number=1,
            actor_login="bob",
            review_state="approved",
            body="Looks great!",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestEvent",
            "2022-01-05 12:00:00",
            action="closed",
            number=1,
            merged=True,
            merged_at="2022-01-05 12:00:00",
            closed_at="2022-01-05 12:00:00",
            merged_by="alice",
        )
    )

    # W02 (2022-01-10): PR #2 opened
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestEvent",
            "2022-01-10 09:00:00",
            action="opened",
            number=2,
            title="fix: connection bug",
            body="Fix database connection retry",
        )
    )
    # Duplicate event for PR #2 opened (tests deduplication)
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestEvent",
            "2022-01-10 09:00:01",
            action="opened",
            number=2,
            title="fix: connection bug",
            body="Fix database connection retry",
        )
    )

    # Cross-week PR merge: PR #2 merged in W04 (2022-01-25) while created in W02
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestEvent",
            "2022-01-11 10:00:00",
            action="closed",
            number=2,
            merged=True,
            merged_at="2022-01-25 15:00:00",
            closed_at="2022-01-25 15:00:00",
            merged_by="alice",
        )
    )

    # W03 (2022-01-17): PR #3 closed with merged=True but empty merged_at (missing merged_at)
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestEvent",
            "2022-01-18 10:00:00",
            action="closed",
            number=3,
            merged=True,
            merged_at="",
            closed_at="2022-01-18 10:00:00",
            title="missing merged_at",
        )
    )

    # W03: Bot actor review
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestReviewEvent",
            "2022-01-19 14:00:00",
            action="created",
            number=2,
            actor_login="dependabot[bot]",
            review_state="approved",
            body="Automated dependency review by dependabot.",
        )
    )

    # W03: Review comments (placeholder, empty-after-strip, and valid)
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestReviewCommentEvent",
            "2022-01-19 15:00:00",
            action="created",
            number=2,
            comment_id=101,
            body="ok",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestReviewCommentEvent",
            "2022-01-19 15:01:00",
            action="created",
            number=2,
            comment_id=102,
            body="<!-- comment placeholder -->",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "PullRequestReviewCommentEvent",
            "2022-01-19 15:02:00",
            action="created",
            number=2,
            comment_id=103,
            body="Please consider refactoring this loop to use vectorization.",
        )
    )

    # W03-W04: Issue lifecycle (opened, closed, reopened)
    rows.append(
        make_event(
            "org/alpha",
            "IssuesEvent",
            "2022-01-20 10:00:00",
            action="opened",
            number=10,
            actor_login="carol",
            creator_user_login="carol",
            title="Performance issue",
            body="High CPU utilization under load",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "IssuesEvent",
            "2022-01-21 16:00:00",
            action="closed",
            number=10,
            actor_login="carol",
            closed_at="2022-01-21 16:00:00",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "IssuesEvent",
            "2022-01-24 11:00:00",
            action="reopened",
            number=10,
            actor_login="carol",
        )
    )

    # Remaining weeks for org/alpha (W05..W20) to ensure full tenure
    for w_idx in range(4, 20):
        w_monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        w_time = f"{w_monday.isoformat()} 10:00:00"
        pr_num = 100 + w_idx
        rows.append(
            make_event(
                "org/alpha",
                "PullRequestEvent",
                w_time,
                action="opened",
                number=pr_num,
                title=f"W{w_idx+1} PR",
                body="Regular sprint work and features",
            )
        )
        rows.append(
            make_event(
                "org/alpha",
                "PullRequestEvent",
                w_time,
                action="closed",
                number=pr_num,
                merged=True,
                merged_at=w_time,
                closed_at=w_time,
            )
        )

    # 2. old/beta (W01..W05) and org/beta (W06..W20)
    for w_idx in range(5):
        w_monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        w_time = f"{w_monday.isoformat()} 11:00:00"
        pr_num = 200 + w_idx
        rows.append(
            make_event(
                "old/beta",
                "PullRequestEvent",
                w_time,
                action="opened",
                number=pr_num,
                title=f"Beta W{w_idx+1}",
                body="Old beta repo development",
            )
        )
        rows.append(
            make_event(
                "old/beta",
                "PullRequestEvent",
                w_time,
                action="closed",
                number=pr_num,
                merged=True,
                merged_at=w_time,
                closed_at=w_time,
            )
        )

    for w_idx in range(5, 20):
        w_monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        w_time = f"{w_monday.isoformat()} 11:00:00"
        pr_num = 200 + w_idx
        rows.append(
            make_event(
                "org/beta",
                "PullRequestEvent",
                w_time,
                action="opened",
                number=pr_num,
                title=f"Beta W{w_idx+1}",
                body="Migrated beta repo development",
            )
        )
        rows.append(
            make_event(
                "org/beta",
                "PullRequestEvent",
                w_time,
                action="closed",
                number=pr_num,
                merged=True,
                merged_at=w_time,
                closed_at=w_time,
            )
        )

    # 3. org/gamma (starting W05 = 2022-01-31)
    for w_idx in range(4, 20):
        w_monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        w_time = f"{w_monday.isoformat()} 12:00:00"
        pr_num = 300 + w_idx
        rows.append(
            make_event(
                "org/gamma",
                "PullRequestEvent",
                w_time,
                action="opened",
                number=pr_num,
                title=f"Gamma W{w_idx+1}",
                body="Gamma repository feature implementation",
            )
        )
        rows.append(
            make_event(
                "org/gamma",
                "PullRequestEvent",
                w_time,
                action="closed",
                number=pr_num,
                merged=True,
                merged_at=w_time,
                closed_at=w_time,
            )
        )

    # 4. org/excluded (in excluded repos list)
    rows.append(
        make_event(
            "org/excluded",
            "PullRequestEvent",
            "2022-01-12 10:00:00",
            action="opened",
            number=999,
            title="Excluded PR",
            body="This repository is marked as excluded",
        )
    )

    raw_schema: dict[str, pl.DataType] = {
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
        "review_state": pl.String,
        "ref": pl.String,
        "head_ref": pl.String,
        "title": pl.String,
        "body": pl.String,
    }
    return pl.DataFrame(rows, schema=raw_schema)


@pytest.fixture
def synthetic_cleaned_events() -> pl.DataFrame:
    """Synthetic cleaned events adhering exactly to CLEANED_EVENTS_SCHEMA."""
    events = [
        {
            "repo_key": "org/alpha",
            "repo_name": "org/alpha",
            "event_type": "PullRequestEvent",
            "action": "opened",
            "actor_login": "alice",
            "creator_user_login": "alice",
            "merged_by": None,
            "author_association": "MEMBER",
            "created_at": datetime(2022, 1, 3, 10, 0, 0, tzinfo=timezone.utc),
            "merged_at": None,
            "closed_at": None,
            "week_start_date": date(2022, 1, 3),
            "merged_week_start_date": None,
            "number": 1,
            "comment_id": None,
            "merged": 0,
            "review_state": None,
            "actor_bot_level": "none",
            "creator_bot_level": "none",
            "automation_branch": False,
            "automation_template": False,
            "is_valid_comment": False,
            "event_id": None,
        },
        {
            "repo_key": "org/alpha",
            "repo_name": "org/alpha",
            "event_type": "PullRequestReviewEvent",
            "action": "created",
            "actor_login": "bob",
            "creator_user_login": "alice",
            "merged_by": None,
            "author_association": "COLLABORATOR",
            "created_at": datetime(2022, 1, 4, 11, 0, 0, tzinfo=timezone.utc),
            "merged_at": None,
            "closed_at": None,
            "week_start_date": date(2022, 1, 3),
            "merged_week_start_date": None,
            "number": 1,
            "comment_id": None,
            "merged": 0,
            "review_state": "approved",
            "actor_bot_level": "none",
            "creator_bot_level": "none",
            "automation_branch": False,
            "automation_template": False,
            "is_valid_comment": False,
            "event_id": None,
        },
        {
            "repo_key": "org/alpha",
            "repo_name": "org/alpha",
            "event_type": "PullRequestEvent",
            "action": "closed",
            "actor_login": "alice",
            "creator_user_login": "alice",
            "merged_by": "alice",
            "author_association": "MEMBER",
            "created_at": datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
            "merged_at": datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
            "closed_at": datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
            "week_start_date": date(2022, 1, 3),
            "merged_week_start_date": date(2022, 1, 3),
            "number": 1,
            "comment_id": None,
            "merged": 1,
            "review_state": None,
            "actor_bot_level": "none",
            "creator_bot_level": "none",
            "automation_branch": False,
            "automation_template": False,
            "is_valid_comment": False,
            "event_id": None,
        },
        {
            "repo_key": "org/beta",
            "repo_name": "org/beta",
            "event_type": "PullRequestEvent",
            "action": "opened",
            "actor_login": "bob",
            "creator_user_login": "bob",
            "merged_by": None,
            "author_association": "MEMBER",
            "created_at": datetime(2022, 2, 7, 10, 0, 0, tzinfo=timezone.utc),
            "merged_at": None,
            "closed_at": None,
            "week_start_date": date(2022, 2, 7),
            "merged_week_start_date": None,
            "number": 20,
            "comment_id": None,
            "merged": 0,
            "review_state": None,
            "actor_bot_level": "none",
            "creator_bot_level": "none",
            "automation_branch": False,
            "automation_template": False,
            "is_valid_comment": False,
            "event_id": None,
        },
        {
            "repo_key": "org/gamma",
            "repo_name": "org/gamma",
            "event_type": "PullRequestEvent",
            "action": "opened",
            "actor_login": "carol",
            "creator_user_login": "carol",
            "merged_by": None,
            "author_association": "MEMBER",
            "created_at": datetime(2022, 1, 31, 10, 0, 0, tzinfo=timezone.utc),
            "merged_at": None,
            "closed_at": None,
            "week_start_date": date(2022, 1, 31),
            "merged_week_start_date": None,
            "number": 30,
            "comment_id": None,
            "merged": 0,
            "review_state": None,
            "actor_bot_level": "none",
            "creator_bot_level": "none",
            "automation_branch": False,
            "automation_template": False,
            "is_valid_comment": False,
            "event_id": None,
        },
    ]
    return pl.DataFrame(events, schema=CLEANED_EVENTS_SCHEMA)


@pytest.fixture
def synthetic_repo_week_signals() -> pl.DataFrame:
    """Synthetic repo-week signals matching REPO_WEEK_SIGNALS_SCHEMA.

    Excludes incomplete week 10 (2022-03-07) as per specification REQ-CAL-04.
    """
    start_date = date(2022, 1, 3)
    all_weeks = [start_date + timedelta(days=7 * i) for i in range(20)]
    # Filter out week 10 (2022-03-07)
    valid_weeks = [w for w in all_weeks if w != date(2022, 3, 7)]

    rows: list[dict[str, Any]] = []

    # org/alpha: present all 19 valid weeks
    for w in valid_weeks:
        iso = w.isocalendar()
        rows.append(
            {
                "repo_key": "org/alpha",
                "repo_name": "org/alpha",
                "iso_year": iso.year,
                "iso_week": iso.week,
                "week_start_date": w,
                "hours_missing": 0,
                "pr_opened": 5,
                "pr_closed": 4,
                "pr_merged": 4,
                "issue_opened": 3,
                "issue_closed": 2,
                "issue_reopened": 0,
                "review_events": 5,
                "review_changes_requested": 1,
                "review_comments_valid": 10,
            }
        )

    # org/beta: present all 19 valid weeks (mapped from old/beta)
    for w in valid_weeks:
        iso = w.isocalendar()
        rows.append(
            {
                "repo_key": "org/beta",
                "repo_name": "org/beta",
                "iso_year": iso.year,
                "iso_week": iso.week,
                "week_start_date": w,
                "hours_missing": 0,
                "pr_opened": 4,
                "pr_closed": 3,
                "pr_merged": 3,
                "issue_opened": 2,
                "issue_closed": 2,
                "issue_reopened": 0,
                "review_events": 4,
                "review_changes_requested": 0,
                "review_comments_valid": 8,
            }
        )

    # org/gamma: starts W05 (2022-01-31), present for remaining valid weeks
    gamma_weeks = [w for w in valid_weeks if w >= date(2022, 1, 31)]
    for w in gamma_weeks:
        iso = w.isocalendar()
        rows.append(
            {
                "repo_key": "org/gamma",
                "repo_name": "org/gamma",
                "iso_year": iso.year,
                "iso_week": iso.week,
                "week_start_date": w,
                "hours_missing": 0,
                "pr_opened": 6,
                "pr_closed": 5,
                "pr_merged": 5,
                "issue_opened": 4,
                "issue_closed": 3,
                "issue_reopened": 1,
                "review_events": 6,
                "review_changes_requested": 2,
                "review_comments_valid": 12,
            }
        )

    return pl.DataFrame(rows, schema=REPO_WEEK_SIGNALS_SCHEMA)


@pytest.fixture
def synthetic_global_week_signals() -> pl.DataFrame:
    """Synthetic global-week signals matching GLOBAL_WEEK_SIGNALS_SCHEMA.

    Week 10 (2022-03-07) is incomplete; eligible_repos and all 9 signals are null.
    """
    start_date = date(2022, 1, 3)
    all_weeks = [start_date + timedelta(days=7 * i) for i in range(20)]

    rows: list[dict[str, Any]] = []
    for w in all_weeks:
        iso = w.isocalendar()
        if w == date(2022, 3, 7):
            # Incomplete week: null signals and eligible_repos
            rows.append(
                {
                    "iso_year": iso.year,
                    "iso_week": iso.week,
                    "week_start_date": w,
                    "hours_missing": 68,
                    "coverage_status": "incomplete",
                    "eligible_repos": None,
                    "pr_opened": None,
                    "pr_closed": None,
                    "pr_merged": None,
                    "issue_opened": None,
                    "issue_closed": None,
                    "issue_reopened": None,
                    "review_events": None,
                    "review_changes_requested": None,
                    "review_comments_valid": None,
                }
            )
        else:
            n_repos = 3 if w >= date(2022, 1, 31) else 2
            gamma_contrib = 1 if w >= date(2022, 1, 31) else 0
            rows.append(
                {
                    "iso_year": iso.year,
                    "iso_week": iso.week,
                    "week_start_date": w,
                    "hours_missing": 0,
                    "coverage_status": "complete",
                    "eligible_repos": n_repos,
                    "pr_opened": 5 + 4 + (6 if gamma_contrib else 0),
                    "pr_closed": 4 + 3 + (5 if gamma_contrib else 0),
                    "pr_merged": 4 + 3 + (5 if gamma_contrib else 0),
                    "issue_opened": 3 + 2 + (4 if gamma_contrib else 0),
                    "issue_closed": 2 + 2 + (3 if gamma_contrib else 0),
                    "issue_reopened": 0 + 0 + (1 if gamma_contrib else 0),
                    "review_events": 5 + 4 + (6 if gamma_contrib else 0),
                    "review_changes_requested": 1 + 0 + (2 if gamma_contrib else 0),
                    "review_comments_valid": 10 + 8 + (12 if gamma_contrib else 0),
                }
            )

    return pl.DataFrame(rows, schema=GLOBAL_WEEK_SIGNALS_SCHEMA)


@pytest.fixture
def synthetic_repo_week_targets(synthetic_repo_week_signals: pl.DataFrame) -> pl.DataFrame:
    """Synthetic repo-week targets matching REPO_WEEK_TARGETS_SCHEMA."""
    # Add next_week_start_date and target columns to synthetic_repo_week_signals
    df = synthetic_repo_week_signals.with_columns(
        (pl.col("week_start_date") + pl.duration(days=7)).alias("next_week_start_date"),
        pl.lit(4, dtype=pl.Int64).alias("target_pr_merged_next_wk"),
        pl.lit(0.75, dtype=pl.Float64).alias("target_composite_tps_next_wk"),
        pl.lit(1, dtype=pl.Int8).alias("target_composite_class_next_wk"),
        pl.lit(0.80, dtype=pl.Float64).alias("target_quality_norm_next_wk"),
        pl.lit(0.20, dtype=pl.Float64).alias("target_rework_norm_next_wk"),
        pl.lit(0.10, dtype=pl.Float64).alias("target_inflow_pressure_norm_next_wk"),
    )
    # Select columns in exact order required by REPO_WEEK_TARGETS_SCHEMA
    return df.select(list(REPO_WEEK_TARGETS_SCHEMA.keys()))


@pytest.fixture
def synthetic_global_week_targets(synthetic_global_week_signals: pl.DataFrame) -> pl.DataFrame:
    """Synthetic global-week targets matching GLOBAL_WEEK_TARGETS_SCHEMA."""
    df = synthetic_global_week_signals.with_columns(
        (pl.col("week_start_date") + pl.duration(days=7)).alias("next_week_start_date"),
        pl.when(pl.col("coverage_status") == "complete")
        .then(pl.lit(12, dtype=pl.Int64))
        .otherwise(None)
        .alias("target_pr_merged_next_wk"),
        pl.when(pl.col("coverage_status") == "complete")
        .then(pl.lit(4.0, dtype=pl.Float64))
        .otherwise(None)
        .alias("target_pr_merged_per_repo_next_wk"),
        pl.when(pl.col("coverage_status") == "complete")
        .then(pl.lit(0.72, dtype=pl.Float64))
        .otherwise(None)
        .alias("target_composite_tps_next_wk"),
        pl.when(pl.col("coverage_status") == "complete")
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(None)
        .alias("target_composite_class_next_wk"),
        pl.when(pl.col("coverage_status") == "complete")
        .then(pl.lit(0.78, dtype=pl.Float64))
        .otherwise(None)
        .alias("target_quality_norm_next_wk"),
        pl.when(pl.col("coverage_status") == "complete")
        .then(pl.lit(0.22, dtype=pl.Float64))
        .otherwise(None)
        .alias("target_rework_norm_next_wk"),
        pl.when(pl.col("coverage_status") == "complete")
        .then(pl.lit(0.12, dtype=pl.Float64))
        .otherwise(None)
        .alias("target_inflow_pressure_norm_next_wk"),
    )
    return df.select(list(GLOBAL_WEEK_TARGETS_SCHEMA.keys()))
