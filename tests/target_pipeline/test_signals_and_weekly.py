"""Comprehensive test suite for Step 2: Signals, Calendar, and Weekly Aggregation."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import polars as pl
import pytest

from software_team_performance.target_pipeline.calendar import (
    build_repo_week_frame,
    build_week_coverage,
    build_week_spine,
)
from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    CLEANED_EVENTS_SCHEMA,
    GLOBAL_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
    SIGNAL_EVENTS_SCHEMA,
    PipelineContractError,
    assert_exact_schema,
)
from software_team_performance.target_pipeline.signals import (
    count_weekly_signals,
    extract_signal_events,
)
from software_team_performance.target_pipeline.weekly import (
    extract_weekly_atomic_signals,
)


@pytest.fixture
def sample_cleaned_events_df() -> pl.DataFrame:
    """Rich set of cleaned events covering all 9 signals, deduplication, bot levels, and tenure."""
    # Repos: org/alpha (W01-W20), org/beta (W01-W20), org/gamma (W05-W20)
    rows: list[dict] = []

    def make_event(
        repo_key: str,
        repo_name: str,
        event_type: str,
        action: str,
        created_at: datetime,
        *,
        actor_login: str = "alice",
        creator_user_login: str = "alice",
        merged_by: str | None = None,
        author_association: str = "MEMBER",
        merged_at: datetime | None = None,
        closed_at: datetime | None = None,
        number: int | None = None,
        comment_id: int | None = None,
        merged: int = 0,
        review_state: str | None = None,
        actor_bot_level: str = "none",
        creator_bot_level: str = "none",
        automation_branch: bool = False,
        automation_template: bool = False,
        is_valid_comment: bool = False,
        event_id: str | None = None,
    ) -> dict:
        week_start = created_at.date() - timedelta(days=created_at.date().weekday())
        merged_week_start = (
            (merged_at.date() - timedelta(days=merged_at.date().weekday()))
            if merged_at is not None
            else None
        )
        return {
            "repo_key": repo_key,
            "repo_name": repo_name,
            "event_type": event_type,
            "action": action,
            "actor_login": actor_login,
            "creator_user_login": creator_user_login,
            "merged_by": merged_by,
            "author_association": author_association,
            "created_at": created_at,
            "merged_at": merged_at,
            "closed_at": closed_at,
            "week_start_date": week_start,
            "merged_week_start_date": merged_week_start,
            "number": number,
            "comment_id": comment_id,
            "merged": merged,
            "review_state": review_state,
            "actor_bot_level": actor_bot_level,
            "creator_bot_level": creator_bot_level,
            "automation_branch": automation_branch,
            "automation_template": automation_template,
            "is_valid_comment": is_valid_comment,
            "event_id": event_id,
        }

    # 1. org/alpha:
    # W01 (2022-01-03): PR #1 opened, reviewed, merged
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestEvent",
            "opened",
            datetime(2022, 1, 3, 10, 0, 0, tzinfo=timezone.utc),
            number=1,
            creator_bot_level="none",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestReviewEvent",
            "created",
            datetime(2022, 1, 4, 11, 0, 0, tzinfo=timezone.utc),
            number=1,
            actor_login="bob",
            actor_bot_level="none",
            review_state="approved",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestEvent",
            "closed",
            datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
            number=1,
            merged=1,
            merged_at=datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
            closed_at=datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
            actor_bot_level="none",
        )
    )

    # W02 (2022-01-10): PR #2 opened, duplicate opened event (T5 deduplication)
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestEvent",
            "opened",
            datetime(2022, 1, 10, 9, 0, 0, tzinfo=timezone.utc),
            number=2,
            creator_bot_level="none",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestEvent",
            "opened",
            datetime(2022, 1, 10, 9, 0, 1, tzinfo=timezone.utc),
            number=2,
            creator_bot_level="none",
        )
    )

    # T4: Cross-week merge: PR #2 created in W02, closed & merged in W04 (2022-01-25)
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestEvent",
            "closed",
            datetime(2022, 1, 11, 10, 0, 0, tzinfo=timezone.utc),
            number=2,
            merged=1,
            merged_at=datetime(2022, 1, 25, 15, 0, 0, tzinfo=timezone.utc),
            closed_at=datetime(2022, 1, 25, 15, 0, 0, tzinfo=timezone.utc),
            actor_bot_level="none",
        )
    )

    # T4: PR #3 closed with merged=1 but missing merged_at
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestEvent",
            "closed",
            datetime(2022, 1, 18, 10, 0, 0, tzinfo=timezone.utc),
            number=3,
            merged=1,
            merged_at=None,
            closed_at=datetime(2022, 1, 18, 10, 0, 0, tzinfo=timezone.utc),
            actor_bot_level="none",
        )
    )

    # W03: Bot review event (bot_level == "confirmed")
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestReviewEvent",
            "created",
            datetime(2022, 1, 19, 14, 0, 0, tzinfo=timezone.utc),
            number=2,
            actor_login="dependabot[bot]",
            actor_bot_level="confirmed",
            review_state="approved",
        )
    )

    # W03: Review comments (one invalid placeholder, one valid)
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestReviewCommentEvent",
            "created",
            datetime(2022, 1, 19, 15, 0, 0, tzinfo=timezone.utc),
            number=2,
            comment_id=101,
            is_valid_comment=False,
            actor_bot_level="none",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestReviewCommentEvent",
            "created",
            datetime(2022, 1, 19, 15, 1, 0, tzinfo=timezone.utc),
            number=2,
            comment_id=102,
            is_valid_comment=True,
            actor_bot_level="none",
        )
    )

    # W03-W04: Issue opened, closed, reopened
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "IssuesEvent",
            "opened",
            datetime(2022, 1, 20, 10, 0, 0, tzinfo=timezone.utc),
            number=10,
            creator_bot_level="none",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "IssuesEvent",
            "closed",
            datetime(2022, 1, 21, 16, 0, 0, tzinfo=timezone.utc),
            number=10,
            actor_bot_level="none",
        )
    )
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "IssuesEvent",
            "reopened",
            datetime(2022, 1, 24, 11, 0, 0, tzinfo=timezone.utc),
            number=10,
            actor_bot_level="none",
        )
    )

    # W03: Review changes requested
    rows.append(
        make_event(
            "org/alpha",
            "org/alpha",
            "PullRequestReviewEvent",
            "created",
            datetime(2022, 1, 21, 11, 0, 0, tzinfo=timezone.utc),
            number=2,
            actor_login="charlie",
            actor_bot_level="none",
            review_state="changes_requested",
        )
    )

    # Additional events for org/alpha to extend tenure through W20
    for w_idx in range(4, 20):
        monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        dt = datetime(monday.year, monday.month, monday.day, 10, 0, 0, tzinfo=timezone.utc)
        rows.append(
            make_event(
                "org/alpha",
                "org/alpha",
                "PullRequestEvent",
                "opened",
                dt,
                number=100 + w_idx,
            )
        )

    # 2. org/beta (aliased from old/beta in early weeks, latest name org/beta)
    for w_idx in range(5):
        monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        dt = datetime(monday.year, monday.month, monday.day, 11, 0, 0, tzinfo=timezone.utc)
        rows.append(
            make_event(
                "org/beta",
                "old/beta",
                "PullRequestEvent",
                "opened",
                dt,
                number=200 + w_idx,
            )
        )
    for w_idx in range(5, 20):
        monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        dt = datetime(monday.year, monday.month, monday.day, 11, 0, 0, tzinfo=timezone.utc)
        rows.append(
            make_event(
                "org/beta",
                "org/beta",
                "PullRequestEvent",
                "opened",
                dt,
                number=200 + w_idx,
            )
        )

    # 3. org/gamma (starts W05: 2022-01-31)
    for w_idx in range(4, 20):
        monday = date(2022, 1, 3) + timedelta(days=7 * w_idx)
        dt = datetime(monday.year, monday.month, monday.day, 12, 0, 0, tzinfo=timezone.utc)
        rows.append(
            make_event(
                "org/gamma",
                "org/gamma",
                "PullRequestEvent",
                "opened",
                dt,
                number=300 + w_idx,
            )
        )

    schema = {
        "repo_key": pl.String,
        "repo_name": pl.String,
        "event_type": pl.String,
        "action": pl.String,
        "actor_login": pl.String,
        "creator_user_login": pl.String,
        "merged_by": pl.String,
        "author_association": pl.String,
        "created_at": pl.Datetime("us", "UTC"),
        "merged_at": pl.Datetime("us", "UTC"),
        "closed_at": pl.Datetime("us", "UTC"),
        "week_start_date": pl.Date,
        "merged_week_start_date": pl.Date,
        "number": pl.Int64,
        "comment_id": pl.Int64,
        "merged": pl.Int8,
        "review_state": pl.String,
        "actor_bot_level": pl.String,
        "creator_bot_level": pl.String,
        "automation_branch": pl.Boolean,
        "automation_template": pl.Boolean,
        "is_valid_comment": pl.Boolean,
        "event_id": pl.String,
    }

    return pl.DataFrame(rows, schema=schema)


# =============================================================================
# 1. TestWeekSpine
# =============================================================================
class TestWeekSpine:
    """Tests for build_week_spine generating Monday-start ISO calendar spine."""

    def test_default_spine_195_rows(self) -> None:
        cfg = PipelineConfig()
        spine = build_week_spine(cfg)
        assert spine.height == 195
        assert list(spine.columns) == ["iso_year", "iso_week", "week_start_date"]
        assert spine.schema["iso_year"] == pl.Int32
        assert spine.schema["iso_week"] == pl.Int8
        assert spine.schema["week_start_date"] == pl.Date
        assert spine["week_start_date"][0] == date(2022, 1, 3)
        assert spine["week_start_date"][-1] == date(2025, 9, 22)
        assert (spine["week_start_date"].dt.weekday() == 1).all()

    def test_small_cfg_spine_20_rows(self, small_cfg: PipelineConfig) -> None:
        spine = build_week_spine(small_cfg)
        assert spine.height == 20
        assert spine["week_start_date"][0] == date(2022, 1, 3)
        assert spine["week_start_date"][-1] == date(2022, 5, 16)
        assert (spine["week_start_date"].dt.weekday() == 1).all()


# =============================================================================
# 2. TestWeekCoverage
# =============================================================================
class TestWeekCoverage:
    """Tests for build_week_coverage contract validation, gap fill, and flags."""

    def test_coverage_schema_validation_failure(self, small_cfg: PipelineConfig) -> None:
        invalid_df = pl.DataFrame({"wrong_col": [1, 2]})
        with pytest.raises(PipelineContractError, match="Missing required column"):
            build_week_coverage(invalid_df, small_cfg)

    def test_coverage_non_monday_failure(self, small_cfg: PipelineConfig) -> None:
        # 2022-01-04 is Tuesday
        invalid_df = pl.DataFrame(
            {
                "week_start_date": [date(2022, 1, 4)],
                "hours_present": [168],
            },
            schema={"week_start_date": pl.Date, "hours_present": pl.Int16},
        )
        with pytest.raises(PipelineContractError, match="must be a Monday"):
            build_week_coverage(invalid_df, small_cfg)

    def test_coverage_duplicate_dates_failure(self, small_cfg: PipelineConfig) -> None:
        dup_df = pl.DataFrame(
            {
                "week_start_date": [date(2022, 1, 3), date(2022, 1, 3)],
                "hours_present": [168, 168],
            },
            schema={"week_start_date": pl.Date, "hours_present": pl.Int16},
        )
        with pytest.raises(PipelineContractError, match="duplicate week_start_date"):
            build_week_coverage(dup_df, small_cfg)

    def test_coverage_gap_fill(self, small_cfg: PipelineConfig) -> None:
        # Only provide 1 week in a 20-week window
        sparse_cov = pl.DataFrame(
            {
                "week_start_date": [date(2022, 1, 3)],
                "hours_present": [168],
            },
            schema={"week_start_date": pl.Date, "hours_present": pl.Int16},
        )
        df_cov, diag = build_week_coverage(sparse_cov, small_cfg)
        assert df_cov.height == 20
        assert diag["unobserved_weeks"] == 19
        assert diag["complete_weeks"] == 1
        assert diag["incomplete_weeks"] == 19

        # Unobserved weeks filled with 0 hours, missing 168
        w2 = df_cov.filter(pl.col("week_start_date") == date(2022, 1, 10))
        assert w2["hours_present"][0] == 0
        assert w2["hours_missing"][0] == 168
        assert w2["coverage_complete"][0] is False
        assert w2["coverage_status"][0] == "incomplete"

    def test_coverage_complete_flags(
        self, synthetic_week_coverage: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        df_cov, diag = build_week_coverage(synthetic_week_coverage, small_cfg)
        assert df_cov.height == 20
        assert diag["complete_weeks"] == 19
        assert diag["incomplete_weeks"] == 1
        assert diag["complete_weeks_168"] == 19
        assert diag["complete_weeks_165"] == 19
        assert diag["complete_weeks_156"] == 19

        w10 = df_cov.filter(pl.col("week_start_date") == date(2022, 3, 7))
        assert w10["hours_present"][0] == 100
        assert w10["hours_missing"][0] == 68
        assert w10["coverage_complete"][0] is False
        assert w10["coverage_status"][0] == "incomplete"


# =============================================================================
# 3. TestSignalExtraction
# =============================================================================
class TestSignalExtraction:
    """Tests for extract_signal_events (REQ-SIG-01..03, T4, T5)."""

    def test_signal_events_exact_schema(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        df_sig, diag = extract_signal_events(sample_cleaned_events_df, small_cfg)
        assert_exact_schema(df_sig, SIGNAL_EVENTS_SCHEMA, context="test_signal_events")
        assert df_sig.height > 0
        assert diag["total_signal_events"] == df_sig.height

    def test_pr_merged_attribution_w04_not_w02(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        """T4: PR opened W02, merged W04 -> pr_merged must attribute to W04."""
        df_sig, diag = extract_signal_events(sample_cleaned_events_df, small_cfg)
        merged_events = df_sig.filter(
            (pl.col("repo_key") == "org/alpha") & (pl.col("signal") == "pr_merged")
        )
        dates = merged_events["week_start_date"].to_list()
        assert date(2022, 1, 24) in dates  # W04
        assert diag["merged_week_differs_from_event_week_count"] >= 1

    def test_missing_merged_at_excluded(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        """T4: PR with merged==1 but null merged_at is excluded and counted in diagnostics."""
        _, diag = extract_signal_events(sample_cleaned_events_df, small_cfg)
        assert diag["merged_missing_merged_at_count"] == 1

    def test_cross_window_merge_excluded(self, small_cfg: PipelineConfig) -> None:
        """Merge event with merged_at outside window is excluded."""
        event = pl.DataFrame(
            {
                "repo_key": ["org/alpha"],
                "repo_name": ["org/alpha"],
                "event_type": ["PullRequestEvent"],
                "action": ["closed"],
                "actor_login": ["alice"],
                "creator_user_login": ["alice"],
                "merged_by": ["alice"],
                "author_association": ["MEMBER"],
                "created_at": [datetime(2022, 1, 3, 10, 0, 0, tzinfo=timezone.utc)],
                "merged_at": [datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)],
                "closed_at": [datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)],
                "week_start_date": [date(2022, 1, 3)],
                "merged_week_start_date": [date(2025, 12, 29)],
                "number": [99],
                "comment_id": [None],
                "merged": [1],
                "review_state": [None],
                "actor_bot_level": ["none"],
                "creator_bot_level": ["none"],
                "automation_branch": [False],
                "automation_template": [False],
                "is_valid_comment": [False],
                "event_id": [None],
            },
            schema=CLEANED_EVENTS_SCHEMA,
        )
        df_sig, diag = extract_signal_events(event, small_cfg)
        assert df_sig.filter(pl.col("signal") == "pr_merged").height == 0

    def test_pr_opened_deduplication(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        """T5: Duplicate PR opened events for PR #2 result in only 1 signal."""
        df_sig, _ = extract_signal_events(sample_cleaned_events_df, small_cfg)
        pr2_opened = df_sig.filter(
            (pl.col("repo_key") == "org/alpha")
            & (pl.col("signal") == "pr_opened")
            & (pl.col("week_start_date") == date(2022, 1, 10))
        )
        assert pr2_opened.height == 1

    def test_dedup_mode_approximate_vs_exact(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        """T5: Check dedup_mode is approximate when event_id is null, exact when present."""
        _, diag_approx = extract_signal_events(sample_cleaned_events_df, small_cfg)
        assert diag_approx["dedup_mode"] == "approximate"

        # Add event_id to events
        with_event_id = sample_cleaned_events_df.with_columns(
            pl.lit("evt_12345").alias("event_id")
        )
        _, diag_exact = extract_signal_events(with_event_id, small_cfg)
        assert diag_exact["dedup_mode"] == "exact"

    def test_comment_quality_filtering(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        """Verify invalid comments excluded from review_comments_valid and counted."""
        df_sig, diag = extract_signal_events(sample_cleaned_events_df, small_cfg)
        assert diag["review_comment_total_created"] == 2
        assert diag["review_comment_valid_count"] == 1
        assert diag["review_comment_invalid_pct"] == 50.0

        valid_comments = df_sig.filter(pl.col("signal") == "review_comments_valid")
        assert valid_comments.height == 1

    def test_bot_level_assignment(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        """Creator bot level for PR/issue opened, actor for reviews."""
        df_sig, _ = extract_signal_events(sample_cleaned_events_df, small_cfg)
        bot_reviews = df_sig.filter(
            (pl.col("signal") == "review_events") & (pl.col("bot_level") == "confirmed")
        )
        assert bot_reviews.height == 1

    def test_merge_conflicts_diagnostics(self, small_cfg: PipelineConfig) -> None:
        """Multiple distinct merged_at timestamps for same PR are counted in conflict count."""
        conflict_events = pl.DataFrame(
            {
                "repo_key": ["org/alpha", "org/alpha"],
                "repo_name": ["org/alpha", "org/alpha"],
                "event_type": ["PullRequestEvent", "PullRequestEvent"],
                "action": ["closed", "closed"],
                "actor_login": ["alice", "bob"],
                "creator_user_login": ["alice", "alice"],
                "merged_by": ["alice", "bob"],
                "author_association": ["MEMBER", "MEMBER"],
                "created_at": [
                    datetime(2022, 1, 3, 10, 0, 0, tzinfo=timezone.utc),
                    datetime(2022, 1, 3, 10, 0, 0, tzinfo=timezone.utc),
                ],
                "merged_at": [
                    datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
                    datetime(2022, 1, 6, 12, 0, 0, tzinfo=timezone.utc),
                ],
                "closed_at": [
                    datetime(2022, 1, 5, 12, 0, 0, tzinfo=timezone.utc),
                    datetime(2022, 1, 6, 12, 0, 0, tzinfo=timezone.utc),
                ],
                "week_start_date": [date(2022, 1, 3), date(2022, 1, 3)],
                "merged_week_start_date": [date(2022, 1, 3), date(2022, 1, 3)],
                "number": [42, 42],
                "comment_id": [None, None],
                "merged": [1, 1],
                "review_state": [None, None],
                "actor_bot_level": ["none", "none"],
                "creator_bot_level": ["none", "none"],
                "automation_branch": [False, False],
                "automation_template": [False, False],
                "is_valid_comment": [False, False],
                "event_id": [None, None],
            },
            schema=CLEANED_EVENTS_SCHEMA,
        )
        _, diag = extract_signal_events(conflict_events, small_cfg)
        assert diag["pr_merged_conflict_count"] == 1
        assert diag["unique_merged_prs"] == 1
        assert diag["raw_valid_merge_events"] == 2
        assert diag["pr_merge_dedup_inflation_pct"] == 100.0


# =============================================================================
# 4. TestWeeklySignalCounting
# =============================================================================
class TestWeeklySignalCounting:
    """Tests for count_weekly_signals bot filtering logic (REQ-SIG-04)."""

    def test_bot_review_filtering_baseline(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        df_sig, _ = extract_signal_events(sample_cleaned_events_df, small_cfg)
        counts = count_weekly_signals(df_sig, include_bots_in_reviews=False)
        w03_counts = counts.filter(
            (pl.col("repo_key") == "org/alpha")
            & (pl.col("week_start_date") == date(2022, 1, 17))
        )
        assert w03_counts.height == 1
        # In W03: 1 human review (changes_requested) + 1 bot review (approved).
        # Baseline excludes bot review, so review_events == 1
        assert w03_counts["review_events"][0] == 1

    def test_bot_review_inclusion_sensitivity(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        df_sig, _ = extract_signal_events(sample_cleaned_events_df, small_cfg)
        counts = count_weekly_signals(df_sig, include_bots_in_reviews=True)
        w03_counts = counts.filter(
            (pl.col("repo_key") == "org/alpha")
            & (pl.col("week_start_date") == date(2022, 1, 17))
        )
        assert w03_counts.height == 1
        # Sensitivity includes bot review, so review_events == 2
        assert w03_counts["review_events"][0] == 2

    def test_pr_issue_signals_unfiltered_by_bot(
        self, sample_cleaned_events_df: pl.DataFrame, small_cfg: PipelineConfig
    ) -> None:
        df_sig, _ = extract_signal_events(sample_cleaned_events_df, small_cfg)
        counts_false = count_weekly_signals(df_sig, include_bots_in_reviews=False)
        counts_true = count_weekly_signals(df_sig, include_bots_in_reviews=True)

        for sig in ["pr_opened", "pr_closed", "pr_merged", "issue_opened", "issue_closed", "issue_reopened"]:
            assert counts_false[sig].equals(counts_true[sig])

    def test_empty_signal_events(self) -> None:
        empty = pl.DataFrame(schema=SIGNAL_EVENTS_SCHEMA)
        counts = count_weekly_signals(empty)
        assert counts.height == 0
        assert "repo_key" in counts.columns
        for sig in ATOMIC_SIGNALS:
            assert sig in counts.columns


# =============================================================================
# 5. TestRepoWeekFrame
# =============================================================================
class TestRepoWeekFrame:
    """Tests for build_repo_week_frame (REQ-CAL-03, REQ-CAL-04, T3, T6)."""

    def test_incomplete_week_excluded(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T3: Incomplete week 10 (2022-03-07) MUST NOT exist in repo-week frame."""
        df_cov, _ = build_week_coverage(synthetic_week_coverage, small_cfg)
        repo_frame, _ = build_repo_week_frame(sample_cleaned_events_df, df_cov, small_cfg)

        w10 = repo_frame.filter(pl.col("week_start_date") == date(2022, 3, 7))
        assert w10.height == 0

    def test_repo_tenure_start(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T6: org/gamma first event is in W05 (2022-01-31), W01-W04 omitted."""
        df_cov, _ = build_week_coverage(synthetic_week_coverage, small_cfg)
        repo_frame, diag = build_repo_week_frame(sample_cleaned_events_df, df_cov, small_cfg)

        gamma_rows = repo_frame.filter(pl.col("repo_key") == "org/gamma")
        assert gamma_rows["week_start_date"].min() == date(2022, 1, 31)
        # 16 weeks total (W05..W20), minus incomplete W10 = 15 weeks
        assert gamma_rows.height == 15
        assert diag["repo_tenures"]["org/gamma"]["first_week"] == "2022-01-31"

    def test_alias_canonical_name(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T6: old/beta migrated to org/beta; canonical name 'org/beta' across all weeks."""
        df_cov, _ = build_week_coverage(synthetic_week_coverage, small_cfg)
        repo_frame, _ = build_repo_week_frame(sample_cleaned_events_df, df_cov, small_cfg)

        beta_rows = repo_frame.filter(pl.col("repo_key") == "org/beta")
        assert (beta_rows["repo_name"] == "org/beta").all()
        assert beta_rows.height == 19

    def test_dormancy_truncation(
        self,
        synthetic_week_coverage: pl.DataFrame,
    ) -> None:
        """Repo with >= D consecutive complete inactive weeks has tenure truncated."""
        # Active only in W01 and W02, dormant for W03..W20
        cfg = PipelineConfig(
            window_start=date(2022, 1, 3),
            window_end=date(2022, 5, 16),
            dormant_exit_weeks=3,
        )
        events = pl.DataFrame(
            {
                "repo_key": ["org/short", "org/short"],
                "repo_name": ["org/short", "org/short"],
                "event_type": ["PullRequestEvent", "PullRequestEvent"],
                "action": ["opened", "opened"],
                "actor_login": ["alice", "alice"],
                "creator_user_login": ["alice", "alice"],
                "merged_by": [None, None],
                "author_association": ["MEMBER", "MEMBER"],
                "created_at": [
                    datetime(2022, 1, 3, 10, 0, 0, tzinfo=timezone.utc),
                    datetime(2022, 1, 10, 10, 0, 0, tzinfo=timezone.utc),
                ],
                "merged_at": [None, None],
                "closed_at": [None, None],
                "week_start_date": [date(2022, 1, 3), date(2022, 1, 10)],
                "merged_week_start_date": [None, None],
                "number": [1, 2],
                "comment_id": [None, None],
                "merged": [0, 0],
                "review_state": [None, None],
                "actor_bot_level": ["none", "none"],
                "creator_bot_level": ["none", "none"],
                "automation_branch": [False, False],
                "automation_template": [False, False],
                "is_valid_comment": [False, False],
                "event_id": [None, None],
            },
            schema=CLEANED_EVENTS_SCHEMA,
        )
        df_cov, _ = build_week_coverage(synthetic_week_coverage, cfg)
        repo_frame, diag = build_repo_week_frame(events, df_cov, cfg)

        assert diag["dormant_truncated_repos_count"] == 1
        # Truncated before W03 (the start of consecutive 3 zero weeks W03, W04, W05)
        # So tenure ends at W02 (2022-01-10)
        assert repo_frame.height == 2
        assert repo_frame["week_start_date"].max() == date(2022, 1, 10)


# =============================================================================
# 6. TestExtractWeeklyAtomicSignals
# =============================================================================
class TestExtractWeeklyAtomicSignals:
    """End-to-end tests for extract_weekly_atomic_signals (REQ-CAL-05, T3)."""

    def test_repo_week_signals_exact_schema(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        repo_signals, _, _ = extract_weekly_atomic_signals(
            sample_cleaned_events_df, synthetic_week_coverage, small_cfg
        )
        assert_exact_schema(
            repo_signals,
            REPO_WEEK_SIGNALS_SCHEMA,
            context="test_repo_week_signals_schema",
        )

    def test_repo_week_signals_row_counts(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        repo_signals, _, _ = extract_weekly_atomic_signals(
            sample_cleaned_events_df, synthetic_week_coverage, small_cfg
        )
        counts = repo_signals["repo_key"].value_counts().to_dicts()
        count_map = {r["repo_key"]: r["count"] for r in counts}
        assert count_map["org/alpha"] == 19
        assert count_map["org/beta"] == 19
        assert count_map["org/gamma"] == 15

    def test_repo_week_signals_zero_fill(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        repo_signals, _, _ = extract_weekly_atomic_signals(
            sample_cleaned_events_df, synthetic_week_coverage, small_cfg
        )
        # Check that inactive weeks have 0 (Int64) and not null
        for sig in ATOMIC_SIGNALS:
            assert repo_signals[sig].is_not_null().all()
            assert repo_signals.schema[sig] == pl.Int64

    def test_global_week_signals_exact_schema(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        _, global_signals, _ = extract_weekly_atomic_signals(
            sample_cleaned_events_df, synthetic_week_coverage, small_cfg
        )
        assert_exact_schema(
            global_signals,
            GLOBAL_WEEK_SIGNALS_SCHEMA,
            context="test_global_week_signals_schema",
        )
        assert global_signals.height == 20

    def test_global_week_signals_incomplete_week_nulls(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T3: Incomplete week 10 has null eligible_repos and null signals (never 0)."""
        _, global_signals, _ = extract_weekly_atomic_signals(
            sample_cleaned_events_df, synthetic_week_coverage, small_cfg
        )
        w10 = global_signals.filter(pl.col("week_start_date") == date(2022, 3, 7))
        assert w10.height == 1
        assert w10["coverage_status"][0] == "incomplete"
        assert w10["eligible_repos"][0] is None
        for sig in ATOMIC_SIGNALS:
            assert w10[sig][0] is None

    def test_global_week_signals_complete_week_sums(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        repo_signals, global_signals, _ = extract_weekly_atomic_signals(
            sample_cleaned_events_df, synthetic_week_coverage, small_cfg
        )
        complete_globals = global_signals.filter(
            pl.col("coverage_status") == "complete"
        )
        assert complete_globals.height == 19
        assert complete_globals["eligible_repos"].is_not_null().all()

        # Check sum for W01
        w01_repo_sum = repo_signals.filter(
            pl.col("week_start_date") == date(2022, 1, 3)
        )["pr_opened"].sum()
        w01_global = global_signals.filter(
            pl.col("week_start_date") == date(2022, 1, 3)
        )["pr_opened"][0]
        assert w01_global == w01_repo_sum

    def test_diagnostics_structure(
        self,
        sample_cleaned_events_df: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        _, _, diag = extract_weekly_atomic_signals(
            sample_cleaned_events_df, synthetic_week_coverage, small_cfg
        )
        assert "signals" in diag
        assert "coverage" in diag
        assert "calendar" in diag
        assert "dedup_mode" in diag["signals"]
        assert "complete_weeks" in diag["coverage"]
        assert "total_repos" in diag["calendar"]
