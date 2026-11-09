"""Unit tests for target_pipeline config, contracts, schemas, and test fixtures."""

from __future__ import annotations

from datetime import date, datetime, timezone
import re

import polars as pl
import pytest

from software_team_performance.target_pipeline.config import (
    AUTOMATION_BODY_REGEX,
    AUTOMATION_BRANCH_PREFIXES,
    AUTOMATION_TITLE_REGEX,
    BOT_CONFIRMED_LOGINS,
    BOT_SUSPECTED_REGEX,
    COMMENT_PLACEHOLDERS,
    SENTINEL_TIMESTAMPS,
    TIMESTAMP_FORMAT,
    PipelineConfig,
    TpsWeights,
)
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    CLEANED_EVENTS_SCHEMA,
    COMPONENT_COLS,
    DIAGNOSTICS_TOP_KEYS,
    GLOBAL_WEEK_SIGNALS_SCHEMA,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    RAW_OPTIONAL_COLS,
    RAW_REQUIRED_COLS,
    REPO_ALIAS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    SIGNAL_EVENTS_SCHEMA,
    WEEK_COVERAGE_SCHEMA,
    PipelineAssertionError,
    PipelineContractError,
    assert_exact_schema,
    validate_columns,
)


class TestPipelineConfig:
    """Tests for PipelineConfig and TpsWeights initialization and contract validation."""

    def test_default_config_is_valid(self) -> None:
        cfg = PipelineConfig()
        assert cfg.window_start == date(2022, 1, 3)
        assert cfg.window_end == date(2025, 9, 22)
        assert cfg.window_start.weekday() == 0
        assert cfg.window_end.weekday() == 0
        assert cfg.min_hours == 165
        assert cfg.k_min_denom == 3
        assert cfg.tau_fixed == 0.5
        assert cfg.tau_hist_q == 0.60
        assert cfg.m_min_hist == 200
        assert cfg.dormant_exit_weeks is None
        assert cfg.weights == TpsWeights()
        assert cfg.weights.wq_cov == 0.60
        assert cfg.weights.wr_rej == 0.60
        assert cfg.weights.a_rework == 0.40
        assert cfg.weights.b_inflow == 0.20

    def test_window_start_must_be_monday(self) -> None:
        # 2022-01-04 is Tuesday
        with pytest.raises(PipelineContractError, match="window_start must be a Monday"):
            PipelineConfig(window_start=date(2022, 1, 4))

    def test_window_end_must_be_monday(self) -> None:
        # 2025-09-23 is Tuesday
        with pytest.raises(PipelineContractError, match="window_end must be a Monday"):
            PipelineConfig(window_end=date(2025, 9, 23))

    def test_window_start_cannot_exceed_window_end(self) -> None:
        with pytest.raises(PipelineContractError, match="must be <= window_end"):
            PipelineConfig(
                window_start=date(2025, 1, 6),
                window_end=date(2022, 1, 3),
            )

    @pytest.mark.parametrize("invalid_hours", [-1, 169, 200])
    def test_min_hours_bounds(self, invalid_hours: int) -> None:
        with pytest.raises(PipelineContractError, match="min_hours must be between 0 and 168"):
            PipelineConfig(min_hours=invalid_hours)

    @pytest.mark.parametrize("invalid_k", [0, -1, -5])
    def test_k_min_denom_must_be_positive(self, invalid_k: int) -> None:
        with pytest.raises(PipelineContractError, match="k_min_denom must be >= 1"):
            PipelineConfig(k_min_denom=invalid_k)

    @pytest.mark.parametrize(
        ("wq_cov", "wr_rej", "a_rework", "b_inflow", "match"),
        [
            (-0.1, 0.6, 0.4, 0.2, "wq_cov must be in \\[0, 1\\]"),
            (1.1, 0.6, 0.4, 0.2, "wq_cov must be in \\[0, 1\\]"),
            (0.6, -0.1, 0.4, 0.2, "wr_rej must be in \\[0, 1\\]"),
            (0.6, 1.1, 0.4, 0.2, "wr_rej must be in \\[0, 1\\]"),
            (0.6, 0.6, -0.1, 0.2, "a_rework must be >= 0"),
            (0.6, 0.6, 0.4, -0.1, "b_inflow must be >= 0"),
        ],
    )
    def test_weights_validation_failures(
        self,
        wq_cov: float,
        wr_rej: float,
        a_rework: float,
        b_inflow: float,
        match: str,
    ) -> None:
        with pytest.raises(PipelineContractError, match=match):
            TpsWeights(
                wq_cov=wq_cov,
                wr_rej=wr_rej,
                a_rework=a_rework,
                b_inflow=b_inflow,
            )


class TestValidateColumns:
    """Tests for validate_columns contract checker."""

    def test_valid_schema_passes(self) -> None:
        schema = {
            "col_str": pl.String,
            "col_int": pl.Int64,
            "col_bool": pl.Boolean,
        }
        required = {
            "col_str": pl.String,
            "col_int": pl.Int64,
        }
        validate_columns(schema, required, context="test_valid_schema")

    def test_supports_dataframe_and_lazyframe(self) -> None:
        df = pl.DataFrame({"a": ["text"], "b": [100]})
        required = {"a": pl.String, "b": pl.Int64}
        validate_columns(df, required, context="df_test")
        validate_columns(df.lazy(), required, context="lazy_test")

    def test_union_dtype_acceptance(self) -> None:
        required = {"merged": (pl.Boolean, pl.Int64, pl.String)}
        for valid_type, sample in [
            (pl.Boolean, True),
            (pl.Int64, 1),
            (pl.String, "true"),
        ]:
            df = pl.DataFrame({"merged": [sample]}, schema={"merged": valid_type})
            validate_columns(df, required, context="union_test")

    def test_missing_column_raises_error(self) -> None:
        schema = {"a": pl.String}
        required = {"a": pl.String, "b": pl.Int64}
        with pytest.raises(
            PipelineContractError, match=r"\[test_missing\] Missing required column 'b'"
        ):
            validate_columns(schema, required, context="test_missing")

    def test_invalid_dtype_raises_error(self) -> None:
        schema = {"a": pl.Int32}
        required = {"a": pl.String}
        with pytest.raises(
            PipelineContractError,
            match=r"\[test_dtype\] Column 'a' has invalid dtype Int32; expected String",
        ):
            validate_columns(schema, required, context="test_dtype")

    def test_invalid_input_type_raises_error(self) -> None:
        with pytest.raises(PipelineContractError, match="Expected pl.Schema, dict"):
            validate_columns([1, 2, 3], {"a": pl.String}, context="test_type")  # type: ignore[arg-type]


class TestAssertExactSchema:
    """Tests for assert_exact_schema asserting column names, exact order, and dtypes."""

    def test_matching_schema_passes(self) -> None:
        expected = {"a": pl.String, "b": pl.Int64, "c": pl.Float64}
        df = pl.DataFrame(
            {"a": ["x"], "b": [1], "c": [2.5]},
            schema=expected,
        )
        assert_exact_schema(df, expected, context="exact_match")
        assert_exact_schema(df.lazy(), expected, context="exact_match_lazy")

    def test_missing_column_fails(self) -> None:
        expected = {"a": pl.String, "b": pl.Int64}
        df = pl.DataFrame({"a": ["x"]}, schema={"a": pl.String})
        with pytest.raises(
            PipelineAssertionError,
            match=r"\[test_missing\] Schema column mismatch: missing=\['b'\], extra=\[\]",
        ):
            assert_exact_schema(df, expected, context="test_missing")

    def test_extra_column_fails(self) -> None:
        expected = {"a": pl.String}
        df = pl.DataFrame(
            {"a": ["x"], "extra": [1]},
            schema={"a": pl.String, "extra": pl.Int64},
        )
        with pytest.raises(
            PipelineAssertionError,
            match=r"\[test_extra\] Schema column mismatch: missing=\[\], extra=\['extra'\]",
        ):
            assert_exact_schema(df, expected, context="test_extra")

    def test_wrong_column_order_fails(self) -> None:
        expected = {"a": pl.String, "b": pl.Int64}
        df = pl.DataFrame(
            {"b": [1], "a": ["x"]},
            schema={"b": pl.Int64, "a": pl.String},
        )
        with pytest.raises(
            PipelineAssertionError,
            match=r"\[test_order\] Schema column order mismatch",
        ):
            assert_exact_schema(df, expected, context="test_order")

    def test_wrong_dtype_fails(self) -> None:
        expected = {"a": pl.String, "b": pl.Int64}
        df = pl.DataFrame(
            {"a": ["x"], "b": [1]},
            schema={"a": pl.String, "b": pl.Int32},
        )
        with pytest.raises(
            PipelineAssertionError,
            match=r"\[test_dtype\] Column 'b' dtype mismatch: actual=Int32, expected=Int64",
        ):
            assert_exact_schema(df, expected, context="test_dtype")


class TestSyntheticFixtures:
    """Verify that all synthetic test fixtures satisfy their respective contracts."""

    def test_synthetic_week_coverage_conformance(
        self, synthetic_week_coverage: pl.DataFrame
    ) -> None:
        assert_exact_schema(
            synthetic_week_coverage, WEEK_COVERAGE_SCHEMA, context="synthetic_week_coverage"
        )
        assert synthetic_week_coverage.height == 20

        # Week 10 (2022-03-07) must be incomplete
        w10 = synthetic_week_coverage.filter(
            pl.col("week_start_date") == date(2022, 3, 7)
        )
        assert w10.height == 1
        assert w10["hours_present"][0] == 100

        # Other 19 weeks must be 168 hours
        complete_weeks = synthetic_week_coverage.filter(
            pl.col("week_start_date") != date(2022, 3, 7)
        )
        assert complete_weeks.height == 19
        assert (complete_weeks["hours_present"] == 168).all()

    def test_synthetic_repo_alias_conformance(
        self, synthetic_repo_alias: pl.DataFrame
    ) -> None:
        assert_exact_schema(
            synthetic_repo_alias, REPO_ALIAS_SCHEMA, context="synthetic_repo_alias"
        )
        assert synthetic_repo_alias.height == 1
        row = synthetic_repo_alias.to_dicts()[0]
        assert row["alias_name"] == "old/beta"
        assert row["canonical_name"] == "org/beta"
        assert row["migrated_at"] == date(2022, 2, 7)

    def test_synthetic_raw_events_conformance(
        self, synthetic_raw_events: pl.DataFrame
    ) -> None:
        validate_columns(
            synthetic_raw_events, RAW_REQUIRED_COLS, context="synthetic_raw_events"
        )

        repos = set(synthetic_raw_events["repo_name"].to_list())
        assert "org/alpha" in repos
        assert "old/beta" in repos
        assert "org/beta" in repos
        assert "org/gamma" in repos
        assert "org/excluded" in repos

        # Verify cross-week PR merge event
        cross_week = synthetic_raw_events.filter(
            (pl.col("repo_name") == "org/alpha")
            & (pl.col("number") == 2)
            & (pl.col("merged") == True)  # noqa: E712
        )
        assert cross_week.height == 1
        assert cross_week["date"][0] == "2022-01-11"
        assert cross_week["merged_at"][0] == "2022-01-25 15:00:00"

        # Verify missing merged_at event
        missing_merged = synthetic_raw_events.filter(
            (pl.col("repo_name") == "org/alpha")
            & (pl.col("number") == 3)
            & (pl.col("merged") == True)  # noqa: E712
        )
        assert missing_merged.height == 1
        assert missing_merged["merged_at"][0] == ""

        # Verify bot actor review
        bot_review = synthetic_raw_events.filter(
            (pl.col("event_type") == "PullRequestReviewEvent")
            & (pl.col("actor_login") == "dependabot[bot]")
        )
        assert bot_review.height == 1

        # Verify comments (placeholder vs valid)
        comments = synthetic_raw_events.filter(
            pl.col("event_type") == "PullRequestReviewCommentEvent"
        )
        bodies = set(comments["body"].to_list())
        assert "ok" in bodies
        assert "<!-- comment placeholder -->" in bodies

    def test_synthetic_cleaned_events_conformance(
        self, synthetic_cleaned_events: pl.DataFrame
    ) -> None:
        assert_exact_schema(
            synthetic_cleaned_events,
            CLEANED_EVENTS_SCHEMA,
            context="synthetic_cleaned_events",
        )
        assert synthetic_cleaned_events.height > 0

    def test_synthetic_repo_week_signals_conformance(
        self, synthetic_repo_week_signals: pl.DataFrame
    ) -> None:
        assert_exact_schema(
            synthetic_repo_week_signals,
            REPO_WEEK_SIGNALS_SCHEMA,
            context="synthetic_repo_week_signals",
        )
        # Week 10 (2022-03-07) must NOT exist in repo-week signals
        w10 = synthetic_repo_week_signals.filter(
            pl.col("week_start_date") == date(2022, 3, 7)
        )
        assert w10.height == 0

        # org/alpha and org/beta have 19 rows; org/gamma has 15 rows
        counts = synthetic_repo_week_signals["repo_key"].value_counts().to_dicts()
        count_map = {r["repo_key"]: r["count"] for r in counts}
        assert count_map["org/alpha"] == 19
        assert count_map["org/beta"] == 19
        assert count_map["org/gamma"] == 15

    def test_synthetic_global_week_signals_conformance(
        self, synthetic_global_week_signals: pl.DataFrame
    ) -> None:
        assert_exact_schema(
            synthetic_global_week_signals,
            GLOBAL_WEEK_SIGNALS_SCHEMA,
            context="synthetic_global_week_signals",
        )
        assert synthetic_global_week_signals.height == 20

        # Incomplete week 10 has null eligible_repos and null signals
        w10 = synthetic_global_week_signals.filter(
            pl.col("week_start_date") == date(2022, 3, 7)
        )
        assert w10.height == 1
        assert w10["coverage_status"][0] == "incomplete"
        assert w10["eligible_repos"][0] is None
        for sig in ATOMIC_SIGNALS:
            assert w10[sig][0] is None

        # Complete weeks have non-null eligible_repos and non-null signals
        complete = synthetic_global_week_signals.filter(
            pl.col("coverage_status") == "complete"
        )
        assert complete.height == 19
        assert complete["eligible_repos"].is_not_null().all()
        for sig in ATOMIC_SIGNALS:
            assert complete[sig].is_not_null().all()

    def test_synthetic_targets_conformance(
        self,
        synthetic_repo_week_targets: pl.DataFrame,
        synthetic_global_week_targets: pl.DataFrame,
    ) -> None:
        assert_exact_schema(
            synthetic_repo_week_targets,
            REPO_WEEK_TARGETS_SCHEMA,
            context="synthetic_repo_week_targets",
        )
        assert_exact_schema(
            synthetic_global_week_targets,
            GLOBAL_WEEK_TARGETS_SCHEMA,
            context="synthetic_global_week_targets",
        )


class TestConstantsIntegrity:
    """Verify that all frozen constants match spec requirements."""

    def test_atomic_signals_tuple(self) -> None:
        assert len(ATOMIC_SIGNALS) == 9
        assert ATOMIC_SIGNALS == (
            "pr_opened",
            "pr_closed",
            "pr_merged",
            "issue_opened",
            "issue_closed",
            "issue_reopened",
            "review_events",
            "review_changes_requested",
            "review_comments_valid",
        )

    def test_component_cols_tuple(self) -> None:
        assert len(COMPONENT_COLS) == 8
        assert "tps_norm" in COMPONENT_COLS
        assert "quality" in COMPONENT_COLS

    def test_diagnostics_top_keys_tuple(self) -> None:
        assert len(DIAGNOSTICS_TOP_KEYS) == 12
        assert DIAGNOSTICS_TOP_KEYS == (
            "meta",
            "preflight",
            "cleaning",
            "signals",
            "coverage",
            "bot",
            "distribution",
            "global_target_comparison",
            "repo_target_comparison",
            "divergence_cases",
            "sensitivity",
            "assertions",
        )

    def test_bot_regexes_compile(self) -> None:
        re.compile(BOT_SUSPECTED_REGEX)
        re.compile(AUTOMATION_TITLE_REGEX)
        re.compile(AUTOMATION_BODY_REGEX)

    def test_sentinel_timestamps_and_format(self) -> None:
        assert "" in SENTINEL_TIMESTAMPS
        assert "1970-01-01 00:00:00" in SENTINEL_TIMESTAMPS
        assert TIMESTAMP_FORMAT == "%Y-%m-%d %H:%M:%S"
