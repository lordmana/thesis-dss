"""Unit and integration tests for Step 0 Preflight, Pure Expression Flags, and Step 1 Cleaning."""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl
import pytest

from software_team_performance.target_pipeline.cleaning import clean_raw_events
from software_team_performance.target_pipeline.config import (
    PipelineConfig,
    SENTINEL_TIMESTAMPS,
)
from software_team_performance.target_pipeline.contracts import (
    CLEANED_EVENTS_SCHEMA,
    PipelineAssertionError,
    PipelineContractError,
    assert_exact_schema,
)
from software_team_performance.target_pipeline.flags import (
    automation_branch_expr,
    automation_template_expr,
    classify_bot_level_expr,
    normalize_login_expr,
    valid_comment_expr,
)
from software_team_performance.target_pipeline.preflight import preflight_repo_checks


class TestPreflightRepoChecks:
    """Tests for preflight_repo_checks function (REQ-PRE-01..05)."""

    def test_preflight_happy_path(
        self,
        synthetic_raw_events: pl.DataFrame,
        synthetic_repo_alias: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        result = preflight_repo_checks(
            df_raw=synthetic_raw_events,
            df_repo_alias=synthetic_repo_alias,
            excluded_repos=["org/excluded"],
            cfg=small_cfg,
        )

        assert "alias_stats" in result
        assert "excluded_stats" in result
        assert "missing_in_window_aliases" in result

        assert len(result["alias_stats"]) == 1
        stat = result["alias_stats"][0]
        assert stat["alias_name"] == "old/beta"
        assert stat["canonical_name"] == "org/beta"
        assert stat["migrated_at"] == "2022-02-07"
        assert stat["event_count"] > 0
        assert stat["first_event_at"] is not None
        assert stat["last_event_at"] is not None

        assert len(result["excluded_stats"]) == 1
        ex_stat = result["excluded_stats"][0]
        assert ex_stat["repo_name"] == "org/excluded"
        assert ex_stat["event_count"] == 1
        assert ex_stat["last_event_at"] == "2022-01-12 10:00:00"

        assert result["missing_in_window_aliases"] == []

    def test_preflight_projection_efficiency(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        # Extra columns that should not be touched
        df_extra = synthetic_raw_events.with_columns(
            pl.lit("junk_val").alias("extra_col_1"),
            pl.lit(999).alias("extra_col_2"),
        )
        result = preflight_repo_checks(
            df_raw=df_extra.lazy(),
            df_repo_alias=None,
            excluded_repos=[],
            cfg=small_cfg,
        )
        assert result["alias_stats"] == []
        assert result["excluded_stats"] == []
        assert result["missing_in_window_aliases"] == []

    def test_preflight_missing_required_columns(self) -> None:
        df_invalid = pl.DataFrame({"repo_name": ["org/test"]})
        with pytest.raises(PipelineContractError, match="Missing required column 'created_at'"):
            preflight_repo_checks(df_invalid)

    def test_preflight_chained_alias_error(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        chained_alias = pl.DataFrame(
            {
                "alias_name": ["repo-a", "repo-b"],
                "canonical_name": ["repo-b", "repo-c"],
                "migrated_at": [date(2022, 2, 7), date(2022, 3, 7)],
            }
        )
        with pytest.raises(PipelineContractError, match="Chained alias mapping detected"):
            preflight_repo_checks(synthetic_raw_events, df_repo_alias=chained_alias, cfg=small_cfg)

    def test_preflight_case_insensitive_chained_alias_error(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        chained_alias = pl.DataFrame(
            {
                "alias_name": ["repo-a", "REPO-B"],
                "canonical_name": ["repo-b", "repo-c"],
                "migrated_at": [date(2022, 2, 7), date(2022, 3, 7)],
            }
        )
        with pytest.raises(PipelineContractError, match="Chained alias mapping detected"):
            preflight_repo_checks(synthetic_raw_events, df_repo_alias=chained_alias, cfg=small_cfg)

    def test_preflight_duplicate_alias_error(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        dup_alias = pl.DataFrame(
            {
                "alias_name": ["old/beta", "OLD/BETA"],
                "canonical_name": ["org/beta", "org/beta"],
                "migrated_at": [date(2022, 2, 7), date(2022, 2, 7)],
            }
        )
        with pytest.raises(PipelineContractError, match="Duplicate alias_name in df_repo_alias"):
            preflight_repo_checks(synthetic_raw_events, df_repo_alias=dup_alias, cfg=small_cfg)

    def test_preflight_in_window_missing_alias_error(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        # Alias migrating after window_start (2022-01-03) with zero events in raw data
        missing_alias = pl.DataFrame(
            {
                "alias_name": ["nonexistent/alias"],
                "canonical_name": ["org/beta"],
                "migrated_at": [date(2022, 2, 7)],
            }
        )
        with pytest.raises(PipelineContractError, match="Data must be backfilled from ClickHouse"):
            preflight_repo_checks(synthetic_raw_events, df_repo_alias=missing_alias, cfg=small_cfg)

    def test_preflight_pre_window_missing_alias_no_error(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        # Alias migrating before window_start (2022-01-03) with zero events
        pre_window_alias = pl.DataFrame(
            {
                "alias_name": ["legacy/alias"],
                "canonical_name": ["org/alpha"],
                "migrated_at": [date(2021, 6, 1)],
            }
        )
        result = preflight_repo_checks(
            synthetic_raw_events,
            df_repo_alias=pre_window_alias,
            cfg=small_cfg,
        )
        assert result["missing_in_window_aliases"] == ["legacy/alias"]
        assert len(result["alias_stats"]) == 1
        assert result["alias_stats"][0]["event_count"] == 0

    def test_preflight_none_alias_and_empty_excluded(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        result = preflight_repo_checks(
            synthetic_raw_events,
            df_repo_alias=None,
            excluded_repos=(),
            cfg=small_cfg,
        )
        assert result == {
            "alias_stats": [],
            "excluded_stats": [],
            "missing_in_window_aliases": [],
        }


class TestPureExpressionFlags:
    """Tests for pure Polars expression builders in flags.py (REQ-FLG-01..05)."""

    def test_normalize_login_expr(self) -> None:
        df = pl.DataFrame(
            {
                "raw_login": ["  Alice ", "BOB", "", "   ", "null", "NULL", None, "carol-123"]
            }
        )
        res = df.select(norm=normalize_login_expr("raw_login"))["norm"].to_list()
        assert res == ["alice", "bob", None, None, None, None, None, "carol-123"]

    def test_classify_bot_level_expr(self) -> None:
        cfg = PipelineConfig(extra_bot_logins=frozenset({"custom-company-ci"}))
        df = pl.DataFrame(
            {
                "login": [
                    None,
                    "dependabot[bot]",
                    "renovate-bot",
                    "custom-company-ci",
                    "my-service-bot",
                    "bot-builder",
                    "test_bot",
                    "alice",
                    "developer-joe",
                ]
            }
        )
        res = df.select(bot_level=classify_bot_level_expr("login", cfg))["bot_level"].to_list()
        assert res == [
            "missing",
            "confirmed",
            "confirmed",
            "confirmed",
            "suspected",
            "suspected",
            "suspected",
            "none",
            "none",
        ]

    def test_automation_branch_expr(self) -> None:
        df = pl.DataFrame(
            {
                "ref": [
                    "refs/heads/dependabot/npm/lodash",
                    "refs/heads/feature-1",
                    None,
                    "refs/heads/pre-commit-ci-update",
                    "snyk/patch-1",
                    None,
                ],
                "head_ref": [
                    None,
                    "renovate/version-bump",
                    "refs/heads/imgbot/optimize",
                    None,
                    None,
                    None,
                ],
            }
        )
        res = df.select(is_auto=automation_branch_expr("ref", "head_ref"))["is_auto"].to_list()
        assert res == [True, True, True, True, True, False]

    def test_automation_template_expr(self) -> None:
        df = pl.DataFrame(
            {
                "title": [
                    "bump lodash from 4.0 to 4.1",
                    "build(deps): update foo",
                    "chore(deps): bump bar",
                    "update dependency react to v18",
                    "[snyk] security fix",
                    "[pre-commit.ci] auto fixes",
                    "feat: user dashboard",
                    None,
                    None,
                ],
                "body": [
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    "Regular user feature",
                    "This PR was generated by Renovate bot",
                    "dependabot will resolve any conflicts",
                ],
            }
        )
        res = df.select(is_auto=automation_template_expr("title", "body"))["is_auto"].to_list()
        assert res == [True, True, True, True, True, True, False, True, True]

    def test_valid_comment_expr(self) -> None:
        df = pl.DataFrame(
            {
                "body": [
                    "<!-- comment only placeholder -->",
                    "```python\nprint(1)\n```",
                    "https://github.com/foo/bar/pull/1",
                    "ok",
                    "LGTM",
                    "lgtm.",
                    "thanks!",
                    "nit",
                    "wip",
                    "done",
                    "a",
                    "",
                    None,
                    "Please check if this function handles edge cases with negative inputs.",
                    "Refer to https://docs.rs for details.\n```rust\nlet x = 1;\n```\nLooks good otherwise.",
                ]
            }
        )
        res = df.select(is_valid=valid_comment_expr("body"))["is_valid"].to_list()
        assert res == [
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            True,
            True,
        ]


class TestCleanRawEvents:
    """Tests for clean_raw_events function (REQ-CLN-01..09)."""

    def test_clean_raw_events_exact_schema(
        self,
        synthetic_raw_events: pl.DataFrame,
        synthetic_repo_alias: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        lf, diag = clean_raw_events(
            df_raw=synthetic_raw_events,
            df_repo_alias=synthetic_repo_alias,
            excluded_repos=["org/excluded"],
            cfg=small_cfg,
        )

        # Assert schema conformance lazily and collected
        assert_exact_schema(lf, CLEANED_EVENTS_SCHEMA, context="clean_raw_events_lazy")
        df_cleaned = lf.collect()
        assert_exact_schema(df_cleaned, CLEANED_EVENTS_SCHEMA, context="clean_raw_events_collected")
        assert df_cleaned.height > 0

    def test_clean_raw_events_diagnostics_keys(
        self,
        synthetic_raw_events: pl.DataFrame,
        synthetic_repo_alias: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        _, diag = clean_raw_events(
            df_raw=synthetic_raw_events,
            df_repo_alias=synthetic_repo_alias,
            excluded_repos=["org/excluded"],
            cfg=small_cfg,
        )

        expected_keys = {
            "raw_events_count",
            "excluded_events_count",
            "alias_mapped_events_count",
            "merged_multi_name_repos_count",
            "created_at_sentinel_count",
            "merged_at_sentinel_count",
            "closed_at_sentinel_count",
            "created_at_parse_failed_count",
            "merged_at_parse_failed_count",
            "closed_at_parse_failed_count",
            "dropped_null_created_at_count",
            "date_mismatch_count",
            "year_week_mismatch_count",
            "merged_null_count",
            "merged_invalid_count",
            "cleaned_events_count",
        }
        assert set(diag.keys()) == expected_keys
        assert diag["raw_events_count"] == synthetic_raw_events.height
        assert diag["excluded_events_count"] == 1
        assert diag["alias_mapped_events_count"] > 0
        assert diag["merged_multi_name_repos_count"] == 1
        assert diag["cleaned_events_count"] > 0

    def test_clean_raw_events_excluded_repos(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        lf, diag = clean_raw_events(
            df_raw=synthetic_raw_events,
            excluded_repos=["org/excluded"],
            cfg=small_cfg,
        )
        df_cleaned = lf.collect()
        repo_keys = set(df_cleaned["repo_key"].to_list())
        assert "org/excluded" not in repo_keys
        assert diag["excluded_events_count"] == 1

    def test_clean_raw_events_alias_mapping(
        self,
        synthetic_raw_events: pl.DataFrame,
        synthetic_repo_alias: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        lf, diag = clean_raw_events(
            df_raw=synthetic_raw_events,
            df_repo_alias=synthetic_repo_alias,
            cfg=small_cfg,
        )
        df_cleaned = lf.collect()
        repo_names = set(df_cleaned["repo_name"].to_list())
        repo_keys = set(df_cleaned["repo_key"].to_list())

        # old/beta must be mapped to org/beta
        assert "old/beta" not in repo_names
        assert "old/beta" not in repo_keys
        assert "org/beta" in repo_names
        assert "org/beta" in repo_keys
        assert diag["alias_mapped_events_count"] > 0
        assert diag["merged_multi_name_repos_count"] == 1

    def test_clean_raw_events_sentinel_timestamps(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        # Inject rows with sentinel timestamps
        sample = synthetic_raw_events.row(0, named=True)
        row_sentinel_1 = dict(sample)
        row_sentinel_1["created_at"] = "1970-01-01 00:00:00"
        row_sentinel_1["date"] = "1970-01-01"

        row_sentinel_2 = dict(sample)
        row_sentinel_2["merged_at"] = ""

        df_with_sentinels = pl.concat(
            [synthetic_raw_events, pl.DataFrame([row_sentinel_1, row_sentinel_2])]
        )

        _, diag = clean_raw_events(df_with_sentinels, cfg=small_cfg)
        assert diag["created_at_sentinel_count"] >= 1
        assert diag["merged_at_sentinel_count"] >= 1
        assert diag["dropped_null_created_at_count"] >= 1

    def test_clean_raw_events_parse_failed_timestamp(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        sample = synthetic_raw_events.row(0, named=True)
        bad_row = dict(sample)
        bad_row["created_at"] = "not-a-valid-timestamp"
        bad_row["date"] = "2022-01-03"

        df_with_bad = pl.concat([synthetic_raw_events, pl.DataFrame([bad_row])])
        _, diag = clean_raw_events(df_with_bad, cfg=small_cfg)
        assert diag["created_at_parse_failed_count"] >= 1
        assert diag["dropped_null_created_at_count"] >= 1

    def test_clean_raw_events_date_mismatch(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        sample = synthetic_raw_events.row(0, named=True)
        mismatch_row = dict(sample)
        mismatch_row["created_at"] = "2022-01-03 10:00:00"
        mismatch_row["date"] = "1999-12-31"  # Deliberate mismatch

        df_mismatch = pl.concat([synthetic_raw_events, pl.DataFrame([mismatch_row])])
        _, diag = clean_raw_events(df_mismatch, cfg=small_cfg)
        assert diag["date_mismatch_count"] >= 1

    def test_clean_raw_events_year_week_mismatch_and_drop(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        # Add year and week columns with mismatches
        df_yw = synthetic_raw_events.with_columns(
            pl.lit(1999, dtype=pl.Int32).alias("year"),
            pl.lit(99, dtype=pl.Int8).alias("week"),
        )
        lf, diag = clean_raw_events(df_yw, cfg=small_cfg)
        assert diag["year_week_mismatch_count"] == synthetic_raw_events.height
        assert_exact_schema(lf, CLEANED_EVENTS_SCHEMA, context="test_clean_yw")

    def test_clean_raw_events_merged_normalization(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        # Test Boolean merged
        df_bool = synthetic_raw_events
        lf_bool, _ = clean_raw_events(df_bool, cfg=small_cfg)
        collected_bool = lf_bool.collect()
        assert collected_bool["merged"].dtype == pl.Int8
        assert set(collected_bool["merged"].to_list()).issubset({0, 1})

        # Test String merged
        df_str = synthetic_raw_events.with_columns(
            pl.when(pl.col("merged") == True)  # noqa: E712
            .then(pl.lit("true"))
            .otherwise(pl.lit("invalid_str"))
            .alias("merged")
        )
        lf_str, diag_str = clean_raw_events(df_str, cfg=small_cfg)
        collected_str = lf_str.collect()
        assert collected_str["merged"].dtype == pl.Int8
        assert diag_str["merged_invalid_count"] > 0

        # Test Int64 merged
        df_int = synthetic_raw_events.with_columns(
            pl.when(pl.col("merged") == True)  # noqa: E712
            .then(pl.lit(1, dtype=pl.Int64))
            .otherwise(pl.lit(0, dtype=pl.Int64))
            .alias("merged")
        )
        lf_int, _ = clean_raw_events(df_int, cfg=small_cfg)
        collected_int = lf_int.collect()
        assert collected_int["merged"].dtype == pl.Int8

    def test_clean_raw_events_event_id_handling(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        # Case 1: event_id present as Int64
        df_with_id = synthetic_raw_events.with_columns(
            pl.int_range(1, synthetic_raw_events.height + 1).alias("event_id")
        )
        lf1, _ = clean_raw_events(df_with_id, cfg=small_cfg)
        c1 = lf1.collect()
        assert c1["event_id"].dtype == pl.String
        assert c1["event_id"][0] == "1"

        # Case 2: event_id missing
        lf2, _ = clean_raw_events(synthetic_raw_events, cfg=small_cfg)
        c2 = lf2.collect()
        assert c2["event_id"].dtype == pl.String
        assert c2["event_id"].is_null().all()

    def test_clean_raw_events_missing_required_column(
        self,
        synthetic_raw_events: pl.DataFrame,
    ) -> None:
        df_missing = synthetic_raw_events.drop("created_at")
        with pytest.raises(PipelineContractError, match="Missing required column 'created_at'"):
            clean_raw_events(df_missing)

    def test_clean_raw_events_chained_alias_error(
        self,
        synthetic_raw_events: pl.DataFrame,
    ) -> None:
        chained = pl.DataFrame(
            {
                "alias_name": ["a", "b"],
                "canonical_name": ["b", "c"],
                "migrated_at": [date(2022, 1, 3), date(2022, 1, 10)],
            }
        )
        with pytest.raises(PipelineContractError, match="Chained alias mapping detected"):
            clean_raw_events(synthetic_raw_events, df_repo_alias=chained)

    def test_clean_raw_events_categorical_normalization(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        sample = synthetic_raw_events.row(0, named=True)
        rows = [
            dict(sample, action=" OPENED ", review_state=" APPROVED ", author_association="member"),
            dict(sample, action="", review_state="", author_association=""),
            dict(sample, action="none", review_state="none", author_association="NONE"),
            dict(sample, action=None, review_state=None, author_association=None),
        ]
        df_cat = pl.DataFrame(rows, schema=synthetic_raw_events.schema)
        lf, _ = clean_raw_events(df_cat, cfg=small_cfg)
        res = lf.collect()

        assert res["action"].to_list() == ["opened", None, None, None]
        assert res["review_state"].to_list() == ["approved", None, None, None]
        assert res["author_association"].to_list() == ["MEMBER", "NONE", "NONE", None]

    def test_clean_raw_events_none_alias_and_empty_excluded(
        self,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        lf, diag = clean_raw_events(
            synthetic_raw_events,
            df_repo_alias=None,
            excluded_repos=(),
            cfg=small_cfg,
        )
        res = lf.collect()
        assert res.height > 0
        assert diag["alias_mapped_events_count"] == 0
        assert diag["merged_multi_name_repos_count"] == 0
        assert diag["excluded_events_count"] == 0

