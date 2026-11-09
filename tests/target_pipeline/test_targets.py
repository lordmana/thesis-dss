"""Unit and integration tests for targets.py (MVP-04).

Covers:
- REQ-TGT-01: Component calculation, small-denominator masking (k_min_denom),
  TPS fixed-bound normalization, horizontal clipping, custom weights/thresholds.
- REQ-TGT-02: Causal calendar next-week self left-join, explicit date matching without .shift(),
  schema conformance against REPO_WEEK_TARGETS_SCHEMA and GLOBAL_WEEK_TARGETS_SCHEMA.
- Test scenarios: T2 (no cross-repo leakage), T3 (gap propagation), T7 (small-denominator target masking).
- Invariant assertions: A1–A7.
- Static compliance: Prohibited operations (.shift, pandas, map_elements, to_numpy).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from software_team_performance.target_pipeline.config import PipelineConfig, TpsWeights
from software_team_performance.target_pipeline.contracts import (
    COMPONENT_COLS,
    GLOBAL_WEEK_SIGNALS_SCHEMA,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    PipelineContractError,
    assert_exact_schema,
)
from software_team_performance.target_pipeline.targets import (
    build_targets,
    compute_components,
)


class TestComputeComponents:
    """Tests for compute_components: mathematical correctness, masking, and boundaries."""

    def test_happy_path_components_exact_math(self) -> None:
        """Verify hand-calculated component values with default weights."""
        # Setup signals where all denominators exceed k_min_denom=3
        df = pl.DataFrame(
            {
                "pr_opened": [10],
                "pr_closed": [8],
                "pr_merged": [8],
                "issue_opened": [5],
                "issue_closed": [4],
                "issue_reopened": [1],
                "review_events": [5],
                "review_changes_requested": [1],
                "review_comments_valid": [10],
            }
        )
        res = compute_components(df)

        # 1. review_coverage: min(5 / 10, 1.0) = 0.5
        assert res["review_coverage"][0] == pytest.approx(0.5)

        # 2. review_depth: d = 10 / 5 = 2.0; depth = 2.0 / (1.0 + 2.0) = 2/3
        expected_depth = 2.0 / 3.0
        assert res["review_depth"][0] == pytest.approx(expected_depth)

        # 3. quality: 0.60 * 0.5 + 0.40 * (2/3) = 0.3 + 0.266666... = 17/30
        expected_quality = 0.60 * 0.5 + 0.40 * expected_depth
        assert res["quality"][0] == pytest.approx(expected_quality)

        # 4. review_rejection: 1 / 5 = 0.20
        assert res["review_rejection"][0] == pytest.approx(0.20)

        # 5. issue_reopen: min(1 / 4, 1.0) = 0.25
        assert res["issue_reopen"][0] == pytest.approx(0.25)

        # 6. rework: 0.60 * 0.20 + 0.40 * 0.25 = 0.12 + 0.10 = 0.22
        expected_rework = 0.60 * 0.20 + 0.40 * 0.25
        assert res["rework"][0] == pytest.approx(expected_rework)

        # 7. inflow_pressure: opened = 15, closed = 12; max(0, 3) / 15 = 0.20
        expected_inflow = 3.0 / 15.0
        assert res["inflow_pressure"][0] == pytest.approx(expected_inflow)

        # 8. tps_raw & tps_norm:
        # tps_raw = (17/30) * (1 - 0.40 * 0.22) - 0.20 * 0.20
        # = (17/30) * 0.912 - 0.04 = 0.5168 - 0.04 = 0.4768
        # tps_norm = (0.4768 + 0.20) / (1.0 + 0.20) = 0.6768 / 1.2 = 0.564
        expected_tps_raw = expected_quality * (1.0 - 0.40 * expected_rework) - 0.20 * expected_inflow
        expected_tps_norm = (expected_tps_raw + 0.20) / 1.20
        assert res["tps_norm"][0] == pytest.approx(expected_tps_norm)

    def test_output_contains_all_component_cols_with_float64_dtypes(self) -> None:
        """Verify that all 8 COMPONENT_COLS are appended with Float64 dtypes."""
        df = pl.DataFrame(
            {
                "pr_opened": [5],
                "pr_closed": [5],
                "pr_merged": [5],
                "issue_opened": [5],
                "issue_closed": [5],
                "issue_reopened": [1],
                "review_events": [5],
                "review_changes_requested": [1],
                "review_comments_valid": [5],
            }
        )
        res = compute_components(df)
        for col_name in COMPONENT_COLS:
            assert col_name in res.columns
            assert res.schema[col_name] == pl.Float64

    def test_denominator_masking_pr_opened(self) -> None:
        """When pr_opened < k_min_denom, review_coverage, quality, and tps_norm are masked."""
        df = pl.DataFrame(
            {
                "pr_opened": [2],  # < 3
                "pr_closed": [4],
                "pr_merged": [4],
                "issue_opened": [5],
                "issue_closed": [4],
                "issue_reopened": [1],
                "review_events": [5],
                "review_changes_requested": [1],
                "review_comments_valid": [5],
            }
        )
        res = compute_components(df, k_min_denom=3)
        assert res["review_coverage"][0] is None
        assert res["quality"][0] is None
        assert res["tps_norm"][0] is None
        # Unaffected components remain valid
        assert res["review_depth"][0] is not None
        assert res["review_rejection"][0] is not None
        assert res["issue_reopen"][0] is not None
        assert res["rework"][0] is not None
        assert res["inflow_pressure"][0] is not None

    def test_denominator_masking_review_events(self) -> None:
        """When review_events < k_min_denom, review_depth, review_rejection, quality, rework, tps_norm are masked."""
        df = pl.DataFrame(
            {
                "pr_opened": [5],
                "pr_closed": [4],
                "pr_merged": [4],
                "issue_opened": [5],
                "issue_closed": [4],
                "issue_reopened": [1],
                "review_events": [2],  # < 3
                "review_changes_requested": [1],
                "review_comments_valid": [5],
            }
        )
        res = compute_components(df, k_min_denom=3)
        assert res["review_depth"][0] is None
        assert res["review_rejection"][0] is None
        assert res["quality"][0] is None
        assert res["rework"][0] is None
        assert res["tps_norm"][0] is None
        # Unaffected components remain valid
        assert res["review_coverage"][0] is not None
        assert res["issue_reopen"][0] is not None
        assert res["inflow_pressure"][0] is not None

    def test_denominator_masking_issue_closed(self) -> None:
        """When issue_closed < k_min_denom, issue_reopen, rework, and tps_norm are masked."""
        df = pl.DataFrame(
            {
                "pr_opened": [5],
                "pr_closed": [4],
                "pr_merged": [4],
                "issue_opened": [5],
                "issue_closed": [1],  # < 3
                "issue_reopened": [0],
                "review_events": [5],
                "review_changes_requested": [1],
                "review_comments_valid": [5],
            }
        )
        res = compute_components(df, k_min_denom=3)
        assert res["issue_reopen"][0] is None
        assert res["rework"][0] is None
        assert res["tps_norm"][0] is None
        # Quality and inflow are valid
        assert res["quality"][0] is not None
        assert res["inflow_pressure"][0] is not None

    def test_denominator_masking_inflow(self) -> None:
        """When pr_opened + issue_opened < k_min_denom, inflow_pressure and tps_norm are masked."""
        df = pl.DataFrame(
            {
                "pr_opened": [1],  # opened = 1 + 1 = 2 < 3
                "pr_closed": [1],
                "pr_merged": [1],
                "issue_opened": [1],
                "issue_closed": [4],
                "issue_reopened": [0],
                "review_events": [5],
                "review_changes_requested": [1],
                "review_comments_valid": [5],
            }
        )
        res = compute_components(df, k_min_denom=3)
        assert res["inflow_pressure"][0] is None
        assert res["tps_norm"][0] is None

    def test_horizontal_clipping_and_flooring(self) -> None:
        """Test clipping review_coverage and issue_reopen to 1.0, and flooring inflow_pressure at 0.0."""
        df = pl.DataFrame(
            {
                "pr_opened": [5],
                "pr_closed": [10],
                "pr_merged": [5],
                "issue_opened": [5],
                "issue_closed": [5],
                "issue_reopened": [10],  # 10 / 5 = 2.0 -> clamped to 1.0
                "review_events": [15],   # 15 / 5 = 3.0 -> clamped to 1.0
                "review_changes_requested": [1],
                "review_comments_valid": [10],
            }
        )
        res = compute_components(df)
        assert res["review_coverage"][0] == 1.0
        assert res["issue_reopen"][0] == 1.0
        # opened = 10, closed = 15; opened - closed = -5 < 0 -> floored at 0.0
        assert res["inflow_pressure"][0] == 0.0

    def test_custom_weights_and_k_precedence(self) -> None:
        """Test overriding weights and k_min_denom in function call."""
        df = pl.DataFrame(
            {
                "pr_opened": [4],
                "pr_closed": [4],
                "pr_merged": [4],
                "issue_opened": [4],
                "issue_closed": [4],
                "issue_reopened": [0],
                "review_events": [4],
                "review_changes_requested": [0],
                "review_comments_valid": [4],
            }
        )
        # With k=5, pr_opened=4 < 5, so review_coverage should be masked
        res_k5 = compute_components(df, k_min_denom=5)
        assert res_k5["review_coverage"][0] is None

        # With k=4, pr_opened=4 >= 4, review_coverage is valid
        res_k4 = compute_components(df, k_min_denom=4)
        assert res_k4["review_coverage"][0] == 1.0

        # Custom weights: wq_cov = 1.0 -> quality = review_coverage
        custom_w = TpsWeights(wq_cov=1.0, wr_rej=0.5, a_rework=0.2, b_inflow=0.1)
        res_w = compute_components(df, weights=custom_w, k_min_denom=4)
        assert res_w["quality"][0] == res_w["review_coverage"][0]

    def test_invalid_k_min_denom_raises_error(self) -> None:
        """Passing k_min_denom < 1 raises PipelineContractError."""
        df = pl.DataFrame({"pr_opened": [5]})
        with pytest.raises(PipelineContractError, match="k_min_denom must be >= 1"):
            compute_components(df, k_min_denom=0)
        with pytest.raises(PipelineContractError, match="k_min_denom must be >= 1"):
            compute_components(df, k_min_denom=-1)

    def test_null_signals_produce_null_components(self) -> None:
        """A row with all null signals produces None for all 8 component columns."""
        df = pl.DataFrame(
            {
                "pr_opened": [None],
                "pr_closed": [None],
                "pr_merged": [None],
                "issue_opened": [None],
                "issue_closed": [None],
                "issue_reopened": [None],
                "review_events": [None],
                "review_changes_requested": [None],
                "review_comments_valid": [None],
            },
            schema={
                "pr_opened": pl.Int64,
                "pr_closed": pl.Int64,
                "pr_merged": pl.Int64,
                "issue_opened": pl.Int64,
                "issue_closed": pl.Int64,
                "issue_reopened": pl.Int64,
                "review_events": pl.Int64,
                "review_changes_requested": pl.Int64,
                "review_comments_valid": pl.Int64,
            },
        )
        res = compute_components(df)
        for col_name in COMPONENT_COLS:
            assert res[col_name][0] is None

    def test_lazyframe_support(self) -> None:
        """compute_components transparently handles LazyFrame inputs."""
        lf = pl.LazyFrame(
            {
                "pr_opened": [5],
                "pr_closed": [5],
                "pr_merged": [5],
                "issue_opened": [5],
                "issue_closed": [5],
                "issue_reopened": [1],
                "review_events": [5],
                "review_changes_requested": [1],
                "review_comments_valid": [5],
            }
        )
        res = compute_components(lf)
        assert isinstance(res, pl.DataFrame)
        assert res.height == 1
        assert "tps_norm" in res.columns


class TestBuildTargets:
    """Tests for build_targets: causal calendar join, boundary safety, and schema conformance."""

    def test_exact_schema_conformance(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Output tables pass assert_exact_schema against their authoritative schemas."""
        repo_tgts, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        assert_exact_schema(
            repo_tgts, REPO_WEEK_TARGETS_SCHEMA, context="repo_week_targets_test"
        )
        assert_exact_schema(
            global_tgts, GLOBAL_WEEK_TARGETS_SCHEMA, context="global_week_targets_test"
        )

    def test_row_count_preservation(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Output row counts exactly match input signals table row counts."""
        repo_tgts, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        assert repo_tgts.height == synthetic_repo_week_signals.height  # 53 rows
        assert global_tgts.height == synthetic_global_week_signals.height  # 20 rows

    def test_t2_no_cross_repo_leakage(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Scenario T2: Last week of org/alpha must NOT leak org/beta data; all targets must be null."""
        repo_tgts, _ = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        # Last week of org/alpha is 2022-05-16
        alpha_last = repo_tgts.filter(
            (pl.col("repo_key") == "org/alpha")
            & (pl.col("week_start_date") == date(2022, 5, 16))
        )
        assert alpha_last.height == 1
        assert alpha_last["target_pr_merged_next_wk"][0] is None
        assert alpha_last["target_composite_tps_next_wk"][0] is None
        assert alpha_last["target_composite_class_next_wk"][0] is None
        assert alpha_last["target_quality_norm_next_wk"][0] is None
        assert alpha_last["target_rework_norm_next_wk"][0] is None
        assert alpha_last["target_inflow_pressure_norm_next_wk"][0] is None

    def test_t3_gap_propagation_repo_week(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Scenario T3: In repo-week, missing Week 10 (2022-03-07) causes Week 9 targets to be null."""
        repo_tgts, _ = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        # Week 9 is 2022-02-28
        w9 = repo_tgts.filter(pl.col("week_start_date") == date(2022, 2, 28))
        assert w9.height > 0
        for row in w9.to_dicts():
            assert row["next_week_start_date"] == date(2022, 3, 7)
            assert row["target_pr_merged_next_wk"] is None
            assert row["target_composite_tps_next_wk"] is None
            assert row["target_composite_class_next_wk"] is None
            assert row["target_quality_norm_next_wk"] is None
            assert row["target_rework_norm_next_wk"] is None
            assert row["target_inflow_pressure_norm_next_wk"] is None

    def test_t3_gap_propagation_global_week(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Scenario T3: In global-week, incomplete Week 10 causes Week 9 targets to be null."""
        _, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        w9 = global_tgts.filter(pl.col("week_start_date") == date(2022, 2, 28))
        assert w9.height == 1
        assert w9["next_week_start_date"][0] == date(2022, 3, 7)
        assert w9["target_pr_merged_next_wk"][0] is None
        assert w9["target_pr_merged_per_repo_next_wk"][0] is None
        assert w9["target_composite_tps_next_wk"][0] is None
        assert w9["target_composite_class_next_wk"][0] is None

    def test_a4_incomplete_week_isolation(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Invariant A4: Row for incomplete Week 10 in global_week_targets must have all targets null."""
        _, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        w10 = global_tgts.filter(pl.col("week_start_date") == date(2022, 3, 7))
        assert w10.height == 1
        assert w10["coverage_status"][0] == "incomplete"
        assert w10["target_pr_merged_next_wk"][0] is None
        assert w10["target_pr_merged_per_repo_next_wk"][0] is None
        assert w10["target_composite_tps_next_wk"][0] is None
        assert w10["target_composite_class_next_wk"][0] is None
        assert w10["target_quality_norm_next_wk"][0] is None
        assert w10["target_rework_norm_next_wk"][0] is None
        assert w10["target_inflow_pressure_norm_next_wk"][0] is None

    def test_t7_small_denominator_target_masking(self) -> None:
        """Scenario T7: When week t+1 has small denominator, TPS target is null but pr_merged target is preserved."""
        # 2 weeks for 1 repository
        w1 = date(2022, 1, 3)
        w2 = date(2022, 1, 10)
        repo_signals = pl.DataFrame(
            [
                {
                    "repo_key": "org/test",
                    "repo_name": "org/test",
                    "iso_year": 2022,
                    "iso_week": 1,
                    "week_start_date": w1,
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
                },
                {
                    "repo_key": "org/test",
                    "repo_name": "org/test",
                    "iso_year": 2022,
                    "iso_week": 2,
                    "week_start_date": w2,
                    "hours_missing": 0,
                    "pr_opened": 5,
                    "pr_closed": 4,
                    "pr_merged": 7,  # target_pr_merged_next_wk should be 7
                    "issue_opened": 3,
                    "issue_closed": 2,
                    "issue_reopened": 0,
                    "review_events": 2,  # < k_min_denom=3!
                    "review_changes_requested": 0,
                    "review_comments_valid": 5,
                },
            ],
            schema=REPO_WEEK_SIGNALS_SCHEMA,
        )
        global_signals = pl.DataFrame(
            [
                {
                    "iso_year": 2022,
                    "iso_week": 1,
                    "week_start_date": w1,
                    "hours_missing": 0,
                    "coverage_status": "complete",
                    "eligible_repos": 1,
                    "pr_opened": 5,
                    "pr_closed": 4,
                    "pr_merged": 4,
                    "issue_opened": 3,
                    "issue_closed": 2,
                    "issue_reopened": 0,
                    "review_events": 5,
                    "review_changes_requested": 1,
                    "review_comments_valid": 10,
                },
                {
                    "iso_year": 2022,
                    "iso_week": 2,
                    "week_start_date": w2,
                    "hours_missing": 0,
                    "coverage_status": "complete",
                    "eligible_repos": 1,
                    "pr_opened": 5,
                    "pr_closed": 4,
                    "pr_merged": 7,
                    "issue_opened": 3,
                    "issue_closed": 2,
                    "issue_reopened": 0,
                    "review_events": 2,  # < 3
                    "review_changes_requested": 0,
                    "review_comments_valid": 5,
                },
            ],
            schema=GLOBAL_WEEK_SIGNALS_SCHEMA,
        )

        repo_tgts, global_tgts = build_targets(repo_signals, global_signals)
        w1_repo = repo_tgts.filter(pl.col("week_start_date") == w1)
        assert w1_repo["target_pr_merged_next_wk"][0] == 7
        assert w1_repo["target_composite_tps_next_wk"][0] is None
        assert w1_repo["target_composite_class_next_wk"][0] is None

        w1_global = global_tgts.filter(pl.col("week_start_date") == w1)
        assert w1_global["target_pr_merged_next_wk"][0] == 7
        assert w1_global["target_pr_merged_per_repo_next_wk"][0] == 7.0
        assert w1_global["target_composite_tps_next_wk"][0] is None
        assert w1_global["target_composite_class_next_wk"][0] is None

    def test_final_week_boundary_targets_null(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Invariant A5: Final week of observation window has all targets null in both tables."""
        repo_tgts, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        final_week = date(2022, 5, 16)
        r_final = repo_tgts.filter(pl.col("week_start_date") == final_week)
        for row in r_final.to_dicts():
            assert row["target_pr_merged_next_wk"] is None
            assert row["target_composite_tps_next_wk"] is None
            assert row["target_composite_class_next_wk"] is None

        g_final = global_tgts.filter(pl.col("week_start_date") == final_week)
        assert g_final.height == 1
        assert g_final["target_pr_merged_next_wk"][0] is None
        assert g_final["target_pr_merged_per_repo_next_wk"][0] is None
        assert g_final["target_composite_tps_next_wk"][0] is None
        assert g_final["target_composite_class_next_wk"][0] is None

    def test_global_per_repo_target_calculation(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Verify target_pr_merged_per_repo_next_wk matches target_pr_merged_next_wk / next_eligible_repos."""
        _, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        complete_valid = global_tgts.filter(
            pl.col("target_pr_merged_next_wk").is_not_null()
        )
        assert complete_valid.height > 0
        for row in complete_valid.to_dicts():
            next_w = row["next_week_start_date"]
            next_row = global_tgts.filter(pl.col("week_start_date") == next_w)
            assert next_row.height == 1
            next_elig = next_row["eligible_repos"][0]
            expected = row["target_pr_merged_next_wk"] / next_elig
            assert row["target_pr_merged_per_repo_next_wk"] == pytest.approx(expected)

    def test_classification_threshold(self) -> None:
        """Verify class is 1 when tps >= tau_fixed, 0 when < tau_fixed, and null when tps is null."""
        # Custom config with tau_fixed=0.5
        cfg = PipelineConfig(tau_fixed=0.5)
        # Create signals where week 2 has TPS >= 0.5 and week 3 has TPS < 0.5
        w1 = date(2022, 1, 3)
        w2 = date(2022, 1, 10)
        w3 = date(2022, 1, 17)
        repo_signals = pl.DataFrame(
            [
                {
                    "repo_key": "org/test",
                    "repo_name": "org/test",
                    "iso_year": 2022,
                    "iso_week": 1,
                    "week_start_date": w1,
                    "hours_missing": 0,
                    "pr_opened": 10,
                    "pr_closed": 8,
                    "pr_merged": 8,
                    "issue_opened": 5,
                    "issue_closed": 4,
                    "issue_reopened": 1,
                    "review_events": 5,
                    "review_changes_requested": 1,
                    "review_comments_valid": 10,
                },
                {
                    "repo_key": "org/test",
                    "repo_name": "org/test",
                    "iso_year": 2022,
                    "iso_week": 2,
                    "week_start_date": w2,
                    "hours_missing": 0,
                    # High quality, low rework -> high TPS (>= 0.5)
                    "pr_opened": 10,
                    "pr_closed": 10,
                    "pr_merged": 10,
                    "issue_opened": 5,
                    "issue_closed": 5,
                    "issue_reopened": 0,
                    "review_events": 10,
                    "review_changes_requested": 0,
                    "review_comments_valid": 20,
                },
                {
                    "repo_key": "org/test",
                    "repo_name": "org/test",
                    "iso_year": 2022,
                    "iso_week": 3,
                    "week_start_date": w3,
                    "hours_missing": 0,
                    # High rework, high inflow backlog -> low TPS (< 0.5)
                    "pr_opened": 20,
                    "pr_closed": 0,
                    "pr_merged": 0,
                    "issue_opened": 20,
                    "issue_closed": 10,
                    "issue_reopened": 10,
                    "review_events": 10,
                    "review_changes_requested": 10,
                    "review_comments_valid": 0,
                },
            ],
            schema=REPO_WEEK_SIGNALS_SCHEMA,
        )
        global_signals = pl.DataFrame(
            [
                {
                    "iso_year": 2022,
                    "iso_week": i + 1,
                    "week_start_date": w,
                    "hours_missing": 0,
                    "coverage_status": "complete",
                    "eligible_repos": 1,
                    "pr_opened": 10,
                    "pr_closed": 10,
                    "pr_merged": 10,
                    "issue_opened": 5,
                    "issue_closed": 5,
                    "issue_reopened": 0,
                    "review_events": 10,
                    "review_changes_requested": 0,
                    "review_comments_valid": 10,
                }
                for i, w in enumerate([w1, w2, w3])
            ],
            schema=GLOBAL_WEEK_SIGNALS_SCHEMA,
        )
        repo_tgts, _ = build_targets(repo_signals, global_signals, cfg=cfg)

        # Row 1 targets week 2 (high TPS >= 0.5) -> class = 1
        r1 = repo_tgts.filter(pl.col("week_start_date") == w1)
        assert r1["target_composite_tps_next_wk"][0] >= 0.5
        assert r1["target_composite_class_next_wk"][0] == 1

        # Row 2 targets week 3 (low TPS < 0.5) -> class = 0
        r2 = repo_tgts.filter(pl.col("week_start_date") == w2)
        assert r2["target_composite_tps_next_wk"][0] < 0.5
        assert r2["target_composite_class_next_wk"][0] == 0

        # Row 3 targets week 4 (does not exist) -> class = null
        r3 = repo_tgts.filter(pl.col("week_start_date") == w3)
        assert r3["target_composite_tps_next_wk"][0] is None
        assert r3["target_composite_class_next_wk"][0] is None

    def test_sorting_and_uniqueness(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Invariants A2: Primary keys are strictly unique and sorted ascending."""
        repo_tgts, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        # Check repo-week uniqueness and sortedness
        repo_keys = list(zip(repo_tgts["repo_key"].to_list(), repo_tgts["week_start_date"].to_list()))
        assert len(repo_keys) == len(set(repo_keys)), "repo_week_targets keys are not unique"
        assert repo_keys == sorted(repo_keys), "repo_week_targets is not sorted by (repo_key, week_start_date)"

        # Check global-week uniqueness and sortedness
        global_dates = global_tgts["week_start_date"].to_list()
        assert len(global_dates) == len(set(global_dates)), "global_week_targets dates are not unique"
        assert global_dates == sorted(global_dates), "global_week_targets is not sorted by week_start_date"

    def test_invariants_a3_a6(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """Verify Invariant A3 (Monday alignment and 7-day offset) and A6 (Target boundedness)."""
        repo_tgts, global_tgts = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )
        for df, name in [(repo_tgts, "repo"), (global_tgts, "global")]:
            # A3: week_start_date is Monday (weekday == 1 in Polars / 0 in Python)
            weekdays = df["week_start_date"].dt.weekday().to_list()
            assert all(w == 1 for w in weekdays), f"Not all {name} dates are Monday"

            # next_week_start_date == week_start_date + 7 days
            offsets = (df["next_week_start_date"] - df["week_start_date"]).to_list()
            assert all(o == timedelta(days=7) for o in offsets)

            # A6: Boundedness of continuous targets
            for col_name in [
                "target_composite_tps_next_wk",
                "target_quality_norm_next_wk",
                "target_rework_norm_next_wk",
                "target_inflow_pressure_norm_next_wk",
            ]:
                vals = df[col_name].drop_nulls().to_list()
                assert all(0.0 <= v <= 1.0 for v in vals), f"{name} {col_name} value out of [0, 1]"

            # A6: Class target in {0, 1}
            class_vals = df["target_composite_class_next_wk"].drop_nulls().to_list()
            assert all(v in (0, 1) for v in class_vals), f"{name} class target not in {{0, 1}}"


class TestStaticConstraints:
    """Verify strict prohibition of pandas, .shift, .map_elements, to_numpy in targets.py."""

    def test_no_prohibited_methods_in_targets_module(self) -> None:
        source_path = Path("src/software_team_performance/target_pipeline/targets.py")
        text = source_path.read_text(encoding="utf-8")

        assert "import pandas" not in text, "Prohibited 'import pandas' found in targets.py"
        assert ".to_pandas(" not in text, "Prohibited '.to_pandas(' found in targets.py"
        assert "to_numpy" not in text, "Prohibited 'to_numpy' found in targets.py"
        assert ".shift(" not in text, "Prohibited '.shift(' found in targets.py"
        assert ".map_elements(" not in text, "Prohibited '.map_elements(' found in targets.py"
        assert "TODO" not in text, "Placeholder 'TODO' found in targets.py"
        assert "NotImplementedError" not in text, "Placeholder 'NotImplementedError' found in targets.py"
