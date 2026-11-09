"""Unit and invariant tests for target comparison, sensitivity suite, and runtime assertions."""

from __future__ import annotations

from datetime import date, timedelta
import math

import polars as pl
import pytest

from software_team_performance.target_pipeline.assertions import run_all_assertions
from software_team_performance.target_pipeline.comparison import (
    compute_series_diagnostics,
    compute_signal_distributions,
    compare_global_targets,
    compare_repo_targets,
)
from software_team_performance.target_pipeline.config import PipelineConfig, TpsWeights
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    PipelineAssertionError,
)
from software_team_performance.target_pipeline.sensitivity import (
    compute_cohen_kappa,
    compute_s1_pooled_params,
    compute_s2_thresholds,
    compute_spearman_rho,
    run_sensitivity_suite,
)


class TestComparisonModule:
    """Tests for distribution statistics, sequence diagnostics, and target comparisons."""

    def test_compute_signal_distributions_standard(
        self, synthetic_repo_week_signals: pl.DataFrame
    ) -> None:
        dist = compute_signal_distributions(synthetic_repo_week_signals)
        assert len(dist) == 9
        for sig in ATOMIC_SIGNALS:
            assert sig in dist
            entry = dist[sig]
            assert "zero_week_pct" in entry
            assert "skew" in entry
            assert "p99" in entry
            assert "median" in entry
            assert "p99_over_median" in entry

    def test_compute_signal_distributions_zero_median_handling(self) -> None:
        # Create series where median is 0
        df = pl.DataFrame(
            {
                "pr_opened": [0, 0, 0, 0, 10],
                **{sig: [1] * 5 for sig in ATOMIC_SIGNALS if sig != "pr_opened"},
            }
        )
        dist = compute_signal_distributions(df)
        assert dist["pr_opened"]["median"] == 0.0
        assert dist["pr_opened"]["p99_over_median"] is None
        assert dist["pr_opened"]["p99_over_median_null_reason"] == "median_is_zero"

    def test_compute_series_diagnostics_drift_and_gap_safe_acf(self) -> None:
        # Create sequence with an intentional gap (skip week 3)
        weeks = [
            date(2022, 1, 3),
            date(2022, 1, 10),
            # Missing 2022-01-17
            date(2022, 1, 24),
            date(2022, 1, 31),
            date(2022, 2, 7),
        ]
        vals = [10.0, 12.0, 20.0, 22.0, 25.0]
        df_seq = pl.DataFrame({"week_start_date": weeks, "val": vals})
        cfg_5wk = PipelineConfig(
            window_start=date(2022, 1, 3),
            window_end=date(2022, 2, 7),
        )

        diag = compute_series_diagnostics(
            df_seq, "val", cfg=cfg_5wk
        )
        assert diag["n_obs"] == 5
        assert diag["mean"] is not None
        assert diag["drift_ratio"] is not None

        # ACF requires at least acf_min_pairs (default 12), so for 5 rows it must be None
        assert diag["acf"]["lag_1"] is None
        assert diag["acf"]["lag_1_null_reason"] == "insufficient_pairs"

    def test_compute_series_diagnostics_acf_calculation(self) -> None:
        # Construct 20 consecutive weeks with enough pairs for acf_min_pairs=4
        weeks = [date(2022, 1, 3) + timedelta(days=7 * i) for i in range(20)]
        vals = [float(i) for i in range(20)]
        df_seq = pl.DataFrame({"week_start_date": weeks, "val": vals})

        cfg = PipelineConfig(
            window_start=date(2022, 1, 3),
            window_end=date(2022, 5, 16),
            acf_min_pairs=4,
        )
        diag = compute_series_diagnostics(df_seq, "val", cfg=cfg)
        assert diag["acf"]["lag_1"] is not None
        assert math.isclose(diag["acf"]["lag_1"], 1.0, abs_tol=1e-3)

    def test_compare_global_targets(
        self,
        synthetic_global_week_targets: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        comp_dict, div_cases = compare_global_targets(
            synthetic_global_week_targets, cfg=small_cfg
        )
        assert "n_valid_weeks" in comp_dict
        assert "target_pr_merged_series" in comp_dict
        assert "target_composite_tps_series" in comp_dict
        assert isinstance(div_cases, list)

    def test_compare_repo_targets_independent_aggregation(
        self,
        synthetic_repo_week_targets: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        res = compare_repo_targets(synthetic_repo_week_targets, cfg=small_cfg)
        assert res["valid_repo_count"] == 3
        metrics = res["metrics"]
        assert "target_non_null_pct" in metrics
        assert "class_positive_rate" in metrics
        assert "pearson_r" in metrics
        assert "evaluation_protocol" in res
        assert res["evaluation_protocol"]["split_strategy"] == "temporal_split_by_week_start_date"


class TestSensitivityModule:
    """Tests for S1 through S5 sensitivity suite and helper functions."""

    def test_pure_polars_metric_helpers(self) -> None:
        # Spearman rho
        s1 = pl.Series("x", [1.0, 2.0, 3.0, 4.0, 5.0])
        s2 = pl.Series("y", [2.0, 4.0, 6.0, 8.0, 10.0])
        rho = compute_spearman_rho(s1, s2)
        assert rho is not None
        assert math.isclose(rho, 1.0, abs_tol=1e-5)

        # Cohen's kappa
        c1 = pl.Series("c1", [1, 0, 1, 1, 0])
        c2 = pl.Series("c2", [1, 0, 1, 1, 0])
        kappa = compute_cohen_kappa(c1, c2)
        assert kappa is not None
        assert math.isclose(kappa, 1.0, abs_tol=1e-5)

    def test_s1_and_s2_historical_causal_helpers(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        df_s1 = compute_s1_pooled_params(synthetic_repo_week_signals, cfg=small_cfg)
        assert "origin_week" in df_s1.columns
        assert "L_tps" in df_s1.columns
        assert "U_tps" in df_s1.columns

        df_s2 = compute_s2_thresholds(synthetic_repo_week_signals, cfg=small_cfg)
        assert "origin_week" in df_s2.columns
        assert "tau_t" in df_s2.columns

    def test_t1_causal_non_leakage_perturbation(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T1/A8: Perturbing signals after origin week t0 must leave t0 parameters identical."""
        unique_weeks = (
            synthetic_repo_week_signals["week_start_date"].unique().sort().to_list()
        )
        t0 = unique_weeks[len(unique_weeks) // 2]

        orig_s1 = compute_s1_pooled_params(synthetic_repo_week_signals, cfg=small_cfg).filter(
            pl.col("origin_week") == t0
        )
        orig_s2 = compute_s2_thresholds(synthetic_repo_week_signals, cfg=small_cfg).filter(
            pl.col("origin_week") == t0
        )

        # Perturb future data (week_start_date > t0) by 10x
        perturbed_signals = synthetic_repo_week_signals.with_columns(
            [
                pl.when(pl.col("week_start_date") > t0)
                .then(pl.col(sig) * 10)
                .otherwise(pl.col(sig))
                .alias(sig)
                for sig in ATOMIC_SIGNALS
            ]
        )

        pert_s1 = compute_s1_pooled_params(perturbed_signals, cfg=small_cfg).filter(
            pl.col("origin_week") == t0
        )
        pert_s2 = compute_s2_thresholds(perturbed_signals, cfg=small_cfg).filter(
            pl.col("origin_week") == t0
        )

        assert orig_s1.equals(pert_s1)
        assert orig_s2.equals(pert_s2)

    def test_run_sensitivity_suite_structure(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        synthetic_repo_week_targets: pl.DataFrame,
        synthetic_global_week_targets: pl.DataFrame,
        synthetic_raw_events: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        from software_team_performance.target_pipeline.signals import extract_signal_events
        from software_team_performance.target_pipeline.cleaning import clean_raw_events

        # Obtain signal events
        df_cleaned, _ = clean_raw_events(synthetic_raw_events, cfg=small_cfg)
        df_signal_events, _ = extract_signal_events(df_cleaned, cfg=small_cfg)

        suite = run_sensitivity_suite(
            repo_week_signals=synthetic_repo_week_signals,
            global_week_signals=synthetic_global_week_signals,
            repo_week_targets=synthetic_repo_week_targets,
            global_week_targets=synthetic_global_week_targets,
            df_signal_events=df_signal_events,
            df_week_cov=synthetic_week_coverage,
            cfg=small_cfg,
        )

        assert "S1_pooled_normalization" in suite
        assert "S2_historical_threshold" in suite
        assert "S3_bot_review_inclusion" in suite
        assert "S4_k_min_denom_sensitivity" in suite
        assert "S5_weights_sensitivity" in suite

        s5 = suite["S5_weights_sensitivity"]
        assert "robust" in s5
        assert "baselines" in s5
        assert "single_factor_grid" in s5
        assert "joint_random_summary" in s5


class TestAssertionsModule:
    """Tests for invariant assertions A1 through A8."""

    def test_run_all_assertions_passes_on_synthetic_data(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        from software_team_performance.target_pipeline.signals import extract_signal_events
        from software_team_performance.target_pipeline.cleaning import clean_raw_events
        from software_team_performance.target_pipeline.targets import build_targets

        df_cleaned, _ = clean_raw_events(synthetic_raw_events, cfg=small_cfg)
        df_signal_events, _ = extract_signal_events(df_cleaned, cfg=small_cfg)

        repo_week_targets, global_week_targets = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )

        res = run_all_assertions(
            repo_week_targets=repo_week_targets,
            global_week_targets=global_week_targets,
            df_week_cov=synthetic_week_coverage,
            df_signal_events=df_signal_events,
            cfg=small_cfg,
            raise_on_fail=True,
        )

        for key in ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]:
            assert key in res
            assert res[key]["status"] == "PASS"

    def test_a4_incomplete_week_failure_detection(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        from software_team_performance.target_pipeline.signals import extract_signal_events
        from software_team_performance.target_pipeline.cleaning import clean_raw_events
        from software_team_performance.target_pipeline.targets import build_targets

        df_cleaned, _ = clean_raw_events(synthetic_raw_events, cfg=small_cfg)
        df_signal_events, _ = extract_signal_events(df_cleaned, cfg=small_cfg)

        repo_week_targets, global_week_targets = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )

        # Illegally inject week 10 (incomplete week: 2022-03-07) into repo_week_targets
        corrupted_row = repo_week_targets.slice(0, 1).with_columns(
            pl.lit(date(2022, 3, 7)).alias("week_start_date"),
            pl.lit(date(2022, 3, 14)).alias("next_week_start_date"),
        )
        corrupted_repo_targets = pl.concat([repo_week_targets, corrupted_row]).sort(
            ["repo_key", "week_start_date"]
        )

        with pytest.raises(PipelineAssertionError, match="A4"):
            run_all_assertions(
                repo_week_targets=corrupted_repo_targets,
                global_week_targets=global_week_targets,
                df_week_cov=synthetic_week_coverage,
                df_signal_events=df_signal_events,
                cfg=small_cfg,
                raise_on_fail=True,
            )

        # Verify raise_on_fail=False captures FAIL status
        res = run_all_assertions(
            repo_week_targets=corrupted_repo_targets,
            global_week_targets=global_week_targets,
            df_week_cov=synthetic_week_coverage,
            df_signal_events=df_signal_events,
            cfg=small_cfg,
            raise_on_fail=False,
        )
        assert res["A4"]["status"] == "FAIL"

    def test_a6_boundedness_failure_detection(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        synthetic_raw_events: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        from software_team_performance.target_pipeline.signals import extract_signal_events
        from software_team_performance.target_pipeline.cleaning import clean_raw_events
        from software_team_performance.target_pipeline.targets import build_targets

        df_cleaned, _ = clean_raw_events(synthetic_raw_events, cfg=small_cfg)
        df_signal_events, _ = extract_signal_events(df_cleaned, cfg=small_cfg)

        repo_week_targets, global_week_targets = build_targets(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
        )

        # Corrupt non-null tps_norm to exceed 1.0 (without corrupting gap/terminal nulls)
        corrupted_targets = repo_week_targets.with_columns(
            pl.when(pl.col("target_composite_tps_next_wk").is_not_null())
            .then(1.5)
            .otherwise(None)
            .alias("target_composite_tps_next_wk")
        )

        with pytest.raises(PipelineAssertionError, match="A6"):
            run_all_assertions(
                repo_week_targets=corrupted_targets,
                global_week_targets=global_week_targets,
                df_week_cov=synthetic_week_coverage,
                df_signal_events=df_signal_events,
                cfg=small_cfg,
                raise_on_fail=True,
            )
