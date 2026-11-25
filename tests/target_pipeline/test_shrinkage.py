"""Unit tests for Empirical Bayes / Beta-Binomial shrinkage in targets.py.

Covers:
- T-EB1: Causal non-leakage invariant under future signal perturbation.
- T-EB2: Repository recovery with zero GitHub Issue closures (active PR/reviews).
- T-EB3: Asymptotic consistency (n -> inf) and shrinkage interval (n = 1).
- T-EB4: Schema conformance, bounded targets [0, 1], and calendar invariants.
- T-EB5: Prior modes ("fixed", "mom") and activity gate contract validation.
"""

from __future__ import annotations

from datetime import date, timedelta
import polars as pl
import pytest

from software_team_performance.target_pipeline.config import PipelineConfig, TpsWeights
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    PipelineContractError,
    assert_exact_schema,
)
from software_team_performance.target_pipeline.targets import (
    build_targets_shrinkage,
    compute_causal_eb_priors,
    compute_components,
    compute_components_shrinkage,
)


class TestShrinkageTargets:
    """Test suite for Empirical Bayes shrinkage components and target generation."""

    def test_t_eb1_causal_non_leakage_perturbation(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T-EB1: Perturbing signals at t > t0 must not change priors at t <= t0 or targets at next_week <= t0."""
        weeks = synthetic_repo_week_signals["week_start_date"].unique().sort().to_list()
        assert len(weeks) >= 4
        t0 = weeks[len(weeks) // 2]

        # 1. Base priors and targets
        priors_orig = compute_causal_eb_priors(
            synthetic_repo_week_signals, cfg=small_cfg, prior_mode="fixed", m_prior=3.0
        )
        repo_tgt_orig, _ = build_targets_shrinkage(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
            m_prior=3.0,
        )

        # 2. Perturb future signals (week_start_date > t0) by 10x
        perturbed_signals = synthetic_repo_week_signals.with_columns(
            [
                pl.when(pl.col("week_start_date") > t0)
                .then(pl.col(sig) * 10)
                .otherwise(pl.col(sig))
                .alias(sig)
                for sig in ATOMIC_SIGNALS
            ]
        )
        priors_pert = compute_causal_eb_priors(
            perturbed_signals, cfg=small_cfg, prior_mode="fixed", m_prior=3.0
        )
        repo_tgt_pert, _ = build_targets_shrinkage(
            perturbed_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
            m_prior=3.0,
        )

        # 3. Assert priors at origin_week <= t0 are bitwise identical
        priors_orig_hist = priors_orig.filter(pl.col("origin_week") <= t0)
        priors_pert_hist = priors_pert.filter(pl.col("origin_week") <= t0)
        assert priors_orig_hist.equals(priors_pert_hist)

        # 4. Assert next-week targets with next_week_start_date <= t0 are bitwise identical
        tgt_orig_hist = repo_tgt_orig.filter(pl.col("next_week_start_date") <= t0)
        tgt_pert_hist = repo_tgt_pert.filter(pl.col("next_week_start_date") <= t0)
        assert tgt_orig_hist.equals(tgt_pert_hist)

    def test_t_eb2_no_issue_repo_recovery(self, small_cfg: PipelineConfig) -> None:
        """T-EB2: Repos with active PRs/reviews but issue_closed = 0 produce null in k=3, but valid TPS in shrinkage."""
        df_week = pl.DataFrame(
            {
                "repo_key": ["org/no-issues"],
                "week_start_date": [date(2022, 1, 3)],
                "pr_opened": [5],
                "pr_closed": [5],
                "pr_merged": [5],
                "issue_opened": [0],
                "issue_closed": [0],  # No issues closed on GitHub
                "issue_reopened": [0],
                "review_events": [5],
                "review_changes_requested": [0],
                "review_comments_valid": [5],
            }
        )

        # Original k=3 masking: issue_closed < 3 -> issue_reopen is null -> rework is null -> tps_norm is null
        orig_comp = compute_components(df_week, cfg=small_cfg, k_min_denom=3)
        assert orig_comp["issue_reopen"][0] is None
        assert orig_comp["rework"][0] is None
        assert orig_comp["tps_norm"][0] is None

        # Shrinkage priors table
        priors = pl.DataFrame(
            {
                "origin_week": [date(2022, 1, 3)],
                "mu_cov": [0.80],
                "M_cov": [3.0],
                "mu_depth": [1.0],
                "M_depth": [3.0],
                "mu_rej": [0.05],
                "M_rej": [3.0],
                "mu_reop": [0.05],  # Prior reopen rate = 5%
                "M_reop": [3.0],
                "mu_inflow": [0.10],
                "M_inflow": [3.0],
                "valid_samples": [500],
            }
        )

        shrunk_comp = compute_components_shrinkage(
            df_week, priors, cfg=small_cfg, activity_gate="pr_or_review_active"
        )
        # issue_reopen should shrink cleanly to prior mean mu_reop
        assert shrunk_comp["issue_reopen"][0] == pytest.approx(0.05)
        assert shrunk_comp["tps_norm"][0] is not None
        assert 0.0 <= shrunk_comp["tps_norm"][0] <= 1.0

    def test_t_eb3_asymptotic_consistency_and_interval(self, small_cfg: PipelineConfig) -> None:
        """T-EB3: Large sample n -> inf converges to sample ratio; small sample n = 1 strictly in (mu, x/n)."""
        mu_val = 0.50
        m_prior_val = 3.0

        priors = pl.DataFrame(
            {
                "origin_week": [date(2022, 1, 3)],
                "mu_cov": [mu_val],
                "M_cov": [m_prior_val],
                "mu_depth": [1.0],
                "M_depth": [m_prior_val],
                "mu_rej": [0.05],
                "M_rej": [m_prior_val],
                "mu_reop": [0.05],
                "M_reop": [m_prior_val],
                "mu_inflow": [0.10],
                "M_inflow": [m_prior_val],
                "valid_samples": [500],
            }
        )

        # 1. Asymptotic consistency: n = 10,000, x = 5,000 -> sample ratio = 0.5000
        df_large = pl.DataFrame(
            {
                "repo_key": ["org/large"],
                "week_start_date": [date(2022, 1, 3)],
                "pr_opened": [10000],
                "pr_closed": [10000],
                "pr_merged": [10000],
                "issue_opened": [1000],
                "issue_closed": [1000],
                "issue_reopened": [50],
                "review_events": [5000],  # coverage = 5000 / 10000 = 0.5000
                "review_changes_requested": [250],
                "review_comments_valid": [5000],
            }
        )
        res_large = compute_components_shrinkage(df_large, priors, cfg=small_cfg)
        shrunk_cov = res_large["review_coverage"][0]
        # (5000 + 3 * 0.5) / (10000 + 3) = 5001.5 / 10003 = 0.50000
        assert abs(shrunk_cov - 0.50) < 1e-3

        # 2. Small sample interval: n = 1, x = 1 (sample ratio = 1.0 > mu = 0.5)
        df_small_1 = pl.DataFrame(
            {
                "repo_key": ["org/small1"],
                "week_start_date": [date(2022, 1, 3)],
                "pr_opened": [1],
                "pr_closed": [1],
                "pr_merged": [1],
                "issue_opened": [0],
                "issue_closed": [0],
                "issue_reopened": [0],
                "review_events": [1],  # x = 1, n = 1
                "review_changes_requested": [0],
                "review_comments_valid": [1],
            }
        )
        res_small_1 = compute_components_shrinkage(df_small_1, priors, cfg=small_cfg)
        cov_1 = res_small_1["review_coverage"][0]
        # Shrunk value must be strictly between mu_val (0.50) and sample ratio (1.0)
        assert mu_val < cov_1 < 1.0
        # Expected: (1 + 3 * 0.5) / (1 + 3) = 2.5 / 4 = 0.625
        assert cov_1 == pytest.approx(0.625)

        # 3. Small sample interval: n = 1, x = 0 (sample ratio = 0.0 < mu = 0.5)
        df_small_0 = pl.DataFrame(
            {
                "repo_key": ["org/small0"],
                "week_start_date": [date(2022, 1, 3)],
                "pr_opened": [1],
                "pr_closed": [1],
                "pr_merged": [1],
                "issue_opened": [0],
                "issue_closed": [0],
                "issue_reopened": [0],
                "review_events": [0],  # x = 0, n = 1 -> coverage
                "review_changes_requested": [0],
                "review_comments_valid": [0],
            }
        )
        # For review_coverage, when pr_opened=1 and review_events=0, gate with any_activity
        res_small_0 = compute_components_shrinkage(
            df_small_0, priors, cfg=small_cfg, activity_gate="any_activity"
        )
        cov_0 = res_small_0["review_coverage"][0]
        assert 0.0 < cov_0 < mu_val
        # Expected: (0 + 3 * 0.5) / (1 + 3) = 1.5 / 4 = 0.375
        assert cov_0 == pytest.approx(0.375)

    def test_t_eb4_schema_and_assertions(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T-EB4: build_targets_shrinkage strictly adheres to REPO and GLOBAL schemas and boundary constraints."""
        repo_tgt, glob_tgt = build_targets_shrinkage(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
            prior_mode="fixed",
            m_prior=3.0,
            activity_gate="pr_or_review_active",
        )

        assert_exact_schema(repo_tgt, REPO_WEEK_TARGETS_SCHEMA, context="test.repo_targets")
        assert_exact_schema(glob_tgt, GLOBAL_WEEK_TARGETS_SCHEMA, context="test.global_targets")

        # Monday alignment and exact 7-day step
        for df in [repo_tgt, glob_tgt]:
            mondays = df.select(
                (pl.col("week_start_date").dt.weekday() == 1).all().alias("m1"),
                (pl.col("next_week_start_date").dt.weekday() == 1).all().alias("m2"),
                ((pl.col("next_week_start_date") - pl.col("week_start_date")) == pl.duration(days=7))
                .all()
                .alias("step_7"),
            )
            assert mondays["m1"][0]
            assert mondays["m2"][0]
            assert mondays["step_7"][0]

        # Boundedness
        float_cols = [
            "target_composite_tps_next_wk",
            "target_quality_norm_next_wk",
            "target_rework_norm_next_wk",
            "target_inflow_pressure_norm_next_wk",
        ]
        for c in float_cols:
            vals = repo_tgt[c].drop_nulls()
            if vals.len() > 0:
                assert vals.min() >= -1e-9
                assert vals.max() <= 1.0 + 1e-9

        classes = repo_tgt["target_composite_class_next_wk"].drop_nulls().unique().to_list()
        assert set(classes).issubset({0, 1})

    def test_t_eb5_prior_modes_and_contracts(
        self,
        synthetic_repo_week_signals: pl.DataFrame,
        synthetic_global_week_signals: pl.DataFrame,
        small_cfg: PipelineConfig,
    ) -> None:
        """T-EB5: Verify prior modes ('fixed', 'mom'), gate modes, and invalid contract error handling."""
        # 1. "mom" mode execution
        repo_tgt_mom, _ = build_targets_shrinkage(
            synthetic_repo_week_signals,
            synthetic_global_week_signals,
            cfg=small_cfg,
            prior_mode="mom",
            m_prior=3.0,
        )
        assert repo_tgt_mom.height == synthetic_repo_week_signals.height

        # 2. Invalid prior_mode
        with pytest.raises(PipelineContractError):
            compute_causal_eb_priors(synthetic_repo_week_signals, prior_mode="invalid")

        # 3. Invalid m_prior
        with pytest.raises(PipelineContractError):
            compute_causal_eb_priors(synthetic_repo_week_signals, m_prior=-1.0)

        # 4. Invalid activity_gate
        priors = compute_causal_eb_priors(synthetic_repo_week_signals, cfg=small_cfg)
        with pytest.raises(PipelineContractError):
            compute_components_shrinkage(
                synthetic_repo_week_signals, priors, activity_gate="invalid"
            )
