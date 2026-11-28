from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import polars as pl

from software_team_performance.evaluation.config import (
    WEIGHT_SENSITIVITY_SCHEMES,
    ActivityTierBinary,
    ActivityTierTertile,
    EvaluationTestPartition,
)
from software_team_performance.evaluation.metrics import (
    compute_point_metrics,
    safe_spearman_with_pvalue,
)
from software_team_performance.evaluation.schemas import (
    ActivityCutpoints,
    WeightSensitivitySummary,
)
from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import TpsWeights
from software_team_performance.features_targets.targets import compute_tps_from_bounds
from software_team_performance.training.bundles import (
    FrozenModelBundle,
    fit_frozen_model_bundle,
    predict_frozen_bundle,
)
from software_team_performance.training.config import (
    DEFAULT_COLLINEARITY_THRESHOLD,
    LearnerKind,
    TargetKind,
)


def _compute_past_activity_series(frame: pl.DataFrame) -> np.ndarray:
    commits = frame["past_14d_raw_commits"].fill_null(0.0).cast(pl.Float64).to_numpy()
    issues = frame["past_14d_raw_closed_issues"].fill_null(0.0).cast(pl.Float64).to_numpy()
    prs = frame["naive_pr_merged_14d"].fill_null(0.0).cast(pl.Float64).to_numpy()
    return commits + issues + prs


def fit_causal_activity_cutpoints(train_val_df: pl.DataFrame) -> ActivityCutpoints:
    if train_val_df.height == 0:
        raise ValueError("Cannot fit causal activity cutpoints on an empty frame")
    act = _compute_past_activity_series(train_val_df)
    q_low, q_med, q_high = np.quantile(act, [1.0 / 3.0, 0.5, 2.0 / 3.0])
    return ActivityCutpoints(
        binary_median_threshold=float(q_med),
        tertile_low_threshold=float(q_low),
        tertile_high_threshold=float(q_high),
        train_row_count=train_val_df.height,
        train_zero_rate=float(np.mean(act <= 0.0)),
    )


def assign_causal_activity_tiers(
    frame: pl.DataFrame,
    cutpoints: ActivityCutpoints,
) -> pl.DataFrame:
    act = (
        pl.col("past_14d_raw_commits").fill_null(0.0).cast(pl.Float64)
        + pl.col("past_14d_raw_closed_issues").fill_null(0.0).cast(pl.Float64)
        + pl.col("naive_pr_merged_14d").fill_null(0.0).cast(pl.Float64)
    )
    binary_expr = (
        pl.when(pl.col("past_14d_activity") <= cutpoints.binary_median_threshold)
        .then(pl.lit(ActivityTierBinary.LOW.value))
        .otherwise(pl.lit(ActivityTierBinary.HIGH.value))
        .alias("past_activity_tier_binary")
    )
    if cutpoints.tertile_low_threshold < cutpoints.tertile_high_threshold:
        tertile_expr = (
            pl.when(pl.col("past_14d_activity") <= cutpoints.tertile_low_threshold)
            .then(pl.lit(ActivityTierTertile.LOW.value))
            .when(pl.col("past_14d_activity") <= cutpoints.tertile_high_threshold)
            .then(pl.lit(ActivityTierTertile.MEDIUM.value))
            .otherwise(pl.lit(ActivityTierTertile.HIGH.value))
            .alias("past_activity_tier_tertile")
        )
    else:
        tertile_expr = (
            pl.when(pl.col("past_14d_activity") <= cutpoints.tertile_low_threshold)
            .then(pl.lit(ActivityTierTertile.LOW.value))
            .otherwise(pl.lit(ActivityTierTertile.HIGH.value))
            .alias("past_activity_tier_tertile")
        )
    return frame.with_columns(act.alias("past_14d_activity")).with_columns(
        binary_expr,
        tertile_expr,
    )


def attach_region_and_activity_metadata(
    frame: pl.DataFrame,
    selection_manifest_df: pl.DataFrame,
    cutpoints: ActivityCutpoints,
) -> pl.DataFrame:
    region_meta = (
        selection_manifest_df.select(["org_name", "repo_name", "continent", "subregion", "country"])
        .unique(subset=["org_name", "repo_name"], maintain_order=True)
    )
    joined = frame.join(region_meta, on=["org_name", "repo_name"], how="left")
    missing = joined.filter(pl.col("continent").is_null()).height
    if missing > 0:
        raise AssertionError(f"Missing region metadata for {missing} rows after Step 1 manifest join")
    return assign_causal_activity_tiers(joined, cutpoints)


def run_stratification_audit(
    predictions_df: pl.DataFrame,
    train_naive_mae_map: Mapping[TargetKind, float],
) -> pl.DataFrame:
    dimensions = (
        "continent",
        "subregion",
        "past_activity_tier_binary",
        "past_activity_tier_tertile",
        "org_name",
        "repo_name",
    )
    rows: list[dict[str, object]] = []
    for partition in (
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
    ):
        part_df = predictions_df.filter(pl.col("partition") == partition.value)
        for dimension in dimensions:
            groups = part_df.partition_by(dimension, as_dict=True, maintain_order=True)
            for key_tuple, group_df in groups.items():
                stratum_val = str(key_tuple[0] if isinstance(key_tuple, tuple) else key_tuple)
                n_rows = group_df.height
                n_orgs = int(group_df["org_name"].n_unique())
                n_repos = int(group_df.select(["org_name", "repo_name"]).unique().height)
                for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
                    t_key = target_kind.value
                    y_true = group_df[f"{t_key}_y_true"].to_numpy()
                    y_naive = group_df[f"{t_key}_y_pred_naive"].to_numpy()
                    scale = float(train_naive_mae_map[target_kind])
                    for learner_kind in (
                        LearnerKind.NAIVE,
                        LearnerKind.ELASTICNET,
                        LearnerKind.XGBOOST,
                    ):
                        l_key = learner_kind.value
                        y_pred = group_df[f"{t_key}_y_pred_{l_key}"].to_numpy()
                        metrics = compute_point_metrics(y_true, y_pred, y_naive, scale)
                        rows.append(
                            {
                                "partition": partition.value,
                                "dimension": dimension,
                                "stratum": stratum_val,
                                "target_kind": t_key,
                                "learner_kind": l_key,
                                "n_rows": n_rows,
                                "n_orgs": n_orgs,
                                "n_repos": n_repos,
                                "mae": metrics["mae"],
                                "rmse": metrics["rmse"],
                                "mase": metrics["mase"],
                                "skill_mae": metrics["skill_mae"],
                                "skill_rmse": metrics["skill_rmse"],
                                "spearman_rho": metrics["spearman_rho"],
                                "spearman_p_value": metrics["spearman_p_value"],
                            }
                        )
    schema: dict[str, pl.DataType] = {
        "partition": pl.String,
        "dimension": pl.String,
        "stratum": pl.String,
        "target_kind": pl.String,
        "learner_kind": pl.String,
        "n_rows": pl.Int64,
        "n_orgs": pl.Int64,
        "n_repos": pl.Int64,
        "mae": pl.Float64,
        "rmse": pl.Float64,
        "mase": pl.Float64,
        "skill_mae": pl.Float64,
        "skill_rmse": pl.Float64,
        "spearman_rho": pl.Float64,
        "spearman_p_value": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema).sort(
        ["partition", "dimension", "target_kind", "learner_kind", "stratum"]
    )


def run_tps_weight_sensitivity(
    core_train_val_df: pl.DataFrame,
    test_frames_by_partition: Mapping[EvaluationTestPartition, pl.DataFrame],
    frozen_tps_xgb_bundle: FrozenModelBundle,
    frozen_tps_en_bundle: FrozenModelBundle,
    feature_names: Sequence[str],
    family_map: Mapping[str, str],
    *,
    schemes: Mapping[str, TpsWeights] = WEIGHT_SENSITIVITY_SCHEMES,
    collinearity_threshold: float = DEFAULT_COLLINEARITY_THRESHOLD,
    seed: int = GLOBAL_RANDOM_SEED,
    n_jobs: int = -1,
) -> tuple[pl.DataFrame, list[WeightSensitivitySummary]]:
    if frozen_tps_xgb_bundle.tps_bounds is None:
        raise AssertionError("Frozen TPS XGBoost bundle must carry frozen tps_bounds")

    w0_targets: dict[EvaluationTestPartition, np.ndarray] = {}
    w0_frozen_preds: dict[EvaluationTestPartition, tuple[np.ndarray, np.ndarray]] = {}
    for partition, test_df in test_frames_by_partition.items():
        y_true_w0, y_xgb_w0, _ = predict_frozen_bundle(frozen_tps_xgb_bundle, test_df)
        _, y_en_w0, _ = predict_frozen_bundle(frozen_tps_en_bundle, test_df)
        w0_targets[partition] = y_true_w0
        w0_frozen_preds[partition] = (y_xgb_w0, y_en_w0)

    detailed_rows: list[dict[str, object]] = []
    summaries_raw: list[dict[str, object]] = []
    w0_rankings: dict[EvaluationTestPartition, tuple[list[str], list[str]]] = {}

    for scheme_name, weights in schemes.items():
        if scheme_name == "W0_baseline":
            xgb_bundle = frozen_tps_xgb_bundle
            en_bundle = frozen_tps_en_bundle
        else:
            xgb_bundle = fit_frozen_model_bundle(
                core_train_val_df,
                feature_names,
                family_map,
                TargetKind.TPS,
                LearnerKind.XGBOOST,
                frozen_tps_xgb_bundle.winning_hyperparameters,
                collinearity_threshold=collinearity_threshold,
                tps_weights=weights,
                seed=seed,
                n_jobs=n_jobs,
            )
            en_bundle = fit_frozen_model_bundle(
                core_train_val_df,
                feature_names,
                family_map,
                TargetKind.TPS,
                LearnerKind.ELASTICNET,
                frozen_tps_en_bundle.winning_hyperparameters,
                collinearity_threshold=collinearity_threshold,
                tps_weights=weights,
                seed=seed,
                n_jobs=n_jobs,
            )

        for partition in (
            EvaluationTestPartition.CORE_INTERNAL_TEST,
            EvaluationTestPartition.EXTERNAL_OOS_TEST,
        ):
            test_df = test_frames_by_partition[partition]
            y_true_m, y_xgb_m, y_naive_m = predict_frozen_bundle(xgb_bundle, test_df)
            _, y_en_m, _ = predict_frozen_bundle(en_bundle, test_df)

            if scheme_name != "W0_baseline" and xgb_bundle.tps_bounds is not None:
                y_true_check = (
                    compute_tps_from_bounds(
                        test_df,
                        xgb_bundle.tps_bounds,
                        prefix="target_raw_",
                        weights=weights,
                    )["tps"]
                    .cast(pl.Float64)
                    .to_numpy()
                )
                if not np.allclose(y_true_m, y_true_check, atol=1e-12):
                    raise AssertionError(f"Weight sensitivity target mismatch for {scheme_name}")

            y_true_w0 = w0_targets[partition]
            y_xgb_w0, y_en_w0 = w0_frozen_preds[partition]
            target_corr_w0, _ = safe_spearman_with_pvalue(y_true_w0, y_true_m)
            frozen_xgb_rho, _ = safe_spearman_with_pvalue(y_true_m, y_xgb_w0)
            frozen_en_rho, _ = safe_spearman_with_pvalue(y_true_m, y_en_w0)

            learner_preds = (
                (LearnerKind.NAIVE, y_naive_m),
                (LearnerKind.ELASTICNET, y_en_m),
                (LearnerKind.XGBOOST, y_xgb_m),
            )
            learner_metrics: dict[LearnerKind, dict[str, float]] = {}
            for learner_kind, y_pred in learner_preds:
                m_dict = compute_point_metrics(
                    y_true_m,
                    y_pred,
                    y_naive_m,
                    xgb_bundle.train_naive_mae,
                )
                learner_metrics[learner_kind] = m_dict
                detailed_rows.append(
                    {
                        "scheme_name": scheme_name,
                        "partition": partition.value,
                        "learner_kind": learner_kind.value,
                        "volume_closed_issues": weights.volume_closed_issues,
                        "volume_commits": weights.volume_commits,
                        "quality_review_coverage": weights.quality_review_coverage,
                        "quality_review_depth": weights.quality_review_depth,
                        "rework_review_rejection": weights.rework_review_rejection,
                        "rework_issue_reopen": weights.rework_issue_reopen,
                        "rework_penalty": weights.rework_penalty,
                        "volume_weight": weights.volume_weight,
                        "mae": m_dict["mae"],
                        "rmse": m_dict["rmse"],
                        "mase": m_dict["mase"],
                        "skill_mae": m_dict["skill_mae"],
                        "skill_rmse": m_dict["skill_rmse"],
                        "spearman_rho": m_dict["spearman_rho"],
                        "target_corr_vs_w0_spearman": target_corr_w0,
                        "frozen_xgb_vs_perturbed_spearman": frozen_xgb_rho,
                        "frozen_en_vs_perturbed_spearman": frozen_en_rho,
                    }
                )

            rank_rmse = [
                lk.value
                for lk, _ in sorted(
                    learner_metrics.items(),
                    key=lambda item: item[1]["rmse"],
                )
            ]
            rank_mase = [
                lk.value
                for lk, _ in sorted(
                    learner_metrics.items(),
                    key=lambda item: item[1]["mase"],
                )
            ]
            if scheme_name == "W0_baseline":
                w0_rankings[partition] = (rank_rmse, rank_mase)

            summaries_raw.append(
                {
                    "scheme_name": scheme_name,
                    "partition": partition,
                    "target_corr_vs_w0_spearman": target_corr_w0,
                    "frozen_xgb_vs_perturbed_spearman": frozen_xgb_rho,
                    "frozen_en_vs_perturbed_spearman": frozen_en_rho,
                    "naive_rmse": learner_metrics[LearnerKind.NAIVE]["rmse"],
                    "elasticnet_rmse": learner_metrics[LearnerKind.ELASTICNET]["rmse"],
                    "xgboost_rmse": learner_metrics[LearnerKind.XGBOOST]["rmse"],
                    "naive_mase": learner_metrics[LearnerKind.NAIVE]["mase"],
                    "elasticnet_mase": learner_metrics[LearnerKind.ELASTICNET]["mase"],
                    "xgboost_mase": learner_metrics[LearnerKind.XGBOOST]["mase"],
                    "naive_spearman_rho": learner_metrics[LearnerKind.NAIVE]["spearman_rho"],
                    "elasticnet_spearman_rho": learner_metrics[LearnerKind.ELASTICNET]["spearman_rho"],
                    "xgboost_spearman_rho": learner_metrics[LearnerKind.XGBOOST]["spearman_rho"],
                    "ranking_by_rmse": rank_rmse,
                    "ranking_by_mase": rank_mase,
                }
            )

    summaries: list[WeightSensitivitySummary] = []
    for raw in summaries_raw:
        partition = raw["partition"]
        if not isinstance(partition, EvaluationTestPartition):
            raise TypeError("Expected EvaluationTestPartition")
        w0_rmse, w0_mase = w0_rankings[partition]
        summaries.append(
            WeightSensitivitySummary(
                scheme_name=str(raw["scheme_name"]),
                partition=partition,
                target_corr_vs_w0_spearman=float(raw["target_corr_vs_w0_spearman"]),
                frozen_xgb_vs_perturbed_spearman=float(raw["frozen_xgb_vs_perturbed_spearman"]),
                frozen_en_vs_perturbed_spearman=float(raw["frozen_en_vs_perturbed_spearman"]),
                naive_rmse=float(raw["naive_rmse"]),
                elasticnet_rmse=float(raw["elasticnet_rmse"]),
                xgboost_rmse=float(raw["xgboost_rmse"]),
                naive_mase=float(raw["naive_mase"]),
                elasticnet_mase=float(raw["elasticnet_mase"]),
                xgboost_mase=float(raw["xgboost_mase"]),
                naive_spearman_rho=float(raw["naive_spearman_rho"]),
                elasticnet_spearman_rho=float(raw["elasticnet_spearman_rho"]),
                xgboost_spearman_rho=float(raw["xgboost_spearman_rho"]),
                ranking_by_rmse=list(raw["ranking_by_rmse"]),
                ranking_by_mase=list(raw["ranking_by_mase"]),
                matches_w0_rmse_ranking=list(raw["ranking_by_rmse"]) == w0_rmse,
                matches_w0_mase_ranking=list(raw["ranking_by_mase"]) == w0_mase,
            )
        )

    schema: dict[str, pl.DataType] = {
        "scheme_name": pl.String,
        "partition": pl.String,
        "learner_kind": pl.String,
        "volume_closed_issues": pl.Float64,
        "volume_commits": pl.Float64,
        "quality_review_coverage": pl.Float64,
        "quality_review_depth": pl.Float64,
        "rework_review_rejection": pl.Float64,
        "rework_issue_reopen": pl.Float64,
        "rework_penalty": pl.Float64,
        "volume_weight": pl.Float64,
        "mae": pl.Float64,
        "rmse": pl.Float64,
        "mase": pl.Float64,
        "skill_mae": pl.Float64,
        "skill_rmse": pl.Float64,
        "spearman_rho": pl.Float64,
        "target_corr_vs_w0_spearman": pl.Float64,
        "frozen_xgb_vs_perturbed_spearman": pl.Float64,
        "frozen_en_vs_perturbed_spearman": pl.Float64,
    }
    return pl.DataFrame(detailed_rows, schema=schema), summaries
