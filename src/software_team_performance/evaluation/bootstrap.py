from __future__ import annotations

from typing import Mapping

import numpy as np
import polars as pl

from software_team_performance.evaluation.config import (
    DEFAULT_BOOTSTRAP_REPS,
    MIN_ORG_CLUSTERS,
    ClusterUnit,
    EvaluationTestPartition,
)
from software_team_performance.evaluation.metrics import (
    compute_point_metrics,
    safe_spearman_with_pvalue,
)
from software_team_performance.evaluation.schemas import ClusterBootstrapSummary
from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.training.config import LearnerKind, TargetKind


def select_cluster_unit(
    frame: pl.DataFrame,
    *,
    min_org_clusters: int = MIN_ORG_CLUSTERS,
) -> tuple[ClusterUnit, bool, int]:
    n_orgs = int(frame["org_name"].n_unique())
    if n_orgs >= min_org_clusters:
        return ClusterUnit.ORG_NAME, False, n_orgs
    n_repos = int(frame.select(["org_name", "repo_name"]).unique().height)
    return ClusterUnit.REPO_NAME, True, n_repos


def _build_cluster_slices(
    part_df: pl.DataFrame,
    cluster_unit: ClusterUnit,
) -> list[np.ndarray]:
    if cluster_unit == ClusterUnit.ORG_NAME:
        key_series = part_df["org_name"]
    else:
        key_series = (
            part_df.select(
                (pl.col("org_name") + pl.lit("::") + pl.col("repo_name")).alias("_cluster_key")
            )["_cluster_key"]
        )
    cluster_keys = key_series.to_list()
    buckets: dict[str, list[int]] = {}
    for row_idx, key in enumerate(cluster_keys):
        buckets.setdefault(str(key), []).append(row_idx)
    return [np.asarray(buckets[key], dtype=np.int64) for key in sorted(buckets)]


def _percentile_ci(samples: np.ndarray) -> tuple[float, float, float, float]:
    mean_val = float(np.mean(samples))
    std_val = float(np.std(samples, ddof=1)) if samples.size > 1 else 0.0
    ci_low, ci_high = np.percentile(samples, [2.5, 97.5])
    return mean_val, std_val, float(ci_low), float(ci_high)


def run_cluster_bootstrap(
    predictions_df: pl.DataFrame,
    partition: EvaluationTestPartition,
    train_naive_mae_map: Mapping[TargetKind, float],
    *,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = GLOBAL_RANDOM_SEED,
    min_org_clusters: int = MIN_ORG_CLUSTERS,
) -> tuple[ClusterBootstrapSummary, pl.DataFrame]:
    part_df = predictions_df.filter(pl.col("partition") == partition.value)
    n_orgs = int(part_df["org_name"].n_unique())
    n_repos = int(part_df.select(["org_name", "repo_name"]).unique().height)
    cluster_unit, fallback_triggered, n_clusters = select_cluster_unit(
        part_df,
        min_org_clusters=min_org_clusters,
    )
    cluster_slices = _build_cluster_slices(part_df, cluster_unit)
    cluster_counts = np.asarray([sl.size for sl in cluster_slices], dtype=np.float64)

    rng = np.random.default_rng(seed)
    draw_matrix = rng.integers(0, len(cluster_slices), size=(bootstrap_reps, len(cluster_slices)))
    rep_row_counts = cluster_counts[draw_matrix].sum(axis=1)

    target_learners = (LearnerKind.NAIVE, LearnerKind.ELASTICNET, LearnerKind.XGBOOST)
    boot_arrays: dict[tuple[TargetKind, LearnerKind, str], np.ndarray] = {}
    point_arrays: dict[tuple[TargetKind, LearnerKind], dict[str, float]] = {}

    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        t_key = target_kind.value
        y_true = part_df[f"{t_key}_y_true"].to_numpy()
        y_naive = part_df[f"{t_key}_y_pred_naive"].to_numpy()
        scale = float(train_naive_mae_map[target_kind])
        y_true_clusters = [y_true[sl] for sl in cluster_slices]

        for learner_kind in target_learners:
            l_key = learner_kind.value
            y_pred = part_df[f"{t_key}_y_pred_{l_key}"].to_numpy()
            point_arrays[(target_kind, learner_kind)] = compute_point_metrics(
                y_true,
                y_pred,
                y_naive,
                scale,
            )

            signed_err = y_true - y_pred
            abs_err = np.abs(signed_err)
            sq_err = signed_err ** 2
            cluster_signed = np.asarray(
                [float(np.sum(signed_err[sl])) for sl in cluster_slices],
                dtype=np.float64,
            )
            cluster_abs = np.asarray([float(np.sum(abs_err[sl])) for sl in cluster_slices], dtype=np.float64)
            cluster_sq = np.asarray([float(np.sum(sq_err[sl])) for sl in cluster_slices], dtype=np.float64)

            signed_bias_boot = cluster_signed[draw_matrix].sum(axis=1) / rep_row_counts
            mae_boot = cluster_abs[draw_matrix].sum(axis=1) / rep_row_counts
            rmse_boot = np.sqrt(cluster_sq[draw_matrix].sum(axis=1) / rep_row_counts)
            mase_boot = mae_boot / scale if scale > 0.0 else np.full(bootstrap_reps, np.nan)

            y_pred_clusters = [y_pred[sl] for sl in cluster_slices]
            rho_boot = np.empty(bootstrap_reps, dtype=np.float64)
            for b in range(bootstrap_reps):
                idxs = draw_matrix[b]
                yt_b = np.concatenate([y_true_clusters[c] for c in idxs])
                yp_b = np.concatenate([y_pred_clusters[c] for c in idxs])
                rho_b, _ = safe_spearman_with_pvalue(yt_b, yp_b)
                rho_boot[b] = rho_b

            boot_arrays[(target_kind, learner_kind, "signed_bias")] = signed_bias_boot
            boot_arrays[(target_kind, learner_kind, "mae")] = mae_boot
            boot_arrays[(target_kind, learner_kind, "rmse")] = rmse_boot
            boot_arrays[(target_kind, learner_kind, "mase")] = mase_boot
            boot_arrays[(target_kind, learner_kind, "spearman_rho")] = rho_boot

        naive_mae_boot = boot_arrays[(target_kind, LearnerKind.NAIVE, "mae")]
        naive_rmse_boot = boot_arrays[(target_kind, LearnerKind.NAIVE, "rmse")]
        for learner_kind in target_learners:
            mae_boot = boot_arrays[(target_kind, learner_kind, "mae")]
            rmse_boot = boot_arrays[(target_kind, learner_kind, "rmse")]
            skill_mae_boot = np.where(
                naive_mae_boot > 0.0,
                1.0 - np.divide(
                    mae_boot,
                    naive_mae_boot,
                    out=np.zeros_like(mae_boot),
                    where=naive_mae_boot > 0.0,
                ),
                0.0,
            )
            skill_rmse_boot = np.where(
                naive_rmse_boot > 0.0,
                1.0 - np.divide(
                    rmse_boot,
                    naive_rmse_boot,
                    out=np.zeros_like(rmse_boot),
                    where=naive_rmse_boot > 0.0,
                ),
                0.0,
            )
            boot_arrays[(target_kind, learner_kind, "skill_mae")] = skill_mae_boot
            boot_arrays[(target_kind, learner_kind, "skill_rmse")] = skill_rmse_boot

    rows: list[dict[str, object]] = []
    metric_order = (
        "mae",
        "rmse",
        "mase",
        "skill_mae",
        "skill_rmse",
        "spearman_rho",
        "signed_bias",
    )
    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for learner_kind in target_learners:
            pt = point_arrays[(target_kind, learner_kind)]
            for metric_name in metric_order:
                samples = boot_arrays[(target_kind, learner_kind, metric_name)]
                boot_mean, boot_std, ci_low, ci_high = _percentile_ci(samples)
                rows.append(
                    {
                        "partition": partition.value,
                        "record_kind": "model_metric",
                        "target_scope": target_kind.value,
                        "learner_or_pair": learner_kind.value,
                        "metric": metric_name,
                        "point_estimate": float(pt[metric_name]),
                        "bootstrap_mean": boot_mean,
                        "bootstrap_std": boot_std,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "cluster_unit": cluster_unit.value,
                        "fallback_triggered": fallback_triggered,
                        "n_clusters": n_clusters,
                        "bootstrap_reps": bootstrap_reps,
                    }
                )

    within_pairs = (
        ("xgboost_vs_naive", LearnerKind.XGBOOST, LearnerKind.NAIVE),
        ("elasticnet_vs_naive", LearnerKind.ELASTICNET, LearnerKind.NAIVE),
        ("xgboost_vs_elasticnet", LearnerKind.XGBOOST, LearnerKind.ELASTICNET),
    )
    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for pair_name, cand_kind, comp_kind in within_pairs:
            pt_cand = point_arrays[(target_kind, cand_kind)]
            pt_comp = point_arrays[(target_kind, comp_kind)]
            for base_metric in ("mae", "rmse", "mase"):
                diff_pt = float(pt_comp[base_metric] - pt_cand[base_metric])
                diff_boot = (
                    boot_arrays[(target_kind, comp_kind, base_metric)]
                    - boot_arrays[(target_kind, cand_kind, base_metric)]
                )
                boot_mean, boot_std, ci_low, ci_high = _percentile_ci(diff_boot)
                rows.append(
                    {
                        "partition": partition.value,
                        "record_kind": "paired_diff",
                        "target_scope": target_kind.value,
                        "learner_or_pair": pair_name,
                        "metric": f"delta_{base_metric}",
                        "point_estimate": diff_pt,
                        "bootstrap_mean": boot_mean,
                        "bootstrap_std": boot_std,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "cluster_unit": cluster_unit.value,
                        "fallback_triggered": fallback_triggered,
                        "n_clusters": n_clusters,
                        "bootstrap_reps": bootstrap_reps,
                    }
                )

    for learner_kind in (LearnerKind.XGBOOST, LearnerKind.ELASTICNET):
        pt_tps = point_arrays[(TargetKind.TPS, learner_kind)]
        pt_pr = point_arrays[(TargetKind.NATIVE_PR, learner_kind)]
        diff_pt = float(pt_pr["mase"] - pt_tps["mase"])
        diff_boot = (
            boot_arrays[(TargetKind.NATIVE_PR, learner_kind, "mase")]
            - boot_arrays[(TargetKind.TPS, learner_kind, "mase")]
        )
        boot_mean, boot_std, ci_low, ci_high = _percentile_ci(diff_boot)
        rows.append(
            {
                "partition": partition.value,
                "record_kind": "paired_diff",
                "target_scope": "tps_vs_native_pr",
                "learner_or_pair": f"tps_vs_native_pr_{learner_kind.value}",
                "metric": "delta_mase",
                "point_estimate": diff_pt,
                "bootstrap_mean": boot_mean,
                "bootstrap_std": boot_std,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "cluster_unit": cluster_unit.value,
                "fallback_triggered": fallback_triggered,
                "n_clusters": n_clusters,
                "bootstrap_reps": bootstrap_reps,
            }
        )

    schema: dict[str, pl.DataType] = {
        "partition": pl.String,
        "record_kind": pl.String,
        "target_scope": pl.String,
        "learner_or_pair": pl.String,
        "metric": pl.String,
        "point_estimate": pl.Float64,
        "bootstrap_mean": pl.Float64,
        "bootstrap_std": pl.Float64,
        "ci95_low": pl.Float64,
        "ci95_high": pl.Float64,
        "cluster_unit": pl.String,
        "fallback_triggered": pl.Boolean,
        "n_clusters": pl.Int64,
        "bootstrap_reps": pl.Int64,
    }
    summary = ClusterBootstrapSummary(
        partition=partition,
        cluster_unit=cluster_unit,
        fallback_triggered=fallback_triggered,
        n_orgs=n_orgs,
        n_repos=n_repos,
        n_clusters=n_clusters,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
    )
    return summary, pl.DataFrame(rows, schema=schema)
