from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import polars as pl
from scipy.stats import spearmanr, wilcoxon

from software_team_performance.evaluation.config import (
    DEFAULT_ALPHA,
    CliffMagnitude,
    EvaluationTestPartition,
)
from software_team_performance.evaluation.schemas import (
    PairedRepoTestRecord,
    PointMetricsRecord,
    SubRq2StabilityRecord,
)
from software_team_performance.training.config import LearnerKind, TargetKind
from software_team_performance.training.targets import (
    compute_metric_summary,
    compute_regression_metrics,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_spearman_with_pvalue(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.size < 2 or y_p.size < 2:
        return 0.0, 1.0
    if not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(y_p))):
        return 0.0, 1.0
    if float(np.std(y_t)) <= 1e-12 or float(np.std(y_p)) <= 1e-12:
        return 0.0, 1.0
    res = spearmanr(y_t, y_p)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not np.isfinite(rho) or not np.isfinite(pval):
        return 0.0, 1.0
    return rho, pval


def compute_point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive: np.ndarray,
    train_naive_mae: float,
) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_n = np.asarray(y_naive, dtype=np.float64)
    base = compute_regression_metrics(y_t, y_p, y_n, train_naive_mae)
    err = y_t - y_p
    abs_err = np.abs(err)
    signed_bias = float(np.mean(err)) if err.size > 0 else 0.0
    median_signed_error = float(np.median(err)) if err.size > 0 else 0.0
    overprediction_rate = float(np.mean(y_p > y_t)) if err.size > 0 else 0.0
    abs_error_p95 = float(np.percentile(abs_err, 95.0)) if abs_err.size > 0 else 0.0
    abs_error_p99 = float(np.percentile(abs_err, 99.0)) if abs_err.size > 0 else 0.0
    naive_err = y_t - y_n
    test_naive_mae = float(np.mean(np.abs(naive_err)))
    test_naive_rmse = float(np.sqrt(np.mean(naive_err ** 2)))
    skill_rmse = float(1.0 - (base.rmse / test_naive_rmse)) if test_naive_rmse > 0.0 else 0.0
    rho, p_val = safe_spearman_with_pvalue(y_t, y_p)
    return {
        "mae": float(base.mae),
        "rmse": float(base.rmse),
        "mase": float(base.mase),
        "skill_mae": float(base.skill),
        "skill_rmse": skill_rmse,
        "spearman_rho": rho,
        "spearman_p_value": p_val,
        "signed_bias": signed_bias,
        "median_signed_error": median_signed_error,
        "overprediction_rate": overprediction_rate,
        "abs_error_p95": abs_error_p95,
        "abs_error_p99": abs_error_p99,
        "train_naive_mae": float(train_naive_mae),
        "test_naive_mae": test_naive_mae,
        "test_naive_rmse": test_naive_rmse,
    }


def holm_bonferroni_adjust(raw_p_values: Sequence[float]) -> list[float]:
    m = len(raw_p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in raw_p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        candidate = min(1.0, (m - rank) * max(0.0, p_val))
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def compute_cohens_dz(diffs: np.ndarray) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if not np.isfinite(sd) or sd <= 1e-12:
        return 0.0
    return float(np.mean(arr) / sd)


def classify_cliffs_delta(delta: float) -> CliffMagnitude:
    abs_d = abs(delta)
    if abs_d < 0.147:
        return CliffMagnitude.NEGLIGIBLE
    if abs_d < 0.33:
        return CliffMagnitude.SMALL
    if abs_d < 0.474:
        return CliffMagnitude.MEDIUM
    return CliffMagnitude.LARGE


def compute_cliffs_delta(
    comparator: np.ndarray,
    candidate: np.ndarray,
) -> tuple[float, CliffMagnitude]:
    comp = np.asarray(comparator, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if comp.size == 0 or cand.size == 0:
        return 0.0, CliffMagnitude.NEGLIGIBLE
    gt_count = int(np.sum(comp[:, None] > cand[None, :]))
    lt_count = int(np.sum(comp[:, None] < cand[None, :]))
    delta = float((gt_count - lt_count) / (comp.size * cand.size))
    delta = float(np.clip(delta, -1.0, 1.0))
    return delta, classify_cliffs_delta(delta)


def paired_wilcoxon_test(
    comparator: np.ndarray,
    candidate: np.ndarray,
) -> tuple[float, float]:
    comp = np.asarray(comparator, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    diffs = comp - cand
    non_zero = diffs[np.abs(diffs) > 1e-15]
    if non_zero.size == 0:
        return 0.0, 1.0
    res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    if not np.isfinite(pval):
        return 0.0, 1.0
    return stat, pval


def aggregate_repo_losses(
    predictions_df: pl.DataFrame,
    partition: EvaluationTestPartition,
    train_naive_mae_map: Mapping[TargetKind, float],
) -> pl.DataFrame:
    part_df = predictions_df.filter(pl.col("partition") == partition.value)
    exprs: list[pl.Expr] = [pl.len().cast(pl.Int64).alias("n_biweeks")]
    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        t_prefix = target_kind.value
        y_col = f"{t_prefix}_y_true"
        scale = float(train_naive_mae_map[target_kind])
        for learner_kind in (LearnerKind.NAIVE, LearnerKind.ELASTICNET, LearnerKind.XGBOOST):
            l_key = learner_kind.value
            pred_col = f"{t_prefix}_y_pred_{l_key}"
            err = pl.col(y_col) - pl.col(pred_col)
            mae_expr = err.abs().mean()
            rmse_expr = (err ** 2).mean().sqrt()
            exprs.append(mae_expr.alias(f"{t_prefix}_{l_key}_mae"))
            exprs.append(rmse_expr.alias(f"{t_prefix}_{l_key}_rmse"))
            exprs.append((mae_expr / scale).alias(f"{t_prefix}_{l_key}_mase"))
    return (
        part_df.group_by(["org_name", "repo_name"])
        .agg(exprs)
        .sort(["org_name", "repo_name"])
    )


def _evaluate_paired_arrays(
    *,
    partition: EvaluationTestPartition,
    family: str,
    comparison_name: str,
    target_scope: str,
    metric: str,
    candidate: str,
    comparator: str,
    comp_arr: np.ndarray,
    cand_arr: np.ndarray,
) -> dict[str, object]:
    diffs = comp_arr - cand_arr
    stat, p_raw = paired_wilcoxon_test(comp_arr, cand_arr)
    dz = compute_cohens_dz(diffs)
    delta, mag = compute_cliffs_delta(comp_arr, cand_arr)
    n_repos = int(diffs.size)
    win_count = int(np.sum(diffs > 1e-15))
    tie_count = int(np.sum(np.abs(diffs) <= 1e-15))
    loss_count = int(np.sum(diffs < -1e-15))
    return {
        "partition": partition.value,
        "family": family,
        "comparison_name": comparison_name,
        "target_scope": target_scope,
        "metric": metric,
        "candidate": candidate,
        "comparator": comparator,
        "n_repos": n_repos,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if n_repos > 1 else 0.0,
        "wilcoxon_stat": stat,
        "p_raw": p_raw,
        "p_holm": p_raw,
        "significant_holm_05": False,
        "cohens_dz": dz,
        "cliffs_delta": delta,
        "cliffs_magnitude": mag.value,
        "win_count": win_count,
        "tie_count": tie_count,
        "loss_count": loss_count,
        "win_rate": float(win_count / n_repos) if n_repos > 0 else 0.0,
    }


def _apply_holm_to_family(
    records: list[dict[str, object]],
    alpha: float,
) -> None:
    raw_p = [float(rec["p_raw"]) for rec in records]
    adj_p = holm_bonferroni_adjust(raw_p)
    for rec, p_adj in zip(records, adj_p, strict=True):
        rec["p_holm"] = p_adj
        rec["significant_holm_05"] = bool(p_adj < alpha)


def run_repo_paired_tests(
    predictions_df: pl.DataFrame,
    partition: EvaluationTestPartition,
    train_naive_mae_map: Mapping[TargetKind, float],
    *,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[pl.DataFrame, list[PairedRepoTestRecord]]:
    repo_df = aggregate_repo_losses(predictions_df, partition, train_naive_mae_map)

    within_records: list[dict[str, object]] = []
    learner_pairs = (
        ("xgboost_vs_naive", LearnerKind.XGBOOST, LearnerKind.NAIVE),
        ("elasticnet_vs_naive", LearnerKind.ELASTICNET, LearnerKind.NAIVE),
        ("xgboost_vs_elasticnet", LearnerKind.XGBOOST, LearnerKind.ELASTICNET),
    )
    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        t_key = target_kind.value
        for metric_name in ("mae", "rmse"):
            for pair_name, cand_kind, comp_kind in learner_pairs:
                comp_arr = repo_df[f"{t_key}_{comp_kind.value}_{metric_name}"].to_numpy()
                cand_arr = repo_df[f"{t_key}_{cand_kind.value}_{metric_name}"].to_numpy()
                within_records.append(
                    _evaluate_paired_arrays(
                        partition=partition,
                        family="within_target_learner",
                        comparison_name=f"{t_key}_{pair_name}_{metric_name}",
                        target_scope=t_key,
                        metric=metric_name,
                        candidate=cand_kind.value,
                        comparator=comp_kind.value,
                        comp_arr=comp_arr,
                        cand_arr=cand_arr,
                    )
                )
    _apply_holm_to_family(within_records, alpha)

    cross_records: list[dict[str, object]] = []
    for learner_kind in (LearnerKind.XGBOOST, LearnerKind.ELASTICNET):
        l_key = learner_kind.value
        comp_arr = repo_df[f"{TargetKind.NATIVE_PR.value}_{l_key}_mase"].to_numpy()
        cand_arr = repo_df[f"{TargetKind.TPS.value}_{l_key}_mase"].to_numpy()
        cross_records.append(
            _evaluate_paired_arrays(
                partition=partition,
                family="cross_target_subrq2",
                comparison_name=f"tps_vs_native_pr_{l_key}_mase",
                target_scope="tps_vs_native_pr",
                metric="mase",
                candidate=f"tps_{l_key}",
                comparator=f"native_pr_{l_key}",
                comp_arr=comp_arr,
                cand_arr=cand_arr,
            )
        )
    _apply_holm_to_family(cross_records, alpha)

    all_dicts = within_records + cross_records
    records = [PairedRepoTestRecord.model_validate(item) for item in all_dicts]
    schema: dict[str, pl.DataType] = {
        "partition": pl.String,
        "family": pl.String,
        "comparison_name": pl.String,
        "target_scope": pl.String,
        "metric": pl.String,
        "candidate": pl.String,
        "comparator": pl.String,
        "n_repos": pl.Int64,
        "mean_diff": pl.Float64,
        "median_diff": pl.Float64,
        "std_diff": pl.Float64,
        "wilcoxon_stat": pl.Float64,
        "p_raw": pl.Float64,
        "p_holm": pl.Float64,
        "significant_holm_05": pl.Boolean,
        "cohens_dz": pl.Float64,
        "cliffs_delta": pl.Float64,
        "cliffs_magnitude": pl.String,
        "win_count": pl.Int64,
        "tie_count": pl.Int64,
        "loss_count": pl.Int64,
        "win_rate": pl.Float64,
    }
    return pl.DataFrame(all_dicts, schema=schema), records


def consolidate_subrq2_stability(
    cv_fold_metrics_df: pl.DataFrame,
    point_metrics: Sequence[PointMetricsRecord],
) -> list[SubRq2StabilityRecord]:
    point_lookup: dict[tuple[EvaluationTestPartition, TargetKind, LearnerKind], PointMetricsRecord] = {
        (rec.partition, rec.target_kind, rec.learner_kind): rec
        for rec in point_metrics
    }
    records: list[SubRq2StabilityRecord] = []
    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for learner_kind in (LearnerKind.NAIVE, LearnerKind.ELASTICNET, LearnerKind.XGBOOST):
            sub_df = cv_fold_metrics_df.filter(
                (pl.col("target_kind") == target_kind.value)
                & (pl.col("learner_kind") == learner_kind.value)
            ).sort("fold_id")
            mase_sum = compute_metric_summary(sub_df["mase_val"].to_list())
            rmse_sum = compute_metric_summary(sub_df["rmse_val"].to_list())
            rho_sum = compute_metric_summary(sub_df["spearman_rho_val"].to_list())
            internal_rec = point_lookup[(EvaluationTestPartition.CORE_INTERNAL_TEST, target_kind, learner_kind)]
            external_rec = point_lookup[(EvaluationTestPartition.EXTERNAL_OOS_TEST, target_kind, learner_kind)]
            records.append(
                SubRq2StabilityRecord(
                    target_kind=target_kind,
                    learner_kind=learner_kind,
                    cv_mase_mean=mase_sum.mean,
                    cv_mase_std=mase_sum.std,
                    cv_mase_median=mase_sum.median,
                    cv_mase_iqr=mase_sum.iqr,
                    cv_rmse_mean=rmse_sum.mean,
                    cv_rmse_std=rmse_sum.std,
                    cv_rmse_median=rmse_sum.median,
                    cv_rmse_iqr=rmse_sum.iqr,
                    cv_spearman_rho_mean=rho_sum.mean,
                    cv_spearman_rho_std=rho_sum.std,
                    cv_spearman_rho_median=rho_sum.median,
                    cv_spearman_rho_iqr=rho_sum.iqr,
                    internal_test_mase=internal_rec.mase,
                    internal_test_spearman_rho=internal_rec.spearman_rho,
                    external_oos_mase=external_rec.mase,
                    external_oos_spearman_rho=external_rec.spearman_rho,
                )
            )
    return records
