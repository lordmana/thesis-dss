from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from software_team_performance.features_targets.config import TpsWeights
from software_team_performance.features_targets.targets import (
    TpsBounds,
    compute_tps_from_bounds,
    fit_tps_min_max_bounds,
)
from software_team_performance.training.config import TargetKind
from software_team_performance.training.schemas import CvMetricSummary, RegressionMetrics


@dataclass(frozen=True, slots=True)
class FoldTargetData:
    target_kind: TargetKind
    y_train: np.ndarray
    y_eval: np.ndarray
    naive_train: np.ndarray
    naive_eval: np.ndarray
    train_naive_mae: float
    train_naive_rmse: float
    tps_bounds: TpsBounds | None
    train_pillars: pl.DataFrame | None
    eval_pillars: pl.DataFrame | None


def prepare_fold_targets(
    train_df: pl.DataFrame,
    eval_df: pl.DataFrame,
    target_kind: TargetKind,
    *,
    weights: TpsWeights = TpsWeights(),
) -> FoldTargetData:
    if target_kind == TargetKind.TPS:
        bounds = fit_tps_min_max_bounds(train_df, prefix="target_raw_", split_col=None)
        train_tps = compute_tps_from_bounds(train_df, bounds, prefix="target_raw_", weights=weights)
        eval_tps = compute_tps_from_bounds(eval_df, bounds, prefix="target_raw_", weights=weights)
        train_naive_tps = compute_tps_from_bounds(
            train_df,
            bounds,
            prefix="past_14d_raw_",
            weights=weights,
            output_prefix="naive_",
        )
        eval_naive_tps = compute_tps_from_bounds(
            eval_df,
            bounds,
            prefix="past_14d_raw_",
            weights=weights,
            output_prefix="naive_",
        )
        y_train = train_tps["tps"].cast(pl.Float64).to_numpy()
        y_eval = eval_tps["tps"].cast(pl.Float64).to_numpy()
        naive_train = train_naive_tps["naive_tps"].cast(pl.Float64).to_numpy()
        naive_eval = eval_naive_tps["naive_tps"].cast(pl.Float64).to_numpy()
        train_pillars = train_tps.select(["tps_v", "tps_q", "tps_r", "tps"])
        eval_pillars = eval_tps.select(["tps_v", "tps_q", "tps_r", "tps"])
    elif target_kind == TargetKind.NATIVE_PR:
        bounds = None
        y_train = train_df["target_pr_merged_next_14d"].cast(pl.Float64).to_numpy()
        y_eval = eval_df["target_pr_merged_next_14d"].cast(pl.Float64).to_numpy()
        naive_train = train_df["naive_pr_merged_14d"].cast(pl.Float64).to_numpy()
        naive_eval = eval_df["naive_pr_merged_14d"].cast(pl.Float64).to_numpy()
        train_pillars = None
        eval_pillars = None
    else:
        raise ValueError(f"Unsupported TargetKind: {target_kind}")

    train_err = y_train - naive_train
    train_naive_mae = float(np.mean(np.abs(train_err)))
    train_naive_rmse = float(np.sqrt(np.mean(train_err ** 2)))

    return FoldTargetData(
        target_kind=target_kind,
        y_train=y_train,
        y_eval=y_eval,
        naive_train=naive_train,
        naive_eval=naive_eval,
        train_naive_mae=train_naive_mae,
        train_naive_rmse=train_naive_rmse,
        tps_bounds=bounds,
        train_pillars=train_pillars,
        eval_pillars=eval_pillars,
    )


def safe_spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2 or y_pred.size < 2:
        return 0.0
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        return 0.0
    if float(np.std(y_true)) <= 1e-12 or float(np.std(y_pred)) <= 1e-12:
        return 0.0
    rho, _ = spearmanr(y_true, y_pred)
    return float(rho) if np.isfinite(rho) else 0.0


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive: np.ndarray,
    train_naive_mae: float,
) -> RegressionMetrics:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mase = float(mae / train_naive_mae) if train_naive_mae > 0.0 else float("nan")
    naive_mae_eval = float(np.mean(np.abs(y_true - y_naive)))
    skill = float(1.0 - (mae / naive_mae_eval)) if naive_mae_eval > 0.0 else 0.0
    rho = safe_spearman_rho(y_true, y_pred)
    return RegressionMetrics(
        mae=mae,
        rmse=rmse,
        mase=mase,
        skill=skill,
        spearman_rho=rho,
    )


def compute_metric_summary(values: Sequence[float]) -> CvMetricSummary:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize empty metric sequence")
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return CvMetricSummary(
        mean=float(np.mean(arr)),
        std=std_val,
        median=float(np.median(arr)),
        iqr=float(q75 - q25),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
    )
