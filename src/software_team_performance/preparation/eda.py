from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kurtosis, skew, spearmanr

from software_team_performance.extraction.schemas import PRE_CUTOFF_END_UTC
from software_team_performance.preparation.config import (
    RawPruningThresholds,
    SplitRole,
)
from software_team_performance.preparation.schemas import (
    STEP2_DAILY_METRIC_COLUMNS,
    STEP2_DAILY_PANEL_KEY_SCHEMA,
    Step2PrunedSchemaArtifact,
)


@dataclass(frozen=True, slots=True)
class CollinearityAuditResult:
    ordered_features: tuple[str, ...]
    correlation_matrix: np.ndarray
    linkage_matrix: np.ndarray
    clusters: dict[int, tuple[str, ...]]
    kept_features: tuple[str, ...]
    dropped_features: tuple[str, ...]
    constant_features: tuple[str, ...]


def enforce_train_only_fence(
    frame: pl.DataFrame | pl.LazyFrame,
    *,
    split_col: str = "split_role",
    date_col: str = "date",
    cutoff_utc: datetime = PRE_CUTOFF_END_UTC,
) -> pl.DataFrame:
    df = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
    if split_col not in df.columns:
        raise ValueError(f"Step 2b leakage fence requires '{split_col}' column")
    observed_splits = {
        str(val) for val in df[split_col].cast(pl.String).unique().to_list()
    }
    forbidden_splits = observed_splits - {SplitRole.CORE_TRAIN_VAL.value}
    if forbidden_splits:
        raise AssertionError(
            f"Step 2b EDA leakage fence violated: forbidden split_role values {sorted(forbidden_splits)}"
        )
    if date_col in df.columns and df.height > 0:
        max_date = df[date_col].max()
        cutoff_date = cutoff_utc.date()
        if max_date is not None and max_date >= cutoff_date:
            raise AssertionError(
                f"Step 2b EDA leakage fence violated: max({date_col})={max_date} >= {cutoff_date}"
            )
    return df


def _spearman_matrix(matrix: np.ndarray) -> np.ndarray:
    n_cols = matrix.shape[1]
    if n_cols == 0:
        return np.empty((0, 0), dtype=np.float64)
    if n_cols == 1:
        return np.ones((1, 1), dtype=np.float64)
    arr = np.asarray(matrix, dtype=np.float64)
    has_nan = ~np.isfinite(arr).all(axis=0)
    if not has_nan.any():
        corr_raw, _ = spearmanr(arr, axis=0, nan_policy="propagate")
        corr = np.atleast_2d(np.asarray(corr_raw, dtype=np.float64))
    else:
        corr = np.eye(n_cols, dtype=np.float64)
        clean_idx = np.where(~has_nan)[0]
        if clean_idx.size >= 2:
            sub_raw, _ = spearmanr(arr[:, clean_idx], axis=0, nan_policy="propagate")
            corr[np.ix_(clean_idx, clean_idx)] = np.atleast_2d(np.asarray(sub_raw, dtype=np.float64))
        nan_idx = np.where(has_nan)[0]
        nan_set = set(nan_idx.tolist())
        for i in nan_idx.tolist():
            col_i = arr[:, i]
            finite_i = np.isfinite(col_i)
            for j in range(n_cols):
                if i == j or (j in nan_set and j < i):
                    continue
                col_j = arr[:, j]
                mask = finite_i & np.isfinite(col_j)
                if int(mask.sum()) < 3:
                    val = 0.0
                else:
                    xi = col_i[mask]
                    xj = col_j[mask]
                    if float(np.std(xi)) == 0.0 or float(np.std(xj)) == 0.0:
                        val = 0.0
                    else:
                        val_raw, _ = spearmanr(xi, xj, nan_policy="propagate")
                        val = float(val_raw)
                corr[i, j] = val
                corr[j, i] = val
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def _compute_within_repo_standardized_matrix(
    df_train: pl.DataFrame,
    cols: Sequence[str],
) -> np.ndarray:
    if not cols or df_train.is_empty():
        return np.empty((0, len(cols)), dtype=np.float64)
    exprs: list[pl.Expr] = []
    for col in cols:
        c = pl.col(col).cast(pl.Float64)
        mu = c.mean().over(["org_name", "repo_name"])
        sd = c.std().over(["org_name", "repo_name"])
        exprs.append(
            pl.when(c.is_null())
            .then(pl.lit(None, dtype=pl.Float64))
            .when(sd.is_null() | (sd <= 0.0))
            .then(pl.lit(0.0, dtype=pl.Float64))
            .otherwise((c - mu) / sd)
            .alias(col)
        )
    return df_train.select(exprs).to_numpy()


def compute_raw_training_diagnostics(
    df_train: pl.DataFrame | pl.LazyFrame,
    candidate_cols: Sequence[str] = STEP2_DAILY_METRIC_COLUMNS,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, list[str]]:
    train_df = enforce_train_only_fence(df_train)
    present_cols = [c for c in candidate_cols if c in train_df.columns]
    n_rows = train_df.height
    rows: list[dict[str, object]] = []
    valid_corr_cols: list[str] = []

    for col in present_cols:
        series = train_df[col].cast(pl.Float64)
        null_cnt = int(series.null_count())
        non_null = series.drop_nulls()
        zero_cnt = int((non_null == 0.0).sum()) if non_null.len() > 0 else 0
        nonzero_cnt = int((non_null != 0.0).sum()) if non_null.len() > 0 else 0
        null_rate = (null_cnt / n_rows) if n_rows > 0 else 1.0
        zero_rate = (zero_cnt / n_rows) if n_rows > 0 else 0.0
        nonzero_rate = (nonzero_cnt / n_rows) if n_rows > 0 else 0.0
        zero_or_null_rate = ((null_cnt + zero_cnt) / n_rows) if n_rows > 0 else 1.0

        arr = non_null.to_numpy()
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))
            is_const = bool(std_val == 0.0)
            skew_val = float(skew(arr, bias=False)) if arr.size >= 3 and not is_const else 0.0
            kurt_val = float(kurtosis(arr, bias=False)) if arr.size >= 4 and not is_const else 0.0
        else:
            mean_val = None
            std_val = 0.0
            is_const = True
            skew_val = None
            kurt_val = None

        if not is_const and non_null.len() >= 3:
            valid_corr_cols.append(col)

        rows.append(
            {
                "column": col,
                "null_rate": float(null_rate),
                "zero_rate": float(zero_rate),
                "nonzero_rate": float(nonzero_rate),
                "zero_or_null_rate": float(zero_or_null_rate),
                "mean": mean_val,
                "std": float(std_val),
                "skewness": skew_val,
                "kurtosis": kurt_val,
                "is_constant": is_const,
            }
        )

    pooled_np = train_df.select([pl.col(c).cast(pl.Float64) for c in valid_corr_cols]).to_numpy() if valid_corr_cols else np.empty((0, 0))
    within_np = _compute_within_repo_standardized_matrix(train_df, valid_corr_cols)
    pooled_corr = _spearman_matrix(pooled_np)
    within_corr = _spearman_matrix(within_np)
    stats_df = pl.DataFrame(rows)
    return stats_df, pooled_corr, within_corr, valid_corr_cols


def fit_raw_pruning_schema(
    df_train: pl.DataFrame | pl.LazyFrame,
    candidate_cols: Sequence[str] = STEP2_DAILY_METRIC_COLUMNS,
    *,
    thresholds: RawPruningThresholds = RawPruningThresholds(),
) -> tuple[Step2PrunedSchemaArtifact, pl.DataFrame, np.ndarray, np.ndarray, list[str]]:
    stats_df, pooled_corr, within_corr, valid_corr_cols = compute_raw_training_diagnostics(
        df_train,
        candidate_cols,
    )
    corr_idx = {col: idx for idx, col in enumerate(valid_corr_cols)}
    stats_by_col = {str(r["column"]): r for r in stats_df.to_dicts()}

    survivors: list[str] = []
    dropped: list[dict[str, str]] = []

    for col in [c for c in candidate_cols if c in stats_by_col]:
        info = stats_by_col[col]
        if bool(info["is_constant"]):
            dropped.append({"column": col, "reason": "constant"})
        elif float(info["null_rate"]) > thresholds.max_null_rate:
            dropped.append({"column": col, "reason": "high_null_rate"})
        elif float(info["nonzero_rate"]) < thresholds.min_nonzero_rate:
            dropped.append({"column": col, "reason": "high_zero_sparsity"})
        else:
            survivors.append(col)

    ordered_survivors = sorted(
        survivors,
        key=lambda c: (
            -float(stats_by_col[c]["nonzero_rate"]),
            float(stats_by_col[c]["null_rate"]),
            c,
        ),
    )
    kept_set: list[str] = []
    for col in ordered_survivors:
        duplicate_of: str | None = None
        if col in corr_idx:
            i = corr_idx[col]
            for kept_col in kept_set:
                if kept_col in corr_idx:
                    j = corr_idx[kept_col]
                    if abs(float(pooled_corr[i, j])) >= thresholds.near_duplicate_abs_rho:
                        duplicate_of = kept_col
                        break
        if duplicate_of is not None:
            dropped.append({"column": col, "reason": f"near_duplicate_of:{duplicate_of}"})
        else:
            kept_set.append(col)

    kept_in_order = [c for c in candidate_cols if c in set(kept_set)]
    drop_reason_map = {item["column"]: item["reason"] for item in dropped}
    annotated_stats = stats_df.with_columns(
        pl.col("column").is_in(kept_in_order).alias("kept"),
        pl.col("column").replace_strict(drop_reason_map, default="kept", return_dtype=pl.String).alias("pruning_status"),
    )

    key_cols = list(STEP2_DAILY_PANEL_KEY_SCHEMA.keys())
    artifact = Step2PrunedSchemaArtifact(
        train_split_role=SplitRole.CORE_TRAIN_VAL.value,
        max_null_rate=thresholds.max_null_rate,
        min_nonzero_rate=thresholds.min_nonzero_rate,
        near_duplicate_abs_rho=thresholds.near_duplicate_abs_rho,
        key_columns=key_cols,
        kept_metric_columns=kept_in_order,
        dropped_metric_columns=sorted(dropped, key=lambda item: item["column"]),
        kept_all_columns=key_cols + kept_in_order,
        train_diagnostics=annotated_stats.to_dicts(),
    )
    return artifact, annotated_stats, pooled_corr, within_corr, valid_corr_cols


def save_pruned_schema_artifact(artifact: Step2PrunedSchemaArtifact, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact.model_dump(), indent=2), encoding="utf-8")
    return path


def load_pruned_schema_artifact(path: Path) -> Step2PrunedSchemaArtifact:
    return Step2PrunedSchemaArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def apply_pruned_raw_schema(
    frame: pl.DataFrame | pl.LazyFrame,
    artifact: Step2PrunedSchemaArtifact,
) -> pl.DataFrame | pl.LazyFrame:
    return frame.select(artifact.kept_all_columns)


def run_collinearity_audit(
    df_train: pl.DataFrame | pl.LazyFrame,
    feature_cols: Sequence[str],
    *,
    threshold: float = 0.90,
    split_col: str = "split_role",
    date_col: str = "date",
) -> CollinearityAuditResult:
    train_df = enforce_train_only_fence(df_train, split_col=split_col, date_col=date_col)
    present_cols = [c for c in feature_cols if c in train_df.columns]

    active_cols: list[str] = []
    constant_cols: list[str] = []
    for col in present_cols:
        arr = train_df[col].cast(pl.Float64).drop_nulls().to_numpy()
        arr = arr[np.isfinite(arr)]
        if arr.size < 3 or float(np.std(arr)) == 0.0:
            constant_cols.append(col)
        else:
            active_cols.append(col)

    if not active_cols:
        return CollinearityAuditResult(
            ordered_features=(),
            correlation_matrix=np.empty((0, 0), dtype=np.float64),
            linkage_matrix=np.empty((0, 4), dtype=np.float64),
            clusters={},
            kept_features=(),
            dropped_features=tuple(constant_cols),
            constant_features=tuple(constant_cols),
        )

    if len(active_cols) == 1:
        col = active_cols[0]
        return CollinearityAuditResult(
            ordered_features=(col,),
            correlation_matrix=np.ones((1, 1), dtype=np.float64),
            linkage_matrix=np.empty((0, 4), dtype=np.float64),
            clusters={1: (col,)},
            kept_features=(col,),
            dropped_features=tuple(constant_cols),
            constant_features=tuple(constant_cols),
        )

    matrix = train_df.select([pl.col(c).cast(pl.Float64) for c in active_cols]).to_numpy()
    corr = _spearman_matrix(matrix)
    dist_matrix = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(dist_matrix, 0.0)
    condensed = squareform(dist_matrix, checks=False)
    z_matrix = linkage(condensed, method="complete")
    cluster_ids = fcluster(z_matrix, t=1.0 - threshold, criterion="distance")

    clusters_map: dict[int, list[str]] = {}
    for col, cid in zip(active_cols, cluster_ids):
        clusters_map.setdefault(int(cid), []).append(col)

    abs_corr = np.abs(corr)
    mean_abs_corr = {
        col: float((abs_corr[idx].sum() - 1.0) / (len(active_cols) - 1))
        for idx, col in enumerate(active_cols)
    }
    kept: list[str] = []
    dropped: list[str] = list(constant_cols)
    frozen_clusters: dict[int, tuple[str, ...]] = {}
    for cid in sorted(clusters_map):
        members = sorted(clusters_map[cid], key=lambda c: (mean_abs_corr[c], c))
        frozen_clusters[cid] = tuple(members)
        kept.append(members[0])
        dropped.extend(members[1:])

    return CollinearityAuditResult(
        ordered_features=tuple(active_cols),
        correlation_matrix=corr,
        linkage_matrix=z_matrix,
        clusters=frozen_clusters,
        kept_features=tuple(sorted(kept, key=lambda c: active_cols.index(c))),
        dropped_features=tuple(sorted(dropped)),
        constant_features=tuple(sorted(constant_cols)),
    )
