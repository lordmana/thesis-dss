from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import polars as pl
from sklearn.pipeline import Pipeline

from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import FeatureFamily, TpsWeights
from software_team_performance.features_targets.targets import TpsBounds, compute_tps_from_bounds
from software_team_performance.training.config import (
    DEFAULT_COLLINEARITY_THRESHOLD,
    LearnerKind,
    TargetKind,
)
from software_team_performance.training.preprocessing import (
    build_model_pipeline,
    select_feature_matrix,
)
from software_team_performance.training.targets import prepare_fold_targets
from software_team_performance.training.tuning import build_estimator


@dataclass(frozen=True)
class FrozenModelBundle:
    target_kind: TargetKind
    learner_kind: LearnerKind
    seed: int
    winning_hyperparameters: dict[str, Any]
    fitted_pipeline: Pipeline
    input_feature_names: tuple[str, ...]
    selected_feature_names: tuple[str, ...]
    selected_feature_families: dict[str, FeatureFamily]
    tps_bounds: TpsBounds | None
    tps_weights: TpsWeights | None
    train_naive_mae: float
    train_naive_rmse: float
    train_row_count: int
    train_min_origin_start_date: date
    train_max_target_end_date: date


def fit_frozen_model_bundle(
    core_train_val_df: pl.DataFrame,
    feature_names: Sequence[str],
    family_map: Mapping[str, str],
    target_kind: TargetKind,
    learner_kind: LearnerKind,
    winning_hyperparameters: Mapping[str, Any],
    *,
    collinearity_threshold: float = DEFAULT_COLLINEARITY_THRESHOLD,
    tps_weights: TpsWeights = TpsWeights(),
    seed: int = GLOBAL_RANDOM_SEED,
    n_jobs: int = -1,
) -> FrozenModelBundle:
    if learner_kind == LearnerKind.NAIVE:
        raise ValueError("FrozenModelBundle is only built for parameterized learners")

    target_data = prepare_fold_targets(
        core_train_val_df,
        core_train_val_df,
        target_kind,
        weights=tps_weights,
    )
    estimator = build_estimator(
        learner_kind,
        winning_hyperparameters,
        seed=seed,
        n_jobs=n_jobs,
    )
    fitted_pipeline = build_model_pipeline(
        feature_names,
        family_map,
        estimator,
        collinearity_threshold=collinearity_threshold,
    )
    X_train_df = select_feature_matrix(core_train_val_df, feature_names)
    fitted_pipeline.fit(X_train_df, target_data.y_train)

    selected_names = tuple(str(col) for col in fitted_pipeline[:-1].get_feature_names_out())
    selected_families = {
        col: FeatureFamily(family_map[col])
        for col in selected_names
    }
    min_origin = core_train_val_df["origin_start_date"].min()
    max_target = core_train_val_df["target_end_date"].max()
    if min_origin is None or max_target is None:
        raise AssertionError("core_train_val_df must have non-null origin_start_date and target_end_date")

    return FrozenModelBundle(
        target_kind=target_kind,
        learner_kind=learner_kind,
        seed=seed,
        winning_hyperparameters=dict(winning_hyperparameters),
        fitted_pipeline=fitted_pipeline,
        input_feature_names=tuple(feature_names),
        selected_feature_names=selected_names,
        selected_feature_families=selected_families,
        tps_bounds=target_data.tps_bounds,
        tps_weights=tps_weights if target_kind == TargetKind.TPS else None,
        train_naive_mae=target_data.train_naive_mae,
        train_naive_rmse=target_data.train_naive_rmse,
        train_row_count=core_train_val_df.height,
        train_min_origin_start_date=min_origin,
        train_max_target_end_date=max_target,
    )


def save_frozen_bundle(bundle: FrozenModelBundle, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".joblib.tmp")
    joblib.dump(bundle, tmp_path, compress=3)
    os.replace(tmp_path, output_path)
    return output_path


def load_frozen_bundle(bundle_path: Path) -> FrozenModelBundle:
    loaded = joblib.load(bundle_path)
    if not isinstance(loaded, FrozenModelBundle):
        raise TypeError(f"Expected FrozenModelBundle at {bundle_path}, got {type(loaded)}")
    return loaded


def predict_frozen_bundle(
    bundle: FrozenModelBundle,
    eval_df: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_eval_df = select_feature_matrix(eval_df, bundle.input_feature_names)
    y_pred_model = np.asarray(bundle.fitted_pipeline.predict(X_eval_df), dtype=np.float64)

    if bundle.target_kind == TargetKind.TPS:
        if bundle.tps_bounds is None or bundle.tps_weights is None:
            raise AssertionError("TPS FrozenModelBundle requires frozen tps_bounds and tps_weights")
        y_true = (
            compute_tps_from_bounds(
                eval_df,
                bundle.tps_bounds,
                prefix="target_raw_",
                weights=bundle.tps_weights,
            )["tps"]
            .cast(pl.Float64)
            .to_numpy()
        )
        y_pred_naive = (
            compute_tps_from_bounds(
                eval_df,
                bundle.tps_bounds,
                prefix="past_14d_raw_",
                weights=bundle.tps_weights,
                output_prefix="naive_",
            )["naive_tps"]
            .cast(pl.Float64)
            .to_numpy()
        )
    elif bundle.target_kind == TargetKind.NATIVE_PR:
        y_true = eval_df["target_pr_merged_next_14d"].cast(pl.Float64).to_numpy()
        y_pred_naive = eval_df["naive_pr_merged_14d"].cast(pl.Float64).to_numpy()
    else:
        raise ValueError(f"Unsupported TargetKind: {bundle.target_kind}")

    return y_true, y_pred_model, y_pred_naive
