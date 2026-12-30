from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from typing import Any

import numpy as np
import polars as pl
import shap
import xgboost as xgb

from software_team_performance.explanation.config import (
    ADDITIVITY_TOLERANCE,
    DEFAULT_BACKGROUND_SIZE,
    ShapPerturbationMode,
)
from software_team_performance.explanation.schemas import BackgroundSampleSummary
from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.training.bundles import FrozenModelBundle
from software_team_performance.training.preprocessing import select_feature_matrix


@dataclass(frozen=True)
class TransformedFeatureData:
    X_transformed: np.ndarray
    feature_names: tuple[str, ...]
    feature_families: dict[str, FeatureFamily]
    y_pred: np.ndarray


@dataclass(frozen=True)
class TreeShapComputation:
    phi_0: float
    shap_values: np.ndarray
    y_pred: np.ndarray
    max_abs_feature_additivity_error: float
    mode: ShapPerturbationMode


def transform_features_readonly(
    bundle: FrozenModelBundle,
    frame: pl.DataFrame,
) -> TransformedFeatureData:
    X_raw_df = select_feature_matrix(frame, bundle.input_feature_names)
    preprocessor = bundle.fitted_pipeline[:-1]
    X_trans = np.asarray(preprocessor.transform(X_raw_df), dtype=np.float64)
    out_names = tuple(str(col) for col in preprocessor.get_feature_names_out())
    if out_names != bundle.selected_feature_names:
        raise AssertionError("Transformed feature names diverge from frozen bundle selection")
    if set(bundle.selected_feature_families.keys()) != set(bundle.selected_feature_names):
        raise AssertionError("Selected feature family mapping diverges from selected feature names")
    if X_trans.shape != (frame.height, len(bundle.selected_feature_names)):
        raise AssertionError("Transformed matrix shape mismatch")
    y_pred = np.asarray(bundle.fitted_pipeline.predict(X_raw_df), dtype=np.float64)
    return TransformedFeatureData(
        X_transformed=X_trans,
        feature_names=bundle.selected_feature_names,
        feature_families=dict(bundle.selected_feature_families),
        y_pred=y_pred,
    )


def sample_stratified_indices(
    frame: pl.DataFrame,
    *,
    sample_size: int,
    seed: int = GLOBAL_RANDOM_SEED,
) -> tuple[np.ndarray, int, int]:
    n_rows = frame.height
    if n_rows == 0:
        raise ValueError("Cannot sample indices from an empty frame")
    effective_size = min(sample_size, n_rows)
    org_values = frame["org_name"].to_list()
    buckets: dict[str, list[int]] = {}
    for row_idx, org_name in enumerate(org_values):
        buckets.setdefault(str(org_name), []).append(row_idx)
    sorted_orgs = sorted(buckets)
    n_orgs = len(sorted_orgs)
    rng = np.random.default_rng(seed)

    if effective_size <= 0:
        raise ValueError("sample_size must be positive")

    if effective_size < n_orgs:
        counts = np.asarray([len(buckets[org]) for org in sorted_orgs], dtype=np.float64)
        probs = counts / counts.sum()
        chosen_org_indices = rng.choice(n_orgs, size=effective_size, replace=False, p=probs)
        chosen: list[int] = []
        for org_idx in chosen_org_indices:
            pool = buckets[sorted_orgs[int(org_idx)]]
            pick = int(rng.choice(pool))
            chosen.append(pick)
        sorted_indices = np.sort(np.asarray(chosen, dtype=np.int64))
        return sorted_indices, n_orgs, int(effective_size)

    alloc = {org: 1 for org in sorted_orgs}
    remaining = effective_size - n_orgs
    if remaining > 0:
        capacities = np.asarray([len(buckets[org]) - 1 for org in sorted_orgs], dtype=np.int64)
        total_cap = int(capacities.sum())
        if remaining >= total_cap:
            for org, cap in zip(sorted_orgs, capacities, strict=True):
                alloc[org] += int(cap)
        else:
            raw_alloc = capacities.astype(np.float64) * (remaining / float(total_cap))
            floors = np.floor(raw_alloc).astype(np.int64)
            floors = np.minimum(floors, capacities)
            leftover = remaining - int(floors.sum())
            remainders = raw_alloc - floors
            order = sorted(
                range(n_orgs),
                key=lambda idx: (-float(remainders[idx]), sorted_orgs[idx]),
            )
            for idx in order:
                if leftover == 0:
                    break
                if floors[idx] < capacities[idx]:
                    floors[idx] += 1
                    leftover -= 1
            for org, add_cnt in zip(sorted_orgs, floors, strict=True):
                alloc[org] += int(add_cnt)

    chosen_indices: list[int] = []
    for org in sorted_orgs:
        pool = np.asarray(buckets[org], dtype=np.int64)
        k = alloc[org]
        if k == pool.size:
            chosen_indices.extend(pool.tolist())
        else:
            picks = rng.choice(pool, size=k, replace=False)
            chosen_indices.extend(np.sort(picks).tolist())
    sorted_indices = np.sort(np.asarray(chosen_indices, dtype=np.int64))
    return sorted_indices, n_orgs, n_orgs


def sample_stratified_training_background(
    train_df: pl.DataFrame,
    X_train_trans: np.ndarray,
    *,
    background_size: int = DEFAULT_BACKGROUND_SIZE,
    seed: int = GLOBAL_RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, BackgroundSampleSummary]:
    if train_df.height != X_train_trans.shape[0]:
        raise ValueError("train_df height must match X_train_trans row count")
    indices, n_train_orgs, n_sampled_orgs = sample_stratified_indices(
        train_df,
        sample_size=background_size,
        seed=seed,
    )
    X_bg = np.asarray(X_train_trans[indices], dtype=np.float64)
    summary = BackgroundSampleSummary(
        requested_size=background_size,
        actual_size=int(X_bg.shape[0]),
        train_population_rows=train_df.height,
        n_train_orgs=n_train_orgs,
        n_sampled_orgs=n_sampled_orgs,
        seed=seed,
        source_partition="core_train_val",
        perturbation_mode=ShapPerturbationMode.INTERVENTIONAL,
    )
    return X_bg, indices, summary


def clone_booster_in_memory(bundle: FrozenModelBundle) -> xgb.Booster:
    estimator = bundle.fitted_pipeline.steps[-1][1]
    if not hasattr(estimator, "get_booster"):
        raise TypeError("Frozen bundle final step must expose get_booster()")
    raw_bytes = estimator.get_booster().save_raw(raw_format="ubj")
    booster_copy = xgb.Booster()
    booster_copy.load_model(bytearray(raw_bytes))
    return booster_copy


def _load_booster_with_scalar_base_score(raw_ubj_bytes: bytes) -> xgb.Booster:
    src = xgb.Booster()
    src.load_model(bytearray(raw_ubj_bytes))
    raw_json = json.loads(src.save_raw(raw_format="json").decode("utf-8"))
    learner_param = raw_json["learner"]["learner_model_param"]
    bs = learner_param.get("base_score")
    if isinstance(bs, str) and bs.startswith("[") and bs.endswith("]"):
        learner_param["base_score"] = str(float(bs.strip("[]")))
    patched = xgb.Booster()
    patched.load_model(bytearray(json.dumps(raw_json).encode("utf-8")))
    return patched


def _build_interventional_explainer(
    raw_ubj_bytes: bytes,
    X_bg: np.ndarray,
) -> shap.TreeExplainer:
    booster_copy = xgb.Booster()
    booster_copy.load_model(bytearray(raw_ubj_bytes))
    masker = shap.maskers.Independent(X_bg, max_samples=X_bg.shape[0])
    try:
        return shap.TreeExplainer(
            booster_copy,
            data=masker,
            feature_perturbation="interventional",
            model_output="raw",
        )
    except ValueError:
        patched = _load_booster_with_scalar_base_score(raw_ubj_bytes)
        return shap.TreeExplainer(
            patched,
            data=masker,
            feature_perturbation="interventional",
            model_output="raw",
        )


def _compute_interventional_chunk(
    payload: tuple[bytes, np.ndarray, np.ndarray],
) -> tuple[float, np.ndarray]:
    raw_ubj_bytes, X_bg, X_chunk = payload
    explainer = _build_interventional_explainer(raw_ubj_bytes, X_bg)
    shap_chunk = np.asarray(
        explainer.shap_values(X_chunk, check_additivity=True),
        dtype=np.float64,
    )
    phi_0 = float(np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[0])
    return phi_0, shap_chunk


def resolve_worker_count(n_jobs: int, n_rows: int) -> int:
    if n_rows < 256 or n_jobs == 1:
        return 1
    cpu_cnt = os.cpu_count() or 1
    if n_jobs < 0:
        return min(14, max(1, cpu_cnt - 2))
    return min(n_jobs, cpu_cnt)


def compute_interventional_treeshap(
    bundle: FrozenModelBundle,
    X_eval_trans: np.ndarray,
    y_pred: np.ndarray,
    X_bg: np.ndarray,
    *,
    tolerance: float = ADDITIVITY_TOLERANCE,
    n_jobs: int = -1,
) -> TreeShapComputation:
    booster_copy = clone_booster_in_memory(bundle)
    raw_ubj_bytes = bytes(booster_copy.save_raw(raw_format="ubj"))
    n_rows = X_eval_trans.shape[0]
    workers = resolve_worker_count(n_jobs, n_rows)

    if workers <= 1:
        phi_0, shap_values = _compute_interventional_chunk((raw_ubj_bytes, X_bg, X_eval_trans))
    else:
        n_chunks = min(workers * 2, n_rows)
        chunks = [np.ascontiguousarray(c) for c in np.array_split(X_eval_trans, n_chunks)]
        payloads = [(raw_ubj_bytes, X_bg, chunk) for chunk in chunks]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_compute_interventional_chunk, payloads))
        phi_0_vals = [res[0] for res in results]
        if max(abs(val - phi_0_vals[0]) for val in phi_0_vals) > 1e-12:
            raise AssertionError("Inconsistent base value phi_0 across worker chunks")
        phi_0 = phi_0_vals[0]
        shap_values = np.vstack([res[1] for res in results])

    reconstructed = phi_0 + shap_values.sum(axis=1)
    max_err = float(np.max(np.abs(reconstructed - y_pred)))
    if max_err >= tolerance:
        raise AssertionError(
            f"Interventional TreeSHAP local additivity error {max_err:.3e} >= {tolerance:.3e}"
        )
    return TreeShapComputation(
        phi_0=phi_0,
        shap_values=shap_values,
        y_pred=y_pred,
        max_abs_feature_additivity_error=max_err,
        mode=ShapPerturbationMode.INTERVENTIONAL,
    )


def compute_tree_path_dependent_treeshap(
    bundle: FrozenModelBundle,
    X_eval_trans: np.ndarray,
    y_pred: np.ndarray,
    *,
    tolerance: float = ADDITIVITY_TOLERANCE,
) -> TreeShapComputation:
    booster_copy = clone_booster_in_memory(bundle)
    dmatrix = xgb.DMatrix(X_eval_trans)
    contribs = np.asarray(booster_copy.predict(dmatrix, pred_contribs=True), dtype=np.float64)
    if contribs.shape != (X_eval_trans.shape[0], X_eval_trans.shape[1] + 1):
        raise AssertionError("Unexpected pred_contribs output shape")
    bias_col = contribs[:, -1]
    if float(np.max(bias_col) - np.min(bias_col)) > max(1e-6, tolerance):
        raise AssertionError("Expected constant bias term in tree_path_dependent pred_contribs")
    phi_0 = float(bias_col[0])
    shap_values = contribs[:, :-1]
    reconstructed = phi_0 + shap_values.sum(axis=1)
    max_err = float(np.max(np.abs(reconstructed - y_pred)))
    if max_err >= tolerance:
        raise AssertionError(
            f"Path-dependent TreeSHAP local additivity error {max_err:.3e} >= {tolerance:.3e}"
        )
    return TreeShapComputation(
        phi_0=phi_0,
        shap_values=shap_values,
        y_pred=y_pred,
        max_abs_feature_additivity_error=max_err,
        mode=ShapPerturbationMode.TREE_PATH_DEPENDENT,
    )


def extract_xgboost_heuristic_importances(
    bundle: FrozenModelBundle,
) -> tuple[dict[str, float], dict[str, float]]:
    booster_copy = clone_booster_in_memory(bundle)
    selected = bundle.selected_feature_names
    idx_lookup = {f"f{idx}": name for idx, name in enumerate(selected)}

    def _map_scores(raw_scores: dict[str, Any]) -> dict[str, float]:
        mapped = {name: 0.0 for name in selected}
        for raw_key, raw_val in raw_scores.items():
            target_name = idx_lookup.get(raw_key, raw_key)
            if target_name in mapped:
                mapped[target_name] = float(raw_val)
        return mapped

    weight_scores = _map_scores(booster_copy.get_score(importance_type="weight"))
    gain_scores = _map_scores(booster_copy.get_score(importance_type="gain"))
    return weight_scores, gain_scores
