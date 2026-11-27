from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.preparation.eda import _spearman_matrix
from software_team_performance.training.config import DEFAULT_COLLINEARITY_THRESHOLD


class InFoldSpearmanSelector(SelectorMixin, BaseEstimator):
    def __init__(
        self,
        threshold: float = DEFAULT_COLLINEARITY_THRESHOLD,
        feature_names: tuple[str, ...] | None = None,
        family_map: Mapping[str, str] | None = None,
    ) -> None:
        self.threshold = threshold
        self.feature_names = feature_names
        self.family_map = family_map

    def fit(self, X: pl.DataFrame | np.ndarray, y: Any = None) -> InFoldSpearmanSelector:
        if isinstance(X, pl.DataFrame):
            col_names = tuple(X.columns)
            arr = X.to_numpy().astype(np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D array, got shape {arr.shape}")
            if self.feature_names is not None and len(self.feature_names) == arr.shape[1]:
                col_names = tuple(self.feature_names)
            else:
                col_names = tuple(f"x{idx}" for idx in range(arr.shape[1]))

        n_features = arr.shape[1]
        self.n_features_in_ = n_features
        self.feature_names_in_ = np.asarray(col_names, dtype=object)

        if n_features == 0:
            self.support_mask_ = np.empty(0, dtype=bool)
            self.selected_features_ = ()
            self.dropped_features_ = ()
            self.clusters_ = {}
            return self

        if n_features == 1:
            self.support_mask_ = np.ones(1, dtype=bool)
            self.selected_features_ = col_names
            self.dropped_features_ = ()
            self.clusters_ = {1: col_names}
            return self

        corr = _spearman_matrix(arr)
        dist_matrix = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
        np.fill_diagonal(dist_matrix, 0.0)
        condensed = squareform(dist_matrix, checks=False)
        z_matrix = linkage(condensed, method="complete")
        cluster_ids = fcluster(z_matrix, t=1.0 - self.threshold, criterion="distance")

        clusters_map: dict[int, list[str]] = {}
        for col, cid in zip(col_names, cluster_ids):
            clusters_map.setdefault(int(cid), []).append(col)

        abs_corr = np.abs(corr)
        mean_abs_corr = {
            col: float((abs_corr[idx].sum() - 1.0) / (n_features - 1))
            for idx, col in enumerate(col_names)
        }
        fmap = self.family_map or {}
        kept_names: set[str] = set()
        dropped_names: list[str] = []
        frozen_clusters: dict[int, tuple[str, ...]] = {}

        for cid in sorted(clusters_map):
            members = sorted(
                clusters_map[cid],
                key=lambda col: (
                    0 if fmap.get(col, FeatureFamily.TEMPORAL.value) != FeatureFamily.TEMPORAL.value else 1,
                    mean_abs_corr[col],
                    col,
                ),
            )
            frozen_clusters[cid] = tuple(members)
            kept_names.add(members[0])
            dropped_names.extend(members[1:])

        self.support_mask_ = np.asarray([col in kept_names for col in col_names], dtype=bool)
        self.selected_features_ = tuple(col for col in col_names if col in kept_names)
        self.dropped_features_ = tuple(sorted(dropped_names))
        self.clusters_ = frozen_clusters
        return self

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, "support_mask_")
        return self.support_mask_

    def transform(self, X: pl.DataFrame | np.ndarray) -> pl.DataFrame | np.ndarray:
        check_is_fitted(self, "support_mask_")
        if isinstance(X, pl.DataFrame):
            return X.select(list(self.selected_features_))
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, self.support_mask_]


def select_feature_matrix(frame: pl.DataFrame, feature_names: Sequence[str]) -> pl.DataFrame:
    return frame.select([pl.col(name).cast(pl.Float64) for name in feature_names])


def build_preprocessing_pipeline(
    feature_names: Sequence[str],
    family_map: Mapping[str, str],
    *,
    collinearity_threshold: float = DEFAULT_COLLINEARITY_THRESHOLD,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("median_imputer", SimpleImputer(strategy="median").set_output(transform="polars")),
            ("variance_selector", VarianceThreshold(threshold=0.0).set_output(transform="polars")),
            (
                "collinearity_selector",
                InFoldSpearmanSelector(
                    threshold=collinearity_threshold,
                    feature_names=tuple(feature_names),
                    family_map=dict(family_map),
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )


def build_model_pipeline(
    feature_names: Sequence[str],
    family_map: Mapping[str, str],
    estimator: Any,
    *,
    collinearity_threshold: float = DEFAULT_COLLINEARITY_THRESHOLD,
) -> Pipeline:
    preproc = build_preprocessing_pipeline(
        feature_names,
        family_map,
        collinearity_threshold=collinearity_threshold,
    )
    return Pipeline(steps=[*preproc.steps, ("regressor", estimator)])


def count_features_by_family(
    selected_features: Sequence[str],
    family_map: Mapping[str, str],
) -> dict[str, int]:
    counts = {family.value: 0 for family in FeatureFamily}
    for col in selected_features:
        family_key = family_map.get(col, FeatureFamily.TEMPORAL.value)
        counts[family_key] = counts.get(family_key, 0) + 1
    return counts
