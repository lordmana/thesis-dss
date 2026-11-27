from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict

from software_team_performance.features_targets.config import TpsWeights
from software_team_performance.features_targets.targets import TpsBounds
from software_team_performance.training.config import LearnerKind, TargetKind


class RegressionMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    mae: float
    rmse: float
    mase: float
    skill: float
    spearman_rho: float


class SubmetricSparsityRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    submetric: str
    train_zero_rate: float
    val_zero_rate: float
    bound_min: float
    bound_max: float
    val_clipped_low_rate: float
    val_clipped_high_rate: float
    val_clipped_any_rate: float


class PillarQuantileSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    pillar: str
    train_p50: float
    train_p95: float
    train_p99: float
    val_p50: float
    val_p95: float
    val_p99: float


class SanityCheckFoldRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    fold_id: int
    train_start_date: date
    train_end_date: date
    purge_start_date: date
    val_start_date: date
    val_end_date: date
    n_train_rows: int
    n_val_rows: int
    empirical_max_train_target_end_date: date
    empirical_min_val_origin_start_date: date
    temporal_alignment_passed: bool
    tps_bounds: TpsBounds
    submetric_audits: list[SubmetricSparsityRecord]
    pillar_summaries: list[PillarQuantileSummary]
    train_naive_mae_tps: float
    train_naive_mae_pr: float
    selected_feature_count: int
    selected_counts_by_family: dict[str, int]
    metrics: dict[str, dict[str, RegressionMetrics]]
    all_metrics_finite: bool


class Step5SanityCheckReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    sanity_check_fold_ids: list[int]
    frozen_tps_weights: TpsWeights
    frozen_feature_count: int
    non_snooping_confirmed: bool
    all_temporal_assertions_passed: bool
    all_metrics_finite: bool
    folds: list[SanityCheckFoldRecord]


class CvMetricSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    mean: float
    std: float
    median: float
    iqr: float
    min: float
    max: float


class TargetLearnerCvSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_kind: TargetKind
    learner_kind: LearnerKind
    winning_hyperparameters: dict[str, Any]
    mae: CvMetricSummary
    rmse: CvMetricSummary
    mase: CvMetricSummary
    skill: CvMetricSummary
    spearman_rho: CvMetricSummary
    selected_feature_count_min: int
    selected_feature_count_max: int


class FinalBundleSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    bundle_key: str
    bundle_path: str
    target_kind: TargetKind
    learner_kind: LearnerKind
    winning_hyperparameters: dict[str, Any]
    input_feature_count: int
    selected_feature_count: int
    selected_features: list[str]
    selected_counts_by_family: dict[str, int]
    train_naive_mae: float
    train_naive_rmse: float
    train_row_count: int
    train_min_origin_start_date: date
    train_max_target_end_date: date


class Step5TrainingManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    python_version: str
    package_versions: dict[str, str]
    collinearity_threshold: float
    elasticnet_alpha_grid: list[float]
    elasticnet_l1_ratio_grid: list[float]
    xgboost_search_space: dict[str, dict[str, Any]]
    optuna_trials: int
    early_stopping_enabled: bool
    locked_test_sets_untouched: bool
    sanity_check_fold_ids: list[int]
    cv_summaries: list[TargetLearnerCvSummary]
    final_tps_bounds: TpsBounds
    final_tps_weights: TpsWeights
    final_bundles: list[FinalBundleSummary]
