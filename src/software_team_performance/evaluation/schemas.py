from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from software_team_performance.evaluation.config import (
    CliffMagnitude,
    ClusterUnit,
    EvaluationTestPartition,
)
from software_team_performance.training.config import LearnerKind, TargetKind


class InputHashRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact_key: str
    path: str
    sha256_before: str
    sha256_after: str
    unchanged: bool


class PointMetricsRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    target_kind: TargetKind
    learner_kind: LearnerKind
    n_rows: int
    n_orgs: int
    n_repos: int
    mae: float
    rmse: float
    mase: float
    skill_mae: float
    skill_rmse: float
    spearman_rho: float
    spearman_p_value: float
    signed_bias: float
    median_signed_error: float
    overprediction_rate: float
    abs_error_p95: float
    abs_error_p99: float
    signed_bias_ci95_low: float | None = None
    signed_bias_ci95_high: float | None = None
    train_naive_mae: float
    test_naive_mae: float
    test_naive_rmse: float


class ClusterBootstrapSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    cluster_unit: ClusterUnit
    fallback_triggered: bool
    n_orgs: int
    n_repos: int
    n_clusters: int
    bootstrap_reps: int
    seed: int


class SubRq2StabilityRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_kind: TargetKind
    learner_kind: LearnerKind
    cv_mase_mean: float
    cv_mase_std: float
    cv_mase_median: float
    cv_mase_iqr: float
    cv_rmse_mean: float
    cv_rmse_std: float
    cv_rmse_median: float
    cv_rmse_iqr: float
    cv_spearman_rho_mean: float
    cv_spearman_rho_std: float
    cv_spearman_rho_median: float
    cv_spearman_rho_iqr: float
    internal_test_mase: float
    internal_test_spearman_rho: float
    external_oos_mase: float
    external_oos_spearman_rho: float


class PairedRepoTestRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    family: str
    comparison_name: str
    target_scope: str
    metric: str
    candidate: str
    comparator: str
    n_repos: int
    mean_diff: float
    median_diff: float
    std_diff: float
    wilcoxon_stat: float
    p_raw: float
    p_holm: float
    significant_holm_05: bool
    cohens_dz: float
    cliffs_delta: float
    cliffs_magnitude: CliffMagnitude
    win_count: int
    tie_count: int
    loss_count: int
    win_rate: float


class ActivityCutpoints(BaseModel):
    model_config = ConfigDict(frozen=True)

    binary_median_threshold: float
    tertile_low_threshold: float
    tertile_high_threshold: float
    train_row_count: int
    train_zero_rate: float


class WeightSensitivitySummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    scheme_name: str
    partition: EvaluationTestPartition
    target_corr_vs_w0_spearman: float
    frozen_xgb_vs_perturbed_spearman: float
    frozen_en_vs_perturbed_spearman: float
    naive_rmse: float
    elasticnet_rmse: float
    xgboost_rmse: float
    naive_mase: float
    elasticnet_mase: float
    xgboost_mase: float
    naive_spearman_rho: float
    elasticnet_spearman_rho: float
    xgboost_spearman_rho: float
    ranking_by_rmse: list[str]
    ranking_by_mase: list[str]
    matches_w0_rmse_ranking: bool
    matches_w0_mase_ranking: bool


class ResidualTailSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    target_kind: TargetKind
    learner_kind: LearnerKind
    n_rows: int
    top_k: int
    top_1pct_row_count: int
    top_5pct_row_count: int
    top_1pct_abs_error_share: float
    top_5pct_sq_error_share: float
    top_k_underprediction_share: float
    top_k_overprediction_share: float
    top_k_high_activity_tertile_share: float
    max_abs_error: float


class BoundedGroupLossRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    dimension: str
    target_kind: TargetKind
    learner_kind: LearnerKind
    loss_metric: str
    n_eligible_strata: int
    min_stratum_rows_threshold: int
    worst_group_stratum: str
    worst_group_loss: float
    best_group_stratum: str
    best_group_loss: float
    bgl_max_gap: float
    worst_to_best_ratio: float
    max_abs_group_signed_bias: float
    group_signed_bias_range: float


class Step6EvaluationManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    alpha: float
    bootstrap_reps: int
    min_org_clusters: int
    python_version: str
    package_versions: dict[str, str]
    input_hashes: list[InputHashRecord]
    all_inputs_immutable: bool
    cluster_bootstrap_summaries: list[ClusterBootstrapSummary]
    point_metrics: list[PointMetricsRecord]
    sub_rq2_stability: list[SubRq2StabilityRecord]
    paired_repo_tests: list[PairedRepoTestRecord]
    activity_cutpoints: ActivityCutpoints
    weight_sensitivity_summary: list[WeightSensitivitySummary]
    residual_tail_summaries: list[ResidualTailSummary]
    bounded_group_loss_audit: list[BoundedGroupLossRecord]
    fairness_metric_rationale: str
