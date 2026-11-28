from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from software_team_performance.evaluation.config import EvaluationTestPartition
from software_team_performance.evaluation.schemas import (
    ActivityCutpoints,
    ClusterBootstrapSummary,
    InputHashRecord,
)
from software_team_performance.explanation.config import ShapPerturbationMode
from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.training.config import LearnerKind, TargetKind


class BackgroundSampleSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    requested_size: int
    actual_size: int
    train_population_rows: int
    n_train_orgs: int
    n_sampled_orgs: int
    seed: int
    source_partition: str
    perturbation_mode: ShapPerturbationMode


class AdditivityAuditRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    n_rows: int
    n_features: int
    phi_0: float
    max_abs_feature_additivity_error: float
    max_abs_family_additivity_error: float
    tolerance: float
    passed: bool


class FamilyImportanceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    family: FeatureFamily
    n_features: int
    mean_abs_phi_G: float
    ci95_low: float
    ci95_high: float
    share_of_total: float
    share_ci95_low: float
    share_ci95_high: float
    per_feature_intensity: float
    per_feature_ci95_low: float
    per_feature_ci95_high: float
    mean_signed_phi_G: float
    median_abs_phi_G: float
    iqr_abs_phi_G: float
    cancellation_ratio: float
    rank: int
    xgb_split_weight_share: float
    xgb_gain_share: float


class CrossPartitionConcordanceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    family_spearman_rho: float
    family_spearman_p_value: float
    feature_spearman_rho: float
    feature_spearman_p_value: float
    internal_family_order: list[str]
    external_family_order: list[str]
    identical_family_ranking: bool


class BackgroundSensitivityRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: EvaluationTestPartition
    mode: ShapPerturbationMode
    background_size: int
    n_eval_rows: int
    eval_scope: str
    family_spearman_vs_primary: float
    feature_spearman_vs_primary: float
    max_abs_additivity_error: float
    family_order: list[str]
    matches_primary_family_order: bool


class Step7ExplanationManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    python_version: str
    shap_version: str
    package_versions: dict[str, str]
    target_kind: TargetKind
    learner_kind: LearnerKind
    n_selected_features: int
    selected_feature_counts_by_family: dict[str, int]
    background_summary: BackgroundSampleSummary
    additivity_audits: list[AdditivityAuditRecord]
    all_additivity_checks_passed: bool
    cluster_bootstrap_summaries: list[ClusterBootstrapSummary]
    family_importance: list[FamilyImportanceRecord]
    cross_partition_concordance: CrossPartitionConcordanceRecord
    background_sensitivity: list[BackgroundSensitivityRecord]
    activity_cutpoints: ActivityCutpoints
    within_model_interpretation_caveat: str
    input_hashes: list[InputHashRecord]
    all_inputs_immutable: bool
