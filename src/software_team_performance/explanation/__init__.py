from __future__ import annotations

from software_team_performance.explanation.attribution import (
    build_sample_values_frame,
    compute_background_sensitivity,
    compute_cross_partition_concordance,
    compute_family_attributions,
    compute_stratified_family_importance,
    summarize_partition_attributions,
)
from software_team_performance.explanation.config import (
    ADDITIVITY_TOLERANCE,
    DEFAULT_BACKGROUND_SIZE,
    DEFAULT_SENSITIVITY_BACKGROUND_SIZES,
    DEFAULT_SENSITIVITY_EVAL_CAP,
    FAMILY_ORDER,
    WITHIN_MODEL_INTERPRETATION_CAVEAT,
    ShapPerturbationMode,
    Step7Config,
)
from software_team_performance.explanation.pipeline import run_step7_pipeline
from software_team_performance.explanation.schemas import (
    AdditivityAuditRecord,
    BackgroundSampleSummary,
    BackgroundSensitivityRecord,
    CrossPartitionConcordanceRecord,
    FamilyImportanceRecord,
    Step7ExplanationManifest,
)
from software_team_performance.explanation.treeshap import (
    TransformedFeatureData,
    TreeShapComputation,
    clone_booster_in_memory,
    compute_interventional_treeshap,
    compute_tree_path_dependent_treeshap,
    extract_xgboost_heuristic_importances,
    sample_stratified_indices,
    sample_stratified_training_background,
    transform_features_readonly,
)

__all__ = [
    "ADDITIVITY_TOLERANCE",
    "AdditivityAuditRecord",
    "BackgroundSampleSummary",
    "BackgroundSensitivityRecord",
    "CrossPartitionConcordanceRecord",
    "DEFAULT_BACKGROUND_SIZE",
    "DEFAULT_SENSITIVITY_BACKGROUND_SIZES",
    "DEFAULT_SENSITIVITY_EVAL_CAP",
    "FAMILY_ORDER",
    "FamilyImportanceRecord",
    "ShapPerturbationMode",
    "Step7Config",
    "Step7ExplanationManifest",
    "TransformedFeatureData",
    "TreeShapComputation",
    "WITHIN_MODEL_INTERPRETATION_CAVEAT",
    "build_sample_values_frame",
    "clone_booster_in_memory",
    "compute_background_sensitivity",
    "compute_cross_partition_concordance",
    "compute_family_attributions",
    "compute_interventional_treeshap",
    "compute_stratified_family_importance",
    "compute_tree_path_dependent_treeshap",
    "extract_xgboost_heuristic_importances",
    "run_step7_pipeline",
    "sample_stratified_indices",
    "sample_stratified_training_background",
    "summarize_partition_attributions",
    "transform_features_readonly",
]
