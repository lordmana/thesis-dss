from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from software_team_performance.evaluation.config import (
    DEFAULT_BOOTSTRAP_REPS,
    MIN_ORG_CLUSTERS,
)
from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.training.config import TRACKED_PACKAGE_NAMES, TargetKind


class ShapPerturbationMode(StrEnum):
    INTERVENTIONAL = "interventional"
    TREE_PATH_DEPENDENT = "tree_path_dependent"


DEFAULT_BACKGROUND_SIZE: Final[int] = 500
DEFAULT_SENSITIVITY_BACKGROUND_SIZES: Final[tuple[int, ...]] = (200, 500, 1_000)
DEFAULT_SENSITIVITY_EVAL_CAP: Final[int] = 500
ADDITIVITY_TOLERANCE: Final[float] = 1e-5
NATIVE_PR_ADDITIVITY_TOLERANCE: Final[float] = 5e-3
FAMILY_ORDER: Final[tuple[FeatureFamily, ...]] = (
    FeatureFamily.LOCAL,
    FeatureFamily.GLOBAL,
    FeatureFamily.CONTEXTUAL,
    FeatureFamily.TEMPORAL,
)
STEP7_TRACKED_PACKAGE_NAMES: Final[tuple[str, ...]] = (*TRACKED_PACKAGE_NAMES, "shap")
WITHIN_MODEL_INTERPRETATION_CAVEAT: Final[str] = (
    "Grouped TreeSHAP values quantify within-model predictive reliance inside the frozen "
    "XGBoost ensemble rather than causal proof, because correlated predictors share Shapley "
    "credit across fixed tree splits."
)


class Step7Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    target_kind: TargetKind = TargetKind.TPS
    seed: int = GLOBAL_RANDOM_SEED
    background_size: int = Field(default=DEFAULT_BACKGROUND_SIZE, ge=10)
    sensitivity_background_sizes: tuple[int, ...] = DEFAULT_SENSITIVITY_BACKGROUND_SIZES
    sensitivity_eval_cap: int = Field(default=DEFAULT_SENSITIVITY_EVAL_CAP, ge=10)
    bootstrap_reps: int = Field(default=DEFAULT_BOOTSTRAP_REPS, ge=10)
    min_org_clusters: int = Field(default=MIN_ORG_CLUSTERS, ge=2)
    additivity_tolerance: float = Field(default=ADDITIVITY_TOLERANCE, gt=0.0)
    n_jobs: int = Field(default=-1)

    @property
    def raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models" / "step5"

    @property
    def figures_dir(self) -> Path:
        return self.project_root / "reports" / "figures"

    @property
    def selection_manifest_path(self) -> Path:
        return self.raw_dir / "step1_selection_manifest.parquet"

    @property
    def core_train_val_path(self) -> Path:
        return self.processed_dir / "step4_core_train_val.parquet"

    @property
    def core_internal_test_path(self) -> Path:
        return self.processed_dir / "step4_core_internal_test.parquet"

    @property
    def external_oos_test_path(self) -> Path:
        return self.processed_dir / "step4_external_oos_test.parquet"

    @property
    def tps_xgboost_bundle_path(self) -> Path:
        return self.models_dir / "tps_xgboost_bundle.joblib"

    @property
    def bundle_path(self) -> Path:
        prefix = "tps" if self.target_kind == TargetKind.TPS else "pr"
        return self.models_dir / f"{prefix}_xgboost_bundle.joblib"

    @property
    def output_prefix(self) -> str:
        return "step7" if self.target_kind == TargetKind.TPS else "step7_native_pr"

    @property
    def effective_additivity_tolerance(self) -> float:
        if self.target_kind == TargetKind.TPS:
            return self.additivity_tolerance
        return max(self.additivity_tolerance, NATIVE_PR_ADDITIVITY_TOLERANCE)

    @property
    def step6_evaluation_manifest_path(self) -> Path:
        return self.processed_dir / "step6_evaluation_manifest.json"

    @property
    def shap_sample_values_path(self) -> Path:
        return self.processed_dir / f"{self.output_prefix}_shap_sample_values.parquet"

    @property
    def family_importance_path(self) -> Path:
        return self.processed_dir / f"{self.output_prefix}_family_importance.parquet"

    @property
    def feature_importance_path(self) -> Path:
        return self.processed_dir / f"{self.output_prefix}_feature_importance.parquet"

    @property
    def stratified_family_importance_path(self) -> Path:
        return self.processed_dir / f"{self.output_prefix}_stratified_family_importance.parquet"

    @property
    def background_sensitivity_path(self) -> Path:
        return self.processed_dir / f"{self.output_prefix}_background_sensitivity.parquet"

    @property
    def explanation_manifest_path(self) -> Path:
        return self.processed_dir / f"{self.output_prefix}_explanation_manifest.json"
