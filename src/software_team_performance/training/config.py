from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import TpsWeights


class TargetKind(StrEnum):
    TPS = "tps"
    NATIVE_PR = "native_pr"


class LearnerKind(StrEnum):
    NAIVE = "naive"
    ELASTICNET = "elasticnet"
    XGBOOST = "xgboost"


DEFAULT_COLLINEARITY_THRESHOLD: Final[float] = 0.90
ELASTICNET_ALPHA_GRID: Final[tuple[float, ...]] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
ELASTICNET_L1_RATIO_GRID: Final[tuple[float, ...]] = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
ELASTICNET_MAX_ITER: Final[int] = 10_000
ELASTICNET_TOL: Final[float] = 1e-4
DEFAULT_OPTUNA_TRIALS: Final[int] = 50

SANITY_ELASTICNET_PARAMS: Final[dict[str, Any]] = {
    "alpha": 0.1,
    "l1_ratio": 0.5,
}

SANITY_XGBOOST_PARAMS: Final[dict[str, Any]] = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}

XGBOOST_SEARCH_SPACE_SPEC: Final[dict[str, dict[str, Any]]] = {
    "n_estimators": {"type": "int", "low": 100, "high": 800, "step": 50, "log": False},
    "max_depth": {"type": "int", "low": 3, "high": 8, "step": 1, "log": False},
    "learning_rate": {"type": "float", "low": 0.01, "high": 0.20, "log": True},
    "subsample": {"type": "float", "low": 0.60, "high": 1.00, "log": False},
    "colsample_bytree": {"type": "float", "low": 0.50, "high": 1.00, "log": False},
    "min_child_weight": {"type": "float", "low": 1.0, "high": 50.0, "log": True},
    "reg_alpha": {"type": "float", "low": 1e-4, "high": 10.0, "log": True},
    "reg_lambda": {"type": "float", "low": 1e-3, "high": 20.0, "log": True},
}

TRACKED_PACKAGE_NAMES: Final[tuple[str, ...]] = (
    "polars",
    "pyarrow",
    "numpy",
    "scipy",
    "networkx",
    "scikit-learn",
    "xgboost",
    "optuna",
    "pydantic",
    "joblib",
    "matplotlib",
    "seaborn",
)


class Step5Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    seed: int = GLOBAL_RANDOM_SEED
    collinearity_threshold: float = Field(default=DEFAULT_COLLINEARITY_THRESHOLD, gt=0.0, le=1.0)
    optuna_trials: int = Field(default=DEFAULT_OPTUNA_TRIALS, ge=1)
    n_jobs: int = Field(default=-1)
    tps_weights: TpsWeights = Field(default_factory=TpsWeights)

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
    def step3_feature_manifest_path(self) -> Path:
        return self.processed_dir / "step3_feature_manifest.json"

    @property
    def sanity_check_report_path(self) -> Path:
        return self.processed_dir / "step5_sanity_check_report.json"

    @property
    def tuning_trials_path(self) -> Path:
        return self.processed_dir / "step5_tuning_trials.parquet"

    @property
    def cv_fold_metrics_path(self) -> Path:
        return self.processed_dir / "step5_cv_fold_metrics.parquet"

    @property
    def cv_oof_predictions_path(self) -> Path:
        return self.processed_dir / "step5_cv_oof_predictions.parquet"

    @property
    def training_manifest_path(self) -> Path:
        return self.processed_dir / "step5_training_manifest.json"

    def bundle_key(self, target_kind: TargetKind, learner_kind: LearnerKind) -> str:
        prefix = "tps" if target_kind == TargetKind.TPS else "pr"
        return f"{prefix}_{learner_kind.value}"

    def bundle_path(self, target_kind: TargetKind, learner_kind: LearnerKind) -> Path:
        if learner_kind == LearnerKind.NAIVE:
            raise ValueError("Naive baseline does not serialize a FrozenModelBundle")
        return self.models_dir / f"{self.bundle_key(target_kind, learner_kind)}_bundle.joblib"
