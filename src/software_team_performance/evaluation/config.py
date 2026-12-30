from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import TpsWeights
from software_team_performance.training.config import LearnerKind, TargetKind


class EvaluationTestPartition(StrEnum):
    CORE_INTERNAL_TEST = "core_internal_test"
    EXTERNAL_OOS_TEST = "external_oos_test"


class ClusterUnit(StrEnum):
    ORG_NAME = "org_name"
    REPO_NAME = "repo_name"


class ActivityTierBinary(StrEnum):
    LOW = "Low"
    HIGH = "High"


class ActivityTierTertile(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class CliffMagnitude(StrEnum):
    NEGLIGIBLE = "negligible"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class FailureDirection(StrEnum):
    UNDER_PREDICTION = "under_prediction"
    OVER_PREDICTION = "over_prediction"
    EXACT = "exact"


DEFAULT_BOOTSTRAP_REPS: Final[int] = 1_000
MIN_ORG_CLUSTERS: Final[int] = 20
DEFAULT_ALPHA: Final[float] = 0.05
DEFAULT_WORST_CASE_TOP_K: Final[int] = 25
DEFAULT_MIN_STRATUM_ROWS: Final[int] = 20
BGL_FAIRNESS_DIMENSIONS: Final[tuple[str, ...]] = (
    "continent",
    "subregion",
    "past_activity_tier_binary",
    "past_activity_tier_tertile",
)
BGL_LOSS_METRICS: Final[tuple[str, ...]] = ("mae", "rmse", "mase")
FAIRNESS_METRIC_RATIONALE: Final[str] = (
    "Public GH Archive logs contain no protected personal attributes (contributor logins are "
    "irreversibly SHA-256 hashed), and ground-truth team output legitimately varies across team "
    "sizes and sprint activity regimes. Demographic Parity (equalised mean predictions across "
    "strata) would penalise genuine productivity differences; therefore, Step 6 operationalises "
    "regression fairness via Bounded Group Loss (cross-group error parity across continent, "
    "subregion, and causal tau <= t past activity tiers), auditing worst-group loss, "
    "best-group loss, max-min loss gap, worst-to-best ratio, and signed-bias spread."
)

WEIGHT_SENSITIVITY_SCHEMES: Final[dict[str, TpsWeights]] = {
    "W0_baseline": TpsWeights(
        volume_closed_issues=0.6,
        volume_commits=0.4,
        quality_review_coverage=0.6,
        quality_review_depth=0.4,
        rework_review_rejection=0.4,
        rework_issue_reopen=0.6,
        rework_penalty=0.4,
        volume_weight=0.2,
    ),
    "W1_equal_pillars": TpsWeights(
        volume_closed_issues=0.5,
        volume_commits=0.5,
        quality_review_coverage=0.5,
        quality_review_depth=0.5,
        rework_review_rejection=0.5,
        rework_issue_reopen=0.5,
        rework_penalty=0.4,
        volume_weight=0.2,
    ),
    "W2_flipped_subweights": TpsWeights(
        volume_closed_issues=0.4,
        volume_commits=0.6,
        quality_review_coverage=0.4,
        quality_review_depth=0.6,
        rework_review_rejection=0.6,
        rework_issue_reopen=0.4,
        rework_penalty=0.4,
        volume_weight=0.2,
    ),
    "W3_low_rework_penalty": TpsWeights(
        volume_closed_issues=0.6,
        volume_commits=0.4,
        quality_review_coverage=0.6,
        quality_review_depth=0.4,
        rework_review_rejection=0.4,
        rework_issue_reopen=0.6,
        rework_penalty=0.2,
        volume_weight=0.2,
    ),
    "W4_high_rework_penalty": TpsWeights(
        volume_closed_issues=0.6,
        volume_commits=0.4,
        quality_review_coverage=0.6,
        quality_review_depth=0.4,
        rework_review_rejection=0.4,
        rework_issue_reopen=0.6,
        rework_penalty=0.6,
        volume_weight=0.2,
    ),
    "W5_low_volume_weight": TpsWeights(
        volume_closed_issues=0.6,
        volume_commits=0.4,
        quality_review_coverage=0.6,
        quality_review_depth=0.4,
        rework_review_rejection=0.4,
        rework_issue_reopen=0.6,
        rework_penalty=0.4,
        volume_weight=0.1,
    ),
    "W6_high_volume_weight": TpsWeights(
        volume_closed_issues=0.6,
        volume_commits=0.4,
        quality_review_coverage=0.6,
        quality_review_depth=0.4,
        rework_review_rejection=0.4,
        rework_issue_reopen=0.6,
        rework_penalty=0.4,
        volume_weight=0.3,
    ),
}


class Step6Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    seed: int = GLOBAL_RANDOM_SEED
    bootstrap_reps: int = Field(default=DEFAULT_BOOTSTRAP_REPS, ge=10)
    min_org_clusters: int = Field(default=MIN_ORG_CLUSTERS, ge=2)
    alpha: float = Field(default=DEFAULT_ALPHA, gt=0.0, lt=1.0)
    worst_case_top_k: int = Field(default=DEFAULT_WORST_CASE_TOP_K, ge=1)
    min_stratum_rows: int = Field(default=DEFAULT_MIN_STRATUM_ROWS, ge=1)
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
    def overlap_audit_path(self) -> Path:
        return self.project_root / "data" / "interim" / "step2_overlap_audit.json"

    @property
    def step3_feature_manifest_path(self) -> Path:
        return self.processed_dir / "step3_feature_manifest.json"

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
    def step5_training_manifest_path(self) -> Path:
        return self.processed_dir / "step5_training_manifest.json"

    @property
    def step5_cv_fold_metrics_path(self) -> Path:
        return self.processed_dir / "step5_cv_fold_metrics.parquet"

    def step5_bundle_path(self, target_kind: TargetKind, learner_kind: LearnerKind) -> Path:
        if learner_kind == LearnerKind.NAIVE:
            raise ValueError("Naive baseline does not serialize a FrozenModelBundle")
        prefix = "tps" if target_kind == TargetKind.TPS else "pr"
        return self.models_dir / f"{prefix}_{learner_kind.value}_bundle.joblib"

    @property
    def test_predictions_path(self) -> Path:
        return self.processed_dir / "step6_test_predictions.parquet"

    @property
    def point_and_bootstrap_metrics_path(self) -> Path:
        return self.processed_dir / "step6_point_and_bootstrap_metrics.parquet"

    @property
    def repo_paired_tests_path(self) -> Path:
        return self.processed_dir / "step6_repo_paired_tests.parquet"

    @property
    def stratification_audit_path(self) -> Path:
        return self.processed_dir / "step6_stratification_audit.parquet"

    @property
    def weight_sensitivity_path(self) -> Path:
        return self.processed_dir / "step6_weight_sensitivity.parquet"

    @property
    def worst_case_residuals_path(self) -> Path:
        return self.processed_dir / "step6_worst_case_residuals.parquet"

    @property
    def fairness_bgl_report_path(self) -> Path:
        return self.processed_dir / "step6_fairness_bgl_report.parquet"

    @property
    def evaluation_manifest_path(self) -> Path:
        return self.processed_dir / "step6_evaluation_manifest.json"
