from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from software_team_performance.extraction.schemas import (
    GLOBAL_RANDOM_SEED,
    PRE_CUTOFF_END_UTC,
)
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK


class FeatureFamily(StrEnum):
    LOCAL = "local"
    GLOBAL = "global"
    CONTEXTUAL = "contextual"
    TEMPORAL = "temporal"


DEFAULT_TEMPORAL_BASE_COLUMNS: Final[tuple[str, ...]] = (
    "total_events_cnt",
    "unique_actors_cnt",
    "push_events_cnt",
    "pr_opened_cnt",
    "pr_merged_cnt",
    "pr_review_events_cnt",
    "pr_review_comment_events_cnt",
    "issue_opened_cnt",
    "issue_closed_cnt",
    "issue_comment_events_cnt",
)

DEFAULT_TEMPORAL_LAGS: Final[tuple[int, ...]] = (3, 7, 10)
DEFAULT_TEMPORAL_ROLLING_WINDOWS: Final[tuple[int, ...]] = (7, 14)


class TpsWeights(BaseModel):
    model_config = ConfigDict(frozen=True)

    volume_closed_issues: float = Field(default=0.6, ge=0.0, le=1.0)
    volume_commits: float = Field(default=0.4, ge=0.0, le=1.0)
    quality_review_coverage: float = Field(default=0.6, ge=0.0, le=1.0)
    quality_review_depth: float = Field(default=0.4, ge=0.0, le=1.0)
    rework_review_rejection: float = Field(default=0.4, ge=0.0, le=1.0)
    rework_issue_reopen: float = Field(default=0.6, ge=0.0, le=1.0)
    rework_penalty: float = Field(default=0.4, ge=0.0, le=1.0)
    volume_weight: float = Field(default=0.2, ge=0.0)

    @model_validator(mode="after")
    def _validate_pillar_sums(self) -> TpsWeights:
        if abs((self.volume_closed_issues + self.volume_commits) - 1.0) > 1e-9:
            raise ValueError("volume_closed_issues + volume_commits must equal 1.0")
        if abs((self.quality_review_coverage + self.quality_review_depth) - 1.0) > 1e-9:
            raise ValueError("quality_review_coverage + quality_review_depth must equal 1.0")
        if abs((self.rework_review_rejection + self.rework_issue_reopen) - 1.0) > 1e-9:
            raise ValueError("rework_review_rejection + rework_issue_reopen must equal 1.0")
        return self


class Step3Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    cutoff_date: date = Field(default_factory=lambda: PRE_CUTOFF_END_UTC.date())
    bi_week_days: int = Field(default=DAYS_PER_BI_WEEK, ge=1)
    retention_cohort_days: int = Field(default=28, ge=1)
    temporal_lags: tuple[int, ...] = DEFAULT_TEMPORAL_LAGS
    temporal_rolling_windows: tuple[int, ...] = DEFAULT_TEMPORAL_ROLLING_WINDOWS
    temporal_base_columns: tuple[str, ...] = DEFAULT_TEMPORAL_BASE_COLUMNS
    collinearity_abs_rho: float = Field(default=0.90, gt=0.0, le=1.0)
    tps_weights: TpsWeights = Field(default_factory=TpsWeights)
    seed: int = GLOBAL_RANDOM_SEED
    max_workers: int = Field(default=8, ge=1)

    @property
    def interim_dir(self) -> Path:
        return self.project_root / "data" / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def events_cleaned_path(self) -> Path:
        return self.interim_dir / "step2_events_cleaned.parquet"

    @property
    def daily_panel_path(self) -> Path:
        return self.interim_dir / "step2_daily_panel.parquet"

    @property
    def pruned_raw_schema_path(self) -> Path:
        return self.interim_dir / "step2_pruned_raw_schema.json"

    @property
    def modeling_panel_path(self) -> Path:
        return self.processed_dir / "step3_modeling_panel.parquet"

    @property
    def unpruned_audit_path(self) -> Path:
        return self.processed_dir / "step3_unpruned_features_audit.parquet"

    @property
    def feature_manifest_path(self) -> Path:
        return self.processed_dir / "step3_feature_manifest.json"

    @property
    def figures_dir(self) -> Path:
        return self.project_root / "reports" / "figures"
