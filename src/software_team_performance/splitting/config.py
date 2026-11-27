from __future__ import annotations

from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from software_team_performance.extraction.schemas import (
    EXTRACTION_END_UTC,
    EXTRACTION_START_UTC,
    EXTERNAL_OOS_LOOKBACK_START_UTC,
    GLOBAL_RANDOM_SEED,
    PRE_CUTOFF_END_UTC,
)
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK


class EvaluationPartition(StrEnum):
    CORE_TRAIN_VAL = "core_train_val"
    PURGED_CUTOFF_BOUNDARY = "purged_cutoff_boundary"
    CORE_INTERNAL_TEST = "core_internal_test"
    EXTERNAL_OOS_TEST = "external_oos_test"


class FoldRole(StrEnum):
    TRAIN = "train"
    PURGED = "purged"
    VAL = "val"


DEFAULT_CV_START_DATE: Final[date] = EXTRACTION_START_UTC.date() + timedelta(days=1)
DEFAULT_CV_END_DATE: Final[date] = PRE_CUTOFF_END_UTC.date() - timedelta(days=1)
DEFAULT_N_SPLITS: Final[int] = 10
DEFAULT_TRAIN_BIWEEKS: Final[int] = 57
DEFAULT_PURGE_BIWEEKS: Final[int] = 1
DEFAULT_VAL_BIWEEKS: Final[int] = 10
DEFAULT_STEP_BIWEEKS: Final[int] = 5
DEFAULT_SANITY_CHECK_FOLD_IDS: Final[tuple[int, ...]] = (1, 6)


class SlidingWindowGeometry(BaseModel):
    model_config = ConfigDict(frozen=True)

    calendar_start_date: date = DEFAULT_CV_START_DATE
    calendar_end_date: date = DEFAULT_CV_END_DATE
    bi_week_days: int = Field(default=DAYS_PER_BI_WEEK, ge=1)
    n_splits: int = Field(default=DEFAULT_N_SPLITS, ge=2)
    train_biweeks: int = Field(default=DEFAULT_TRAIN_BIWEEKS, ge=1)
    purge_biweeks: int = Field(default=DEFAULT_PURGE_BIWEEKS, ge=1)
    val_biweeks: int = Field(default=DEFAULT_VAL_BIWEEKS, ge=1)
    step_biweeks: int = Field(default=DEFAULT_STEP_BIWEEKS, ge=1)

    @property
    def total_span_days(self) -> int:
        return (self.calendar_end_date - self.calendar_start_date).days + 1

    @property
    def total_span_biweeks(self) -> int:
        return self.total_span_days // self.bi_week_days

    @property
    def train_days(self) -> int:
        return self.train_biweeks * self.bi_week_days

    @property
    def purge_days(self) -> int:
        return self.purge_biweeks * self.bi_week_days

    @property
    def val_days(self) -> int:
        return self.val_biweeks * self.bi_week_days

    @property
    def step_days(self) -> int:
        return self.step_biweeks * self.bi_week_days

    @model_validator(mode="after")
    def _validate_geometry(self) -> SlidingWindowGeometry:
        if self.calendar_end_date < self.calendar_start_date:
            raise ValueError("calendar_end_date must be >= calendar_start_date")
        span_days = self.total_span_days
        if span_days % self.bi_week_days != 0:
            raise ValueError(
                f"Calendar span ({span_days} days) must be divisible by bi_week_days ({self.bi_week_days})"
            )
        expected_biweeks = (
            self.train_biweeks
            + self.purge_biweeks
            + self.val_biweeks
            + (self.n_splits - 1) * self.step_biweeks
        )
        if expected_biweeks != self.total_span_biweeks:
            raise ValueError(
                f"Sliding window geometry consumes {expected_biweeks} bi-weeks, expected {self.total_span_biweeks}"
            )
        return self


class Step4Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[3]
    )
    extraction_start_date: date = EXTRACTION_START_UTC.date()
    cutoff_date: date = PRE_CUTOFF_END_UTC.date()
    extraction_end_date: date = EXTRACTION_END_UTC.date()
    external_oos_lookback_start_date: date = EXTERNAL_OOS_LOOKBACK_START_UTC.date()
    geometry: SlidingWindowGeometry = Field(default_factory=SlidingWindowGeometry)
    sanity_check_fold_ids: tuple[int, ...] = DEFAULT_SANITY_CHECK_FOLD_IDS
    seed: int = GLOBAL_RANDOM_SEED

    @model_validator(mode="after")
    def _validate_sanity_check_folds(self) -> Step4Config:
        if not self.sanity_check_fold_ids:
            raise ValueError("sanity_check_fold_ids must not be empty")
        if len(set(self.sanity_check_fold_ids)) != len(self.sanity_check_fold_ids):
            raise ValueError("sanity_check_fold_ids must contain unique fold identifiers")
        for fold_id in self.sanity_check_fold_ids:
            if fold_id < 1 or fold_id > self.geometry.n_splits:
                raise ValueError(
                    f"Sanity-check fold_id {fold_id} outside valid range [1, {self.geometry.n_splits}]"
                )
        if self.geometry.n_splits >= 3 and self.geometry.n_splits in self.sanity_check_fold_ids:
            raise ValueError("Final CV fold must remain untouched during sanity-check diagnostics")
        return self

    @property
    def interim_dir(self) -> Path:
        return self.project_root / "data" / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def figures_dir(self) -> Path:
        return self.project_root / "reports" / "figures"

    @property
    def step3_modeling_panel_path(self) -> Path:
        return self.processed_dir / "step3_modeling_panel.parquet"

    @property
    def step3_feature_manifest_path(self) -> Path:
        return self.processed_dir / "step3_feature_manifest.json"

    @property
    def step2_overlap_audit_path(self) -> Path:
        return self.interim_dir / "step2_overlap_audit.json"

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
    def purged_cutoff_boundary_path(self) -> Path:
        return self.processed_dir / "step4_purged_cutoff_boundary.parquet"

    @property
    def cv_fold_assignments_path(self) -> Path:
        return self.processed_dir / "step4_cv_fold_assignments.parquet"

    @property
    def split_manifest_path(self) -> Path:
        return self.processed_dir / "step4_split_manifest.json"
