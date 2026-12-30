from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from software_team_performance.extraction.schemas import (
    EXTERNAL_OOS_LOOKBACK_START_UTC,
    EXTRACTION_END_UTC,
    EXTRACTION_START_UTC,
    GLOBAL_RANDOM_SEED,
    PRE_CUTOFF_END_UTC,
    PartitionRole,
    Step1Config,
)

DAYS_PER_WEEK: Final[int] = 7
WEEKS_PER_BI_WEEK: Final[int] = 2
DAYS_PER_BI_WEEK: Final[int] = DAYS_PER_WEEK * WEEKS_PER_BI_WEEK


class SplitRole(StrEnum):
    CORE_TRAIN_VAL = "core_train_val"
    CORE_INTERNAL_TEST = "core_internal_test"
    EXTERNAL_OOS_LOOKBACK = "external_oos_lookback_14d"
    EXTERNAL_OOS_TEST = "external_oos_test"


@dataclass(frozen=True, slots=True)
class SplitWindow:
    split_role: SplitRole
    partition_role: PartitionRole
    start_utc: datetime
    end_utc: datetime

    @property
    def start_date(self) -> date:
        return self.start_utc.date()

    @property
    def end_date(self) -> date:
        return self.end_utc.date()


class RawPruningThresholds(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_null_rate: float = Field(default=0.95, ge=0.0, le=1.0)
    min_nonzero_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    near_duplicate_abs_rho: float = Field(default=0.99, gt=0.0, le=1.0)


class Step2Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    extraction_start_utc: datetime = EXTRACTION_START_UTC
    pre_cutoff_end_utc: datetime = PRE_CUTOFF_END_UTC
    extraction_end_utc: datetime = EXTRACTION_END_UTC
    external_oos_lookback_start_utc: datetime = EXTERNAL_OOS_LOOKBACK_START_UTC
    max_repo_shared_event_share: float = Field(default=0.05, ge=0.0, le=1.0)
    oos_overlap_filter_mode: Literal["whole_repo_intact", "actor_event_removal"] = "whole_repo_intact"
    collinearity_abs_rho: float = Field(default=0.90, gt=0.0, le=1.0)
    pruning: RawPruningThresholds = Field(default_factory=RawPruningThresholds)
    seed: int = GLOBAL_RANDOM_SEED

    @model_validator(mode="after")
    def _validate_windows(self) -> Step2Config:
        if not (
            self.extraction_start_utc
            <= self.external_oos_lookback_start_utc
            < self.pre_cutoff_end_utc
            < self.extraction_end_utc
        ):
            raise ValueError("Expected start <= oos_lookback_start < pre_cutoff_end < end")
        lookback_days = (self.pre_cutoff_end_utc - self.external_oos_lookback_start_utc).days
        if lookback_days != DAYS_PER_BI_WEEK:
            raise ValueError(f"External OOS lookback must span {DAYS_PER_BI_WEEK} days, got {lookback_days}")
        return self

    @property
    def step1(self) -> Step1Config:
        return Step1Config(project_root=self.project_root)

    @property
    def interim_dir(self) -> Path:
        return self.project_root / "data" / "interim"

    @property
    def staging_dir(self) -> Path:
        return self.interim_dir / "_step2_staging"

    @property
    def events_path(self) -> Path:
        return self.interim_dir / "step2_events_cleaned.parquet"

    @property
    def daily_panel_path(self) -> Path:
        return self.interim_dir / "step2_daily_panel.parquet"

    @property
    def daily_panel_unpruned_path(self) -> Path:
        return self.interim_dir / "step2_daily_panel_unpruned.parquet"

    @property
    def overlap_json_path(self) -> Path:
        return self.interim_dir / "step2_overlap_audit.json"

    @property
    def overlap_csv_path(self) -> Path:
        return self.interim_dir / "step2_overlap_audit.csv"

    @property
    def cleaning_audit_path(self) -> Path:
        return self.interim_dir / "step2_cleaning_audit.json"

    @property
    def pruned_schema_path(self) -> Path:
        return self.interim_dir / "step2_pruned_raw_schema.json"

    @property
    def figures_dir(self) -> Path:
        return self.project_root / "reports" / "figures"

    def split_windows(self) -> tuple[SplitWindow, ...]:
        return (
            SplitWindow(
                SplitRole.CORE_TRAIN_VAL,
                PartitionRole.CORE,
                self.extraction_start_utc,
                self.pre_cutoff_end_utc,
            ),
            SplitWindow(
                SplitRole.CORE_INTERNAL_TEST,
                PartitionRole.CORE,
                self.pre_cutoff_end_utc,
                self.extraction_end_utc,
            ),
            SplitWindow(
                SplitRole.EXTERNAL_OOS_LOOKBACK,
                PartitionRole.EXTERNAL_OOS,
                self.external_oos_lookback_start_utc,
                self.pre_cutoff_end_utc,
            ),
            SplitWindow(
                SplitRole.EXTERNAL_OOS_TEST,
                PartitionRole.EXTERNAL_OOS,
                self.pre_cutoff_end_utc,
                self.extraction_end_utc,
            ),
        )
