from __future__ import annotations

from datetime import date
from typing import Final

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from software_team_performance.features_targets.schemas import (
    SPINE_METADATA_SCHEMA,
    Step3FeatureManifest,
    TARGET_AND_BASELINE_SCHEMA,
)
from software_team_performance.preparation.schemas import OverlapMetrics
from software_team_performance.splitting.config import SlidingWindowGeometry

FORBIDDEN_PRESCALED_TPS_COLUMNS: Final[tuple[str, ...]] = (
    "tps",
    "target_tps",
    "past_tps",
    "naive_tps_14d",
    "tps_v",
    "tps_q",
    "tps_r",
    "past_tps_v",
    "past_tps_q",
    "past_tps_r",
)

DETERMINISTIC_PANEL_SORT_KEYS: Final[tuple[str, ...]] = (
    "partition_role",
    "org_name",
    "repo_name",
    "origin_date",
    "origin_bi_week_id",
)

CHRONOLOGICAL_PARTITION_SORT_KEYS: Final[tuple[str, ...]] = (
    "origin_date",
    "org_name",
    "repo_name",
    "origin_bi_week_id",
)

CV_FOLD_ASSIGNMENTS_SCHEMA: Final[dict[str, pl.DataType]] = {
    "fold_id": pl.Int64,
    "fold_role": pl.String,
    "cv_row_idx": pl.Int64,
    "sample_id": pl.Int64,
    "org_name": pl.String,
    "repo_name": pl.String,
    "origin_start_date": pl.Date,
    "origin_date": pl.Date,
    "target_start_date": pl.Date,
    "target_end_date": pl.Date,
}


def build_expected_step3_panel_schema(
    manifest: Step3FeatureManifest,
) -> dict[str, pl.DataType]:
    return {
        **SPINE_METADATA_SCHEMA,
        **TARGET_AND_BASELINE_SCHEMA,
        **{name: pl.Float64 for name in manifest.retained_features},
    }


class PartitionSummaryRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    partition: str
    n_rows: int
    share_of_total: float
    n_orgs: int
    n_repos: int
    min_origin_start_date: date
    max_origin_start_date: date
    min_origin_date: date
    max_origin_date: date
    min_target_start_date: date
    max_target_start_date: date
    min_target_end_date: date
    max_target_end_date: date


class CvFoldSummaryRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    fold_id: int
    is_sanity_check_fold: bool
    train_start_date: date
    train_end_date: date
    purge_start_date: date
    purge_end_date: date
    val_start_date: date
    val_end_date: date
    train_calendar_days: int
    purge_calendar_days: int
    val_calendar_days: int
    n_train_rows: int
    n_train_repos: int
    n_train_orgs: int
    n_purged_rows: int
    n_purged_repos: int
    n_purged_orgs: int
    n_val_rows: int
    n_val_repos: int
    n_val_orgs: int
    empirical_max_train_target_end_date: date
    empirical_min_val_origin_start_date: date


class OverlapVerificationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    pre_filter: OverlapMetrics
    post_filter: OverlapMetrics
    core_vs_external_oos_shared_orgs: int
    core_vs_external_oos_shared_repos: int
    external_oos_lookback_origin_rows: int
    external_oos_post_cutoff_origin_rows: int
    external_oos_biweeks_per_repo_min: int
    external_oos_biweeks_per_repo_max: int
    verified_zero_overlap: bool
    filter_mode: str = "actor_event_removal"
    max_repo_shared_event_share: float = 0.05
    zero_overlap_repos: int = 0
    zero_overlap_containment_oos: float = 0.0


class Step4SplitManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    cutoff_date: date
    extraction_start_date: date
    extraction_end_date: date
    total_input_rows: int
    retained_feature_count: int
    retained_features: list[str]
    sanity_check_fold_ids: list[int]
    outer_partitions: dict[str, PartitionSummaryRecord]
    cv_geometry: SlidingWindowGeometry
    cv_folds: list[CvFoldSummaryRecord] = Field(default_factory=list)
    overlap_verification: OverlapVerificationSummary
