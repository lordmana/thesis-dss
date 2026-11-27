from __future__ import annotations

from typing import Final, Sequence

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from software_team_performance.features_targets.config import FeatureFamily, TpsWeights
from software_team_performance.preparation.schemas import STEP2_EVENTS_CLEANED_SCHEMA

TPS_RAW_SUBMETRICS: Final[tuple[str, ...]] = (
    "closed_issues",
    "commits",
    "review_coverage",
    "review_depth",
    "review_rejection",
    "issue_reopen",
)

TARGET_TPS_RAW_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"target_raw_{name}" for name in TPS_RAW_SUBMETRICS
)

PAST_14D_TPS_RAW_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"past_14d_raw_{name}" for name in TPS_RAW_SUBMETRICS
)

LOCAL_FEATURES: Final[tuple[str, ...]] = (
    "local_mean_response_latency_hrs",
    "local_activity_burstiness",
    "local_review_reciprocity",
)

GLOBAL_FEATURES: Final[tuple[str, ...]] = (
    "global_collaboration_density",
    "global_degree_centralization",
    "global_max_betweenness_centrality",
    "global_comment_gini",
)

CONTEXTUAL_FEATURES: Final[tuple[str, ...]] = (
    "contextual_newcomer_retention_28d",
    "contextual_backlog_pressure",
    "contextual_newcomer_ratio",
)

CAS_FEATURES: Final[tuple[str, ...]] = (
    *LOCAL_FEATURES,
    *GLOBAL_FEATURES,
    *CONTEXTUAL_FEATURES,
)

CAS_FEATURE_FAMILIES: Final[dict[str, FeatureFamily]] = {
    **{name: FeatureFamily.LOCAL for name in LOCAL_FEATURES},
    **{name: FeatureFamily.GLOBAL for name in GLOBAL_FEATURES},
    **{name: FeatureFamily.CONTEXTUAL for name in CONTEXTUAL_FEATURES},
}

SPINE_METADATA_SCHEMA: Final[dict[str, pl.DataType]] = {
    "org_name": pl.String,
    "repo_name": pl.String,
    "partition_role": pl.String,
    "origin_start_date": pl.Date,
    "origin_date": pl.Date,
    "origin_bi_week_index": pl.Int64,
    "origin_bi_week_id": pl.String,
    "origin_split_role": pl.String,
    "target_start_date": pl.Date,
    "target_end_date": pl.Date,
    "target_bi_week_index": pl.Int64,
    "target_bi_week_id": pl.String,
    "target_split_role": pl.String,
    "straddles_pre_cutoff": pl.Boolean,
}

TARGET_AND_BASELINE_SCHEMA: Final[dict[str, pl.DataType]] = {
    "target_pr_merged_next_14d": pl.Int64,
    "past_14d_daily_mean_pr_merged": pl.Float64,
    "naive_pr_merged_14d": pl.Float64,
    **{col: pl.Float64 for col in TARGET_TPS_RAW_COLUMNS},
    **{col: pl.Float64 for col in PAST_14D_TPS_RAW_COLUMNS},
}

CAS_FEATURE_SCHEMA: Final[dict[str, pl.DataType]] = {
    name: pl.Float64 for name in CAS_FEATURES
}

STEP3_REQUIRED_EVENT_COLUMNS: Final[tuple[str, ...]] = (
    "org_name",
    "repo_name",
    "event_type",
    "actor_login",
    "created_at",
    "date",
    "action",
    "number",
    "creator_user_login",
    "merged",
    "merged_at",
    "review_state",
    "push_size",
    "push_distinct_size",
)

for _required_col in STEP3_REQUIRED_EVENT_COLUMNS:
    if _required_col not in STEP2_EVENTS_CLEANED_SCHEMA:
        raise KeyError(f"Missing required event column in STEP2_EVENTS_CLEANED_SCHEMA: {_required_col}")


def build_temporal_feature_names(
    base_columns: Sequence[str],
    lags: Sequence[int],
    rolling_windows: Sequence[int],
) -> tuple[str, ...]:
    names: list[str] = []
    for base_col in base_columns:
        for lag in lags:
            names.append(f"temporal_{base_col}_lag_{lag}d")
        for window in rolling_windows:
            names.append(f"temporal_{base_col}_roll_mean_{window}d")
            names.append(f"temporal_{base_col}_roll_std_{window}d")
    return tuple(names)


class FeatureSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    family: FeatureFamily
    retained: bool
    source_column: str | None = None
    window_description: str
    formula_summary: str


class TpsSubmetricSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    target_column: str
    past_14d_column: str
    pillar: str
    pillar_weight: float
    zero_denominator_rule: str


class CollinearityClusterRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    cluster_id: int
    representative: str
    members: list[str]
    dropped: list[str]


class Step3FeatureManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    cutoff_date: str
    collinearity_abs_rho: float
    train_audit_rows: int
    total_panel_rows: int
    split_row_counts: dict[str, int]
    straddling_row_count: int
    temporal_base_columns: list[str]
    candidate_features: list[str]
    retained_features: list[str]
    dropped_features: list[str]
    constant_features: list[str]
    feature_family_map: dict[str, str]
    candidate_counts_by_family: dict[str, int]
    retained_counts_by_family: dict[str, int]
    collinearity_clusters: list[CollinearityClusterRecord]
    feature_specs: list[FeatureSpec] = Field(default_factory=list)
    tps_weights: TpsWeights
    tps_submetrics: list[TpsSubmetricSpec] = Field(default_factory=list)


def build_tps_submetric_specs(weights: TpsWeights) -> list[TpsSubmetricSpec]:
    return [
        TpsSubmetricSpec(
            name="closed_issues",
            target_column="target_raw_closed_issues",
            past_14d_column="past_14d_raw_closed_issues",
            pillar="V",
            pillar_weight=weights.volume_closed_issues,
            zero_denominator_rule="0.0 when no IssuesEvent closed in window",
        ),
        TpsSubmetricSpec(
            name="commits",
            target_column="target_raw_commits",
            past_14d_column="past_14d_raw_commits",
            pillar="V",
            pillar_weight=weights.volume_commits,
            zero_denominator_rule="0.0 when no PushEvent in window",
        ),
        TpsSubmetricSpec(
            name="review_coverage",
            target_column="target_raw_review_coverage",
            past_14d_column="past_14d_raw_review_coverage",
            pillar="Q",
            pillar_weight=weights.quality_review_coverage,
            zero_denominator_rule="0.0 when active PRs == 0",
        ),
        TpsSubmetricSpec(
            name="review_depth",
            target_column="target_raw_review_depth",
            past_14d_column="past_14d_raw_review_depth",
            pillar="Q",
            pillar_weight=weights.quality_review_depth,
            zero_denominator_rule="0.0 when active PRs == 0",
        ),
        TpsSubmetricSpec(
            name="review_rejection",
            target_column="target_raw_review_rejection",
            past_14d_column="past_14d_raw_review_rejection",
            pillar="R",
            pillar_weight=weights.rework_review_rejection,
            zero_denominator_rule="0.0 when PullRequestReviewEvent count == 0",
        ),
        TpsSubmetricSpec(
            name="issue_reopen",
            target_column="target_raw_issue_reopen",
            past_14d_column="past_14d_raw_issue_reopen",
            pillar="R",
            pillar_weight=weights.rework_issue_reopen,
            zero_denominator_rule="0.0 when closed_issues + reopened_issues == 0",
        ),
    ]
