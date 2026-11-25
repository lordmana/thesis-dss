"""Feature pipeline for weekly repository-level GitHub event features."""

from __future__ import annotations

from software_team_performance.feature_pipeline.contracts import (
    CANONICAL_PRIMARY_KEYS,
    CANONICAL_SPINE_COLS,
    RAW_43_COLUMNS,
    RAW_43_COLUMNS_COVERAGE_MAP,
    TIER_1_RAW_NATIVE_COLS,
    TIER_2_DOMAIN_ENGINEERED_COLS,
    TIER_3_CAUSAL_TEMPORAL_COLS,
    FeatureContractError,
    FeatureTier,
    get_feature_columns_for_tier,
    select_feature_tier,
    validate_spine_alignment,
)
from software_team_performance.feature_pipeline.extraction import (
    build_events_lazyframe,
    extract_feature_aggregations,
    prepare_cleaned_events_lazy,
)
from software_team_performance.feature_pipeline.pipeline import (
    build_repo_week_features,
    fill_inactive_week_nulls,
    validate_null_and_inf_safety,
)
from software_team_performance.feature_pipeline.rolling import (
    compute_causal_rolling_features,
)

__all__ = [
    "CANONICAL_PRIMARY_KEYS",
    "CANONICAL_SPINE_COLS",
    "FeatureContractError",
    "FeatureTier",
    "RAW_43_COLUMNS",
    "RAW_43_COLUMNS_COVERAGE_MAP",
    "TIER_1_RAW_NATIVE_COLS",
    "TIER_2_DOMAIN_ENGINEERED_COLS",
    "TIER_3_CAUSAL_TEMPORAL_COLS",
    "build_events_lazyframe",
    "build_repo_week_features",
    "compute_causal_rolling_features",
    "extract_feature_aggregations",
    "fill_inactive_week_nulls",
    "get_feature_columns_for_tier",
    "prepare_cleaned_events_lazy",
    "select_feature_tier",
    "validate_null_and_inf_safety",
    "validate_spine_alignment",
]
