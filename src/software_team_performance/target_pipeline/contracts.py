"""Data contracts, schema definitions, and schema verification functions."""

from __future__ import annotations

from typing import Mapping

import polars as pl


class PipelineContractError(ValueError):
    """Raised when pipeline input, configuration, or schema contract is violated."""


class PipelineAssertionError(AssertionError):
    """Raised when a runtime invariant assertion fails."""


ATOMIC_SIGNALS: tuple[str, ...] = (
    "pr_opened",
    "pr_closed",
    "pr_merged",
    "issue_opened",
    "issue_closed",
    "issue_reopened",
    "review_events",
    "review_changes_requested",
    "review_comments_valid",
)

COMPONENT_COLS: tuple[str, ...] = (
    "review_coverage",
    "review_depth",
    "quality",
    "review_rejection",
    "issue_reopen",
    "rework",
    "inflow_pressure",
    "tps_norm",
)

DIAGNOSTICS_TOP_KEYS: tuple[str, ...] = (
    "meta",
    "preflight",
    "cleaning",
    "signals",
    "coverage",
    "bot",
    "distribution",
    "global_target_comparison",
    "repo_target_comparison",
    "divergence_cases",
    "sensitivity",
    "assertions",
)

RAW_REQUIRED_COLS: dict[str, pl.DataType | tuple[pl.DataType, ...]] = {
    "repo_name": pl.String,
    "event_type": pl.String,
    "actor_login": pl.String,
    "created_at": pl.String,
    "date": pl.String,
    "action": pl.String,
    "number": pl.Int64,
    "comment_id": pl.Int64,
    "creator_user_login": pl.String,
    "author_association": pl.String,
    "merged": (pl.Boolean, pl.Int64, pl.String),
    "merged_at": pl.String,
    "closed_at": pl.String,
    "merged_by": pl.String,
    "review_state": pl.String,
    "ref": pl.String,
    "head_ref": pl.String,
    "title": pl.String,
    "body": pl.String,
}

RAW_OPTIONAL_COLS: dict[str, pl.DataType | tuple[pl.DataType, ...]] = {
    "event_id": (pl.Int64, pl.String),
    "year": (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    ),
    "week": (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    ),
}

WEEK_COVERAGE_SCHEMA: dict[str, pl.DataType] = {
    "week_start_date": pl.Date,
    "hours_present": pl.Int16,
}

REPO_ALIAS_SCHEMA: dict[str, pl.DataType] = {
    "alias_name": pl.String,
    "canonical_name": pl.String,
    "migrated_at": pl.Date,
}

CLEANED_EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "repo_key": pl.String,
    "repo_name": pl.String,
    "event_type": pl.String,
    "action": pl.String,
    "actor_login": pl.String,
    "creator_user_login": pl.String,
    "merged_by": pl.String,
    "author_association": pl.String,
    "created_at": pl.Datetime("us", "UTC"),
    "merged_at": pl.Datetime("us", "UTC"),
    "closed_at": pl.Datetime("us", "UTC"),
    "week_start_date": pl.Date,
    "merged_week_start_date": pl.Date,
    "number": pl.Int64,
    "comment_id": pl.Int64,
    "merged": pl.Int8,
    "review_state": pl.String,
    "actor_bot_level": pl.String,
    "creator_bot_level": pl.String,
    "automation_branch": pl.Boolean,
    "automation_template": pl.Boolean,
    "is_valid_comment": pl.Boolean,
    "event_id": pl.String,
}

SIGNAL_EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "repo_key": pl.String,
    "week_start_date": pl.Date,
    "signal": pl.String,
    "bot_level": pl.String,
}

REPO_WEEK_SIGNALS_SCHEMA: dict[str, pl.DataType] = {
    "repo_key": pl.String,
    "repo_name": pl.String,
    "iso_year": pl.Int32,
    "iso_week": pl.Int8,
    "week_start_date": pl.Date,
    "hours_missing": pl.Int16,
    "pr_opened": pl.Int64,
    "pr_closed": pl.Int64,
    "pr_merged": pl.Int64,
    "issue_opened": pl.Int64,
    "issue_closed": pl.Int64,
    "issue_reopened": pl.Int64,
    "review_events": pl.Int64,
    "review_changes_requested": pl.Int64,
    "review_comments_valid": pl.Int64,
}

GLOBAL_WEEK_SIGNALS_SCHEMA: dict[str, pl.DataType] = {
    "iso_year": pl.Int32,
    "iso_week": pl.Int8,
    "week_start_date": pl.Date,
    "hours_missing": pl.Int16,
    "coverage_status": pl.String,
    "eligible_repos": pl.Int64,
    "pr_opened": pl.Int64,
    "pr_closed": pl.Int64,
    "pr_merged": pl.Int64,
    "issue_opened": pl.Int64,
    "issue_closed": pl.Int64,
    "issue_reopened": pl.Int64,
    "review_events": pl.Int64,
    "review_changes_requested": pl.Int64,
    "review_comments_valid": pl.Int64,
}

REPO_WEEK_TARGETS_SCHEMA: dict[str, pl.DataType] = {
    "repo_key": pl.String,
    "repo_name": pl.String,
    "iso_year": pl.Int32,
    "iso_week": pl.Int8,
    "week_start_date": pl.Date,
    "next_week_start_date": pl.Date,
    "hours_missing": pl.Int16,
    "pr_opened": pl.Int64,
    "pr_closed": pl.Int64,
    "pr_merged": pl.Int64,
    "issue_opened": pl.Int64,
    "issue_closed": pl.Int64,
    "issue_reopened": pl.Int64,
    "review_events": pl.Int64,
    "review_changes_requested": pl.Int64,
    "review_comments_valid": pl.Int64,
    "target_pr_merged_next_wk": pl.Int64,
    "target_composite_tps_next_wk": pl.Float64,
    "target_composite_class_next_wk": pl.Int8,
    "target_quality_norm_next_wk": pl.Float64,
    "target_rework_norm_next_wk": pl.Float64,
    "target_inflow_pressure_norm_next_wk": pl.Float64,
}

GLOBAL_WEEK_TARGETS_SCHEMA: dict[str, pl.DataType] = {
    "iso_year": pl.Int32,
    "iso_week": pl.Int8,
    "week_start_date": pl.Date,
    "next_week_start_date": pl.Date,
    "hours_missing": pl.Int16,
    "coverage_status": pl.String,
    "eligible_repos": pl.Int64,
    "pr_opened": pl.Int64,
    "pr_closed": pl.Int64,
    "pr_merged": pl.Int64,
    "issue_opened": pl.Int64,
    "issue_closed": pl.Int64,
    "issue_reopened": pl.Int64,
    "review_events": pl.Int64,
    "review_changes_requested": pl.Int64,
    "review_comments_valid": pl.Int64,
    "target_pr_merged_next_wk": pl.Int64,
    "target_pr_merged_per_repo_next_wk": pl.Float64,
    "target_composite_tps_next_wk": pl.Float64,
    "target_composite_class_next_wk": pl.Int8,
    "target_quality_norm_next_wk": pl.Float64,
    "target_rework_norm_next_wk": pl.Float64,
    "target_inflow_pressure_norm_next_wk": pl.Float64,
}


def validate_columns(
    schema: pl.Schema | Mapping[str, pl.DataType] | pl.DataFrame | pl.LazyFrame,
    required: Mapping[str, pl.DataType | tuple[pl.DataType, ...]],
    *,
    context: str,
) -> None:
    """Validate that required columns exist in schema and have compatible dtypes.

    Raises PipelineContractError on missing column or incompatible dtype.
    """
    if isinstance(schema, (pl.DataFrame, pl.LazyFrame)):
        schema_dict = dict(schema.collect_schema())
    elif isinstance(schema, pl.Schema):
        schema_dict = dict(schema)
    elif isinstance(schema, Mapping):
        schema_dict = dict(schema)
    else:
        raise PipelineContractError(
            f"[{context}] Expected pl.Schema, dict, pl.DataFrame, or pl.LazyFrame, got {type(schema)}"
        )

    for col_name, expected_dtype in required.items():
        if col_name not in schema_dict:
            raise PipelineContractError(
                f"[{context}] Missing required column '{col_name}'. "
                f"Present columns: {list(schema_dict.keys())}"
            )
        actual_dtype = schema_dict[col_name]
        if isinstance(expected_dtype, (tuple, list, set, frozenset)):
            allowed = tuple(expected_dtype)
            if not any(actual_dtype == dt for dt in allowed):
                raise PipelineContractError(
                    f"[{context}] Column '{col_name}' has invalid dtype {actual_dtype}; "
                    f"expected one of {allowed}"
                )
        else:
            if actual_dtype != expected_dtype:
                raise PipelineContractError(
                    f"[{context}] Column '{col_name}' has invalid dtype {actual_dtype}; "
                    f"expected {expected_dtype}"
                )


def assert_exact_schema(
    df: pl.DataFrame | pl.LazyFrame,
    expected: Mapping[str, pl.DataType],
    *,
    context: str,
) -> None:
    """Assert that DataFrame schema matches expected column names, order, and dtypes exactly.

    Raises PipelineAssertionError on column mismatch, order mismatch, or dtype mismatch.
    """
    if hasattr(df, "collect_schema"):
        schema = df.collect_schema()
    else:
        schema = df.schema
    actual_cols = list(schema.keys())
    expected_cols = list(expected.keys())

    missing = [c for c in expected_cols if c not in schema]
    extra = [c for c in actual_cols if c not in expected]
    if missing or extra:
        raise PipelineAssertionError(
            f"[{context}] Schema column mismatch: missing={missing}, extra={extra}"
        )

    if actual_cols != expected_cols:
        raise PipelineAssertionError(
            f"[{context}] Schema column order mismatch: actual={actual_cols}, expected={expected_cols}"
        )

    for col, exp_dtype in expected.items():
        act_dtype = schema[col]
        if act_dtype != exp_dtype:
            raise PipelineAssertionError(
                f"[{context}] Column '{col}' dtype mismatch: actual={act_dtype}, expected={exp_dtype}"
            )
