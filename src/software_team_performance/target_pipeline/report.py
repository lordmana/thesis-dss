"""Step 4c: Diagnostics assembly, sanitization, and structured reporting."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime, timezone
import math
from typing import Any

import polars as pl

from software_team_performance.target_pipeline.assertions import run_all_assertions
from software_team_performance.target_pipeline.comparison import (
    compute_signal_distributions,
    compare_global_targets,
    compare_repo_targets,
)
from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    DIAGNOSTICS_TOP_KEYS,
    PipelineAssertionError,
)
from software_team_performance.target_pipeline.sensitivity import run_sensitivity_suite


def sanitize_for_json(obj: Any) -> Any:
    """Recursively sanitize data structures for standard JSON compliance.

    - dates and datetimes serialized to ISO 8601 strings.
    - NaN and infinity converted to None (JSON null).
    - sets and tuples converted to lists.
    - dataclasses converted to dictionaries.
    """
    if obj is None:
        return None
    if isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [sanitize_for_json(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if hasattr(obj, "__dataclass_fields__"):
        return sanitize_for_json(asdict(obj))
    return str(obj)


def run_sanity_check_and_comparison(
    df_raw: pl.DataFrame | pl.LazyFrame,
    df_cleaned: pl.DataFrame | pl.LazyFrame,
    df_signal_events: pl.DataFrame,
    df_week_cov: pl.DataFrame,
    repo_week_signals: pl.DataFrame,
    global_week_signals: pl.DataFrame,
    repo_week_targets: pl.DataFrame,
    global_week_targets: pl.DataFrame,
    preflight_diag: dict[str, Any],
    cleaning_diag: dict[str, Any],
    signal_diag: dict[str, Any],
    cov_diag: dict[str, Any],
    cfg: PipelineConfig = PipelineConfig(),
    coverage_assumed: bool = False,
    raise_on_assertion_failure: bool = False,
) -> dict[str, Any]:
    """Assemble all 12 top-level diagnostics sections and sanitize for JSON serialization.

    Adheres strictly to Section 5.9:
    Top-level keys must exactly match DIAGNOSTICS_TOP_KEYS:
    meta, preflight, cleaning, signals, coverage, bot, distribution,
    global_target_comparison, repo_target_comparison, divergence_cases, sensitivity, assertions.
    """
    # 1. Distribution comparisons
    distribution = compute_signal_distributions(repo_week_signals)
    global_comp, div_cases = compare_global_targets(global_week_targets, cfg=cfg)
    repo_comp = compare_repo_targets(repo_week_targets, cfg=cfg)

    # 2. Sensitivity suite
    sensitivity = run_sensitivity_suite(
        repo_week_signals=repo_week_signals,
        global_week_signals=global_week_signals,
        repo_week_targets=repo_week_targets,
        global_week_targets=global_week_targets,
        df_signal_events=df_signal_events,
        df_week_cov=df_week_cov,
        cfg=cfg,
    )

    # 3. Invariant assertions
    assertions = run_all_assertions(
        repo_week_targets=repo_week_targets,
        global_week_targets=global_week_targets,
        df_week_cov=df_week_cov,
        df_signal_events=df_signal_events,
        cfg=cfg,
        raise_on_fail=raise_on_assertion_failure,
        repo_week_signals=repo_week_signals,
    )

    # 4. Bot diagnostic counts
    if isinstance(df_cleaned, pl.LazyFrame):
        df_cln = df_cleaned.collect()
    else:
        df_cln = df_cleaned

    bot_diag: dict[str, Any] = {
        "actor_bot_level_counts": (
            df_cln["actor_bot_level"].value_counts().to_dicts()
            if "actor_bot_level" in df_cln.columns
            else []
        ),
        "creator_bot_level_counts": (
            df_cln["creator_bot_level"].value_counts().to_dicts()
            if "creator_bot_level" in df_cln.columns
            else []
        ),
        "automation_branch_count": (
            int((df_cln["automation_branch"] == True).sum())  # noqa: E712
            if "automation_branch" in df_cln.columns
            else 0
        ),
        "automation_template_count": (
            int((df_cln["automation_template"] == True).sum())  # noqa: E712
            if "automation_template" in df_cln.columns
            else 0
        ),
        "valid_comments_count": (
            int((df_cln["is_valid_comment"] == True).sum())  # noqa: E712
            if "is_valid_comment" in df_cln.columns
            else 0
        ),
    }

    # 5. Row counts and meta
    if isinstance(df_raw, pl.LazyFrame):
        raw_height = df_raw.select(pl.len()).collect().item()
    else:
        raw_height = df_raw.height

    meta_diag: dict[str, Any] = {
        "spec_id": "STP-TARGET-001",
        "polars_version": pl.__version__,
        "config": asdict(cfg),
        "dedup_mode": signal_diag.get("dedup_mode", "approximate"),
        "coverage_assumed": coverage_assumed,
        "row_counts": {
            "raw_events": raw_height,
            "cleaned_events": df_cln.height,
            "signal_events": df_signal_events.height,
            "repo_week_signals": repo_week_signals.height,
            "global_week_signals": global_week_signals.height,
            "repo_week_targets": repo_week_targets.height,
            "global_week_targets": global_week_targets.height,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    diagnostics_raw: dict[str, Any] = {
        "meta": meta_diag,
        "preflight": preflight_diag,
        "cleaning": cleaning_diag,
        "signals": signal_diag,
        "coverage": cov_diag,
        "bot": bot_diag,
        "distribution": distribution,
        "global_target_comparison": global_comp,
        "repo_target_comparison": repo_comp,
        "divergence_cases": div_cases,
        "sensitivity": sensitivity,
        "assertions": assertions,
    }

    # Verify that all 12 keys exist exactly
    for k in DIAGNOSTICS_TOP_KEYS:
        if k not in diagnostics_raw:
            raise PipelineAssertionError(f"Missing required top-level diagnostic key: '{k}'")

    return sanitize_for_json(diagnostics_raw)
