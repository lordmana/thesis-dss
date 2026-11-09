"""End-to-end target pipeline orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import polars as pl

from software_team_performance.target_pipeline.assertions import run_all_assertions
from software_team_performance.target_pipeline.calendar import build_week_coverage
from software_team_performance.target_pipeline.cleaning import clean_raw_events
from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.io import write_outputs
from software_team_performance.target_pipeline.preflight import preflight_repo_checks
from software_team_performance.target_pipeline.report import run_sanity_check_and_comparison
from software_team_performance.target_pipeline.signals import extract_signal_events
from software_team_performance.target_pipeline.targets import build_targets
from software_team_performance.target_pipeline.weekly import extract_weekly_atomic_signals


def run_pipeline(
    df_raw: pl.DataFrame | pl.LazyFrame,
    df_week_coverage: pl.DataFrame,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: Sequence[str] = (),
    out_dir: str | Path | None = None,
    cfg: PipelineConfig = PipelineConfig(),
    coverage_assumed: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Execute complete end-to-end target pipeline from raw events to verified outputs.

    Chains:
    - Step 0: Preflight checks on aliases and excluded repos (preflight_repo_checks).
    - Step 1: Raw events cleaning, normalization, and flags (clean_raw_events).
    - Step 2: Signal extraction, calendar spine/coverage, and weekly tables (extract_weekly_atomic_signals).
    - Step 3: Component calculation and causal next-week targets (build_targets).
    - Step 4: Full sanity checks, comparisons, sensitivity suite, and invariant assertions.
    - Step 5: Verified disk write (write_outputs) when out_dir is provided.

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame, dict]
        (repo_week_targets, global_week_targets, diagnostics)
    """
    # Step 0: Preflight
    preflight_diag = preflight_repo_checks(
        df_raw=df_raw,
        df_repo_alias=df_repo_alias,
        excluded_repos=excluded_repos,
        cfg=cfg,
    )

    # Step 1: Cleaning
    df_cleaned, cleaning_diag = clean_raw_events(
        df_raw=df_raw,
        df_repo_alias=df_repo_alias,
        excluded_repos=excluded_repos,
        cfg=cfg,
    )

    # Step 2: Signal extraction & weekly tables
    df_signal_events, signal_diag = extract_signal_events(df_cleaned, cfg=cfg)
    df_cov, cov_diag = build_week_coverage(df_week_coverage, cfg=cfg)

    repo_week_signals, global_week_signals, weekly_diag = extract_weekly_atomic_signals(
        df_cleaned=df_cleaned,
        df_week_coverage=df_week_coverage,
        cfg=cfg,
    )

    # Step 3: Fixed-bound components and causal next-week targets
    repo_week_targets, global_week_targets = build_targets(
        repo_week_signals=repo_week_signals,
        global_week_signals=global_week_signals,
        cfg=cfg,
    )

    # Step 4: Sanity check, comparisons, sensitivity suite, and assertions
    diagnostics = run_sanity_check_and_comparison(
        df_raw=df_raw,
        df_cleaned=df_cleaned,
        df_signal_events=df_signal_events,
        df_week_cov=df_cov,
        repo_week_signals=repo_week_signals,
        global_week_signals=global_week_signals,
        repo_week_targets=repo_week_targets,
        global_week_targets=global_week_targets,
        preflight_diag=preflight_diag,
        cleaning_diag=cleaning_diag,
        signal_diag=signal_diag,
        cov_diag=cov_diag,
        cfg=cfg,
        coverage_assumed=coverage_assumed,
        raise_on_assertion_failure=False,
    )

    # Enforce all invariant assertions
    run_all_assertions(
        repo_week_targets=repo_week_targets,
        global_week_targets=global_week_targets,
        df_week_cov=df_cov,
        df_signal_events=df_signal_events,
        cfg=cfg,
        raise_on_fail=True,
        repo_week_signals=repo_week_signals,
    )

    # Step 5: Write verified outputs if requested
    if out_dir is not None:
        write_outputs(
            repo_week_targets=repo_week_targets,
            global_week_targets=global_week_targets,
            diagnostics=diagnostics,
            out_dir=out_dir,
        )

    return repo_week_targets, global_week_targets, diagnostics
