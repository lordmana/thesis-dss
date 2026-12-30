from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

from software_team_performance.extraction.bot_filtering import is_bot_login_expr
from software_team_performance.extraction.consolidation import assert_exact_polars_schema
from software_team_performance.extraction.identity import load_repo_identity_audit
from software_team_performance.extraction.schemas import (
    GLOBAL_RANDOM_SEED,
    POPULARITY_EVENT_TYPES,
    PartitionRole,
    Step1Config,
    is_restricted_path,
)
from software_team_performance.preparation.cleaning import (
    align_step2_events_schema,
    anonymise_contributor_frame,
    enforce_step2_types_and_pit_timestamps,
    filter_popularity_events,
    summarize_bot_matches,
)
from software_team_performance.preparation.config import SplitRole, Step2Config
from software_team_performance.preparation.daily_panel import build_point_in_time_daily_panel
from software_team_performance.preparation.eda import (
    apply_pruned_raw_schema,
    fit_raw_pruning_schema,
    run_collinearity_audit,
    save_pruned_schema_artifact,
)
from software_team_performance.preparation.partitioning import (
    assign_split_role,
    audit_and_filter_contributor_overlap,
    trim_odd_weeks_and_assign_biweeks,
)
from software_team_performance.preparation.schemas import (
    STEP2_DAILY_PANEL_FULL_SCHEMA,
    STEP2_EVENTS_CLEANED_SCHEMA,
)


def _atomic_write_parquet(frame: pl.DataFrame | pl.LazyFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".parquet.tmp")
    if isinstance(frame, pl.LazyFrame):
        frame.sink_parquet(tmp_path, compression="zstd")
    else:
        frame.write_parquet(tmp_path, compression="zstd")
    os.replace(tmp_path, output_path)


def _atomic_write_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp_path, output_path)


def _atomic_write_csv(df: pl.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".csv.tmp")
    df.write_csv(tmp_path)
    os.replace(tmp_path, output_path)


def _process_single_repo_parquet(
    parquet_path: Path,
    *,
    staging_path: Path,
    config: Step2Config,
    shared_actor_set: frozenset[str],
    kept_oos_repos: frozenset[str],
    train_start: date,
    train_end: date,
    test_start: date,
    test_end: date,
    lookback_start: date,
    lookback_end: date,
) -> tuple[Path | None, pl.DataFrame | None, dict[str, Any]]:
    raw_df = pl.read_parquet(parquet_path)
    if raw_df.is_empty():
        return None, None, {"odd_week_trimmed_series": 0, "dropped_rows": 0, "kept_rows": 0}

    part_role = str(raw_df["partition_role"].cast(pl.String)[0])
    repo_name = str(raw_df["repo_name"][0])
    if part_role == PartitionRole.EXTERNAL_OOS.value and repo_name not in kept_oos_repos:
        return None, None, {"odd_week_trimmed_series": 0, "dropped_rows": 0, "kept_rows": 0}

    filtered = filter_popularity_events(raw_df)
    split_df = assign_split_role(filtered, config)
    human_df = split_df.filter(~is_bot_login_expr("actor_login"))

    if (
        part_role == PartitionRole.EXTERNAL_OOS.value
        and config.oos_overlap_filter_mode == "actor_event_removal"
        and shared_actor_set
    ):
        human_df = human_df.filter(
            ~pl.col("actor_login")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_lowercase()
            .is_in(sorted(shared_actor_set))
        )

    if human_df.is_empty():
        return None, None, {"odd_week_trimmed_series": 0, "dropped_rows": 0, "kept_rows": 0}

    typed_df = enforce_step2_types_and_pit_timestamps(human_df)
    anonymised_df = anonymise_contributor_frame(typed_df)

    first_d: date = anonymised_df["date"].min()
    span_overrides: dict[tuple[str, str], tuple[date, date]] = {}
    for split_val in anonymised_df["split_role"].unique().to_list():
        split_str = str(split_val)
        if split_str == SplitRole.CORE_TRAIN_VAL.value:
            span_overrides[(repo_name, split_str)] = (max(train_start, first_d), train_end)
        elif split_str in (SplitRole.CORE_INTERNAL_TEST.value, SplitRole.EXTERNAL_OOS_TEST.value):
            span_overrides[(repo_name, split_str)] = (max(test_start, first_d), test_end)
        elif split_str == SplitRole.EXTERNAL_OOS_LOOKBACK.value:
            span_overrides[(repo_name, split_str)] = (lookback_start, lookback_end)

    trimmed_df, trim_stats = trim_odd_weeks_and_assign_biweeks(
        anonymised_df,
        span_overrides=span_overrides,
    )
    if trimmed_df.is_empty():
        return None, None, trim_stats

    aligned_df = align_step2_events_schema(trimmed_df)
    daily_df, _ = build_point_in_time_daily_panel(aligned_df, config)
    staging_path.parent.mkdir(parents=True, exist_ok=True)
    aligned_df.write_parquet(staging_path, compression="zstd")
    return staging_path, daily_df, trim_stats


def run_step2_pipeline(
    config: Step2Config = Step2Config(),
    *,
    write_outputs: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    random.seed(config.seed or GLOBAL_RANDOM_SEED)
    np.random.seed(config.seed or GLOBAL_RANDOM_SEED)

    step1: Step1Config = config.step1
    manifest_df = pl.read_parquet(step1.manifest_parquet_path)
    identity_resolution = load_repo_identity_audit(step1.audit_csv_path, config.extraction_start_utc)

    parquet_paths = sorted(
        p
        for p in step1.parquet_output_dir.glob("*/*.parquet")
        if not is_restricted_path(p)
    )
    if not parquet_paths:
        raise FileNotFoundError(f"No Step 1 parquet files found under {step1.parquet_output_dir}")

    if identity_resolution.excluded_repos:
        filtered_paths: list[Path] = []
        for p in parquet_paths:
            repo_header = pl.scan_parquet(p).select("repo_name").head(1).collect()
            if repo_header.is_empty() or str(repo_header["repo_name"][0]) not in identity_resolution.excluded_repos:
                filtered_paths.append(p)
        parquet_paths = filtered_paths

    raw_lf = pl.scan_parquet([str(p) for p in parquet_paths])

    pop_df = (
        pl.read_parquet(step1.popularity_parquet_path)
        if step1.popularity_parquet_path.exists()
        else pl.DataFrame(
            schema={
                "org_name": pl.String,
                "repo_name": pl.String,
                "partition_role": pl.String,
                "event_type": pl.String,
                "date": pl.Date,
                "event_count": pl.Int64,
            }
        )
    )
    popularity_by_partition = (
        pop_df.group_by([pl.col("partition_role").cast(pl.String), pl.col("event_type").cast(pl.String)])
        .agg(pl.col("event_count").sum().cast(pl.Int64).alias("event_count"))
        .sort(["partition_role", "event_type"])
        .to_dicts()
    )

    audit_scan_lf = raw_lf.select(
        "org_name",
        "repo_name",
        pl.col("partition_role").cast(pl.String),
        pl.col("event_type").cast(pl.String),
        "actor_login",
        "created_at",
    )
    raw_counts_by_partition_event = (
        audit_scan_lf.group_by(["partition_role", "event_type"])
        .agg(pl.len().cast(pl.Int64).alias("event_count"))
        .sort(["partition_role", "event_type"])
        .collect()
        .to_dicts()
    )

    activity_lf = filter_popularity_events(audit_scan_lf)
    inline_pop_dropped = (
        audit_scan_lf.filter(pl.col("event_type").is_in(list(POPULARITY_EVENT_TYPES)))
        .select(pl.len().cast(pl.Int64))
        .collect()
        .item()
    )

    split_lf = assign_split_role(activity_lf, config)
    pre_split_counts = (
        activity_lf.group_by("partition_role")
        .agg(pl.len().cast(pl.Int64).alias("event_count"))
        .sort("partition_role")
        .collect()
        .to_dicts()
    )
    in_window_counts = (
        split_lf.group_by(["partition_role", "split_role"])
        .agg(pl.len().cast(pl.Int64).alias("event_count"))
        .sort(["partition_role", "split_role"])
        .collect()
        .to_dicts()
    )

    bot_summary_df = summarize_bot_matches(split_lf, login_col="actor_login")
    bot_counts_by_split = (
        split_lf.filter(is_bot_login_expr("actor_login"))
        .group_by(["partition_role", "split_role"])
        .agg(pl.len().cast(pl.Int64).alias("bot_events"))
        .sort(["partition_role", "split_role"])
        .collect()
        .to_dicts()
    )
    bot_rule_totals = (
        bot_summary_df.group_by("match_rule")
        .agg(pl.col("event_count").sum().cast(pl.Int64).alias("event_count"))
        .sort("event_count", descending=True)
        .to_dicts()
    )

    human_lf = split_lf.filter(~is_bot_login_expr("actor_login"))
    human_counts_by_split = (
        human_lf.group_by(["partition_role", "split_role"])
        .agg(pl.len().cast(pl.Int64).alias("human_events"))
        .sort(["partition_role", "split_role"])
        .collect()
        .to_dicts()
    )

    core_train_actor_lf = human_lf.filter(pl.col("split_role") == SplitRole.CORE_TRAIN_VAL.value).select("actor_login")
    oos_raw_df = human_lf.filter(pl.col("partition_role") == PartitionRole.EXTERNAL_OOS.value).collect()
    oos_clean_df, overlap_summary, repo_overlap_df, org_overlap_df = audit_and_filter_contributor_overlap(
        core_train_actor_lf,
        oos_raw_df,
        login_col="actor_login",
        drop_zero_test_repos=True,
        max_repo_shared_event_share=config.max_repo_shared_event_share,
        filter_mode=config.oos_overlap_filter_mode,
    )

    train_actors_set = set(
        core_train_actor_lf.select(
            pl.col("actor_login").cast(pl.String).str.strip_chars().str.to_lowercase().alias("actor")
        )
        .filter(pl.col("actor").is_not_null() & ~pl.col("actor").is_in(["", "none", "null"]))
        .unique()
        .collect()["actor"]
        .to_list()
    )
    pre_oos_actors_set = set(
        oos_raw_df.select(
            pl.col("actor_login").cast(pl.String).str.strip_chars().str.to_lowercase().alias("actor")
        )
        .filter(pl.col("actor").is_not_null() & ~pl.col("actor").is_in(["", "none", "null"]))
        .unique()["actor"]
        .to_list()
    )
    shared_actor_set = frozenset(train_actors_set & pre_oos_actors_set)
    kept_oos_repos = frozenset(
        oos_clean_df["repo_name"].unique().to_list() if oos_clean_df.height > 0 else []
    )
    del oos_raw_df, oos_clean_df

    train_start = config.extraction_start_utc.date()
    train_end = config.pre_cutoff_end_utc.date() - timedelta(days=1)
    test_start = config.pre_cutoff_end_utc.date()
    test_end = config.extraction_end_utc.date() - timedelta(days=1)
    lookback_start = config.external_oos_lookback_start_utc.date()
    lookback_end = train_end

    repo_keys: list[tuple[str, str, Path]] = []
    for p in parquet_paths:
        meta = pl.scan_parquet(p).select("org_name", "repo_name").head(1).collect()
        if meta.is_empty():
            continue
        repo_keys.append((str(meta["org_name"][0]), str(meta["repo_name"][0]), p))
    repo_keys.sort(key=lambda item: (item[0], item[1]))

    staging_dir = config.staging_dir
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    def _run_repo(idx_item: tuple[int, tuple[str, str, Path]]) -> tuple[Path | None, pl.DataFrame | None, dict[str, Any]]:
        idx, (_, repo_name, src_path) = idx_item
        safe_slug = repo_name.replace("/", "__")
        stage_file = staging_dir / f"{idx:04d}_{safe_slug}.parquet"
        return _process_single_repo_parquet(
            src_path,
            staging_path=stage_file,
            config=config,
            shared_actor_set=shared_actor_set,
            kept_oos_repos=kept_oos_repos,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            lookback_start=lookback_start,
            lookback_end=lookback_end,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_run_repo, enumerate(repo_keys)))

    staged_files = [item[0] for item in results if item[0] is not None]
    daily_frames = [item[1] for item in results if item[1] is not None]
    trim_stats = {
        "total_series": sum(int(item[2].get("total_series", 0)) for item in results),
        "odd_week_trimmed_series": sum(int(item[2].get("odd_week_trimmed_series", 0)) for item in results),
        "dropped_rows": sum(int(item[2].get("dropped_rows", 0)) for item in results),
        "kept_rows": sum(int(item[2].get("kept_rows", 0)) for item in results),
    }

    if not staged_files or not daily_frames:
        raise RuntimeError("No cleaned events or daily panel rows survived Step 2 filtering")

    events_lf = pl.concat([pl.scan_parquet(p) for p in staged_files], how="vertical")
    assert_exact_polars_schema(
        events_lf.collect_schema(),
        STEP2_EVENTS_CLEANED_SCHEMA,
        context="step2_events_cleaned",
    )

    daily_panel_full_df = pl.concat(daily_frames, how="vertical").sort(["org_name", "repo_name", "date"])
    assert_exact_polars_schema(
        daily_panel_full_df.schema,
        STEP2_DAILY_PANEL_FULL_SCHEMA,
        context="step2_daily_panel_full",
    )

    train_daily_df = daily_panel_full_df.filter(pl.col("split_role") == SplitRole.CORE_TRAIN_VAL.value)
    pruned_artifact, eda_stats_df, pooled_corr, within_corr, corr_cols = fit_raw_pruning_schema(
        train_daily_df,
        thresholds=config.pruning,
    )
    daily_panel_pruned_df = apply_pruned_raw_schema(daily_panel_full_df, pruned_artifact)

    collinearity_proxy_cols = [
        c
        for c in pruned_artifact.kept_metric_columns
        if c not in ("avg_body_len", "avg_additions_per_pr", "avg_changed_files_per_pr")
    ]
    collinearity_result = run_collinearity_audit(
        train_daily_df,
        collinearity_proxy_cols,
        threshold=config.collinearity_abs_rho,
    )

    final_cleaned_events_by_split = (
        events_lf.group_by(["partition_role", "split_role"])
        .agg(
            pl.len().cast(pl.Int64).alias("events"),
            pl.col("repo_name").n_unique().cast(pl.Int64).alias("repos"),
            pl.col("org_name").n_unique().cast(pl.Int64).alias("orgs"),
            pl.col("actor_login").drop_nulls().n_unique().cast(pl.Int64).alias("unique_hashed_actors"),
        )
        .sort(["partition_role", "split_role"])
        .collect()
        .to_dicts()
    )

    cleaning_audit: dict[str, Any] = {
        "seed": config.seed,
        "manifest_repos_total": manifest_df.height,
        "identity_excluded_repos": sorted(identity_resolution.excluded_repos),
        "raw_activity_events_by_partition_event": raw_counts_by_partition_event,
        "popularity_events_by_partition_event": popularity_by_partition,
        "inline_popularity_events_dropped": int(inline_pop_dropped),
        "pre_split_activity_events_by_partition": pre_split_counts,
        "in_window_activity_events_by_split": in_window_counts,
        "bot_events_by_split": bot_counts_by_split,
        "bot_events_by_rule": bot_rule_totals,
        "top_bot_logins": bot_summary_df.head(25).to_dicts(),
        "human_events_by_split": human_counts_by_split,
        "overlap_summary": overlap_summary,
        "odd_week_trim_stats": trim_stats,
        "final_cleaned_events_by_split": final_cleaned_events_by_split,
        "final_daily_panel_by_split": (
            daily_panel_pruned_df.group_by(["partition_role", "split_role"])
            .agg(
                pl.len().cast(pl.Int64).alias("repo_days"),
                pl.col("repo_name").n_unique().cast(pl.Int64).alias("repos"),
                pl.col("bi_week_id").n_unique().cast(pl.Int64).alias("bi_weeks"),
                pl.col("date").min().cast(pl.String).alias("min_date"),
                pl.col("date").max().cast(pl.String).alias("max_date"),
            )
            .sort(["partition_role", "split_role"])
            .to_dicts()
        ),
        "iteration1_pruning": {
            "total_raw_metric_columns": len(eda_stats_df),
            "kept_metric_columns": len(pruned_artifact.kept_metric_columns),
            "dropped_metric_columns": pruned_artifact.dropped_metric_columns,
        },
        "iteration2_collinearity_demo": {
            "threshold": config.collinearity_abs_rho,
            "input_proxy_features": len(collinearity_proxy_cols),
            "kept_features": list(collinearity_result.kept_features),
            "dropped_features": list(collinearity_result.dropped_features),
            "clusters": {str(k): list(v) for k, v in collinearity_result.clusters.items()},
        },
    }

    overlap_payload = {
        "summary": overlap_summary,
        "by_org": org_overlap_df.to_dicts(),
        "by_repo": repo_overlap_df.to_dicts(),
    }

    if write_outputs:
        _atomic_write_parquet(events_lf, config.events_path)
        _atomic_write_parquet(daily_panel_pruned_df, config.daily_panel_path)
        _atomic_write_json(overlap_payload, config.overlap_json_path)
        _atomic_write_csv(repo_overlap_df, config.overlap_csv_path)
        _atomic_write_json(cleaning_audit, config.cleaning_audit_path)
        save_pruned_schema_artifact(pruned_artifact, config.pruned_schema_path)

    shutil.rmtree(staging_dir, ignore_errors=True)

    return {
        "cleaning_audit": cleaning_audit,
        "overlap_payload": overlap_payload,
        "pruned_schema": pruned_artifact.model_dump(),
        "eda_stats": eda_stats_df,
        "pooled_corr": pooled_corr,
        "within_corr": within_corr,
        "corr_cols": corr_cols,
        "collinearity_result": collinearity_result,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stp-step2")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = Step2Config(project_root=Path(args.project_root)) if args.project_root else Step2Config()
    result = run_step2_pipeline(config, write_outputs=not args.dry_run)
    print(json.dumps(result["cleaning_audit"]["final_daily_panel_by_split"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
