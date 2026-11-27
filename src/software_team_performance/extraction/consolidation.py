from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Sequence

import polars as pl

from software_team_performance.extraction.identity import apply_canonical_repo_mapping
from software_team_performance.extraction.schemas import (
    ALL_STEP1_EVENT_TYPES,
    EXPORT_COLUMNS,
    POPULARITY_EVENT_TYPES,
    PartitionRole,
    STEP1_EVENTS_PARQUET_SCHEMA,
    STEP1_MANIFEST_SCHEMA,
    STEP1_ORG_RANKING_SCHEMA,
    STEP1_POPULARITY_PARQUET_SCHEMA,
    Step1Config,
    is_restricted_path,
)

RAW_CSV_STRING_SCHEMA: Final[dict[str, pl.DataType]] = {
    col: pl.String for col in EXPORT_COLUMNS
}

EPOCH_NULL_SENTINELS: Final[list[str]] = [
    "",
    "1970-01-01 00:00:00",
    "1970-01-01T00:00:00Z",
    "0000-00-00 00:00:00",
]


def _parse_utc_timestamp_expr(col_name: str, *, allow_epoch_null: bool) -> pl.Expr:
    trimmed = pl.col(col_name).cast(pl.String).str.strip_chars()
    if allow_epoch_null:
        trimmed = (
            pl.when(trimmed.is_null() | trimmed.is_in(EPOCH_NULL_SENTINELS))
            .then(None)
            .otherwise(trimmed)
        )
    has_tz = trimmed.str.contains(r"(?:[Zz]|[+-]\d{2}:?\d{2})$")
    normalized = (
        pl.when(trimmed.is_null() | (trimmed == ""))
        .then(None)
        .when(has_tz)
        .then(trimmed)
        .otherwise(trimmed + pl.lit("Z"))
    )
    return normalized.str.to_datetime(time_unit="us", time_zone="UTC", strict=False).alias(col_name)


def _parse_bool_expr(col_name: str) -> pl.Expr:
    lowered = pl.col(col_name).cast(pl.String).str.strip_chars().str.to_lowercase()
    return lowered.is_in(["1", "true", "t", "yes"]).alias(col_name)


def _parse_int_expr(col_name: str) -> pl.Expr:
    return (
        pl.col(col_name)
        .cast(pl.String)
        .str.strip_chars()
        .cast(pl.Int64, strict=False)
        .fill_null(0)
        .alias(col_name)
    )


def assert_exact_polars_schema(
    actual_schema: pl.Schema,
    expected_schema: dict[str, pl.DataType],
    *,
    context: str,
) -> None:
    actual_cols = list(actual_schema.names())
    expected_cols = list(expected_schema.keys())
    if actual_cols != expected_cols:
        raise AssertionError(
            f"[{context}] Column mismatch: actual={actual_cols}, expected={expected_cols}"
        )
    for col_name, exp_dtype in expected_schema.items():
        act_dtype = actual_schema[col_name]
        if act_dtype != exp_dtype:
            raise AssertionError(
                f"[{context}] Dtype mismatch on {col_name!r}: actual={act_dtype}, expected={exp_dtype}"
            )


def build_typed_events_lazyframe(
    source_frames: Sequence[pl.LazyFrame],
    *,
    canonical_repo_name: str,
    partition_role: str,
    alias_to_canonical: dict[str, str],
    since_utc: datetime,
    until_utc: datetime,
) -> pl.LazyFrame:
    if not source_frames:
        return pl.DataFrame(schema=STEP1_EVENTS_PARQUET_SCHEMA).lazy()

    raw_lf = pl.concat(list(source_frames), how="diagonal_relaxed")
    mapped_lf = apply_canonical_repo_mapping(raw_lf, alias_to_canonical)
    canonical_org = canonical_repo_name.split("/", 1)[0]

    typed_lf = (
        mapped_lf.with_columns(
            pl.lit(canonical_org).cast(pl.String).alias("org_name"),
            pl.lit(canonical_repo_name).cast(pl.String).alias("repo_name"),
            pl.col("raw_repo_name").cast(pl.String).fill_null(canonical_repo_name),
            pl.lit(partition_role).cast(pl.Categorical).alias("partition_role"),
            pl.col("event_type").cast(pl.String).str.strip_chars().cast(pl.Categorical),
            pl.col("actor_login").cast(pl.String).fill_null(""),
            _parse_utc_timestamp_expr("created_at", allow_epoch_null=False),
            pl.col("action").cast(pl.String).fill_null("none").cast(pl.Categorical),
            _parse_int_expr("number"),
            _parse_int_expr("comment_id"),
            pl.col("creator_user_login").cast(pl.String).fill_null(""),
            pl.col("author_association").cast(pl.String).fill_null("NONE").cast(pl.Categorical),
            _parse_bool_expr("merged"),
            _parse_utc_timestamp_expr("merged_at", allow_epoch_null=True),
            _parse_utc_timestamp_expr("closed_at", allow_epoch_null=True),
            pl.col("merged_by").cast(pl.String).fill_null(""),
            _parse_int_expr("commits"),
            _parse_int_expr("additions"),
            _parse_int_expr("deletions"),
            _parse_int_expr("changed_files"),
            _parse_int_expr("review_comments"),
            _parse_int_expr("comments"),
            pl.col("state").cast(pl.String).fill_null("none").cast(pl.Categorical),
            pl.col("labels").cast(pl.String).fill_null(""),
            pl.col("assignee").cast(pl.String).fill_null(""),
            pl.col("assignees").cast(pl.String).fill_null(""),
            pl.col("review_state").cast(pl.String).fill_null("none").cast(pl.Categorical),
            pl.col("requested_reviewers").cast(pl.String).fill_null(""),
            _parse_int_expr("push_size"),
            _parse_int_expr("push_distinct_size"),
            pl.col("ref").cast(pl.String).fill_null(""),
            pl.col("ref_type").cast(pl.String).fill_null("none").cast(pl.Categorical),
            pl.col("release_tag_name").cast(pl.String).fill_null(""),
            pl.col("member_login").cast(pl.String).fill_null(""),
            pl.col("title").cast(pl.String).fill_null(""),
            pl.col("body").cast(pl.String).fill_null(""),
            pl.col("commit_id").cast(pl.String).fill_null(""),
            pl.col("original_commit_id").cast(pl.String).fill_null(""),
            pl.col("head_sha").cast(pl.String).fill_null(""),
            pl.col("path").cast(pl.String).fill_null(""),
            pl.col("head_ref").cast(pl.String).fill_null(""),
            pl.col("base_ref").cast(pl.String).fill_null(""),
            _parse_bool_expr("maintainer_can_modify"),
            pl.col("requested_teams").cast(pl.String).fill_null(""),
            _parse_bool_expr("locked"),
        )
        .filter(
            pl.col("created_at").is_not_null()
            & (pl.col("created_at") >= pl.lit(since_utc))
            & (pl.col("created_at") < pl.lit(until_utc))
            & pl.col("event_type").cast(pl.String).is_in(list(ALL_STEP1_EVENT_TYPES))
        )
        .with_columns(pl.col("created_at").dt.date().alias("date"))
        .select(list(STEP1_EVENTS_PARQUET_SCHEMA.keys()))
        .sort(["created_at", "event_type", "comment_id"])
    )
    return typed_lf


def _compute_parquet_summary_metrics(
    parquet_path: Path,
    oos_lookback_start_utc: datetime,
) -> dict[str, Any]:
    lf = pl.scan_parquet(parquet_path)
    assert_exact_polars_schema(
        lf.collect_schema(),
        STEP1_EVENTS_PARQUET_SCHEMA,
        context=str(parquet_path),
    )
    stats = (
        lf.select(
            pl.len().cast(pl.Int64).alias("total_events"),
            pl.col("actor_login")
            .filter(pl.col("actor_login") != "")
            .n_unique()
            .cast(pl.Int64)
            .alias("unique_contributors"),
            (pl.col("event_type").cast(pl.String) == "PullRequestReviewEvent")
            .sum()
            .cast(pl.Int64)
            .alias("pr_review_events"),
            (pl.col("created_at") >= pl.lit(oos_lookback_start_utc))
            .sum()
            .cast(pl.Int64)
            .alias("oos_window_events"),
            pl.col("created_at").min().alias("min_created_at"),
            pl.col("created_at").max().alias("max_created_at"),
        )
        .collect()
        .to_dicts()[0]
    )
    stats["parquet_size_bytes"] = int(parquet_path.stat().st_size)
    return stats


def consolidate_single_repository_parquet(
    *,
    canonical_repo_name: str,
    partition_role: str,
    csv_paths: Sequence[Path],
    output_parquet_path: Path,
    alias_to_canonical: dict[str, str],
    config: Step1Config,
    reuse_existing_parquet: bool = True,
) -> dict[str, Any]:
    valid_csvs = [p for p in csv_paths if p.exists() and not is_restricted_path(p) and p.stat().st_size > 0]
    if not valid_csvs:
        raise FileNotFoundError(f"No valid CSV files found for {canonical_repo_name}")

    if reuse_existing_parquet and output_parquet_path.exists() and output_parquet_path.stat().st_size > 0:
        newest_csv_mtime = max(p.stat().st_mtime for p in valid_csvs)
        if output_parquet_path.stat().st_mtime >= newest_csv_mtime:
            try:
                return _compute_parquet_summary_metrics(
                    output_parquet_path,
                    config.external_oos_lookback_start_utc,
                )
            except AssertionError:
                pass

    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = output_parquet_path.with_suffix(".parquet.tmp")
    scans = [
        pl.scan_csv(
            csv_path,
            schema_overrides=RAW_CSV_STRING_SCHEMA,
            null_values=[],
            encoding="utf8-lossy",
        )
        for csv_path in valid_csvs
    ]
    typed_lf = build_typed_events_lazyframe(
        scans,
        canonical_repo_name=canonical_repo_name,
        partition_role=partition_role,
        alias_to_canonical=alias_to_canonical,
        since_utc=config.extraction_start_utc,
        until_utc=config.extraction_end_utc,
    )
    typed_lf.sink_parquet(tmp_parquet, compression="zstd")
    os.replace(tmp_parquet, output_parquet_path)
    return _compute_parquet_summary_metrics(
        output_parquet_path,
        config.external_oos_lookback_start_utc,
    )


def consolidate_popularity_daily(
    popularity_inputs: Sequence[tuple[str, str, Sequence[Path]]],
    output_parquet_path: Path,
    config: Step1Config,
) -> pl.DataFrame:
    frames: list[pl.LazyFrame] = []
    start_date = config.extraction_start_utc.date()
    end_date = config.extraction_end_utc.date()
    for canonical_repo, partition_role, pop_paths in popularity_inputs:
        canonical_org = canonical_repo.split("/", 1)[0]
        for pop_path in pop_paths:
            if not pop_path.exists() or is_restricted_path(pop_path) or pop_path.stat().st_size == 0:
                continue
            lf = (
                pl.scan_csv(
                    pop_path,
                    schema_overrides={
                        "repo_name": pl.String,
                        "event_type": pl.String,
                        "date": pl.String,
                        "event_count": pl.String,
                    },
                    null_values=[],
                )
                .with_columns(
                    pl.lit(canonical_org).cast(pl.String).alias("org_name"),
                    pl.lit(canonical_repo).cast(pl.String).alias("repo_name"),
                    pl.lit(partition_role).cast(pl.Categorical).alias("partition_role"),
                    pl.col("event_type").str.strip_chars().cast(pl.Categorical),
                    pl.col("date").str.strip_chars().str.to_date("%Y-%m-%d", strict=False),
                    pl.col("event_count").str.strip_chars().cast(pl.Int64, strict=False).fill_null(0),
                )
                .filter(
                    pl.col("date").is_not_null()
                    & (pl.col("date") >= pl.lit(start_date))
                    & (pl.col("date") < pl.lit(end_date))
                    & pl.col("event_type").cast(pl.String).is_in(list(POPULARITY_EVENT_TYPES))
                )
                .select(list(STEP1_POPULARITY_PARQUET_SCHEMA.keys()))
            )
            frames.append(lf)

    if not frames:
        empty_df = pl.DataFrame(schema=STEP1_POPULARITY_PARQUET_SCHEMA)
        output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        empty_df.write_parquet(output_parquet_path, compression="zstd")
        return empty_df

    aggregated = (
        pl.concat(frames)
        .group_by(["org_name", "repo_name", "partition_role", "event_type", "date"])
        .agg(pl.col("event_count").sum().cast(pl.Int64).alias("event_count"))
        .sort(["partition_role", "repo_name", "date", "event_type"])
        .collect()
    )
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_parquet_path.with_suffix(".parquet.tmp")
    aggregated.write_parquet(tmp_path, compression="zstd")
    os.replace(tmp_path, output_parquet_path)

    read_back = pl.scan_parquet(output_parquet_path)
    assert_exact_polars_schema(
        read_back.collect_schema(),
        STEP1_POPULARITY_PARQUET_SCHEMA,
        context=str(output_parquet_path),
    )
    return aggregated


def consolidate_panel_repositories(
    selected_repos_df: pl.DataFrame,
    repo_csv_sources: dict[str, tuple[list[Path], list[Path], str, tuple[str, ...]]],
    alias_to_canonical: dict[str, str],
    config: Step1Config,
    *,
    max_workers: int = 8,
    reuse_existing_parquet: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    popularity_inputs: list[tuple[str, str, Sequence[Path]]] = []
    tasks: list[dict[str, Any]] = []

    for row in selected_repos_df.to_dicts():
        repo_name = str(row["repo_name"])
        partition_role = str(row["partition_role"])
        csv_paths, pop_paths, source_origin, merged_aliases = repo_csv_sources[repo_name]
        safe_slug = repo_name.replace("/", "__")
        out_parquet = config.parquet_output_dir / partition_role / f"{safe_slug}.parquet"
        popularity_inputs.append((repo_name, partition_role, pop_paths))
        tasks.append(
            {
                "row": row,
                "repo_name": repo_name,
                "partition_role": partition_role,
                "csv_paths": csv_paths,
                "out_parquet": out_parquet,
                "source_origin": source_origin,
                "aliases_merged": ";".join(merged_aliases),
            }
        )

    pop_df = consolidate_popularity_daily(
        popularity_inputs,
        config.popularity_parquet_path,
        config,
    )
    pop_totals: dict[tuple[str, str], int] = {}
    if pop_df.height > 0:
        grouped_pop = (
            pop_df.group_by(["repo_name", "event_type"])
            .agg(pl.col("event_count").sum().cast(pl.Int64).alias("total"))
            .to_dicts()
        )
        for item in grouped_pop:
            pop_totals[(str(item["repo_name"]), str(item["event_type"]))] = int(item["total"])

    def _run_one(task: dict[str, Any]) -> dict[str, Any]:
        metrics = consolidate_single_repository_parquet(
            canonical_repo_name=task["repo_name"],
            partition_role=task["partition_role"],
            csv_paths=task["csv_paths"],
            output_parquet_path=task["out_parquet"],
            alias_to_canonical=alias_to_canonical,
            config=config,
            reuse_existing_parquet=reuse_existing_parquet,
        )
        rel_parquet = str(task["out_parquet"].relative_to(config.project_root))
        repo_key = task["repo_name"]
        merged_row = dict(task["row"])
        merged_row.update(
            {
                "aliases_merged": task["aliases_merged"],
                "source_origin": task["source_origin"],
                "parquet_path": rel_parquet,
                "parquet_size_bytes": metrics["parquet_size_bytes"],
                "total_events": metrics["total_events"],
                "unique_contributors": metrics["unique_contributors"],
                "pr_review_events": metrics["pr_review_events"],
                "oos_window_events": metrics["oos_window_events"],
                "watch_events_total": pop_totals.get((repo_key, "WatchEvent"), 0),
                "fork_events_total": pop_totals.get((repo_key, "ForkEvent"), 0),
                "min_created_at": metrics["min_created_at"],
                "max_created_at": metrics["max_created_at"],
            }
        )
        return merged_row

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        manifest_records = list(pool.map(_run_one, tasks))

    manifest_df = (
        pl.DataFrame(manifest_records)
        .select(
            [
                pl.col(col_name).cast(col_dtype)
                for col_name, col_dtype in STEP1_MANIFEST_SCHEMA.items()
            ]
        )
        .sort(["partition_role", "org_final_rank", "org_name", "repo_rank_within_org"])
    )
    return manifest_df, pop_df


def validate_step1_panel_integrity(
    manifest_df: pl.DataFrame,
    config: Step1Config,
) -> dict[str, Any]:
    assert_exact_polars_schema(
        manifest_df.schema,
        STEP1_MANIFEST_SCHEMA,
        context="step1_selection_manifest",
    )
    if manifest_df.is_empty():
        raise AssertionError("Step 1 manifest is empty")

    max_per_org = int(
        manifest_df.group_by("org_name").len()["len"].max() or 0
    )
    if max_per_org > config.max_repos_per_org:
        raise AssertionError(
            f"Per-organisation cap violated: observed {max_per_org} > {config.max_repos_per_org}"
        )

    core_orgs = set(
        manifest_df.filter(pl.col("partition_role").cast(pl.String) == PartitionRole.CORE.value)[
            "org_name"
        ].to_list()
    )
    oos_orgs = set(
        manifest_df.filter(
            pl.col("partition_role").cast(pl.String) == PartitionRole.EXTERNAL_OOS.value
        )["org_name"].to_list()
    )
    if not core_orgs.isdisjoint(oos_orgs):
        raise AssertionError("Core and External OOS organisations are not disjoint")

    non_empty = manifest_df.filter(pl.col("total_events") > 0)
    global_min = non_empty["min_created_at"].min()
    global_max = non_empty["max_created_at"].max()
    if global_min is None or global_min < config.extraction_start_utc:
        raise AssertionError(f"Lower UTC boundary violated: min_created_at={global_min}")
    if global_max is None or global_max >= config.extraction_end_utc:
        raise AssertionError(f"Upper UTC boundary violated: max_created_at={global_max}")

    total_pr_reviews = int(manifest_df["pr_review_events"].sum() or 0)
    if total_pr_reviews <= 0:
        raise AssertionError("PullRequestReviewEvent records missing from extracted panel")

    oos_df = manifest_df.filter(
        pl.col("partition_role").cast(pl.String) == PartitionRole.EXTERNAL_OOS.value
    )
    oos_total_window_events = int(oos_df["oos_window_events"].sum() or 0) if oos_df.height > 0 else 0
    if oos_df.height > 0 and oos_total_window_events <= 0:
        raise AssertionError("External OOS pool has zero events in [2024-12-18, 2025-10-01)")

    return {
        "core_orgs": len(core_orgs),
        "external_oos_orgs": len(oos_orgs),
        "core_repos": int(
            manifest_df.filter(
                pl.col("partition_role").cast(pl.String) == PartitionRole.CORE.value
            ).height
        ),
        "external_oos_repos": int(oos_df.height),
        "max_repos_per_org": max_per_org,
        "total_events": int(manifest_df["total_events"].sum() or 0),
        "pr_review_events": total_pr_reviews,
        "oos_window_events": oos_total_window_events,
        "min_created_at": global_min.isoformat(),
        "max_created_at": global_max.isoformat(),
    }


def write_step1_manifests(
    manifest_df: pl.DataFrame,
    org_rankings_df: pl.DataFrame,
    config: Step1Config,
) -> None:
    config.manifest_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mpq = config.manifest_parquet_path.with_suffix(".parquet.tmp")
    tmp_mcsv = config.manifest_csv_path.with_suffix(".csv.tmp")
    manifest_df.write_parquet(tmp_mpq, compression="zstd")
    os.replace(tmp_mpq, config.manifest_parquet_path)

    csv_ready = manifest_df.with_columns(
        pl.col("partition_role").cast(pl.String),
        pl.col("selection_stage").cast(pl.String),
        pl.col("min_created_at").dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        pl.col("max_created_at").dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    csv_ready.write_csv(tmp_mcsv)
    os.replace(tmp_mcsv, config.manifest_csv_path)

    assert_exact_polars_schema(
        pl.read_parquet(config.manifest_parquet_path).schema,
        STEP1_MANIFEST_SCHEMA,
        context="verify_manifest_parquet",
    )

    tmp_opq = config.org_rankings_parquet_path.with_suffix(".parquet.tmp")
    tmp_ocsv = config.org_rankings_csv_path.with_suffix(".csv.tmp")
    org_rankings_df.write_parquet(tmp_opq, compression="zstd")
    os.replace(tmp_opq, config.org_rankings_parquet_path)
    org_rankings_df.write_csv(tmp_ocsv)
    os.replace(tmp_ocsv, config.org_rankings_csv_path)

    assert_exact_polars_schema(
        pl.read_parquet(config.org_rankings_parquet_path).schema,
        STEP1_ORG_RANKING_SCHEMA,
        context="verify_org_rankings_parquet",
    )
