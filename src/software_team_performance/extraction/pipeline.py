from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from software_team_performance.extraction.clickhouse import (
    ClickHouseHttpClient,
    LocalRepoCacheEntry,
    discover_local_repo_cache,
    fetch_missing_repositories,
    plan_incremental_repo_fetches,
    query_pre_cutoff_org_stats,
    query_pre_cutoff_repo_stats,
)
from software_team_performance.extraction.consolidation import (
    consolidate_panel_repositories,
    validate_step1_panel_integrity,
    write_step1_manifests,
)
from software_team_performance.extraction.geography import build_verified_org_registry
from software_team_performance.extraction.identity import load_repo_identity_audit
from software_team_performance.extraction.schemas import (
    ClickHouseError,
    QUOTA_EXIT_CODE,
    Step1Config,
    is_restricted_path,
)
from software_team_performance.extraction.selection import (
    select_core_and_external_oos_orgs,
    select_repositories_per_org,
)


def load_local_candidate_repositories(config: Step1Config) -> pl.DataFrame:
    records_by_repo: dict[str, dict[str, Any]] = {}
    manifest_dirs = [config.raw_events_dir, config.raw_events_more_dir]

    for base_dir in manifest_dirs:
        if not base_dir.exists() or is_restricted_path(base_dir):
            continue
        for manifest_path in sorted(base_dir.rglob("*_selection_manifest.csv")):
            if is_restricted_path(manifest_path):
                continue
            org_name = manifest_path.name[: -len("_selection_manifest.csv")]
            if is_restricted_path(org_name):
                continue
            df = pl.read_csv(
                manifest_path,
                infer_schema_length=2000,
                schema_overrides={"topics": pl.String, "language": pl.String, "reason": pl.String},
            )
            for row in df.to_dicts():
                full_name = str(row.get("full_name") or "").strip()
                if not full_name or is_restricted_path(full_name):
                    continue
                records_by_repo[full_name] = {
                    "org_name": org_name,
                    "repo_name": full_name,
                    "stars": int(row.get("stars") or 0),
                    "fork": bool(row.get("fork", False)),
                    "archived": bool(row.get("archived", False)),
                    "language": str(row.get("language") or ""),
                }

    regional_cache = config.raw_events_dir / "_cache" / "regional_candidate_repos.json"
    if regional_cache.exists() and not is_restricted_path(regional_cache):
        cached_payload = json.loads(regional_cache.read_text(encoding="utf-8"))
        if isinstance(cached_payload, dict):
            for org_name, items in cached_payload.items():
                if is_restricted_path(org_name) or not isinstance(items, list):
                    continue
                for item in items:
                    full_name = str(item.get("full_name") or "").strip()
                    if not full_name or is_restricted_path(full_name):
                        continue
                    records_by_repo[full_name] = {
                        "org_name": str(org_name),
                        "repo_name": full_name,
                        "stars": int(item.get("stars") or 0),
                        "fork": bool(item.get("fork", False)),
                        "archived": bool(item.get("archived", False)),
                        "language": str(item.get("language") or ""),
                    }

    return pl.DataFrame(list(records_by_repo.values())).sort(["org_name", "repo_name"])


def load_or_fetch_pre_cutoff_stats(
    config: Step1Config,
    org_registry: pl.DataFrame,
    candidate_repos: pl.DataFrame,
    *,
    client: ClickHouseHttpClient | None = None,
    refresh_stats_cache: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    org_cache_path = config.raw_events_dir / "_cache" / "step1_pre_cutoff_org_stats.parquet"
    repo_cache_path = config.stats_cache_parquet_path

    if (
        not refresh_stats_cache
        and org_cache_path.exists()
        and repo_cache_path.exists()
        and not is_restricted_path(org_cache_path)
        and not is_restricted_path(repo_cache_path)
    ):
        cached_orgs = pl.read_parquet(org_cache_path)
        cached_repos = pl.read_parquet(repo_cache_path)
        expected_orgs = set(org_registry["org_name"].to_list())
        if expected_orgs.issubset(set(cached_orgs["org_name"].to_list())):
            return cached_orgs, cached_repos

    active_client = client or ClickHouseHttpClient()
    org_stats = query_pre_cutoff_org_stats(
        active_client,
        org_registry["org_name"].to_list(),
        config.extraction_start_utc,
        config.pre_cutoff_end_utc,
    )
    repo_stats = query_pre_cutoff_repo_stats(
        active_client,
        candidate_repos["repo_name"].to_list(),
        config.extraction_start_utc,
        config.pre_cutoff_end_utc,
        config.extraction_end_utc,
    )

    org_cache_path.parent.mkdir(parents=True, exist_ok=True)
    org_stats.write_parquet(org_cache_path, compression="zstd")
    repo_stats.write_parquet(repo_cache_path, compression="zstd")
    return org_stats, repo_stats


def run_step1_pipeline(
    config: Step1Config | None = None,
    *,
    client: ClickHouseHttpClient | None = None,
    refresh_stats_cache: bool = False,
    reuse_existing_parquet: bool = True,
) -> dict[str, Any]:
    cfg = config or Step1Config()
    identity = load_repo_identity_audit(cfg.audit_csv_path, cfg.extraction_start_utc)
    org_registry = build_verified_org_registry(cfg.project_root)
    candidate_repos = load_local_candidate_repositories(cfg)

    org_stats, repo_stats = load_or_fetch_pre_cutoff_stats(
        cfg,
        org_registry,
        candidate_repos,
        client=client,
        refresh_stats_cache=refresh_stats_cache,
    )

    org_candidates = org_registry.join(org_stats, on="org_name", how="left").with_columns(
        pl.col("pre_cutoff_contributors").fill_null(0).cast(pl.Int64),
        pl.col("pre_cutoff_events").fill_null(0).cast(pl.Int64),
    )

    repo_candidates = candidate_repos.join(repo_stats, on="repo_name", how="left").with_columns(
        pl.col("pre_cutoff_contributors").fill_null(0).cast(pl.Int64),
        pl.col("pre_cutoff_events").fill_null(0).cast(pl.Int64),
        pl.col("full_horizon_events").fill_null(0).cast(pl.Int64),
    )

    sea_sa_orgs = set(
        org_candidates.filter(
            pl.col("subregion").is_in(["Southeast Asia", "South Asia"])
        )["org_name"].to_list()
    )
    sea_sa_qual_repos = repo_candidates.filter(
        pl.col("org_name").is_in(list(sea_sa_orgs))
        & (~pl.col("fork"))
        & (~pl.col("archived"))
        & (~pl.col("repo_name").is_in(list(identity.excluded_repos)))
        & (pl.col("pre_cutoff_events") > 0)
        & (pl.col("pre_cutoff_contributors") >= cfg.min_pre_cutoff_contributors)
    )
    sea_sa_capped_count = int(
        sea_sa_qual_repos.group_by("org_name")
        .len()
        .select(pl.col("len").clip(upper_bound=cfg.max_repos_per_org).sum())
        .item()
        or 0
    )

    org_rankings = select_core_and_external_oos_orgs(
        org_candidates,
        cfg,
        sea_sa_candidate_repo_count=sea_sa_capped_count,
    )
    selected_repos = select_repositories_per_org(
        repo_candidates,
        org_rankings,
        cfg,
        excluded_repos=identity.excluded_repos,
    )

    local_cache = discover_local_repo_cache(
        [cfg.raw_events_dir, cfg.raw_events_more_dir, cfg.incremental_raw_dir]
    )

    selected_repo_names = selected_repos["repo_name"].to_list()
    in_window_aliases_by_canonical: dict[str, list[str]] = {}
    for alias_name, canonical_name in identity.in_window_alias_pairs:
        if canonical_name in set(selected_repo_names):
            in_window_aliases_by_canonical.setdefault(canonical_name, []).append(alias_name)

    all_required_downloads: list[str] = list(selected_repo_names)
    for aliases in in_window_aliases_by_canonical.values():
        all_required_downloads.extend(aliases)

    missing_downloads = plan_incremental_repo_fetches(all_required_downloads, local_cache)
    expected_events_map = {
        str(row["repo_name"]): int(row["full_horizon_events"])
        for row in repo_candidates.select(["repo_name", "full_horizon_events"]).to_dicts()
    }

    reused_local_count = len(selected_repo_names) - sum(
        1 for repo in selected_repo_names if repo in set(missing_downloads)
    )

    if missing_downloads:
        active_client = client or ClickHouseHttpClient()
        newly_fetched = fetch_missing_repositories(
            active_client,
            missing_downloads,
            expected_events_map,
            cfg.extraction_start_utc,
            cfg.extraction_end_utc,
            cfg.incremental_raw_dir,
        )
        local_cache.update(newly_fetched)

    missing_set = set(missing_downloads)
    repo_csv_sources: dict[str, tuple[list[Path], list[Path], str, tuple[str, ...]]] = {}
    for canonical_repo in selected_repo_names:
        primary_entry: LocalRepoCacheEntry = local_cache[canonical_repo]
        csv_list = [primary_entry.events_csv_path]
        pop_list = [primary_entry.popularity_csv_path] if primary_entry.popularity_csv_path else []
        aliases_used: list[str] = []

        for alias_repo in in_window_aliases_by_canonical.get(canonical_repo, []):
            alias_entry = local_cache.get(alias_repo)
            if alias_entry is not None and alias_entry.events_csv_path.exists():
                csv_list.append(alias_entry.events_csv_path)
                if alias_entry.popularity_csv_path:
                    pop_list.append(alias_entry.popularity_csv_path)
                aliases_used.append(alias_repo)

        for pre_alias in identity.canonical_to_aliases.get(canonical_repo, ()):
            if pre_alias not in aliases_used:
                aliases_used.append(pre_alias)

        if canonical_repo in missing_set:
            origin = "clickhouse_incremental"
        elif any(a in missing_set for a in in_window_aliases_by_canonical.get(canonical_repo, [])):
            origin = "local_cache+alias_backfill"
        elif in_window_aliases_by_canonical.get(canonical_repo):
            origin = "local_cache+alias_cached"
        else:
            origin = "local_cache"

        repo_csv_sources[canonical_repo] = (
            csv_list,
            pop_list,
            origin,
            tuple(aliases_used),
        )

    manifest_df, _ = consolidate_panel_repositories(
        selected_repos,
        repo_csv_sources,
        identity.alias_to_canonical,
        cfg,
        reuse_existing_parquet=reuse_existing_parquet,
    )
    integrity_summary = validate_step1_panel_integrity(manifest_df, cfg)
    write_step1_manifests(manifest_df, org_rankings, cfg)

    integrity_summary.update(
        {
            "reused_local_repos": reused_local_count,
            "incremental_fetched_items": len(missing_downloads),
            "manifest_parquet": str(cfg.manifest_parquet_path),
            "manifest_csv": str(cfg.manifest_csv_path),
        }
    )
    return integrity_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stp-step1")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--refresh-stats-cache", action="store_true")
    parser.add_argument("--rebuild-parquet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = Step1Config(project_root=args.project_root) if args.project_root else Step1Config()
    try:
        summary = run_step1_pipeline(
            cfg,
            refresh_stats_cache=args.refresh_stats_cache,
            reuse_existing_parquet=not args.rebuild_parquet,
        )
    except ClickHouseError as err:
        if err.quota_exceeded:
            now_utc = datetime.now(UTC)
            wait_sec = (
                max(60, int((err.retry_after_ts - now_utc).total_seconds()) + 15)
                if err.retry_after_ts is not None
                else 3660
            )
            reset_str = err.retry_after_ts.isoformat() if err.retry_after_ts else "unknown"
            print(
                f"[QUOTA_EXCEEDED] wait_seconds={wait_sec} reset_at={reset_str}",
                file=sys.stderr,
            )
            return QUOTA_EXIT_CODE
        print(f"ClickHouse failure: {err}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0
