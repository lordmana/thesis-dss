"""CLI entrypoint for running the target pipeline."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import polars as pl

from software_team_performance.target_pipeline.calendar import build_week_spine
from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    REPO_ALIAS_SCHEMA,
    WEEK_COVERAGE_SCHEMA,
)
from software_team_performance.target_pipeline.pipeline import run_pipeline


def parse_audit_csv(
    audit_csv_path: str | Path,
) -> tuple[pl.DataFrame | None, list[str]]:
    """Parse confirmed repository aliases and excluded repositories from audit CSV.

    Adheres to Section 8:
    - Extracts confirmed_aliases_count > 0 mappings to build df_repo_alias.
    - Extracts status != 'ok' (404/deleted repositories) to build excluded_repos.
    """
    path = Path(audit_csv_path)
    if not path.exists():
        return None, []

    df_audit = pl.read_csv(path)

    # 1. Excluded repos: status != 'ok'
    excluded_repos: list[str] = []
    if "status" in df_audit.columns:
        for col_candidate in ("repo_name", "repo", "canonical_name"):
            if col_candidate in df_audit.columns:
                excluded_repos = (
                    df_audit.filter(pl.col("status") != "ok")[col_candidate]
                    .drop_nulls()
                    .to_list()
                )
                break

    # 2. Aliases: support direct (alias_name, canonical_name) or audit_repo_identity.py's confirmed_aliases_detail
    df_repo_alias: pl.DataFrame | None = None
    if "alias_name" in df_audit.columns and "canonical_name" in df_audit.columns:
        alias_df = df_audit
        if "confirmed_aliases_count" in df_audit.columns:
            alias_df = alias_df.filter(pl.col("confirmed_aliases_count") > 0)

        cols = ["alias_name", "canonical_name"]
        if "migrated_at" in alias_df.columns:
            cols.append("migrated_at")
            alias_df = alias_df.select(cols).with_columns(
                pl.col("migrated_at").cast(pl.Date)
            )
        else:
            alias_df = alias_df.select(cols).with_columns(
                pl.lit(None, dtype=pl.Date).alias("migrated_at")
            )

        if alias_df.height > 0:
            df_repo_alias = alias_df.select(list(REPO_ALIAS_SCHEMA.keys()))
    elif (
        "confirmed_aliases_detail" in df_audit.columns
        and "canonical_name" in df_audit.columns
    ):
        alias_rows = df_audit
        if "confirmed_aliases_count" in df_audit.columns:
            alias_rows = alias_rows.filter(pl.col("confirmed_aliases_count") > 0)
        alias_rows = alias_rows.filter(
            pl.col("confirmed_aliases_detail").is_not_null()
            & (pl.col("confirmed_aliases_detail").str.strip_chars() != "")
        )
        if alias_rows.height > 0:
            migrated_expr = (
                pl.col("ch_first_ts")
                .str.slice(0, 10)
                .str.to_date("%Y-%m-%d", strict=False)
                if "ch_first_ts" in alias_rows.columns
                else pl.lit(None, dtype=pl.Date)
            )
            exploded = (
                alias_rows.with_columns(
                    pl.col("confirmed_aliases_detail")
                    .str.split(";")
                    .alias("_aliases"),
                    migrated_expr.alias("migrated_at"),
                )
                .explode("_aliases")
                .with_columns(pl.col("_aliases").str.strip_chars().alias("alias_name"))
                .filter(pl.col("alias_name") != "")
                .select(["alias_name", "canonical_name", "migrated_at"])
            )
            if exploded.height > 0:
                df_repo_alias = exploded.select(list(REPO_ALIAS_SCHEMA.keys()))

    return df_repo_alias, excluded_repos


def build_assumed_coverage(cfg: PipelineConfig = PipelineConfig()) -> pl.DataFrame:
    """Build dense 168-hour weekly coverage for [window_start, window_end]."""
    spine = build_week_spine(cfg)
    return spine.select(
        pl.col("week_start_date"),
        pl.lit(168, dtype=pl.Int16).alias("hours_present"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run target pipeline from raw events to weekly targets."
    )
    parser.add_argument(
        "--events-parquet",
        nargs="+",
        required=True,
        help="One or more paths to raw event parquet files.",
    )
    parser.add_argument(
        "--audit-csv",
        default="data/raw/repo_identity_audit.csv",
        help="Path to repository identity audit CSV.",
    )
    parser.add_argument(
        "--week-coverage",
        default=None,
        help="Path to weekly coverage table (parquet or csv).",
    )
    parser.add_argument(
        "--assume-full-coverage",
        action="store_true",
        help="Assume 168-hour full coverage across all weeks in the window.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed/target_pipeline",
        help="Output directory for generated parquet and diagnostics.",
    )
    parser.add_argument(
        "--window-start",
        default="2022-01-03",
        help="Pipeline start date (must be Monday, YYYY-MM-DD).",
    )
    parser.add_argument(
        "--window-end",
        default="2025-09-22",
        help="Pipeline end date (must be Monday, YYYY-MM-DD).",
    )

    args = parser.parse_args(argv)

    cfg = PipelineConfig(
        window_start=date.fromisoformat(args.window_start),
        window_end=date.fromisoformat(args.window_end),
    )

    # Resolve coverage table
    coverage_assumed = False
    if args.week_coverage:
        cov_path = Path(args.week_coverage)
        if cov_path.suffix.lower() == ".parquet":
            df_week_cov = pl.read_parquet(cov_path)
        else:
            df_week_cov = pl.read_csv(cov_path).with_columns(
                pl.col("week_start_date").cast(pl.Date),
                pl.col("hours_present").cast(pl.Int16),
            )
    elif args.assume_full_coverage:
        df_week_cov = build_assumed_coverage(cfg)
        coverage_assumed = True
    else:
        parser.error(
            "Must provide either --week-coverage <path> or --assume-full-coverage."
        )

    # Audit CSV
    df_repo_alias, excluded_repos = parse_audit_csv(args.audit_csv)

    # Load raw events lazily across all provided paths
    event_paths = [str(Path(p)) for p in args.events_parquet]
    df_raw = pl.scan_parquet(event_paths)

    print(f"Starting target pipeline for {len(event_paths)} input file(s)...")
    repo_targets, global_targets, diagnostics = run_pipeline(
        df_raw=df_raw,
        df_week_coverage=df_week_cov,
        df_repo_alias=df_repo_alias,
        excluded_repos=excluded_repos,
        out_dir=args.out_dir,
        cfg=cfg,
        coverage_assumed=coverage_assumed,
    )

    print("Target pipeline completed successfully!")
    print(f"Repo-week targets: {repo_targets.height} rows -> {args.out_dir}/repo_week_targets.parquet")
    print(f"Global-week targets: {global_targets.height} rows -> {args.out_dir}/global_week_targets.parquet")
    print(f"Diagnostics: 12 sections written -> {args.out_dir}/diagnostics.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
