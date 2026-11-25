"""CLI script to run the full repo-week feature aggregation pipeline."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
import time

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from scripts.run_target_pipeline import parse_audit_csv
from software_team_performance.feature_pipeline.contracts import (
    select_feature_tier,
)
from software_team_performance.feature_pipeline.pipeline import (
    build_repo_week_features,
)
from software_team_performance.target_pipeline.contracts import (
    GLOBAL_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
)
from software_team_performance.target_pipeline.sensitivity import (
    build_targets_shrinkage,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Repo-Week feature aggregation pipeline strictly aligned 1-to-1 with Target Spine."
    )
    parser.add_argument(
        "--events-parquet",
        nargs="+",
        default=[
            "data/interim/european_events_all_cols.parquet",
            "data/interim/north_america_events_all_cols.parquet",
        ],
        help="One or more paths to raw event parquet files.",
    )
    parser.add_argument(
        "--targets-parquet",
        default="notebooks/data/processed/target_pipeline/repo_week_targets.parquet",
        help="Path to repo_week_targets.parquet.",
    )
    parser.add_argument(
        "--global-targets-parquet",
        default="notebooks/data/processed/target_pipeline/global_week_targets.parquet",
        help="Path to global_week_targets.parquet (for dense shrinkage target calculation).",
    )
    parser.add_argument(
        "--audit-csv",
        default="data/raw/repo_identity_audit.csv",
        help="Path to repository identity audit CSV.",
    )
    parser.add_argument(
        "--out-dir",
        default="notebooks/data/processed/feature_pipeline",
        help="Output directory for generated features and modeling datasets.",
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
    parser.add_argument(
        "--feature-tier",
        choices=["raw_only", "domain", "full", "all_tiers"],
        default="all_tiers",
        help="Feature tier to export ('raw_only' for Step 1 native baseline, 'full' for engineered, 'all_tiers' for both).",
    )
    parser.add_argument(
        "--no-modeling-dataset",
        action="store_true",
        help="Skip generation of combined modeling_dataset.parquet.",
    )

    args = parser.parse_args(argv)

    start_time = time.time()
    events_paths = [Path(p) for p in args.events_parquet]
    targets_path = Path(args.targets_parquet)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("           REPO-WEEK FEATURE AGGREGATION PIPELINE                ")
    print("=================================================================")
    print(f"Events inputs:      {[str(p) for p in events_paths]}")
    print(f"Targets spine:      {targets_path}")
    print(f"Output directory:   {out_dir}")
    print(f"Window:             {args.window_start} to {args.window_end}")
    print(f"Feature tier mode:  {args.feature_tier}")
    print("-----------------------------------------------------------------")

    # 1. Parse audit CSV
    audit_path = Path(args.audit_csv)
    df_repo_alias, excluded_repos = parse_audit_csv(audit_path)
    print(
        f"Audit CSV: {audit_path} (aliases={df_repo_alias.height if df_repo_alias is not None else 0}, excluded={len(excluded_repos)})"
    )

    # 2. Build feature matrix aligned 1-to-1 to Target Spine
    window_start_dt = date.fromisoformat(args.window_start)
    window_end_dt = date.fromisoformat(args.window_end) if args.window_end else None

    compute_tier = "full" if args.feature_tier == "all_tiers" else args.feature_tier

    print(f"\n[Step 1/3] Extracting features (tier={compute_tier}) and aligning onto Target Spine...")
    t_feat_start = time.time()
    df_features = build_repo_week_features(
        raw_events=events_paths,
        df_targets=targets_path,
        df_repo_alias=df_repo_alias,
        excluded_repos=excluded_repos,
        window_start=window_start_dt,
        window_end=window_end_dt,
        feature_tier=compute_tier,
    )
    t_feat_elapsed = time.time() - t_feat_start
    print(
        f"-> Features aggregated and verified in {t_feat_elapsed:.2f} s. Shape: {df_features.shape}"
    )

    # 3. Write feature parquets
    print("\n[Step 2/3] Writing feature matrix outputs...")
    if args.feature_tier in ("raw_only", "all_tiers"):
        df_raw_only = select_feature_tier(df_features, tier="raw_only", include_spine=True)
        raw_out_path = out_dir / "repo_week_features_raw_only.parquet"
        df_raw_only.write_parquet(raw_out_path)
        raw_mb = raw_out_path.stat().st_size / (1024 * 1024)
        print(
            f"-> Wrote Step 1 Raw-Only features: {raw_out_path} ({raw_mb:.2f} MB, shape: {df_raw_only.shape})"
        )

    if args.feature_tier in ("domain", "full", "all_tiers"):
        feat_out_path = out_dir / "repo_week_features.parquet"
        df_features.write_parquet(feat_out_path)
        feat_mb = feat_out_path.stat().st_size / (1024 * 1024)
        print(
            f"-> Wrote Full features:            {feat_out_path} ({feat_mb:.2f} MB, shape: {df_features.shape})"
        )

    # 4. Optional modeling_dataset.parquet
    if not args.no_modeling_dataset:
        print("\n[Step 3/3] Assembling combined modeling datasets...")
        df_targets = pl.read_parquet(targets_path)

        # Target columns to attach (excluding redundant spine columns)
        target_cols = [
            c
            for c in df_targets.columns
            if c
            not in (
                "repo_name",
                "iso_year",
                "iso_week",
                "next_week_start_date",
            )
        ]
        df_targets_sub = df_targets.select(target_cols)

        # Check for global targets to compute dense shrinkage targets
        global_targets_path = Path(args.global_targets_parquet)
        if global_targets_path.exists():
            print("-> Computing dense empirical Bayes shrinkage targets...")
            df_glob_targets = pl.read_parquet(global_targets_path)
            repo_signals = df_targets.select(list(REPO_WEEK_SIGNALS_SCHEMA.keys()))
            glob_signals = df_glob_targets.select(list(GLOBAL_WEEK_SIGNALS_SCHEMA.keys()))
            repo_targets_dense, _ = build_targets_shrinkage(
                repo_signals, glob_signals, activity_gate="none"
            )
            dense_target_cols = [
                pl.col(c).alias(f"{c}_dense")
                for c in repo_targets_dense.columns
                if c.startswith("target_")
            ]
            dense_sub = repo_targets_dense.select(
                ["repo_key", "week_start_date"] + dense_target_cols
            )
            df_targets_sub = df_targets_sub.join(
                dense_sub, on=["repo_key", "week_start_date"], how="left"
            )

        if args.feature_tier in ("raw_only", "all_tiers"):
            df_raw_only = select_feature_tier(df_features, tier="raw_only", include_spine=True)
            df_mod_raw = df_raw_only.join(
                df_targets_sub,
                on=["repo_key", "week_start_date"],
                how="left",
            ).sort(["repo_key", "week_start_date"])
            mod_raw_path = out_dir / "modeling_dataset_raw_only.parquet"
            df_mod_raw.write_parquet(mod_raw_path)
            mod_raw_mb = mod_raw_path.stat().st_size / (1024 * 1024)
            print(
                f"-> Wrote Step 1 Raw-Only modeling dataset: {mod_raw_path} ({mod_raw_mb:.2f} MB, shape: {df_mod_raw.shape})"
            )

        if args.feature_tier in ("domain", "full", "all_tiers"):
            df_modeling = df_features.join(
                df_targets_sub,
                on=["repo_key", "week_start_date"],
                how="left",
            ).sort(["repo_key", "week_start_date"])
            modeling_out_path = out_dir / "modeling_dataset.parquet"
            df_modeling.write_parquet(modeling_out_path)
            mod_mb = modeling_out_path.stat().st_size / (1024 * 1024)
            print(
                f"-> Wrote Full modeling dataset:            {modeling_out_path} ({mod_mb:.2f} MB, shape: {df_modeling.shape})"
            )

    elapsed_total = time.time() - start_time
    print("\n=================================================================")
    print(f"Pipeline successfully completed in {elapsed_total:.2f} s")
    print("=================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
