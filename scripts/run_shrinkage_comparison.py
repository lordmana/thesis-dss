"""Run empirical Bayes shrinkage comparison evaluation on real target pipeline dataset.

Outputs JSON metrics to notebooks/data/processed/target_pipeline/shrinkage_comparison.json
"""

from __future__ import annotations

import json
from pathlib import Path
import polars as pl

from software_team_performance.target_pipeline.contracts import (
    GLOBAL_WEEK_SIGNALS_SCHEMA,
    REPO_WEEK_SIGNALS_SCHEMA,
)
from software_team_performance.target_pipeline.sensitivity import evaluate_shrinkage_comparison


def main() -> None:
    repo_targets_path = Path("notebooks/data/processed/target_pipeline/repo_week_targets.parquet")
    glob_targets_path = Path("notebooks/data/processed/target_pipeline/global_week_targets.parquet")

    if not repo_targets_path.exists() or not glob_targets_path.exists():
        raise FileNotFoundError("Target pipeline parquets not found in notebooks/data/processed/target_pipeline/")

    df_repo_targets = pl.read_parquet(repo_targets_path)
    df_glob_targets = pl.read_parquet(glob_targets_path)

    repo_signals = df_repo_targets.select(list(REPO_WEEK_SIGNALS_SCHEMA.keys()))
    glob_signals = df_glob_targets.select(list(GLOBAL_WEEK_SIGNALS_SCHEMA.keys()))

    results = evaluate_shrinkage_comparison(
        repo_week_signals=repo_signals,
        global_week_signals=glob_signals,
        repo_week_targets_orig=df_repo_targets,
        global_week_targets_orig=df_glob_targets,
    )

    out_json_path = Path("notebooks/data/processed/target_pipeline/shrinkage_comparison.json")
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Successfully generated: {out_json_path}")
    print("Summary:")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
