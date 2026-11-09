"""Verified parquet and JSON disk writing with read-back assertions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from software_team_performance.target_pipeline.contracts import (
    DIAGNOSTICS_TOP_KEYS,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    PipelineAssertionError,
    assert_exact_schema,
)


def write_outputs(
    repo_week_targets: pl.DataFrame,
    global_week_targets: pl.DataFrame,
    diagnostics: dict[str, Any],
    out_dir: str | Path,
) -> dict[str, Path]:
    """Write pipeline targets and diagnostics to disk, verifying round-trip integrity.

    Adheres to REQ-IO-01:
    - Writes out_dir / 'repo_week_targets.parquet'
    - Writes out_dir / 'global_week_targets.parquet'
    - Writes out_dir / 'diagnostics.json'
    - Reads back both parquet files and asserts schema and exact row counts.
    - Reads back diagnostics.json and asserts presence of all 12 DIAGNOSTICS_TOP_KEYS.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    repo_path = target_dir / "repo_week_targets.parquet"
    global_path = target_dir / "global_week_targets.parquet"
    diag_path = target_dir / "diagnostics.json"

    # Write outputs
    repo_week_targets.write_parquet(repo_path)
    global_week_targets.write_parquet(global_path)

    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2, ensure_ascii=False)

    # 1. Read back repo_week_targets and verify
    read_repo = pl.read_parquet(repo_path)
    assert_exact_schema(
        read_repo,
        REPO_WEEK_TARGETS_SCHEMA,
        context="write_outputs.verify_repo_week_targets",
    )
    if read_repo.height != repo_week_targets.height:
        raise PipelineAssertionError(
            f"Row count mismatch in repo_week_targets.parquet: wrote {repo_week_targets.height}, read {read_repo.height}"
        )

    # 2. Read back global_week_targets and verify
    read_global = pl.read_parquet(global_path)
    assert_exact_schema(
        read_global,
        GLOBAL_WEEK_TARGETS_SCHEMA,
        context="write_outputs.verify_global_week_targets",
    )
    if read_global.height != global_week_targets.height:
        raise PipelineAssertionError(
            f"Row count mismatch in global_week_targets.parquet: wrote {global_week_targets.height}, read {read_global.height}"
        )

    # 3. Read back diagnostics.json and verify all 12 top keys
    with open(diag_path, "r", encoding="utf-8") as f:
        read_diag = json.load(f)

    for k in DIAGNOSTICS_TOP_KEYS:
        if k not in read_diag:
            raise PipelineAssertionError(
                f"Missing key in written diagnostics.json: '{k}'"
            )

    return {
        "repo_week_targets": repo_path,
        "global_week_targets": global_path,
        "diagnostics": diag_path,
    }
