from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import polars as pl

from software_team_performance.preparation.config import SplitRole
from software_team_performance.splitting.config import EvaluationPartition, Step4Config
from software_team_performance.splitting.cross_validation import CalendarSlidingWindowSplit
from software_team_performance.splitting.schemas import Step4SplitManifest


class LockedTestSets(NamedTuple):
    core_internal_test: pl.DataFrame
    external_oos_test: pl.DataFrame


def _load_manifest(config: Step4Config) -> Step4SplitManifest:
    if not config.split_manifest_path.exists():
        raise FileNotFoundError(f"Missing Step 4 split manifest: {config.split_manifest_path}")
    return Step4SplitManifest.model_validate_json(
        config.split_manifest_path.read_text(encoding="utf-8")
    )


def load_step4_train_cv_bundle(
    project_root: Path | str,
) -> tuple[pl.DataFrame, CalendarSlidingWindowSplit, Step4SplitManifest]:
    cfg = Step4Config(project_root=Path(project_root))
    manifest = _load_manifest(cfg)
    if not cfg.core_train_val_path.exists():
        raise FileNotFoundError(f"Missing Step 4 core_train_val artifact: {cfg.core_train_val_path}")

    core_train_val_df = pl.read_parquet(cfg.core_train_val_path)
    expected_rows = manifest.outer_partitions[EvaluationPartition.CORE_TRAIN_VAL.value].n_rows
    if core_train_val_df.height != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} core_train_val rows, got {core_train_val_df.height}"
        )
    if core_train_val_df["cv_row_idx"].to_list() != list(range(core_train_val_df.height)):
        raise AssertionError("core_train_val cv_row_idx is not contiguous 0..N-1")
    if core_train_val_df["target_end_date"].max() >= manifest.cutoff_date:
        raise AssertionError("Leakage fence violated: core_train_val crosses cutoff_date")
    if core_train_val_df.filter(pl.col("straddles_pre_cutoff")).height > 0:
        raise AssertionError("Leakage fence violated: core_train_val contains straddling rows")
    if set(core_train_val_df["target_split_role"].unique().to_list()) != {SplitRole.CORE_TRAIN_VAL.value}:
        raise AssertionError("Unexpected target_split_role in core_train_val")

    splitter = CalendarSlidingWindowSplit.from_frame(core_train_val_df, manifest.cv_geometry)
    return core_train_val_df, splitter, manifest


def load_step4_locked_test_sets(
    project_root: Path | str,
    *,
    unlock_for_readonly_eval: bool = False,
) -> LockedTestSets:
    if unlock_for_readonly_eval is not True:
        raise PermissionError(
            "Step 4 test partitions are quarantined during Steps 2-5; "
            "pass unlock_for_readonly_eval=True strictly in read-only Step 6 or Step 7 evaluation."
        )

    cfg = Step4Config(project_root=Path(project_root))
    manifest = _load_manifest(cfg)
    if not cfg.core_internal_test_path.exists():
        raise FileNotFoundError(
            f"Missing Step 4 core_internal_test artifact: {cfg.core_internal_test_path}"
        )
    if not cfg.external_oos_test_path.exists():
        raise FileNotFoundError(
            f"Missing Step 4 external_oos_test artifact: {cfg.external_oos_test_path}"
        )

    core_internal_test_df = pl.read_parquet(cfg.core_internal_test_path)
    external_oos_test_df = pl.read_parquet(cfg.external_oos_test_path)

    expected_internal = manifest.outer_partitions[EvaluationPartition.CORE_INTERNAL_TEST.value].n_rows
    expected_oos = manifest.outer_partitions[EvaluationPartition.EXTERNAL_OOS_TEST.value].n_rows
    if core_internal_test_df.height != expected_internal:
        raise AssertionError(
            f"Expected {expected_internal} core_internal_test rows, got {core_internal_test_df.height}"
        )
    if external_oos_test_df.height != expected_oos:
        raise AssertionError(
            f"Expected {expected_oos} external_oos_test rows, got {external_oos_test_df.height}"
        )

    return LockedTestSets(
        core_internal_test=core_internal_test_df,
        external_oos_test=external_oos_test_df,
    )
