from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from software_team_performance.features_targets.schemas import Step3FeatureManifest
from software_team_performance.splitting.config import EvaluationPartition, Step4Config
from software_team_performance.splitting.cross_validation import (
    CalendarSlidingWindowSplit,
    build_cv_fold_assignments_and_summaries,
)
from software_team_performance.splitting.partitioning import (
    assign_deterministic_sample_ids,
    split_outer_partitions,
    summarize_outer_partitions,
    validate_step3_modeling_panel,
    verify_external_oos_overlap_audit,
)
from software_team_performance.splitting.schemas import Step4SplitManifest


@dataclass(frozen=True, slots=True)
class Step4Artifacts:
    core_train_val: pl.DataFrame
    core_internal_test: pl.DataFrame
    external_oos_test: pl.DataFrame
    purged_cutoff_boundary: pl.DataFrame
    cv_fold_assignments: pl.DataFrame
    splitter: CalendarSlidingWindowSplit
    manifest: Step4SplitManifest


def _atomic_write_parquet(frame: pl.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".parquet.tmp")
    frame.write_parquet(tmp_path, compression="zstd")
    os.replace(tmp_path, output_path)


def _atomic_write_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp_path, output_path)


def build_step4_splits_in_memory(
    modeling_panel: pl.DataFrame,
    step3_manifest: Step3FeatureManifest,
    overlap_audit_payload: dict[str, Any],
    *,
    config: Step4Config = Step4Config(),
) -> Step4Artifacts:
    validate_step3_modeling_panel(modeling_panel, step3_manifest)
    indexed_panel = assign_deterministic_sample_ids(modeling_panel)
    partitions = split_outer_partitions(
        indexed_panel,
        cutoff_date=config.cutoff_date,
        extraction_end_date=config.extraction_end_date,
    )
    overlap_verification = verify_external_oos_overlap_audit(partitions, overlap_audit_payload)
    outer_summaries = summarize_outer_partitions(partitions, indexed_panel.height)

    splitter = CalendarSlidingWindowSplit.from_frame(
        partitions.core_train_val,
        config.geometry,
    )
    cv_assignments, cv_folds = build_cv_fold_assignments_and_summaries(
        partitions.core_train_val,
        splitter,
        sanity_check_fold_ids=config.sanity_check_fold_ids,
    )

    manifest = Step4SplitManifest(
        seed=config.seed,
        cutoff_date=config.cutoff_date,
        extraction_start_date=config.extraction_start_date,
        extraction_end_date=config.extraction_end_date,
        total_input_rows=indexed_panel.height,
        retained_feature_count=len(step3_manifest.retained_features),
        retained_features=list(step3_manifest.retained_features),
        sanity_check_fold_ids=list(config.sanity_check_fold_ids),
        outer_partitions=outer_summaries,
        cv_geometry=config.geometry,
        cv_folds=cv_folds,
        overlap_verification=overlap_verification,
    )

    return Step4Artifacts(
        core_train_val=partitions.core_train_val,
        core_internal_test=partitions.core_internal_test,
        external_oos_test=partitions.external_oos_test,
        purged_cutoff_boundary=partitions.purged_cutoff_boundary,
        cv_fold_assignments=cv_assignments,
        splitter=splitter,
        manifest=manifest,
    )


def run_step4_pipeline(
    config: Step4Config = Step4Config(),
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not config.step3_modeling_panel_path.exists():
        raise FileNotFoundError(f"Missing Step 3 modeling panel: {config.step3_modeling_panel_path}")
    if not config.step3_feature_manifest_path.exists():
        raise FileNotFoundError(
            f"Missing Step 3 feature manifest: {config.step3_feature_manifest_path}"
        )
    if not config.step2_overlap_audit_path.exists():
        raise FileNotFoundError(f"Missing Step 2 overlap audit: {config.step2_overlap_audit_path}")

    modeling_panel = pl.read_parquet(config.step3_modeling_panel_path)
    step3_manifest = Step3FeatureManifest.model_validate_json(
        config.step3_feature_manifest_path.read_text(encoding="utf-8")
    )
    overlap_payload = json.loads(config.step2_overlap_audit_path.read_text(encoding="utf-8"))

    artifacts = build_step4_splits_in_memory(
        modeling_panel,
        step3_manifest,
        overlap_payload,
        config=config,
    )

    if not dry_run:
        _atomic_write_parquet(artifacts.core_train_val, config.core_train_val_path)
        _atomic_write_parquet(artifacts.core_internal_test, config.core_internal_test_path)
        _atomic_write_parquet(artifacts.external_oos_test, config.external_oos_test_path)
        _atomic_write_parquet(artifacts.purged_cutoff_boundary, config.purged_cutoff_boundary_path)
        _atomic_write_parquet(artifacts.cv_fold_assignments, config.cv_fold_assignments_path)
        _atomic_write_json(artifacts.manifest.model_dump(mode="json"), config.split_manifest_path)

    return {
        "dry_run": dry_run,
        "seed": artifacts.manifest.seed,
        "total_input_rows": artifacts.manifest.total_input_rows,
        "outer_row_counts": {
            key: rec.n_rows for key, rec in artifacts.manifest.outer_partitions.items()
        },
        "n_cv_splits": artifacts.manifest.cv_geometry.n_splits,
        "sanity_check_fold_ids": artifacts.manifest.sanity_check_fold_ids,
        "verified_zero_overlap": artifacts.manifest.overlap_verification.verified_zero_overlap,
        "core_train_val_path": str(config.core_train_val_path),
        "core_internal_test_path": str(config.core_internal_test_path),
        "external_oos_test_path": str(config.external_oos_test_path),
        "purged_cutoff_boundary_path": str(config.purged_cutoff_boundary_path),
        "cv_fold_assignments_path": str(config.cv_fold_assignments_path),
        "split_manifest_path": str(config.split_manifest_path),
        "core_train_val_rows": artifacts.manifest.outer_partitions[
            EvaluationPartition.CORE_TRAIN_VAL.value
        ].n_rows,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stp-step4")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.project_root is not None:
        overrides["project_root"] = args.project_root
    cfg = Step4Config(**overrides)
    summary = run_step4_pipeline(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
