from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Sequence

import numpy as np
import polars as pl
import shap

from software_team_performance.evaluation.config import EvaluationTestPartition
from software_team_performance.evaluation.metrics import sha256_file
from software_team_performance.evaluation.robustness import (
    attach_region_and_activity_metadata,
    fit_causal_activity_cutpoints,
)
from software_team_performance.evaluation.schemas import (
    ClusterBootstrapSummary,
    InputHashRecord,
)
from software_team_performance.explanation.attribution import (
    build_sample_values_frame,
    compute_background_sensitivity,
    compute_cross_partition_concordance,
    compute_stratified_family_importance,
    summarize_partition_attributions,
)
from software_team_performance.explanation.config import (
    FAMILY_ORDER,
    STEP7_TRACKED_PACKAGE_NAMES,
    WITHIN_MODEL_INTERPRETATION_CAVEAT,
    Step7Config,
)
from software_team_performance.explanation.schemas import (
    AdditivityAuditRecord,
    FamilyImportanceRecord,
    Step7ExplanationManifest,
)
from software_team_performance.explanation.treeshap import (
    TreeShapComputation,
    compute_interventional_treeshap,
    extract_xgboost_heuristic_importances,
    sample_stratified_training_background,
    transform_features_readonly,
)
from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.splitting.quarantine import (
    load_step4_locked_test_sets,
    load_step4_train_cv_bundle,
)
from software_team_performance.training.bundles import load_frozen_bundle
from software_team_performance.training.config import TargetKind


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


def _collect_package_versions(
    names: Sequence[str] = STEP7_TRACKED_PACKAGE_NAMES,
) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = pkg_version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _tracked_input_paths(config: Step7Config) -> dict[str, Path]:
    return {
        f"step5_{config.target_kind.value}_xgboost_bundle": config.bundle_path,
        "step4_core_train_val": config.core_train_val_path,
        "step4_core_internal_test": config.core_internal_test_path,
        "step4_external_oos_test": config.external_oos_test_path,
        "step6_evaluation_manifest": config.step6_evaluation_manifest_path,
    }


def run_step7_pipeline(
    config: Step7Config = Step7Config(),
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    random.seed(config.seed)
    np.random.seed(config.seed)

    tracked_paths = _tracked_input_paths(config)
    for path in tracked_paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing required upstream artifact: {path}")
    if not config.selection_manifest_path.exists():
        raise FileNotFoundError(f"Missing Step 1 selection manifest: {config.selection_manifest_path}")

    pre_hashes = {key: sha256_file(path) for key, path in tracked_paths.items()}

    bundle = load_frozen_bundle(config.bundle_path)
    pred_col_name = "y_pred_tps" if config.target_kind == TargetKind.TPS else "y_pred_native_pr"
    core_train_val_df, _, _ = load_step4_train_cv_bundle(config.project_root)
    locked_tests = load_step4_locked_test_sets(
        config.project_root,
        unlock_for_readonly_eval=True,
    )
    selection_manifest_df = pl.read_parquet(config.selection_manifest_path)

    cutpoints = fit_causal_activity_cutpoints(core_train_val_df)
    test_frames = {
        EvaluationTestPartition.CORE_INTERNAL_TEST: attach_region_and_activity_metadata(
            locked_tests.core_internal_test,
            selection_manifest_df,
            cutpoints,
        ),
        EvaluationTestPartition.EXTERNAL_OOS_TEST: attach_region_and_activity_metadata(
            locked_tests.external_oos_test,
            selection_manifest_df,
            cutpoints,
        ),
    }

    train_trans = transform_features_readonly(bundle, core_train_val_df)
    X_bg, _, background_summary = sample_stratified_training_background(
        core_train_val_df,
        train_trans.X_transformed,
        background_size=config.background_size,
        seed=config.seed,
    )

    xgb_split_weights, xgb_gains = extract_xgboost_heuristic_importances(bundle)

    partition_features: dict[EvaluationTestPartition, np.ndarray] = {}
    partition_preds: dict[EvaluationTestPartition, np.ndarray] = {}
    primary_computations: dict[EvaluationTestPartition, TreeShapComputation] = {}

    additivity_audits: list[AdditivityAuditRecord] = []
    bootstrap_summaries: list[ClusterBootstrapSummary] = []
    family_records: list[FamilyImportanceRecord] = []
    family_frames: list[pl.DataFrame] = []
    feature_frames: list[pl.DataFrame] = []
    sample_frames: list[pl.DataFrame] = []

    for partition in (
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
    ):
        eval_df = test_frames[partition]
        trans = transform_features_readonly(bundle, eval_df)
        partition_features[partition] = trans.X_transformed
        partition_preds[partition] = trans.y_pred

        comp = compute_interventional_treeshap(
            bundle,
            trans.X_transformed,
            trans.y_pred,
            X_bg,
            tolerance=config.effective_additivity_tolerance,
            n_jobs=config.n_jobs,
        )
        primary_computations[partition] = comp

        audit, boot_sum, fam_recs, fam_df, feat_df, fam_arrays = summarize_partition_attributions(
            partition=partition,
            eval_df=eval_df,
            feature_names=bundle.selected_feature_names,
            feature_families=bundle.selected_feature_families,
            shap_values=comp.shap_values,
            phi_0=comp.phi_0,
            y_pred=trans.y_pred,
            xgb_split_weights=xgb_split_weights,
            xgb_gains=xgb_gains,
            bootstrap_reps=config.bootstrap_reps,
            seed=config.seed,
            min_org_clusters=config.min_org_clusters,
            tolerance=config.effective_additivity_tolerance,
        )
        additivity_audits.append(audit)
        bootstrap_summaries.append(boot_sum)
        family_records.extend(fam_recs)
        family_frames.append(fam_df)
        feature_frames.append(feat_df)
        sample_frames.append(
            build_sample_values_frame(
                partition=partition,
                eval_df=eval_df,
                feature_names=bundle.selected_feature_names,
                phi_0=comp.phi_0,
                y_pred=trans.y_pred,
                family_arrays=fam_arrays,
                shap_values=comp.shap_values,
                pred_col_name=pred_col_name,
            )
        )

    sample_values_df = pl.concat(sample_frames, how="vertical")
    family_importance_df = pl.concat(family_frames, how="vertical")
    feature_importance_df = pl.concat(feature_frames, how="vertical")

    feature_counts_by_family: dict[FeatureFamily, int] = {
        family: sum(
            1 for name in bundle.selected_feature_names if bundle.selected_feature_families[name] == family
        )
        for family in FAMILY_ORDER
    }
    stratified_df = compute_stratified_family_importance(
        sample_values_df,
        feature_counts_by_family,
    )
    concordance = compute_cross_partition_concordance(
        family_importance_df,
        feature_importance_df,
    )
    sensitivity_df, sensitivity_records = compute_background_sensitivity(
        bundle=bundle,
        train_df=core_train_val_df,
        X_train_trans=train_trans.X_transformed,
        partition_frames=test_frames,
        partition_features=partition_features,
        partition_preds=partition_preds,
        primary_computations=primary_computations,
        primary_background_size=config.background_size,
        sensitivity_background_sizes=config.sensitivity_background_sizes,
        sensitivity_eval_cap=config.sensitivity_eval_cap,
        seed=config.seed,
        tolerance=config.effective_additivity_tolerance,
        n_jobs=config.n_jobs,
    )

    post_hashes = {key: sha256_file(path) for key, path in tracked_paths.items()}
    hash_records = [
        InputHashRecord(
            artifact_key=key,
            path=str(path),
            sha256_before=pre_hashes[key],
            sha256_after=post_hashes[key],
            unchanged=(pre_hashes[key] == post_hashes[key]),
        )
        for key, path in tracked_paths.items()
    ]
    all_immutable = all(rec.unchanged for rec in hash_records)
    if not all_immutable:
        raise AssertionError("Input immutability violated: upstream SHA-256 hash changed")

    all_additivity_passed = all(rec.passed for rec in additivity_audits)
    if not all_additivity_passed:
        raise AssertionError("One or more TreeSHAP local additivity checks failed")

    manifest = Step7ExplanationManifest(
        seed=config.seed,
        python_version=sys.version.split()[0],
        shap_version=str(shap.__version__),
        package_versions=_collect_package_versions(),
        target_kind=bundle.target_kind,
        learner_kind=bundle.learner_kind,
        n_selected_features=len(bundle.selected_feature_names),
        selected_feature_counts_by_family={
            fam.value: count for fam, count in feature_counts_by_family.items()
        },
        background_summary=background_summary,
        additivity_audits=additivity_audits,
        all_additivity_checks_passed=all_additivity_passed,
        cluster_bootstrap_summaries=bootstrap_summaries,
        family_importance=family_records,
        cross_partition_concordance=concordance,
        background_sensitivity=sensitivity_records,
        activity_cutpoints=cutpoints,
        within_model_interpretation_caveat=WITHIN_MODEL_INTERPRETATION_CAVEAT,
        input_hashes=hash_records,
        all_inputs_immutable=all_immutable,
    )

    if not dry_run:
        _atomic_write_parquet(sample_values_df, config.shap_sample_values_path)
        _atomic_write_parquet(family_importance_df, config.family_importance_path)
        _atomic_write_parquet(feature_importance_df, config.feature_importance_path)
        _atomic_write_parquet(stratified_df, config.stratified_family_importance_path)
        _atomic_write_parquet(sensitivity_df, config.background_sensitivity_path)
        _atomic_write_json(manifest.model_dump(mode="json"), config.explanation_manifest_path)

    return {
        "dry_run": dry_run,
        "target_kind": config.target_kind.value,
        "seed": config.seed,
        "background_size": background_summary.actual_size,
        "bootstrap_reps": config.bootstrap_reps,
        "all_inputs_immutable": all_immutable,
        "all_additivity_checks_passed": all_additivity_passed,
        "sample_values_rows": sample_values_df.height,
        "family_importance_rows": family_importance_df.height,
        "feature_importance_rows": feature_importance_df.height,
        "stratified_rows": stratified_df.height,
        "sensitivity_rows": sensitivity_df.height,
        "identical_family_ranking": concordance.identical_family_ranking,
        "explanation_manifest_path": str(config.explanation_manifest_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stp-step7")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--target-kind", choices=[t.value for t in TargetKind], default=None)
    parser.add_argument("--background-size", type=int, default=None)
    parser.add_argument("--bootstrap-reps", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.project_root is not None:
        overrides["project_root"] = args.project_root
    if args.target_kind is not None:
        overrides["target_kind"] = TargetKind(args.target_kind)
    if args.background_size is not None:
        overrides["background_size"] = args.background_size
    if args.bootstrap_reps is not None:
        overrides["bootstrap_reps"] = args.bootstrap_reps
    if args.n_jobs is not None:
        overrides["n_jobs"] = args.n_jobs
    cfg = Step7Config(**overrides)
    summary = run_step7_pipeline(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
