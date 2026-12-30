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

from software_team_performance.evaluation.bootstrap import run_cluster_bootstrap
from software_team_performance.evaluation.config import (
    FAIRNESS_METRIC_RATIONALE,
    EvaluationTestPartition,
    Step6Config,
)
from software_team_performance.evaluation.metrics import (
    compute_point_metrics,
    consolidate_subrq2_stability,
    run_repo_paired_tests,
    sha256_file,
)
from software_team_performance.evaluation.robustness import (
    attach_region_and_activity_metadata,
    compute_bounded_group_loss_audit,
    extract_worst_case_residuals,
    fit_causal_activity_cutpoints,
    run_stratification_audit,
    run_tps_weight_sensitivity,
)
from software_team_performance.evaluation.schemas import (
    ClusterBootstrapSummary,
    InputHashRecord,
    PairedRepoTestRecord,
    PointMetricsRecord,
    Step6EvaluationManifest,
)
from software_team_performance.features_targets.schemas import Step3FeatureManifest
from software_team_performance.splitting.quarantine import (
    load_step4_locked_test_sets,
    load_step4_train_cv_bundle,
)
from software_team_performance.training.bundles import (
    FrozenModelBundle,
    load_frozen_bundle,
    predict_frozen_bundle,
)
from software_team_performance.training.config import (
    TRACKED_PACKAGE_NAMES,
    LearnerKind,
    TargetKind,
)
from software_team_performance.training.schemas import Step5TrainingManifest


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


def _collect_package_versions(names: Sequence[str] = TRACKED_PACKAGE_NAMES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = pkg_version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _tracked_input_paths(config: Step6Config) -> dict[str, Path]:
    return {
        "step4_core_train_val": config.core_train_val_path,
        "step4_core_internal_test": config.core_internal_test_path,
        "step4_external_oos_test": config.external_oos_test_path,
        "step5_tps_xgboost_bundle": config.step5_bundle_path(TargetKind.TPS, LearnerKind.XGBOOST),
        "step5_tps_elasticnet_bundle": config.step5_bundle_path(
            TargetKind.TPS,
            LearnerKind.ELASTICNET,
        ),
        "step5_pr_xgboost_bundle": config.step5_bundle_path(
            TargetKind.NATIVE_PR,
            LearnerKind.XGBOOST,
        ),
        "step5_pr_elasticnet_bundle": config.step5_bundle_path(
            TargetKind.NATIVE_PR,
            LearnerKind.ELASTICNET,
        ),
    }


def _build_partition_predictions_frame(
    partition: EvaluationTestPartition,
    eval_df: pl.DataFrame,
    bundles: dict[tuple[TargetKind, LearnerKind], FrozenModelBundle],
) -> pl.DataFrame:
    tps_xgb = bundles[(TargetKind.TPS, LearnerKind.XGBOOST)]
    tps_en = bundles[(TargetKind.TPS, LearnerKind.ELASTICNET)]
    pr_xgb = bundles[(TargetKind.NATIVE_PR, LearnerKind.XGBOOST)]
    pr_en = bundles[(TargetKind.NATIVE_PR, LearnerKind.ELASTICNET)]

    tps_y_true, tps_y_xgb, tps_y_naive = predict_frozen_bundle(tps_xgb, eval_df)
    tps_y_true_en, tps_y_en, tps_y_naive_en = predict_frozen_bundle(tps_en, eval_df)
    if not np.allclose(tps_y_true, tps_y_true_en, atol=1e-12):
        raise AssertionError("TPS y_true mismatch between frozen XGBoost and ElasticNet bundles")
    if not np.allclose(tps_y_naive, tps_y_naive_en, atol=1e-12):
        raise AssertionError("TPS y_naive mismatch between frozen XGBoost and ElasticNet bundles")

    pr_y_true, pr_y_xgb, pr_y_naive = predict_frozen_bundle(pr_xgb, eval_df)
    pr_y_true_en, pr_y_en, pr_y_naive_en = predict_frozen_bundle(pr_en, eval_df)
    if not np.allclose(pr_y_true, pr_y_true_en, atol=1e-12):
        raise AssertionError("Native PR y_true mismatch between frozen XGBoost and ElasticNet bundles")
    if not np.allclose(pr_y_naive, pr_y_naive_en, atol=1e-12):
        raise AssertionError("Native PR y_naive mismatch between frozen XGBoost and ElasticNet bundles")

    return eval_df.select(
        [
            pl.lit(partition.value).alias("partition"),
            "sample_id",
            "org_name",
            "repo_name",
            "origin_start_date",
            "origin_date",
            "target_start_date",
            "target_end_date",
            "continent",
            "subregion",
            "country",
            "past_14d_activity",
            "past_activity_tier_binary",
            "past_activity_tier_tertile",
        ]
    ).with_columns(
        pl.Series("tps_y_true", tps_y_true, dtype=pl.Float64),
        pl.Series("tps_y_pred_naive", tps_y_naive, dtype=pl.Float64),
        pl.Series("tps_y_pred_elasticnet", tps_y_en, dtype=pl.Float64),
        pl.Series("tps_y_pred_xgboost", tps_y_xgb, dtype=pl.Float64),
        pl.Series("native_pr_y_true", pr_y_true, dtype=pl.Float64),
        pl.Series("native_pr_y_pred_naive", pr_y_naive, dtype=pl.Float64),
        pl.Series("native_pr_y_pred_elasticnet", pr_y_en, dtype=pl.Float64),
        pl.Series("native_pr_y_pred_xgboost", pr_y_xgb, dtype=pl.Float64),
    )


def run_step6_pipeline(
    config: Step6Config = Step6Config(),
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    random.seed(config.seed)
    np.random.seed(config.seed)

    tracked_paths = _tracked_input_paths(config)
    for path in tracked_paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing required Step 4/5 input artifact: {path}")
    for path in (
        config.selection_manifest_path,
        config.step3_feature_manifest_path,
        config.step5_training_manifest_path,
        config.step5_cv_fold_metrics_path,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing required metadata artifact: {path}")

    pre_hashes = {key: sha256_file(path) for key, path in tracked_paths.items()}

    locked_tests = load_step4_locked_test_sets(
        config.project_root,
        unlock_for_readonly_eval=True,
    )
    core_train_val_df, _, split_manifest = load_step4_train_cv_bundle(config.project_root)
    step3_manifest = Step3FeatureManifest.model_validate_json(
        config.step3_feature_manifest_path.read_text(encoding="utf-8")
    )
    step5_manifest = Step5TrainingManifest.model_validate_json(
        config.step5_training_manifest_path.read_text(encoding="utf-8")
    )
    cv_fold_metrics_df = pl.read_parquet(config.step5_cv_fold_metrics_path)
    selection_manifest_df = pl.read_parquet(config.selection_manifest_path)

    if list(step3_manifest.retained_features) != list(split_manifest.retained_features):
        raise AssertionError("Step 3 and Step 4 retained_features mismatch")

    bundles: dict[tuple[TargetKind, LearnerKind], FrozenModelBundle] = {
        (TargetKind.TPS, LearnerKind.XGBOOST): load_frozen_bundle(
            config.step5_bundle_path(TargetKind.TPS, LearnerKind.XGBOOST)
        ),
        (TargetKind.TPS, LearnerKind.ELASTICNET): load_frozen_bundle(
            config.step5_bundle_path(TargetKind.TPS, LearnerKind.ELASTICNET)
        ),
        (TargetKind.NATIVE_PR, LearnerKind.XGBOOST): load_frozen_bundle(
            config.step5_bundle_path(TargetKind.NATIVE_PR, LearnerKind.XGBOOST)
        ),
        (TargetKind.NATIVE_PR, LearnerKind.ELASTICNET): load_frozen_bundle(
            config.step5_bundle_path(TargetKind.NATIVE_PR, LearnerKind.ELASTICNET)
        ),
    }

    train_naive_mae_map = {
        TargetKind.TPS: float(bundles[(TargetKind.TPS, LearnerKind.XGBOOST)].train_naive_mae),
        TargetKind.NATIVE_PR: float(
            bundles[(TargetKind.NATIVE_PR, LearnerKind.XGBOOST)].train_naive_mae
        ),
    }

    cutpoints = fit_causal_activity_cutpoints(core_train_val_df)
    test_frames_raw = {
        EvaluationTestPartition.CORE_INTERNAL_TEST: locked_tests.core_internal_test,
        EvaluationTestPartition.EXTERNAL_OOS_TEST: locked_tests.external_oos_test,
    }
    test_frames_enriched = {
        partition: attach_region_and_activity_metadata(frame, selection_manifest_df, cutpoints)
        for partition, frame in test_frames_raw.items()
    }

    zero_overlap_repos: set[str] = set()
    if config.overlap_audit_path.exists():
        overlap_payload = json.loads(config.overlap_audit_path.read_text(encoding="utf-8"))
        for item in overlap_payload.get("by_repo", []):
            if bool(item.get("kept_in_oos_panel", False)) and (
                bool(item.get("is_zero_overlap_oos", False))
                or int(item.get("pre_shared_contributors", -1)) == 0
            ):
                zero_overlap_repos.add(str(item["repo_name"]))

    prediction_frames = [
        _build_partition_predictions_frame(partition, eval_df, bundles)
        for partition, eval_df in test_frames_enriched.items()
    ]
    predictions_df = pl.concat(prediction_frames, how="vertical").with_columns(
        pl.when(pl.col("partition") != EvaluationTestPartition.EXTERNAL_OOS_TEST.value)
        .then(pl.lit("Core"))
        .when(pl.col("repo_name").is_in(sorted(zero_overlap_repos)))
        .then(pl.lit("Zero-Overlap (C_OOS=0)"))
        .otherwise(pl.lit("Low-Overlap (<5% events)"))
        .alias("oos_overlap_tier")
    )

    bootstrap_summaries: list[ClusterBootstrapSummary] = []
    bootstrap_frames: list[pl.DataFrame] = []
    paired_test_frames: list[pl.DataFrame] = []
    paired_test_records: list[PairedRepoTestRecord] = []

    for partition in (
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
    ):
        boot_sum, boot_df = run_cluster_bootstrap(
            predictions_df,
            partition,
            train_naive_mae_map,
            bootstrap_reps=config.bootstrap_reps,
            seed=config.seed,
            min_org_clusters=config.min_org_clusters,
        )
        bootstrap_summaries.append(boot_sum)
        bootstrap_frames.append(boot_df)

        paired_df, paired_recs = run_repo_paired_tests(
            predictions_df,
            partition,
            train_naive_mae_map,
            alpha=config.alpha,
        )
        paired_test_frames.append(paired_df)
        paired_test_records.extend(paired_recs)

    point_and_bootstrap_df = pl.concat(bootstrap_frames, how="vertical")
    signed_bias_ci_lookup: dict[tuple[str, str, str], tuple[float, float]] = {}
    for row in (
        point_and_bootstrap_df.filter(
            (pl.col("record_kind") == "model_metric") & (pl.col("metric") == "signed_bias")
        ).to_dicts()
    ):
        signed_bias_ci_lookup[
            (str(row["partition"]), str(row["target_scope"]), str(row["learner_or_pair"]))
        ] = (float(row["ci95_low"]), float(row["ci95_high"]))

    point_metrics: list[PointMetricsRecord] = []
    for partition in (
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
    ):
        part_df = predictions_df.filter(pl.col("partition") == partition.value)
        n_rows = part_df.height
        n_orgs = int(part_df["org_name"].n_unique())
        n_repos = int(part_df.select(["org_name", "repo_name"]).unique().height)
        for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
            t_key = target_kind.value
            y_true = part_df[f"{t_key}_y_true"].to_numpy()
            y_naive = part_df[f"{t_key}_y_pred_naive"].to_numpy()
            scale = train_naive_mae_map[target_kind]
            for learner_kind in (
                LearnerKind.NAIVE,
                LearnerKind.ELASTICNET,
                LearnerKind.XGBOOST,
            ):
                y_pred = part_df[f"{t_key}_y_pred_{learner_kind.value}"].to_numpy()
                metrics = compute_point_metrics(y_true, y_pred, y_naive, scale)
                ci_low, ci_high = signed_bias_ci_lookup[
                    (partition.value, t_key, learner_kind.value)
                ]
                point_metrics.append(
                    PointMetricsRecord(
                        partition=partition,
                        target_kind=target_kind,
                        learner_kind=learner_kind,
                        n_rows=n_rows,
                        n_orgs=n_orgs,
                        n_repos=n_repos,
                        mae=metrics["mae"],
                        rmse=metrics["rmse"],
                        mase=metrics["mase"],
                        skill_mae=metrics["skill_mae"],
                        skill_rmse=metrics["skill_rmse"],
                        spearman_rho=metrics["spearman_rho"],
                        spearman_p_value=metrics["spearman_p_value"],
                        signed_bias=metrics["signed_bias"],
                        median_signed_error=metrics["median_signed_error"],
                        overprediction_rate=metrics["overprediction_rate"],
                        abs_error_p95=metrics["abs_error_p95"],
                        abs_error_p99=metrics["abs_error_p99"],
                        signed_bias_ci95_low=ci_low,
                        signed_bias_ci95_high=ci_high,
                        train_naive_mae=metrics["train_naive_mae"],
                        test_naive_mae=metrics["test_naive_mae"],
                        test_naive_rmse=metrics["test_naive_rmse"],
                    )
                )

    sub_rq2_records = consolidate_subrq2_stability(cv_fold_metrics_df, point_metrics)
    repo_paired_tests_df = pl.concat(paired_test_frames, how="vertical")
    stratification_df = run_stratification_audit(predictions_df, train_naive_mae_map)
    worst_case_residuals_df, residual_tail_summaries = extract_worst_case_residuals(
        predictions_df,
        train_naive_mae_map,
        top_k=config.worst_case_top_k,
    )
    fairness_bgl_df, bgl_records = compute_bounded_group_loss_audit(
        stratification_df,
        min_stratum_rows=config.min_stratum_rows,
    )

    weight_sensitivity_df, weight_sensitivity_summary = run_tps_weight_sensitivity(
        core_train_val_df,
        test_frames_raw,
        bundles[(TargetKind.TPS, LearnerKind.XGBOOST)],
        bundles[(TargetKind.TPS, LearnerKind.ELASTICNET)],
        list(step3_manifest.retained_features),
        dict(step3_manifest.feature_family_map),
        collinearity_threshold=step5_manifest.collinearity_threshold,
        seed=config.seed,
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
        raise AssertionError("Input immutability violated: Step 4/5 SHA-256 hash changed")

    manifest = Step6EvaluationManifest(
        seed=config.seed,
        alpha=config.alpha,
        bootstrap_reps=config.bootstrap_reps,
        min_org_clusters=config.min_org_clusters,
        python_version=sys.version.split()[0],
        package_versions=_collect_package_versions(),
        input_hashes=hash_records,
        all_inputs_immutable=all_immutable,
        cluster_bootstrap_summaries=bootstrap_summaries,
        point_metrics=point_metrics,
        sub_rq2_stability=sub_rq2_records,
        paired_repo_tests=paired_test_records,
        activity_cutpoints=cutpoints,
        weight_sensitivity_summary=weight_sensitivity_summary,
        residual_tail_summaries=residual_tail_summaries,
        bounded_group_loss_audit=bgl_records,
        fairness_metric_rationale=FAIRNESS_METRIC_RATIONALE,
    )

    if not dry_run:
        _atomic_write_parquet(predictions_df, config.test_predictions_path)
        _atomic_write_parquet(point_and_bootstrap_df, config.point_and_bootstrap_metrics_path)
        _atomic_write_parquet(repo_paired_tests_df, config.repo_paired_tests_path)
        _atomic_write_parquet(stratification_df, config.stratification_audit_path)
        _atomic_write_parquet(weight_sensitivity_df, config.weight_sensitivity_path)
        _atomic_write_parquet(worst_case_residuals_df, config.worst_case_residuals_path)
        _atomic_write_parquet(fairness_bgl_df, config.fairness_bgl_report_path)
        _atomic_write_json(manifest.model_dump(mode="json"), config.evaluation_manifest_path)

    return {
        "dry_run": dry_run,
        "seed": config.seed,
        "bootstrap_reps": config.bootstrap_reps,
        "all_inputs_immutable": all_immutable,
        "predictions_rows": predictions_df.height,
        "bootstrap_rows": point_and_bootstrap_df.height,
        "paired_tests_rows": repo_paired_tests_df.height,
        "stratification_rows": stratification_df.height,
        "weight_sensitivity_rows": weight_sensitivity_df.height,
        "worst_case_residuals_rows": worst_case_residuals_df.height,
        "fairness_bgl_rows": fairness_bgl_df.height,
        "cluster_units": {
            s.partition.value: {
                "cluster_unit": s.cluster_unit.value,
                "fallback_triggered": s.fallback_triggered,
                "n_clusters": s.n_clusters,
            }
            for s in bootstrap_summaries
        },
        "evaluation_manifest_path": str(config.evaluation_manifest_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stp-step6")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--bootstrap-reps", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.project_root is not None:
        overrides["project_root"] = args.project_root
    if args.bootstrap_reps is not None:
        overrides["bootstrap_reps"] = args.bootstrap_reps
    if args.n_jobs is not None:
        overrides["n_jobs"] = args.n_jobs
    cfg = Step6Config(**overrides)
    summary = run_step6_pipeline(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
