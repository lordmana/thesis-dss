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

from software_team_performance.features_targets.schemas import Step3FeatureManifest
from software_team_performance.splitting.quarantine import load_step4_train_cv_bundle
from software_team_performance.training.bundles import (
    FrozenModelBundle,
    fit_frozen_model_bundle,
    save_frozen_bundle,
)
from software_team_performance.training.config import (
    ELASTICNET_ALPHA_GRID,
    ELASTICNET_L1_RATIO_GRID,
    TRACKED_PACKAGE_NAMES,
    XGBOOST_SEARCH_SPACE_SPEC,
    LearnerKind,
    Step5Config,
    TargetKind,
)
from software_team_performance.training.preprocessing import count_features_by_family
from software_team_performance.training.schemas import (
    FinalBundleSummary,
    Step5TrainingManifest,
)
from software_team_performance.training.tuning import (
    evaluate_winning_cv_models,
    prepare_cv_folds,
    run_sanity_check_phase,
    tune_elasticnet_grid,
    tune_xgboost_optuna,
)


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


def _build_tuning_trials_frame(records: Sequence[dict[str, Any]]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "target_kind": pl.String,
        "learner_kind": pl.String,
        "trial_number": pl.Int64,
        "alpha": pl.Float64,
        "l1_ratio": pl.Float64,
        "n_estimators": pl.Int64,
        "max_depth": pl.Int64,
        "learning_rate": pl.Float64,
        "subsample": pl.Float64,
        "colsample_bytree": pl.Float64,
        "min_child_weight": pl.Float64,
        "reg_alpha": pl.Float64,
        "reg_lambda": pl.Float64,
        "mean_val_mae": pl.Float64,
        "std_val_mae": pl.Float64,
        "iqr_val_mae": pl.Float64,
        "mean_val_mase": pl.Float64,
        "fold_val_maes": pl.List(pl.Float64),
        "is_best": pl.Boolean,
    }
    return pl.DataFrame(list(records), schema=schema).sort(
        ["target_kind", "learner_kind", "trial_number"]
    )


def run_step5_pipeline(
    config: Step5Config = Step5Config(),
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    random.seed(config.seed)
    np.random.seed(config.seed)

    if not config.step3_feature_manifest_path.exists():
        raise FileNotFoundError(
            f"Missing Step 3 feature manifest: {config.step3_feature_manifest_path}"
        )

    step3_manifest = Step3FeatureManifest.model_validate_json(
        config.step3_feature_manifest_path.read_text(encoding="utf-8")
    )
    core_train_val_df, splitter, split_manifest = load_step4_train_cv_bundle(config.project_root)

    if list(step3_manifest.retained_features) != list(split_manifest.retained_features):
        raise AssertionError("Step 3 and Step 4 retained_features do not match")

    sanity_report = run_sanity_check_phase(
        core_train_val_df,
        splitter,
        split_manifest,
        step3_manifest,
        config=config,
    )

    feature_names = list(step3_manifest.retained_features)
    family_map = dict(step3_manifest.feature_family_map)

    prepared_folds = prepare_cv_folds(
        core_train_val_df,
        splitter,
        feature_names,
        family_map,
        collinearity_threshold=config.collinearity_threshold,
        weights=config.tps_weights,
    )

    winning_params: dict[tuple[TargetKind, LearnerKind], dict[str, Any]] = {}
    all_trial_records: list[dict[str, Any]] = []

    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        en_best, en_records = tune_elasticnet_grid(
            prepared_folds,
            target_kind,
            seed=config.seed,
        )
        winning_params[(target_kind, LearnerKind.ELASTICNET)] = en_best
        all_trial_records.extend(en_records)

        xgb_best, xgb_records = tune_xgboost_optuna(
            prepared_folds,
            target_kind,
            n_trials=config.optuna_trials,
            seed=config.seed,
            n_jobs=config.n_jobs,
        )
        winning_params[(target_kind, LearnerKind.XGBOOST)] = xgb_best
        all_trial_records.extend(xgb_records)

    tuning_trials_df = _build_tuning_trials_frame(all_trial_records)
    cv_fold_metrics_df, cv_oof_predictions_df, cv_summaries = evaluate_winning_cv_models(
        core_train_val_df,
        prepared_folds,
        winning_params,
        seed=config.seed,
        n_jobs=config.n_jobs,
    )

    fitted_bundles: dict[tuple[TargetKind, LearnerKind], FrozenModelBundle] = {}
    final_bundle_summaries: list[FinalBundleSummary] = []

    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for learner_kind in (LearnerKind.XGBOOST, LearnerKind.ELASTICNET):
            hp = winning_params[(target_kind, learner_kind)]
            bundle = fit_frozen_model_bundle(
                core_train_val_df,
                feature_names,
                family_map,
                target_kind,
                learner_kind,
                hp,
                collinearity_threshold=config.collinearity_threshold,
                tps_weights=config.tps_weights,
                seed=config.seed,
                n_jobs=config.n_jobs,
            )
            fitted_bundles[(target_kind, learner_kind)] = bundle
            bundle_path = config.bundle_path(target_kind, learner_kind)
            final_bundle_summaries.append(
                FinalBundleSummary(
                    bundle_key=config.bundle_key(target_kind, learner_kind),
                    bundle_path=str(bundle_path),
                    target_kind=target_kind,
                    learner_kind=learner_kind,
                    winning_hyperparameters=dict(bundle.winning_hyperparameters),
                    input_feature_count=len(bundle.input_feature_names),
                    selected_feature_count=len(bundle.selected_feature_names),
                    selected_features=list(bundle.selected_feature_names),
                    selected_counts_by_family=count_features_by_family(
                        bundle.selected_feature_names,
                        family_map,
                    ),
                    train_naive_mae=bundle.train_naive_mae,
                    train_naive_rmse=bundle.train_naive_rmse,
                    train_row_count=bundle.train_row_count,
                    train_min_origin_start_date=bundle.train_min_origin_start_date,
                    train_max_target_end_date=bundle.train_max_target_end_date,
                )
            )

    final_tps_bounds = fitted_bundles[(TargetKind.TPS, LearnerKind.XGBOOST)].tps_bounds
    if final_tps_bounds is None:
        raise AssertionError("Final TPS bundle missing tps_bounds")

    training_manifest = Step5TrainingManifest(
        seed=config.seed,
        python_version=sys.version.split()[0],
        package_versions=_collect_package_versions(),
        collinearity_threshold=config.collinearity_threshold,
        elasticnet_alpha_grid=[float(v) for v in ELASTICNET_ALPHA_GRID],
        elasticnet_l1_ratio_grid=[float(v) for v in ELASTICNET_L1_RATIO_GRID],
        xgboost_search_space=XGBOOST_SEARCH_SPACE_SPEC,
        optuna_trials=config.optuna_trials,
        early_stopping_enabled=False,
        locked_test_sets_untouched=True,
        sanity_check_fold_ids=list(sanity_report.sanity_check_fold_ids),
        cv_summaries=cv_summaries,
        final_tps_bounds=final_tps_bounds,
        final_tps_weights=config.tps_weights,
        final_bundles=final_bundle_summaries,
    )

    if not dry_run:
        for (target_kind, learner_kind), bundle in fitted_bundles.items():
            save_frozen_bundle(bundle, config.bundle_path(target_kind, learner_kind))
        _atomic_write_json(
            sanity_report.model_dump(mode="json"),
            config.sanity_check_report_path,
        )
        _atomic_write_parquet(tuning_trials_df, config.tuning_trials_path)
        _atomic_write_parquet(cv_fold_metrics_df, config.cv_fold_metrics_path)
        _atomic_write_parquet(cv_oof_predictions_df, config.cv_oof_predictions_path)
        _atomic_write_json(
            training_manifest.model_dump(mode="json"),
            config.training_manifest_path,
        )

    return {
        "dry_run": dry_run,
        "seed": config.seed,
        "optuna_trials": config.optuna_trials,
        "sanity_check_fold_ids": sanity_report.sanity_check_fold_ids,
        "all_temporal_assertions_passed": sanity_report.all_temporal_assertions_passed,
        "tuning_trials_rows": tuning_trials_df.height,
        "cv_fold_metrics_rows": cv_fold_metrics_df.height,
        "cv_oof_predictions_rows": cv_oof_predictions_df.height,
        "winning_hyperparameters": {
            f"{k[0].value}_{k[1].value}": v for k, v in winning_params.items()
        },
        "bundle_paths": [s.bundle_path for s in final_bundle_summaries],
        "training_manifest_path": str(config.training_manifest_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stp-step5")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--optuna-trials", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.project_root is not None:
        overrides["project_root"] = args.project_root
    if args.optuna_trials is not None:
        overrides["optuna_trials"] = args.optuna_trials
    if args.n_jobs is not None:
        overrides["n_jobs"] = args.n_jobs
    cfg = Step5Config(**overrides)
    summary = run_step5_pipeline(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
