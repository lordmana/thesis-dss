from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import polars as pl
import pytest

from software_team_performance.evaluation import (
    WEIGHT_SENSITIVITY_SCHEMES,
    ClusterUnit,
    EvaluationTestPartition,
    FailureDirection,
    Step6Config,
    Step6EvaluationManifest,
    assign_causal_activity_tiers,
    compute_bounded_group_loss_audit,
    compute_cliffs_delta,
    compute_cohens_dz,
    compute_point_metrics,
    extract_worst_case_residuals,
    fit_causal_activity_cutpoints,
    holm_bonferroni_adjust,
    run_cluster_bootstrap,
    run_repo_paired_tests,
    run_step6_pipeline,
    sha256_file,
)
from software_team_performance.extraction.schemas import (
    EXTRACTION_END_UTC,
    GLOBAL_RANDOM_SEED,
    PRE_CUTOFF_END_UTC,
    PartitionRole,
)
from software_team_performance.features_targets.config import FeatureFamily, TpsWeights
from software_team_performance.features_targets.schemas import (
    TPS_RAW_SUBMETRICS,
    Step3FeatureManifest,
)
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK, SplitRole
from software_team_performance.preparation.schemas import OverlapMetrics
from software_team_performance.splitting.config import (
    EvaluationPartition,
    SlidingWindowGeometry,
    Step4Config,
)
from software_team_performance.splitting.cross_validation import CalendarSlidingWindowSplit
from software_team_performance.splitting.schemas import (
    CvFoldSummaryRecord,
    OverlapVerificationSummary,
    PartitionSummaryRecord,
    Step4SplitManifest,
)
from software_team_performance.training import (
    LearnerKind,
    Step5Config,
    TargetKind,
    fit_frozen_model_bundle,
    save_frozen_bundle,
)
from software_team_performance.training.schemas import (
    CvMetricSummary,
    FinalBundleSummary,
    Step5TrainingManifest,
    TargetLearnerCvSummary,
)


def _make_prediction_frame(
    partition: EvaluationTestPartition,
    org_repo_rows: list[tuple[str, str, float, float, float, float, float, float, float, float]],
) -> pl.DataFrame:
    records = []
    for idx, item in enumerate(org_repo_rows):
        org, repo, tps_y, tps_n, tps_e, tps_x, pr_y, pr_n, pr_e, pr_x = item
        records.append(
            {
                "partition": partition.value,
                "sample_id": idx,
                "org_name": org,
                "repo_name": repo,
                "origin_start_date": date(2025, 1, 1),
                "origin_date": date(2025, 1, 14),
                "target_start_date": date(2025, 1, 15),
                "target_end_date": date(2025, 1, 28),
                "continent": "Europe",
                "subregion": "Europe",
                "country": "Germany",
                "past_14d_activity": 10.0,
                "past_activity_tier_binary": "Low",
                "past_activity_tier_tertile": "Low",
                "tps_y_true": tps_y,
                "tps_y_pred_naive": tps_n,
                "tps_y_pred_elasticnet": tps_e,
                "tps_y_pred_xgboost": tps_x,
                "native_pr_y_true": pr_y,
                "native_pr_y_pred_naive": pr_n,
                "native_pr_y_pred_elasticnet": pr_e,
                "native_pr_y_pred_xgboost": pr_x,
            }
        )
    return pl.DataFrame(records)


def _build_synthetic_step6_project(
    project_root: Path,
    *,
    seed: int = GLOBAL_RANDOM_SEED,
) -> tuple[Step6Config, dict[str, Path]]:
    rng = np.random.default_rng(seed)
    feature_names = [
        "local_mean_response_latency_hrs",
        "local_activity_burstiness",
        "global_collaboration_density",
        "contextual_backlog_pressure",
        "temporal_total_events_cnt_lag_3d",
        "temporal_pr_merged_cnt_lag_3d",
    ]
    family_map = {
        "local_mean_response_latency_hrs": FeatureFamily.LOCAL.value,
        "local_activity_burstiness": FeatureFamily.LOCAL.value,
        "global_collaboration_density": FeatureFamily.GLOBAL.value,
        "contextual_backlog_pressure": FeatureFamily.CONTEXTUAL.value,
        "temporal_total_events_cnt_lag_3d": FeatureFamily.TEMPORAL.value,
        "temporal_pr_merged_cnt_lag_3d": FeatureFamily.TEMPORAL.value,
    }

    d0 = date(2020, 9, 2)
    cutoff = PRE_CUTOFF_END_UTC.date()
    end_limit = EXTRACTION_END_UTC.date()
    biweek_starts: list[date] = []
    cursor = d0
    while cursor + timedelta(days=2 * DAYS_PER_BI_WEEK - 1) < end_limit:
        biweek_starts.append(cursor)
        cursor += timedelta(days=DAYS_PER_BI_WEEK)

    train_rows: list[dict[str, Any]] = []
    internal_rows: list[dict[str, Any]] = []
    external_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    sample_id = 0

    for org_idx in range(22):
        org_name = f"core_org_{org_idx:02d}"
        repo_name = f"{org_name}/repo_0"
        continent = "Europe" if org_idx % 2 == 0 else "North America"
        subregion = continent
        country = "Germany" if org_idx % 2 == 0 else "United States"
        selection_rows.append(
            {
                "org_name": org_name,
                "repo_name": repo_name,
                "continent": continent,
                "subregion": subregion,
                "country": country,
            }
        )
        for bw_idx, origin_start in enumerate(biweek_starts):
            origin_end = origin_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            target_start = origin_end + timedelta(days=1)
            target_end = target_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            if origin_end < cutoff <= target_end:
                continue
            in_train = target_end < cutoff
            if not in_train and bw_idx > len(biweek_starts) - 4:
                pass
            split_role = (
                SplitRole.CORE_TRAIN_VAL.value if in_train else SplitRole.CORE_INTERNAL_TEST.value
            )
            eval_part = (
                EvaluationPartition.CORE_TRAIN_VAL.value
                if in_train
                else EvaluationPartition.CORE_INTERNAL_TEST.value
            )
            base_sig = float(rng.uniform(0.4, 4.5))
            pr_target = max(0, int(round(3.0 * base_sig + rng.uniform(0.0, 3.0))))
            row: dict[str, Any] = {
                "sample_id": sample_id,
                "evaluation_partition": eval_part,
                "cv_row_idx": len(train_rows) if in_train else -1,
                "org_name": org_name,
                "repo_name": repo_name,
                "partition_role": PartitionRole.CORE.value,
                "origin_start_date": origin_start,
                "origin_date": origin_end,
                "origin_bi_week_index": bw_idx,
                "origin_bi_week_id": f"bw_{bw_idx:03d}",
                "origin_split_role": split_role,
                "target_start_date": target_start,
                "target_end_date": target_end,
                "target_bi_week_index": bw_idx + 1,
                "target_bi_week_id": f"bw_{bw_idx + 1:03d}",
                "target_split_role": split_role,
                "straddles_pre_cutoff": False,
                "target_pr_merged_next_14d": pr_target,
                "past_14d_daily_mean_pr_merged": max(0.0, base_sig * 0.2),
                "naive_pr_merged_14d": max(0.0, base_sig * 2.5),
                "local_mean_response_latency_hrs": float(rng.uniform(0.5, 20.0)),
                "local_activity_burstiness": float(np.tanh(base_sig * 0.2)),
                "global_collaboration_density": float(np.clip(base_sig * 0.12, 0.0, 1.0)),
                "contextual_backlog_pressure": float(base_sig * 0.5 + 0.2),
                "temporal_total_events_cnt_lag_3d": float(base_sig * 10.0),
                "temporal_pr_merged_cnt_lag_3d": float(base_sig * 1.5),
            }
            for metric_idx, metric in enumerate(TPS_RAW_SUBMETRICS):
                if metric in ("closed_issues", "commits"):
                    row[f"target_raw_{metric}"] = float(round(base_sig * (metric_idx + 2) + 1.0))
                    row[f"past_14d_raw_{metric}"] = float(round(base_sig * (metric_idx + 1.5)))
                else:
                    row[f"target_raw_{metric}"] = float(np.clip(base_sig * 0.1 + 0.2, 0.0, 1.0))
                    row[f"past_14d_raw_{metric}"] = float(np.clip(base_sig * 0.09 + 0.15, 0.0, 1.0))
            if in_train:
                train_rows.append(row)
            else:
                row.pop("cv_row_idx")
                internal_rows.append(row)
            sample_id += 1

    ext_biweeks = [s for s in biweek_starts if s >= cutoff]
    for org_idx in range(4):
        org_name = f"ext_org_{org_idx:02d}"
        for repo_idx in range(2):
            repo_name = f"{org_name}/repo_{repo_idx}"
            selection_rows.append(
                {
                    "org_name": org_name,
                    "repo_name": repo_name,
                    "continent": "Asia" if org_idx < 3 else "Oceania",
                    "subregion": "South Asia" if org_idx < 3 else "Oceania",
                    "country": "India" if org_idx < 3 else "Australia",
                }
            )
            for bw_idx, origin_start in enumerate(ext_biweeks):
                origin_end = origin_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
                target_start = origin_end + timedelta(days=1)
                target_end = target_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
                base_sig = float(rng.uniform(0.3, 3.0))
                ext_row: dict[str, Any] = {
                    "sample_id": sample_id,
                    "evaluation_partition": EvaluationPartition.EXTERNAL_OOS_TEST.value,
                    "org_name": org_name,
                    "repo_name": repo_name,
                    "partition_role": PartitionRole.EXTERNAL_OOS.value,
                    "origin_start_date": origin_start,
                    "origin_date": origin_end,
                    "origin_bi_week_index": bw_idx,
                    "origin_bi_week_id": f"ext_bw_{bw_idx:03d}",
                    "origin_split_role": SplitRole.EXTERNAL_OOS_TEST.value,
                    "target_start_date": target_start,
                    "target_end_date": target_end,
                    "target_bi_week_index": bw_idx + 1,
                    "target_bi_week_id": f"ext_bw_{bw_idx + 1:03d}",
                    "target_split_role": SplitRole.EXTERNAL_OOS_TEST.value,
                    "straddles_pre_cutoff": False,
                    "target_pr_merged_next_14d": max(0, int(round(2.5 * base_sig + 1.0))),
                    "past_14d_daily_mean_pr_merged": max(0.0, base_sig * 0.18),
                    "naive_pr_merged_14d": max(0.0, base_sig * 2.2),
                    "local_mean_response_latency_hrs": float(rng.uniform(0.5, 18.0)),
                    "local_activity_burstiness": float(np.tanh(base_sig * 0.2)),
                    "global_collaboration_density": float(np.clip(base_sig * 0.1, 0.0, 1.0)),
                    "contextual_backlog_pressure": float(base_sig * 0.4 + 0.1),
                    "temporal_total_events_cnt_lag_3d": float(base_sig * 8.0),
                    "temporal_pr_merged_cnt_lag_3d": float(base_sig * 1.2),
                }
                for metric_idx, metric in enumerate(TPS_RAW_SUBMETRICS):
                    if metric in ("closed_issues", "commits"):
                        ext_row[f"target_raw_{metric}"] = float(round(base_sig * (metric_idx + 2)))
                        ext_row[f"past_14d_raw_{metric}"] = float(round(base_sig * (metric_idx + 1.4)))
                    else:
                        ext_row[f"target_raw_{metric}"] = float(np.clip(base_sig * 0.1 + 0.2, 0.0, 1.0))
                        ext_row[f"past_14d_raw_{metric}"] = float(np.clip(base_sig * 0.09 + 0.15, 0.0, 1.0))
                external_rows.append(ext_row)
                sample_id += 1

    core_train_val_df = pl.DataFrame(train_rows).with_columns(
        pl.int_range(0, pl.len()).alias("cv_row_idx")
    )
    internal_df = pl.DataFrame(internal_rows)
    external_df = pl.DataFrame(external_rows)
    selection_df = pl.DataFrame(selection_rows)

    step4_cfg = Step4Config(project_root=project_root)
    step5_cfg = Step5Config(project_root=project_root)
    step6_cfg = Step6Config(project_root=project_root, bootstrap_reps=50, n_jobs=1)

    step6_cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    step6_cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    step6_cfg.models_dir.mkdir(parents=True, exist_ok=True)

    selection_df.write_parquet(step6_cfg.selection_manifest_path)
    core_train_val_df.write_parquet(step4_cfg.core_train_val_path)
    internal_df.write_parquet(step4_cfg.core_internal_test_path)
    external_df.write_parquet(step4_cfg.external_oos_test_path)

    geometry = SlidingWindowGeometry()
    splitter = CalendarSlidingWindowSplit.from_frame(core_train_val_df, geometry)

    step3_manifest = Step3FeatureManifest(
        seed=seed,
        cutoff_date=cutoff.isoformat(),
        collinearity_abs_rho=0.90,
        train_audit_rows=core_train_val_df.height,
        total_panel_rows=core_train_val_df.height + internal_df.height + external_df.height,
        split_row_counts={
            SplitRole.CORE_TRAIN_VAL.value: core_train_val_df.height,
            SplitRole.CORE_INTERNAL_TEST.value: internal_df.height,
            SplitRole.EXTERNAL_OOS_TEST.value: external_df.height,
        },
        straddling_row_count=0,
        temporal_base_columns=["total_events_cnt", "pr_merged_cnt"],
        candidate_features=feature_names,
        retained_features=feature_names,
        dropped_features=[],
        constant_features=[],
        feature_family_map=family_map,
        candidate_counts_by_family={"local": 2, "global": 1, "contextual": 1, "temporal": 2},
        retained_counts_by_family={"local": 2, "global": 1, "contextual": 1, "temporal": 2},
        collinearity_clusters=[],
        tps_weights=TpsWeights(),
    )
    step3_cfg_path = step6_cfg.step3_feature_manifest_path
    step3_cfg_path.write_text(step3_manifest.model_dump_json(indent=2), encoding="utf-8")

    def _part_summary(name: str, frame: pl.DataFrame) -> PartitionSummaryRecord:
        return PartitionSummaryRecord(
            partition=name,
            n_rows=frame.height,
            share_of_total=0.5,
            n_orgs=int(frame["org_name"].n_unique()),
            n_repos=int(frame.select(["org_name", "repo_name"]).unique().height),
            min_origin_start_date=frame["origin_start_date"].min(),
            max_origin_start_date=frame["origin_start_date"].max(),
            min_origin_date=frame["origin_date"].min(),
            max_origin_date=frame["origin_date"].max(),
            min_target_start_date=frame["target_start_date"].min(),
            max_target_start_date=frame["target_start_date"].max(),
            min_target_end_date=frame["target_end_date"].min(),
            max_target_end_date=frame["target_end_date"].max(),
        )

    fold_summaries = [
        CvFoldSummaryRecord(
            fold_id=s.window.fold_id,
            is_sanity_check_fold=(s.window.fold_id in (1, 6)),
            train_start_date=s.window.train_start,
            train_end_date=s.window.train_end,
            purge_start_date=s.window.purge_start,
            purge_end_date=s.window.purge_end,
            val_start_date=s.window.val_start,
            val_end_date=s.window.val_end,
            train_calendar_days=784,
            purge_calendar_days=14,
            val_calendar_days=84,
            n_train_rows=int(len(s.train_idx)),
            n_train_repos=22,
            n_train_orgs=22,
            n_purged_rows=int(len(s.purged_idx)),
            n_purged_repos=1,
            n_purged_orgs=1,
            n_val_rows=int(len(s.val_idx)),
            n_val_repos=22,
            n_val_orgs=22,
            empirical_max_train_target_end_date=s.window.train_end,
            empirical_min_val_origin_start_date=s.window.val_start,
        )
        for s in splitter.iter_fold_slices()
    ]
    zero_overlap = OverlapMetrics(
        train_contributors=100,
        oos_contributors=20,
        shared_contributors=0,
        jaccard_similarity=0.0,
        containment_oos=0.0,
    )
    step4_manifest = Step4SplitManifest(
        seed=seed,
        cutoff_date=cutoff,
        extraction_start_date=d0,
        extraction_end_date=end_limit,
        total_input_rows=core_train_val_df.height + internal_df.height + external_df.height,
        retained_feature_count=len(feature_names),
        retained_features=feature_names,
        sanity_check_fold_ids=[1, 6],
        outer_partitions={
            EvaluationPartition.CORE_TRAIN_VAL.value: _part_summary(
                EvaluationPartition.CORE_TRAIN_VAL.value, core_train_val_df
            ),
            EvaluationPartition.CORE_INTERNAL_TEST.value: _part_summary(
                EvaluationPartition.CORE_INTERNAL_TEST.value, internal_df
            ),
            EvaluationPartition.EXTERNAL_OOS_TEST.value: _part_summary(
                EvaluationPartition.EXTERNAL_OOS_TEST.value, external_df
            ),
        },
        cv_geometry=geometry,
        cv_folds=fold_summaries,
        overlap_verification=OverlapVerificationSummary(
            pre_filter=zero_overlap,
            post_filter=zero_overlap,
            core_vs_external_oos_shared_orgs=0,
            core_vs_external_oos_shared_repos=0,
            external_oos_lookback_origin_rows=8,
            external_oos_post_cutoff_origin_rows=external_df.height - 8,
            external_oos_biweeks_per_repo_min=len(ext_biweeks),
            external_oos_biweeks_per_repo_max=len(ext_biweeks),
            verified_zero_overlap=True,
        ),
    )
    step4_cfg.split_manifest_path.write_text(step4_manifest.model_dump_json(indent=2), encoding="utf-8")

    en_params = {"alpha": 0.1, "l1_ratio": 0.5}
    xgb_params = {
        "n_estimators": 20,
        "max_depth": 3,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }
    bundle_summaries: list[FinalBundleSummary] = []
    tps_bounds = None

    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for learner_kind, hp in (
            (LearnerKind.XGBOOST, xgb_params),
            (LearnerKind.ELASTICNET, en_params),
        ):
            bundle = fit_frozen_model_bundle(
                core_train_val_df,
                feature_names,
                family_map,
                target_kind,
                learner_kind,
                hp,
                seed=seed,
                n_jobs=1,
            )
            if target_kind == TargetKind.TPS and tps_bounds is None:
                tps_bounds = bundle.tps_bounds
            b_path = step5_cfg.bundle_path(target_kind, learner_kind)
            save_frozen_bundle(bundle, b_path)
            bundle_summaries.append(
                FinalBundleSummary(
                    bundle_key=step5_cfg.bundle_key(target_kind, learner_kind),
                    bundle_path=str(b_path),
                    target_kind=target_kind,
                    learner_kind=learner_kind,
                    winning_hyperparameters=hp,
                    input_feature_count=len(feature_names),
                    selected_feature_count=len(bundle.selected_feature_names),
                    selected_features=list(bundle.selected_feature_names),
                    selected_counts_by_family={"local": 2, "global": 1, "contextual": 1, "temporal": 2},
                    train_naive_mae=bundle.train_naive_mae,
                    train_naive_rmse=bundle.train_naive_rmse,
                    train_row_count=bundle.train_row_count,
                    train_min_origin_start_date=bundle.train_min_origin_start_date,
                    train_max_target_end_date=bundle.train_max_target_end_date,
                )
            )

    assert tps_bounds is not None

    cv_rows = []
    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for learner_kind in (LearnerKind.NAIVE, LearnerKind.ELASTICNET, LearnerKind.XGBOOST):
            for fold_id in range(1, 11):
                base_val = 0.85 if learner_kind == LearnerKind.XGBOOST else (0.92 if learner_kind == LearnerKind.ELASTICNET else 1.0)
                cv_rows.append(
                    {
                        "fold_id": fold_id,
                        "target_kind": target_kind.value,
                        "learner_kind": learner_kind.value,
                        "n_train_rows": 100,
                        "n_val_rows": 20,
                        "selected_feature_count": len(feature_names),
                        "selected_local_count": 2,
                        "selected_global_count": 1,
                        "selected_contextual_count": 1,
                        "selected_temporal_count": 2,
                        "train_naive_mae": 1.0,
                        "mae_val": base_val,
                        "rmse_val": base_val * 1.2,
                        "mase_val": base_val + (fold_id * 0.002),
                        "skill_val": 1.0 - base_val,
                        "spearman_rho_val": 0.65 - (0.05 if learner_kind == LearnerKind.NAIVE else 0.0),
                    }
                )
    pl.DataFrame(cv_rows).write_parquet(step5_cfg.cv_fold_metrics_path)

    dummy_sum = CvMetricSummary(mean=0.9, std=0.01, median=0.9, iqr=0.02, min=0.88, max=0.92)
    cv_summaries = [
        TargetLearnerCvSummary(
            target_kind=TargetKind.TPS,
            learner_kind=LearnerKind.XGBOOST,
            winning_hyperparameters=xgb_params,
            mae=dummy_sum,
            rmse=dummy_sum,
            mase=dummy_sum,
            skill=dummy_sum,
            spearman_rho=dummy_sum,
            selected_feature_count_min=len(feature_names),
            selected_feature_count_max=len(feature_names),
        )
    ]
    step5_manifest = Step5TrainingManifest(
        seed=seed,
        python_version=sys.version.split()[0],
        package_versions={"polars": pl.__version__},
        collinearity_threshold=0.90,
        elasticnet_alpha_grid=[0.1],
        elasticnet_l1_ratio_grid=[0.5],
        xgboost_search_space={},
        optuna_trials=1,
        early_stopping_enabled=False,
        locked_test_sets_untouched=True,
        sanity_check_fold_ids=[1, 6],
        cv_summaries=cv_summaries,
        final_tps_bounds=tps_bounds,
        final_tps_weights=TpsWeights(),
        final_bundles=bundle_summaries,
    )
    step5_cfg.training_manifest_path.write_text(step5_manifest.model_dump_json(indent=2), encoding="utf-8")

    immutable_paths = {
        "core_train_val": step4_cfg.core_train_val_path,
        "core_internal_test": step4_cfg.core_internal_test_path,
        "external_oos_test": step4_cfg.external_oos_test_path,
        "tps_xgb": step5_cfg.bundle_path(TargetKind.TPS, LearnerKind.XGBOOST),
        "tps_en": step5_cfg.bundle_path(TargetKind.TPS, LearnerKind.ELASTICNET),
        "pr_xgb": step5_cfg.bundle_path(TargetKind.NATIVE_PR, LearnerKind.XGBOOST),
        "pr_en": step5_cfg.bundle_path(TargetKind.NATIVE_PR, LearnerKind.ELASTICNET),
    }
    return step6_cfg, immutable_paths


def test_exact_point_metrics_effect_sizes_and_holm_bonferroni() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y_pred = np.array([1.5, 2.0, 2.5, 3.5], dtype=np.float64)
    y_naive = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    train_naive_mae = 0.5

    metrics = compute_point_metrics(y_true, y_pred, y_naive, train_naive_mae)
    assert metrics["mae"] == pytest.approx(0.375)
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.75 / 4.0))
    assert metrics["mase"] == pytest.approx(0.375 / 0.5)
    assert metrics["test_naive_mae"] == pytest.approx(1.0)
    assert metrics["skill_mae"] == pytest.approx(1.0 - 0.375 / 1.0)
    assert metrics["test_naive_rmse"] == pytest.approx(np.sqrt(1.5))
    assert metrics["skill_rmse"] == pytest.approx(1.0 - np.sqrt(0.75 / 4.0) / np.sqrt(1.5))
    assert metrics["spearman_rho"] == pytest.approx(1.0)

    diffs = np.array([2.0, 4.0, 6.0], dtype=np.float64)
    assert compute_cohens_dz(diffs) == pytest.approx(4.0 / 2.0)
    assert compute_cohens_dz(np.array([0.0, 0.0, 0.0])) == pytest.approx(0.0)

    comp = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    cand = np.array([5.0, 15.0, 25.0], dtype=np.float64)
    delta_xy, mag_xy = compute_cliffs_delta(comp, cand)
    delta_yx, _ = compute_cliffs_delta(cand, comp)
    assert -1.0 <= delta_xy <= 1.0
    assert delta_xy == pytest.approx(1.0 / 3.0)
    assert delta_xy == pytest.approx(-delta_yx)
    assert mag_xy.value == "medium"

    raw_p = [0.04, 0.002, 0.20, 0.015]
    adj_p = holm_bonferroni_adjust(raw_p)
    assert adj_p[1] == pytest.approx(0.008)
    assert adj_p[3] == pytest.approx(0.045)
    assert adj_p[0] == pytest.approx(0.08)
    assert adj_p[2] == pytest.approx(0.20)
    for raw, adj in zip(raw_p, adj_p, strict=True):
        assert raw <= adj <= 1.0


def test_repo_aggregation_invariance_under_biweek_duplication() -> None:
    rng = np.random.default_rng(1984)
    rows = []
    for r in range(18):
        org = f"org_{r}"
        repo = f"{org}/repo"
        for bw in range(4):
            y_t = 0.4 + 0.02 * bw + float(rng.uniform(0.0, 0.08))
            y_n = y_t + 0.12 + 0.005 * r
            y_e = y_t + 0.07 + 0.003 * r
            y_x = y_t + 0.02 + 0.001 * r
            pr_t = 6.0 + bw
            pr_n = pr_t + 2.5 + 0.1 * r
            pr_e = pr_t + 1.5 + 0.06 * r
            pr_x = pr_t + 0.5 + 0.02 * r
            rows.append((org, repo, y_t, y_n, y_e, y_x, pr_t, pr_n, pr_e, pr_x))

    df_base = _make_prediction_frame(EvaluationTestPartition.CORE_INTERNAL_TEST, rows)
    df_dup = pl.concat([df_base] * 5, how="vertical")
    naive_map = {TargetKind.TPS: 0.2, TargetKind.NATIVE_PR: 2.0}

    _, base_tests = run_repo_paired_tests(
        df_base,
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        naive_map,
    )
    _, dup_tests = run_repo_paired_tests(
        df_dup,
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        naive_map,
    )

    assert len(base_tests) == len(dup_tests) == 14
    for rec_a, rec_b in zip(base_tests, dup_tests, strict=True):
        assert rec_a.n_repos == rec_b.n_repos == 18
        assert rec_a.wilcoxon_stat == pytest.approx(rec_b.wilcoxon_stat, abs=1e-12)
        assert rec_a.p_raw == pytest.approx(rec_b.p_raw, abs=1e-12)
        assert rec_a.p_holm == pytest.approx(rec_b.p_holm, abs=1e-12)
        assert rec_a.cohens_dz == pytest.approx(rec_b.cohens_dz, abs=1e-12)
        assert rec_a.cliffs_delta == pytest.approx(rec_b.cliffs_delta, abs=1e-12)


def test_cluster_bootstrap_unit_fallback_and_determinism() -> None:
    naive_map = {TargetKind.TPS: 0.25, TargetKind.NATIVE_PR: 2.0}

    rows_25_orgs = [
        (f"org_{i:02d}", f"org_{i:02d}/repo", 0.5 + 0.01 * i, 0.7, 0.6, 0.52, 5.0 + i, 7.0, 6.0, 5.2)
        for i in range(25)
        for _ in range(2)
    ]
    df_25 = _make_prediction_frame(EvaluationTestPartition.CORE_INTERNAL_TEST, rows_25_orgs)
    sum_25, boot_25 = run_cluster_bootstrap(
        df_25,
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        naive_map,
        bootstrap_reps=40,
        seed=GLOBAL_RANDOM_SEED,
    )
    assert sum_25.cluster_unit == ClusterUnit.ORG_NAME
    assert sum_25.fallback_triggered is False
    assert sum_25.n_clusters == 25

    rows_12_orgs_54_repos = []
    for r in range(54):
        org = f"ext_org_{r % 12:02d}"
        repo = f"{org}/repo_{r:02d}"
        rows_12_orgs_54_repos.append(
            (org, repo, 0.4 + 0.005 * r, 0.6, 0.55, 0.42, 4.0 + r * 0.1, 6.0, 5.2, 4.2)
        )
    df_12 = _make_prediction_frame(EvaluationTestPartition.EXTERNAL_OOS_TEST, rows_12_orgs_54_repos)
    sum_12_a, boot_12_a = run_cluster_bootstrap(
        df_12,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
        naive_map,
        bootstrap_reps=40,
        seed=GLOBAL_RANDOM_SEED,
    )
    sum_12_b, boot_12_b = run_cluster_bootstrap(
        df_12,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
        naive_map,
        bootstrap_reps=40,
        seed=GLOBAL_RANDOM_SEED,
    )
    assert sum_12_a.cluster_unit == ClusterUnit.REPO_NAME
    assert sum_12_a.fallback_triggered is True
    assert sum_12_a.n_clusters == 54
    assert boot_12_a["ci95_low"].to_list() == pytest.approx(boot_12_b["ci95_low"].to_list())
    assert boot_12_a["ci95_high"].to_list() == pytest.approx(boot_12_b["ci95_high"].to_list())

    identical_rows = [
        (f"org_{i:02d}", f"org_{i:02d}/repo", 0.5 + 0.02 * i, 0.7, 0.6, 0.6, 5.0 + i, 7.0, 6.0, 6.0)
        for i in range(25)
    ]
    df_ident = _make_prediction_frame(EvaluationTestPartition.CORE_INTERNAL_TEST, identical_rows)
    _, boot_ident = run_cluster_bootstrap(
        df_ident,
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        naive_map,
        bootstrap_reps=40,
        seed=GLOBAL_RANDOM_SEED,
    )
    ident_diff = boot_ident.filter(
        (pl.col("record_kind") == "paired_diff")
        & (pl.col("learner_or_pair") == "xgboost_vs_elasticnet")
    )
    assert ident_diff["ci95_low"].to_list() == pytest.approx([0.0] * ident_diff.height)
    assert ident_diff["ci95_high"].to_list() == pytest.approx([0.0] * ident_diff.height)


def test_causal_activity_tier_anti_leakage() -> None:
    train_df = pl.DataFrame(
        {
            "past_14d_raw_commits": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
            "past_14d_raw_closed_issues": [0.0, 1.0, 2.0, 5.0, 10.0, 20.0],
            "naive_pr_merged_14d": [0.0, 1.0, 3.0, 5.0, 10.0, 30.0],
            "target_pr_merged_next_14d": [1, 2, 3, 4, 5, 6],
        }
    )
    test_base = pl.DataFrame(
        {
            "past_14d_raw_commits": [0.0, 100.0, 10.0],
            "past_14d_raw_closed_issues": [0.0, 100.0, 5.0],
            "naive_pr_merged_14d": [0.0, 100.0, 5.0],
            "target_pr_merged_next_14d": [1, 2, 3],
            "target_raw_commits": [10.0, 20.0, 30.0],
        }
    )
    test_mutated_future = test_base.with_columns(
        pl.lit(999_999).alias("target_pr_merged_next_14d"),
        pl.lit(999_999.0).alias("target_raw_commits"),
    )

    cutpoints_a = fit_causal_activity_cutpoints(train_df)
    train_mutated_future = train_df.with_columns(
        pl.lit(999_999).alias("target_pr_merged_next_14d")
    )
    cutpoints_b = fit_causal_activity_cutpoints(train_mutated_future)
    assert cutpoints_a == cutpoints_b

    assigned_a = assign_causal_activity_tiers(test_base, cutpoints_a)
    assigned_b = assign_causal_activity_tiers(test_mutated_future, cutpoints_a)
    assert (
        assigned_a["past_activity_tier_binary"].to_list()
        == assigned_b["past_activity_tier_binary"].to_list()
    )
    assert (
        assigned_a["past_activity_tier_tertile"].to_list()
        == assigned_b["past_activity_tier_tertile"].to_list()
    )

    train_zero_ties = pl.DataFrame(
        {
            "past_14d_raw_commits": [0.0, 0.0, 0.0, 0.0, 5.0, 10.0],
            "past_14d_raw_closed_issues": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "naive_pr_merged_14d": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    zero_cuts = fit_causal_activity_cutpoints(train_zero_ties)
    assigned_zero = assign_causal_activity_tiers(test_base, zero_cuts)
    assert len(assigned_zero["past_activity_tier_tertile"].to_list()) == 3


def test_tps_weight_sensitivity_w0_reproduction_and_input_immutability(
    tmp_path: Path,
) -> None:
    assert len(WEIGHT_SENSITIVITY_SCHEMES) == 7
    for scheme_weights in WEIGHT_SENSITIVITY_SCHEMES.values():
        assert isinstance(scheme_weights, TpsWeights)

    cfg, immutable_paths = _build_synthetic_step6_project(tmp_path)
    hashes_before = {key: sha256_file(path) for key, path in immutable_paths.items()}

    summary = run_step6_pipeline(cfg, dry_run=False)
    assert summary["all_inputs_immutable"] is True

    hashes_after = {key: sha256_file(path) for key, path in immutable_paths.items()}
    assert hashes_before == hashes_after

    manifest = Step6EvaluationManifest.model_validate_json(
        cfg.evaluation_manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.seed == GLOBAL_RANDOM_SEED
    assert manifest.all_inputs_immutable is True

    cluster_map = {s.partition: s for s in manifest.cluster_bootstrap_summaries}
    assert cluster_map[EvaluationTestPartition.CORE_INTERNAL_TEST].cluster_unit == ClusterUnit.ORG_NAME
    assert cluster_map[EvaluationTestPartition.CORE_INTERNAL_TEST].fallback_triggered is False
    assert cluster_map[EvaluationTestPartition.EXTERNAL_OOS_TEST].cluster_unit == ClusterUnit.REPO_NAME
    assert cluster_map[EvaluationTestPartition.EXTERNAL_OOS_TEST].fallback_triggered is True

    weight_df = pl.read_parquet(cfg.weight_sensitivity_path)
    assert weight_df["scheme_name"].n_unique() == 7
    point_lookup = {
        (r.partition, r.target_kind, r.learner_kind): r for r in manifest.point_metrics
    }
    for part in (
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
    ):
        for learner in (LearnerKind.NAIVE, LearnerKind.ELASTICNET, LearnerKind.XGBOOST):
            w0_row = weight_df.filter(
                (pl.col("scheme_name") == "W0_baseline")
                & (pl.col("partition") == part.value)
                & (pl.col("learner_kind") == learner.value)
            )
            pt = point_lookup[(part, TargetKind.TPS, learner)]
            assert float(w0_row["rmse"][0]) == pytest.approx(pt.rmse, abs=1e-12)
            assert float(w0_row["mase"][0]) == pytest.approx(pt.mase, abs=1e-12)
            assert float(w0_row["spearman_rho"][0]) == pytest.approx(pt.spearman_rho, abs=1e-12)

    assert cfg.worst_case_residuals_path.exists()
    assert cfg.fairness_bgl_report_path.exists()
    assert len(manifest.residual_tail_summaries) == 12
    assert len(manifest.bounded_group_loss_audit) > 0
    assert "Bounded Group Loss" in manifest.fairness_metric_rationale
    assert "Demographic Parity" in manifest.fairness_metric_rationale
    for pt_rec in manifest.point_metrics:
        assert pt_rec.signed_bias_ci95_low is not None
        assert pt_rec.signed_bias_ci95_high is not None
        assert pt_rec.signed_bias_ci95_low <= pt_rec.signed_bias_ci95_high
    boot_df = pl.read_parquet(cfg.point_and_bootstrap_metrics_path)
    assert boot_df.filter(pl.col("metric") == "signed_bias").height == 12


def test_signed_bias_tail_quantiles_and_bootstrap_ci() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    y_pred = np.array([0.5, 2.5, 3.0, 3.0, 6.0], dtype=np.float64)
    y_naive = np.array([2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    metrics = compute_point_metrics(y_true, y_pred, y_naive, 1.0)
    expected_err = np.array([0.5, -0.5, 0.0, 1.0, -1.0], dtype=np.float64)
    expected_abs = np.abs(expected_err)
    assert metrics["signed_bias"] == pytest.approx(float(np.mean(expected_err)))
    assert metrics["median_signed_error"] == pytest.approx(0.0)
    assert metrics["overprediction_rate"] == pytest.approx(2.0 / 5.0)
    assert metrics["abs_error_p95"] == pytest.approx(float(np.percentile(expected_abs, 95.0)))
    assert metrics["abs_error_p99"] == pytest.approx(float(np.percentile(expected_abs, 99.0)))

    rows = [
        (f"org_{i:02d}", f"org_{i:02d}/repo", 1.0, 1.0, 0.7, 1.3, 10.0, 10.0, 8.0, 12.0)
        for i in range(25)
    ]
    pred_df = _make_prediction_frame(EvaluationTestPartition.CORE_INTERNAL_TEST, rows)
    _, boot_df = run_cluster_bootstrap(
        pred_df,
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        {TargetKind.TPS: 0.5, TargetKind.NATIVE_PR: 2.0},
        bootstrap_reps=40,
        seed=GLOBAL_RANDOM_SEED,
    )
    en_bias = boot_df.filter(
        (pl.col("record_kind") == "model_metric")
        & (pl.col("target_scope") == "tps")
        & (pl.col("learner_or_pair") == "elasticnet")
        & (pl.col("metric") == "signed_bias")
    )
    xgb_bias = boot_df.filter(
        (pl.col("record_kind") == "model_metric")
        & (pl.col("target_scope") == "tps")
        & (pl.col("learner_or_pair") == "xgboost")
        & (pl.col("metric") == "signed_bias")
    )
    assert float(en_bias["point_estimate"][0]) == pytest.approx(0.3)
    assert float(en_bias["ci95_low"][0]) == pytest.approx(0.3)
    assert float(en_bias["ci95_high"][0]) == pytest.approx(0.3)
    assert float(xgb_bias["point_estimate"][0]) == pytest.approx(-0.3)
    assert float(xgb_bias["ci95_low"][0]) == pytest.approx(-0.3)
    assert float(xgb_bias["ci95_high"][0]) == pytest.approx(-0.3)


def test_worst_case_residuals_ranking_and_tail_concentration() -> None:
    rows = []
    for i in range(100):
        org = f"org_{i % 10:02d}"
        repo = f"{org}/repo"
        tps_y = 0.5
        tps_x = 0.49
        pr_y = 10.0
        pr_x = 9.8
        if i == 5:
            tps_y = 0.95
            tps_x = 0.05
            pr_y = 100.0
            pr_x = 10.0
        elif i == 17:
            tps_y = 0.05
            tps_x = 0.75
            pr_y = 5.0
            pr_x = 55.0
        rows.append((org, repo, tps_y, 0.5, 0.5, tps_x, pr_y, 10.0, 10.0, pr_x))

    pred_df = _make_prediction_frame(EvaluationTestPartition.CORE_INTERNAL_TEST, rows)
    residuals_df, tail_summaries = extract_worst_case_residuals(
        pred_df,
        {TargetKind.TPS: 0.2, TargetKind.NATIVE_PR: 5.0},
        top_k=5,
    )
    tps_xgb_top = residuals_df.filter(
        (pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value)
        & (pl.col("target_kind") == "tps")
        & (pl.col("learner_kind") == "xgboost")
    ).sort("outlier_rank")
    assert tps_xgb_top.height == 5
    assert tps_xgb_top["outlier_rank"].to_list() == [1, 2, 3, 4, 5]
    assert int(tps_xgb_top["sample_id"][0]) == 5
    assert str(tps_xgb_top["failure_direction"][0]) == FailureDirection.UNDER_PREDICTION.value
    assert float(tps_xgb_top["abs_error"][0]) == pytest.approx(0.90)
    assert int(tps_xgb_top["sample_id"][1]) == 17
    assert str(tps_xgb_top["failure_direction"][1]) == FailureDirection.OVER_PREDICTION.value
    assert float(tps_xgb_top["abs_error"][1]) == pytest.approx(0.70)

    tps_xgb_sum = next(
        s for s in tail_summaries if s.target_kind == TargetKind.TPS and s.learner_kind == LearnerKind.XGBOOST
    )
    assert tps_xgb_sum.top_1pct_row_count == 1
    assert tps_xgb_sum.top_5pct_row_count == 5
    assert 0.0 <= tps_xgb_sum.top_1pct_abs_error_share <= 1.0
    assert 0.0 <= tps_xgb_sum.top_5pct_sq_error_share <= 1.0
    assert tps_xgb_sum.top_1pct_abs_error_share == pytest.approx(0.90 / (0.90 + 0.70 + 98 * 0.01))


def test_bounded_group_loss_exactness_and_min_stratum_exclusion() -> None:
    strat_rows = [
        {
            "partition": "core_internal_test",
            "dimension": "continent",
            "stratum": "Europe",
            "target_kind": "tps",
            "learner_kind": "xgboost",
            "n_rows": 100,
            "n_orgs": 10,
            "n_repos": 20,
            "mae": 0.10,
            "rmse": 0.12,
            "mase": 0.80,
            "skill_mae": 0.1,
            "skill_rmse": 0.1,
            "spearman_rho": 0.6,
            "spearman_p_value": 0.01,
            "signed_bias": -0.02,
            "median_signed_error": -0.01,
            "overprediction_rate": 0.55,
            "abs_error_p95": 0.2,
            "abs_error_p99": 0.3,
        },
        {
            "partition": "core_internal_test",
            "dimension": "continent",
            "stratum": "North America",
            "target_kind": "tps",
            "learner_kind": "xgboost",
            "n_rows": 120,
            "n_orgs": 12,
            "n_repos": 25,
            "mae": 0.16,
            "rmse": 0.20,
            "mase": 1.00,
            "skill_mae": 0.05,
            "skill_rmse": 0.05,
            "spearman_rho": 0.55,
            "spearman_p_value": 0.01,
            "signed_bias": 0.01,
            "median_signed_error": 0.0,
            "overprediction_rate": 0.48,
            "abs_error_p95": 0.3,
            "abs_error_p99": 0.4,
        },
        {
            "partition": "core_internal_test",
            "dimension": "continent",
            "stratum": "Asia",
            "target_kind": "tps",
            "learner_kind": "xgboost",
            "n_rows": 50,
            "n_orgs": 5,
            "n_repos": 10,
            "mae": 0.25,
            "rmse": 0.30,
            "mase": 1.25,
            "skill_mae": -0.1,
            "skill_rmse": -0.1,
            "spearman_rho": 0.5,
            "spearman_p_value": 0.01,
            "signed_bias": 0.06,
            "median_signed_error": 0.05,
            "overprediction_rate": 0.30,
            "abs_error_p95": 0.4,
            "abs_error_p99": 0.5,
        },
        {
            "partition": "core_internal_test",
            "dimension": "continent",
            "stratum": "TinyRegion",
            "target_kind": "tps",
            "learner_kind": "xgboost",
            "n_rows": 10,
            "n_orgs": 1,
            "n_repos": 1,
            "mae": 0.99,
            "rmse": 0.99,
            "mase": 9.99,
            "skill_mae": -5.0,
            "skill_rmse": -5.0,
            "spearman_rho": 0.0,
            "spearman_p_value": 1.0,
            "signed_bias": 0.90,
            "median_signed_error": 0.90,
            "overprediction_rate": 0.0,
            "abs_error_p95": 0.99,
            "abs_error_p99": 0.99,
        },
        {
            "partition": "core_internal_test",
            "dimension": "continent",
            "stratum": "Europe",
            "target_kind": "tps",
            "learner_kind": "naive",
            "n_rows": 100,
            "n_orgs": 10,
            "n_repos": 20,
            "mae": 0.15,
            "rmse": 0.20,
            "mase": 1.00,
            "skill_mae": 0.0,
            "skill_rmse": 0.0,
            "spearman_rho": 0.5,
            "spearman_p_value": 0.01,
            "signed_bias": 0.0,
            "median_signed_error": 0.0,
            "overprediction_rate": 0.5,
            "abs_error_p95": 0.3,
            "abs_error_p99": 0.4,
        },
        {
            "partition": "core_internal_test",
            "dimension": "continent",
            "stratum": "North America",
            "target_kind": "tps",
            "learner_kind": "naive",
            "n_rows": 100,
            "n_orgs": 10,
            "n_repos": 20,
            "mae": 0.15,
            "rmse": 0.20,
            "mase": 1.00,
            "skill_mae": 0.0,
            "skill_rmse": 0.0,
            "spearman_rho": 0.5,
            "spearman_p_value": 0.01,
            "signed_bias": 0.0,
            "median_signed_error": 0.0,
            "overprediction_rate": 0.5,
            "abs_error_p95": 0.3,
            "abs_error_p99": 0.4,
        },
    ]
    strat_df = pl.DataFrame(strat_rows)
    bgl_df, bgl_records = compute_bounded_group_loss_audit(
        strat_df,
        min_stratum_rows=20,
        dimensions=("continent",),
        loss_metrics=("mae",),
    )
    assert bgl_df.height == 2
    xgb_rec = next(r for r in bgl_records if r.learner_kind == LearnerKind.XGBOOST)
    assert xgb_rec.n_eligible_strata == 3
    assert xgb_rec.worst_group_stratum == "Asia"
    assert xgb_rec.best_group_stratum == "Europe"
    assert xgb_rec.worst_group_loss == pytest.approx(0.25)
    assert xgb_rec.best_group_loss == pytest.approx(0.10)
    assert xgb_rec.bgl_max_gap == pytest.approx(0.15)
    assert xgb_rec.worst_to_best_ratio == pytest.approx(2.5)
    assert xgb_rec.max_abs_group_signed_bias == pytest.approx(0.06)
    assert xgb_rec.group_signed_bias_range == pytest.approx(0.08)

    naive_rec = next(r for r in bgl_records if r.learner_kind == LearnerKind.NAIVE)
    assert naive_rec.bgl_max_gap == pytest.approx(0.0)
    assert naive_rec.worst_to_best_ratio == pytest.approx(1.0)
