from __future__ import annotations

import ast
from datetime import date, timedelta
import json
from pathlib import Path
import tokenize
from typing import Any

import numpy as np
import polars as pl
import pytest

from software_team_performance.cli import main as cli_main
from software_team_performance.evaluation import (
    ClusterUnit,
    EvaluationTestPartition,
    sha256_file,
)
from software_team_performance.explanation import (
    ADDITIVITY_TOLERANCE,
    FAMILY_ORDER,
    Step7Config,
    Step7ExplanationManifest,
    compute_family_attributions,
    compute_interventional_treeshap,
    run_step7_pipeline,
    sample_stratified_training_background,
    transform_features_readonly,
)
from software_team_performance.extraction.schemas import (
    EXTRACTION_END_UTC,
    GLOBAL_RANDOM_SEED,
    PRE_CUTOFF_END_UTC,
    PartitionRole,
)
from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.features_targets.schemas import TPS_RAW_SUBMETRICS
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
    load_frozen_bundle,
    save_frozen_bundle,
)


def _build_synthetic_step7_project(
    project_root: Path,
    *,
    seed: int = GLOBAL_RANDOM_SEED,
) -> tuple[Step7Config, dict[str, Path]]:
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
            if not in_train and bw_idx % 3 != 0:
                continue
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
                if bw_idx % 2 != 0:
                    continue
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
                    "target_pr_merged_next_14d": max(0, int(round(2.0 * base_sig + 1.0))),
                    "past_14d_daily_mean_pr_merged": max(0.0, base_sig * 0.2),
                    "naive_pr_merged_14d": max(0.0, base_sig * 2.0),
                    "local_mean_response_latency_hrs": float(rng.uniform(0.5, 18.0)),
                    "local_activity_burstiness": float(np.tanh(base_sig * 0.18)),
                    "global_collaboration_density": float(np.clip(base_sig * 0.15, 0.0, 1.0)),
                    "contextual_backlog_pressure": float(base_sig * 0.4 + 0.25),
                    "temporal_total_events_cnt_lag_3d": float(base_sig * 8.0),
                    "temporal_pr_merged_cnt_lag_3d": float(base_sig * 1.2),
                }
                for metric_idx, metric in enumerate(TPS_RAW_SUBMETRICS):
                    if metric in ("closed_issues", "commits"):
                        ext_row[f"target_raw_{metric}"] = float(round(base_sig * (metric_idx + 2) + 1.0))
                        ext_row[f"past_14d_raw_{metric}"] = float(round(base_sig * (metric_idx + 1.3)))
                    else:
                        ext_row[f"target_raw_{metric}"] = float(np.clip(base_sig * 0.1 + 0.2, 0.0, 1.0))
                        ext_row[f"past_14d_raw_{metric}"] = float(np.clip(base_sig * 0.08 + 0.15, 0.0, 1.0))
                external_rows.append(ext_row)
                sample_id += 1

    train_df = pl.DataFrame(train_rows).with_columns(
        pl.int_range(0, pl.len()).alias("cv_row_idx")
    )
    internal_df = pl.DataFrame(internal_rows)
    external_df = pl.DataFrame(external_rows)
    selection_df = pl.DataFrame(selection_rows)

    step4_cfg = Step4Config(project_root=project_root)
    step5_cfg = Step5Config(project_root=project_root)
    step7_cfg = Step7Config(
        project_root=project_root,
        background_size=24,
        sensitivity_background_sizes=(12, 24, 36),
        sensitivity_eval_cap=30,
        bootstrap_reps=40,
        n_jobs=1,
    )

    step7_cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    step7_cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    step7_cfg.models_dir.mkdir(parents=True, exist_ok=True)

    selection_df.write_parquet(step7_cfg.selection_manifest_path)
    train_df.write_parquet(step4_cfg.core_train_val_path)
    internal_df.write_parquet(step4_cfg.core_internal_test_path)
    external_df.write_parquet(step4_cfg.external_oos_test_path)
    pl.DataFrame({"cv_row_idx": list(range(train_df.height))}).write_parquet(
        step4_cfg.cv_fold_assignments_path
    )

    geometry = SlidingWindowGeometry()
    splitter = CalendarSlidingWindowSplit.from_frame(train_df, geometry)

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

    cv_summaries = [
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
    split_manifest = Step4SplitManifest(
        seed=seed,
        cutoff_date=cutoff,
        extraction_start_date=d0,
        extraction_end_date=end_limit,
        total_input_rows=train_df.height + internal_df.height + external_df.height,
        retained_feature_count=len(feature_names),
        retained_features=feature_names,
        sanity_check_fold_ids=[1, 6],
        outer_partitions={
            EvaluationPartition.CORE_TRAIN_VAL.value: _part_summary(
                EvaluationPartition.CORE_TRAIN_VAL.value, train_df
            ),
            EvaluationPartition.CORE_INTERNAL_TEST.value: _part_summary(
                EvaluationPartition.CORE_INTERNAL_TEST.value, internal_df
            ),
            EvaluationPartition.EXTERNAL_OOS_TEST.value: _part_summary(
                EvaluationPartition.EXTERNAL_OOS_TEST.value, external_df
            ),
        },
        cv_geometry=geometry,
        cv_folds=cv_summaries,
        overlap_verification=OverlapVerificationSummary(
            pre_filter=zero_overlap,
            post_filter=zero_overlap,
            core_vs_external_oos_shared_orgs=0,
            core_vs_external_oos_shared_repos=0,
            external_oos_lookback_origin_rows=8,
            external_oos_post_cutoff_origin_rows=max(0, external_df.height - 8),
            external_oos_biweeks_per_repo_min=len(ext_biweeks) // 2,
            external_oos_biweeks_per_repo_max=len(ext_biweeks),
            verified_zero_overlap=True,
        ),
    )
    step4_cfg.split_manifest_path.write_text(
        split_manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    xgb_params = {
        "n_estimators": 12,
        "max_depth": 4,
        "learning_rate": 0.12,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1.0,
        "reg_alpha": 1e-3,
        "reg_lambda": 1.0,
    }
    bundle = fit_frozen_model_bundle(
        train_df,
        feature_names,
        family_map,
        TargetKind.TPS,
        LearnerKind.XGBOOST,
        xgb_params,
        seed=seed,
        n_jobs=1,
    )
    save_frozen_bundle(bundle, step5_cfg.bundle_path(TargetKind.TPS, LearnerKind.XGBOOST))
    step7_cfg.step6_evaluation_manifest_path.write_text(
        json.dumps({"stub": True}, indent=2),
        encoding="utf-8",
    )

    tracked = {
        "bundle": step7_cfg.tps_xgboost_bundle_path,
        "train": step7_cfg.core_train_val_path,
        "internal": step7_cfg.core_internal_test_path,
        "external": step7_cfg.external_oos_test_path,
        "step6_manifest": step7_cfg.step6_evaluation_manifest_path,
    }
    return step7_cfg, tracked


def _collect_all_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_collect_all_keys(item))
    return keys


def test_exact_feature_and_family_additivity_and_cancellation(tmp_path: Path) -> None:
    cfg, _ = _build_synthetic_step7_project(tmp_path)
    bundle = load_frozen_bundle(cfg.tps_xgboost_bundle_path)
    train_df = pl.read_parquet(cfg.core_train_val_path)
    internal_df = pl.read_parquet(cfg.core_internal_test_path)

    train_trans = transform_features_readonly(bundle, train_df)
    eval_trans = transform_features_readonly(bundle, internal_df)
    X_bg, _, _ = sample_stratified_training_background(
        train_df,
        train_trans.X_transformed,
        background_size=20,
        seed=GLOBAL_RANDOM_SEED,
    )
    comp = compute_interventional_treeshap(
        bundle,
        eval_trans.X_transformed,
        eval_trans.y_pred,
        X_bg,
        tolerance=ADDITIVITY_TOLERANCE,
        n_jobs=1,
    )
    assert comp.max_abs_feature_additivity_error < 1e-5

    family_arrays, fam_err = compute_family_attributions(
        comp.shap_values,
        bundle.selected_feature_names,
        bundle.selected_feature_families,
        comp.phi_0,
        eval_trans.y_pred,
        tolerance=ADDITIVITY_TOLERANCE,
    )
    assert fam_err < 1e-5

    for family in FAMILY_ORDER:
        col_indices = [
            idx
            for idx, name in enumerate(bundle.selected_feature_names)
            if bundle.selected_feature_families[name] == family
        ]
        if col_indices:
            assert np.all(
                np.abs(family_arrays[family])
                <= np.sum(np.abs(comp.shap_values[:, col_indices]), axis=1) + 1e-12
            )

    opposite_shap = np.array([[0.30, -0.20, 0.10, -0.05]], dtype=np.float64)
    opp_names = ("local_a", "local_b", "temporal_a", "temporal_b")
    opp_families = {
        "local_a": FeatureFamily.LOCAL,
        "local_b": FeatureFamily.LOCAL,
        "temporal_a": FeatureFamily.TEMPORAL,
        "temporal_b": FeatureFamily.TEMPORAL,
    }
    y_dummy = np.array([0.50 + float(opposite_shap.sum())], dtype=np.float64)
    opp_fam, opp_err = compute_family_attributions(
        opposite_shap,
        opp_names,
        opp_families,
        0.50,
        y_dummy,
    )
    assert opp_err < 1e-12
    assert abs(float(opp_fam[FeatureFamily.LOCAL][0])) < 0.30 + 0.20


def test_training_only_background_isolation_and_determinism(tmp_path: Path) -> None:
    cfg, _ = _build_synthetic_step7_project(tmp_path)
    bundle = load_frozen_bundle(cfg.tps_xgboost_bundle_path)
    train_df = pl.read_parquet(cfg.core_train_val_path)
    internal_df = pl.read_parquet(cfg.core_internal_test_path)

    train_trans = transform_features_readonly(bundle, train_df)
    X_bg_1, idx_1, _ = sample_stratified_training_background(
        train_df,
        train_trans.X_transformed,
        background_size=24,
        seed=GLOBAL_RANDOM_SEED,
    )
    X_bg_2, idx_2, _ = sample_stratified_training_background(
        train_df,
        train_trans.X_transformed,
        background_size=24,
        seed=GLOBAL_RANDOM_SEED,
    )
    assert np.array_equal(idx_1, idx_2)
    assert np.array_equal(X_bg_1, X_bg_2)

    eval_trans = transform_features_readonly(bundle, internal_df)
    comp_a = compute_interventional_treeshap(
        bundle,
        eval_trans.X_transformed,
        eval_trans.y_pred,
        X_bg_1,
        n_jobs=1,
    )

    mutated_X = eval_trans.X_transformed.copy()
    mutated_X[1:, :] = mutated_X[1:, :] * -3.5 + 1.25
    mutated_y = bundle.fitted_pipeline.steps[-1][1].predict(mutated_X)
    comp_b = compute_interventional_treeshap(
        bundle,
        mutated_X,
        np.asarray(mutated_y, dtype=np.float64),
        X_bg_1,
        n_jobs=1,
    )

    assert comp_a.phi_0 == comp_b.phi_0
    assert np.array_equal(comp_a.shap_values[0], comp_b.shap_values[0])

    comp_repeat = compute_interventional_treeshap(
        bundle,
        eval_trans.X_transformed,
        eval_trans.y_pred,
        X_bg_2,
        n_jobs=1,
    )
    assert comp_a.phi_0 == comp_repeat.phi_0
    assert np.array_equal(comp_a.shap_values, comp_repeat.shap_values)


def test_xgboost_bracketed_base_score_and_upstream_immutability(tmp_path: Path) -> None:
    cfg, tracked = _build_synthetic_step7_project(tmp_path)
    pre_hashes = {key: sha256_file(path) for key, path in tracked.items()}

    bundle_before = load_frozen_bundle(cfg.tps_xgboost_bundle_path)
    booster_cfg = json.loads(bundle_before.fitted_pipeline.steps[-1][1].get_booster().save_config())
    base_score_str = booster_cfg["learner"]["learner_model_param"]["base_score"]
    assert isinstance(base_score_str, str) and base_score_str.startswith("[")

    internal_df = pl.read_parquet(cfg.core_internal_test_path)
    X_raw = internal_df.select([pl.col(c).cast(pl.Float64) for c in bundle_before.input_feature_names])
    preds_before = np.asarray(bundle_before.fitted_pipeline.predict(X_raw), dtype=np.float64)

    summary = run_step7_pipeline(cfg, dry_run=False)
    assert summary["all_inputs_immutable"] is True
    assert summary["all_additivity_checks_passed"] is True

    post_hashes = {key: sha256_file(path) for key, path in tracked.items()}
    assert pre_hashes == post_hashes

    bundle_after = load_frozen_bundle(cfg.tps_xgboost_bundle_path)
    preds_after = np.asarray(bundle_after.fitted_pipeline.predict(X_raw), dtype=np.float64)
    assert np.array_equal(preds_before, preds_after)


def test_cluster_bootstrap_ci_and_non_redundancy(tmp_path: Path) -> None:
    cfg, _ = _build_synthetic_step7_project(tmp_path)
    run_step7_pipeline(cfg, dry_run=False)

    manifest = Step7ExplanationManifest.model_validate_json(
        cfg.explanation_manifest_path.read_text(encoding="utf-8")
    )
    cluster_by_part = {rec.partition: rec for rec in manifest.cluster_bootstrap_summaries}
    assert cluster_by_part[EvaluationTestPartition.CORE_INTERNAL_TEST].cluster_unit == ClusterUnit.ORG_NAME
    assert cluster_by_part[EvaluationTestPartition.CORE_INTERNAL_TEST].fallback_triggered is False
    assert cluster_by_part[EvaluationTestPartition.EXTERNAL_OOS_TEST].cluster_unit == ClusterUnit.REPO_NAME
    assert cluster_by_part[EvaluationTestPartition.EXTERNAL_OOS_TEST].fallback_triggered is True

    fam_df = pl.read_parquet(cfg.family_importance_path)
    for partition in (
        EvaluationTestPartition.CORE_INTERNAL_TEST.value,
        EvaluationTestPartition.EXTERNAL_OOS_TEST.value,
    ):
        part_fam = fam_df.filter(pl.col("partition") == partition)
        assert (part_fam["mean_abs_phi_G"] >= 0.0).all()
        assert abs(float(part_fam["share_of_total"].sum()) - 1.0) < 1e-12
        assert (part_fam["ci95_low"] <= part_fam["ci95_high"]).all()

    forbidden_tokens = ("mae", "rmse", "mase", "skill", "wilcoxon")
    for parquet_path in (
        cfg.shap_sample_values_path,
        cfg.family_importance_path,
        cfg.feature_importance_path,
        cfg.stratified_family_importance_path,
        cfg.background_sensitivity_path,
    ):
        cols = pl.read_parquet(parquet_path).columns
        for col in cols:
            lowered = col.lower()
            assert not any(tok in lowered for tok in forbidden_tokens), col

    manifest_dict = json.loads(cfg.explanation_manifest_path.read_text(encoding="utf-8"))
    for key in _collect_all_keys(manifest_dict):
        lowered = key.lower()
        assert not any(tok in lowered for tok in forbidden_tokens), key


def test_cli_dry_run_and_artifact_creation(tmp_path: Path) -> None:
    cfg, _ = _build_synthetic_step7_project(tmp_path)
    output_paths = (
        cfg.shap_sample_values_path,
        cfg.family_importance_path,
        cfg.feature_importance_path,
        cfg.stratified_family_importance_path,
        cfg.background_sensitivity_path,
        cfg.explanation_manifest_path,
    )

    rc_dry = cli_main(
        [
            "step7",
            "--project-root",
            str(tmp_path),
            "--background-size",
            "20",
            "--bootstrap-reps",
            "25",
            "--n-jobs",
            "1",
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    for out_path in output_paths:
        assert not out_path.exists()

    rc_real = cli_main(
        [
            "step7",
            "--project-root",
            str(tmp_path),
            "--background-size",
            "20",
            "--bootstrap-reps",
            "25",
            "--n-jobs",
            "1",
        ]
    )
    assert rc_real == 0
    for out_path in output_paths:
        assert out_path.exists()

    samples_df = pl.read_parquet(cfg.shap_sample_values_path)
    assert samples_df.height > 0
    assert "phi_0" in samples_df.columns
    assert "y_pred_tps" in samples_df.columns


def test_step7_python_files_contain_zero_comments_and_zero_docstrings() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    target_files = [
        repo_root / "src" / "software_team_performance" / "cli.py",
        repo_root / "src" / "software_team_performance" / "plotting" / "plot_step7.py",
        repo_root / "tests" / "explanation" / "test_step7_explanation.py",
        *(repo_root / "src" / "software_team_performance" / "explanation").glob("*.py"),
    ]
    assert len(target_files) == 9
    for py_path in target_files:
        src = py_path.read_text(encoding="utf-8")
        with py_path.open("rb") as handle:
            for tok in tokenize.tokenize(handle.readline):
                assert tok.type != tokenize.COMMENT, f"Comment found in {py_path}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node, clean=False) is None, f"Docstring found in {py_path}"
