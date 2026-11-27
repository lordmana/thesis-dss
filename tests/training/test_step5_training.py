from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import xgboost as xgb
from sklearn.base import clone

from software_team_performance.extraction.schemas import (
    EXTRACTION_END_UTC,
    GLOBAL_RANDOM_SEED,
    PRE_CUTOFF_END_UTC,
    PartitionRole,
)
from software_team_performance.features_targets.config import FeatureFamily, TpsWeights
from software_team_performance.features_targets.schemas import (
    PAST_14D_TPS_RAW_COLUMNS,
    TARGET_TPS_RAW_COLUMNS,
    TPS_RAW_SUBMETRICS,
    Step3FeatureManifest,
)
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK, SplitRole
from software_team_performance.preparation.schemas import OverlapMetrics
from software_team_performance.splitting.config import EvaluationPartition, SlidingWindowGeometry, Step4Config
from software_team_performance.splitting.cross_validation import CalendarSlidingWindowSplit
from software_team_performance.splitting.schemas import (
    CvFoldSummaryRecord,
    OverlapVerificationSummary,
    PartitionSummaryRecord,
    Step4SplitManifest,
)
from software_team_performance.training import (
    FrozenModelBundle,
    InFoldSpearmanSelector,
    LearnerKind,
    Step5Config,
    TargetKind,
    build_estimator,
    build_model_pipeline,
    build_preprocessing_pipeline,
    fit_frozen_model_bundle,
    load_frozen_bundle,
    predict_frozen_bundle,
    prepare_cv_folds,
    prepare_fold_targets,
    run_sanity_check_phase,
    run_step5_pipeline,
    save_frozen_bundle,
    select_feature_matrix,
    tune_elasticnet_grid,
    tune_xgboost_optuna,
)


def _build_synthetic_panel_and_manifests(
    *,
    n_repos: int = 3,
    seed: int = GLOBAL_RANDOM_SEED,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, CalendarSlidingWindowSplit, Step3FeatureManifest, Step4SplitManifest]:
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
    sample_id = 0

    for repo_idx in range(n_repos):
        org_name = f"org_{repo_idx}"
        repo_name = f"{org_name}/repo_{repo_idx}"
        for bw_idx, origin_start in enumerate(biweek_starts):
            origin_end = origin_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            target_start = origin_end + timedelta(days=1)
            target_end = target_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            straddles = origin_end < cutoff <= target_end
            if straddles:
                continue

            in_train = target_end < cutoff
            split_role = SplitRole.CORE_TRAIN_VAL.value if in_train else SplitRole.CORE_INTERNAL_TEST.value
            eval_part = (
                EvaluationPartition.CORE_TRAIN_VAL.value
                if in_train
                else EvaluationPartition.CORE_INTERNAL_TEST.value
            )

            base_sig = float(rng.uniform(0.5, 5.0))
            noise = float(rng.normal(0.0, 0.25))
            latency_val: float | None = None if (bw_idx % 5 == 0) else float(rng.uniform(0.2, 24.0))
            pr_target = max(0, int(round(3.0 * base_sig + rng.uniform(0.0, 4.0))))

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
                "naive_pr_merged_14d": max(0.0, base_sig * 2.8),
                "local_mean_response_latency_hrs": latency_val,
                "local_activity_burstiness": float(np.tanh(base_sig * 0.2 + noise)),
                "global_collaboration_density": float(np.clip(base_sig * 0.12 + rng.uniform(0.0, 0.2), 0.0, 1.0)),
                "contextual_backlog_pressure": float(base_sig * 0.6 + rng.uniform(0.1, 1.0)),
                "temporal_total_events_cnt_lag_3d": float(base_sig * 10.0 + rng.uniform(0.0, 4.0)),
                "temporal_pr_merged_cnt_lag_3d": float(base_sig * 10.0 + rng.uniform(0.0, 4.0) * 0.01),
            }

            for metric_idx, metric in enumerate(TPS_RAW_SUBMETRICS):
                t_col = f"target_raw_{metric}"
                p_col = f"past_14d_raw_{metric}"
                if metric in ("closed_issues", "commits"):
                    t_val = float(max(0.0, round(base_sig * (metric_idx + 2) + rng.uniform(0.0, 3.0))))
                    p_val = float(max(0.0, round(base_sig * (metric_idx + 1.5))))
                else:
                    t_val = float(np.clip(base_sig * 0.1 + rng.uniform(0.0, 0.4), 0.0, 1.0))
                    p_val = float(np.clip(base_sig * 0.09 + rng.uniform(0.0, 0.35), 0.0, 1.0))
                row[t_col] = t_val
                row[p_col] = p_val

            sample_id += 1
            if in_train:
                train_rows.append(row)
            else:
                internal_rows.append(row)

    core_train_val_df = pl.DataFrame(train_rows)
    core_internal_df = pl.DataFrame(internal_rows)
    external_oos_df = core_internal_df.head(10).with_columns(
        pl.lit(EvaluationPartition.EXTERNAL_OOS_TEST.value).alias("evaluation_partition"),
        pl.lit(SplitRole.EXTERNAL_OOS_TEST.value).alias("target_split_role"),
        pl.lit(PartitionRole.EXTERNAL_OOS.value).alias("partition_role"),
    )

    geometry = SlidingWindowGeometry()
    splitter = CalendarSlidingWindowSplit.from_frame(core_train_val_df, geometry)

    cv_folds: list[CvFoldSummaryRecord] = []
    for fold_slice in splitter.iter_fold_slices(core_train_val_df):
        win = fold_slice.window
        tr_sub = core_train_val_df[fold_slice.train_idx.tolist()]
        pu_sub = core_train_val_df[fold_slice.purged_idx.tolist()]
        va_sub = core_train_val_df[fold_slice.val_idx.tolist()]
        cv_folds.append(
            CvFoldSummaryRecord(
                fold_id=win.fold_id,
                is_sanity_check_fold=win.fold_id in (1, 6),
                train_start_date=win.train_start,
                train_end_date=win.train_end,
                purge_start_date=win.purge_start,
                purge_end_date=win.purge_end,
                val_start_date=win.val_start,
                val_end_date=win.val_end,
                train_calendar_days=(win.train_end - win.train_start).days + 1,
                purge_calendar_days=(win.purge_end - win.purge_start).days + 1,
                val_calendar_days=(win.val_end - win.val_start).days + 1,
                n_train_rows=tr_sub.height,
                n_train_repos=int(tr_sub["repo_name"].n_unique()),
                n_train_orgs=int(tr_sub["org_name"].n_unique()),
                n_purged_rows=pu_sub.height,
                n_purged_repos=int(pu_sub["repo_name"].n_unique()) if not pu_sub.is_empty() else 0,
                n_purged_orgs=int(pu_sub["org_name"].n_unique()) if not pu_sub.is_empty() else 0,
                n_val_rows=va_sub.height,
                n_val_repos=int(va_sub["repo_name"].n_unique()),
                n_val_orgs=int(va_sub["org_name"].n_unique()),
                empirical_max_train_target_end_date=tr_sub["target_end_date"].max(),
                empirical_min_val_origin_start_date=va_sub["origin_start_date"].min(),
            )
        )

    step3_manifest = Step3FeatureManifest(
        seed=seed,
        cutoff_date=str(cutoff),
        collinearity_abs_rho=0.90,
        train_audit_rows=core_train_val_df.height,
        total_panel_rows=core_train_val_df.height + core_internal_df.height + external_oos_df.height,
        split_row_counts={
            "core_train_val": core_train_val_df.height,
            "core_internal_test": core_internal_df.height,
            "external_oos_test": external_oos_df.height,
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

    def _summarize_outer(frame: pl.DataFrame, part: EvaluationPartition) -> PartitionSummaryRecord:
        return PartitionSummaryRecord(
            partition=part.value,
            n_rows=frame.height,
            share_of_total=0.5,
            n_orgs=int(frame["org_name"].n_unique()),
            n_repos=int(frame["repo_name"].n_unique()),
            min_origin_start_date=frame["origin_start_date"].min(),
            max_origin_start_date=frame["origin_start_date"].max(),
            min_origin_date=frame["origin_date"].min(),
            max_origin_date=frame["origin_date"].max(),
            min_target_start_date=frame["target_start_date"].min(),
            max_target_start_date=frame["target_start_date"].max(),
            min_target_end_date=frame["target_end_date"].min(),
            max_target_end_date=frame["target_end_date"].max(),
        )

    split_manifest = Step4SplitManifest(
        seed=seed,
        cutoff_date=cutoff,
        extraction_start_date=date(2020, 9, 1),
        extraction_end_date=end_limit,
        total_input_rows=core_train_val_df.height + core_internal_df.height + external_oos_df.height,
        retained_feature_count=len(feature_names),
        retained_features=feature_names,
        sanity_check_fold_ids=[1, 6],
        outer_partitions={
            EvaluationPartition.CORE_TRAIN_VAL.value: _summarize_outer(
                core_train_val_df, EvaluationPartition.CORE_TRAIN_VAL
            ),
            EvaluationPartition.CORE_INTERNAL_TEST.value: _summarize_outer(
                core_internal_df, EvaluationPartition.CORE_INTERNAL_TEST
            ),
            EvaluationPartition.EXTERNAL_OOS_TEST.value: _summarize_outer(
                external_oos_df, EvaluationPartition.EXTERNAL_OOS_TEST
            ),
        },
        cv_geometry=geometry,
        cv_folds=cv_folds,
        overlap_verification=OverlapVerificationSummary(
            pre_filter=OverlapMetrics(
                train_contributors=10,
                oos_contributors=5,
                shared_contributors=0,
                jaccard_similarity=0.0,
                containment_oos=0.0,
            ),
            post_filter=OverlapMetrics(
                train_contributors=10,
                oos_contributors=5,
                shared_contributors=0,
                jaccard_similarity=0.0,
                containment_oos=0.0,
            ),
            core_vs_external_oos_shared_orgs=0,
            core_vs_external_oos_shared_repos=0,
            external_oos_lookback_origin_rows=1,
            external_oos_post_cutoff_origin_rows=9,
            external_oos_biweeks_per_repo_min=1,
            external_oos_biweeks_per_repo_max=10,
            verified_zero_overlap=True,
        ),
    )

    return core_train_val_df, core_internal_df, external_oos_df, splitter, step3_manifest, split_manifest


def test_in_fold_preprocessing_and_tps_scaling_mutation_invariance() -> None:
    core_df, _, _, splitter, step3_manifest, _ = _build_synthetic_panel_and_manifests()
    fold_slice = next(splitter.iter_fold_slices(core_df))
    train_df = core_df[fold_slice.train_idx.tolist()].with_columns(
        pl.lit(1.0, dtype=pl.Float64).alias("const_in_train_only")
    )
    val_df = core_df[fold_slice.val_idx.tolist()].with_columns(
        pl.Series(
            "const_in_train_only",
            np.linspace(0.0, 100.0, core_df[fold_slice.val_idx.tolist()].height),
            dtype=pl.Float64,
        )
    )

    feature_names = [*step3_manifest.retained_features, "const_in_train_only"]
    family_map = {**step3_manifest.feature_family_map, "const_in_train_only": FeatureFamily.TEMPORAL.value}

    mutated_val = val_df.with_columns(
        [
            pl.lit(1e9, dtype=pl.Float64).alias("local_activity_burstiness"),
            pl.lit(None, dtype=pl.Float64).alias("local_mean_response_latency_hrs"),
            pl.lit(1e9, dtype=pl.Float64).alias("target_raw_commits"),
            pl.lit(-1e9, dtype=pl.Float64).alias("target_raw_closed_issues"),
            pl.lit(1e9, dtype=pl.Float64).alias("past_14d_raw_commits"),
            pl.lit(-1e9, dtype=pl.Float64).alias("past_14d_raw_closed_issues"),
        ]
    )

    t_clean = prepare_fold_targets(train_df, val_df, TargetKind.TPS)
    t_mut = prepare_fold_targets(train_df, mutated_val, TargetKind.TPS)

    assert t_clean.tps_bounds == t_mut.tps_bounds
    assert t_clean.train_naive_mae == t_mut.train_naive_mae
    assert np.array_equal(t_clean.y_train, t_mut.y_train)
    assert t_mut.eval_pillars is not None
    assert float(t_mut.eval_pillars["tps_v"].min()) >= 0.0
    assert float(t_mut.eval_pillars["tps_v"].max()) <= 1.0
    assert float(t_mut.eval_pillars["tps_q"].min()) >= 0.0
    assert float(t_mut.eval_pillars["tps_q"].max()) <= 1.0
    assert float(t_mut.eval_pillars["tps_r"].min()) >= 0.0
    assert float(t_mut.eval_pillars["tps_r"].max()) <= 1.0
    assert np.all(np.isfinite(t_mut.y_eval))
    assert np.all(np.isfinite(t_mut.naive_eval))

    X_tr = select_feature_matrix(train_df, feature_names)
    pipe_clean = build_model_pipeline(
        feature_names,
        family_map,
        build_estimator(LearnerKind.ELASTICNET, {"alpha": 0.1, "l1_ratio": 0.5}, seed=1984),
    )
    pipe_mut = clone(pipe_clean)

    pipe_clean.fit(X_tr, t_clean.y_train)
    pipe_mut.fit(X_tr, t_mut.y_train)

    assert np.array_equal(
        pipe_clean.named_steps["median_imputer"].statistics_,
        pipe_mut.named_steps["median_imputer"].statistics_,
    )
    assert np.array_equal(
        pipe_clean.named_steps["variance_selector"].variances_,
        pipe_mut.named_steps["variance_selector"].variances_,
    )
    assert "const_in_train_only" not in list(pipe_clean[:-1].get_feature_names_out())
    assert "temporal_pr_merged_cnt_lag_3d" not in list(pipe_clean[:-1].get_feature_names_out())
    assert np.array_equal(
        pipe_clean.named_steps["collinearity_selector"].support_mask_,
        pipe_mut.named_steps["collinearity_selector"].support_mask_,
    )
    assert np.array_equal(
        pipe_clean.named_steps["scaler"].mean_,
        pipe_mut.named_steps["scaler"].mean_,
    )
    assert np.array_equal(
        pipe_clean.named_steps["scaler"].scale_,
        pipe_mut.named_steps["scaler"].scale_,
    )
    assert np.array_equal(
        pipe_clean.named_steps["regressor"].coef_,
        pipe_mut.named_steps["regressor"].coef_,
    )


def test_cached_preprocessor_matches_end_to_end_pipeline() -> None:
    core_df, _, _, splitter, step3_manifest, _ = _build_synthetic_panel_and_manifests()
    feature_names = list(step3_manifest.retained_features)
    family_map = dict(step3_manifest.feature_family_map)

    prepared_folds = prepare_cv_folds(
        core_df,
        splitter,
        feature_names,
        family_map,
        collinearity_threshold=0.90,
        weights=step3_manifest.tps_weights,
    )

    en_params = {"alpha": 0.05, "l1_ratio": 0.5}
    xgb_params = {
        "n_estimators": 30,
        "max_depth": 3,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1.0,
        "reg_alpha": 1e-3,
        "reg_lambda": 1.0,
    }

    for fold, fold_slice in zip(prepared_folds[:3], list(splitter.iter_fold_slices(core_df))[:3]):
        train_df = core_df[fold_slice.train_idx.tolist()]
        val_df = core_df[fold_slice.val_idx.tolist()]
        X_tr_df = select_feature_matrix(train_df, feature_names)
        X_va_df = select_feature_matrix(val_df, feature_names)

        for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
            tdata = fold.targets_by_kind[target_kind]
            for learner_kind, params in (
                (LearnerKind.ELASTICNET, en_params),
                (LearnerKind.XGBOOST, xgb_params),
            ):
                est_cached = build_estimator(learner_kind, params, seed=1984, n_jobs=1)
                est_cached.fit(fold.X_train_transformed, tdata.y_train)
                pred_cached = np.asarray(est_cached.predict(fold.X_val_transformed), dtype=np.float64)

                est_pipe = build_estimator(learner_kind, params, seed=1984, n_jobs=1)
                pipe = build_model_pipeline(feature_names, family_map, est_pipe)
                pipe.fit(X_tr_df, tdata.y_train)
                pred_pipe = np.asarray(pipe.predict(X_va_df), dtype=np.float64)

                assert np.allclose(pred_cached, pred_pipe, atol=1e-12)
                mae_cached = float(np.mean(np.abs(tdata.y_eval - pred_cached)))
                mae_pipe = float(np.mean(np.abs(tdata.y_eval - pred_pipe)))
                assert np.isclose(mae_cached, mae_pipe, atol=1e-12)


def test_sanity_check_fold_scope_and_non_snooping() -> None:
    core_df, _, _, splitter, step3_manifest, split_manifest = _build_synthetic_panel_and_manifests()
    report = run_sanity_check_phase(
        core_df,
        splitter,
        split_manifest,
        step3_manifest,
        config=Step5Config(n_jobs=1),
    )

    assert [f.fold_id for f in report.folds] == [1, 6]
    assert report.all_temporal_assertions_passed is True
    assert report.all_metrics_finite is True
    assert report.non_snooping_confirmed is True
    assert report.frozen_tps_weights == step3_manifest.tps_weights
    assert report.frozen_feature_count == len(step3_manifest.retained_features)

    for fold_rec in report.folds:
        for target_key in ("tps", "native_pr"):
            for learner_key in ("naive", "elasticnet", "xgboost"):
                m = fold_rec.metrics[target_key][learner_key]
                assert np.isfinite(m.mae)
                assert np.isfinite(m.rmse)
                assert np.isfinite(m.mase)
                assert np.isfinite(m.skill)
                assert np.isfinite(m.spearman_rho)


def test_deterministic_tuning_and_no_early_stopping(monkeypatch: pytest.MonkeyPatch) -> None:
    core_df, _, _, splitter, step3_manifest, _ = _build_synthetic_panel_and_manifests()
    prepared_folds = prepare_cv_folds(
        core_df,
        splitter,
        step3_manifest.retained_features,
        step3_manifest.feature_family_map,
    )

    early_stopping_values: list[int | None] = []
    orig_fit = xgb.XGBRegressor.fit

    def wrapped_fit(self: xgb.XGBRegressor, *args: Any, **kwargs: Any) -> xgb.XGBRegressor:
        early_stopping_values.append(self.early_stopping_rounds)
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(xgb.XGBRegressor, "fit", wrapped_fit)

    en_best_a, en_trials_a = tune_elasticnet_grid(prepared_folds, TargetKind.TPS, seed=1984)
    en_best_b, en_trials_b = tune_elasticnet_grid(prepared_folds, TargetKind.TPS, seed=1984)
    assert en_best_a == en_best_b
    assert en_trials_a == en_trials_b

    xgb_best_a, xgb_trials_a = tune_xgboost_optuna(
        prepared_folds,
        TargetKind.TPS,
        n_trials=3,
        seed=1984,
        n_jobs=1,
    )
    xgb_best_b, xgb_trials_b = tune_xgboost_optuna(
        prepared_folds,
        TargetKind.TPS,
        n_trials=3,
        seed=1984,
        n_jobs=1,
    )

    assert xgb_best_a == xgb_best_b
    assert [
        {k: r[k] for k in ("trial_number", "n_estimators", "max_depth", "learning_rate", "mean_val_mae")}
        for r in xgb_trials_a
    ] == [
        {k: r[k] for k in ("trial_number", "n_estimators", "max_depth", "learning_rate", "mean_val_mae")}
        for r in xgb_trials_b
    ]
    assert len(early_stopping_values) == 3 * len(prepared_folds) * 2
    assert all(val is None for val in early_stopping_values)


def test_frozen_bundle_step6_step7_readiness(tmp_path: Path) -> None:
    core_df, internal_df, _, _, step3_manifest, _ = _build_synthetic_panel_and_manifests()
    params = {
        "n_estimators": 25,
        "max_depth": 3,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1.0,
        "reg_alpha": 1e-3,
        "reg_lambda": 1.0,
    }
    bundle = fit_frozen_model_bundle(
        core_df,
        step3_manifest.retained_features,
        step3_manifest.feature_family_map,
        TargetKind.TPS,
        LearnerKind.XGBOOST,
        params,
        seed=1984,
        n_jobs=1,
    )

    bundle_file = tmp_path / "tps_xgboost_bundle.joblib"
    save_frozen_bundle(bundle, bundle_file)
    reloaded = load_frozen_bundle(bundle_file)
    assert isinstance(reloaded, FrozenModelBundle)

    mean_before = reloaded.fitted_pipeline.named_steps["scaler"].mean_.copy()
    y_true, y_pred, y_naive = predict_frozen_bundle(reloaded, internal_df)
    assert np.array_equal(mean_before, reloaded.fitted_pipeline.named_steps["scaler"].mean_)
    assert y_true.shape == (internal_df.height,)
    assert np.all(np.isfinite(y_pred))
    assert np.all(np.isfinite(y_naive))

    preproc = reloaded.fitted_pipeline[:-1]
    X_eval_df = select_feature_matrix(internal_df, reloaded.input_feature_names)
    X_transformed = np.asarray(preproc.transform(X_eval_df), dtype=np.float64)
    out_names = tuple(str(col) for col in preproc.get_feature_names_out())
    assert reloaded.selected_feature_names == out_names
    assert X_transformed.shape[1] == len(reloaded.selected_feature_names)
    assert set(reloaded.selected_feature_families.keys()) == set(reloaded.selected_feature_names)
    assert all(isinstance(v, FeatureFamily) for v in reloaded.selected_feature_families.values())

    booster = reloaded.fitted_pipeline[-1].get_booster()
    contribs = booster.predict(xgb.DMatrix(X_transformed), pred_contribs=True)
    assert contribs.shape == (internal_df.height, len(reloaded.selected_feature_names) + 1)
    assert np.allclose(contribs.sum(axis=1), y_pred, atol=1e-5)


def test_quarantine_enforcement_zero_test_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core_df, internal_df, external_df, _, step3_manifest, split_manifest = _build_synthetic_panel_and_manifests()
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    (processed_dir / "step3_feature_manifest.json").write_text(
        json.dumps(step3_manifest.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    (processed_dir / "step4_split_manifest.json").write_text(
        json.dumps(split_manifest.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    core_df.write_parquet(processed_dir / "step4_core_train_val.parquet")
    internal_df.write_parquet(processed_dir / "step4_core_internal_test.parquet")
    external_df.write_parquet(processed_dir / "step4_external_oos_test.parquet")

    import software_team_performance.splitting.quarantine as quarantine_mod

    def forbidden_locked_loader(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Quarantine violation: load_step4_locked_test_sets called in Step 5")

    monkeypatch.setattr(quarantine_mod, "load_step4_locked_test_sets", forbidden_locked_loader)

    orig_read_parquet = pl.read_parquet
    accessed_paths: list[str] = []

    def guarded_read_parquet(source: Any, *args: Any, **kwargs: Any) -> pl.DataFrame:
        src_str = str(source)
        accessed_paths.append(src_str)
        if "core_internal_test" in src_str or "external_oos_test" in src_str:
            raise AssertionError(f"Quarantine violation: attempted read of {src_str}")
        return orig_read_parquet(source, *args, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", guarded_read_parquet)

    cfg = Step5Config(project_root=tmp_path, optuna_trials=2, n_jobs=1)
    summary = run_step5_pipeline(cfg, dry_run=False)

    assert summary["dry_run"] is False
    assert all("core_internal_test" not in p and "external_oos_test" not in p for p in accessed_paths)
    assert cfg.sanity_check_report_path.exists()
    assert cfg.tuning_trials_path.exists()
    assert cfg.cv_fold_metrics_path.exists()
    assert cfg.cv_oof_predictions_path.exists()
    assert cfg.training_manifest_path.exists()
    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for learner_kind in (LearnerKind.XGBOOST, LearnerKind.ELASTICNET):
            assert cfg.bundle_path(target_kind, learner_kind).exists()
