from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from typing import Any, Mapping, Sequence

import numpy as np
import optuna
import polars as pl
from sklearn.linear_model import ElasticNet
from xgboost import XGBRegressor

from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import TpsWeights
from software_team_performance.features_targets.schemas import (
    TPS_RAW_SUBMETRICS,
    Step3FeatureManifest,
)
from software_team_performance.splitting.cross_validation import CalendarSlidingWindowSplit
from software_team_performance.splitting.schemas import Step4SplitManifest
from software_team_performance.training.config import (
    DEFAULT_COLLINEARITY_THRESHOLD,
    ELASTICNET_ALPHA_GRID,
    ELASTICNET_L1_RATIO_GRID,
    ELASTICNET_MAX_ITER,
    ELASTICNET_TOL,
    SANITY_ELASTICNET_PARAMS,
    SANITY_XGBOOST_PARAMS,
    LearnerKind,
    Step5Config,
    TargetKind,
)
from software_team_performance.training.preprocessing import (
    build_model_pipeline,
    build_preprocessing_pipeline,
    count_features_by_family,
    select_feature_matrix,
)
from software_team_performance.training.schemas import (
    PillarQuantileSummary,
    RegressionMetrics,
    SanityCheckFoldRecord,
    Step5SanityCheckReport,
    SubmetricSparsityRecord,
    TargetLearnerCvSummary,
)
from software_team_performance.training.targets import (
    FoldTargetData,
    compute_metric_summary,
    compute_regression_metrics,
    prepare_fold_targets,
)


@dataclass(frozen=True, slots=True)
class PreparedCvFold:
    fold_id: int
    n_train_rows: int
    n_val_rows: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    X_train_transformed: np.ndarray
    X_val_transformed: np.ndarray
    selected_features: tuple[str, ...]
    selected_counts_by_family: dict[str, int]
    targets_by_kind: dict[TargetKind, FoldTargetData]


def build_estimator(
    learner_kind: LearnerKind,
    params: Mapping[str, Any],
    *,
    seed: int = GLOBAL_RANDOM_SEED,
    n_jobs: int = -1,
) -> ElasticNet | XGBRegressor:
    if learner_kind == LearnerKind.ELASTICNET:
        return ElasticNet(
            alpha=float(params["alpha"]),
            l1_ratio=float(params["l1_ratio"]),
            max_iter=ELASTICNET_MAX_ITER,
            tol=ELASTICNET_TOL,
            random_state=seed,
        )
    if learner_kind == LearnerKind.XGBOOST:
        return XGBRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            min_child_weight=float(params.get("min_child_weight", 1.0)),
            reg_alpha=float(params.get("reg_alpha", 0.0)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            objective="reg:absoluteerror",
            tree_method="hist",
            random_state=seed,
            early_stopping_rounds=None,
            n_jobs=n_jobs,
        )
    raise ValueError(f"Estimator not applicable for LearnerKind: {learner_kind}")


def prepare_cv_folds(
    core_train_val_df: pl.DataFrame,
    splitter: CalendarSlidingWindowSplit,
    feature_names: Sequence[str],
    family_map: Mapping[str, str],
    *,
    collinearity_threshold: float = DEFAULT_COLLINEARITY_THRESHOLD,
    weights: TpsWeights = TpsWeights(),
) -> list[PreparedCvFold]:
    prepared: list[PreparedCvFold] = []
    for fold_slice in splitter.iter_fold_slices(core_train_val_df):
        train_df = core_train_val_df[fold_slice.train_idx.tolist()]
        val_df = core_train_val_df[fold_slice.val_idx.tolist()]

        preproc = build_preprocessing_pipeline(
            feature_names,
            family_map,
            collinearity_threshold=collinearity_threshold,
        )
        X_train_df = select_feature_matrix(train_df, feature_names)
        X_val_df = select_feature_matrix(val_df, feature_names)
        X_train_t = np.asarray(preproc.fit_transform(X_train_df), dtype=np.float64)
        X_val_t = np.asarray(preproc.transform(X_val_df), dtype=np.float64)

        selected_features = tuple(str(name) for name in preproc.get_feature_names_out())
        selected_counts = count_features_by_family(selected_features, family_map)

        targets_by_kind = {
            TargetKind.TPS: prepare_fold_targets(
                train_df,
                val_df,
                TargetKind.TPS,
                weights=weights,
            ),
            TargetKind.NATIVE_PR: prepare_fold_targets(
                train_df,
                val_df,
                TargetKind.NATIVE_PR,
                weights=weights,
            ),
        }

        prepared.append(
            PreparedCvFold(
                fold_id=fold_slice.window.fold_id,
                n_train_rows=train_df.height,
                n_val_rows=val_df.height,
                train_indices=fold_slice.train_idx,
                val_indices=fold_slice.val_idx,
                X_train_transformed=X_train_t,
                X_val_transformed=X_val_t,
                selected_features=selected_features,
                selected_counts_by_family=selected_counts,
                targets_by_kind=targets_by_kind,
            )
        )
    return prepared


def run_sanity_check_phase(
    core_train_val_df: pl.DataFrame,
    splitter: CalendarSlidingWindowSplit,
    split_manifest: Step4SplitManifest,
    step3_manifest: Step3FeatureManifest,
    *,
    config: Step5Config = Step5Config(),
) -> Step5SanityCheckReport:
    sanity_ids = sorted(set(split_manifest.sanity_check_fold_ids))
    sanity_set = set(sanity_ids)
    feature_names = list(step3_manifest.retained_features)
    family_map = dict(step3_manifest.feature_family_map)

    fold_records: list[SanityCheckFoldRecord] = []
    for fold_slice in splitter.iter_fold_slices(core_train_val_df):
        win = fold_slice.window
        if win.fold_id not in sanity_set:
            continue

        train_df = core_train_val_df[fold_slice.train_idx.tolist()]
        val_df = core_train_val_df[fold_slice.val_idx.tolist()]

        max_train_target_end = train_df["target_end_date"].max()
        min_val_origin_start = val_df["origin_start_date"].min()
        temporal_ok = bool(
            max_train_target_end is not None
            and min_val_origin_start is not None
            and max_train_target_end < win.purge_start
            and min_val_origin_start >= win.val_start
        )
        if not temporal_ok:
            raise AssertionError(
                f"Temporal alignment violated on sanity fold {win.fold_id}"
            )

        tps_data = prepare_fold_targets(
            train_df,
            val_df,
            TargetKind.TPS,
            weights=config.tps_weights,
        )
        pr_data = prepare_fold_targets(
            train_df,
            val_df,
            TargetKind.NATIVE_PR,
            weights=config.tps_weights,
        )
        if tps_data.tps_bounds is None or tps_data.train_pillars is None or tps_data.eval_pillars is None:
            raise AssertionError("TPS target preparation failed to populate bounds and pillars")

        submetric_audits: list[SubmetricSparsityRecord] = []
        for metric in TPS_RAW_SUBMETRICS:
            col = f"target_raw_{metric}"
            tr_arr = train_df[col].cast(pl.Float64).to_numpy()
            va_arr = val_df[col].cast(pl.Float64).to_numpy()
            lo = tps_data.tps_bounds.mins[metric]
            hi = tps_data.tps_bounds.maxs[metric]
            clip_low = va_arr < lo
            clip_high = va_arr > hi
            submetric_audits.append(
                SubmetricSparsityRecord(
                    submetric=metric,
                    train_zero_rate=float(np.mean(tr_arr == 0.0)),
                    val_zero_rate=float(np.mean(va_arr == 0.0)),
                    bound_min=lo,
                    bound_max=hi,
                    val_clipped_low_rate=float(np.mean(clip_low)),
                    val_clipped_high_rate=float(np.mean(clip_high)),
                    val_clipped_any_rate=float(np.mean(clip_low | clip_high)),
                )
            )

        pillar_summaries: list[PillarQuantileSummary] = []
        for pillar_col in ("tps_v", "tps_q", "tps_r", "tps"):
            tr_p = tps_data.train_pillars[pillar_col].to_numpy()
            va_p = tps_data.eval_pillars[pillar_col].to_numpy()
            tr_q = np.percentile(tr_p, [50.0, 95.0, 99.0])
            va_q = np.percentile(va_p, [50.0, 95.0, 99.0])
            pillar_summaries.append(
                PillarQuantileSummary(
                    pillar=pillar_col,
                    train_p50=float(tr_q[0]),
                    train_p95=float(tr_q[1]),
                    train_p99=float(tr_q[2]),
                    val_p50=float(va_q[0]),
                    val_p95=float(va_q[1]),
                    val_p99=float(va_q[2]),
                )
            )

        X_train_df = select_feature_matrix(train_df, feature_names)
        X_val_df = select_feature_matrix(val_df, feature_names)

        metrics_by_target: dict[str, dict[str, RegressionMetrics]] = {}
        selected_count = 0
        selected_by_family: dict[str, int] = {}
        all_finite = True

        for target_kind, target_data in (
            (TargetKind.TPS, tps_data),
            (TargetKind.NATIVE_PR, pr_data),
        ):
            target_metrics: dict[str, RegressionMetrics] = {}
            target_metrics[LearnerKind.NAIVE.value] = compute_regression_metrics(
                target_data.y_eval,
                target_data.naive_eval,
                target_data.naive_eval,
                target_data.train_naive_mae,
            )

            for learner_kind, params in (
                (LearnerKind.ELASTICNET, SANITY_ELASTICNET_PARAMS),
                (LearnerKind.XGBOOST, SANITY_XGBOOST_PARAMS),
            ):
                est = build_estimator(
                    learner_kind,
                    params,
                    seed=config.seed,
                    n_jobs=config.n_jobs,
                )
                pipe = build_model_pipeline(
                    feature_names,
                    family_map,
                    est,
                    collinearity_threshold=config.collinearity_threshold,
                )
                pipe.fit(X_train_df, target_data.y_train)
                preds = np.asarray(pipe.predict(X_val_df), dtype=np.float64)
                if not np.all(np.isfinite(preds)):
                    all_finite = False
                reg_metrics = compute_regression_metrics(
                    target_data.y_eval,
                    preds,
                    target_data.naive_eval,
                    target_data.train_naive_mae,
                )
                vals = (
                    reg_metrics.mae,
                    reg_metrics.rmse,
                    reg_metrics.mase,
                    reg_metrics.skill,
                    reg_metrics.spearman_rho,
                )
                if not all(np.isfinite(v) for v in vals):
                    all_finite = False
                target_metrics[learner_kind.value] = reg_metrics

                if target_kind == TargetKind.TPS and learner_kind == LearnerKind.ELASTICNET:
                    sel = [str(c) for c in pipe[:-1].get_feature_names_out()]
                    selected_count = len(sel)
                    selected_by_family = count_features_by_family(sel, family_map)

            metrics_by_target[target_kind.value] = target_metrics

        if not all_finite:
            raise AssertionError(f"Non-finite metrics or predictions on sanity fold {win.fold_id}")

        fold_records.append(
            SanityCheckFoldRecord(
                fold_id=win.fold_id,
                train_start_date=win.train_start,
                train_end_date=win.train_end,
                purge_start_date=win.purge_start,
                val_start_date=win.val_start,
                val_end_date=win.val_end,
                n_train_rows=train_df.height,
                n_val_rows=val_df.height,
                empirical_max_train_target_end_date=max_train_target_end,
                empirical_min_val_origin_start_date=min_val_origin_start,
                temporal_alignment_passed=temporal_ok,
                tps_bounds=tps_data.tps_bounds,
                submetric_audits=submetric_audits,
                pillar_summaries=pillar_summaries,
                train_naive_mae_tps=tps_data.train_naive_mae,
                train_naive_mae_pr=pr_data.train_naive_mae,
                selected_feature_count=selected_count,
                selected_counts_by_family=selected_by_family,
                metrics=metrics_by_target,
                all_metrics_finite=all_finite,
            )
        )

    return Step5SanityCheckReport(
        seed=config.seed,
        sanity_check_fold_ids=sanity_ids,
        frozen_tps_weights=config.tps_weights,
        frozen_feature_count=len(feature_names),
        non_snooping_confirmed=True,
        all_temporal_assertions_passed=all(r.temporal_alignment_passed for r in fold_records),
        all_metrics_finite=all(r.all_metrics_finite for r in fold_records),
        folds=sorted(fold_records, key=lambda r: r.fold_id),
    )


def _make_trial_record(
    *,
    target_kind: TargetKind,
    learner_kind: LearnerKind,
    trial_number: int,
    params: Mapping[str, Any],
    fold_maes: Sequence[float],
    fold_mases: Sequence[float],
    is_best: bool = False,
) -> dict[str, Any]:
    mae_summary = compute_metric_summary(fold_maes)
    return {
        "target_kind": target_kind.value,
        "learner_kind": learner_kind.value,
        "trial_number": int(trial_number),
        "alpha": float(params["alpha"]) if "alpha" in params else None,
        "l1_ratio": float(params["l1_ratio"]) if "l1_ratio" in params else None,
        "n_estimators": int(params["n_estimators"]) if "n_estimators" in params else None,
        "max_depth": int(params["max_depth"]) if "max_depth" in params else None,
        "learning_rate": float(params["learning_rate"]) if "learning_rate" in params else None,
        "subsample": float(params["subsample"]) if "subsample" in params else None,
        "colsample_bytree": float(params["colsample_bytree"]) if "colsample_bytree" in params else None,
        "min_child_weight": float(params["min_child_weight"]) if "min_child_weight" in params else None,
        "reg_alpha": float(params["reg_alpha"]) if "reg_alpha" in params else None,
        "reg_lambda": float(params["reg_lambda"]) if "reg_lambda" in params else None,
        "mean_val_mae": mae_summary.mean,
        "std_val_mae": mae_summary.std,
        "iqr_val_mae": mae_summary.iqr,
        "mean_val_mase": float(np.mean(fold_mases)),
        "fold_val_maes": [float(v) for v in fold_maes],
        "is_best": bool(is_best),
    }


def tune_elasticnet_grid(
    prepared_folds: Sequence[PreparedCvFold],
    target_kind: TargetKind,
    *,
    seed: int = GLOBAL_RANDOM_SEED,
    alpha_grid: Sequence[float] = ELASTICNET_ALPHA_GRID,
    l1_ratio_grid: Sequence[float] = ELASTICNET_L1_RATIO_GRID,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidates: list[tuple[tuple[float, float, float], dict[str, Any], list[float], list[float]]] = []
    trial_num = 0
    for alpha in alpha_grid:
        for l1_ratio in l1_ratio_grid:
            params = {"alpha": float(alpha), "l1_ratio": float(l1_ratio)}
            fold_maes: list[float] = []
            fold_mases: list[float] = []
            for fold in prepared_folds:
                tdata = fold.targets_by_kind[target_kind]
                est = build_estimator(LearnerKind.ELASTICNET, params, seed=seed, n_jobs=1)
                est.fit(fold.X_train_transformed, tdata.y_train)
                preds = np.asarray(est.predict(fold.X_val_transformed), dtype=np.float64)
                mae = float(np.mean(np.abs(tdata.y_eval - preds)))
                mase = float(mae / tdata.train_naive_mae) if tdata.train_naive_mae > 0.0 else float("nan")
                fold_maes.append(mae)
                fold_mases.append(mase)
            mean_mae = float(np.mean(fold_maes))
            tie_key = (mean_mae, -float(alpha), -float(l1_ratio))
            candidates.append((tie_key, params, fold_maes, fold_mases))
            trial_num += 1

    best_idx = min(range(len(candidates)), key=lambda idx: candidates[idx][0])
    winning_params = dict(candidates[best_idx][1])
    records = [
        _make_trial_record(
            target_kind=target_kind,
            learner_kind=LearnerKind.ELASTICNET,
            trial_number=idx,
            params=params,
            fold_maes=fold_maes,
            fold_mases=fold_mases,
            is_best=(idx == best_idx),
        )
        for idx, (_, params, fold_maes, fold_mases) in enumerate(candidates)
    ]
    return winning_params, records


def _suggest_xgboost_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": int(trial.suggest_int("n_estimators", 100, 800, step=50)),
        "max_depth": int(trial.suggest_int("max_depth", 3, 8)),
        "learning_rate": float(trial.suggest_float("learning_rate", 0.01, 0.20, log=True)),
        "subsample": float(trial.suggest_float("subsample", 0.60, 1.00)),
        "colsample_bytree": float(trial.suggest_float("colsample_bytree", 0.50, 1.00)),
        "min_child_weight": float(trial.suggest_float("min_child_weight", 1.0, 50.0, log=True)),
        "reg_alpha": float(trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True)),
        "reg_lambda": float(trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True)),
    }


def tune_xgboost_optuna(
    prepared_folds: Sequence[PreparedCvFold],
    target_kind: TargetKind,
    *,
    n_trials: int = 50,
    seed: int = GLOBAL_RANDOM_SEED,
    n_jobs: int = -1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    trial_artifacts: list[tuple[int, dict[str, Any], list[float], list[float]]] = []
    cpu_count = os.cpu_count() or 1
    fold_workers = (
        1
        if n_jobs == 1
        else min(len(prepared_folds), cpu_count if n_jobs < 0 else max(1, n_jobs))
    )

    def _fit_one_fold(
        fold: PreparedCvFold,
        params: Mapping[str, Any],
    ) -> tuple[float, float]:
        tdata = fold.targets_by_kind[target_kind]
        est = build_estimator(LearnerKind.XGBOOST, params, seed=seed, n_jobs=1)
        if est.early_stopping_rounds is not None:
            raise AssertionError("early_stopping_rounds must remain None during Step 5 tuning")
        est.fit(fold.X_train_transformed, tdata.y_train)
        preds = np.asarray(est.predict(fold.X_val_transformed), dtype=np.float64)
        mae = float(np.mean(np.abs(tdata.y_eval - preds)))
        mase = float(mae / tdata.train_naive_mae) if tdata.train_naive_mae > 0.0 else float("nan")
        return mae, mase

    def _run_with_executor(executor: ThreadPoolExecutor | None) -> None:
        def objective(trial: optuna.Trial) -> float:
            params = _suggest_xgboost_params(trial)
            if executor is None:
                fold_results = [_fit_one_fold(fold, params) for fold in prepared_folds]
            else:
                fold_results = list(
                    executor.map(lambda fold: _fit_one_fold(fold, params), prepared_folds)
                )
            fold_maes = [item[0] for item in fold_results]
            fold_mases = [item[1] for item in fold_results]
            trial_artifacts.append((trial.number, params, fold_maes, fold_mases))
            return float(np.mean(fold_maes))

        study.optimize(objective, n_trials=n_trials, n_jobs=1)

    if fold_workers > 1:
        with ThreadPoolExecutor(max_workers=fold_workers) as executor:
            _run_with_executor(executor)
    else:
        _run_with_executor(None)
    best_trial_num = int(study.best_trial.number)
    winning_params = dict(study.best_trial.params)

    records = [
        _make_trial_record(
            target_kind=target_kind,
            learner_kind=LearnerKind.XGBOOST,
            trial_number=trial_num,
            params=params,
            fold_maes=fold_maes,
            fold_mases=fold_mases,
            is_best=(trial_num == best_trial_num),
        )
        for trial_num, params, fold_maes, fold_mases in trial_artifacts
    ]
    return winning_params, records


def evaluate_winning_cv_models(
    core_train_val_df: pl.DataFrame,
    prepared_folds: Sequence[PreparedCvFold],
    winning_params: Mapping[tuple[TargetKind, LearnerKind], Mapping[str, Any]],
    *,
    seed: int = GLOBAL_RANDOM_SEED,
    n_jobs: int = -1,
) -> tuple[pl.DataFrame, pl.DataFrame, list[TargetLearnerCvSummary]]:
    metric_rows: list[dict[str, Any]] = []
    oof_frames: list[pl.DataFrame] = []

    for fold in prepared_folds:
        val_meta = core_train_val_df[fold.val_indices.tolist()].select(
            [
                pl.lit(fold.fold_id, dtype=pl.Int64).alias("fold_id"),
                pl.col("cv_row_idx").cast(pl.Int64),
                pl.col("sample_id").cast(pl.Int64),
                pl.col("org_name").cast(pl.String),
                pl.col("repo_name").cast(pl.String),
                pl.col("origin_start_date").cast(pl.Date),
                pl.col("target_end_date").cast(pl.Date),
            ]
        )

        for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
            tdata = fold.targets_by_kind[target_kind]
            preds_by_learner: dict[LearnerKind, np.ndarray] = {
                LearnerKind.NAIVE: tdata.naive_eval,
            }

            for learner_kind in (LearnerKind.ELASTICNET, LearnerKind.XGBOOST):
                params = winning_params[(target_kind, learner_kind)]
                est = build_estimator(learner_kind, params, seed=seed, n_jobs=n_jobs)
                est.fit(fold.X_train_transformed, tdata.y_train)
                preds_by_learner[learner_kind] = np.asarray(
                    est.predict(fold.X_val_transformed),
                    dtype=np.float64,
                )

            for learner_kind in (LearnerKind.NAIVE, LearnerKind.ELASTICNET, LearnerKind.XGBOOST):
                reg_m = compute_regression_metrics(
                    tdata.y_eval,
                    preds_by_learner[learner_kind],
                    tdata.naive_eval,
                    tdata.train_naive_mae,
                )
                metric_rows.append(
                    {
                        "fold_id": fold.fold_id,
                        "target_kind": target_kind.value,
                        "learner_kind": learner_kind.value,
                        "n_train_rows": fold.n_train_rows,
                        "n_val_rows": fold.n_val_rows,
                        "selected_feature_count": len(fold.selected_features),
                        "selected_local_count": fold.selected_counts_by_family["local"],
                        "selected_global_count": fold.selected_counts_by_family["global"],
                        "selected_contextual_count": fold.selected_counts_by_family["contextual"],
                        "selected_temporal_count": fold.selected_counts_by_family["temporal"],
                        "train_naive_mae": tdata.train_naive_mae,
                        "mae_val": reg_m.mae,
                        "rmse_val": reg_m.rmse,
                        "mase_val": reg_m.mase,
                        "skill_val": reg_m.skill,
                        "spearman_rho_val": reg_m.spearman_rho,
                    }
                )

            oof_frames.append(
                val_meta.with_columns(
                    pl.lit(target_kind.value, dtype=pl.String).alias("target_kind"),
                    pl.Series("y_true", tdata.y_eval, dtype=pl.Float64),
                    pl.Series("y_pred_naive", preds_by_learner[LearnerKind.NAIVE], dtype=pl.Float64),
                    pl.Series("y_pred_elasticnet", preds_by_learner[LearnerKind.ELASTICNET], dtype=pl.Float64),
                    pl.Series("y_pred_xgboost", preds_by_learner[LearnerKind.XGBOOST], dtype=pl.Float64),
                )
            )

    cv_fold_metrics_df = pl.DataFrame(metric_rows).sort(["target_kind", "learner_kind", "fold_id"])
    cv_oof_predictions_df = pl.concat(oof_frames, how="vertical").sort(
        ["target_kind", "fold_id", "cv_row_idx"]
    )

    summaries: list[TargetLearnerCvSummary] = []
    sel_counts = [len(f.selected_features) for f in prepared_folds]
    sel_min = min(sel_counts)
    sel_max = max(sel_counts)

    for target_kind in (TargetKind.TPS, TargetKind.NATIVE_PR):
        for learner_kind in (LearnerKind.NAIVE, LearnerKind.ELASTICNET, LearnerKind.XGBOOST):
            sub = cv_fold_metrics_df.filter(
                (pl.col("target_kind") == target_kind.value)
                & (pl.col("learner_kind") == learner_kind.value)
            ).sort("fold_id")
            hp = (
                dict(winning_params[(target_kind, learner_kind)])
                if learner_kind != LearnerKind.NAIVE
                else {}
            )
            summaries.append(
                TargetLearnerCvSummary(
                    target_kind=target_kind,
                    learner_kind=learner_kind,
                    winning_hyperparameters=hp,
                    mae=compute_metric_summary(sub["mae_val"].to_list()),
                    rmse=compute_metric_summary(sub["rmse_val"].to_list()),
                    mase=compute_metric_summary(sub["mase_val"].to_list()),
                    skill=compute_metric_summary(sub["skill_val"].to_list()),
                    spearman_rho=compute_metric_summary(sub["spearman_rho_val"].to_list()),
                    selected_feature_count_min=sel_min,
                    selected_feature_count_max=sel_max,
                )
            )

    return cv_fold_metrics_df, cv_oof_predictions_df, summaries
