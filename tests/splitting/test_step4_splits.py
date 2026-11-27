from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from software_team_performance.extraction.schemas import (
    EXTRACTION_END_UTC,
    GLOBAL_RANDOM_SEED,
    PRE_CUTOFF_END_UTC,
    PartitionRole,
)
from software_team_performance.features_targets.config import FeatureFamily, TpsWeights
from software_team_performance.features_targets.schemas import (
    CAS_FEATURES,
    Step3FeatureManifest,
    TARGET_TPS_RAW_COLUMNS,
    PAST_14D_TPS_RAW_COLUMNS,
)
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK, SplitRole
from software_team_performance.splitting import (
    CalendarSlidingWindowSplit,
    EvaluationPartition,
    FoldRole,
    SlidingWindowGeometry,
    Step4Config,
    Step4SplitManifest,
    build_step4_splits_in_memory,
    compute_fold_target_regime_diagnostics,
    load_step4_locked_test_sets,
    load_step4_train_cv_bundle,
    run_step4_pipeline,
)


def _make_synthetic_step3_inputs(
    *,
    n_core_repos: int = 3,
    n_oos_repos: int = 2,
    seed: int = GLOBAL_RANDOM_SEED,
) -> tuple[pl.DataFrame, Step3FeatureManifest, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    retained_features = [CAS_FEATURES[0], CAS_FEATURES[1], CAS_FEATURES[3]]
    d0 = date(2020, 9, 2)
    cutoff = PRE_CUTOFF_END_UTC.date()
    end_limit = EXTRACTION_END_UTC.date()

    rows: list[dict[str, Any]] = []
    biweek_starts: list[date] = []
    cursor = d0
    while cursor + timedelta(days=2 * DAYS_PER_BI_WEEK - 1) < end_limit:
        biweek_starts.append(cursor)
        cursor += timedelta(days=DAYS_PER_BI_WEEK)

    for repo_idx in range(n_core_repos):
        org_name = f"core_org_{repo_idx}"
        repo_name = f"{org_name}/repo_{repo_idx}"
        for bw_idx, origin_start in enumerate(biweek_starts):
            origin_end = origin_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            target_start = origin_end + timedelta(days=1)
            target_end = target_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            origin_split = (
                SplitRole.CORE_TRAIN_VAL.value if origin_end < cutoff else SplitRole.CORE_INTERNAL_TEST.value
            )
            target_split = (
                SplitRole.CORE_TRAIN_VAL.value if target_end < cutoff else SplitRole.CORE_INTERNAL_TEST.value
            )
            straddles = origin_end < cutoff <= target_end
            row: dict[str, Any] = {
                "org_name": org_name,
                "repo_name": repo_name,
                "partition_role": PartitionRole.CORE.value,
                "origin_start_date": origin_start,
                "origin_date": origin_end,
                "origin_bi_week_index": bw_idx,
                "origin_bi_week_id": f"bw_{bw_idx:03d}",
                "origin_split_role": origin_split,
                "target_start_date": target_start,
                "target_end_date": target_end,
                "target_bi_week_index": bw_idx + 1,
                "target_bi_week_id": f"bw_{bw_idx + 1:03d}",
                "target_split_role": target_split,
                "straddles_pre_cutoff": straddles,
                "target_pr_merged_next_14d": int(rng.integers(0, 20)),
                "past_14d_daily_mean_pr_merged": float(rng.uniform(0.0, 2.0)),
                "naive_pr_merged_14d": float(rng.uniform(0.0, 20.0)),
            }
            for col in TARGET_TPS_RAW_COLUMNS:
                row[col] = float(rng.uniform(0.0, 5.0))
            for col in PAST_14D_TPS_RAW_COLUMNS:
                row[col] = float(rng.uniform(0.0, 5.0))
            for feat in retained_features:
                row[feat] = float(rng.normal(0.0, 1.0))
            rows.append(row)

    oos_lookback_start = date(2024, 12, 18)
    oos_starts = [s for s in biweek_starts if s >= oos_lookback_start]
    for repo_idx in range(n_oos_repos):
        org_name = f"oos_org_{repo_idx}"
        repo_name = f"{org_name}/oos_repo_{repo_idx}"
        for bw_idx, origin_start in enumerate(oos_starts):
            origin_end = origin_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            target_start = origin_end + timedelta(days=1)
            target_end = target_start + timedelta(days=DAYS_PER_BI_WEEK - 1)
            is_lookback = origin_end < cutoff
            row = {
                "org_name": org_name,
                "repo_name": repo_name,
                "partition_role": PartitionRole.EXTERNAL_OOS.value,
                "origin_start_date": origin_start,
                "origin_date": origin_end,
                "origin_bi_week_index": bw_idx,
                "origin_bi_week_id": f"oos_bw_{bw_idx:03d}",
                "origin_split_role": (
                    SplitRole.EXTERNAL_OOS_LOOKBACK.value
                    if is_lookback
                    else SplitRole.EXTERNAL_OOS_TEST.value
                ),
                "target_start_date": target_start,
                "target_end_date": target_end,
                "target_bi_week_index": bw_idx + 1,
                "target_bi_week_id": f"oos_bw_{bw_idx + 1:03d}",
                "target_split_role": SplitRole.EXTERNAL_OOS_TEST.value,
                "straddles_pre_cutoff": is_lookback,
                "target_pr_merged_next_14d": int(rng.integers(0, 15)),
                "past_14d_daily_mean_pr_merged": float(rng.uniform(0.0, 2.0)),
                "naive_pr_merged_14d": float(rng.uniform(0.0, 15.0)),
            }
            for col in TARGET_TPS_RAW_COLUMNS:
                row[col] = float(rng.uniform(0.0, 5.0))
            for col in PAST_14D_TPS_RAW_COLUMNS:
                row[col] = float(rng.uniform(0.0, 5.0))
            for feat in retained_features:
                row[feat] = float(rng.normal(0.0, 1.0))
            rows.append(row)

    panel = pl.DataFrame(rows)
    manifest = Step3FeatureManifest(
        seed=GLOBAL_RANDOM_SEED,
        cutoff_date=cutoff.isoformat(),
        collinearity_abs_rho=0.90,
        train_audit_rows=panel.filter(
            (pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value)
            & (~pl.col("straddles_pre_cutoff"))
        ).height,
        total_panel_rows=panel.height,
        split_row_counts={
            SplitRole.CORE_TRAIN_VAL.value: panel.filter(
                (pl.col("origin_split_role") == SplitRole.CORE_TRAIN_VAL.value)
                & (~pl.col("straddles_pre_cutoff"))
            ).height,
            SplitRole.CORE_INTERNAL_TEST.value: panel.filter(
                pl.col("target_split_role") == SplitRole.CORE_INTERNAL_TEST.value
            ).height,
            SplitRole.EXTERNAL_OOS_TEST.value: panel.filter(
                pl.col("target_split_role") == SplitRole.EXTERNAL_OOS_TEST.value
            ).height,
        },
        straddling_row_count=panel.filter(pl.col("straddles_pre_cutoff")).height,
        temporal_base_columns=["total_events_cnt"],
        candidate_features=retained_features,
        retained_features=retained_features,
        dropped_features=[],
        constant_features=[],
        feature_family_map={
            retained_features[0]: FeatureFamily.LOCAL.value,
            retained_features[1]: FeatureFamily.LOCAL.value,
            retained_features[2]: FeatureFamily.GLOBAL.value,
        },
        candidate_counts_by_family={"local": 2, "global": 1, "contextual": 0, "temporal": 0},
        retained_counts_by_family={"local": 2, "global": 1, "contextual": 0, "temporal": 0},
        collinearity_clusters=[],
        tps_weights=TpsWeights(),
    )
    overlap_payload = {
        "summary": {
            "pre_filter": {
                "train_contributors": 100,
                "oos_contributors": 25,
                "shared_contributors": 3,
                "jaccard_similarity": 3 / 122,
                "containment_oos": 3 / 25,
            },
            "post_filter": {
                "train_contributors": 100,
                "oos_contributors": 22,
                "shared_contributors": 0,
                "jaccard_similarity": 0.0,
                "containment_oos": 0.0,
            },
        },
        "by_repo": [
            {
                "org_name": f"oos_org_{idx}",
                "repo_name": f"oos_org_{idx}/oos_repo_{idx}",
                "post_jaccard": 0.0,
                "post_containment_oos": 0.0,
                "kept_in_oos_panel": True,
            }
            for idx in range(n_oos_repos)
        ],
    }
    return panel, manifest, overlap_payload


def test_outer_four_way_exhaustiveness_disjointness_and_zero_oos_overlap() -> None:
    panel, manifest, overlap_payload = _make_synthetic_step3_inputs()
    artifacts = build_step4_splits_in_memory(panel, manifest, overlap_payload)

    part_frames = (
        artifacts.core_train_val,
        artifacts.purged_cutoff_boundary,
        artifacts.core_internal_test,
        artifacts.external_oos_test,
    )
    assert sum(df.height for df in part_frames) == panel.height
    id_sets = [set(df["sample_id"].to_list()) for df in part_frames]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            assert id_sets[i].isdisjoint(id_sets[j])
    assert set().union(*id_sets) == set(range(panel.height))

    core_orgs = (
        set(artifacts.core_train_val["org_name"].to_list())
        | set(artifacts.purged_cutoff_boundary["org_name"].to_list())
        | set(artifacts.core_internal_test["org_name"].to_list())
    )
    core_repos = (
        set(artifacts.core_train_val["repo_name"].to_list())
        | set(artifacts.purged_cutoff_boundary["repo_name"].to_list())
        | set(artifacts.core_internal_test["repo_name"].to_list())
    )
    oos_orgs = set(artifacts.external_oos_test["org_name"].to_list())
    oos_repos = set(artifacts.external_oos_test["repo_name"].to_list())
    assert core_orgs.isdisjoint(oos_orgs)
    assert core_repos.isdisjoint(oos_repos)
    assert artifacts.manifest.overlap_verification.post_filter.jaccard_similarity == 0.0
    assert artifacts.manifest.overlap_verification.post_filter.containment_oos == 0.0
    assert artifacts.manifest.overlap_verification.verified_zero_overlap is True


def test_cutoff_purge_2025_01_01_and_external_oos_lookback_boundary() -> None:
    panel, manifest, overlap_payload = _make_synthetic_step3_inputs()
    artifacts = build_step4_splits_in_memory(panel, manifest, overlap_payload)

    cutoff = date(2025, 1, 1)
    assert artifacts.core_train_val["target_end_date"].max() < cutoff
    assert artifacts.core_internal_test["origin_start_date"].min() >= cutoff
    assert artifacts.core_train_val.filter(pl.col("straddles_pre_cutoff")).height == 0
    assert artifacts.core_internal_test.filter(pl.col("straddles_pre_cutoff")).height == 0
    assert artifacts.purged_cutoff_boundary.filter(pl.col("straddles_pre_cutoff")).height == 3
    assert set(artifacts.purged_cutoff_boundary["origin_date"].to_list()) == {date(2024, 12, 31)}
    assert set(artifacts.purged_cutoff_boundary["target_start_date"].to_list()) == {cutoff}

    lookback_rows = artifacts.external_oos_test.filter(
        pl.col("origin_split_role") == SplitRole.EXTERNAL_OOS_LOOKBACK.value
    )
    assert lookback_rows.height == 2
    assert set(lookback_rows["origin_start_date"].to_list()) == {date(2024, 12, 18)}
    assert set(lookback_rows["origin_date"].to_list()) == {date(2024, 12, 31)}
    assert set(lookback_rows["target_start_date"].to_list()) == {date(2025, 1, 1)}
    assert set(lookback_rows["target_end_date"].to_list()) == {date(2025, 1, 14)}


def test_ten_cv_constant_calendar_width_and_intra_fold_purge() -> None:
    panel, manifest, overlap_payload = _make_synthetic_step3_inputs()
    artifacts = build_step4_splits_in_memory(panel, manifest, overlap_payload)

    splitter = artifacts.splitter
    core_tv = artifacts.core_train_val
    assert splitter.get_n_splits() == 10
    assert artifacts.manifest.sanity_check_fold_ids == [1, 6]

    fold_slices = list(splitter.iter_fold_slices(core_tv))
    assert len(fold_slices) == 10

    prev_train_start: date | None = None
    prev_val_start: date | None = None
    for fold_slice in fold_slices:
        win = fold_slice.window
        assert (win.train_end - win.train_start).days == 797
        assert (win.purge_end - win.purge_start).days == 13
        assert (win.val_end - win.val_start).days == 139
        assert win.purge_start == win.train_end + timedelta(days=1)
        assert win.val_start == win.train_end + timedelta(days=15)

        if prev_train_start is not None and prev_val_start is not None:
            assert (win.train_start - prev_train_start).days == 70
            assert (win.val_start - prev_val_start).days == 70
        prev_train_start = win.train_start
        prev_val_start = win.val_start

        assert fold_slice.train_idx.size > 0
        assert fold_slice.purged_idx.size > 0
        assert fold_slice.val_idx.size > 0
        tr_set = set(fold_slice.train_idx.tolist())
        pu_set = set(fold_slice.purged_idx.tolist())
        va_set = set(fold_slice.val_idx.tolist())
        assert tr_set.isdisjoint(va_set)
        assert tr_set.isdisjoint(pu_set)
        assert pu_set.isdisjoint(va_set)

        train_sub = core_tv[fold_slice.train_idx.tolist()]
        val_sub = core_tv[fold_slice.val_idx.tolist()]
        purged_sub = core_tv[fold_slice.purged_idx.tolist()]
        assert train_sub["target_end_date"].max() < win.purge_start
        assert val_sub["origin_start_date"].min() >= win.val_start
        assert purged_sub.filter(
            (pl.col("target_end_date") >= win.purge_start)
            & (pl.col("origin_start_date") < win.val_start)
        ).height == purged_sub.height

    assert fold_slices[0].window.train_start == date(2020, 9, 2)
    assert fold_slices[-1].window.val_end == date(2024, 12, 31)

    regime_df = compute_fold_target_regime_diagnostics(core_tv, splitter)
    assert regime_df.height == 10
    assert set(regime_df["fold_id"].to_list()) == set(range(1, 11))


def test_row_and_repo_permutation_invariance_over_calendar_splits() -> None:
    panel, manifest, overlap_payload = _make_synthetic_step3_inputs(n_core_repos=5, n_oos_repos=2)
    baseline = build_step4_splits_in_memory(panel, manifest, overlap_payload)

    shuffled_panel = panel.sample(fraction=1.0, shuffle=True, seed=GLOBAL_RANDOM_SEED)
    shuffled = build_step4_splits_in_memory(shuffled_panel, manifest, overlap_payload)

    assert baseline.core_train_val.equals(shuffled.core_train_val)
    assert baseline.core_internal_test.equals(shuffled.core_internal_test)
    assert baseline.external_oos_test.equals(shuffled.external_oos_test)
    assert baseline.purged_cutoff_boundary.equals(shuffled.purged_cutoff_boundary)
    assert baseline.cv_fold_assignments.equals(shuffled.cv_fold_assignments)

    for fold_id in range(1, 11):
        for role in (FoldRole.TRAIN.value, FoldRole.PURGED.value, FoldRole.VAL.value):
            base_keys = set(
                baseline.cv_fold_assignments.filter(
                    (pl.col("fold_id") == fold_id) & (pl.col("fold_role") == role)
                )
                .select(["org_name", "repo_name", "origin_start_date"])
                .iter_rows()
            )
            shuf_keys = set(
                shuffled.cv_fold_assignments.filter(
                    (pl.col("fold_id") == fold_id) & (pl.col("fold_role") == role)
                )
                .select(["org_name", "repo_name", "origin_start_date"])
                .iter_rows()
            )
            assert base_keys == shuf_keys


def test_sklearn_base_cross_validator_clone_and_pipeline_gridsearch() -> None:
    panel, manifest, overlap_payload = _make_synthetic_step3_inputs(n_core_repos=3, n_oos_repos=1)
    artifacts = build_step4_splits_in_memory(panel, manifest, overlap_payload)

    core_tv = artifacts.core_train_val
    splitter = artifacts.splitter
    cloned = clone(splitter)
    assert cloned.get_n_splits() == 10

    feature_cols = manifest.retained_features
    X = core_tv.select(feature_cols).to_numpy().astype(np.float64)
    y = core_tv["target_pr_merged_next_14d"].to_numpy().astype(np.float64)
    X[0, 0] = np.nan

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", ElasticNet(random_state=GLOBAL_RANDOM_SEED, max_iter=2000)),
        ]
    )
    search = GridSearchCV(
        estimator=pipe,
        param_grid={"model__alpha": [0.1, 1.0], "model__l1_ratio": [0.2, 0.8]},
        cv=cloned,
        scoring="neg_mean_absolute_error",
    )
    search.fit(X, y)
    assert np.isfinite(search.best_score_)
    assert search.cv_results_["mean_test_score"].shape == (4,)


def test_quarantine_guard_and_step4_roundtrip_io(tmp_path: Path) -> None:
    panel, manifest, overlap_payload = _make_synthetic_step3_inputs()
    cfg = Step4Config(project_root=tmp_path)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(cfg.step3_modeling_panel_path)
    cfg.step3_feature_manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    cfg.step2_overlap_audit_path.write_text(
        json.dumps(overlap_payload),
        encoding="utf-8",
    )

    dry_summary = run_step4_pipeline(cfg, dry_run=True)
    assert dry_summary["dry_run"] is True
    assert not cfg.split_manifest_path.exists()

    summary = run_step4_pipeline(cfg, dry_run=False)
    assert summary["dry_run"] is False
    assert cfg.core_train_val_path.exists()
    assert cfg.core_internal_test_path.exists()
    assert cfg.external_oos_test_path.exists()
    assert cfg.purged_cutoff_boundary_path.exists()
    assert cfg.cv_fold_assignments_path.exists()
    assert cfg.split_manifest_path.exists()

    train_df, loaded_splitter, loaded_manifest = load_step4_train_cv_bundle(tmp_path)
    assert train_df.height == summary["core_train_val_rows"]
    assert loaded_splitter.get_n_splits() == 10
    assert loaded_manifest.sanity_check_fold_ids == [1, 6]

    with pytest.raises(PermissionError, match="quarantined"):
        load_step4_locked_test_sets(tmp_path)

    with pytest.raises(PermissionError, match="quarantined"):
        load_step4_locked_test_sets(tmp_path, unlock_for_readonly_eval=False)

    locked = load_step4_locked_test_sets(tmp_path, unlock_for_readonly_eval=True)
    assert locked.core_internal_test.height == summary["outer_row_counts"][EvaluationPartition.CORE_INTERNAL_TEST.value]
    assert locked.external_oos_test.height == summary["outer_row_counts"][EvaluationPartition.EXTERNAL_OOS_TEST.value]


def test_geometry_validation_rejects_inconsistent_calendar_span() -> None:
    with pytest.raises(ValueError, match="Sliding window geometry consumes"):
        SlidingWindowGeometry(
            n_splits=10,
            train_biweeks=50,
            purge_biweeks=1,
            val_biweeks=10,
            step_biweeks=5,
        )


def test_real_step4_artifacts_match_thesis_contract_when_present() -> None:
    project_root = Path(__file__).resolve().parents[2]
    cfg = Step4Config(project_root=project_root)
    if not cfg.split_manifest_path.exists():
        pytest.skip("Step 4 artifacts not generated on disk")

    manifest = Step4SplitManifest.model_validate_json(
        cfg.split_manifest_path.read_text(encoding="utf-8")
    )
    step3_manifest = Step3FeatureManifest.model_validate_json(
        cfg.step3_feature_manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.seed == 1984
    assert manifest.total_input_rows == 66_261
    assert manifest.retained_feature_count == len(step3_manifest.retained_features)
    assert manifest.retained_features == step3_manifest.retained_features
    assert manifest.sanity_check_fold_ids == [1, 6]
    assert manifest.outer_partitions[EvaluationPartition.CORE_TRAIN_VAL.value].n_rows == 55_715
    assert manifest.outer_partitions[EvaluationPartition.PURGED_CUTOFF_BOUNDARY.value].n_rows == 412
    assert manifest.outer_partitions[EvaluationPartition.CORE_INTERNAL_TEST.value].n_rows == 9_108
    assert manifest.outer_partitions[EvaluationPartition.EXTERNAL_OOS_TEST.value].n_rows == 1_026
    assert manifest.overlap_verification.post_filter.jaccard_similarity == 0.0
    assert manifest.overlap_verification.post_filter.containment_oos == 0.0
    assert len(manifest.cv_folds) == 10
    assert manifest.cv_folds[0].train_start_date == date(2020, 9, 2)
    assert manifest.cv_folds[-1].val_end_date == date(2024, 12, 31)

    train_df, splitter, _ = load_step4_train_cv_bundle(project_root)
    assert train_df.height == 55_715
    assert splitter.get_n_splits() == 10
    regime_df = compute_fold_target_regime_diagnostics(train_df, splitter)
    fold10_val_med = regime_df.filter(pl.col("fold_id") == 10)["pr_val_median"][0]
    assert fold10_val_med > 0.0

    with pytest.raises(PermissionError):
        load_step4_locked_test_sets(project_root)
