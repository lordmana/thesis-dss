from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

from software_team_performance.features_targets.cas_features import (
    extract_all_repo_targets_and_cas,
)
from software_team_performance.features_targets.collinearity import (
    run_iteration2_collinearity_audit,
)
from software_team_performance.features_targets.config import FeatureFamily, Step3Config
from software_team_performance.features_targets.schemas import (
    CAS_FEATURE_FAMILIES,
    CAS_FEATURES,
    CONTEXTUAL_FEATURES,
    FeatureSpec,
    GLOBAL_FEATURES,
    LOCAL_FEATURES,
    SPINE_METADATA_SCHEMA,
    Step3FeatureManifest,
    TARGET_AND_BASELINE_SCHEMA,
    build_temporal_feature_names,
    build_tps_submetric_specs,
)
from software_team_performance.features_targets.spine import build_biweek_forecast_spine
from software_team_performance.features_targets.temporal import (
    build_causal_temporal_features,
    resolve_temporal_base_columns,
)
from software_team_performance.preparation.eda import (
    CollinearityAuditResult,
    load_pruned_schema_artifact,
)
from software_team_performance.preparation.schemas import Step2PrunedSchemaArtifact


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


def _build_feature_specs(
    candidate_features: Sequence[str],
    retained_set: set[str],
    feature_family_map: dict[str, FeatureFamily],
    temporal_base_columns: Sequence[str],
) -> list[FeatureSpec]:
    cas_descriptions: dict[str, tuple[str, str]] = {
        "local_mean_response_latency_hrs": (
            "[t-13d, t] (opened tracked <= t)",
            "Mean hours from PR/issue creation to first non-author human reply in [t-13d, t]",
        ),
        "local_activity_burstiness": (
            "[t-13d, t]",
            "(sigma_dt - mu_dt) / (sigma_dt + mu_dt) on sorted inter-event timestamps",
        ),
        "local_review_reciprocity": (
            "[t-13d, t]",
            "nx.overall_reciprocity on directed non-self human review DiGraph",
        ),
        "global_collaboration_density": (
            "[t-13d, t]",
            "nx.density on undirected PR/issue thread co-participation Graph",
        ),
        "global_degree_centralization": (
            "[t-13d, t]",
            "Freeman degree centralization sum(d_max - d_v) / ((|V|-1)(|V|-2))",
        ),
        "global_max_betweenness_centrality": (
            "[t-13d, t]",
            "max_v nx.betweenness_centrality(G, normalized=True)",
        ),
        "global_comment_gini": (
            "[t-13d, t]",
            "Gini coefficient of comment/review event counts across active commenters",
        ),
        "contextual_newcomer_retention_28d": (
            "Cohort [t-41d, t-14d] retained in [t-13d, t]",
            "|first_seen_in_[t-41d,t-14d] intersect active_[t-13d,t]| / |cohort|",
        ),
        "contextual_backlog_pressure": (
            "[t-13d, t]",
            "(pr_opened_14d + issue_opened_14d) / (pr_closed_14d + issue_closed_14d + 1.0)",
        ),
        "contextual_newcomer_ratio": (
            "[t-13d, t] (first seen <= t)",
            "|first_seen_in_[t-13d,t]| / |active_[t-13d,t]|",
        ),
    }

    specs: list[FeatureSpec] = []
    base_lookup = sorted(temporal_base_columns, key=len, reverse=True)
    for feat in candidate_features:
        family = feature_family_map[feat]
        if feat in cas_descriptions:
            window_desc, formula_desc = cas_descriptions[feat]
            specs.append(
                FeatureSpec(
                    name=feat,
                    family=family,
                    retained=feat in retained_set,
                    source_column=None,
                    window_description=window_desc,
                    formula_summary=formula_desc,
                )
            )
            continue

        matched_base = next((b for b in base_lookup if feat.startswith(f"temporal_{b}_")), None)
        if "_lag_" in feat:
            suffix = feat.split("_lag_")[-1]
            window_desc = f"origin_date - {suffix}"
            formula_desc = f"Causal daily lag x_{{t-{suffix[:-1]}}}"
        elif "_roll_mean_" in feat:
            suffix = feat.split("_roll_mean_")[-1]
            window_desc = f"[t-{int(suffix[:-1]) - 1}d, t]"
            formula_desc = f"Trailing {suffix} rolling mean (Eq. 8)"
        else:
            suffix = feat.split("_roll_std_")[-1]
            window_desc = f"[t-{int(suffix[:-1]) - 1}d, t]"
            formula_desc = f"Trailing {suffix} sample rolling std ddof=1 (Eq. 8)"

        specs.append(
            FeatureSpec(
                name=feat,
                family=family,
                retained=feat in retained_set,
                source_column=matched_base,
                window_description=window_desc,
                formula_summary=formula_desc,
            )
        )
    return specs


def _assert_panel_hygiene(
    panel: pl.DataFrame,
    feature_cols: Sequence[str],
    *,
    allow_null_cols: frozenset[str] = frozenset({"local_mean_response_latency_hrs"}),
) -> None:
    forbidden_scaled = [
        c for c in panel.columns
        if c in ("tps", "target_tps", "tps_v", "tps_q", "tps_r")
    ]
    if forbidden_scaled:
        raise AssertionError(f"Global pre-scaled TPS columns forbidden in Step 3 output: {forbidden_scaled}")

    check_cols = [
        *TARGET_AND_BASELINE_SCHEMA.keys(),
        *feature_cols,
    ]
    for col in check_cols:
        series = panel[col]
        if series.dtype in (pl.Float64, pl.Float32):
            arr = series.drop_nulls().to_numpy()
            if not np.isfinite(arr).all():
                raise AssertionError(f"Column '{col}' contains NaN or Inf")
        if col not in allow_null_cols and int(series.is_null().sum()) > 0:
            raise AssertionError(f"Column '{col}' contains unexpected nulls")


def build_step3_panel_in_memory(
    events_frame: pl.DataFrame | pl.LazyFrame,
    daily_panel: pl.DataFrame | pl.LazyFrame,
    *,
    config: Step3Config = Step3Config(),
    pruned_schema: Step2PrunedSchemaArtifact | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, Step3FeatureManifest, CollinearityAuditResult]:
    daily_schema = daily_panel.collect_schema() if isinstance(daily_panel, pl.LazyFrame) else daily_panel.schema
    temporal_base_cols = resolve_temporal_base_columns(
        pruned_schema,
        config.temporal_base_columns,
        list(daily_schema.keys()),
    )

    spine_df = build_biweek_forecast_spine(
        daily_panel,
        cutoff_date=config.cutoff_date,
        bi_week_days=config.bi_week_days,
    )
    cas_and_targets_df = extract_all_repo_targets_and_cas(
        spine_df,
        events_frame,
        retention_cohort_days=config.retention_cohort_days,
        bi_week_days=config.bi_week_days,
        max_workers=config.max_workers,
    )
    temporal_df = build_causal_temporal_features(
        daily_panel,
        spine_df,
        temporal_base_cols,
        lags=config.temporal_lags,
        rolling_windows=config.temporal_rolling_windows,
    )

    temporal_feature_cols = build_temporal_feature_names(
        temporal_base_cols,
        config.temporal_lags,
        config.temporal_rolling_windows,
    )
    candidate_features = [*CAS_FEATURES, *temporal_feature_cols]
    feature_family_map: dict[str, FeatureFamily] = {
        **CAS_FEATURE_FAMILIES,
        **{col: FeatureFamily.TEMPORAL for col in temporal_feature_cols},
    }

    unpruned_panel = (
        spine_df.join(
            cas_and_targets_df,
            on=["org_name", "repo_name", "origin_bi_week_id"],
            how="inner",
        )
        .join(
            temporal_df,
            on=["org_name", "repo_name", "origin_date"],
            how="inner",
        )
        .sort(["org_name", "repo_name", "origin_date"])
    )

    if unpruned_panel.height != spine_df.height:
        raise AssertionError(
            f"Step 3 join altered spine row count: {unpruned_panel.height} != {spine_df.height}"
        )

    _assert_panel_hygiene(unpruned_panel, candidate_features)

    audit_result, kept_features, dropped_features, cluster_records, train_audit_rows = (
        run_iteration2_collinearity_audit(
            unpruned_panel,
            candidate_features,
            feature_family_map,
            cutoff_date=config.cutoff_date,
            threshold=config.collinearity_abs_rho,
        )
    )

    retained_cols_ordered = [
        *SPINE_METADATA_SCHEMA.keys(),
        *TARGET_AND_BASELINE_SCHEMA.keys(),
        *kept_features,
    ]
    modeling_panel = unpruned_panel.select(retained_cols_ordered)

    split_counts_rows = (
        modeling_panel.group_by("target_split_role")
        .agg(pl.len().cast(pl.Int64).alias("cnt"))
        .sort("target_split_role")
        .to_dicts()
    )
    split_row_counts = {str(r["target_split_role"]): int(r["cnt"]) for r in split_counts_rows}
    straddling_count = int(modeling_panel["straddles_pre_cutoff"].sum())

    retained_set = set(kept_features)
    candidate_counts_by_family = {
        fam.value: sum(1 for f in candidate_features if feature_family_map[f] == fam)
        for fam in FeatureFamily
    }
    retained_counts_by_family = {
        fam.value: sum(1 for f in kept_features if feature_family_map[f] == fam)
        for fam in FeatureFamily
    }

    manifest = Step3FeatureManifest(
        seed=config.seed,
        cutoff_date=config.cutoff_date.isoformat(),
        collinearity_abs_rho=config.collinearity_abs_rho,
        train_audit_rows=train_audit_rows,
        total_panel_rows=modeling_panel.height,
        split_row_counts=split_row_counts,
        straddling_row_count=straddling_count,
        temporal_base_columns=list(temporal_base_cols),
        candidate_features=list(candidate_features),
        retained_features=list(kept_features),
        dropped_features=list(dropped_features),
        constant_features=list(audit_result.constant_features),
        feature_family_map={k: v.value for k, v in feature_family_map.items()},
        candidate_counts_by_family=candidate_counts_by_family,
        retained_counts_by_family=retained_counts_by_family,
        collinearity_clusters=cluster_records,
        feature_specs=_build_feature_specs(
            candidate_features,
            retained_set,
            feature_family_map,
            temporal_base_cols,
        ),
        tps_weights=config.tps_weights,
        tps_submetrics=build_tps_submetric_specs(config.tps_weights),
    )
    return modeling_panel, unpruned_panel, manifest, audit_result


def run_step3_pipeline(
    config: Step3Config = Step3Config(),
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not config.events_cleaned_path.exists():
        raise FileNotFoundError(f"Missing Step 2 cleaned events: {config.events_cleaned_path}")
    if not config.daily_panel_path.exists():
        raise FileNotFoundError(f"Missing Step 2 daily panel: {config.daily_panel_path}")
    if not config.pruned_raw_schema_path.exists():
        raise FileNotFoundError(f"Missing Step 2 pruned raw schema: {config.pruned_raw_schema_path}")

    pruned_schema = load_pruned_schema_artifact(config.pruned_raw_schema_path)
    events_lf = pl.scan_parquet(config.events_cleaned_path)
    daily_lf = pl.scan_parquet(config.daily_panel_path)

    modeling_panel, unpruned_panel, manifest, _ = build_step3_panel_in_memory(
        events_lf,
        daily_lf,
        config=config,
        pruned_schema=pruned_schema,
    )

    if not dry_run:
        _atomic_write_parquet(modeling_panel, config.modeling_panel_path)
        _atomic_write_parquet(unpruned_panel, config.unpruned_audit_path)
        _atomic_write_json(manifest.model_dump(), config.feature_manifest_path)

    return {
        "dry_run": dry_run,
        "total_panel_rows": manifest.total_panel_rows,
        "train_audit_rows": manifest.train_audit_rows,
        "split_row_counts": manifest.split_row_counts,
        "straddling_row_count": manifest.straddling_row_count,
        "candidate_feature_count": len(manifest.candidate_features),
        "retained_feature_count": len(manifest.retained_features),
        "dropped_feature_count": len(manifest.dropped_features),
        "retained_counts_by_family": manifest.retained_counts_by_family,
        "modeling_panel_path": str(config.modeling_panel_path),
        "unpruned_audit_path": str(config.unpruned_audit_path),
        "feature_manifest_path": str(config.feature_manifest_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stp-step3")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.project_root is not None:
        overrides["project_root"] = args.project_root
    if args.max_workers is not None:
        overrides["max_workers"] = args.max_workers
    cfg = Step3Config(**overrides)
    summary = run_step3_pipeline(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
