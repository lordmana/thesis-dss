from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

from software_team_performance.extraction.schemas import (
    EXTRACTION_END_UTC,
    PRE_CUTOFF_END_UTC,
    PartitionRole,
)
from software_team_performance.features_targets.schemas import Step3FeatureManifest
from software_team_performance.preparation.config import SplitRole
from software_team_performance.preparation.schemas import OverlapMetrics
from software_team_performance.splitting.config import EvaluationPartition
from software_team_performance.splitting.schemas import (
    CHRONOLOGICAL_PARTITION_SORT_KEYS,
    DETERMINISTIC_PANEL_SORT_KEYS,
    FORBIDDEN_PRESCALED_TPS_COLUMNS,
    OverlapVerificationSummary,
    PartitionSummaryRecord,
    build_expected_step3_panel_schema,
)


@dataclass(frozen=True, slots=True)
class OuterPartitionFrames:
    core_train_val: pl.DataFrame
    purged_cutoff_boundary: pl.DataFrame
    core_internal_test: pl.DataFrame
    external_oos_test: pl.DataFrame


def validate_step3_modeling_panel(
    panel: pl.DataFrame,
    manifest: Step3FeatureManifest,
) -> None:
    forbidden_present = [col for col in FORBIDDEN_PRESCALED_TPS_COLUMNS if col in panel.columns]
    if forbidden_present:
        raise AssertionError(
            f"Pre-scaled TPS columns forbidden in Step 3 panel: {forbidden_present}"
        )

    expected_schema = build_expected_step3_panel_schema(manifest)
    if list(panel.columns) != list(expected_schema.keys()):
        missing = [c for c in expected_schema if c not in panel.columns]
        extra = [c for c in panel.columns if c not in expected_schema]
        raise AssertionError(
            f"Step 3 panel schema mismatch (missing={missing}, extra={extra})"
        )

    for col_name, expected_dtype in expected_schema.items():
        actual_dtype = panel.schema[col_name]
        if actual_dtype != expected_dtype:
            raise AssertionError(
                f"Column '{col_name}' has dtype {actual_dtype}; expected {expected_dtype}"
            )

    if panel.height != manifest.total_panel_rows:
        raise AssertionError(
            f"Expected {manifest.total_panel_rows} Step 3 rows, got {panel.height}"
        )

    unique_keys = panel.select(["org_name", "repo_name", "origin_bi_week_id"]).n_unique()
    if unique_keys != panel.height:
        raise AssertionError(
            f"Duplicate Step 3 panel keys detected: {unique_keys} unique of {panel.height} rows"
        )


def assign_deterministic_sample_ids(panel: pl.DataFrame) -> pl.DataFrame:
    ordered = panel.sort(list(DETERMINISTIC_PANEL_SORT_KEYS))
    existing_cols = ordered.columns
    return ordered.with_columns(
        pl.int_range(0, pl.len(), dtype=pl.Int64).alias("sample_id")
    ).select(["sample_id", *existing_cols])


def _assert_outer_partition_invariants(
    indexed_panel: pl.DataFrame,
    partitions: OuterPartitionFrames,
    *,
    cutoff_date: date,
    extraction_end_date: date,
) -> None:
    frames = (
        partitions.core_train_val,
        partitions.purged_cutoff_boundary,
        partitions.core_internal_test,
        partitions.external_oos_test,
    )
    total_partition_rows = sum(frame.height for frame in frames)
    if total_partition_rows != indexed_panel.height:
        raise AssertionError(
            f"Outer partition row sum {total_partition_rows} != input rows {indexed_panel.height}"
        )

    sample_sets = [set(frame["sample_id"].to_list()) for frame in frames]
    for i in range(len(sample_sets)):
        for j in range(i + 1, len(sample_sets)):
            if not sample_sets[i].isdisjoint(sample_sets[j]):
                raise AssertionError("Outer partitions share overlapping sample_id values")

    union_ids = set().union(*sample_sets)
    if union_ids != set(indexed_panel["sample_id"].to_list()):
        raise AssertionError("Outer partition sample_id union does not match input panel")

    core_train_val = partitions.core_train_val
    if not core_train_val.is_empty():
        if core_train_val["target_end_date"].max() >= cutoff_date:
            raise AssertionError("core_train_val contains target_end_date >= cutoff_date")
        if core_train_val.filter(pl.col("straddles_pre_cutoff")).height > 0:
            raise AssertionError("core_train_val contains straddles_pre_cutoff rows")
        expected_cv_idx = list(range(core_train_val.height))
        if core_train_val["cv_row_idx"].to_list() != expected_cv_idx:
            raise AssertionError("core_train_val cv_row_idx must be contiguous 0..N-1")

    core_internal_test = partitions.core_internal_test
    if not core_internal_test.is_empty():
        if core_internal_test["origin_start_date"].min() < cutoff_date:
            raise AssertionError("core_internal_test contains origin_start_date < cutoff_date")
        if core_internal_test["target_end_date"].max() >= extraction_end_date:
            raise AssertionError("core_internal_test contains target_end_date >= extraction_end_date")
        if core_internal_test.filter(pl.col("straddles_pre_cutoff")).height > 0:
            raise AssertionError("core_internal_test contains straddles_pre_cutoff rows")

    purged = partitions.purged_cutoff_boundary
    if not purged.is_empty():
        if not bool(purged["straddles_pre_cutoff"].all()):
            raise AssertionError("purged_cutoff_boundary contains non-straddling rows")
        if purged["origin_date"].max() >= cutoff_date:
            raise AssertionError("purged_cutoff_boundary origin_date must precede cutoff_date")
        if purged["target_start_date"].min() < cutoff_date:
            raise AssertionError("purged_cutoff_boundary target_start_date must be >= cutoff_date")

    external_oos = partitions.external_oos_test
    if not external_oos.is_empty():
        if external_oos["target_start_date"].min() < cutoff_date:
            raise AssertionError("external_oos_test contains target_start_date < cutoff_date")
        if external_oos["target_end_date"].max() >= extraction_end_date:
            raise AssertionError("external_oos_test contains target_end_date >= extraction_end_date")

    core_frames = pl.concat(
        [
            partitions.core_train_val.select(["org_name", "repo_name"]),
            partitions.purged_cutoff_boundary.select(["org_name", "repo_name"]),
            partitions.core_internal_test.select(["org_name", "repo_name"]),
        ]
    )
    core_orgs = set(core_frames["org_name"].to_list())
    core_repos = set(core_frames["repo_name"].to_list())
    oos_orgs = set(external_oos["org_name"].to_list())
    oos_repos = set(external_oos["repo_name"].to_list())
    if not core_orgs.isdisjoint(oos_orgs):
        raise AssertionError(f"Shared organisations between core and external_oos: {core_orgs & oos_orgs}")
    if not core_repos.isdisjoint(oos_repos):
        raise AssertionError(f"Shared repositories between core and external_oos: {core_repos & oos_repos}")


def split_outer_partitions(
    indexed_panel: pl.DataFrame,
    *,
    cutoff_date: date = PRE_CUTOFF_END_UTC.date(),
    extraction_end_date: date = EXTRACTION_END_UTC.date(),
) -> OuterPartitionFrames:
    if "sample_id" not in indexed_panel.columns:
        raise KeyError("indexed_panel must include deterministic 'sample_id' column")

    base_cols = [c for c in indexed_panel.columns if c not in ("sample_id", "evaluation_partition", "cv_row_idx")]

    core_train_val_mask = (
        (pl.col("partition_role") == PartitionRole.CORE.value)
        & (pl.col("origin_split_role") == SplitRole.CORE_TRAIN_VAL.value)
        & (pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value)
        & (~pl.col("straddles_pre_cutoff"))
        & (pl.col("target_end_date") < pl.lit(cutoff_date))
    )
    purged_mask = (
        (pl.col("partition_role") == PartitionRole.CORE.value)
        & pl.col("straddles_pre_cutoff")
    )
    core_internal_test_mask = (
        (pl.col("partition_role") == PartitionRole.CORE.value)
        & (pl.col("origin_split_role") == SplitRole.CORE_INTERNAL_TEST.value)
        & (pl.col("target_split_role") == SplitRole.CORE_INTERNAL_TEST.value)
        & (~pl.col("straddles_pre_cutoff"))
        & (pl.col("origin_start_date") >= pl.lit(cutoff_date))
        & (pl.col("target_end_date") < pl.lit(extraction_end_date))
    )
    external_oos_mask = (
        (pl.col("partition_role") == PartitionRole.EXTERNAL_OOS.value)
        & (pl.col("target_split_role") == SplitRole.EXTERNAL_OOS_TEST.value)
        & (pl.col("target_start_date") >= pl.lit(cutoff_date))
        & (pl.col("target_end_date") < pl.lit(extraction_end_date))
    )

    match_counts = indexed_panel.select(
        (
            core_train_val_mask.cast(pl.Int8)
            + purged_mask.cast(pl.Int8)
            + core_internal_test_mask.cast(pl.Int8)
            + external_oos_mask.cast(pl.Int8)
        ).alias("_match_count")
    )["_match_count"]

    if (match_counts != 1).any():
        bad_rows = int((match_counts != 1).sum())
        raise AssertionError(
            f"Outer partition masks are not exhaustive and mutually exclusive ({bad_rows} mismatched rows)"
        )

    core_train_val_df = (
        indexed_panel.filter(core_train_val_mask)
        .sort(list(CHRONOLOGICAL_PARTITION_SORT_KEYS))
        .with_columns(
            pl.lit(EvaluationPartition.CORE_TRAIN_VAL.value).alias("evaluation_partition"),
            pl.int_range(0, pl.len(), dtype=pl.Int64).alias("cv_row_idx"),
        )
        .select(["sample_id", "evaluation_partition", "cv_row_idx", *base_cols])
    )
    purged_df = (
        indexed_panel.filter(purged_mask)
        .sort(list(CHRONOLOGICAL_PARTITION_SORT_KEYS))
        .with_columns(
            pl.lit(EvaluationPartition.PURGED_CUTOFF_BOUNDARY.value).alias("evaluation_partition"),
        )
        .select(["sample_id", "evaluation_partition", *base_cols])
    )
    core_internal_test_df = (
        indexed_panel.filter(core_internal_test_mask)
        .sort(list(CHRONOLOGICAL_PARTITION_SORT_KEYS))
        .with_columns(
            pl.lit(EvaluationPartition.CORE_INTERNAL_TEST.value).alias("evaluation_partition"),
        )
        .select(["sample_id", "evaluation_partition", *base_cols])
    )
    external_oos_test_df = (
        indexed_panel.filter(external_oos_mask)
        .sort(list(CHRONOLOGICAL_PARTITION_SORT_KEYS))
        .with_columns(
            pl.lit(EvaluationPartition.EXTERNAL_OOS_TEST.value).alias("evaluation_partition"),
        )
        .select(["sample_id", "evaluation_partition", *base_cols])
    )

    partitions = OuterPartitionFrames(
        core_train_val=core_train_val_df,
        purged_cutoff_boundary=purged_df,
        core_internal_test=core_internal_test_df,
        external_oos_test=external_oos_test_df,
    )
    _assert_outer_partition_invariants(
        indexed_panel,
        partitions,
        cutoff_date=cutoff_date,
        extraction_end_date=extraction_end_date,
    )
    return partitions


def verify_external_oos_overlap_audit(
    partitions: OuterPartitionFrames,
    overlap_audit_payload: dict[str, Any],
) -> OverlapVerificationSummary:
    summary_section = overlap_audit_payload["summary"]
    filter_mode = str(summary_section.get("filter_mode", "actor_event_removal"))
    max_share = float(summary_section.get("max_repo_shared_event_share", 0.05))
    pre_metrics = OverlapMetrics.model_validate(summary_section["pre_filter"])
    post_metrics = OverlapMetrics.model_validate(summary_section["post_filter"])

    if filter_mode == "actor_event_removal":
        if post_metrics.shared_contributors != 0:
            raise AssertionError(
                f"Expected zero post-filter shared contributors, got {post_metrics.shared_contributors}"
            )
        if post_metrics.jaccard_similarity != 0.0:
            raise AssertionError(
                f"Expected post-filter Jaccard == 0.0, got {post_metrics.jaccard_similarity}"
            )
        if post_metrics.containment_oos != 0.0:
            raise AssertionError(
                f"Expected post-filter C_OOS == 0.0, got {post_metrics.containment_oos}"
            )
    elif filter_mode == "whole_repo_intact":
        zero_sub = summary_section.get("zero_overlap_subset", {})
        if float(zero_sub.get("containment_oos", -1.0)) != 0.0 or float(zero_sub.get("jaccard_similarity", -1.0)) != 0.0:
            raise AssertionError(
                f"Expected zero-overlap OOS subset to have J=0 and C_OOS=0, got {zero_sub}"
            )
    else:
        raise AssertionError(f"Unsupported filter_mode in Step 2 overlap audit: {filter_mode}")

    core_all = pl.concat(
        [
            partitions.core_train_val.select(["org_name", "repo_name"]),
            partitions.purged_cutoff_boundary.select(["org_name", "repo_name"]),
            partitions.core_internal_test.select(["org_name", "repo_name"]),
        ]
    )
    core_orgs = set(core_all["org_name"].to_list())
    core_repos = set(core_all["repo_name"].to_list())
    oos_df = partitions.external_oos_test
    oos_orgs = set(oos_df["org_name"].to_list())
    oos_repos = set(oos_df["repo_name"].to_list())

    shared_orgs = len(core_orgs & oos_orgs)
    shared_repos = len(core_repos & oos_repos)
    if shared_orgs != 0 or shared_repos != 0:
        raise AssertionError(
            f"External OOS overlap detected with core panel (orgs={shared_orgs}, repos={shared_repos})"
        )

    by_repo = overlap_audit_payload.get("by_repo")
    zero_repo_count = 0
    if isinstance(by_repo, list) and by_repo:
        kept_repos = {
            str(item["repo_name"])
            for item in by_repo
            if bool(item.get("kept_in_oos_panel", False))
        }
        if not oos_repos.issubset(kept_repos):
            raise AssertionError("External OOS repos not verified in Step 2 overlap audit")
        for item in by_repo:
            if bool(item.get("kept_in_oos_panel", False)):
                if bool(item.get("is_zero_overlap_oos", False)) or int(item.get("pre_shared_contributors", -1)) == 0:
                    zero_repo_count += 1
                if filter_mode == "actor_event_removal":
                    if float(item.get("post_jaccard", -1.0)) != 0.0 or float(item.get("post_containment_oos", -1.0)) != 0.0:
                        raise AssertionError(
                            f"Non-zero post-filter overlap on kept OOS repo {item.get('repo_name')}"
                        )
                else:
                    if float(item.get("shared_event_share", 1.0)) >= max_share:
                        raise AssertionError(
                            f"Kept OOS repo {item.get('repo_name')} exceeds max_repo_shared_event_share={max_share}"
                        )

    lookback_rows = oos_df.filter(
        pl.col("origin_split_role") == SplitRole.EXTERNAL_OOS_LOOKBACK.value
    ).height
    post_cutoff_rows = oos_df.filter(
        pl.col("origin_split_role") == SplitRole.EXTERNAL_OOS_TEST.value
    ).height

    if oos_df.is_empty():
        min_bw, max_bw = 0, 0
    else:
        repo_counts = oos_df.group_by("repo_name").agg(pl.len().alias("n"))
        min_bw = int(repo_counts["n"].min())
        max_bw = int(repo_counts["n"].max())

    zero_sub_meta = summary_section.get("zero_overlap_subset", {})
    return OverlapVerificationSummary(
        pre_filter=pre_metrics,
        post_filter=post_metrics,
        core_vs_external_oos_shared_orgs=shared_orgs,
        core_vs_external_oos_shared_repos=shared_repos,
        external_oos_lookback_origin_rows=lookback_rows,
        external_oos_post_cutoff_origin_rows=post_cutoff_rows,
        external_oos_biweeks_per_repo_min=min_bw,
        external_oos_biweeks_per_repo_max=max_bw,
        verified_zero_overlap=(post_metrics.containment_oos == 0.0),
        filter_mode=filter_mode,
        max_repo_shared_event_share=max_share,
        zero_overlap_repos=int(zero_sub_meta.get("repos", zero_repo_count)),
        zero_overlap_containment_oos=float(zero_sub_meta.get("containment_oos", 0.0)),
    )


def _summarize_single_partition(
    name: str,
    frame: pl.DataFrame,
    total_rows: int,
) -> PartitionSummaryRecord:
    return PartitionSummaryRecord(
        partition=name,
        n_rows=frame.height,
        share_of_total=(frame.height / total_rows) if total_rows > 0 else 0.0,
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


def summarize_outer_partitions(
    partitions: OuterPartitionFrames,
    total_rows: int,
) -> dict[str, PartitionSummaryRecord]:
    return {
        EvaluationPartition.CORE_TRAIN_VAL.value: _summarize_single_partition(
            EvaluationPartition.CORE_TRAIN_VAL.value, partitions.core_train_val, total_rows
        ),
        EvaluationPartition.PURGED_CUTOFF_BOUNDARY.value: _summarize_single_partition(
            EvaluationPartition.PURGED_CUTOFF_BOUNDARY.value, partitions.purged_cutoff_boundary, total_rows
        ),
        EvaluationPartition.CORE_INTERNAL_TEST.value: _summarize_single_partition(
            EvaluationPartition.CORE_INTERNAL_TEST.value, partitions.core_internal_test, total_rows
        ),
        EvaluationPartition.EXTERNAL_OOS_TEST.value: _summarize_single_partition(
            EvaluationPartition.EXTERNAL_OOS_TEST.value, partitions.external_oos_test, total_rows
        ),
    }
