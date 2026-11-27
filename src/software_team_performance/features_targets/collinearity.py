from __future__ import annotations

from datetime import date
from typing import Mapping, Sequence

import numpy as np
import polars as pl

from software_team_performance.extraction.schemas import PRE_CUTOFF_END_UTC
from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.features_targets.schemas import CollinearityClusterRecord
from software_team_performance.preparation.config import SplitRole
from software_team_performance.preparation.eda import (
    CollinearityAuditResult,
    run_collinearity_audit,
)


def run_iteration2_collinearity_audit(
    candidate_panel: pl.DataFrame,
    candidate_features: Sequence[str],
    feature_family_map: Mapping[str, FeatureFamily],
    *,
    cutoff_date: date = PRE_CUTOFF_END_UTC.date(),
    threshold: float = 0.90,
) -> tuple[
    CollinearityAuditResult,
    tuple[str, ...],
    tuple[str, ...],
    list[CollinearityClusterRecord],
    int,
]:
    train_rows = candidate_panel.filter(
        (pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value)
        & (pl.col("target_end_date") < pl.lit(cutoff_date))
        & (~pl.col("straddles_pre_cutoff"))
    )
    if train_rows.is_empty():
        raise AssertionError("Iteration 2 collinearity audit received zero training rows")

    train_feature_only = train_rows.select(["target_split_role", "target_end_date", *candidate_features])
    raw_audit = run_collinearity_audit(
        train_feature_only,
        candidate_features,
        threshold=threshold,
        split_col="target_split_role",
        date_col="target_end_date",
    )

    active_cols = list(raw_audit.ordered_features)
    abs_corr = np.abs(raw_audit.correlation_matrix)
    n_active = len(active_cols)
    mean_abs_corr: dict[str, float] = {
        col: (
            float((abs_corr[idx].sum() - 1.0) / (n_active - 1))
            if n_active > 1
            else 0.0
        )
        for idx, col in enumerate(active_cols)
    }

    kept_set: list[str] = []
    dropped_set: list[str] = list(raw_audit.constant_features)
    cluster_records: list[CollinearityClusterRecord] = []

    for cid in sorted(raw_audit.clusters):
        members = list(raw_audit.clusters[cid])
        ordered_members = sorted(
            members,
            key=lambda col: (
                0 if feature_family_map[col] != FeatureFamily.TEMPORAL else 1,
                mean_abs_corr[col],
                col,
            ),
        )
        representative = ordered_members[0]
        dropped_members = ordered_members[1:]
        kept_set.append(representative)
        dropped_set.extend(dropped_members)
        if len(ordered_members) > 1:
            cluster_records.append(
                CollinearityClusterRecord(
                    cluster_id=cid,
                    representative=representative,
                    members=ordered_members,
                    dropped=dropped_members,
                )
            )

    kept_ordered = tuple(col for col in candidate_features if col in set(kept_set))
    dropped_ordered = tuple(sorted(set(dropped_set)))
    final_audit = CollinearityAuditResult(
        ordered_features=raw_audit.ordered_features,
        correlation_matrix=raw_audit.correlation_matrix,
        linkage_matrix=raw_audit.linkage_matrix,
        clusters={cid: tuple(raw_audit.clusters[cid]) for cid in sorted(raw_audit.clusters)},
        kept_features=kept_ordered,
        dropped_features=dropped_ordered,
        constant_features=raw_audit.constant_features,
    )
    return final_audit, kept_ordered, dropped_ordered, cluster_records, train_rows.height
