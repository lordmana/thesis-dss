from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import polars as pl

from software_team_performance.evaluation.bootstrap import select_cluster_unit
from software_team_performance.evaluation.config import (
    DEFAULT_BOOTSTRAP_REPS,
    MIN_ORG_CLUSTERS,
    ClusterUnit,
    EvaluationTestPartition,
)
from software_team_performance.evaluation.metrics import safe_spearman_with_pvalue
from software_team_performance.evaluation.schemas import ClusterBootstrapSummary
from software_team_performance.explanation.config import (
    ADDITIVITY_TOLERANCE,
    FAMILY_ORDER,
    ShapPerturbationMode,
)
from software_team_performance.explanation.schemas import (
    AdditivityAuditRecord,
    BackgroundSensitivityRecord,
    CrossPartitionConcordanceRecord,
    FamilyImportanceRecord,
)
from software_team_performance.explanation.treeshap import (
    TreeShapComputation,
    compute_interventional_treeshap,
    compute_tree_path_dependent_treeshap,
    sample_stratified_indices,
    sample_stratified_training_background,
)
from software_team_performance.extraction.schemas import GLOBAL_RANDOM_SEED
from software_team_performance.features_targets.config import FeatureFamily
from software_team_performance.training.bundles import FrozenModelBundle


def _build_cluster_slices(
    part_df: pl.DataFrame,
    cluster_unit: ClusterUnit,
) -> list[np.ndarray]:
    if cluster_unit == ClusterUnit.ORG_NAME:
        keys = part_df["org_name"].to_list()
    else:
        keys = (
            part_df.select(
                (pl.col("org_name") + pl.lit("::") + pl.col("repo_name")).alias("_cluster_key")
            )["_cluster_key"].to_list()
        )
    buckets: dict[str, list[int]] = {}
    for row_idx, key in enumerate(keys):
        buckets.setdefault(str(key), []).append(row_idx)
    return [np.asarray(buckets[key], dtype=np.int64) for key in sorted(buckets)]


def _percentile_ci_95(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def compute_family_attributions(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    feature_families: Mapping[str, FeatureFamily],
    phi_0: float,
    y_pred: np.ndarray,
    *,
    tolerance: float = ADDITIVITY_TOLERANCE,
) -> tuple[dict[FeatureFamily, np.ndarray], float]:
    family_arrays: dict[FeatureFamily, np.ndarray] = {}
    for family in FAMILY_ORDER:
        col_indices = [
            idx for idx, name in enumerate(feature_names) if feature_families[name] == family
        ]
        if col_indices:
            family_arrays[family] = np.asarray(
                shap_values[:, col_indices].sum(axis=1),
                dtype=np.float64,
            )
        else:
            family_arrays[family] = np.zeros(shap_values.shape[0], dtype=np.float64)

    family_sum = np.zeros(shap_values.shape[0], dtype=np.float64)
    for family in FAMILY_ORDER:
        family_sum += family_arrays[family]
    max_err = float(np.max(np.abs((phi_0 + family_sum) - y_pred)))
    if max_err >= tolerance:
        raise AssertionError(
            f"Family-level TreeSHAP additivity error {max_err:.3e} >= {tolerance:.3e}"
        )
    return family_arrays, max_err


def summarize_partition_attributions(
    *,
    partition: EvaluationTestPartition,
    eval_df: pl.DataFrame,
    feature_names: Sequence[str],
    feature_families: Mapping[str, FeatureFamily],
    shap_values: np.ndarray,
    phi_0: float,
    y_pred: np.ndarray,
    xgb_split_weights: Mapping[str, float],
    xgb_gains: Mapping[str, float],
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = GLOBAL_RANDOM_SEED,
    min_org_clusters: int = MIN_ORG_CLUSTERS,
    tolerance: float = ADDITIVITY_TOLERANCE,
) -> tuple[
    AdditivityAuditRecord,
    ClusterBootstrapSummary,
    list[FamilyImportanceRecord],
    pl.DataFrame,
    pl.DataFrame,
    dict[FeatureFamily, np.ndarray],
]:
    family_arrays, family_err = compute_family_attributions(
        shap_values,
        feature_names,
        feature_families,
        phi_0,
        y_pred,
        tolerance=tolerance,
    )
    feat_err = float(np.max(np.abs((phi_0 + shap_values.sum(axis=1)) - y_pred)))
    audit = AdditivityAuditRecord(
        partition=partition,
        n_rows=eval_df.height,
        n_features=len(feature_names),
        phi_0=phi_0,
        max_abs_feature_additivity_error=feat_err,
        max_abs_family_additivity_error=family_err,
        tolerance=tolerance,
        passed=(feat_err < tolerance and family_err < tolerance),
    )

    n_orgs = int(eval_df["org_name"].n_unique())
    n_repos = int(eval_df.select(["org_name", "repo_name"]).unique().height)
    cluster_unit, fallback_triggered, n_clusters = select_cluster_unit(
        eval_df,
        min_org_clusters=min_org_clusters,
    )
    cluster_slices = _build_cluster_slices(eval_df, cluster_unit)
    cluster_counts = np.asarray([sl.size for sl in cluster_slices], dtype=np.float64)

    rng = np.random.default_rng(seed)
    draw_matrix = rng.integers(0, len(cluster_slices), size=(bootstrap_reps, len(cluster_slices)))
    rep_row_counts = cluster_counts[draw_matrix].sum(axis=1)

    total_split_weight = float(sum(xgb_split_weights[name] for name in feature_names))
    total_gain = float(sum(xgb_gains[name] for name in feature_names))

    family_feature_counts = {
        family: sum(1 for name in feature_names if feature_families[name] == family)
        for family in FAMILY_ORDER
    }

    family_abs_means: dict[FeatureFamily, float] = {}
    family_boot_abs: dict[FeatureFamily, np.ndarray] = {}
    for family in FAMILY_ORDER:
        abs_vals = np.abs(family_arrays[family])
        family_abs_means[family] = float(np.mean(abs_vals))
        cluster_sums = np.asarray(
            [float(np.sum(abs_vals[sl])) for sl in cluster_slices],
            dtype=np.float64,
        )
        family_boot_abs[family] = cluster_sums[draw_matrix].sum(axis=1) / rep_row_counts

    total_family_importance = float(sum(family_abs_means.values()))
    boot_total_importance = np.zeros(bootstrap_reps, dtype=np.float64)
    for family in FAMILY_ORDER:
        boot_total_importance += family_boot_abs[family]

    family_rank_order = sorted(
        FAMILY_ORDER,
        key=lambda fam: (-family_abs_means[fam], fam.value),
    )
    family_ranks = {fam: idx + 1 for idx, fam in enumerate(family_rank_order)}

    feat_abs_means = np.mean(np.abs(shap_values), axis=0)
    family_records: list[FamilyImportanceRecord] = []
    family_rows: list[dict[str, object]] = []
    for family in FAMILY_ORDER:
        n_feat = family_feature_counts[family]
        phi_g = family_arrays[family]
        abs_phi_g = np.abs(phi_g)
        mean_abs_g = family_abs_means[family]
        if mean_abs_g < 0.0:
            raise AssertionError("Family importance cannot be negative")
        ci_lo, ci_hi = _percentile_ci_95(family_boot_abs[family])
        share_pt = mean_abs_g / total_family_importance if total_family_importance > 0.0 else 0.0
        share_boot = np.where(
            boot_total_importance > 0.0,
            family_boot_abs[family] / boot_total_importance,
            0.0,
        )
        share_lo, share_hi = _percentile_ci_95(share_boot)
        intensity_pt = mean_abs_g / float(n_feat) if n_feat > 0 else 0.0
        intensity_boot = (
            family_boot_abs[family] / float(n_feat) if n_feat > 0 else np.zeros(bootstrap_reps)
        )
        int_lo, int_hi = _percentile_ci_95(intensity_boot)
        q25, q50, q75 = np.percentile(abs_phi_g, [25.0, 50.0, 75.0])

        fam_feat_indices = [
            idx for idx, name in enumerate(feature_names) if feature_families[name] == family
        ]
        sum_member_abs = float(sum(feat_abs_means[idx] for idx in fam_feat_indices))
        cancellation_ratio = (
            float(mean_abs_g / sum_member_abs) if sum_member_abs > 1e-12 else 1.0
        )

        fam_split_sum = float(sum(xgb_split_weights[feature_names[idx]] for idx in fam_feat_indices))
        fam_gain_sum = float(sum(xgb_gains[feature_names[idx]] for idx in fam_feat_indices))
        weight_share = fam_split_sum / total_split_weight if total_split_weight > 0.0 else 0.0
        gain_share = fam_gain_sum / total_gain if total_gain > 0.0 else 0.0

        rec = FamilyImportanceRecord(
            partition=partition,
            family=family,
            n_features=n_feat,
            mean_abs_phi_G=mean_abs_g,
            ci95_low=ci_lo,
            ci95_high=ci_hi,
            share_of_total=share_pt,
            share_ci95_low=share_lo,
            share_ci95_high=share_hi,
            per_feature_intensity=intensity_pt,
            per_feature_ci95_low=int_lo,
            per_feature_ci95_high=int_hi,
            mean_signed_phi_G=float(np.mean(phi_g)),
            median_abs_phi_G=float(q50),
            iqr_abs_phi_G=float(q75 - q25),
            cancellation_ratio=cancellation_ratio,
            rank=family_ranks[family],
            xgb_split_weight_share=weight_share,
            xgb_gain_share=gain_share,
        )
        family_records.append(rec)
        family_rows.append(
            {
                "partition": partition.value,
                "family": family.value,
                "n_features": n_feat,
                "mean_abs_phi_G": rec.mean_abs_phi_G,
                "ci95_low": rec.ci95_low,
                "ci95_high": rec.ci95_high,
                "share_of_total": rec.share_of_total,
                "share_ci95_low": rec.share_ci95_low,
                "share_ci95_high": rec.share_ci95_high,
                "per_feature_intensity": rec.per_feature_intensity,
                "per_feature_ci95_low": rec.per_feature_ci95_low,
                "per_feature_ci95_high": rec.per_feature_ci95_high,
                "mean_signed_phi_G": rec.mean_signed_phi_G,
                "median_abs_phi_G": rec.median_abs_phi_G,
                "iqr_abs_phi_G": rec.iqr_abs_phi_G,
                "cancellation_ratio": rec.cancellation_ratio,
                "rank": rec.rank,
                "xgb_split_weight_share": rec.xgb_split_weight_share,
                "xgb_gain_share": rec.xgb_gain_share,
                "cluster_unit": cluster_unit.value,
                "n_clusters": n_clusters,
                "bootstrap_reps": bootstrap_reps,
            }
        )

    share_sum = sum(rec.share_of_total for rec in family_records)
    if total_family_importance > 0.0 and abs(share_sum - 1.0) >= 1e-12:
        raise AssertionError(f"Family shares must sum to 1.0, got {share_sum}")

    abs_shap_matrix = np.abs(shap_values)
    cluster_feat_sums = np.vstack(
        [abs_shap_matrix[sl].sum(axis=0) for sl in cluster_slices]
    )
    boot_feat_means = (
        cluster_feat_sums[draw_matrix].sum(axis=1) / rep_row_counts[:, None]
    )

    overall_order = sorted(
        range(len(feature_names)),
        key=lambda idx: (-float(feat_abs_means[idx]), feature_names[idx]),
    )
    overall_ranks = {idx: r + 1 for r, idx in enumerate(overall_order)}

    within_ranks: dict[int, int] = {}
    for family in FAMILY_ORDER:
        fam_indices = [
            idx for idx, name in enumerate(feature_names) if feature_families[name] == family
        ]
        fam_sorted = sorted(
            fam_indices,
            key=lambda idx: (-float(feat_abs_means[idx]), feature_names[idx]),
        )
        for r, idx in enumerate(fam_sorted):
            within_ranks[idx] = r + 1

    feature_rows: list[dict[str, object]] = []
    for idx, name in enumerate(feature_names):
        raw_vals = eval_df[name].cast(pl.Float64).to_numpy()
        shap_col = shap_values[:, idx]
        valid_mask = np.isfinite(raw_vals) & np.isfinite(shap_col)
        if int(np.sum(valid_mask)) >= 2:
            dir_rho, _ = safe_spearman_with_pvalue(raw_vals[valid_mask], shap_col[valid_mask])
        else:
            dir_rho = 0.0
        f_ci_lo, f_ci_hi = _percentile_ci_95(boot_feat_means[:, idx])
        w_val = float(xgb_split_weights[name])
        g_val = float(xgb_gains[name])
        feature_rows.append(
            {
                "partition": partition.value,
                "feature": name,
                "family": feature_families[name].value,
                "mean_abs_shap": float(feat_abs_means[idx]),
                "ci95_low": f_ci_lo,
                "ci95_high": f_ci_hi,
                "mean_signed_shap": float(np.mean(shap_col)),
                "std_shap": float(np.std(shap_col, ddof=1)) if shap_col.size > 1 else 0.0,
                "spearman_feature_vs_shap": dir_rho,
                "overall_rank": overall_ranks[idx],
                "within_family_rank": within_ranks[idx],
                "xgb_split_weight": w_val,
                "xgb_gain": g_val,
                "xgb_split_weight_share": w_val / total_split_weight if total_split_weight > 0.0 else 0.0,
                "xgb_gain_share": g_val / total_gain if total_gain > 0.0 else 0.0,
            }
        )

    family_schema: dict[str, pl.DataType] = {
        "partition": pl.String,
        "family": pl.String,
        "n_features": pl.Int64,
        "mean_abs_phi_G": pl.Float64,
        "ci95_low": pl.Float64,
        "ci95_high": pl.Float64,
        "share_of_total": pl.Float64,
        "share_ci95_low": pl.Float64,
        "share_ci95_high": pl.Float64,
        "per_feature_intensity": pl.Float64,
        "per_feature_ci95_low": pl.Float64,
        "per_feature_ci95_high": pl.Float64,
        "mean_signed_phi_G": pl.Float64,
        "median_abs_phi_G": pl.Float64,
        "iqr_abs_phi_G": pl.Float64,
        "cancellation_ratio": pl.Float64,
        "rank": pl.Int64,
        "xgb_split_weight_share": pl.Float64,
        "xgb_gain_share": pl.Float64,
        "cluster_unit": pl.String,
        "n_clusters": pl.Int64,
        "bootstrap_reps": pl.Int64,
    }
    feature_schema: dict[str, pl.DataType] = {
        "partition": pl.String,
        "feature": pl.String,
        "family": pl.String,
        "mean_abs_shap": pl.Float64,
        "ci95_low": pl.Float64,
        "ci95_high": pl.Float64,
        "mean_signed_shap": pl.Float64,
        "std_shap": pl.Float64,
        "spearman_feature_vs_shap": pl.Float64,
        "overall_rank": pl.Int64,
        "within_family_rank": pl.Int64,
        "xgb_split_weight": pl.Float64,
        "xgb_gain": pl.Float64,
        "xgb_split_weight_share": pl.Float64,
        "xgb_gain_share": pl.Float64,
    }
    bootstrap_summary = ClusterBootstrapSummary(
        partition=partition,
        cluster_unit=cluster_unit,
        fallback_triggered=fallback_triggered,
        n_orgs=n_orgs,
        n_repos=n_repos,
        n_clusters=n_clusters,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
    )
    return (
        audit,
        bootstrap_summary,
        family_records,
        pl.DataFrame(family_rows, schema=family_schema),
        pl.DataFrame(feature_rows, schema=feature_schema).sort("overall_rank"),
        family_arrays,
    )


def build_sample_values_frame(
    *,
    partition: EvaluationTestPartition,
    eval_df: pl.DataFrame,
    feature_names: Sequence[str],
    phi_0: float,
    y_pred: np.ndarray,
    family_arrays: Mapping[FeatureFamily, np.ndarray],
    shap_values: np.ndarray,
    pred_col_name: str = "y_pred_tps",
) -> pl.DataFrame:
    base_df = eval_df.select(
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
    )
    extra_series: list[pl.Series] = [
        pl.Series(pred_col_name, y_pred, dtype=pl.Float64),
        pl.Series("phi_0", np.full(eval_df.height, phi_0, dtype=np.float64), dtype=pl.Float64),
    ]
    for family in FAMILY_ORDER:
        extra_series.append(
            pl.Series(f"phi_family_{family.value}", family_arrays[family], dtype=pl.Float64)
        )
    for idx, name in enumerate(feature_names):
        extra_series.append(
            pl.Series(f"shap_{name}", shap_values[:, idx], dtype=pl.Float64)
        )
    return base_df.with_columns(extra_series)


def compute_stratified_family_importance(
    sample_values_df: pl.DataFrame,
    feature_counts_by_family: Mapping[FeatureFamily, int],
) -> pl.DataFrame:
    dimensions = (
        ("continent", "continent"),
        ("subregion", "subregion"),
        ("activity_tertile", "past_activity_tier_tertile"),
    )
    rows: list[dict[str, object]] = []
    for partition in (
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
    ):
        part_df = sample_values_df.filter(pl.col("partition") == partition.value)
        for dim_label, col_name in dimensions:
            groups = part_df.partition_by(col_name, as_dict=True, maintain_order=True)
            for key_tuple, group_df in groups.items():
                stratum = str(key_tuple[0] if isinstance(key_tuple, tuple) else key_tuple)
                n_rows = group_df.height
                n_orgs = int(group_df["org_name"].n_unique())
                n_repos = int(group_df.select(["org_name", "repo_name"]).unique().height)
                fam_means: dict[FeatureFamily, float] = {}
                fam_signed: dict[FeatureFamily, float] = {}
                for family in FAMILY_ORDER:
                    vals = group_df[f"phi_family_{family.value}"].to_numpy()
                    fam_means[family] = float(np.mean(np.abs(vals)))
                    fam_signed[family] = float(np.mean(vals))
                total_imp = float(sum(fam_means.values()))
                rank_order = sorted(
                    FAMILY_ORDER,
                    key=lambda fam: (-fam_means[fam], fam.value),
                )
                rank_map = {fam: idx + 1 for idx, fam in enumerate(rank_order)}
                for family in FAMILY_ORDER:
                    n_feat = feature_counts_by_family[family]
                    mean_abs = fam_means[family]
                    rows.append(
                        {
                            "partition": partition.value,
                            "dimension": dim_label,
                            "stratum": stratum,
                            "family": family.value,
                            "n_features": n_feat,
                            "n_rows": n_rows,
                            "n_orgs": n_orgs,
                            "n_repos": n_repos,
                            "mean_abs_phi_G": mean_abs,
                            "share_of_total": mean_abs / total_imp if total_imp > 0.0 else 0.0,
                            "per_feature_intensity": mean_abs / float(n_feat) if n_feat > 0 else 0.0,
                            "mean_signed_phi_G": fam_signed[family],
                            "rank": rank_map[family],
                        }
                    )
    schema: dict[str, pl.DataType] = {
        "partition": pl.String,
        "dimension": pl.String,
        "stratum": pl.String,
        "family": pl.String,
        "n_features": pl.Int64,
        "n_rows": pl.Int64,
        "n_orgs": pl.Int64,
        "n_repos": pl.Int64,
        "mean_abs_phi_G": pl.Float64,
        "share_of_total": pl.Float64,
        "per_feature_intensity": pl.Float64,
        "mean_signed_phi_G": pl.Float64,
        "rank": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema).sort(
        ["partition", "dimension", "stratum", "rank", "family"]
    )


def compute_cross_partition_concordance(
    family_df: pl.DataFrame,
    feature_df: pl.DataFrame,
) -> CrossPartitionConcordanceRecord:
    int_fam = (
        family_df.filter(pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value)
        .sort("family")
    )
    ext_fam = (
        family_df.filter(pl.col("partition") == EvaluationTestPartition.EXTERNAL_OOS_TEST.value)
        .sort("family")
    )
    fam_rho, fam_p = safe_spearman_with_pvalue(
        int_fam["mean_abs_phi_G"].to_numpy(),
        ext_fam["mean_abs_phi_G"].to_numpy(),
    )
    int_order = (
        family_df.filter(pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value)
        .sort("rank")["family"]
        .to_list()
    )
    ext_order = (
        family_df.filter(pl.col("partition") == EvaluationTestPartition.EXTERNAL_OOS_TEST.value)
        .sort("rank")["family"]
        .to_list()
    )

    int_feat = (
        feature_df.filter(pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value)
        .sort("feature")
    )
    ext_feat = (
        feature_df.filter(pl.col("partition") == EvaluationTestPartition.EXTERNAL_OOS_TEST.value)
        .sort("feature")
    )
    feat_rho, feat_p = safe_spearman_with_pvalue(
        int_feat["mean_abs_shap"].to_numpy(),
        ext_feat["mean_abs_shap"].to_numpy(),
    )

    return CrossPartitionConcordanceRecord(
        family_spearman_rho=fam_rho,
        family_spearman_p_value=fam_p,
        feature_spearman_rho=feat_rho,
        feature_spearman_p_value=feat_p,
        internal_family_order=[str(x) for x in int_order],
        external_family_order=[str(x) for x in ext_order],
        identical_family_ranking=(int_order == ext_order),
    )


def compute_background_sensitivity(
    *,
    bundle: FrozenModelBundle,
    train_df: pl.DataFrame,
    X_train_trans: np.ndarray,
    partition_frames: Mapping[EvaluationTestPartition, pl.DataFrame],
    partition_features: Mapping[EvaluationTestPartition, np.ndarray],
    partition_preds: Mapping[EvaluationTestPartition, np.ndarray],
    primary_computations: Mapping[EvaluationTestPartition, TreeShapComputation],
    primary_background_size: int,
    sensitivity_background_sizes: Sequence[int],
    sensitivity_eval_cap: int,
    seed: int = GLOBAL_RANDOM_SEED,
    tolerance: float = ADDITIVITY_TOLERANCE,
    n_jobs: int = -1,
) -> tuple[pl.DataFrame, list[BackgroundSensitivityRecord]]:
    feature_names = bundle.selected_feature_names
    feature_families = bundle.selected_feature_families
    rows: list[dict[str, object]] = []
    records: list[BackgroundSensitivityRecord] = []

    def _family_and_feature_vectors(
        shap_mat: np.ndarray,
        phi_0_val: float,
        y_vec: np.ndarray,
    ) -> tuple[dict[FeatureFamily, float], np.ndarray, float]:
        fam_arrays, fam_err = compute_family_attributions(
            shap_mat,
            feature_names,
            feature_families,
            phi_0_val,
            y_vec,
            tolerance=tolerance,
        )
        fam_means = {fam: float(np.mean(np.abs(fam_arrays[fam]))) for fam in FAMILY_ORDER}
        feat_means = np.mean(np.abs(shap_mat), axis=0)
        return fam_means, feat_means, fam_err

    for partition in (
        EvaluationTestPartition.CORE_INTERNAL_TEST,
        EvaluationTestPartition.EXTERNAL_OOS_TEST,
    ):
        eval_df = partition_frames[partition]
        X_eval = partition_features[partition]
        y_eval = partition_preds[partition]
        primary_comp = primary_computations[partition]

        check_idx, _, _ = sample_stratified_indices(
            eval_df,
            sample_size=sensitivity_eval_cap,
            seed=seed,
        )
        eval_scope = "full_partition" if check_idx.size == eval_df.height else "stratified_check"
        X_check = np.asarray(X_eval[check_idx], dtype=np.float64)
        y_check = np.asarray(y_eval[check_idx], dtype=np.float64)
        primary_check_shap = np.asarray(primary_comp.shap_values[check_idx], dtype=np.float64)

        ref_check_fam, ref_check_feat, _ = _family_and_feature_vectors(
            primary_check_shap,
            primary_comp.phi_0,
            y_check,
        )
        ref_full_fam, ref_full_feat, _ = _family_and_feature_vectors(
            primary_comp.shap_values,
            primary_comp.phi_0,
            y_eval,
        )
        primary_full_order = sorted(
            [f.value for f in FAMILY_ORDER],
            key=lambda f_name: (-ref_full_fam[FeatureFamily(f_name)], f_name),
        )

        for bg_size in sensitivity_background_sizes:
            if bg_size == primary_background_size:
                comp_shap = primary_check_shap
                comp_phi_0 = primary_comp.phi_0
                max_feat_err = float(
                    np.max(np.abs((comp_phi_0 + comp_shap.sum(axis=1)) - y_check))
                )
            else:
                X_bg_m, _, _ = sample_stratified_training_background(
                    train_df,
                    X_train_trans,
                    background_size=bg_size,
                    seed=seed,
                )
                comp_m = compute_interventional_treeshap(
                    bundle,
                    X_check,
                    y_check,
                    X_bg_m,
                    tolerance=tolerance,
                    n_jobs=n_jobs,
                )
                comp_shap = comp_m.shap_values
                comp_phi_0 = comp_m.phi_0
                max_feat_err = comp_m.max_abs_feature_additivity_error

            fam_means, feat_means, fam_err = _family_and_feature_vectors(
                comp_shap,
                comp_phi_0,
                y_check,
            )
            max_err = max(max_feat_err, fam_err)
            fam_rho, _ = safe_spearman_with_pvalue(
                np.asarray([ref_check_fam[f] for f in FAMILY_ORDER], dtype=np.float64),
                np.asarray([fam_means[f] for f in FAMILY_ORDER], dtype=np.float64),
            )
            feat_rho, _ = safe_spearman_with_pvalue(ref_check_feat, feat_means)
            fam_order = sorted(
                [f.value for f in FAMILY_ORDER],
                key=lambda f_name: (-fam_means[FeatureFamily(f_name)], f_name),
            )
            rank_map = {f_name: r + 1 for r, f_name in enumerate(fam_order)}
            total_imp = float(sum(fam_means.values()))

            records.append(
                BackgroundSensitivityRecord(
                    partition=partition,
                    mode=ShapPerturbationMode.INTERVENTIONAL,
                    background_size=bg_size,
                    n_eval_rows=int(X_check.shape[0]),
                    eval_scope=eval_scope,
                    family_spearman_vs_primary=fam_rho,
                    feature_spearman_vs_primary=feat_rho,
                    max_abs_additivity_error=max_err,
                    family_order=fam_order,
                    matches_primary_family_order=(fam_order == primary_full_order),
                )
            )
            for family in FAMILY_ORDER:
                n_feat = sum(1 for name in feature_names if feature_families[name] == family)
                mean_abs = fam_means[family]
                rows.append(
                    {
                        "partition": partition.value,
                        "mode": ShapPerturbationMode.INTERVENTIONAL.value,
                        "background_size": bg_size,
                        "n_eval_rows": int(X_check.shape[0]),
                        "eval_scope": eval_scope,
                        "family": family.value,
                        "mean_abs_phi_G": mean_abs,
                        "share_of_total": mean_abs / total_imp if total_imp > 0.0 else 0.0,
                        "per_feature_intensity": mean_abs / float(n_feat) if n_feat > 0 else 0.0,
                        "rank": rank_map[family.value],
                        "family_spearman_vs_primary": fam_rho,
                        "feature_spearman_vs_primary": feat_rho,
                        "max_abs_additivity_error": max_err,
                    }
                )

        path_comp = compute_tree_path_dependent_treeshap(
            bundle,
            X_eval,
            y_eval,
            tolerance=tolerance,
        )
        path_fam, path_feat, path_fam_err = _family_and_feature_vectors(
            path_comp.shap_values,
            path_comp.phi_0,
            y_eval,
        )
        path_max_err = max(path_comp.max_abs_feature_additivity_error, path_fam_err)
        path_fam_rho, _ = safe_spearman_with_pvalue(
            np.asarray([ref_full_fam[f] for f in FAMILY_ORDER], dtype=np.float64),
            np.asarray([path_fam[f] for f in FAMILY_ORDER], dtype=np.float64),
        )
        path_feat_rho, _ = safe_spearman_with_pvalue(ref_full_feat, path_feat)
        path_order = sorted(
            [f.value for f in FAMILY_ORDER],
            key=lambda f_name: (-path_fam[FeatureFamily(f_name)], f_name),
        )
        path_rank_map = {f_name: r + 1 for r, f_name in enumerate(path_order)}
        path_total_imp = float(sum(path_fam.values()))

        records.append(
            BackgroundSensitivityRecord(
                partition=partition,
                mode=ShapPerturbationMode.TREE_PATH_DEPENDENT,
                background_size=0,
                n_eval_rows=int(X_eval.shape[0]),
                eval_scope="full_partition",
                family_spearman_vs_primary=path_fam_rho,
                feature_spearman_vs_primary=path_feat_rho,
                max_abs_additivity_error=path_max_err,
                family_order=path_order,
                matches_primary_family_order=(path_order == primary_full_order),
            )
        )
        for family in FAMILY_ORDER:
            n_feat = sum(1 for name in feature_names if feature_families[name] == family)
            mean_abs = path_fam[family]
            rows.append(
                {
                    "partition": partition.value,
                    "mode": ShapPerturbationMode.TREE_PATH_DEPENDENT.value,
                    "background_size": 0,
                    "n_eval_rows": int(X_eval.shape[0]),
                    "eval_scope": "full_partition",
                    "family": family.value,
                    "mean_abs_phi_G": mean_abs,
                    "share_of_total": mean_abs / path_total_imp if path_total_imp > 0.0 else 0.0,
                    "per_feature_intensity": mean_abs / float(n_feat) if n_feat > 0 else 0.0,
                    "rank": path_rank_map[family.value],
                    "family_spearman_vs_primary": path_fam_rho,
                    "feature_spearman_vs_primary": path_feat_rho,
                    "max_abs_additivity_error": path_max_err,
                }
            )

    schema: dict[str, pl.DataType] = {
        "partition": pl.String,
        "mode": pl.String,
        "background_size": pl.Int64,
        "n_eval_rows": pl.Int64,
        "eval_scope": pl.String,
        "family": pl.String,
        "mean_abs_phi_G": pl.Float64,
        "share_of_total": pl.Float64,
        "per_feature_intensity": pl.Float64,
        "rank": pl.Int64,
        "family_spearman_vs_primary": pl.Float64,
        "feature_spearman_vs_primary": pl.Float64,
        "max_abs_additivity_error": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema), records
