from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from software_team_performance.evaluation.config import EvaluationTestPartition
from software_team_performance.evaluation.metrics import aggregate_repo_losses
from software_team_performance.evaluation.schemas import Step6EvaluationManifest
from software_team_performance.plotting.plot_step4 import (
    COLOR_AMBER,
    COLOR_GRAY,
    COLOR_PURPLE,
    COLOR_RED,
    COLOR_SLATE_DARK,
    COLOR_SLATE_LIGHT,
    COLOR_SLATE_MED,
    COLOR_TEAL,
)
from software_team_performance.training.config import LearnerKind, TargetKind


def _learner_color(learner: str) -> tuple[float, float, float]:
    if learner == LearnerKind.XGBOOST.value:
        return COLOR_TEAL
    if learner == LearnerKind.ELASTICNET.value:
        return COLOR_SLATE_MED
    return COLOR_AMBER


def _learner_label(learner: str) -> str:
    if learner == LearnerKind.XGBOOST.value:
        return "XGBoost"
    if learner == LearnerKind.ELASTICNET.value:
        return "ElasticNet"
    return "Naive Baseline"


def save_main_rq_oos_forest_plot(
    bootstrap_df: pl.DataFrame,
    manifest: Step6EvaluationManifest,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    model_df = bootstrap_df.filter(pl.col("record_kind") == "model_metric")
    cluster_map = {s.partition.value: s for s in manifest.cluster_bootstrap_summaries}

    metrics_spec = (
        ("mase", "MASE (< 1.0 beats train naive)", 1.0),
        ("skill_rmse", "RMSE Skill (> 0.0 beats test naive)", 0.0),
        ("spearman_rho", "Spearman Rank Correlation", None),
    )
    partitions = (
        (EvaluationTestPartition.CORE_INTERNAL_TEST.value, "15% Internal Test"),
        (EvaluationTestPartition.EXTERNAL_OOS_TEST.value, "External OOS"),
    )
    targets = (
        (TargetKind.TPS.value, "Composite TPS"),
        (TargetKind.NATIVE_PR.value, "Native PR"),
    )
    learners = (
        LearnerKind.NAIVE.value,
        LearnerKind.ELASTICNET.value,
        LearnerKind.XGBOOST.value,
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.8), dpi=300, sharey=True)
    row_labels: list[str] = []
    for t_key, t_label in targets:
        for p_key, p_label in partitions:
            csum = cluster_map[p_key]
            unit_lbl = "orgs" if csum.cluster_unit.value == "org_name" else "repos"
            row_labels.append(f"{t_label}\n{p_label} ({csum.n_clusters} {unit_lbl})")

    y_base = np.arange(len(row_labels), dtype=np.float64)
    offsets = {
        LearnerKind.NAIVE.value: 0.22,
        LearnerKind.ELASTICNET.value: 0.0,
        LearnerKind.XGBOOST.value: -0.22,
    }

    for ax_idx, (metric_key, metric_title, ref_line) in enumerate(metrics_spec):
        ax = axes[ax_idx]
        if ref_line is not None:
            ax.axvline(ref_line, color=COLOR_RED, linestyle="--", linewidth=1.1, alpha=0.85)
        for row_idx, (t_key, _) in enumerate(targets):
            for p_idx, (p_key, _) in enumerate(partitions):
                y_slot = y_base[row_idx * 2 + p_idx]
                for l_key in learners:
                    sub = model_df.filter(
                        (pl.col("partition") == p_key)
                        & (pl.col("target_scope") == t_key)
                        & (pl.col("learner_or_pair") == l_key)
                        & (pl.col("metric") == metric_key)
                    )
                    pt = float(sub["point_estimate"][0])
                    lo = float(sub["ci95_low"][0])
                    hi = float(sub["ci95_high"][0])
                    y_val = y_slot + offsets[l_key]
                    color = _learner_color(l_key)
                    label = _learner_label(l_key) if (ax_idx == 0 and row_idx == 0 and p_idx == 0) else None
                    ax.errorbar(
                        pt,
                        y_val,
                        xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
                        fmt="o",
                        color=color,
                        ecolor=color,
                        elinewidth=1.8,
                        capsize=3.5,
                        markersize=6.2,
                        label=label,
                    )
                    ax.text(
                        hi + 0.012,
                        y_val,
                        f"{pt:.3f}",
                        va="center",
                        ha="left",
                        fontsize=7.8,
                        color=COLOR_SLATE_DARK,
                    )
        ax.axhline(1.5, color=COLOR_SLATE_LIGHT, linewidth=1.2)
        ax.set_title(metric_title, loc="left", fontsize=10.5, fontweight="bold", color=COLOR_SLATE_DARK)
        ax.grid(axis="x", alpha=0.25, linestyle=":")
        ax.invert_yaxis()
        x_lo, x_hi = ax.get_xlim()
        ax.set_xlim(x_lo, x_hi + 0.14 * max(0.2, x_hi - x_lo))

    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels(row_labels, fontsize=9.0, color=COLOR_SLATE_DARK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9.2,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.55, 0.935),
    )
    fig.suptitle(
        "Main RQ Out-of-Sample Forecasting Performance with 95% Cluster-Bootstrap Confidence Intervals (B = 1,000)",
        fontsize=12.0,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_subrq2_stability_and_paired_diffs_plot(
    cv_fold_metrics_df: pl.DataFrame,
    predictions_df: pl.DataFrame,
    manifest: Step6EvaluationManifest,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.2, 5.8), dpi=300)

    point_lookup = {
        (r.partition.value, r.target_kind.value, r.learner_kind.value): r
        for r in manifest.point_metrics
    }
    series_specs = (
        (TargetKind.TPS.value, LearnerKind.ELASTICNET.value, "TPS\nElasticNet", COLOR_SLATE_MED),
        (TargetKind.TPS.value, LearnerKind.XGBOOST.value, "TPS\nXGBoost", COLOR_TEAL),
        (TargetKind.NATIVE_PR.value, LearnerKind.ELASTICNET.value, "Native PR\nElasticNet", COLOR_AMBER),
        (TargetKind.NATIVE_PR.value, LearnerKind.XGBOOST.value, "Native PR\nXGBoost", COLOR_PURPLE),
    )

    positions = np.arange(len(series_specs), dtype=np.float64)
    box_data: list[np.ndarray] = []
    for t_key, l_key, _, _ in series_specs:
        vals = (
            cv_fold_metrics_df.filter(
                (pl.col("target_kind") == t_key) & (pl.col("learner_kind") == l_key)
            )["mase_val"]
            .to_numpy()
        )
        box_data.append(vals)

    bp = ax_left.boxplot(
        box_data,
        positions=positions,
        widths=0.45,
        patch_artist=True,
        medianprops={"color": COLOR_SLATE_DARK, "linewidth": 1.6},
        whiskerprops={"color": COLOR_GRAY, "linewidth": 1.1},
        capprops={"color": COLOR_GRAY, "linewidth": 1.1},
    )
    for patch, (_, _, _, color) in zip(bp["boxes"], series_specs, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)

    for idx, (t_key, l_key, _, _) in enumerate(series_specs):
        int_mase = point_lookup[(EvaluationTestPartition.CORE_INTERNAL_TEST.value, t_key, l_key)].mase
        ext_mase = point_lookup[(EvaluationTestPartition.EXTERNAL_OOS_TEST.value, t_key, l_key)].mase
        ax_left.scatter(
            idx - 0.12,
            int_mase,
            marker="D",
            s=52,
            color=COLOR_SLATE_DARK,
            zorder=5,
            label="15% Internal Test" if idx == 0 else None,
        )
        ax_left.scatter(
            idx + 0.12,
            ext_mase,
            marker="^",
            s=62,
            color=COLOR_RED,
            zorder=5,
            label="External OOS Test" if idx == 0 else None,
        )

    ax_left.axhline(1.0, color=COLOR_RED, linestyle="--", linewidth=1.1, label="Train Naive (MASE = 1.0)")
    ax_left.set_xticks(positions)
    ax_left.set_xticklabels([spec[2] for spec in series_specs], fontsize=9.2)
    ax_left.set_ylabel("Scale-Free MASE", fontsize=10.0)
    ax_left.set_title(
        "(a) Sub-RQ2: 10-CV Fold Spread vs. OOS Test MASE",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_left.legend(frameon=False, fontsize=8.4, loc="upper left")
    ax_left.grid(axis="y", alpha=0.25, linestyle=":")

    train_naive_map = {
        TargetKind.TPS: point_lookup[("core_internal_test", "tps", "xgboost")].train_naive_mae,
        TargetKind.NATIVE_PR: point_lookup[("core_internal_test", "native_pr", "xgboost")].train_naive_mae,
    }
    paired_lookup = {(r.partition.value, r.comparison_name): r for r in manifest.paired_repo_tests}

    diff_specs = (
        ("core_internal_test", "tps_vs_native_pr_xgboost_mase", "Internal: XGB\n(PR - TPS MASE)"),
        ("core_internal_test", "tps_vs_native_pr_elasticnet_mase", "Internal: EN\n(PR - TPS MASE)"),
        ("external_oos_test", "tps_vs_native_pr_xgboost_mase", "External: XGB\n(PR - TPS MASE)"),
        ("external_oos_test", "tps_vs_native_pr_elasticnet_mase", "External: EN\n(PR - TPS MASE)"),
    )
    repo_frames = {
        part: aggregate_repo_losses(predictions_df, EvaluationTestPartition(part), train_naive_map)
        for part in ("core_internal_test", "external_oos_test")
    }
    diff_arrays: list[np.ndarray] = []
    for part, comp_name, _ in diff_specs:
        rdf = repo_frames[part]
        learner = "xgboost" if "xgboost" in comp_name else "elasticnet"
        diffs = (rdf[f"native_pr_{learner}_mase"] - rdf[f"tps_{learner}_mase"]).to_numpy()
        diff_arrays.append(diffs)

    y_pos = np.arange(len(diff_specs), dtype=np.float64)
    ax_right.axvline(0.0, color=COLOR_RED, linestyle="--", linewidth=1.1)
    bp_r = ax_right.boxplot(
        diff_arrays,
        positions=y_pos,
        vert=False,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": COLOR_SLATE_DARK, "linewidth": 1.6},
    )
    colors_r = [COLOR_TEAL, COLOR_SLATE_MED, COLOR_TEAL, COLOR_SLATE_MED]
    for patch, col in zip(bp_r["boxes"], colors_r, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.4)
        patch.set_edgecolor(col)

    for idx, (part, comp_name, _) in enumerate(diff_specs):
        rec = paired_lookup[(part, comp_name)]
        q75 = float(np.percentile(diff_arrays[idx], 75.0))
        q95 = float(np.percentile(diff_arrays[idx], 95.0))
        anchor = max(q75, q95) * 0.55 if q95 > 0 else q75 + 0.05
        ax_right.text(
            anchor,
            idx - 0.31,
            f"p_Holm={rec.p_holm:.3g}, delta={rec.cliffs_delta:.2f} ({rec.cliffs_magnitude.value})",
            fontsize=7.9,
            color=COLOR_SLATE_DARK,
            ha="left",
            va="center",
        )

    ax_right.set_yticks(y_pos)
    ax_right.set_yticklabels([spec[2] for spec in diff_specs], fontsize=9.0)
    ax_right.invert_yaxis()
    ax_right.set_xlabel("Repository Paired MASE Difference (Native PR - TPS; > 0 favours TPS)", fontsize=9.5)
    ax_right.set_title(
        "(b) Repository-Aggregated Sub-RQ2 Paired Differences",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_right.grid(axis="x", alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_stratification_region_activity_plot(
    stratification_df: pl.DataFrame,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=300)

    tps_sub = stratification_df.filter(
        (pl.col("target_kind") == TargetKind.TPS.value)
        & (pl.col("learner_kind").is_in([LearnerKind.NAIVE.value, LearnerKind.ELASTICNET.value, LearnerKind.XGBOOST.value]))
    )

    subregions_df = (
        tps_sub.filter(pl.col("dimension") == "subregion")
        .with_columns(
            pl.when(pl.col("partition") == "core_internal_test")
            .then(pl.lit("Internal: ") + pl.col("stratum"))
            .otherwise(pl.lit("Ext OOS: ") + pl.col("stratum"))
            .alias("region_label")
        )
    )
    region_order = (
        subregions_df.filter(pl.col("learner_kind") == LearnerKind.XGBOOST.value)
        .sort(["partition", "n_rows"], descending=[False, True])["region_label"]
        .to_list()
    )
    y_reg = np.arange(len(region_order), dtype=np.float64)
    offsets = {
        LearnerKind.NAIVE.value: -0.24,
        LearnerKind.ELASTICNET.value: 0.0,
        LearnerKind.XGBOOST.value: 0.24,
    }
    for l_key in (LearnerKind.NAIVE.value, LearnerKind.ELASTICNET.value, LearnerKind.XGBOOST.value):
        vals = []
        for reg_lbl in region_order:
            match = subregions_df.filter(
                (pl.col("region_label") == reg_lbl) & (pl.col("learner_kind") == l_key)
            )
            vals.append(float(match["mase"][0]))
        ax_left.barh(
            y_reg + offsets[l_key],
            vals,
            height=0.22,
            color=_learner_color(l_key),
            label=_learner_label(l_key),
        )
    ax_left.axvline(1.0, color=COLOR_RED, linestyle="--", linewidth=1.1)
    ax_left.set_yticks(y_reg)
    ax_left.set_yticklabels(region_order, fontsize=8.8)
    ax_left.invert_yaxis()
    ax_left.set_xlabel("TPS MASE", fontsize=10.0)
    ax_left.set_title(
        "(a) TPS MASE Across Subregions (Internal & External OOS)",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_left.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax_left.grid(axis="x", alpha=0.25, linestyle=":")

    act_df = tps_sub.filter(pl.col("dimension") == "past_activity_tier_tertile")
    tiers = ("Low", "Medium", "High")
    part_specs = (
        ("core_internal_test", "Internal"),
        ("external_oos_test", "External OOS"),
    )
    tier_labels: list[str] = []
    for p_key, p_lbl in part_specs:
        for t_lbl in tiers:
            has_tier = (
                act_df.filter((pl.col("partition") == p_key) & (pl.col("stratum") == t_lbl)).height > 0
            )
            if has_tier:
                tier_labels.append(f"{p_lbl}\n{t_lbl}")

    x_act = np.arange(len(tier_labels), dtype=np.float64)
    bar_w = 0.24
    for l_idx, l_key in enumerate(
        (LearnerKind.NAIVE.value, LearnerKind.ELASTICNET.value, LearnerKind.XGBOOST.value)
    ):
        vals = []
        for p_key, p_lbl in part_specs:
            for t_lbl in tiers:
                sub = act_df.filter(
                    (pl.col("partition") == p_key)
                    & (pl.col("stratum") == t_lbl)
                    & (pl.col("learner_kind") == l_key)
                )
                if sub.height > 0:
                    vals.append(float(sub["rmse"][0]))
        ax_right.bar(
            x_act + (l_idx - 1) * bar_w,
            vals,
            width=bar_w,
            color=_learner_color(l_key),
            label=_learner_label(l_key),
        )
    ax_right.set_xticks(x_act)
    ax_right.set_xticklabels(tier_labels, fontsize=8.8)
    ax_right.set_ylabel("TPS RMSE", fontsize=10.0)
    _, y_max_act = ax_right.get_ylim()
    ax_right.set_ylim(0.0, y_max_act * 1.14)
    ax_right.set_title(
        "(b) TPS RMSE by Causal Past Activity Tier (tau <= t)",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_right.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    ax_right.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_tps_weight_sensitivity_plot(
    weight_df: pl.DataFrame,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    scheme_order = (
        "W0_baseline",
        "W1_equal_pillars",
        "W2_flipped_subweights",
        "W3_low_rework_penalty",
        "W4_high_rework_penalty",
        "W5_low_volume_weight",
        "W6_high_volume_weight",
    )
    short_labels = ["W0", "W1", "W2", "W3", "W4", "W5", "W6"]
    x_pos = np.arange(len(scheme_order), dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2), dpi=300, sharex=True)
    panels = (
        ("core_internal_test", "mase", "(a) Internal Test: TPS MASE across W0..W6", "MASE"),
        ("external_oos_test", "mase", "(b) External OOS: TPS MASE across W0..W6", "MASE"),
        ("core_internal_test", "spearman_rho", "(c) Internal Test: TPS Spearman rho across W0..W6", "Spearman rho"),
        ("external_oos_test", "spearman_rho", "(d) External OOS: TPS Spearman rho across W0..W6", "Spearman rho"),
    )

    for ax, (p_key, metric_key, title, ylabel) in zip(axes.flat, panels, strict=True):
        for l_key in (LearnerKind.NAIVE.value, LearnerKind.ELASTICNET.value, LearnerKind.XGBOOST.value):
            vals = []
            for s_name in scheme_order:
                sub = weight_df.filter(
                    (pl.col("partition") == p_key)
                    & (pl.col("scheme_name") == s_name)
                    & (pl.col("learner_kind") == l_key)
                )
                vals.append(float(sub[metric_key][0]))
            ax.plot(
                x_pos,
                vals,
                marker="o",
                linewidth=2.0,
                markersize=5.5,
                color=_learner_color(l_key),
                label=_learner_label(l_key),
            )
        if metric_key == "mase":
            ax.axhline(1.0, color=COLOR_RED, linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_title(title, loc="left", fontsize=10.4, fontweight="bold", color=COLOR_SLATE_DARK)
        ax.set_ylabel(ylabel, fontsize=9.6)
        ax.grid(alpha=0.25, linestyle=":")
        if p_key == "core_internal_test" and metric_key == "spearman_rho":
            ax.legend(frameon=False, fontsize=8.4, loc="center right")
        else:
            ax.legend(frameon=False, fontsize=8.4)

    for ax in axes[1]:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_labels, fontsize=9.4)
        ax.set_xlabel("TPS Weight Perturbation Scheme", fontsize=9.6)

    fig.suptitle(
        "TPS Weight Sensitivity Analysis (W0-W6): Learner Ranking Stability",
        fontsize=12.0,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path
