from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram


def save_target_distribution_plot(
    train_tps_df: pl.DataFrame,
    output_path: Path,
    *,
    compact_thesis: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pr_counts = np.asarray(train_tps_df["target_pr_merged_next_14d"].to_list(), dtype=np.float64)
    tps_vals = np.asarray(train_tps_df["tps"].to_list(), dtype=np.float64)
    v_vals = np.asarray(train_tps_df["tps_v"].to_list(), dtype=np.float64)
    q_vals = np.asarray(train_tps_df["tps_q"].to_list(), dtype=np.float64)
    r_vals = np.asarray(train_tps_df["tps_r"].to_list(), dtype=np.float64)

    if compact_thesis:
        fig, axes = plt.subplots(3, 1, figsize=(8.2, 9.0), dpi=300)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)

    axes[0].hist(np.log1p(pr_counts), bins=40, color="#2b5c8f", edgecolor="white", alpha=0.9)
    axes[0].axvline(np.log1p(np.median(pr_counts)), color="#c85a32", linestyle="--", linewidth=1.3, label=f"Median={np.median(pr_counts):.1f}")
    axes[0].set_title("Native Target: log(1 + Merged PRs)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel(r"$\log(1 + \mathrm{target\_pr\_merged\_next\_14d})$")
    axes[0].set_ylabel("Bi-week Observation Count")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    axes[1].hist(tps_vals, bins=40, color="#2f9e44", edgecolor="white", alpha=0.9)
    axes[1].axvline(float(np.mean(tps_vals)), color="#111111", linestyle="--", linewidth=1.3, label=f"Mean={np.mean(tps_vals):.3f}")
    axes[1].axvline(float(np.median(tps_vals)), color="#c85a32", linestyle=":", linewidth=1.5, label=f"Median={np.median(tps_vals):.3f}")
    axes[1].set_title("Composite Target (TPS) Preview (Train-Only [0, 1])", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel(r"$\mathrm{TPS} = Q(1 - 0.4R) + 0.2V$")
    axes[1].set_ylabel("Bi-week Observation Count")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    pillar_data = [v_vals, q_vals, r_vals]
    pillar_labels = ["Volume (V)", "Quality (Q)", "Rework (R)"]
    pillar_colors = ["#3b6998", "#2f9e44", "#c85a32"]
    bp = axes[2].boxplot(pillar_data, patch_artist=True, tick_labels=pillar_labels, showfliers=False)
    for patch, color in zip(bp["boxes"], pillar_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[2].set_title("Train-Only TPS Pillar Distributions", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Scaled Pillar Score [0, 1]")
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Step 3a & 3b: Native Merged PR Target vs. Composite TPS Preview (Core Train/Val Only)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_feature_family_distributions_plot(
    train_df: pl.DataFrame,
    selected_features_by_family: Mapping[str, Sequence[str]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    families = ["local", "global", "contextual", "temporal"]
    titles = {
        "local": "Local Dynamics (CAS)",
        "global": "Global Dynamics (CAS Graph & Inequality)",
        "contextual": "Contextual Dynamics (Scale-Free Boundaries)",
        "temporal": "Temporal Dynamics (Representative Retained Lags/Rolling)",
    }
    colors = {
        "local": "#2b5c8f",
        "global": "#2f9e44",
        "contextual": "#c85a32",
        "temporal": "#6b4c9a",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=300)
    flat_axes = axes.ravel()

    for ax, fam in zip(flat_axes, families):
        feats = list(selected_features_by_family.get(fam, ()))
        if not feats:
            ax.set_visible(False)
            continue
        series_list: list[np.ndarray] = []
        labels: list[str] = []
        for col in feats:
            vals = train_df[col].cast(pl.Float64).drop_nulls().to_numpy()
            vals = vals[np.isfinite(vals)]
            if fam == "local" and col == "local_mean_response_latency_hrs":
                vals = np.log1p(np.maximum(vals, 0.0))
                labels.append("log1p(latency_hrs)")
            elif fam == "temporal":
                vals = np.log1p(np.maximum(vals, 0.0))
                labels.append(f"log1p({col.replace('temporal_', '')})")
            else:
                labels.append(col.replace(f"{fam}_", ""))
            series_list.append(vals)

        parts = ax.violinplot(series_list, showmeans=False, showmedians=True, showextrema=False, vert=False)
        for body in parts["bodies"]:
            body.set_facecolor(colors[fam])
            body.set_alpha(0.65)
        parts["cmedians"].set_color("#111111")
        parts["cmedians"].set_linewidth(1.5)

        ax.set_yticks(np.arange(1, len(labels) + 1))
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(titles[fam], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Feature Value (log1p transformed where skewed)" if fam in ("local", "temporal") else "Feature Value")
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle("Step 3c: Retained Causal Feature Distributions Across Four Families (Core Train/Val Only)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_iteration2_collinearity_plot(
    ordered_features: Sequence[str],
    correlation_matrix: np.ndarray,
    linkage_matrix: np.ndarray,
    collinearity_threshold: float,
    kept_features: Sequence[str],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kept_set = set(kept_features)
    short_labels = [
        f"{'* ' if f in kept_set else 'x '}{f.replace('temporal_', 't:')}"
        for f in ordered_features
    ]

    fig = plt.figure(figsize=(20.0, 17.0), dpi=300)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.85], hspace=0.45)

    ax_heat = fig.add_subplot(grid[0])
    ax_dendro = fig.add_subplot(grid[1])

    sns.heatmap(
        correlation_matrix,
        ax=ax_heat,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar_kws={"shrink": 0.75, "label": "Spearman rho"},
    )
    ax_heat.set_title("Train-Only Spearman Correlation Matrix Across Candidate Step 3c Features (* Retained, x Pruned)", fontsize=11, fontweight="bold")
    ax_heat.tick_params(axis="x", labelsize=6.0, rotation=90)
    ax_heat.tick_params(axis="y", labelsize=6.0)

    dendrogram(
        linkage_matrix,
        labels=short_labels,
        ax=ax_dendro,
        leaf_rotation=90,
        leaf_font_size=6.2,
        color_threshold=1.0 - collinearity_threshold,
    )
    ax_dendro.axhline(
        1.0 - collinearity_threshold,
        color="#b03a2e",
        linestyle="--",
        linewidth=1.4,
        label=f"Pruning cutoff |rho| >= {collinearity_threshold:.2f} (distance = {1.0 - collinearity_threshold:.2f})",
    )
    ax_dendro.set_ylabel("Distance (1 - |Spearman rho|)")
    ax_dendro.set_title("Step 2b Iteration 2: Complete-Linkage Hierarchical Clustering of Candidate Features", fontsize=11, fontweight="bold")
    ax_dendro.legend(loc="upper right", fontsize=9)
    ax_dendro.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Step 2b Iteration 2: Train-Only Collinearity Audit & Cluster Pruning", fontsize=13, fontweight="bold")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_longitudinal_trajectory_plot(
    repo_tps_df: pl.DataFrame,
    repo_name: str,
    temporal_feature_col: str,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = repo_tps_df.sort("origin_date")
    dates = ordered["origin_date"].to_list()

    fig, axes = plt.subplots(5, 1, figsize=(13.5, 11.5), dpi=300, sharex=True)

    axes[0].plot(dates, ordered["tps"].to_list(), color="#1b4332", linewidth=1.6, label="Next-Bi-Week TPS")
    axes[0].plot(dates, ordered["past_tps"].to_list(), color="#74c69d", linewidth=1.2, linestyle="--", label="Trailing 14d Naive TPS")
    axes[0].set_ylabel("TPS")
    axes[0].set_title(f"Representative Core Train/Val Trajectory: {repo_name}", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(linestyle="--", alpha=0.3)

    axes[1].plot(dates, ordered["local_activity_burstiness"].to_list(), color="#2b5c8f", linewidth=1.4, label="Activity Burstiness")
    axes[1].plot(dates, ordered["local_review_reciprocity"].to_list(), color="#6baed6", linewidth=1.3, linestyle="--", label="Review Reciprocity")
    axes[1].set_ylabel("Local CAS")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(linestyle="--", alpha=0.3)

    axes[2].plot(dates, ordered["global_collaboration_density"].to_list(), color="#2f9e44", linewidth=1.4, label="Collaboration Density")
    axes[2].plot(dates, ordered["global_degree_centralization"].to_list(), color="#9ecae1", linewidth=1.3, label="Degree Centralisation")
    axes[2].plot(dates, ordered["global_comment_gini"].to_list(), color="#e6550d", linewidth=1.2, linestyle=":", label="Comment Gini")
    axes[2].set_ylabel("Global CAS")
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[2].grid(linestyle="--", alpha=0.3)

    axes[3].plot(dates, ordered["contextual_newcomer_retention_28d"].to_list(), color="#c85a32", linewidth=1.4, label="Newcomer Retention (28d)")
    axes[3].plot(dates, ordered["contextual_newcomer_ratio"].to_list(), color="#fdae6b", linewidth=1.3, label="Newcomer Ratio")
    axes[3].set_ylabel("Contextual")
    axes[3].legend(loc="upper right", fontsize=8.5)
    axes[3].grid(linestyle="--", alpha=0.3)

    axes[4].plot(dates, ordered[temporal_feature_col].to_list(), color="#6b4c9a", linewidth=1.4, label=temporal_feature_col)
    axes[4].set_ylabel("Temporal")
    axes[4].set_xlabel("Origin Date (UTC)")
    axes[4].legend(loc="upper right", fontsize=8.5)
    axes[4].grid(linestyle="--", alpha=0.3)
    axes[4].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[4].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
