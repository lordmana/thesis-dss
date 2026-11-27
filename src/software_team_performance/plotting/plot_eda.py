from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram


def save_attrition_waterfall_plot(
    stage_labels: Sequence[str],
    core_counts: Sequence[int],
    oos_counts: Sequence[int],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(stage_labels))
    core_m = np.asarray(core_counts, dtype=np.float64) / 1e6
    oos_k = np.asarray(oos_counts, dtype=np.float64) / 1e3

    fig, (ax_core, ax_oos) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    core_bars = ax_core.bar(x, core_m, color="#2b5c8f", width=0.58)
    ax_core.set_title("Core Partition Attrition (Millions of Events)", fontsize=11, fontweight="bold")
    ax_core.set_xticks(x)
    ax_core.set_xticklabels(stage_labels, rotation=22, ha="right", fontsize=9)
    ax_core.set_ylabel("Event Count (Millions)")
    ax_core.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(core_bars, core_counts):
        ax_core.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    oos_bars = ax_oos.bar(x, oos_k, color="#c85a32", width=0.58)
    ax_oos.set_title("External OOS Attrition (Thousands of Events)", fontsize=11, fontweight="bold")
    ax_oos.set_xticks(x)
    ax_oos.set_xticklabels(stage_labels, rotation=22, ha="right", fontsize=9)
    ax_oos.set_ylabel("Event Count (Thousands)")
    ax_oos.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(oos_bars, oos_counts):
        ax_oos.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle("Step 2 Data Preparation Attrition Across Cleaning Stages", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_overlap_comparison_plot(
    org_overlap_df: pl.DataFrame,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = org_overlap_df.sort("pre_containment_oos", descending=True)
    orgs = ordered["org_name"].to_list()
    pre_j = np.asarray(ordered["pre_jaccard"].to_list(), dtype=np.float64) * 100.0
    pre_c = np.asarray(ordered["pre_containment_oos"].to_list(), dtype=np.float64) * 100.0
    post_c = np.asarray(ordered["post_containment_oos"].to_list(), dtype=np.float64) * 100.0

    y = np.arange(len(orgs))
    height = 0.27
    fig, ax = plt.subplots(figsize=(11.5, max(5.2, 0.45 * len(orgs))), dpi=300)
    ax.barh(y - height, pre_c, height=height, label="Pre-filter OOS Containment $C_{\\mathrm{OOS}}$ (%)", color="#c85a32")
    ax.barh(y, pre_j, height=height, label="Pre-filter Jaccard $J$ (%)", color="#4c72b0")
    ax.barh(y + height, post_c, height=height, label="Post-filter $C_{\\mathrm{OOS}}$ & $J$ (%)", color="#2f9e44")

    ax.set_yticks(y)
    ax.set_yticklabels(orgs, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage (%)")
    ax.set_title("External OOS Contributor Overlap by Organisation: $J$ vs $C_{\\mathrm{OOS}}$", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    for idx, val in enumerate(pre_c):
        ax.text(val + 0.4, y[idx] - height, f"{val:.1f}%", va="center", fontsize=8)
    for idx, val in enumerate(pre_j):
        ax.text(val + 0.4, y[idx], f"{val:.3f}%", va="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_sparsity_and_skewness_plot(
    stats_df: pl.DataFrame,
    output_path: Path,
    *,
    min_nonzero_rate: float = 0.01,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = stats_df.sort("nonzero_rate", descending=False)
    cols = ordered["column"].to_list()
    empty_rate = (np.asarray(ordered["zero_or_null_rate"].to_list(), dtype=np.float64)) * 100.0
    skew_vals = np.asarray(ordered["skewness"].fill_null(0.0).to_list(), dtype=np.float64)
    log_skew = np.sign(skew_vals) * np.log10(1.0 + np.abs(skew_vals))
    kept_flags = ordered["kept"].to_list()
    bar_colors = ["#2b5c8f" if k else "#b03a2e" for k in kept_flags]

    y = np.arange(len(cols))
    fig, (ax_sp, ax_sk) = plt.subplots(1, 2, figsize=(14.5, max(7.0, 0.28 * len(cols))), dpi=300, sharey=True)
    ax_sp.barh(y, empty_rate, color=bar_colors, alpha=0.88)
    ax_sp.axvline((1.0 - min_nonzero_rate) * 100.0, color="#111111", linestyle="--", linewidth=1.2, label=f"Pruning cutoff ({(1.0 - min_nonzero_rate) * 100:.0f}%)")
    ax_sp.set_yticks(y)
    ax_sp.set_yticklabels(cols, fontsize=8)
    ax_sp.set_xlabel("Zero or Null Rate (%)")
    ax_sp.set_title("Train-Only Sparsity (Blue = Kept, Red = Pruned)", fontsize=10.5, fontweight="bold")
    ax_sp.grid(axis="x", linestyle="--", alpha=0.3)
    ax_sp.legend(loc="lower left", fontsize=8.5)

    ax_sk.barh(y, log_skew, color=bar_colors, alpha=0.88)
    ax_sk.axvline(0.0, color="#444444", linewidth=0.9)
    ax_sk.set_xlabel(r"Signed $\log_{10}(1 + |\mathrm{skewness}|)$")
    ax_sk.set_title("Train-Only Log-Scale Skewness", fontsize=10.5, fontweight="bold")
    ax_sk.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle("Step 2b Iteration 1: Raw Training Daily Panel Sparsity and Skewness", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_spearman_and_dendrogram_plot(
    feature_names: Sequence[str],
    pooled_corr: np.ndarray,
    within_repo_corr: np.ndarray,
    dendro_features: Sequence[str],
    linkage_matrix: np.ndarray,
    collinearity_threshold: float,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(19.0, 15.5), dpi=300)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], hspace=0.72, wspace=0.48)

    ax_pool = fig.add_subplot(grid[0, 0])
    ax_within = fig.add_subplot(grid[0, 1])
    ax_dendro = fig.add_subplot(grid[1, :])

    sns.heatmap(
        pooled_corr,
        ax=ax_pool,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        xticklabels=feature_names,
        yticklabels=feature_names,
        cbar_kws={"shrink": 0.75},
    )
    ax_pool.set_title("Iteration 1: Pooled Train-Only Spearman $\\rho$", fontsize=11, fontweight="bold")
    ax_pool.tick_params(axis="both", labelsize=6.5)

    sns.heatmap(
        within_repo_corr,
        ax=ax_within,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        xticklabels=feature_names,
        yticklabels=False,
        cbar_kws={"shrink": 0.75},
    )
    ax_within.set_title("Iteration 1: Within-Repo Standardised Train-Only Spearman $\\rho$", fontsize=11, fontweight="bold")
    ax_within.tick_params(axis="both", labelsize=6.5)

    dendrogram(
        linkage_matrix,
        labels=list(dendro_features),
        ax=ax_dendro,
        leaf_rotation=35,
        leaf_font_size=8,
        color_threshold=1.0 - collinearity_threshold,
    )
    ax_dendro.axhline(1.0 - collinearity_threshold, color="#b03a2e", linestyle="--", linewidth=1.3, label=f"Threshold |rho| >= {collinearity_threshold:.2f} (distance = {1.0 - collinearity_threshold:.2f})")
    ax_dendro.set_ylabel("Distance (1 - |Spearman rho|)")
    ax_dendro.set_title("Iteration 2 Demonstration: Hierarchical Collinearity Clustering on Train Daily Proxies", fontsize=11, fontweight="bold")
    ax_dendro.legend(loc="upper right", fontsize=9)
    ax_dendro.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Step 2b Two-Iteration EDA: Correlation Structure & Collinearity Dendrogram (Core Train/Val Only)", fontsize=13, fontweight="bold")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
