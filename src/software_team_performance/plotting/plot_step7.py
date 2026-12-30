from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from software_team_performance.evaluation.config import EvaluationTestPartition
from software_team_performance.explanation.config import FAMILY_ORDER
from software_team_performance.features_targets.config import FeatureFamily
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

FAMILY_DISPLAY_NAMES: dict[str, str] = {
    FeatureFamily.LOCAL.value: "Local (CAS)",
    FeatureFamily.GLOBAL.value: "Global (CAS)",
    FeatureFamily.CONTEXTUAL.value: "Contextual (CAS)",
    FeatureFamily.TEMPORAL.value: "Temporal",
}

FAMILY_COLORS: dict[str, tuple[float, float, float]] = {
    FeatureFamily.LOCAL.value: COLOR_TEAL,
    FeatureFamily.GLOBAL.value: COLOR_PURPLE,
    FeatureFamily.CONTEXTUAL.value: COLOR_AMBER,
    FeatureFamily.TEMPORAL.value: COLOR_SLATE_MED,
}


def _short_feature_label(name: str) -> str:
    prefixes = ("local_", "global_", "contextual_", "temporal_")
    for pref in prefixes:
        if name.startswith(pref):
            tag = pref.rstrip("_").capitalize()
            return f"[{tag[0]}] {name[len(pref):]}"
    return name


def save_family_importance_comparison_plot(
    family_df: pl.DataFrame,
    output_path: Path,
    *,
    target_label: str = "TPS",
    external_cluster_label: str = "External OOS Test (30 repo clusters)",
    compact_thesis: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    internal_df = family_df.filter(
        pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value
    )
    order_families = internal_df.sort("rank")["family"].to_list()
    y_pos = np.arange(len(order_families), dtype=np.float64)
    bar_h = 0.34

    if compact_thesis:
        fig, axes = plt.subplots(2, 1, figsize=(8.8, 7.2), dpi=300, sharey=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300, sharey=True)
    panels = (
        ("mean_abs_phi_G", "ci95_low", "ci95_high", r"Grouped Family Importance $\bar{I}_G = \mathbb{E}[|\Phi_G(x)|]$"),
        ("per_feature_intensity", "per_feature_ci95_low", "per_feature_ci95_high", r"Per-Feature Intensity $\bar{I}_G / |G|$"),
    )
    part_specs = (
        (EvaluationTestPartition.CORE_INTERNAL_TEST.value, "15% Internal Test (103 org clusters)", COLOR_TEAL, -bar_h / 2),
        (EvaluationTestPartition.EXTERNAL_OOS_TEST.value, external_cluster_label, COLOR_AMBER, bar_h / 2),
    )

    for ax_idx, (val_col, lo_col, hi_col, xlabel_txt) in enumerate(panels):
        ax = axes[ax_idx]
        max_hi = float(family_df[hi_col].max() or 1.0)
        pad_x = max_hi * 0.018
        for p_key, p_label, p_color, offset in part_specs:
            p_sub = family_df.filter(pl.col("partition") == p_key)
            row_map = {str(r["family"]): r for r in p_sub.to_dicts()}
            vals = np.asarray([float(row_map[f][val_col]) for f in order_families], dtype=np.float64)
            los = np.asarray([float(row_map[f][lo_col]) for f in order_families], dtype=np.float64)
            his = np.asarray([float(row_map[f][hi_col]) for f in order_families], dtype=np.float64)
            xerr = np.vstack([np.maximum(0.0, vals - los), np.maximum(0.0, his - vals)])
            ax.barh(
                y_pos + offset,
                vals,
                height=bar_h,
                xerr=xerr,
                color=p_color,
                alpha=0.88,
                capsize=3.5,
                error_kw={"elinewidth": 1.4, "ecolor": COLOR_SLATE_DARK},
                label=p_label if ax_idx == 0 else None,
            )
            for idx, (val, hi) in enumerate(zip(vals, his, strict=True)):
                if ax_idx == 0:
                    share = float(row_map[order_families[idx]]["share_of_total"]) * 100.0
                    txt = f"{val:.4f} ({share:.1f}%)"
                else:
                    txt = f"{val:.4f}"
                ax.text(
                    hi + pad_x,
                    y_pos[idx] + offset,
                    txt,
                    va="center",
                    fontsize=8.2,
                    color=COLOR_SLATE_DARK,
                )

        ax.set_xlabel(xlabel_txt, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_xlim(0.0, ax.get_xlim()[1] * 1.24)

    y_labels = [
        f"{FAMILY_DISPLAY_NAMES[f]}\n(|G| = {int(internal_df.filter(pl.col('family') == f)['n_features'][0])})"
        for f in order_families
    ]
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels, fontsize=9.8, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.8)

    fig.suptitle(
        f"Sub-RQ3 ({target_label}): Exact Interventional TreeSHAP Grouped Family Attribution (Internal vs. External OOS)",
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _draw_beeswarm_panel(
    ax: plt.Axes,
    feature_list: Sequence[str],
    feature_index_map: Mapping[str, int],
    shap_values: np.ndarray,
    X_trans: np.ndarray,
    *,
    title: str,
    seed: int,
    target_label: str = "TPS",
) -> plt.cm.ScalarMappable:
    rng = np.random.default_rng(seed)
    n_rows = shap_values.shape[0]
    sample_cap = min(1500, n_rows)
    if n_rows > sample_cap:
        row_idx = rng.choice(n_rows, size=sample_cap, replace=False)
    else:
        row_idx = np.arange(n_rows, dtype=np.int64)

    cmap = plt.get_cmap("coolwarm")
    norm = plt.Normalize(vmin=-2.5, vmax=2.5)

    ax.axvline(0.0, color=COLOR_SLATE_DARK, linestyle="--", linewidth=1.0, alpha=0.8)
    for y_idx, feat_name in enumerate(feature_list):
        col_idx = feature_index_map[feat_name]
        s_vals = shap_values[row_idx, col_idx]
        x_vals = np.clip(X_trans[row_idx, col_idx], -2.5, 2.5)
        jitter = rng.normal(0.0, 0.14, size=row_idx.size)
        jitter = np.clip(jitter, -0.34, 0.34)
        ax.scatter(
            s_vals,
            np.full(row_idx.size, float(y_idx)) + jitter,
            c=x_vals,
            cmap=cmap,
            norm=norm,
            s=8.5,
            alpha=0.62,
            edgecolors="none",
            rasterized=True,
        )

    ax.set_yticks(np.arange(len(feature_list)))
    ax.set_yticklabels([_short_feature_label(f) for f in feature_list], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel(rf"TreeSHAP Attribution $\phi_j(x_i)$ on {target_label}", fontsize=9.8, fontweight="bold")
    ax.set_title(title, fontsize=10.8, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    return sm


def save_beeswarm_top_and_cas_plot(
    feature_importance_df: pl.DataFrame,
    selected_feature_names: Sequence[str],
    selected_feature_families: Mapping[str, FeatureFamily],
    shap_values_internal: np.ndarray,
    X_trans_internal: np.ndarray,
    output_path: Path,
    *,
    seed: int = 1984,
    target_label: str = "TPS",
    compact_thesis: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    int_feat_df = feature_importance_df.filter(
        pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value
    ).sort("overall_rank")
    top15_features = [str(x) for x in int_feat_df.head(15)["feature"].to_list()]
    cas_features = [
        str(x)
        for x in int_feat_df.filter(
            pl.col("family").is_in(
                [
                    FeatureFamily.LOCAL.value,
                    FeatureFamily.GLOBAL.value,
                    FeatureFamily.CONTEXTUAL.value,
                ]
            )
        )["feature"].to_list()
    ]
    feature_index_map = {name: idx for idx, name in enumerate(selected_feature_names)}

    if compact_thesis:
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(9.2, 10.2),
            dpi=300,
            gridspec_kw={"height_ratios": [15, 10]},
        )
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8), dpi=300)
    _draw_beeswarm_panel(
        axes[0],
        top15_features,
        feature_index_map,
        shap_values_internal,
        X_trans_internal,
        title="(a) Top 15 Predictors Overall (15% Internal Test)",
        seed=seed,
        target_label=target_label,
    )
    sm = _draw_beeswarm_panel(
        axes[1],
        cas_features,
        feature_index_map,
        shap_values_internal,
        X_trans_internal,
        title="(b) All 10 Retained CAS Features [Local, Global, Contextual]",
        seed=seed + 1,
        target_label=target_label,
    )

    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
    cbar.set_label("Standardised Feature Value (z-score, clipped [-2.5, 2.5])", fontsize=9.2)
    fig.suptitle(
        f"Directional TreeSHAP Distributions ({target_label}): Top Predictors vs. CAS Features",
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_cas_nonlinear_dependence_plot(
    feature_importance_df: pl.DataFrame,
    sample_values_df: pl.DataFrame,
    raw_test_df: pl.DataFrame,
    output_path: Path,
    *,
    seed: int = 1984,
    target_label: str = "TPS",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    int_feat_df = feature_importance_df.filter(
        pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value
    ).sort("overall_rank")
    cas_families = (FeatureFamily.LOCAL, FeatureFamily.GLOBAL, FeatureFamily.CONTEXTUAL)
    top_cas: list[tuple[FeatureFamily, str, float]] = []
    for fam in cas_families:
        row = int_feat_df.filter(pl.col("family") == fam.value).head(1).to_dicts()[0]
        top_cas.append((fam, str(row["feature"]), float(row["spearman_feature_vs_shap"])))

    int_sample_df = sample_values_df.filter(
        pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value
    )
    joined_df = int_sample_df.join(
        raw_test_df.select(["sample_id", *[feat for _, feat, _ in top_cas]]),
        on="sample_id",
        how="left",
    )

    rng = np.random.default_rng(seed)
    n_rows = joined_df.height
    sub_idx = rng.choice(n_rows, size=min(3000, n_rows), replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=300)
    for ax_idx, (fam, feat_name, rho_dir) in enumerate(top_cas):
        ax = axes[ax_idx]
        x_raw = joined_df[feat_name].cast(pl.Float64).to_numpy()
        y_shap = joined_df[f"shap_{feat_name}"].cast(pl.Float64).to_numpy()
        valid = np.isfinite(x_raw) & np.isfinite(y_shap)
        x_v = x_raw[valid]
        y_v = y_shap[valid]

        q_lo, q_hi = np.quantile(x_v, [0.01, 0.99])
        keep = (x_v >= q_lo) & (x_v <= q_hi)
        x_k = x_v[keep]
        y_k = y_v[keep]

        plot_idx = sub_idx[sub_idx < x_k.size] if x_k.size > 0 else np.arange(0)
        if x_k.size > 2500:
            plot_idx = rng.choice(x_k.size, size=2500, replace=False)
        else:
            plot_idx = np.arange(x_k.size, dtype=np.int64)

        color = FAMILY_COLORS[fam.value]
        ax.axhline(0.0, color=COLOR_GRAY, linestyle="--", linewidth=1.0, alpha=0.8)
        ax.scatter(
            x_k[plot_idx],
            y_k[plot_idx],
            s=10,
            alpha=0.22,
            color=color,
            edgecolors="none",
            rasterized=True,
        )

        qs = np.linspace(0.0, 1.0, 11)
        edges = np.unique(np.quantile(x_k, qs))
        if edges.size >= 3:
            mids: list[float] = []
            meds: list[float] = []
            q25s: list[float] = []
            q75s: list[float] = []
            for b_idx in range(edges.size - 1):
                if b_idx == edges.size - 2:
                    mask = (x_k >= edges[b_idx]) & (x_k <= edges[b_idx + 1])
                else:
                    mask = (x_k >= edges[b_idx]) & (x_k < edges[b_idx + 1])
                if int(np.sum(mask)) >= 5:
                    mids.append(float(np.median(x_k[mask])))
                    meds.append(float(np.median(y_k[mask])))
                    q25s.append(float(np.percentile(y_k[mask], 25.0)))
                    q75s.append(float(np.percentile(y_k[mask], 75.0)))
            if mids:
                ax.fill_between(mids, q25s, q75s, color=COLOR_SLATE_DARK, alpha=0.16)
                ax.plot(mids, meds, color=COLOR_SLATE_DARK, linewidth=2.1, marker="o", markersize=4.0)

        ax.set_title(
            f"{FAMILY_DISPLAY_NAMES[fam.value]}\n{feat_name}\n" + rf"(Spearman $\rho = {rho_dir:+.3f}$)",
            fontsize=9.6,
            fontweight="bold",
        )
        ax.set_xlabel("Unscaled Feature Value (1%-99% range)", fontsize=9.2)
        if ax_idx == 0:
            ax.set_ylabel(r"TreeSHAP Attribution $\phi_j(x_i)$", fontsize=9.8, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)

    fig.suptitle(
        f"Nonlinear TreeSHAP Dependence Curves for Top CAS Predictors ({target_label}, 15% Internal Test)",
        fontsize=12.2,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_heuristics_and_waterfall_plot(
    family_df: pl.DataFrame,
    sample_values_df: pl.DataFrame,
    output_path: Path,
    *,
    target_label: str = "TPS",
    pred_col_name: str = "y_pred_tps",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    int_fam = family_df.filter(
        pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value
    ).sort("rank")
    order_fams = [str(x) for x in int_fam["family"].to_list()]
    shap_shares = int_fam["share_of_total"].to_numpy() * 100.0
    weight_shares = int_fam["xgb_split_weight_share"].to_numpy() * 100.0
    gain_shares = int_fam["xgb_gain_share"].to_numpy() * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=300)

    ax_left = axes[0]
    x_pos = np.arange(len(order_fams), dtype=np.float64)
    bar_w = 0.25
    ax_left.bar(x_pos - bar_w, shap_shares, width=bar_w, color=COLOR_TEAL, label=r"Exact TreeSHAP Share $S_G$")
    ax_left.bar(x_pos, weight_shares, width=bar_w, color=COLOR_AMBER, label="XGBoost Split Weight Share")
    ax_left.bar(x_pos + bar_w, gain_shares, width=bar_w, color=COLOR_SLATE_MED, label="XGBoost Split Gain Share")

    for idx in range(len(order_fams)):
        ax_left.text(x_pos[idx] - bar_w, shap_shares[idx] + 1.0, f"{shap_shares[idx]:.1f}%", ha="center", fontsize=8.0)
        ax_left.text(x_pos[idx], weight_shares[idx] + 1.0, f"{weight_shares[idx]:.1f}%", ha="center", fontsize=8.0)
        ax_left.text(x_pos[idx] + bar_w, gain_shares[idx] + 1.0, f"{gain_shares[idx]:.1f}%", ha="center", fontsize=8.0)

    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels([FAMILY_DISPLAY_NAMES[f] for f in order_fams], fontsize=9.4, fontweight="bold")
    ax_left.set_ylabel("Family Share of Total Attribution (%)", fontsize=10.0, fontweight="bold")
    ax_left.set_ylim(0.0, max(float(np.max(shap_shares)), float(np.max(weight_shares)), float(np.max(gain_shares))) * 1.18)
    ax_left.set_title("(a) TreeSHAP vs. Split-Weight & Gain Heuristics (Table 3)", fontsize=10.6, fontweight="bold")
    ax_left.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax_left.grid(axis="y", linestyle=":", alpha=0.45)

    int_samples = sample_values_df.filter(
        pl.col("partition") == EvaluationTestPartition.CORE_INTERNAL_TEST.value
    ).sort(pred_col_name)
    low_row = int_samples.row(int(0.05 * int_samples.height), named=True)
    high_row = int_samples.row(int(0.95 * int_samples.height), named=True)

    ax_right = axes[1]
    phi_0 = float(high_row["phi_0"])
    max_x_ref = max(float(high_row[pred_col_name]), phi_0)
    text_pad = max_x_ref * 0.015
    step_labels = [r"Base $\phi_0$"] + [FAMILY_DISPLAY_NAMES[f] for f in order_fams] + [r"Pred $\hat{f}(x)$"]
    y_slots = np.arange(len(step_labels), dtype=np.float64)

    def _draw_waterfall(row_dict: dict[str, object], y_offset: float, tag: str, line_color: tuple[float, float, float]) -> None:
        running = phi_0
        ax_right.barh(
            y_slots[0] + y_offset,
            phi_0,
            height=0.30,
            color=COLOR_SLATE_LIGHT,
            edgecolor=line_color,
            linewidth=1.1,
        )
        ax_right.text(phi_0 + text_pad, y_slots[0] + y_offset, f"{phi_0:.3f}", va="center", fontsize=7.8)
        for idx, fam_name in enumerate(order_fams, start=1):
            delta = float(row_dict[f"phi_family_{fam_name}"])
            left_edge = running if delta >= 0.0 else running + delta
            bar_color = COLOR_TEAL if delta >= 0.0 else COLOR_RED
            ax_right.barh(
                y_slots[idx] + y_offset,
                abs(delta),
                left=left_edge,
                height=0.30,
                color=bar_color,
                alpha=0.82,
                edgecolor=line_color,
                linewidth=0.9,
            )
            running += delta
            text_x = max(left_edge + abs(delta), running) + text_pad
            ax_right.text(text_x, y_slots[idx] + y_offset, f"{delta:+.3f}", va="center", fontsize=7.8)
        y_hat = float(row_dict[pred_col_name])
        ax_right.barh(
            y_slots[-1] + y_offset,
            y_hat,
            height=0.30,
            color=line_color,
            alpha=0.90,
        )
        ax_right.text(
            y_hat + text_pad,
            y_slots[-1] + y_offset,
            f"{y_hat:.3f} ({tag})",
            va="center",
            fontsize=7.8,
            fontweight="bold",
        )

    _draw_waterfall(high_row, -0.17, f"High: {high_row['repo_name']}", COLOR_SLATE_DARK)
    _draw_waterfall(low_row, 0.17, f"Low: {low_row['repo_name']}", COLOR_PURPLE)

    ax_right.axvline(phi_0, color=COLOR_GRAY, linestyle="--", linewidth=1.0, alpha=0.8)
    ax_right.set_yticks(y_slots)
    ax_right.set_yticklabels(step_labels, fontsize=9.2, fontweight="bold")
    ax_right.invert_yaxis()
    ax_right.set_xlabel(f"Predicted {target_label} & Additive Family Contributions", fontsize=10.0, fontweight="bold")
    min_x = min(0.0, float(low_row[pred_col_name]) * 1.15)
    ax_right.set_xlim(min_x, max_x_ref * 1.48)
    ax_right.set_title(f"(b) Exact Family Waterfalls: 95th vs. 5th Percentile {target_label}", fontsize=10.6, fontweight="bold")
    ax_right.grid(axis="x", linestyle=":", alpha=0.45)

    legend_handles = [
        mpatches.Patch(color=COLOR_TEAL, alpha=0.82, label="Positive Family Effect"),
        mpatches.Patch(color=COLOR_RED, alpha=0.82, label="Negative Family Effect"),
        mpatches.Patch(color=COLOR_SLATE_DARK, label=f"High-{target_label} Repo (95th pct)"),
        mpatches.Patch(color=COLOR_PURPLE, label=f"Low-{target_label} Repo (5th pct)"),
    ]
    ax_right.legend(handles=legend_handles, loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Methodological Contrast (TreeSHAP vs. Heuristics) & Exact Additive Family Waterfalls",
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path
