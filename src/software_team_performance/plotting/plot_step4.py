from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from software_team_performance.splitting.config import EvaluationPartition
from software_team_performance.splitting.schemas import Step4SplitManifest


def _rgb(r: int, g: int, b: int) -> tuple[float, float, float]:
    return (r / 255.0, g / 255.0, b / 255.0)


COLOR_SLATE_DARK = _rgb(44, 62, 80)
COLOR_SLATE_MED = _rgb(74, 105, 144)
COLOR_SLATE_LIGHT = _rgb(214, 224, 235)
COLOR_TEAL = _rgb(22, 140, 128)
COLOR_TEAL_LIGHT = _rgb(194, 235, 229)
COLOR_RED = _rgb(192, 57, 43)
COLOR_RED_LIGHT = _rgb(245, 183, 177)
COLOR_AMBER = _rgb(217, 119, 6)
COLOR_AMBER_LIGHT = _rgb(253, 230, 184)
COLOR_PURPLE = _rgb(109, 40, 217)
COLOR_PURPLE_LIGHT = _rgb(228, 212, 250)
COLOR_GRAY = _rgb(120, 126, 134)
COLOR_GOLD = _rgb(243, 156, 18)


def save_three_partition_overview_plot(
    manifest: Step4SplitManifest,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    core_tv = manifest.outer_partitions[EvaluationPartition.CORE_TRAIN_VAL.value]
    purged = manifest.outer_partitions[EvaluationPartition.PURGED_CUTOFF_BOUNDARY.value]
    core_te = manifest.outer_partitions[EvaluationPartition.CORE_INTERNAL_TEST.value]
    ext_oos = manifest.outer_partitions[EvaluationPartition.EXTERNAL_OOS_TEST.value]
    ov = manifest.overlap_verification

    fig = plt.figure(figsize=(14.5, 8.2), dpi=300)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.55, 0.95], hspace=0.45)

    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0.0, 23.0)
    ax_a.set_ylim(0.0, 2.2)
    ax_a.axis("off")
    ax_a.set_title(
        "(a) Daily-to-Bi-Week Causal Sample Alignment (per Repository)",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )

    ax_a.add_patch(
        mpatches.FancyBboxPatch(
            (0.4, 0.72),
            12.6,
            0.82,
            boxstyle="round,pad=0.04",
            facecolor=COLOR_SLATE_LIGHT,
            edgecolor=COLOR_SLATE_MED,
            linewidth=1.2,
        )
    )
    ax_a.text(
        6.7,
        1.25,
        "Daily Historical Traces (tau <= t)",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_a.text(
        6.7,
        0.92,
        "CAS Local / Global / Contextual + Lags (3d, 7d, 10d) + Trailing Rolling (7d, 14d)",
        ha="center",
        va="center",
        fontsize=8.6,
        color=COLOR_SLATE_DARK,
    )
    for x_pos, label in [(3.0, "t - 10d"), (6.5, "t - 7d"), (10.3, "t - 3d")]:
        ax_a.plot([x_pos, x_pos], [0.56, 0.72], color=COLOR_SLATE_DARK, linewidth=1.0)
        ax_a.text(x_pos, 0.44, label, ha="center", va="top", fontsize=8.3, color=COLOR_SLATE_DARK)
    ax_a.annotate(
        "",
        xy=(12.95, 0.16),
        xytext=(0.55, 0.16),
        arrowprops={"arrowstyle": "<->", "color": COLOR_TEAL, "lw": 1.3},
    )
    ax_a.text(
        6.75,
        0.16,
        "14-day trailing rolling window & naive baseline ([t - 13d, t])",
        ha="center",
        va="center",
        fontsize=8.3,
        color=COLOR_TEAL,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
    )

    ax_a.plot([13.2, 13.2], [0.15, 1.72], color=COLOR_RED, linestyle="--", linewidth=1.6)
    ax_a.text(
        13.2,
        1.82,
        "Origin t",
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=COLOR_RED,
    )

    ax_a.add_patch(
        mpatches.FancyBboxPatch(
            (13.4, 0.72),
            6.2,
            0.82,
            boxstyle="round,pad=0.04",
            facecolor=COLOR_AMBER_LIGHT,
            edgecolor=COLOR_AMBER,
            linewidth=1.2,
        )
    )
    ax_a.text(
        16.5,
        1.25,
        "Target Bi-Week (t, t + 14d]",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_AMBER,
    )
    ax_a.text(
        16.5,
        0.92,
        "Native Merged PRs & Raw TPS Sub-Metrics",
        ha="center",
        va="center",
        fontsize=8.6,
        color=COLOR_SLATE_DARK,
    )

    ax_a.add_patch(
        mpatches.FancyBboxPatch(
            (20.0, 0.72),
            2.5,
            0.82,
            boxstyle="round,pad=0.04",
            facecolor=(0.94, 0.94, 0.95),
            edgecolor=COLOR_GRAY,
            linestyle="--",
            linewidth=1.0,
        )
    )
    ax_a.text(
        21.25,
        1.13,
        "Odd tail\nweek\ndropped",
        ha="center",
        va="center",
        fontsize=8.2,
        color=COLOR_GRAY,
    )

    ax_b = fig.add_subplot(gs[1])
    x_min = mdates.date2num(manifest.extraction_start_date)
    x_max = mdates.date2num(manifest.extraction_end_date)
    x_cut = mdates.date2num(manifest.cutoff_date)

    tv_s = mdates.date2num(core_tv.min_origin_start_date)
    tv_e = mdates.date2num(core_tv.max_target_end_date) + 1.0
    te_s = mdates.date2num(core_te.min_origin_start_date)
    te_e = mdates.date2num(core_te.max_target_end_date) + 1.0

    ax_b.barh(
        y=2.2,
        width=tv_e - tv_s,
        left=tv_s,
        height=0.58,
        color=COLOR_SLATE_LIGHT,
        edgecolor=COLOR_SLATE_DARK,
        linewidth=1.2,
    )
    ax_b.text(
        (tv_s + tv_e) / 2.0,
        2.2,
        f"85% Core Train / Val ({core_tv.n_rows:,} rows | {core_tv.n_repos} repos | {core_tv.n_orgs} orgs | 2020-09-02..2024-12-31)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )

    ax_b.barh(
        y=2.2,
        width=14.0,
        left=x_cut - 7.0,
        height=0.58,
        color=COLOR_RED_LIGHT,
        edgecolor=COLOR_RED,
        linewidth=1.0,
    )
    ax_b.barh(
        y=2.2,
        width=te_e - te_s,
        left=te_s,
        height=0.58,
        color=COLOR_AMBER_LIGHT,
        edgecolor=COLOR_AMBER,
        linewidth=1.2,
    )
    ax_b.text(
        (te_s + te_e) / 2.0,
        2.2,
        f"15% Internal Test\n{core_te.n_rows:,} rows\n{core_te.n_repos} repos / {core_te.n_orgs} orgs",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=COLOR_AMBER,
    )

    for idx, y_pos in [(0, 1.35), (1, 0.80), (9, 0.15)]:
        fold = manifest.cv_folds[idx]
        f_ts = mdates.date2num(fold.train_start_date)
        f_te = mdates.date2num(fold.train_end_date) + 1.0
        f_ps = mdates.date2num(fold.purge_start_date)
        f_pe = mdates.date2num(fold.purge_end_date) + 1.0
        f_vs = mdates.date2num(fold.val_start_date)
        f_ve = mdates.date2num(fold.val_end_date) + 1.0

        ax_b.barh(y=y_pos, width=f_te - f_ts, left=f_ts, height=0.38, color=COLOR_SLATE_MED, edgecolor=COLOR_SLATE_DARK)
        ax_b.barh(y=y_pos, width=f_pe - f_ps, left=f_ps, height=0.38, color=COLOR_RED, edgecolor=COLOR_RED)
        ax_b.barh(y=y_pos, width=f_ve - f_vs, left=f_vs, height=0.38, color=COLOR_TEAL, edgecolor=COLOR_SLATE_DARK)
        ax_b.text(f_ts - 16.0, y_pos, f"Fold {fold.fold_id}", ha="right", va="center", fontsize=8.5, color=COLOR_SLATE_DARK)
        if idx in (0, 9):
            ax_b.text((f_ts + f_te) / 2.0, y_pos, f"Train ({fold.n_train_rows:,})", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
            ax_b.text((f_vs + f_ve) / 2.0, y_pos, f"Val ({fold.n_val_rows:,})", ha="center", va="center", fontsize=7.3, color="white", fontweight="bold")

    ax_b.text(
        (tv_s + tv_e) / 2.0,
        0.47,
        "Folds 3-9 slide forward at constant 57-bi-week (798d) width, 14d purge, 10-bi-week (140d) val, 70d step",
        ha="center",
        va="center",
        fontsize=8.3,
        style="italic",
        color=COLOR_GRAY,
    )

    ax_b.axvline(x_cut, color=COLOR_RED, linestyle="--", linewidth=1.4)
    ax_b.text(
        x_cut + 10.0,
        1.15,
        f"2025-01-01 Purge\n({purged.n_rows:,} straddling\ncore rows removed)",
        ha="left",
        va="center",
        fontsize=8.0,
        color=COLOR_RED,
        fontweight="bold",
    )
    ax_b.set_xlim(x_min - 95.0, x_max + 20.0)
    ax_b.set_ylim(-0.2, 2.7)
    ax_b.set_yticks([])
    ax_b.xaxis_date()
    ax_b.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_b.set_title(
        "(b) Core Organisations: Chronological 85%/15% Partitioning, Cutoff Purge & 10-CV Sliding Windows",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_b.grid(axis="x", linestyle="--", alpha=0.25)

    ax_c = fig.add_subplot(gs[2])
    lb_s = mdates.date2num(ext_oos.min_origin_start_date)
    lb_e = x_cut
    oos_e = mdates.date2num(ext_oos.max_target_end_date) + 1.0

    ax_c.plot([x_min, lb_s], [0.55, 0.55], color=COLOR_GRAY, linestyle="--", linewidth=1.1)
    ax_c.text(
        (x_min + lb_s) / 2.0,
        0.65,
        f"Excluded from EDA, scaling, selection & training | Post-filter J = {ov.post_filter.jaccard_similarity:.1f}, C_OOS = {ov.post_filter.containment_oos:.1f} (0 shared orgs/repos)",
        ha="center",
        va="bottom",
        fontsize=8.4,
        style="italic",
        color=COLOR_GRAY,
    )
    ax_c.barh(y=0.55, width=lb_e - lb_s, left=lb_s, height=0.52, color=COLOR_SLATE_LIGHT, edgecolor=COLOR_SLATE_MED, linewidth=1.1)
    ax_c.text(
        lb_s - 10.0,
        0.15,
        f"14d lookback ({ov.external_oos_lookback_origin_rows} origins)",
        ha="right",
        va="center",
        fontsize=8.0,
        color=COLOR_SLATE_DARK,
    )
    ax_c.barh(y=0.55, width=oos_e - x_cut, left=x_cut, height=0.52, color=COLOR_PURPLE_LIGHT, edgecolor=COLOR_PURPLE, linewidth=1.2)
    ax_c.text(
        (x_cut + oos_e) / 2.0,
        0.55,
        f"External OOS Holdout\n{ext_oos.n_rows:,} rows ({ov.external_oos_biweeks_per_repo_min} bw/repo)\n{ext_oos.n_repos} repos / {ext_oos.n_orgs} orgs",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=COLOR_PURPLE,
    )
    ax_c.axvline(x_cut, color=COLOR_RED, linestyle="--", linewidth=1.4)
    ax_c.set_xlim(x_min - 95.0, x_max + 20.0)
    ax_c.set_ylim(0.0, 1.05)
    ax_c.set_yticks([])
    ax_c.xaxis_date()
    ax_c.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_c.set_xlabel("Calendar Time (UTC)", fontsize=9.8)
    ax_c.set_title(
        "(c) Unseen SE/S Asia (+ Oceania) Organisations: External Out-of-Sample (OOS) Holdout",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_c.grid(axis="x", linestyle="--", alpha=0.25)

    legend_handles = [
        mpatches.Patch(facecolor=COLOR_SLATE_MED, edgecolor=COLOR_SLATE_DARK, label="10-CV Train (57 bw / 798d)"),
        mpatches.Patch(facecolor=COLOR_TEAL, edgecolor=COLOR_SLATE_DARK, label="10-CV Val (10 bw / 140d)"),
        mpatches.Patch(facecolor=COLOR_RED, edgecolor=COLOR_RED, label="Purge Gap (14d / Cutoff)"),
        mpatches.Patch(facecolor=COLOR_AMBER_LIGHT, edgecolor=COLOR_AMBER, label="15% Core Internal Test"),
        mpatches.Patch(facecolor=COLOR_PURPLE_LIGHT, edgecolor=COLOR_PURPLE, label="External OOS Holdout"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=8.6,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        f"Step 4 Empirical Three-Partition Temporal Validation Architecture (N = {manifest.total_input_rows:,} Bi-Week Samples)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
        color=COLOR_SLATE_DARK,
    )
    fig.subplots_adjust(bottom=0.10, top=0.91)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_sliding_10cv_gantt_plot(
    manifest: Step4SplitManifest,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    fig, ax = plt.subplots(figsize=(14.5, 6.4), dpi=300)
    folds = list(manifest.cv_folds)
    for fold in folds:
        y = fold.fold_id
        t_start = mdates.date2num(fold.train_start_date)
        t_end = mdates.date2num(fold.train_end_date) + 1.0
        p_start = mdates.date2num(fold.purge_start_date)
        p_end = mdates.date2num(fold.purge_end_date) + 1.0
        v_start = mdates.date2num(fold.val_start_date)
        v_end = mdates.date2num(fold.val_end_date) + 1.0

        val_edge = COLOR_GOLD if fold.is_sanity_check_fold else COLOR_SLATE_DARK
        val_lw = 2.0 if fold.is_sanity_check_fold else 0.9
        train_color = COLOR_SLATE_DARK if fold.is_sanity_check_fold else COLOR_SLATE_MED

        ax.barh(y=y, width=t_end - t_start, left=t_start, height=0.58, color=train_color, edgecolor=COLOR_SLATE_DARK, linewidth=0.9)
        ax.barh(y=y, width=p_end - p_start, left=p_start, height=0.58, color=COLOR_RED, edgecolor=COLOR_RED, linewidth=0.8)
        ax.barh(y=y, width=v_end - v_start, left=v_start, height=0.58, color=COLOR_TEAL, edgecolor=val_edge, linewidth=val_lw)

        ax.text(
            (t_start + t_end) / 2.0,
            y,
            f"{fold.train_start_date.isoformat()} .. {fold.train_end_date.isoformat()}",
            ha="center",
            va="center",
            fontsize=7.6,
            color="white",
            fontweight="bold" if fold.is_sanity_check_fold else "normal",
        )
        badge = " [Sanity Check]" if fold.is_sanity_check_fold else ""
        ax.text(
            v_end + 12.0,
            y,
            f"T={fold.n_train_rows:,} | P={fold.n_purged_rows:,} | V={fold.n_val_rows:,}{badge}",
            ha="left",
            va="center",
            fontsize=8.0,
            color=COLOR_SLATE_DARK,
            fontweight="bold" if fold.is_sanity_check_fold else "normal",
        )

    x_cut = mdates.date2num(manifest.cutoff_date)
    ax.axvline(x_cut, color=COLOR_RED, linestyle="--", linewidth=1.6)
    ax.text(
        x_cut + 8.0,
        1.2,
        "2025-01-01\nTest Cutoff\n(Quarantined)",
        color=COLOR_RED,
        fontsize=8.4,
        fontweight="bold",
        va="bottom",
    )

    ax.set_yticks([f.fold_id for f in folds])
    ax.set_yticklabels(
        [
            f"Fold {f.fold_id} *" if f.is_sanity_check_fold else f"Fold {f.fold_id}"
            for f in folds
        ],
        fontsize=9.2,
    )
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_xlim(
        mdates.date2num(manifest.cv_geometry.calendar_start_date) - 25.0,
        mdates.date2num(manifest.cutoff_date) + 335.0,
    )
    ax.set_xlabel("Calendar Date (UTC)", fontsize=10.0)
    ax.set_title(
        "Step 4 Inner 10-CV Calendar Sliding Window Schedule (57 bw Train / 14d Purge / 10 bw Val / 70d Step)",
        fontsize=12.0,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.28)

    handles = [
        mpatches.Patch(facecolor=COLOR_SLATE_MED, edgecolor=COLOR_SLATE_DARK, label="Training Window (798 days)"),
        mpatches.Patch(facecolor=COLOR_RED, edgecolor=COLOR_RED, label="Intra-Fold Purge Gap (14 days)"),
        mpatches.Patch(facecolor=COLOR_TEAL, edgecolor=COLOR_SLATE_DARK, label="Validation Window (140 days)"),
        mpatches.Patch(facecolor=COLOR_SLATE_DARK, edgecolor=COLOR_GOLD, linewidth=1.8, label="Pre-Registered Sanity-Check Fold (Folds 1 & 6)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8.4, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_fold_sample_and_repo_balance_plot(
    manifest: Step4SplitManifest,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    folds = list(manifest.cv_folds)
    fold_ids = np.array([f.fold_id for f in folds], dtype=np.int64)
    train_rows = np.array([f.n_train_rows for f in folds], dtype=np.int64)
    val_rows = np.array([f.n_val_rows for f in folds], dtype=np.int64)
    purged_rows = np.array([f.n_purged_rows for f in folds], dtype=np.int64)
    train_repos = np.array([f.n_train_repos for f in folds], dtype=np.int64)
    val_repos = np.array([f.n_val_repos for f in folds], dtype=np.int64)
    train_orgs = np.array([f.n_train_orgs for f in folds], dtype=np.int64)
    val_orgs = np.array([f.n_val_orgs for f in folds], dtype=np.int64)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)

    w = 0.27
    axes[0].bar(fold_ids - w, train_rows, width=w, color=COLOR_SLATE_MED, label="Train rows (57 bw)")
    axes[0].bar(fold_ids, val_rows, width=w, color=COLOR_TEAL, label="Validation rows (10 bw)")
    axes[0].bar(fold_ids + w, purged_rows, width=w, color=COLOR_RED, label="Purged rows (boundary + straddle)")
    for fid, tr_v, va_v in zip(fold_ids, train_rows, val_rows):
        axes[0].text(fid - w, tr_v + 350, f"{tr_v:,}", ha="center", va="bottom", fontsize=6.8, rotation=45)
        axes[0].text(fid, va_v + 350, f"{va_v:,}", ha="center", va="bottom", fontsize=6.8, rotation=45)
    axes[0].set_xticks(fold_ids)
    axes[0].set_xlabel("CV Fold ID")
    axes[0].set_ylabel("Bi-Week Sample Count")
    axes[0].set_ylim(0, max(train_rows) * 1.18)
    axes[0].set_title("(a) Sample Counts across 10-CV Folds", fontsize=10.8, fontweight="bold", color=COLOR_SLATE_DARK)
    axes[0].legend(loc="upper left", fontsize=8.3, frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.28)

    axes[1].plot(fold_ids, train_repos, marker="o", linewidth=2.0, color=COLOR_SLATE_MED, label="Active Repos (Train)")
    axes[1].plot(fold_ids, val_repos, marker="s", linewidth=2.0, color=COLOR_TEAL, label="Active Repos (Val)")
    axes[1].set_xticks(fold_ids)
    axes[1].set_xlabel("CV Fold ID")
    axes[1].set_ylabel("Active Repository Count", color=COLOR_SLATE_DARK)
    axes[1].set_ylim(495, 530)
    axes[1].grid(axis="y", linestyle="--", alpha=0.28)

    ax_org = axes[1].twinx()
    ax_org.spines["top"].set_visible(False)
    ax_org.plot(fold_ids, train_orgs, marker="^", linestyle="--", linewidth=1.6, color=COLOR_AMBER, label="Active Orgs (Train)")
    ax_org.plot(fold_ids, val_orgs, marker="v", linestyle=":", linewidth=1.6, color=COLOR_PURPLE, label="Active Orgs (Val)")
    ax_org.set_ylabel("Active Organisation Count", color=COLOR_AMBER)
    ax_org.set_ylim(95, 110)

    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_org.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2, frameon=True)
    axes[1].set_title("(b) Repository & Organisation Coverage Balance", fontsize=10.8, fontweight="bold", color=COLOR_SLATE_DARK)

    fig.suptitle(
        "Step 4 10-CV Fold Stability: Sample Volumes and Cross-Sectional Coverage (Folds 1-10)",
        fontsize=12.2,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_fold_target_regime_drift_plot(
    fold_regime_df: pl.DataFrame,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    ordered = fold_regime_df.sort("fold_id")
    fold_ids = np.asarray(ordered["fold_id"].to_list(), dtype=np.int64)
    sanity_mask = np.asarray(ordered["is_sanity_check_fold"].to_list(), dtype=bool)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)

    for ax, prefix, title, ylabel in [
        (
            axes[0],
            "pr",
            "(a) Native Target: Next-14d Merged PRs (Median & IQR)",
            "target_pr_merged_next_14d",
        ),
        (
            axes[1],
            "tps",
            "(b) Composite TPS: In-Fold [0, 1] Scaled (Median & IQR)",
            "In-Fold Scaled TPS [0, 1]",
        ),
    ]:
        tr_med = np.asarray(ordered[f"{prefix}_train_median"].to_list(), dtype=np.float64)
        tr_p25 = np.asarray(ordered[f"{prefix}_train_p25"].to_list(), dtype=np.float64)
        tr_p75 = np.asarray(ordered[f"{prefix}_train_p75"].to_list(), dtype=np.float64)
        va_med = np.asarray(ordered[f"{prefix}_val_median"].to_list(), dtype=np.float64)
        va_p25 = np.asarray(ordered[f"{prefix}_val_p25"].to_list(), dtype=np.float64)
        va_p75 = np.asarray(ordered[f"{prefix}_val_p75"].to_list(), dtype=np.float64)

        ax.fill_between(fold_ids, tr_p25, tr_p75, color=COLOR_SLATE_MED, alpha=0.16, label="Train IQR [p25, p75]")
        ax.fill_between(fold_ids, va_p25, va_p75, color=COLOR_TEAL, alpha=0.18, label="Val IQR [p25, p75]")
        ax.plot(fold_ids, tr_med, marker="o", linewidth=2.2, color=COLOR_SLATE_DARK, label="Train Median")
        ax.plot(fold_ids, va_med, marker="s", linewidth=2.2, color=COLOR_TEAL, label="Val Median")

        for fid in fold_ids[sanity_mask]:
            ax.axvline(fid, color=COLOR_GOLD, linestyle="--", linewidth=1.3, alpha=0.85)
        ax.scatter(
            fold_ids[sanity_mask],
            va_med[sanity_mask],
            s=110,
            facecolors="none",
            edgecolors=COLOR_GOLD,
            linewidths=2.0,
            zorder=5,
            label="Sanity-Check Folds (1 & 6)",
        )

        ax.set_xticks(fold_ids)
        ax.set_xlabel("CV Fold ID")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=COLOR_SLATE_DARK)
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)
        ax.grid(True, linestyle="--", alpha=0.28)

    fig.suptitle(
        "Core Train/Val Target Regime Diagnostics Across 10-CV Folds (Zero Test-Set Access)",
        fontsize=12.2,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
