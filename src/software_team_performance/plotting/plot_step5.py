from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from software_team_performance.plotting.plot_step4 import (
    COLOR_AMBER,
    COLOR_GRAY,
    COLOR_RED,
    COLOR_SLATE_DARK,
    COLOR_SLATE_LIGHT,
    COLOR_SLATE_MED,
    COLOR_TEAL,
)
from software_team_performance.training.schemas import Step5SanityCheckReport


def save_sanity_check_plot(
    report: Step5SanityCheckReport,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)

    categories: list[str] = []
    en_mases: list[float] = []
    xgb_mases: list[float] = []
    for fold_rec in report.folds:
        for target_key, target_label in (("tps", "TPS"), ("native_pr", "Native PR")):
            categories.append(f"Fold {fold_rec.fold_id}\n{target_label}")
            en_mases.append(fold_rec.metrics[target_key]["elasticnet"].mase)
            xgb_mases.append(fold_rec.metrics[target_key]["xgboost"].mase)

    x_pos = np.arange(len(categories), dtype=np.float64)
    bar_w = 0.34
    bars_en = ax_left.bar(
        x_pos - bar_w / 2.0,
        en_mases,
        width=bar_w,
        color=COLOR_SLATE_MED,
        edgecolor=COLOR_SLATE_DARK,
        linewidth=0.8,
        label="ElasticNet (default)",
    )
    bars_xgb = ax_left.bar(
        x_pos + bar_w / 2.0,
        xgb_mases,
        width=bar_w,
        color=COLOR_TEAL,
        edgecolor=COLOR_SLATE_DARK,
        linewidth=0.8,
        label="XGBoost (default L1)",
    )
    ax_left.axhline(1.0, color=COLOR_RED, linestyle="--", linewidth=1.3, label="Naive Baseline (MASE = 1.0)")
    for bar_group in (bars_en, bars_xgb):
        for bar in bar_group:
            h = bar.get_height()
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=COLOR_SLATE_DARK,
            )
    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels(categories, fontsize=9.2)
    ax_left.set_ylabel("Validation MASE", fontsize=10.0)
    ax_left.set_ylim(0.0, max(max(en_mases), max(xgb_mases), 1.08) * 1.15)
    ax_left.set_title(
        "(a) Phase 5a Sanity-Check Validation MASE (Folds 1 & 6)",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_left.legend(frameon=False, fontsize=8.8, loc="upper right")
    ax_left.grid(axis="y", alpha=0.25, linestyle=":")

    pillars = ("tps_v", "tps_q", "tps_r", "tps")
    pillar_labels = ("V (Volume)", "Q (Quality)", "R (Rework)", "TPS")
    y_pos = np.arange(len(pillars), dtype=np.float64)
    offsets = np.linspace(-0.22, 0.22, num=max(1, len(report.folds) * 2))

    fold_styles = [
        (COLOR_SLATE_MED, "o", "Train"),
        (COLOR_AMBER, "s", "Val"),
    ]
    slot = 0
    for fold_rec in report.folds:
        p_map = {p.pillar: p for p in fold_rec.pillar_summaries}
        max_clip = max(a.val_clipped_any_rate for a in fold_rec.submetric_audits) * 100.0
        for split_idx, (color, marker, split_name) in enumerate(fold_styles):
            offset = offsets[slot]
            p50s = [
                p_map[p].train_p50 if split_idx == 0 else p_map[p].val_p50
                for p in pillars
            ]
            p95s = [
                p_map[p].train_p95 if split_idx == 0 else p_map[p].val_p95
                for p in pillars
            ]
            p99s = [
                p_map[p].train_p99 if split_idx == 0 else p_map[p].val_p99
                for p in pillars
            ]
            label = f"Fold {fold_rec.fold_id} {split_name}"
            if split_idx == 1:
                label = f"Fold {fold_rec.fold_id} {split_name} (max clip {max_clip:.2f}%)"
            for row_i in range(len(pillars)):
                ax_right.plot(
                    [p50s[row_i], p99s[row_i]],
                    [y_pos[row_i] + offset, y_pos[row_i] + offset],
                    color=color,
                    linewidth=1.5,
                    alpha=0.75,
                )
            ax_right.scatter(
                p50s,
                y_pos + offset,
                color=color,
                marker=marker,
                s=34,
                label=label,
                zorder=3,
            )
            ax_right.scatter(
                p95s,
                y_pos + offset,
                color=color,
                marker="D",
                s=22,
                alpha=0.85,
                zorder=3,
            )
            ax_right.scatter(
                p99s,
                y_pos + offset,
                color=color,
                marker="|",
                s=55,
                zorder=3,
            )
            slot += 1

    ax_right.set_yticks(y_pos)
    ax_right.set_yticklabels(pillar_labels, fontsize=9.4)
    ax_right.set_xlabel("In-Fold [0, 1] Scaled Value (P50 marker, P95 diamond, P99 cap)", fontsize=9.4)
    ax_right.set_title(
        "(b) TPS Pillar Quantiles & Validation Clipping Rates",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        color=COLOR_SLATE_DARK,
    )
    ax_right.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax_right.grid(axis="x", alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_elasticnet_grid_heatmaps_plot(
    tuning_trials_df: pl.DataFrame,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    en_df = tuning_trials_df.filter(pl.col("learner_kind") == "elasticnet")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)

    specs = (
        ("tps", "(a) TPS 10-CV Mean Validation MAE (ElasticNet)"),
        ("native_pr", "(b) Native PR 10-CV Mean Validation MAE (ElasticNet)"),
    )
    for ax, (target_key, title) in zip(axes, specs):
        sub = en_df.filter(pl.col("target_kind") == target_key)
        alphas = sorted(sub["alpha"].unique().to_list())
        l1s = sorted(sub["l1_ratio"].unique().to_list())
        grid = np.full((len(alphas), len(l1s)), np.nan, dtype=np.float64)
        best_rc: tuple[int, int] | None = None

        for row in sub.to_dicts():
            r_idx = alphas.index(row["alpha"])
            c_idx = l1s.index(row["l1_ratio"])
            grid[r_idx, c_idx] = float(row["mean_val_mae"])
            if bool(row["is_best"]):
                best_rc = (r_idx, c_idx)

        im = ax.imshow(grid, cmap="YlGnBu_r", aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Mean 10-CV Val MAE", fontsize=8.8)

        median_val = float(np.nanmedian(grid))
        for r_idx in range(len(alphas)):
            for c_idx in range(len(l1s)):
                val = grid[r_idx, c_idx]
                txt_color = "white" if val < median_val else COLOR_SLATE_DARK
                ax.text(
                    c_idx,
                    r_idx,
                    f"{val:.4f}" if target_key == "tps" else f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color=txt_color,
                    fontweight="bold" if best_rc == (r_idx, c_idx) else "normal",
                )

        if best_rc is not None:
            rect = plt.Rectangle(
                (best_rc[1] - 0.5, best_rc[0] - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor=COLOR_RED,
                linewidth=2.3,
            )
            ax.add_patch(rect)

        ax.set_xticks(np.arange(len(l1s)))
        ax.set_xticklabels([f"{v:.1f}" for v in l1s], fontsize=9.0)
        ax.set_yticks(np.arange(len(alphas)))
        ax.set_yticklabels([f"{v:g}" for v in alphas], fontsize=9.0)
        ax.set_xlabel("l1_ratio", fontsize=9.8)
        ax.set_ylabel("alpha", fontsize=9.8)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=COLOR_SLATE_DARK)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_optuna_convergence_plot(
    tuning_trials_df: pl.DataFrame,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    xgb_df = tuning_trials_df.filter(pl.col("learner_kind") == "xgboost")
    hp_cols = (
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "reg_alpha",
        "reg_lambda",
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), dpi=300)
    target_specs = (
        ("tps", "TPS"),
        ("native_pr", "Native PR"),
    )

    for col_idx, (target_key, label) in enumerate(target_specs):
        sub = xgb_df.filter(pl.col("target_kind") == target_key).sort("trial_number")
        trials = sub["trial_number"].to_numpy() + 1
        maes = sub["mean_val_mae"].to_numpy()
        running_best = np.minimum.accumulate(maes)
        best_idx = int(np.argmin(maes))

        ax_top = axes[0, col_idx]
        ax_top.scatter(
            trials,
            maes,
            color=COLOR_SLATE_LIGHT,
            edgecolor=COLOR_SLATE_MED,
            s=36,
            label="Trial Mean CV MAE",
            zorder=2,
        )
        ax_top.step(
            trials,
            running_best,
            where="post",
            color=COLOR_TEAL,
            linewidth=2.2,
            label="Running Best MAE",
            zorder=3,
        )
        ax_top.scatter(
            [trials[best_idx]],
            [maes[best_idx]],
            color=COLOR_RED,
            s=80,
            marker="*",
            label=f"Best Trial #{trials[best_idx]} ({maes[best_idx]:.4f})",
            zorder=4,
        )
        ax_top.set_xlabel("Optuna TPE Trial", fontsize=9.6)
        ax_top.set_ylabel("Mean 10-CV Validation MAE", fontsize=9.6)
        ax_top.set_title(
            f"({'a' if col_idx == 0 else 'b'}) {label} Optuna TPE Convergence (50 Trials)",
            loc="left",
            fontsize=10.6,
            fontweight="bold",
            color=COLOR_SLATE_DARK,
        )
        ax_top.legend(frameon=False, fontsize=8.4, loc="upper right")
        ax_top.grid(alpha=0.25, linestyle=":")

        ax_bot = axes[1, col_idx]
        sensitivities: list[tuple[str, float]] = []
        for hp in hp_cols:
            vals = sub[hp].cast(pl.Float64).to_numpy()
            if np.std(vals) <= 1e-12 or np.std(maes) <= 1e-12:
                abs_rho = 0.0
            else:
                rho, _ = spearmanr(vals, maes)
                abs_rho = abs(float(rho)) if np.isfinite(rho) else 0.0
            sensitivities.append((hp, abs_rho))

        sensitivities.sort(key=lambda item: item[1])
        names = [item[0] for item in sensitivities]
        scores = [item[1] for item in sensitivities]
        y_idx = np.arange(len(names), dtype=np.float64)
        ax_bot.barh(
            y_idx,
            scores,
            color=COLOR_SLATE_MED,
            edgecolor=COLOR_SLATE_DARK,
            linewidth=0.7,
        )
        for idx, score in enumerate(scores):
            ax_bot.text(score + 0.015, idx, f"{score:.2f}", va="center", fontsize=8.4, color=COLOR_SLATE_DARK)
        ax_bot.set_yticks(y_idx)
        ax_bot.set_yticklabels(names, fontsize=8.8)
        ax_bot.set_xlim(0.0, max(max(scores), 0.5) * 1.18)
        ax_bot.set_xlabel("|Spearman rho| with Mean 10-CV MAE", fontsize=9.6)
        ax_bot.set_title(
            f"({'c' if col_idx == 0 else 'd'}) {label} Hyperparameter Sensitivity Profile",
            loc="left",
            fontsize=10.6,
            fontweight="bold",
            color=COLOR_SLATE_DARK,
        )
        ax_bot.grid(axis="x", alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_cv_mase_stability_plot(
    cv_fold_metrics_df: pl.DataFrame,
    output_path: Path,
    *,
    compact_thesis: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    figsize = (10.5, 7.6) if compact_thesis else (14.5, 8.8)
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=300, gridspec_kw={"width_ratios": [1.75, 1.0]})

    target_specs = (
        ("tps", "Composite TPS"),
        ("native_pr", "Native PR Count"),
    )

    for row_idx, (target_key, label) in enumerate(target_specs):
        sub_t = cv_fold_metrics_df.filter(pl.col("target_kind") == target_key)
        en_sub = sub_t.filter(pl.col("learner_kind") == "elasticnet").sort("fold_id")
        xgb_sub = sub_t.filter(pl.col("learner_kind") == "xgboost").sort("fold_id")

        folds = en_sub["fold_id"].to_numpy()
        en_mase = en_sub["mase_val"].to_numpy()
        xgb_mase = xgb_sub["mase_val"].to_numpy()

        ax_traj = axes[row_idx, 0]
        ax_traj.axhline(1.0, color=COLOR_RED, linestyle="--", linewidth=1.3, label="Naive Baseline (MASE = 1.0)")
        ax_traj.plot(
            folds,
            en_mase,
            marker="o",
            linewidth=2.0,
            color=COLOR_SLATE_MED,
            label="ElasticNet (tuned)",
        )
        ax_traj.plot(
            folds,
            xgb_mase,
            marker="s",
            linewidth=2.0,
            color=COLOR_TEAL,
            label="XGBoost (tuned)",
        )
        ax_traj.set_xticks(folds)
        ax_traj.set_xlabel("Sliding-Window Validation Fold", fontsize=9.6)
        ax_traj.set_ylabel("Validation MASE", fontsize=9.6)
        ax_traj.set_title(
            f"({'a' if row_idx == 0 else 'c'}) {label}: 10-CV Fold-by-Fold MASE Trajectory",
            loc="left",
            fontsize=10.6,
            fontweight="bold",
            color=COLOR_SLATE_DARK,
        )
        ax_traj.legend(frameon=False, fontsize=8.6, loc="upper right")
        ax_traj.grid(alpha=0.25, linestyle=":")

        ax_box = axes[row_idx, 1]
        bp = ax_box.boxplot(
            [en_mase, xgb_mase],
            tick_labels=["ElasticNet", "XGBoost"],
            patch_artist=True,
            widths=0.48,
            medianprops={"color": COLOR_SLATE_DARK, "linewidth": 1.8},
        )
        for patch, color in zip(bp["boxes"], (COLOR_SLATE_LIGHT, "#C2EBE5")):
            patch.set_facecolor(color)
            patch.set_edgecolor(COLOR_SLATE_DARK)

        rng = np.random.default_rng(1984)
        for pos, vals, col in ((1.0, en_mase, COLOR_SLATE_MED), (2.0, xgb_mase, COLOR_TEAL)):
            jitter = rng.uniform(-0.08, 0.08, size=vals.size)
            ax_box.scatter(pos + jitter, vals, color=col, s=26, zorder=3)
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            ax_box.text(
                pos,
                float(np.max(vals)) + 0.012,
                f"Med={med:.3f}\nIQR={iqr:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=COLOR_SLATE_DARK,
            )

        ax_box.axhline(1.0, color=COLOR_RED, linestyle="--", linewidth=1.2)
        ax_box.set_ylabel("Validation MASE", fontsize=9.6)
        ax_box.set_ylim(
            min(float(np.min(en_mase)), float(np.min(xgb_mase)), 0.5) * 0.94,
            max(float(np.max(en_mase)), float(np.max(xgb_mase)), 1.02) * 1.12,
        )
        ax_box.set_title(
            f"({'b' if row_idx == 0 else 'd'}) {label}: 10-CV MASE Spread (IQR)",
            loc="left",
            fontsize=10.6,
            fontweight="bold",
            color=COLOR_SLATE_DARK,
        )
        ax_box.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path
