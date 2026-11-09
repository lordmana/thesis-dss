"""Step 4a: Distribution statistics, sequence diagnostics, target comparisons, and divergence detection."""

from __future__ import annotations

from datetime import timedelta
import math
from typing import Any

import polars as pl

from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    validate_columns,
)


def compute_signal_distributions(df_weekly: pl.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute distribution diagnostics for all 9 atomic signals.

    Adheres to REQ-CMP-01:
    - zero_week_pct: percentage of non-null records equal to 0.
    - skew: series skewness.
    - p99: 99th percentile (linear interpolation).
    - median: 50th percentile.
    - p99_over_median: ratio p99 / median; returns None with reason if median == 0.
    """
    res: dict[str, dict[str, Any]] = {}

    for sig in ATOMIC_SIGNALS:
        if sig not in df_weekly.columns:
            continue

        s = df_weekly[sig].drop_nulls()
        n = s.len()
        if n == 0:
            res[sig] = {
                "zero_week_pct": None,
                "zero_week_pct_null_reason": "empty_series",
                "skew": None,
                "skew_null_reason": "empty_series",
                "p99": None,
                "p99_null_reason": "empty_series",
                "median": None,
                "median_null_reason": "empty_series",
                "p99_over_median": None,
                "p99_over_median_null_reason": "empty_series",
            }
            continue

        zero_count = (s == 0).sum()
        zero_pct = float(zero_count / n * 100.0)

        skew_val: float | None = float(s.skew()) if s.n_unique() > 1 else 0.0
        skew_reason: str | None = None
        if skew_val is not None and math.isnan(skew_val):
            skew_val = None
            skew_reason = "nan_skew"

        p99 = float(s.quantile(0.99, interpolation="linear"))
        med = float(s.median())

        p99_over_med: float | None = None
        null_reason: str | None = None

        if med == 0.0:
            p99_over_med = None
            null_reason = "median_is_zero"
        else:
            p99_over_med = float(p99 / med)

        entry: dict[str, Any] = {
            "zero_week_pct": zero_pct,
            "skew": skew_val,
            "p99": p99,
            "median": med,
            "p99_over_median": p99_over_med,
        }
        if skew_reason is not None:
            entry["skew_null_reason"] = skew_reason
        if null_reason is not None:
            entry["p99_over_median_null_reason"] = null_reason

        res[sig] = entry

    return res


def compute_series_diagnostics(
    df_seq: pl.DataFrame,
    value_col: str,
    cfg: PipelineConfig = PipelineConfig(),
) -> dict[str, Any]:
    """Compute time series diagnostics on a single sequence ordered by week_start_date.

    Adheres strictly to REQ-CMP-02:
    - Drift Ratio: baseline mean (<= mid_date) vs test mean (> mid_date).
    - Rolling Std: computed on a dense continuous calendar without gap bridging.
    - Lag-k ACF (k in cfg.acf_lags): calendar-date self-join (t + 7*k days == t_k)
      without shifting across missing weeks.
    """
    if "week_start_date" not in df_seq.columns or value_col not in df_seq.columns:
        return {"error": "Missing week_start_date or value column"}

    df_sorted = df_seq.sort("week_start_date")
    valid_s = df_sorted[value_col].drop_nulls()
    n_obs = valid_s.len()

    res: dict[str, Any] = {"n_obs": n_obs}
    if n_obs > 0:
        res["mean"] = float(valid_s.mean())
        res["min"] = float(valid_s.min())
        res["max"] = float(valid_s.max())
    else:
        res["mean"] = None
        res["mean_null_reason"] = "empty_series"
        res["min"] = None
        res["min_null_reason"] = "empty_series"
        res["max"] = None
        res["max_null_reason"] = "empty_series"

    if n_obs > 1:
        std_val = float(valid_s.std())
        if math.isnan(std_val):
            res["std"] = None
            res["std_null_reason"] = "nan_std"
        else:
            res["std"] = std_val
    else:
        res["std"] = None
        res["std_null_reason"] = "insufficient_observations"

    # 1. Drift Ratio
    delta_days = (cfg.window_end - cfg.window_start).days
    mid_date_val = cfg.window_start + timedelta(days=delta_days // 2)

    df_h1 = df_sorted.filter(
        (pl.col("week_start_date") <= mid_date_val) & pl.col(value_col).is_not_null()
    )
    df_h2 = df_sorted.filter(
        (pl.col("week_start_date") > mid_date_val) & pl.col(value_col).is_not_null()
    )

    m1 = df_h1[value_col].mean() if df_h1.height > 0 else None
    m2 = df_h2[value_col].mean() if df_h2.height > 0 else None

    if m1 is None or m1 == 0:
        res["drift_ratio"] = None
        res["drift_ratio_null_reason"] = "baseline_mean_zero_or_null"
    elif m2 is None:
        res["drift_ratio"] = None
        res["drift_ratio_null_reason"] = "evaluation_mean_null"
    else:
        res["drift_ratio"] = float((m2 - m1) / m1)

    # 2. Rolling Std on continuous week spine
    if df_sorted.height > 0:
        min_date = df_sorted["week_start_date"].min()
        max_date = df_sorted["week_start_date"].max()
        if min_date is not None and max_date is not None:
            dense_weeks = pl.date_range(min_date, max_date, interval="1w", eager=True)
            df_dense = (
                pl.DataFrame({"week_start_date": dense_weeks.cast(pl.Date)})
                .join(
                    df_sorted.select(["week_start_date", value_col]),
                    on="week_start_date",
                    how="left",
                )
                .sort("week_start_date")
            )
            r_mean = df_dense.select(
                pl.col(value_col)
                .cast(pl.Float64)
                .rolling_mean(
                    window_size=cfg.rolling_window, min_samples=cfg.rolling_window
                )
                .alias("r_mean")
            )["r_mean"].drop_nulls()

            if r_mean.len() > 1:
                r_std = float(r_mean.std())
                if math.isnan(r_std):
                    res["rolling_std"] = None
                    res["rolling_std_null_reason"] = "nan_rolling_std"
                else:
                    res["rolling_std"] = r_std
            else:
                res["rolling_std"] = None
                res["rolling_std_null_reason"] = "insufficient_rolling_samples"
        else:
            res["rolling_std"] = None
            res["rolling_std_null_reason"] = "empty_date_range"
    else:
        res["rolling_std"] = None
        res["rolling_std_null_reason"] = "empty_series"

    # 3. Lag-k ACF via calendar date self-join (strictly avoids .shift())
    acf_results: dict[str, Any] = {}
    for k in cfg.acf_lags:
        left = (
            df_sorted.filter(pl.col(value_col).is_not_null())
            .select(["week_start_date", value_col])
            .with_columns(
                (pl.col("week_start_date") + pl.duration(days=7 * k)).alias("_target_date")
            )
        )
        right = df_sorted.filter(pl.col(value_col).is_not_null()).select(
            pl.col("week_start_date").alias("_target_date"),
            pl.col(value_col).alias("_val_k"),
        )
        joined = left.join(right, on="_target_date", how="inner")
        n_pairs = joined.height

        if n_pairs < cfg.acf_min_pairs:
            acf_results[f"lag_{k}"] = None
            acf_results[f"lag_{k}_null_reason"] = "insufficient_pairs"
        else:
            var_t = joined[value_col].var()
            var_tk = joined["_val_k"].var()
            if var_t is None or var_tk is None or var_t == 0.0 or var_tk == 0.0:
                acf_results[f"lag_{k}"] = None
                acf_results[f"lag_{k}_null_reason"] = "zero_variance"
            else:
                corr_val = joined.select(
                    pl.corr(value_col, "_val_k").alias("corr")
                )["corr"][0]
                if corr_val is None or math.isnan(float(corr_val)):
                    acf_results[f"lag_{k}"] = None
                    acf_results[f"lag_{k}_null_reason"] = "nan_correlation"
                else:
                    acf_results[f"lag_{k}"] = float(corr_val)

    res["acf"] = acf_results
    return res


def _compute_pair_correlations(
    df: pl.DataFrame, col1: str, col2: str
) -> dict[str, Any]:
    """Compute Pearson r and Spearman rho between two columns with null reasons."""
    valid_df = df.filter(pl.col(col1).is_not_null() & pl.col(col2).is_not_null())
    n_valid = valid_df.height
    out: dict[str, Any] = {"n_valid_weeks": n_valid}

    if n_valid < 2:
        out["pearson_r"] = None
        out["pearson_r_null_reason"] = "insufficient_pairs"
        out["spearman_rho"] = None
        out["spearman_rho_null_reason"] = "insufficient_pairs"
        return out

    var1 = valid_df[col1].var()
    var2 = valid_df[col2].var()
    if var1 is None or var2 is None or var1 == 0.0 or var2 == 0.0:
        out["pearson_r"] = None
        out["pearson_r_null_reason"] = "zero_variance"
        out["spearman_rho"] = None
        out["spearman_rho_null_reason"] = "zero_variance"
        return out

    p_val = valid_df.select(pl.corr(col1, col2))[0, 0]
    if p_val is None or math.isnan(float(p_val)):
        out["pearson_r"] = None
        out["pearson_r_null_reason"] = "nan_correlation"
    else:
        out["pearson_r"] = float(p_val)

    ranked = valid_df.select(
        pl.col(col1).rank().alias("r1"),
        pl.col(col2).rank().alias("r2"),
    )
    s_val = ranked.select(pl.corr("r1", "r2"))[0, 0]
    if s_val is None or math.isnan(float(s_val)):
        out["spearman_rho"] = None
        out["spearman_rho_null_reason"] = "nan_correlation"
    else:
        out["spearman_rho"] = float(s_val)

    return out


def compare_global_targets(
    global_week_targets: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare global target series and extract divergence cases.

    Adheres to REQ-CMP-03:
    - Diagnoses series for target_pr_merged_next_wk, target_composite_tps_next_wk,
      and target_pr_merged_per_repo_next_wk.
    - Computes Pearson r, Spearman rho, and valid week count between merged and TPS,
      and annotates target_pr_merged_per_repo_next_wk's relation to primary targets.
    - Detects divergence cases: target_pr_merged_next_wk >= P75 and target_composite_tps_next_wk <= P25.
    """
    validate_columns(
        global_week_targets, GLOBAL_WEEK_TARGETS_SCHEMA, context="compare_global_targets"
    )

    diag_merged = compute_series_diagnostics(
        global_week_targets, "target_pr_merged_next_wk", cfg
    )
    diag_tps = compute_series_diagnostics(
        global_week_targets, "target_composite_tps_next_wk", cfg
    )
    diag_per_repo = compute_series_diagnostics(
        global_week_targets, "target_pr_merged_per_repo_next_wk", cfg
    )

    primary_corr = _compute_pair_correlations(
        global_week_targets, "target_pr_merged_next_wk", "target_composite_tps_next_wk"
    )
    per_repo_vs_merged = _compute_pair_correlations(
        global_week_targets,
        "target_pr_merged_per_repo_next_wk",
        "target_pr_merged_next_wk",
    )
    per_repo_vs_tps = _compute_pair_correlations(
        global_week_targets,
        "target_pr_merged_per_repo_next_wk",
        "target_composite_tps_next_wk",
    )

    valid_df = global_week_targets.filter(
        pl.col("target_pr_merged_next_wk").is_not_null()
        & pl.col("target_composite_tps_next_wk").is_not_null()
    )
    n_valid = valid_df.height

    # Divergence cases: merged >= P75 and tps <= P25
    divergence_cases: list[dict[str, Any]] = []
    if n_valid >= 1:
        p75_merged = valid_df["target_pr_merged_next_wk"].quantile(0.75, "linear")
        p25_tps = valid_df["target_composite_tps_next_wk"].quantile(0.25, "linear")

        if p75_merged is not None and p25_tps is not None:
            div_df = valid_df.filter(
                (pl.col("target_pr_merged_next_wk") >= p75_merged)
                & (pl.col("target_composite_tps_next_wk") <= p25_tps)
            ).select(
                "week_start_date",
                "next_week_start_date",
                "target_pr_merged_next_wk",
                "target_composite_tps_next_wk",
                "target_quality_norm_next_wk",
                "target_rework_norm_next_wk",
                "target_inflow_pressure_norm_next_wk",
            )
            for row in div_df.to_dicts():
                row["week_start_date"] = row["week_start_date"].isoformat()
                row["next_week_start_date"] = row["next_week_start_date"].isoformat()
                divergence_cases.append(row)

    comparison_dict: dict[str, Any] = {
        **primary_corr,
        "target_pr_merged_series": diag_merged,
        "target_composite_tps_series": diag_tps,
        "target_pr_merged_per_repo_series": diag_per_repo,
        "per_repo_target_relations": {
            "definition": "target_pr_merged_next_wk / eligible_repos_next_wk",
            "vs_target_pr_merged": per_repo_vs_merged,
            "vs_target_composite_tps": per_repo_vs_tps,
        },
        "divergence_case_count": len(divergence_cases),
    }

    return comparison_dict, divergence_cases


def compare_repo_targets(
    repo_week_targets: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> dict[str, Any]:
    """Compute per-repo statistics independently and summarize distributions across repositories.

    Adheres strictly to REQ-CMP-04:
    - Never concatenates repositories for ACF or drift calculation.
    - Summarizes distributions via P25, Median, P75 across valid repos.
    - Includes standard evaluation_protocol declaration for downstream ML workflows.
    """
    validate_columns(
        repo_week_targets, REPO_WEEK_TARGETS_SCHEMA, context="compare_repo_targets"
    )

    if repo_week_targets.height == 0:
        return {
            "valid_repo_count": 0,
            "metrics": {},
            "evaluation_protocol": _get_evaluation_protocol(),
        }

    repo_keys = repo_week_targets["repo_key"].unique().sort().to_list()
    repo_stats: list[dict[str, Any]] = []

    for r_key in repo_keys:
        r_df = repo_week_targets.filter(pl.col("repo_key") == r_key).sort("week_start_date")
        n_rows = r_df.height
        if n_rows == 0:
            continue

        non_null_tps = (
            r_df.filter(pl.col("target_composite_tps_next_wk").is_not_null()).height
        )
        non_null_pct = (non_null_tps / n_rows) * 100.0

        valid_class = r_df.filter(pl.col("target_composite_class_next_wk").is_not_null())
        if valid_class.height > 0:
            class_pos_rate = float(
                (valid_class["target_composite_class_next_wk"] == 1).sum()
                / valid_class.height
            )
        else:
            class_pos_rate = None

        pair_corr = _compute_pair_correlations(
            r_df, "target_pr_merged_next_wk", "target_composite_tps_next_wk"
        )

        diag = compute_series_diagnostics(
            r_df, "target_composite_tps_next_wk", cfg
        )

        repo_stats.append(
            {
                "repo_key": r_key,
                "target_non_null_pct": non_null_pct,
                "class_positive_rate": class_pos_rate,
                "pearson_r": pair_corr["pearson_r"],
                "spearman_rho": pair_corr["spearman_rho"],
                "drift_ratio": diag.get("drift_ratio"),
                "lag_1_acf": diag.get("acf", {}).get("lag_1"),
                "lag_2_acf": diag.get("acf", {}).get("lag_2"),
                "lag_4_acf": diag.get("acf", {}).get("lag_4"),
            }
        )

    def summarize_metric(key: str) -> dict[str, Any]:
        vals = [
            st[key]
            for st in repo_stats
            if st[key] is not None and not math.isnan(st[key])
        ]
        if not vals:
            return {
                "p25": None,
                "p25_null_reason": "no_valid_repos",
                "median": None,
                "median_null_reason": "no_valid_repos",
                "p75": None,
                "p75_null_reason": "no_valid_repos",
                "valid_count": 0,
            }
        s = pl.Series("v", vals)
        return {
            "p25": float(s.quantile(0.25, "linear")),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75, "linear")),
            "valid_count": len(vals),
        }

    metrics_summary = {
        "target_non_null_pct": summarize_metric("target_non_null_pct"),
        "class_positive_rate": summarize_metric("class_positive_rate"),
        "pearson_r": summarize_metric("pearson_r"),
        "spearman_rho": summarize_metric("spearman_rho"),
        "drift_ratio": summarize_metric("drift_ratio"),
        "lag_1_acf": summarize_metric("lag_1_acf"),
        "lag_2_acf": summarize_metric("lag_2_acf"),
        "lag_4_acf": summarize_metric("lag_4_acf"),
    }

    return {
        "valid_repo_count": len(repo_stats),
        "metrics": metrics_summary,
        "evaluation_protocol": _get_evaluation_protocol(),
    }


def _get_evaluation_protocol() -> dict[str, str]:
    return {
        "split_strategy": "temporal_split_by_week_start_date",
        "cross_repo_generalization": "GroupKFold(groups=repo_key)",
        "note": "Downstream model validation must strictly follow chronological splits on week_start_date. Cross-repo evaluation must group folds by repo_key.",
    }
