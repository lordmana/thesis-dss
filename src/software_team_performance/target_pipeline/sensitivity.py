"""Step 4b: Sensitivity analysis suite covering S1-S5 protocols."""

from __future__ import annotations

import math
import random
from typing import Any

import polars as pl

from software_team_performance.target_pipeline.comparison import compute_series_diagnostics
from software_team_performance.target_pipeline.config import PipelineConfig, TpsWeights
from software_team_performance.target_pipeline.contracts import (
    ATOMIC_SIGNALS,
    REPO_WEEK_TARGETS_SCHEMA,
    validate_columns,
)
from software_team_performance.target_pipeline.signals import count_weekly_signals
from software_team_performance.target_pipeline.targets import (
    build_targets_shrinkage,
    compute_causal_eb_priors,
    compute_components,
    compute_components_shrinkage,
)


def compute_spearman_rho(s1: pl.Series, s2: pl.Series) -> float | None:
    """Compute Spearman rank correlation using pure Polars rank transformation."""
    df = pl.DataFrame({"x": s1, "y": s2}).drop_nulls()
    if df.height < 2:
        return None
    if df["x"].n_unique() <= 1 or df["y"].n_unique() <= 1:
        return None
    ranked = df.select(
        pl.col("x").rank().alias("r1"),
        pl.col("y").rank().alias("r2"),
    )
    val = ranked.select(pl.corr("r1", "r2"))[0, 0]
    return float(val) if val is not None and not math.isnan(val) else None


def compute_cohen_kappa(c1: pl.Series, c2: pl.Series) -> float | None:
    """Compute Cohen's kappa for two binary series in {0, 1}."""
    df = pl.DataFrame({"c1": c1, "c2": c2}).drop_nulls()
    n = df.height
    if n == 0:
        return None

    p0 = float((df["c1"] == df["c2"]).sum() / n)
    p_c1 = float((df["c1"] == 1).sum() / n)
    p_c2 = float((df["c2"] == 1).sum() / n)

    pe = p_c1 * p_c2 + (1.0 - p_c1) * (1.0 - p_c2)
    if pe == 1.0:
        return 1.0 if p0 == 1.0 else 0.0

    kappa = (p0 - pe) / (1.0 - pe)
    return float(kappa)


def compute_jaccard_overlap(s1: pl.Series, s2: pl.Series, q: float, upper: bool = True) -> float | None:
    """Compute Jaccard similarity between top/bottom quantile sets."""
    df = pl.DataFrame({"s1": s1, "s2": s2}).with_columns(
        pl.int_range(0, pl.len()).alias("_idx")
    ).drop_nulls()
    if df.height == 0:
        return None

    q1 = df["s1"].quantile(q, "linear")
    q2 = df["s2"].quantile(q, "linear")
    if q1 is None or q2 is None:
        return None

    if upper:
        set1 = set(df.filter(pl.col("s1") >= q1)["_idx"].to_list())
        set2 = set(df.filter(pl.col("s2") >= q2)["_idx"].to_list())
    else:
        set1 = set(df.filter(pl.col("s1") <= q1)["_idx"].to_list())
        set2 = set(df.filter(pl.col("s2") <= q2)["_idx"].to_list())

    union = len(set1 | set2)
    if union == 0:
        return 1.0
    return float(len(set1 & set2) / union)


def compute_s1_pooled_params(
    repo_week_signals: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> pl.DataFrame:
    """Compute historical pooled normalization parameters per origin week t.

    Adheres strictly to REQ-SEN-01:
    - Filters rows with week_start_date <= t.
    - Requires valid historical sample count >= cfg.m_min_hist.
    - Computes L_S,t = min, U_S,t = quantile(0.95, 'linear') for quality, rework, inflow_pressure.
    - Computes L_tps, U_tps over historical scaled tps_raw.
    """
    df_comp = compute_components(repo_week_signals, cfg=cfg)
    weeks = df_comp["week_start_date"].unique().sort().to_list()

    w = cfg.weights
    rows: list[dict[str, Any]] = []

    for t in weeks:
        hist = df_comp.filter(pl.col("week_start_date") <= t)
        valid = hist.filter(
            pl.col("quality").is_not_null()
            & pl.col("rework").is_not_null()
            & pl.col("inflow_pressure").is_not_null()
        )
        m_t = valid.height

        if m_t < cfg.m_min_hist:
            rows.append(
                {
                    "origin_week": t,
                    "L_q": None,
                    "U_q": None,
                    "L_r": None,
                    "U_r": None,
                    "L_i": None,
                    "U_i": None,
                    "L_tps": None,
                    "U_tps": None,
                    "valid_samples": m_t,
                }
            )
            continue

        l_q = float(valid["quality"].min())
        u_q = float(valid["quality"].quantile(0.95, "linear"))
        l_r = float(valid["rework"].min())
        u_r = float(valid["rework"].quantile(0.95, "linear"))
        l_i = float(valid["inflow_pressure"].min())
        u_i = float(valid["inflow_pressure"].quantile(0.95, "linear"))

        # Scale historical rows
        def _scale(s: pl.Series, l_val: float, u_val: float) -> pl.Series:
            span = u_val - l_val
            if span == 0:
                return pl.Series("s", [0.5] * len(s))
            return ((s - l_val) / span).clip(0.0, 1.0)

        q_tilde = _scale(valid["quality"], l_q, u_q)
        r_tilde = _scale(valid["rework"], l_r, u_r)
        i_tilde = _scale(valid["inflow_pressure"], l_i, u_i)

        tps_raw_hist = q_tilde * (1.0 - w.a_rework * r_tilde) - w.b_inflow * i_tilde
        l_tps = float(tps_raw_hist.min())
        u_tps = float(tps_raw_hist.quantile(0.95, "linear"))

        rows.append(
            {
                "origin_week": t,
                "L_q": l_q,
                "U_q": u_q,
                "L_r": l_r,
                "U_r": u_r,
                "L_i": l_i,
                "U_i": u_i,
                "L_tps": l_tps,
                "U_tps": u_tps,
                "valid_samples": m_t,
            }
        )

    schema: dict[str, pl.DataType] = {
        "origin_week": pl.Date,
        "L_q": pl.Float64,
        "U_q": pl.Float64,
        "L_r": pl.Float64,
        "U_r": pl.Float64,
        "L_i": pl.Float64,
        "U_i": pl.Float64,
        "L_tps": pl.Float64,
        "U_tps": pl.Float64,
        "valid_samples": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema)


def compute_s2_thresholds(
    repo_week_signals: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> pl.DataFrame:
    """Compute historical quantile classification thresholds per origin week t.

    Adheres strictly to REQ-SEN-02:
    - Filters rows with week_start_date <= t.
    - Requires valid historical sample count >= cfg.m_min_hist.
    - Computes tau_t = quantile(cfg.tau_hist_q, 'linear') on pooled tps_norm.
    """
    df_comp = compute_components(repo_week_signals, cfg=cfg)
    weeks = df_comp["week_start_date"].unique().sort().to_list()

    rows: list[dict[str, Any]] = []
    for t in weeks:
        hist = df_comp.filter(pl.col("week_start_date") <= t)
        valid = hist.filter(pl.col("tps_norm").is_not_null())
        m_t = valid.height

        if m_t < cfg.m_min_hist:
            rows.append({"origin_week": t, "tau_t": None, "valid_samples": m_t})
            continue

        tau = float(valid["tps_norm"].quantile(cfg.tau_hist_q, "linear"))
        rows.append({"origin_week": t, "tau_t": tau, "valid_samples": m_t})

    schema: dict[str, pl.DataType] = {
        "origin_week": pl.Date,
        "tau_t": pl.Float64,
        "valid_samples": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema)


def run_sensitivity_suite(
    repo_week_signals: pl.DataFrame,
    global_week_signals: pl.DataFrame,
    repo_week_targets: pl.DataFrame,
    global_week_targets: pl.DataFrame,
    df_signal_events: pl.DataFrame,
    df_week_cov: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> dict[str, Any]:
    """Execute complete sensitivity suite S1 through S5.

    Adheres to REQ-SEN-01 through REQ-SEN-05:
    - S1: Historical pooled causal normalization.
    - S2: Historical quantile classification threshold.
    - S3: Bot review inclusion sensitivity.
    - S4: Small-denominator threshold k sensitivity.
    - S5: Component weight grid and joint random Monte Carlo sensitivity.
    """
    # -------------------------------------------------------------
    # S1: Causal historical pooled normalization
    # -------------------------------------------------------------
    df_s1_params = compute_s1_pooled_params(repo_week_signals, cfg=cfg)
    valid_s1_weeks = df_s1_params.filter(pl.col("L_tps").is_not_null())

    s1_rho: float | None = None
    s1_agreement: float | None = None
    s1_null_reason: str | None = None

    if valid_s1_weeks.height > 0:
        # Join parameters to repo_week_targets on week_start_date == origin_week
        # We need raw components at target week t+1
        df_comp = compute_components(repo_week_signals, cfg=cfg)
        right_comp = df_comp.select(
            pl.col("repo_key").alias("_r_key"),
            pl.col("week_start_date").alias("_r_week"),
            pl.col("quality").alias("_t1_quality"),
            pl.col("rework").alias("_t1_rework"),
            pl.col("inflow_pressure").alias("_t1_inflow"),
        )
        s1_joined = (
            repo_week_targets.join(
                df_s1_params, left_on="week_start_date", right_on="origin_week", how="left"
            )
            .join(
                right_comp,
                left_on=["repo_key", "next_week_start_date"],
                right_on=["_r_key", "_r_week"],
                how="left",
            )
        )

        valid_s1_rows = s1_joined.filter(
            pl.col("L_tps").is_not_null()
            & pl.col("_t1_quality").is_not_null()
            & pl.col("_t1_rework").is_not_null()
            & pl.col("_t1_inflow").is_not_null()
            & pl.col("target_composite_tps_next_wk").is_not_null()
        )

        if valid_s1_rows.height > 0:
            w = cfg.weights
            q_span = pl.col("U_q") - pl.col("L_q")
            r_span = pl.col("U_r") - pl.col("L_r")
            i_span = pl.col("U_i") - pl.col("L_i")
            tps_span = pl.col("U_tps") - pl.col("L_tps")

            q_tilde = pl.when(q_span == 0).then(0.5).otherwise(
                ((pl.col("_t1_quality") - pl.col("L_q")) / q_span).clip(0.0, 1.0)
            )
            r_tilde = pl.when(r_span == 0).then(0.5).otherwise(
                ((pl.col("_t1_rework") - pl.col("L_r")) / r_span).clip(0.0, 1.0)
            )
            i_tilde = pl.when(i_span == 0).then(0.5).otherwise(
                ((pl.col("_t1_inflow") - pl.col("L_i")) / i_span).clip(0.0, 1.0)
            )

            tps_raw_t1 = (
                q_tilde * (pl.lit(1.0) - pl.lit(w.a_rework) * r_tilde)
                - pl.lit(w.b_inflow) * i_tilde
            )
            tps_pooled = pl.when(tps_span == 0).then(0.5).otherwise(
                ((tps_raw_t1 - pl.col("L_tps")) / tps_span).clip(0.0, 1.0)
            )

            eval_df = valid_s1_rows.with_columns(
                tps_pooled.alias("tps_pooled"),
                (tps_pooled >= cfg.tau_fixed).cast(pl.Int8).alias("class_pooled"),
            )

            s1_rho = compute_spearman_rho(
                eval_df["target_composite_tps_next_wk"], eval_df["tps_pooled"]
            )
            s1_agreement = float(
                (eval_df["class_pooled"] == eval_df["target_composite_class_next_wk"]).mean()
            )
            if s1_rho is None:
                s1_null_reason = "Zero variance or fewer than 2 valid paired rows"
        else:
            s1_null_reason = "No valid paired rows with historical pooled parameters and next-week components"
    else:
        s1_null_reason = f"Historical sample size < m_min_hist ({cfg.m_min_hist}) across all origin weeks"

    s1_dict: dict[str, Any] = {
        "valid_origin_weeks_count": valid_s1_weeks.height,
        "spearman_rho": s1_rho,
        "class_agreement": s1_agreement,
    }
    if s1_rho is None:
        s1_dict["spearman_rho_null_reason"] = s1_null_reason or "Insufficient data"
    if s1_agreement is None:
        s1_dict["class_agreement_null_reason"] = s1_null_reason or "Insufficient data"

    # -------------------------------------------------------------
    # S2: Historical quantile classification threshold
    # -------------------------------------------------------------
    df_s2_thresholds = compute_s2_thresholds(repo_week_signals, cfg=cfg)
    s2_joined = repo_week_targets.join(
        df_s2_thresholds, left_on="week_start_date", right_on="origin_week", how="left"
    )
    valid_s2_rows = s2_joined.filter(
        pl.col("tau_t").is_not_null()
        & pl.col("target_composite_tps_next_wk").is_not_null()
    )

    s2_agreement: float | None = None
    s2_kappa: float | None = None
    p_pos_primary: float | None = None
    p_pos_hist: float | None = None

    if valid_s2_rows.height > 0:
        c_hist = (
            valid_s2_rows["target_composite_tps_next_wk"] >= valid_s2_rows["tau_t"]
        ).cast(pl.Int8)
        c_prim = valid_s2_rows["target_composite_class_next_wk"]

        s2_agreement = float((c_hist == c_prim).mean())
        s2_kappa = compute_cohen_kappa(c_prim, c_hist)
        p_pos_primary = float((c_prim == 1).sum() / c_prim.len())
        p_pos_hist = float((c_hist == 1).sum() / c_hist.len())

    tau_vals = df_s2_thresholds["tau_t"].drop_nulls()
    tau_summary: dict[str, Any] = {
        "min": float(tau_vals.min()) if tau_vals.len() > 0 else None,
        "median": float(tau_vals.median()) if tau_vals.len() > 0 else None,
        "max": float(tau_vals.max()) if tau_vals.len() > 0 else None,
    }
    if tau_vals.len() == 0:
        reason = f"Historical sample size < m_min_hist ({cfg.m_min_hist}) across all origin weeks"
        tau_summary["min_null_reason"] = reason
        tau_summary["median_null_reason"] = reason
        tau_summary["max_null_reason"] = reason

    s2_dict: dict[str, Any] = {
        "tau_summary": tau_summary,
        "class_agreement": s2_agreement,
        "cohen_kappa": s2_kappa,
        "primary_positive_rate": p_pos_primary,
        "hist_positive_rate": p_pos_hist,
    }
    if valid_s2_rows.height == 0:
        s2_reason = f"No valid rows meeting m_min_hist ({cfg.m_min_hist}) with non-null next-week TPS"
        s2_dict["class_agreement_null_reason"] = s2_reason
        s2_dict["cohen_kappa_null_reason"] = s2_reason
        s2_dict["primary_positive_rate_null_reason"] = s2_reason
        s2_dict["hist_positive_rate_null_reason"] = s2_reason

    # -------------------------------------------------------------
    # S3: Review signals including bots
    # -------------------------------------------------------------
    df_counts_bots = count_weekly_signals(
        df_signal_events, include_bots_in_reviews=True
    )
    # Join with repo_week base frame
    base_frame = repo_week_signals.select(
        ["repo_key", "repo_name", "iso_year", "iso_week", "week_start_date", "hours_missing"]
    )
    repo_week_bots = (
        base_frame.join(
            df_counts_bots, on=["repo_key", "week_start_date"], how="left"
        )
        .with_columns(
            [pl.col(sig).fill_null(0).cast(pl.Int64) for sig in ATOMIC_SIGNALS]
        )
        .sort(["repo_key", "week_start_date"])
    )
    df_comp_bots = compute_components(repo_week_bots, cfg=cfg)

    # Next-week causal self-join for bot version
    right_bots = df_comp_bots.select(
        pl.col("repo_key").alias("_r_key"),
        pl.col("week_start_date").alias("_r_week"),
        pl.col("tps_norm").alias("tps_bots_next_wk"),
    )
    s3_eval = repo_week_targets.join(
        right_bots,
        left_on=["repo_key", "next_week_start_date"],
        right_on=["_r_key", "_r_week"],
        how="left",
    ).filter(
        pl.col("target_composite_tps_next_wk").is_not_null()
        & pl.col("tps_bots_next_wk").is_not_null()
    )

    s3_rho: float | None = None
    s3_mad: float | None = None
    s3_agreement: float | None = None

    if s3_eval.height > 0:
        s3_rho = compute_spearman_rho(
            s3_eval["target_composite_tps_next_wk"], s3_eval["tps_bots_next_wk"]
        )
        s3_mad = float(
            (s3_eval["target_composite_tps_next_wk"] - s3_eval["tps_bots_next_wk"])
            .abs()
            .mean()
        )
        c_prim = (s3_eval["target_composite_tps_next_wk"] >= cfg.tau_fixed).cast(pl.Int8)
        c_bots = (s3_eval["tps_bots_next_wk"] >= cfg.tau_fixed).cast(pl.Int8)
        s3_agreement = float((c_prim == c_bots).mean())

    s3_dict: dict[str, Any] = {
        "spearman_rho": s3_rho,
        "mad": s3_mad,
        "class_agreement": s3_agreement,
    }
    if s3_rho is None:
        s3_dict["spearman_rho_null_reason"] = "Fewer than 2 valid paired rows or zero variance"
    if s3_mad is None:
        s3_dict["mad_null_reason"] = "Zero valid paired rows"
    if s3_agreement is None:
        s3_dict["class_agreement_null_reason"] = "Zero valid paired rows"

    # -------------------------------------------------------------
    # S4: Small-denominator threshold k in cfg.k_sensitivity_values
    # -------------------------------------------------------------
    s4_results: dict[str, Any] = {}
    for k in cfg.k_sensitivity_values:
        # Repo-week evaluation
        df_k = compute_components(repo_week_signals, cfg=cfg, k_min_denom=k)
        right_k = df_k.select(
            pl.col("repo_key").alias("_r_key"),
            pl.col("week_start_date").alias("_r_week"),
            pl.col("tps_norm").alias(f"tps_k_{k}_next_wk"),
        )
        s4_eval = repo_week_targets.join(
            right_k,
            left_on=["repo_key", "next_week_start_date"],
            right_on=["_r_key", "_r_week"],
            how="left",
        ).filter(pl.col("target_composite_tps_next_wk").is_not_null())

        non_null_pct = float(
            (df_k["tps_norm"].is_not_null().sum() / max(df_k.height, 1)) * 100.0
        )
        k_eval_valid = s4_eval.filter(pl.col(f"tps_k_{k}_next_wk").is_not_null())
        k_rho = (
            compute_spearman_rho(
                k_eval_valid["target_composite_tps_next_wk"],
                k_eval_valid[f"tps_k_{k}_next_wk"],
            )
            if k_eval_valid.height > 0
            else None
        )

        # Global-week evaluation
        df_gk = compute_components(global_week_signals, cfg=cfg, k_min_denom=k)
        right_gk = df_gk.select(
            pl.col("week_start_date").alias("_r_week"),
            pl.col("tps_norm").alias(f"gtps_k_{k}_next_wk"),
        )
        s4_geval = global_week_targets.join(
            right_gk,
            left_on="next_week_start_date",
            right_on="_r_week",
            how="left",
        ).filter(pl.col("target_composite_tps_next_wk").is_not_null())

        g_non_null_pct = float(
            (df_gk["tps_norm"].is_not_null().sum() / max(df_gk.height, 1)) * 100.0
        )
        gk_eval_valid = s4_geval.filter(pl.col(f"gtps_k_{k}_next_wk").is_not_null())
        gk_rho = (
            compute_spearman_rho(
                gk_eval_valid["target_composite_tps_next_wk"],
                gk_eval_valid[f"gtps_k_{k}_next_wk"],
            )
            if gk_eval_valid.height > 0
            else None
        )

        k_entry: dict[str, Any] = {
            "tps_non_null_pct": non_null_pct,
            "spearman_rho": k_rho,
            "global_tps_non_null_pct": g_non_null_pct,
            "global_spearman_rho": gk_rho,
        }
        if k_rho is None:
            k_entry["spearman_rho_null_reason"] = "Fewer than 2 valid repo-week pairs or zero variance"
        if gk_rho is None:
            k_entry["global_spearman_rho_null_reason"] = "Fewer than 2 valid global-week pairs or zero variance"
        s4_results[f"k_{k}"] = k_entry

    # -------------------------------------------------------------
    # S5: Component weights sensitivity
    # -------------------------------------------------------------
    def _eval_weights(w_candidate: TpsWeights) -> dict[str, Any]:
        comp_cand = compute_components(repo_week_signals, cfg=cfg, weights=w_candidate)
        right_cand = comp_cand.select(
            pl.col("repo_key").alias("_r_key"),
            pl.col("week_start_date").alias("_r_week"),
            pl.col("tps_norm").alias("tps_cand_next_wk"),
        )
        eval_cand = repo_week_targets.join(
            right_cand,
            left_on=["repo_key", "next_week_start_date"],
            right_on=["_r_key", "_r_week"],
            how="left",
        ).filter(
            pl.col("target_composite_tps_next_wk").is_not_null()
            & pl.col("tps_cand_next_wk").is_not_null()
        )

        if eval_cand.height == 0:
            reason = "Zero valid paired rows with non-null primary and candidate TPS"
            return {
                "spearman_rho": None,
                "spearman_rho_null_reason": reason,
                "class_agreement": None,
                "class_agreement_null_reason": reason,
                "cohen_kappa": None,
                "cohen_kappa_null_reason": reason,
                "positive_rate": None,
                "positive_rate_null_reason": reason,
                "top10_jaccard": None,
                "top10_jaccard_null_reason": reason,
                "bottom10_jaccard": None,
                "bottom10_jaccard_null_reason": reason,
            }

        s_prim = eval_cand["target_composite_tps_next_wk"]
        s_cand = eval_cand["tps_cand_next_wk"]
        c_prim = (s_prim >= cfg.tau_fixed).cast(pl.Int8)
        c_cand = (s_cand >= cfg.tau_fixed).cast(pl.Int8)

        rho_v = compute_spearman_rho(s_prim, s_cand)
        kappa_v = compute_cohen_kappa(c_prim, c_cand)
        top10_v = compute_jaccard_overlap(s_prim, s_cand, 0.90, upper=True)
        bot10_v = compute_jaccard_overlap(s_prim, s_cand, 0.10, upper=False)

        res: dict[str, Any] = {
            "spearman_rho": rho_v,
            "class_agreement": float((c_prim == c_cand).mean()),
            "cohen_kappa": kappa_v,
            "positive_rate": float((c_cand == 1).sum() / c_cand.len()),
            "top10_jaccard": top10_v,
            "bottom10_jaccard": bot10_v,
        }
        if rho_v is None:
            res["spearman_rho_null_reason"] = "Zero variance or fewer than 2 paired observations"
        if kappa_v is None:
            res["cohen_kappa_null_reason"] = "Zero paired observations"
        if top10_v is None:
            res["top10_jaccard_null_reason"] = "Insufficient observations for quantile"
        if bot10_v is None:
            res["bottom10_jaccard_null_reason"] = "Insufficient observations for quantile"
        return res

    # Baselines
    baselines = {
        "equal_weights": _eval_weights(TpsWeights(0.5, 0.5, 0.5, 0.5)),
        "quality_only": _eval_weights(TpsWeights(1.0, 0.0, 0.0, 0.0)),
        "rework_only": _eval_weights(TpsWeights(0.0, 1.0, 1.0, 0.0)),
        "inflow_only": _eval_weights(TpsWeights(0.0, 0.0, 0.0, 1.0)),
    }

    # Single-factor perturbation grid (20 runs: 5 per parameter)
    single_factor_results: dict[str, list[dict[str, Any]]] = {
        "wq_cov": [],
        "wr_rej": [],
        "a_rework": [],
        "b_inflow": [],
    }
    grid_pts = [0.1, 0.3, 0.5, 0.7, 0.9]
    for val in grid_pts:
        single_factor_results["wq_cov"].append(
            {"value": val, **_eval_weights(TpsWeights(wq_cov=val))}
        )
        single_factor_results["wr_rej"].append(
            {"value": val, **_eval_weights(TpsWeights(wr_rej=val))}
        )
        single_factor_results["a_rework"].append(
            {"value": val, **_eval_weights(TpsWeights(a_rework=val))}
        )
        single_factor_results["b_inflow"].append(
            {"value": val, **_eval_weights(TpsWeights(b_inflow=val))}
        )

    # Identify most sensitive parameters sorted descending by variation magnitude (1 - min(spearman_rho))
    param_sensitivities: list[dict[str, Any]] = []
    for param_name, runs in single_factor_results.items():
        rhos = [r["spearman_rho"] for r in runs if r["spearman_rho"] is not None]
        kappas = [r["cohen_kappa"] for r in runs if r["cohen_kappa"] is not None]
        rho_range = float(max(rhos) - min(rhos)) if rhos else 0.0
        min_rho = float(min(rhos)) if rhos else None
        kappa_range = float(max(kappas) - min(kappas)) if kappas else 0.0
        entry: dict[str, Any] = {
            "parameter": param_name,
            "spearman_rho_range": rho_range,
            "min_spearman_rho": min_rho,
            "cohen_kappa_range": kappa_range,
        }
        if min_rho is None:
            entry["min_spearman_rho_null_reason"] = "No valid Spearman rho across single-factor grid"
        param_sensitivities.append(entry)

    param_sensitivities.sort(
        key=lambda x: (x["spearman_rho_range"], x["cohen_kappa_range"]),
        reverse=True,
    )

    # Joint random weights (cfg.n_random_weights runs)
    rnd = random.Random(cfg.sensitivity_seed)
    random_metrics: list[dict[str, Any]] = []

    for _ in range(cfg.n_random_weights):
        w_rnd = TpsWeights(
            wq_cov=rnd.uniform(0.0, 1.0),
            wr_rej=rnd.uniform(0.0, 1.0),
            a_rework=rnd.uniform(0.0, 1.0),
            b_inflow=rnd.uniform(0.0, 1.0),
        )
        random_metrics.append(_eval_weights(w_rnd))

    # Summarize random metrics: P5, P50, P95
    def _quantiles(metric_key: str) -> dict[str, Any]:
        vals = [
            m[metric_key]
            for m in random_metrics
            if m[metric_key] is not None and not math.isnan(m[metric_key])
        ]
        if not vals:
            reason = f"No valid {metric_key} values across random weight runs"
            return {
                "p5": None,
                "p5_null_reason": reason,
                "p50": None,
                "p50_null_reason": reason,
                "p95": None,
                "p95_null_reason": reason,
            }
        s = pl.Series("v", vals)
        return {
            "p5": float(s.quantile(0.05, "linear")),
            "p50": float(s.median()),
            "p95": float(s.quantile(0.95, "linear")),
        }

    random_summary = {
        "spearman_rho": _quantiles("spearman_rho"),
        "class_agreement": _quantiles("class_agreement"),
        "cohen_kappa": _quantiles("cohen_kappa"),
        "top10_jaccard": _quantiles("top10_jaccard"),
        "bottom10_jaccard": _quantiles("bottom10_jaccard"),
    }

    p5_rho = random_summary["spearman_rho"]["p5"]
    p5_kappa = random_summary["cohen_kappa"]["p5"]
    is_robust = (
        bool(p5_rho >= 0.90 and p5_kappa >= 0.70)
        if p5_rho is not None and p5_kappa is not None
        else False
    )

    s5_dict = {
        "robust": is_robust,
        "most_sensitive_parameters": param_sensitivities,
        "baselines": baselines,
        "single_factor_grid": single_factor_results,
        "joint_random_summary": random_summary,
    }

    return {
        "S1_pooled_normalization": s1_dict,
        "S2_historical_threshold": s2_dict,
        "S3_bot_review_inclusion": s3_dict,
        "S4_k_min_denom_sensitivity": s4_results,
        "S5_weights_sensitivity": s5_dict,
    }


def evaluate_shrinkage_comparison(
    repo_week_signals: pl.DataFrame,
    global_week_signals: pl.DataFrame,
    repo_week_targets_orig: pl.DataFrame,
    global_week_targets_orig: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
    m_prior_grid: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0),
) -> dict[str, Any]:
    """Execute systematic comparative evaluation between hard threshold (k=3) and EB shrinkage.

    Evaluates across four key dimensions:
    1. Coverage recovery (retained rows, percentage, active repositories).
    2. Rank concordance on overlapping subset (Spearman rho, Pearson r, MAD, Jaccard).
    3. Variance reduction & boundary collapse in small-denominator boundary subsets.
    4. Time series stationarity & orthogonality against target_pr_merged_next_wk.
    """
    total_rows = repo_week_targets_orig.height
    orig_valid_df = repo_week_targets_orig.filter(
        pl.col("target_composite_tps_next_wk").is_not_null()
    )
    orig_non_null = orig_valid_df.height
    orig_pct = float(orig_non_null / max(total_rows, 1) * 100.0)
    orig_repos = set(orig_valid_df["repo_key"].unique().to_list())

    # Build configurations to evaluate
    configs: list[dict[str, Any]] = []
    for m in m_prior_grid:
        configs.append(
            {
                "key": f"shrinkage_m_{m}",
                "name": f"EB Shrinkage (M={m}, pr_or_review_active)",
                "prior_mode": "fixed",
                "m_prior": float(m),
                "activity_gate": "pr_or_review_active",
            }
        )
    configs.append(
        {
            "key": "shrinkage_mom",
            "name": "EB Shrinkage (Method-of-Moments, pr_or_review_active)",
            "prior_mode": "mom",
            "m_prior": 3.0,
            "activity_gate": "pr_or_review_active",
        }
    )
    configs.append(
        {
            "key": "shrinkage_strict_k3",
            "name": "EB Shrinkage (M=3.0, strict_k3)",
            "prior_mode": "fixed",
            "m_prior": 3.0,
            "activity_gate": "strict_k3",
        }
    )
    configs.append(
        {
            "key": "shrinkage_any_activity",
            "name": "EB Shrinkage (M=3.0, any_activity)",
            "prior_mode": "fixed",
            "m_prior": 3.0,
            "activity_gate": "any_activity",
        }
    )
    configs.append(
        {
            "key": "shrinkage_dense_none",
            "name": "EB Shrinkage (M=3.0, 100% Dense / No Gate)",
            "prior_mode": "fixed",
            "m_prior": 3.0,
            "activity_gate": "none",
        }
    )

    coverage_recovery: dict[str, Any] = {
        "original_k3": {
            "name": "Original Hard Masking (k=3)",
            "total_rows": total_rows,
            "non_null_rows": orig_non_null,
            "non_null_pct": orig_pct,
            "active_repos": len(orig_repos),
            "recovered_repos_count": 0,
        }
    }

    concordance_on_overlap: dict[str, Any] = {}
    stationarity_and_orthogonality: dict[str, Any] = {}

    # Diagnostics for original baseline
    g_orig_complete = global_week_targets_orig.filter(
        pl.col("coverage_status") == "complete"
    )
    g_orig_diag = compute_series_diagnostics(
        g_orig_complete, "target_composite_tps_next_wk", cfg=cfg
    )
    g_orig_paired = g_orig_complete.filter(
        pl.col("target_composite_tps_next_wk").is_not_null()
        & pl.col("target_pr_merged_next_wk").is_not_null()
    )
    g_orig_r = (
        float(
            g_orig_paired.select(
                pl.corr("target_composite_tps_next_wk", "target_pr_merged_next_wk")
            )[0, 0]
        )
        if g_orig_paired.height > 1
        else None
    )
    g_orig_rho = (
        compute_spearman_rho(
            g_orig_paired["target_composite_tps_next_wk"],
            g_orig_paired["target_pr_merged_next_wk"].cast(pl.Float64),
        )
        if g_orig_paired.height > 1
        else None
    )

    stationarity_and_orthogonality["original_k3"] = {
        "mean": g_orig_diag.get("mean"),
        "std": g_orig_diag.get("std"),
        "drift_ratio": g_orig_diag.get("drift_ratio"),
        "lag_1_acf": g_orig_diag.get("acf", {}).get("lag_1"),
        "lag_2_acf": g_orig_diag.get("acf", {}).get("lag_2"),
        "lag_4_acf": g_orig_diag.get("acf", {}).get("lag_4"),
        "pearson_r_with_merged": g_orig_r,
        "spearman_rho_with_merged": g_orig_rho,
    }

    # Signal lookup for t+1 issue activity
    t1_signals = repo_week_signals.select(
        pl.col("repo_key").alias("_lk"),
        pl.col("week_start_date").alias("_lw"),
        pl.col("issue_closed").alias("_next_issue_closed"),
    )

    for c in configs:
        k = c["key"]
        cand_repo, cand_glob = build_targets_shrinkage(
            repo_week_signals,
            global_week_signals,
            cfg=cfg,
            prior_mode=c["prior_mode"],
            m_prior=c["m_prior"],
            activity_gate=c["activity_gate"],
        )

        cand_valid = cand_repo.filter(
            pl.col("target_composite_tps_next_wk").is_not_null()
        )
        cand_non_null = cand_valid.height
        cand_pct = float(cand_non_null / max(total_rows, 1) * 100.0)
        cand_repos = set(cand_valid["repo_key"].unique().to_list())
        recovered_repos = cand_repos - orig_repos

        # Count active repo-weeks where target week issue_closed == 0
        cand_with_t1 = cand_valid.join(
            t1_signals,
            left_on=["repo_key", "next_week_start_date"],
            right_on=["_lk", "_lw"],
            how="left",
        )
        no_issue_weeks = cand_with_t1.filter(
            pl.col("_next_issue_closed") == 0
        ).height

        coverage_recovery[k] = {
            "name": c["name"],
            "total_rows": total_rows,
            "non_null_rows": cand_non_null,
            "non_null_pct": cand_pct,
            "active_repos": len(cand_repos),
            "recovered_repos_count": len(recovered_repos),
            "coverage_gain_rows": cand_non_null - orig_non_null,
            "no_issue_active_repo_weeks": no_issue_weeks,
        }

        # Overlapping concordance
        paired = repo_week_targets_orig.select(
            ["repo_key", "week_start_date", "target_composite_tps_next_wk"]
        ).join(
            cand_repo.select(
                [
                    "repo_key",
                    "week_start_date",
                    pl.col("target_composite_tps_next_wk").alias("cand_tps"),
                ]
            ),
            on=["repo_key", "week_start_date"],
            how="inner",
        ).filter(
            pl.col("target_composite_tps_next_wk").is_not_null()
            & pl.col("cand_tps").is_not_null()
        )

        if paired.height > 1:
            p_r = float(
                paired.select(
                    pl.corr("target_composite_tps_next_wk", "cand_tps")
                )[0, 0]
            )
            p_rho = compute_spearman_rho(
                paired["target_composite_tps_next_wk"], paired["cand_tps"]
            )
            p_mad = float(
                (paired["target_composite_tps_next_wk"] - paired["cand_tps"])
                .abs()
                .mean()
            )
            top10_j = compute_jaccard_overlap(
                paired["target_composite_tps_next_wk"],
                paired["cand_tps"],
                0.90,
                upper=True,
            )
            bot10_j = compute_jaccard_overlap(
                paired["target_composite_tps_next_wk"],
                paired["cand_tps"],
                0.10,
                upper=False,
            )
        else:
            p_r = p_rho = p_mad = top10_j = bot10_j = None

        concordance_on_overlap[k] = {
            "overlap_count": paired.height,
            "pearson_r": p_r,
            "spearman_rho": p_rho,
            "mad": p_mad,
            "top10_jaccard": top10_j,
            "bottom10_jaccard": bot10_j,
        }

        # Global time series diagnostics
        g_cand_complete = cand_glob.filter(
            pl.col("coverage_status") == "complete"
        )
        g_cand_diag = compute_series_diagnostics(
            g_cand_complete, "target_composite_tps_next_wk", cfg=cfg
        )
        g_cand_paired = g_cand_complete.filter(
            pl.col("target_composite_tps_next_wk").is_not_null()
            & pl.col("target_pr_merged_next_wk").is_not_null()
        )
        cand_g_r = (
            float(
                g_cand_paired.select(
                    pl.corr(
                        "target_composite_tps_next_wk",
                        "target_pr_merged_next_wk",
                    )
                )[0, 0]
            )
            if g_cand_paired.height > 1
            else None
        )
        cand_g_rho = (
            compute_spearman_rho(
                g_cand_paired["target_composite_tps_next_wk"],
                g_cand_paired["target_pr_merged_next_wk"].cast(pl.Float64),
            )
            if g_cand_paired.height > 1
            else None
        )

        stationarity_and_orthogonality[k] = {
            "mean": g_cand_diag.get("mean"),
            "std": g_cand_diag.get("std"),
            "drift_ratio": g_cand_diag.get("drift_ratio"),
            "lag_1_acf": g_cand_diag.get("acf", {}).get("lag_1"),
            "lag_2_acf": g_cand_diag.get("acf", {}).get("lag_2"),
            "lag_4_acf": g_cand_diag.get("acf", {}).get("lag_4"),
            "pearson_r_with_merged": cand_g_r,
            "spearman_rho_with_merged": cand_g_rho,
        }

    # 3. Variance reduction in small-denominator boundary subsets
    sub_reop = repo_week_signals.filter(
        (pl.col("issue_closed") >= 1) & (pl.col("issue_closed") <= 5)
    )
    raw_reop = (
        pl.min_horizontal("issue_reopened", "issue_closed").cast(pl.Float64)
        / pl.col("issue_closed").cast(pl.Float64)
    )
    shrunk_reop = (
        pl.min_horizontal("issue_reopened", "issue_closed").cast(pl.Float64)
        + 3.0 * 0.0522
    ) / (pl.col("issue_closed").cast(pl.Float64) + 3.0)

    comp_reop = sub_reop.select(raw_reop.alias("raw"), shrunk_reop.alias("shrunk"))
    reop_raw_std = float(comp_reop["raw"].std())
    reop_shrunk_std = float(comp_reop["shrunk"].std())
    reop_raw_collapse = float(
        ((comp_reop["raw"] == 0.0) | (comp_reop["raw"] == 1.0)).mean() * 100.0
    )
    reop_shrunk_collapse = float(
        ((comp_reop["shrunk"] == 0.0) | (comp_reop["shrunk"] == 1.0)).mean()
        * 100.0
    )

    sub_rej = repo_week_signals.filter(
        (pl.col("review_events") >= 1) & (pl.col("review_events") <= 5)
    )
    raw_rej = (
        pl.col("review_changes_requested").cast(pl.Float64)
        / pl.col("review_events").cast(pl.Float64)
    )
    shrunk_rej = (
        pl.col("review_changes_requested").cast(pl.Float64) + 3.0 * 0.0409
    ) / (pl.col("review_events").cast(pl.Float64) + 3.0)

    comp_rej = sub_rej.select(raw_rej.alias("raw"), shrunk_rej.alias("shrunk"))
    rej_raw_std = float(comp_rej["raw"].std())
    rej_shrunk_std = float(comp_rej["shrunk"].std())
    rej_raw_collapse = float(
        ((comp_rej["raw"] == 0.0) | (comp_rej["raw"] == 1.0)).mean() * 100.0
    )
    rej_shrunk_collapse = float(
        ((comp_rej["shrunk"] == 0.0) | (comp_rej["shrunk"] == 1.0)).mean()
        * 100.0
    )

    variance_reduction = {
        "issue_reopen_n_1_to_5": {
            "sample_size": comp_reop.height,
            "raw_std": reop_raw_std,
            "shrunk_std": reop_shrunk_std,
            "std_reduction_pct": float(
                (reop_raw_std - reop_shrunk_std) / reop_raw_std * 100.0
            ),
            "raw_boundary_collapse_pct": reop_raw_collapse,
            "shrunk_boundary_collapse_pct": reop_shrunk_collapse,
        },
        "review_rejection_n_1_to_5": {
            "sample_size": comp_rej.height,
            "raw_std": rej_raw_std,
            "shrunk_std": rej_shrunk_std,
            "std_reduction_pct": float(
                (rej_raw_std - rej_shrunk_std) / rej_raw_std * 100.0
            ),
            "raw_boundary_collapse_pct": rej_raw_collapse,
            "shrunk_boundary_collapse_pct": rej_shrunk_collapse,
        },
    }

    # High-level summary
    m3_cov = coverage_recovery.get("shrinkage_m_3.0", {})
    m3_conc = concordance_on_overlap.get("shrinkage_m_3.0", {})
    summary = {
        "original_non_null_pct": orig_pct,
        "original_active_repos": len(orig_repos),
        "shrinkage_m3_non_null_pct": m3_cov.get("non_null_pct"),
        "shrinkage_m3_active_repos": m3_cov.get("active_repos"),
        "shrinkage_m3_recovered_repos": m3_cov.get("recovered_repos_count"),
        "shrinkage_m3_spearman_rho_overlap": m3_conc.get("spearman_rho"),
        "shrinkage_m3_mad_overlap": m3_conc.get("mad"),
        "variance_reduction_reopen_std_pct": variance_reduction[
            "issue_reopen_n_1_to_5"
        ]["std_reduction_pct"],
        "boundary_collapse_reopen_raw_pct": reop_raw_collapse,
        "boundary_collapse_reopen_shrunk_pct": reop_shrunk_collapse,
    }

    return {
        "summary": summary,
        "coverage_recovery": coverage_recovery,
        "concordance_on_overlap": concordance_on_overlap,
        "variance_reduction": variance_reduction,
        "stationarity_and_orthogonality": stationarity_and_orthogonality,
    }

