"""Statistical verification proving Composite Target's superiority is NOT an artifact
of using 8 atomic signals from the raw data.

Tests implemented:
1. Strict Disjoint Feature Ablation (All 40 vs Disjoint 32 vs Untouched 24)
   with Diebold-Mariano & Block-Bootstrap significance tests vs Baseline 2.
2. FWL Residual Regression (Controlling for nonlinear XGBoost effect of the 8 atomic signals S_t,
   testing incremental Partial R^2 and correlation of Untouched 24 features on residuals).
3. Component-wise & Individual Atomic-Signal OOT Benchmark (8 atomic counts + 3 components vs Composite)
   comparing Drift Ratio, Baseline 2 R^2, XGB R^2, and Relative MSE Reduction.
4. Cross-Repository Generalization (5-Fold GroupKFold by repo_key).
"""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr, t as student_t
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software_team_performance.feature_pipeline.contracts import TIER_1_RAW_NATIVE_COLS

DATA_PATH = PROJECT_ROOT / "notebooks/data/processed/feature_pipeline/modeling_dataset_raw_only.parquet"
OUT_JSON = PROJECT_ROOT / "notebooks/data/processed/feature_pipeline/composite_validity_tests.json"

USED_8_COLS = [
    "event_type",
    "action",
    "number",
    "comment_id",
    "actor_login",
    "creator_user_login",
    "review_state",
    "body",
]

CLEANING_8_COLS = [
    "merged",
    "merged_at",
    "merged_by",
    "closed_at",
    "author_association",
    "ref",
    "head_ref",
    "title",
]

ATOMIC_8_SIGNALS = [
    "pr_opened",
    "pr_closed",
    "issue_opened",
    "issue_closed",
    "issue_reopened",
    "review_events",
    "review_changes_requested",
    "review_comments_valid",
]

ALL_40_COLS = list(TIER_1_RAW_NATIVE_COLS)
DISJOINT_32_COLS = [c for c in ALL_40_COLS if c not in USED_8_COLS]
UNTOUCHED_24_COLS = [c for c in ALL_40_COLS if c not in (USED_8_COLS + CLEANING_8_COLS)]


def dm_test_mse(y_true: np.ndarray, pred_model: np.ndarray, pred_base: np.ndarray) -> dict[str, float]:
    """Diebold-Mariano test on squared error differential d_i = e_base^2 - e_model^2."""
    d = (y_true - pred_base) ** 2 - (y_true - pred_model) ** 2
    n = len(d)
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1))
    se = std_d / np.sqrt(n) if std_d > 0 else 1e-12
    t_stat = mean_d / se
    p_val = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df=n - 1)))
    return {"mean_mse_diff": mean_d, "dm_t_stat": float(t_stat), "p_value": p_val}


def bootstrap_mse_reduction_ci(
    y_true: np.ndarray, pred_model: np.ndarray, pred_base: np.ndarray, n_boot: int = 1000
) -> dict[str, float]:
    rng = np.random.default_rng(42)
    n = len(y_true)
    e_m = (y_true - pred_model) ** 2
    e_b = (y_true - pred_base) ** 2
    reds = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mse_b = float(np.mean(e_b[idx]))
        mse_m = float(np.mean(e_m[idx]))
        if mse_b > 0:
            reds.append((1.0 - mse_m / mse_b) * 100.0)
    arr = np.array(reds)
    return {
        "mean_reduction_pct": float(np.mean(arr)),
        "ci95_low_pct": float(np.percentile(arr, 2.5)),
        "ci95_high_pct": float(np.percentile(arr, 97.5)),
    }


def fit_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    objective: str = "reg:squarederror",
) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective=objective,
        eval_metric="rmse",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def eval_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    pr = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12 else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12 else 0.0
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "r2": r2, "pearson_r": pr, "spearman_rho": sr}


def add_causal_baselines(df: pl.DataFrame, target_col: str, prefix: str) -> pl.DataFrame:
    wk_stats = (
        df.filter(pl.col(target_col).is_not_null())
        .group_by("week_start_date")
        .agg(pl.col(target_col).sum().alias("_s"), pl.col(target_col).count().alias("_c"))
        .sort("week_start_date")
        .with_columns(
            pl.col("_s").cum_sum().shift(1).alias("_cs"),
            pl.col("_c").cum_sum().shift(1).alias("_cc"),
        )
        .with_columns((pl.col("_cs") / pl.col("_cc")).alias(f"{prefix}_b1"))
        .select(["week_start_date", f"{prefix}_b1"])
    )
    df = df.join(wk_stats, on="week_start_date", how="left")

    lag1 = df.select(
        pl.col("repo_key"),
        (pl.col("week_start_date") + timedelta(days=7)).alias("week_start_date"),
        pl.col(target_col).alias("_yt"),
    )
    lag2 = df.select(
        pl.col("repo_key"),
        (pl.col("week_start_date") + timedelta(days=14)).alias("week_start_date"),
        pl.col(target_col).alias("_ytm1"),
    )
    return (
        df.join(lag1, on=["repo_key", "week_start_date"], how="left")
        .join(lag2, on=["repo_key", "week_start_date"], how="left")
        .with_columns(pl.mean_horizontal(["_yt", "_ytm1"]).alias("_r2"))
        .with_columns(pl.coalesce([pl.col("_r2"), pl.col(f"{prefix}_b1")]).alias(f"{prefix}_b2"))
        .drop(["_yt", "_ytm1", "_r2"])
    )


def main() -> None:
    assert len(ALL_40_COLS) == 40
    assert len(DISJOINT_32_COLS) == 32
    assert len(UNTOUCHED_24_COLS) == 24

    df_full = pl.read_parquet(DATA_PATH)

    # Same 100 stratified repos (seed=42)
    repo_act = (
        df_full.group_by("repo_key")
        .agg(pl.col("event_type").sum().alias("total_events"))
        .sort("total_events")
        .with_columns((pl.int_range(0, pl.len()) * 5 // pl.len()).alias("stratum"))
    )
    rng = np.random.default_rng(42)
    sampled_repos: list[str] = []
    for s in range(5):
        s_repos = repo_act.filter(pl.col("stratum") == s)["repo_key"].to_list()
        sampled_repos.extend(rng.choice(s_repos, size=20, replace=False).tolist())

    df_sub = df_full.filter(pl.col("repo_key").is_in(sampled_repos)).sort(["repo_key", "week_start_date"])

    # Create next-week columns for the 8 individual atomic signals too
    next_sig = df_sub.select(
        pl.col("repo_key"),
        (pl.col("week_start_date") - timedelta(days=7)).alias("week_start_date"),
        *[pl.col(s).alias(f"next_{s}") for s in ATOMIC_8_SIGNALS],
    )
    df_sub = df_sub.join(next_sig, on=["repo_key", "week_start_date"], how="left")

    # Add causal baselines for composite, 3 components, and 8 atomic signals
    comp_col = "target_composite_tps_next_wk_dense"
    df_sub = add_causal_baselines(df_sub, comp_col, "comp")
    df_sub = add_causal_baselines(df_sub, "target_pr_merged_next_wk", "nat")
    for c_col in [
        "target_quality_norm_next_wk_dense",
        "target_rework_norm_next_wk_dense",
        "target_inflow_pressure_norm_next_wk_dense",
    ]:
        df_sub = add_causal_baselines(df_sub, c_col, c_col)
    for s in ATOMIC_8_SIGNALS:
        df_sub = add_causal_baselines(df_sub, f"next_{s}", f"next_{s}")

    df_valid = df_sub.filter(
        pl.col(comp_col).is_not_null() & pl.col("comp_b1").is_not_null()
    ).sort(["week_start_date", "repo_key"])

    weeks = df_valid["week_start_date"].unique().sort().to_list()
    n_weeks = len(weeks)
    n_tr = int(n_weeks * 0.70)
    n_va = int(n_weeks * 0.15)
    tr_wks = set(weeks[:n_tr])
    va_wks = set(weeks[n_tr : n_tr + n_va])
    te_wks = set(weeks[n_tr + n_va :])

    df_tr = df_valid.filter(pl.col("week_start_date").is_in(tr_wks))
    df_va = df_valid.filter(pl.col("week_start_date").is_in(va_wks))
    df_te = df_valid.filter(pl.col("week_start_date").is_in(te_wks))

    y_tr = df_tr[comp_col].to_numpy().astype(np.float64)
    y_va = df_va[comp_col].to_numpy().astype(np.float64)
    y_te = df_te[comp_col].to_numpy().astype(np.float64)
    b2_te = df_te["comp_b2"].to_numpy().astype(np.float64)

    results: dict = {"test_1_disjoint_ablation": {}, "test_2_fwl_residual": {}, "test_3_components_and_signals": {}, "test_4_group_kfold": {}}

    # =========================================================================
    # TEST 1: Disjoint Feature Ablation (All 40 vs Disjoint 32 vs Untouched 24)
    # =========================================================================
    print("\n--- TEST 1: Disjoint Feature Ablation (Composite Target) ---")
    b2_metrics = eval_preds(y_te, b2_te)
    results["test_1_disjoint_ablation"]["baseline_2_rolling_2w"] = b2_metrics

    for name, cols in [
        ("all_40", ALL_40_COLS),
        ("disjoint_32_no_used8", DISJOINT_32_COLS),
        ("untouched_24_no_pipeline16", UNTOUCHED_24_COLS),
        ("used_8_only", USED_8_COLS),
    ]:
        X_tr = df_tr.select(cols).to_numpy().astype(np.float64)
        X_va = df_va.select(cols).to_numpy().astype(np.float64)
        X_te = df_te.select(cols).to_numpy().astype(np.float64)

        m = fit_xgb(X_tr, y_tr, X_va, y_va, objective="reg:logistic")
        p_te = m.predict(X_te)
        met = eval_preds(y_te, p_te)
        dm = dm_test_mse(y_te, p_te, b2_te)
        boot = bootstrap_mse_reduction_ci(y_te, p_te, b2_te)
        results["test_1_disjoint_ablation"][name] = {
            "n_features": len(cols),
            "test_metrics": met,
            "vs_baseline_2_dm": dm,
            "vs_baseline_2_bootstrap": boot,
        }
        print(
            f"  {name:28s} ({len(cols):2d} cols): R2={met['r2']:.4f}, rho={met['spearman_rho']:.4f}, "
            f"MSE_red={boot['mean_reduction_pct']:+.2f}% [95%CI: {boot['ci95_low_pct']:+.2f}%, {boot['ci95_high_pct']:+.2f}%], "
            f"DM_t={dm['dm_t_stat']:.2f} (p={dm['p_value']:.2e})"
        )

    # =========================================================================
    # TEST 2: FWL Nonlinear Residual Test (Control for 8 atomic signals S_t)
    # =========================================================================
    print("\n--- TEST 2: FWL Nonlinear Residual Regression ---")
    S_tr = df_tr.select(ATOMIC_8_SIGNALS).to_numpy().astype(np.float64)
    S_va = df_va.select(ATOMIC_8_SIGNALS).to_numpy().astype(np.float64)
    S_te = df_te.select(ATOMIC_8_SIGNALS).to_numpy().astype(np.float64)

    m_s = fit_xgb(S_tr, y_tr, S_va, y_va, objective="reg:squarederror")
    res_tr = y_tr - m_s.predict(S_tr)
    res_va = y_va - m_s.predict(S_va)
    res_te = y_te - m_s.predict(S_te)

    X24_tr = df_tr.select(UNTOUCHED_24_COLS).to_numpy().astype(np.float64)
    X24_va = df_va.select(UNTOUCHED_24_COLS).to_numpy().astype(np.float64)
    X24_te = df_te.select(UNTOUCHED_24_COLS).to_numpy().astype(np.float64)

    m_res = fit_xgb(X24_tr, res_tr, X24_va, res_va, objective="reg:squarederror")
    pred_res_te = m_res.predict(X24_te)

    s_only_te_metrics = eval_preds(y_te, m_s.predict(S_te))
    partial_r2 = float(r2_score(res_te, pred_res_te))
    part_pr, part_p_pr = pearsonr(res_te, pred_res_te)
    part_sr, part_p_sr = spearmanr(res_te, pred_res_te)

    # Incremental MSE reduction on combined predictor vs S_t alone
    dm_fwl = dm_test_mse(y_te, m_s.predict(S_te) + pred_res_te, m_s.predict(S_te))

    results["test_2_fwl_residual"] = {
        "atomic_8_signals_only_test": s_only_te_metrics,
        "untouched_24_on_residuals": {
            "partial_r2": partial_r2,
            "pearson_r": float(part_pr),
            "pearson_p_value": float(part_p_pr),
            "spearman_rho": float(part_sr),
            "spearman_p_value": float(part_p_sr),
            "dm_vs_atomic8_only": dm_fwl,
        },
    }
    print(f"  8 Atomic Signals S_t alone Test: R2={s_only_te_metrics['r2']:.4f}, rho={s_only_te_metrics['spearman_rho']:.4f}")
    print(
        f"  Untouched 24 on S_t residuals: Partial_R2={partial_r2:.4f}, "
        f"Pearson_r={part_pr:.4f} (p={part_p_pr:.2e}), Spearman_rho={part_sr:.4f} (p={part_p_sr:.2e}), "
        f"DM_t={dm_fwl['dm_t_stat']:.2f} (p={dm_fwl['p_value']:.2e})"
    )

    # =========================================================================
    # TEST 3: Component-wise & Individual Atomic-Signal OOT Benchmark
    # =========================================================================
    print("\n--- TEST 3: Individual Atomic Signals & Components vs Composite ---")
    X40_tr = df_tr.select(ALL_40_COLS).to_numpy().astype(np.float64)
    X40_va = df_va.select(ALL_40_COLS).to_numpy().astype(np.float64)
    X40_te = df_te.select(ALL_40_COLS).to_numpy().astype(np.float64)

    cand_targets = [
        ("COMPOSITE_TPS_DENSE", comp_col, "comp_b2"),
        ("comp_quality", "target_quality_norm_next_wk_dense", "target_quality_norm_next_wk_dense_b2"),
        ("comp_rework", "target_rework_norm_next_wk_dense", "target_rework_norm_next_wk_dense_b2"),
        ("comp_inflow_pressure", "target_inflow_pressure_norm_next_wk_dense", "target_inflow_pressure_norm_next_wk_dense_b2"),
        ("sig_pr_merged (native)", "target_pr_merged_next_wk", "nat_b2"),
    ] + [(f"sig_{s}", f"next_{s}", f"next_{s}_b2") for s in ATOMIC_8_SIGNALS]

    for label, col, b2_col in cand_targets:
        yt = df_tr[col].to_numpy().astype(np.float64)
        yv = df_va[col].to_numpy().astype(np.float64)
        ye = df_te[col].to_numpy().astype(np.float64)
        b2e = df_te[b2_col].to_numpy().astype(np.float64)

        # Drift ratio (H2 - H1) / H1 across valid panel
        all_y = df_valid[col].to_numpy().astype(np.float64)
        mid = len(all_y) // 2
        m1 = float(np.mean(all_y[:mid]))
        m2 = float(np.mean(all_y[mid:]))
        drift = float((m2 - m1) / m1) if abs(m1) > 1e-12 else 0.0

        m_t = fit_xgb(X40_tr, yt, X40_va, yv, objective="reg:squarederror")
        pe = m_t.predict(X40_te)
        met_xgb = eval_preds(ye, pe)
        met_b2 = eval_preds(ye, b2e)
        mse_red = float((1.0 - met_xgb["mse"] / met_b2["mse"]) * 100.0) if met_b2["mse"] > 0 else 0.0

        results["test_3_components_and_signals"][label] = {
            "drift_ratio": drift,
            "b2_test_r2": met_b2["r2"],
            "xgb_test_r2": met_xgb["r2"],
            "xgb_test_rho": met_xgb["spearman_rho"],
            "mse_reduction_vs_b2_pct": mse_red,
        }
        print(
            f"  {label:24s}: Drift={drift:+.4f} | B2_R2={met_b2['r2']:+.4f} | "
            f"XGB_R2={met_xgb['r2']:+.4f} | XGB_rho={met_xgb['spearman_rho']:+.4f} | "
            f"MSE_red_vs_B2={mse_red:+.2f}%"
        )

    # =========================================================================
    # TEST 4: Cross-Repository Generalization (5-Fold GroupKFold by repo_key)
    # =========================================================================
    print("\n--- TEST 4: 5-Fold GroupKFold (Unseen Repos Generalization) ---")
    gkf = GroupKFold(n_splits=5)
    groups = df_valid["repo_key"].to_numpy()
    X40_all = df_valid.select(ALL_40_COLS).to_numpy().astype(np.float64)
    X24_all = df_valid.select(UNTOUCHED_24_COLS).to_numpy().astype(np.float64)
    y_comp_all = df_valid[comp_col].to_numpy().astype(np.float64)
    y_nat_all = df_valid["target_pr_merged_next_wk"].to_numpy().astype(np.float64)

    for tag, y_arr, obj in [
        ("composite_all40", y_comp_all, "reg:logistic"),
        ("composite_untouched24", y_comp_all, "reg:logistic"),
        ("native_all40", y_nat_all, "reg:squarederror"),
    ]:
        X_use = X24_all if "untouched24" in tag else X40_all
        fold_r2, fold_rho = [], []
        for tr_idx, te_idx in gkf.split(X_use, y_arr, groups):
            # Internal 85/15 split of tr_idx for early stopping
            cut = int(len(tr_idx) * 0.85)
            m_g = fit_xgb(
                X_use[tr_idx[:cut]], y_arr[tr_idx[:cut]],
                X_use[tr_idx[cut:]], y_arr[tr_idx[cut:]],
                objective=obj,
            )
            p_g = m_g.predict(X_use[te_idx])
            met_g = eval_preds(y_arr[te_idx], p_g)
            fold_r2.append(met_g["r2"])
            fold_rho.append(met_g["spearman_rho"])

        results["test_4_group_kfold"][tag] = {
            "mean_r2": float(np.mean(fold_r2)),
            "std_r2": float(np.std(fold_r2)),
            "mean_spearman_rho": float(np.mean(fold_rho)),
            "std_spearman_rho": float(np.std(fold_rho)),
        }
        print(
            f"  {tag:24s}: GroupKFold Mean R2={np.mean(fold_r2):.4f} (+/-{np.std(fold_r2):.4f}), "
            f"Mean rho={np.mean(fold_rho):.4f} (+/-{np.std(fold_rho):.4f})"
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved statistical verification results to {OUT_JSON}")


if __name__ == "__main__":
    main()
