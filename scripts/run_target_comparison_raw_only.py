"""Compare Native Target vs. Dense Composite Target using Tier-1 raw_only features.

Implements:
1. Stratified 100-repo subsampling (19,400 valid repo-weeks, 100% non-null).
2. Zero-leakage Simple Baselines:
   - Baseline 1: Historical Global Expanding Mean
   - Baseline 2: 2-Week Causal Rolling Mean per Repo
3. Elastic Net (with StandardScaler & L1/L2 grid search)
4. XGBoost (L2, L1, and distribution-adapted losses: Poisson/Tweedie vs Logistic)
   with full Train/Val loss curve tracking, NMSE, Generalization Gap, and
   Relative Loss Reduction over Baselines.
5. Feature Attribution Divergence (Elastic Net coefs & XGBoost Gain Top-15).
"""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software_team_performance.feature_pipeline.contracts import TIER_1_RAW_NATIVE_COLS

DATA_PATH = PROJECT_ROOT / "notebooks/data/processed/feature_pipeline/modeling_dataset_raw_only.parquet"
OUT_JSON = PROJECT_ROOT / "notebooks/data/processed/feature_pipeline/target_comparison_raw_only.json"

TARGETS = {
    "native": "target_pr_merged_next_wk",
    "composite": "target_composite_tps_next_wk_dense",
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_var: float) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    nmse = float(mse / train_var) if train_var > 0 else float("nan")
    r2 = float(r2_score(y_true, y_pred))
    pr = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "nmse": nmse,
        "r2": r2,
        "pearson_r": pr,
        "spearman_rho": sr,
    }


def main() -> None:
    print("Loading modeling_dataset_raw_only.parquet...")
    df_full = pl.read_parquet(DATA_PATH)
    feature_cols = list(TIER_1_RAW_NATIVE_COLS)
    assert len(feature_cols) == 40, f"Expected 40 raw_only features, got {len(feature_cols)}"

    # 1. Stratified 100-repo subsampling by total historical activity (event_type sum)
    repo_act = (
        df_full.group_by("repo_key")
        .agg(pl.col("event_type").sum().alias("total_events"))
        .sort("total_events")
        .with_columns(
            (pl.int_range(0, pl.len()) * 5 // pl.len()).alias("stratum")
        )
    )
    sampled_repos: list[str] = []
    rng = np.random.default_rng(42)
    for s in range(5):
        s_repos = repo_act.filter(pl.col("stratum") == s)["repo_key"].to_list()
        chosen = rng.choice(s_repos, size=20, replace=False).tolist()
        sampled_repos.extend(chosen)

    df_sub = df_full.filter(pl.col("repo_key").is_in(sampled_repos)).sort(
        ["repo_key", "week_start_date"]
    )
    print(f"Sampled 100 repos -> {df_sub.height} total rows.")

    # 2. Compute zero-leakage Simple Baselines on the 100-repo panel
    # Baseline 1: Historical Global Expanding Mean (targets revealed <= t, i.e. origin <= t - 7d)
    # Baseline 2: 2-Week Causal Rolling Mean per Repo (y_{i,t} and y_{i,t-1}, i.e. origin t-7d and t-14d)
    for t_key, t_col in TARGETS.items():
        # Weekly global stats for expanding mean
        wk_stats = (
            df_sub.filter(pl.col(t_col).is_not_null())
            .group_by("week_start_date")
            .agg(
                pl.col(t_col).sum().alias("_wk_sum"),
                pl.col(t_col).count().alias("_wk_cnt"),
            )
            .sort("week_start_date")
            .with_columns(
                pl.col("_wk_sum").cum_sum().shift(1).alias("_cum_sum_prev"),
                pl.col("_wk_cnt").cum_sum().shift(1).alias("_cum_cnt_prev"),
            )
            .with_columns(
                (pl.col("_cum_sum_prev") / pl.col("_cum_cnt_prev")).alias(f"b1_{t_key}")
            )
            .select(["week_start_date", f"b1_{t_key}"])
        )
        df_sub = df_sub.join(wk_stats, on="week_start_date", how="left")

        # 2-week causal rolling mean via explicit calendar date joins
        lag1 = df_sub.select(
            pl.col("repo_key"),
            (pl.col("week_start_date") + timedelta(days=7)).alias("week_start_date"),
            pl.col(t_col).alias("_y_t"),
        )
        lag2 = df_sub.select(
            pl.col("repo_key"),
            (pl.col("week_start_date") + timedelta(days=14)).alias("week_start_date"),
            pl.col(t_col).alias("_y_tm1"),
        )
        df_sub = (
            df_sub.join(lag1, on=["repo_key", "week_start_date"], how="left")
            .join(lag2, on=["repo_key", "week_start_date"], how="left")
            .with_columns(
                pl.mean_horizontal(["_y_t", "_y_tm1"]).alias("_roll2_raw")
            )
            .with_columns(
                pl.coalesce([pl.col("_roll2_raw"), pl.col(f"b1_{t_key}")]).alias(f"b2_{t_key}"),
                pl.col("_roll2_raw").is_null().cast(pl.Int8).alias(f"b2_{t_key}_fallback"),
            )
            .drop(["_y_t", "_y_tm1", "_roll2_raw"])
        )

    # Filter to valid rows (194 weeks * 100 repos = 19,400 rows, plus drop week 1 where b1 is null)
    df_valid = df_sub.filter(
        pl.col(TARGETS["native"]).is_not_null()
        & pl.col(TARGETS["composite"]).is_not_null()
        & pl.col("b1_native").is_not_null()
    ).sort(["week_start_date", "repo_key"])

    weeks = df_valid["week_start_date"].unique().sort().to_list()
    n_weeks = len(weeks)
    n_train_wk = int(n_weeks * 0.70)
    n_val_wk = int(n_weeks * 0.15)

    train_weeks = set(weeks[:n_train_wk])
    val_weeks = set(weeks[n_train_wk : n_train_wk + n_val_wk])
    test_weeks = set(weeks[n_train_wk + n_val_wk :])

    df_train = df_valid.filter(pl.col("week_start_date").is_in(train_weeks))
    df_val = df_valid.filter(pl.col("week_start_date").is_in(val_weeks))
    df_test = df_valid.filter(pl.col("week_start_date").is_in(test_weeks))

    print(
        f"Valid rows: {df_valid.height} | Weeks: {n_weeks} "
        f"(Train={len(train_weeks)}w/{df_train.height}r, "
        f"Val={len(val_weeks)}w/{df_val.height}r, "
        f"Test={len(test_weeks)}w/{df_test.height}r)"
    )

    X_train = df_train.select(feature_cols).to_numpy().astype(np.float64)
    X_val = df_val.select(feature_cols).to_numpy().astype(np.float64)
    X_test = df_test.select(feature_cols).to_numpy().astype(np.float64)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    results: dict = {
        "meta": {
            "n_repos": 100,
            "n_valid_rows": df_valid.height,
            "n_weeks": n_weeks,
            "train_rows": df_train.height,
            "val_rows": df_val.height,
            "test_rows": df_test.height,
        },
        "targets": {},
    }

    importance_vectors: dict[str, dict[str, np.ndarray]] = {"enet": {}, "xgb_l2": {}}

    for t_key, t_col in TARGETS.items():
        print(f"\n==================== {t_key.upper()} ({t_col}) ====================")
        y_train = df_train[t_col].to_numpy().astype(np.float64)
        y_val = df_val[t_col].to_numpy().astype(np.float64)
        y_test = df_test[t_col].to_numpy().astype(np.float64)
        train_var = float(np.var(y_train))

        t_res: dict = {"train_var": train_var, "baselines": {}, "elastic_net": {}, "xgboost": {}}

        # --- Baselines ---
        for b_name, b_prefix in [("b1_global_mean", "b1"), ("b2_rolling_2w", "b2")]:
            b_col = f"{b_prefix}_{t_key}"
            p_tr = df_train[b_col].to_numpy().astype(np.float64)
            p_va = df_val[b_col].to_numpy().astype(np.float64)
            p_te = df_test[b_col].to_numpy().astype(np.float64)
            t_res["baselines"][b_name] = {
                "train": compute_metrics(y_train, p_tr, train_var),
                "val": compute_metrics(y_val, p_va, train_var),
                "test": compute_metrics(y_test, p_te, train_var),
            }
            if b_prefix == "b2":
                fb_rate = float(df_test[f"b2_{t_key}_fallback"].mean())
                t_res["baselines"][b_name]["test_fallback_rate"] = fb_rate

        # --- Elastic Net ---
        best_enet = None
        best_val_mse = float("inf")
        best_params = {}
        for alpha in [0.001, 0.01, 0.1, 1.0, 10.0]:
            for l1_ratio in [0.1, 0.5, 0.9]:
                model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, random_state=42)
                model.fit(X_train_s, y_train)
                val_mse = float(mean_squared_error(y_val, model.predict(X_val_s)))
                if val_mse < best_val_mse:
                    best_val_mse = val_mse
                    best_enet = model
                    best_params = {"alpha": alpha, "l1_ratio": l1_ratio}

        assert best_enet is not None
        en_tr = compute_metrics(y_train, best_enet.predict(X_train_s), train_var)
        en_va = compute_metrics(y_val, best_enet.predict(X_val_s), train_var)
        en_te = compute_metrics(y_test, best_enet.predict(X_test_s), train_var)
        active_feats = int(np.sum(np.abs(best_enet.coef_) > 1e-8))
        importance_vectors["enet"][t_key] = np.abs(best_enet.coef_)

        b1_te_mse = t_res["baselines"]["b1_global_mean"]["test"]["mse"]
        b2_te_mse = t_res["baselines"]["b2_rolling_2w"]["test"]["mse"]

        t_res["elastic_net"] = {
            "best_params": best_params,
            "active_features": active_feats,
            "n_iter": int(best_enet.n_iter_),
            "train": en_tr,
            "val": en_va,
            "test": en_te,
            "test_mse_reduction_vs_b1_pct": float((1.0 - en_te["mse"] / b1_te_mse) * 100.0) if b1_te_mse > 0 else 0.0,
            "test_mse_reduction_vs_b2_pct": float((1.0 - en_te["mse"] / b2_te_mse) * 100.0) if b2_te_mse > 0 else 0.0,
            "top15_features": [
                {"feature": feature_cols[i], "abs_coef": float(np.abs(best_enet.coef_[i]))}
                for i in np.argsort(-np.abs(best_enet.coef_))[:15]
            ],
        }

        # --- XGBoost ---
        objectives = [
            ("l2", "reg:squarederror", "rmse", {}),
            ("l1", "reg:absoluteerror", "mae", {}),
        ]
        if t_key == "native":
            objectives.extend([
                ("poisson", "count:poisson", "poisson-nloglik", {}),
                ("tweedie", "reg:tweedie", "tweedie-nloglik@1.5", {"tweedie_variance_power": 1.5}),
            ])
        else:
            objectives.append(("logistic", "reg:logistic", "rmse", {}))

        for obj_name, obj_str, eval_metric, extra_kw in objectives:
            xgb_model = xgb.XGBRegressor(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                objective=obj_str,
                eval_metric=eval_metric,
                early_stopping_rounds=30,
                random_state=42,
                n_jobs=-1,
                **extra_kw,
            )
            xgb_model.fit(
                X_train,
                y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                verbose=False,
            )
            evals = xgb_model.evals_result()
            tr_curve = evals["validation_0"][eval_metric]
            va_curve = evals["validation_1"][eval_metric]
            best_iter = int(xgb_model.best_iteration)

            tr_m = compute_metrics(y_train, xgb_model.predict(X_train), train_var)
            va_m = compute_metrics(y_val, xgb_model.predict(X_val), train_var)
            te_m = compute_metrics(y_test, xgb_model.predict(X_test), train_var)

            gen_gap_nmse = float((va_m["nmse"] - tr_m["nmse"]) / max(tr_m["nmse"], 1e-12))

            # Sampled loss curve checkpoints
            checkpoints = {}
            for step in [1, 10, 25, 50, 100, best_iter + 1]:
                idx = min(step - 1, len(tr_curve) - 1)
                checkpoints[str(step)] = {
                    "train_loss": float(tr_curve[idx]),
                    "val_loss": float(va_curve[idx]),
                }

            obj_dict = {
                "objective": obj_str,
                "eval_metric": eval_metric,
                "best_iteration": best_iter + 1,
                "gen_gap_nmse": gen_gap_nmse,
                "loss_checkpoints": checkpoints,
                "loss_curve_full": {
                    "train": [float(v) for v in tr_curve],
                    "val": [float(v) for v in va_curve],
                },
                "train": tr_m,
                "val": va_m,
                "test": te_m,
                "test_mse_reduction_vs_b1_pct": float((1.0 - te_m["mse"] / b1_te_mse) * 100.0) if b1_te_mse > 0 else 0.0,
                "test_mse_reduction_vs_b2_pct": float((1.0 - te_m["mse"] / b2_te_mse) * 100.0) if b2_te_mse > 0 else 0.0,
            }

            if obj_name == "l2":
                gains = xgb_model.feature_importances_
                importance_vectors["xgb_l2"][t_key] = gains
                obj_dict["top15_features"] = [
                    {"feature": feature_cols[i], "gain": float(gains[i])}
                    for i in np.argsort(-gains)[:15]
                ]

            t_res["xgboost"][obj_name] = obj_dict

        results["targets"][t_key] = t_res

    # Feature Attribution Divergence between Native and Composite
    divergence = {}
    for m_name, vecs in importance_vectors.items():
        v1 = vecs["native"]
        v2 = vecs["composite"]
        rho = float(spearmanr(v1, v2)[0])
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
        divergence[m_name] = {"spearman_rho": rho, "cosine_similarity": cos}
    results["feature_attribution_divergence"] = divergence

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {OUT_JSON}")

    # Print concise summary
    print("\n================ SUMMARY (TEST SET) ================")
    for t_key in ["native", "composite"]:
        tr = results["targets"][t_key]
        print(f"\n--- {t_key.upper()} ---")
        for b_name, b_val in tr["baselines"].items():
            m = b_val["test"]
            print(f"  {b_name:18s}: NMSE={m['nmse']:.4f}, R2={m['r2']:.4f}, rho={m['spearman_rho']:.4f}, RMSE={m['rmse']:.4f}")
        en = tr["elastic_net"]["test"]
        print(
            f"  {'ElasticNet':18s}: NMSE={en['nmse']:.4f}, R2={en['r2']:.4f}, rho={en['spearman_rho']:.4f}, "
            f"RMSE={en['rmse']:.4f} | active={tr['elastic_net']['active_features']}/40 "
            f"| vs B2={tr['elastic_net']['test_mse_reduction_vs_b2_pct']:+.2f}%"
        )
        for obj_name, x_val in tr["xgboost"].items():
            xm = x_val["test"]
            print(
                f"  {'XGB_' + obj_name:18s}: NMSE={xm['nmse']:.4f}, R2={xm['r2']:.4f}, rho={xm['spearman_rho']:.4f}, "
                f"RMSE={xm['rmse']:.4f} | T*={x_val['best_iteration']} | gap={x_val['gen_gap_nmse']:.2%} "
                f"| vs B2={x_val['test_mse_reduction_vs_b2_pct']:+.2f}%"
            )
    print("\nFeature Attribution Divergence (Native vs Composite):", divergence)


if __name__ == "__main__":
    main()
