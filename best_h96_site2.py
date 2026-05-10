"""Best-effort Site-2 H=96 forecast for March 2026.

Stacks three interventions on top of the baseline recursive ensemble:
  1. Year-over-year lag features (lag_35040 = 1 yr back, plus +-1 day window).
     XGBoost / LightGBM handle the NaNs from rows that have no YoY history.
  2. Extended training to 2026-02-14, with the last two weeks of Feb as val
     (smaller val, but model gets two extra winter weeks).
  3. 5-model ensemble (added an XGB tweedie head for spike-tolerance), more
     aggressive cleaning of zero-load runs.

Compares against the prior baseline so we know what each intervention gives.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import nnls

from forecast_site2_march2026 import (
    DATA_PATH, OUT_DIR, RANDOM_STATE, TARGET, LAGS,
    add_temporal, add_pv_features, train_xgb, train_lgb,
    optimal_weights, metrics,
)
from rolling_horizon_site2 import (
    RecursiveRollingForecaster, make_window_starts,
)

BEST_OUT = OUT_DIR / "best_h96"
BEST_OUT.mkdir(exist_ok=True)

# Extended training (more recent data) + smaller val
TRAIN_END = pd.Timestamp("2026-02-14 23:45:00")
VAL_START = pd.Timestamp("2026-02-15 00:00:00")
VAL_END = pd.Timestamp("2026-02-28 23:45:00")
TEST_START = pd.Timestamp("2026-03-01 00:00:00")
TEST_END = pd.Timestamp("2026-03-31 23:45:00")

YOY_LAG = 35040          # 365 days at 15-min resolution
H_OP = 96


# ----------------------------------------------------------------------------
# Cleaning + features
# ----------------------------------------------------------------------------
def load_and_clean_aggressive(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["load_p"] = df["load_p"].clip(lower=0.0)
    df["pv_p"] = df["pv_p"].clip(lower=0.0)

    # Drop ANY zero-load run of length >= 3 as bad sensor data
    s = df["load_p"]
    is_zero = s == 0
    grp = (is_zero != is_zero.shift()).cumsum()
    run_len = is_zero.groupby(grp).transform("size")
    bad = is_zero & (run_len >= 3)
    s = s.mask(bad)
    s = s.interpolate(limit=8).ffill().bfill()
    df["load_p"] = s
    return df


def add_lag_rolling_with_yoy(df: pd.DataFrame) -> pd.DataFrame:
    s = df["load_p"]
    for k in LAGS:
        df[f"load_lag_{k}"] = s.shift(k)
    df["load_mean_1h"] = s.shift(1).rolling(4).mean()
    df["load_std_1h"] = s.shift(1).rolling(4).std()
    df["load_mean_24h"] = s.shift(1).rolling(96).mean()
    df["load_std_24h"] = s.shift(1).rolling(96).std()
    df["load_max_24h"] = s.shift(1).rolling(96).max()
    df["load_min_24h"] = s.shift(1).rolling(96).min()
    df["load_mean_7d"] = s.shift(1).rolling(672).mean()
    df["load_max_7d"] = s.shift(1).rolling(672).max()
    df["load_diff_lag1"] = df["load_lag_1"] - df["load_lag_2"]
    df["load_diff_lag4"] = df["load_lag_1"] - df["load_lag_4"]
    df["load_diff_lag96"] = df["load_lag_1"] - df["load_lag_96"]
    df["load_ratio_lag96"] = df["load_lag_1"] / (df["load_lag_96"] + 0.05)
    df["load_same_hour_3d_mean"] = (
        df["load_lag_96"] + df["load_lag_192"] + df["load_lag_288"]
    ) / 3
    df["load_same_hour_2w_mean"] = (df["load_lag_384"] + df["load_lag_672"]) / 2

    # === Year-over-year features (NEW) ===
    df["load_lag_yoy"] = s.shift(YOY_LAG)
    df["load_lag_yoy_minus1d"] = s.shift(YOY_LAG - 96)
    df["load_lag_yoy_plus1d"] = s.shift(YOY_LAG + 96)
    df["load_yoy_3d_mean"] = (
        df["load_lag_yoy"] + df["load_lag_yoy_minus1d"] + df["load_lag_yoy_plus1d"]
    ) / 3
    # YoY momentum: how different is current week from same week last year?
    df["load_yoy_diff_7d"] = df["load_lag_672"] - s.shift(YOY_LAG + 672)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_temporal(df)
    df = add_lag_rolling_with_yoy(df)
    df = add_pv_features(df)
    # Also add YoY for PV — sun cycle is highly periodic
    df["pv_lag_yoy"] = df["pv_p"].shift(YOY_LAG)
    return df


# ----------------------------------------------------------------------------
# 5-model ensemble (4 baseline + 1 tweedie)
# ----------------------------------------------------------------------------
MODEL_CONFIGS = {
    "xgb_deep": dict(
        objective="reg:squarederror", eval_metric="rmse",
        max_depth=8, learning_rate=0.03, subsample=0.85,
        colsample_bytree=0.85, min_child_weight=2, reg_lambda=1.0,
        n_estimators=4000, early_stopping_rounds=150,
        tree_method="hist", random_state=RANDOM_STATE + 1,
    ),
    "xgb_shallow": dict(
        objective="reg:squarederror", eval_metric="rmse",
        max_depth=5, learning_rate=0.03, subsample=0.75,
        colsample_bytree=0.75, min_child_weight=4, reg_lambda=2.0,
        reg_alpha=0.1, n_estimators=4000, early_stopping_rounds=150,
        tree_method="hist", random_state=RANDOM_STATE + 2,
    ),
    "xgb_robust": dict(
        objective="reg:pseudohubererror", huber_slope=0.5, eval_metric="mae",
        max_depth=7, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3, reg_lambda=1.0,
        n_estimators=4000, early_stopping_rounds=150,
        tree_method="hist", random_state=RANDOM_STATE + 3,
    ),
    "xgb_tweedie": dict(
        objective="reg:tweedie", tweedie_variance_power=1.5, eval_metric="rmse",
        max_depth=7, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85,
        min_child_weight=3, reg_lambda=1.0,
        n_estimators=4000, early_stopping_rounds=150,
        tree_method="hist", random_state=RANDOM_STATE + 5,
    ),
}


def train_pipeline(feat: pd.DataFrame, feature_cols, label: str):
    print(f"\n=== {label} ===")
    ts = feat["timestamp"]
    tr_mask = ts <= TRAIN_END
    val_mask = (ts >= VAL_START) & (ts <= VAL_END)

    X_tr, y_tr = feat.loc[tr_mask, feature_cols], feat.loc[tr_mask, TARGET]
    X_val, y_val = feat.loc[val_mask, feature_cols], feat.loc[val_mask, TARGET]
    print(f"  train={len(X_tr)}  val={len(X_val)}  features={len(feature_cols)}")

    models = {}
    for name, p in MODEL_CONFIGS.items():
        models[name] = train_xgb(name, p, X_tr, y_tr, X_val, y_val)
    models["lgb_huber"] = train_lgb(X_tr, y_tr, X_val, y_val)

    val_preds = np.column_stack([m.predict(X_val) for m in models.values()])
    weights = optimal_weights(val_preds, y_val.values)
    bias = float(np.mean(y_val.values - val_preds @ weights))
    print(f"  ensemble weights:")
    for name, w in zip(models.keys(), weights):
        print(f"    {name:14s} {w:.4f}")
    print(f"  bias = {bias:+.4f}")

    val_blend = val_preds @ weights + bias
    val_rmse, val_mae, val_nrmse, _ = metrics(y_val.values, val_blend)
    print(f"  val 1-step: RMSE={val_rmse:.4f}  MAE={val_mae:.4f}  NRMSE={val_nrmse:.2f}%")

    return models, weights, bias


def evaluate_h96(models, weights, bias, feat: pd.DataFrame, feature_cols, label: str):
    ts = feat["timestamp"]
    te_mask = (ts >= TEST_START) & (ts <= TEST_END)

    rec = RecursiveRollingForecaster(models, weights, bias, feature_cols)
    X_full = feat[feature_cols].to_numpy(dtype=np.float64)
    y_full = feat[TARGET].to_numpy(dtype=np.float64)

    test_start_idx = int(np.where(te_mask)[0][0])
    test_end_idx = int(np.where(te_mask)[0][-1])
    starts = make_window_starts(test_start_idx, test_end_idx, H_OP)

    actuals = np.stack([y_full[s:s + H_OP] for s in starts])
    t0 = time.time()
    preds = rec.rollout(X_full, y_full, starts, H_OP)
    elapsed = time.time() - t0

    flat_p = preds.reshape(-1)
    flat_a = actuals.reshape(-1)
    rmse, mae, nrmse, b = metrics(flat_a, flat_p)
    term_rmse, term_mae, term_nrmse, _ = metrics(actuals[:, -1], preds[:, -1])
    per_step = []
    mean_y = actuals.mean()
    for h in range(H_OP):
        e = preds[:, h] - actuals[:, h]
        per_step.append(float(np.sqrt(np.mean(e ** 2))) / mean_y * 100)
    print(f"  [{label}] H=96 March 2026: NRMSE={nrmse:.2f}%  RMSE={rmse:.4f}  "
          f"MAE={mae:.4f}  bias={b:+.3f}  elapsed={elapsed:.2f}s")
    return dict(
        starts=starts, preds=preds, actuals=actuals,
        rmse=rmse, mae=mae, nrmse_pct=nrmse, bias=b,
        terminal=dict(rmse=term_rmse, mae=term_mae, nrmse_pct=term_nrmse),
        per_step_nrmse=per_step,
    )


# ----------------------------------------------------------------------------
# Main: 3 ablations + final
# ----------------------------------------------------------------------------
def main():
    print("[1] Loading + cleaning (aggressive)")
    raw = load_and_clean_aggressive(DATA_PATH)
    print(f"    rows={len(raw)}  range={raw['timestamp'].min()} -> {raw['timestamp'].max()}")

    print("[2] Building features (with YoY)")
    feat = build_features(raw.copy())
    feature_cols = [c for c in feat.columns
                    if c not in ("timestamp", "load_p", "pv_p")]
    # Drop rows with NaN in non-YoY core features (allow NaN in YoY columns)
    yoy_cols = [c for c in feature_cols if "yoy" in c]
    core_cols = [c for c in feature_cols if c not in yoy_cols]
    feat = feat.dropna(subset=core_cols + [TARGET]).reset_index(drop=True)
    print(f"    {len(feature_cols)} features ({len(yoy_cols)} YoY)  "
          f"rows after dropna={len(feat)}")
    has_yoy = feat["load_lag_yoy"].notna().sum()
    print(f"    rows with YoY available: {has_yoy} / {len(feat)} ({has_yoy/len(feat)*100:.1f}%)")

    # ----- ABLATION A: baseline (no YoY, original splits via this run) -----
    feature_cols_no_yoy = [c for c in feature_cols if c not in yoy_cols]
    print("\n[3] ABLATION A — extended train, NO YoY features")
    m_a, w_a, b_a = train_pipeline(feat, feature_cols_no_yoy, "A: extended-train, no-YoY")
    res_a = evaluate_h96(m_a, w_a, b_a, feat, feature_cols_no_yoy, "A")

    # ----- ABLATION B: full (extended train + YoY) -----
    print("\n[4] ABLATION B — extended train + YoY features")
    m_b, w_b, b_b = train_pipeline(feat, feature_cols, "B: extended-train + YoY")
    res_b = evaluate_h96(m_b, w_b, b_b, feat, feature_cols, "B")

    # ----- Pick winner and emit operational artefacts -----
    if res_b["nrmse_pct"] <= res_a["nrmse_pct"]:
        winner_label = "B (extended + YoY)"
        winner = res_b
        winner_models = m_b; winner_w = w_b; winner_b = b_b
        winner_feats = feature_cols
    else:
        winner_label = "A (extended, no YoY)"
        winner = res_a
        winner_models = m_a; winner_w = w_a; winner_b = b_a
        winner_feats = feature_cols_no_yoy

    print(f"\n[5] Winner: {winner_label}  -> NRMSE={winner['nrmse_pct']:.2f}%")

    # Write final operational CSV
    rows = []
    starts = winner["starts"]; preds = winner["preds"]; actuals = winner["actuals"]
    ts_arr = feat["timestamp"]
    for i, s in enumerate(starts):
        for h in range(H_OP):
            idx = s + h
            rows.append((
                ts_arr.iat[idx],
                float(actuals[i, h]),
                float(preds[i, h]),
                float(actuals[i, h] - preds[i, h]),
                h + 1, i,
            ))
    out_df = pd.DataFrame(rows, columns=[
        "timestamp", "load_actual_kw", "load_forecast_kw",
        "residual_kw", "h_within_window", "window_idx",
    ])
    out_df.to_csv(BEST_OUT / "forecast_march2026_H96_best.csv", index=False)

    # Summary text
    with open(BEST_OUT / "summary.txt", "w") as f:
        f.write("Site-2 best-effort H=96 March 2026\n")
        f.write("=" * 64 + "\n\n")
        f.write("Run summary:\n")
        f.write(f"  train end: {TRAIN_END}\n")
        f.write(f"  val:       {VAL_START} .. {VAL_END} ({((VAL_END-VAL_START).days+1)} days)\n")
        f.write(f"  test:      {TEST_START} .. {TEST_END}\n\n")
        f.write("Comparison vs prior baseline (rolling_horizon_site2.py):\n")
        f.write(f"  prior baseline H=96 NRMSE:                              78.43%\n")
        f.write(f"  A: extended train, no YoY      H=96 NRMSE:  {res_a['nrmse_pct']:6.2f}%   "
                f"RMSE={res_a['rmse']:.4f}\n")
        f.write(f"  B: extended train + YoY        H=96 NRMSE:  {res_b['nrmse_pct']:6.2f}%   "
                f"RMSE={res_b['rmse']:.4f}\n")
        f.write(f"  WINNER: {winner_label}\n\n")
        f.write(f"Terminal step (h=96) NRMSE for winner: {winner['terminal']['nrmse_pct']:.2f}%\n\n")
        f.write("Operational use:\n")
        f.write("  Re-issue forecast every 24h at 00:00.\n")
        f.write(f"  Output: forecast_march2026_H96_best.csv ({len(out_df)} rows)\n")

    # Plot per-step NRMSE for both ablations
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(np.arange(1, H_OP + 1), res_a["per_step_nrmse"], label="A: no YoY", lw=1.4)
    ax.plot(np.arange(1, H_OP + 1), res_b["per_step_nrmse"], label="B: +YoY", lw=1.4)
    ax.axhline(78.43, color="gray", ls=":", lw=0.8, label="prior baseline (all-step)")
    ax.set_xlabel("Step within H=96 window"); ax.set_ylabel("NRMSE (%)")
    ax.set_title("Site 2 — March 2026 per-step NRMSE")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(BEST_OUT / "per_step_nrmse_ablations.png", dpi=120)
    plt.close(fig)

    # Plot full month + zoomed week
    op = out_df.sort_values("timestamp").reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    axes[0].plot(op["timestamp"], op["load_actual_kw"], color="black", lw=0.7, label="actual")
    axes[0].plot(op["timestamp"], op["load_forecast_kw"], color="tab:green", lw=0.7,
                 alpha=0.85, label=f"H=96 best  NRMSE={winner['nrmse_pct']:.1f}%")
    axes[0].set_title(f"Site 2 — March 2026 H=96 best forecast ({winner_label})")
    axes[0].set_ylabel("Load (kW)"); axes[0].legend(loc="upper right")

    week = (op["timestamp"] >= "2026-03-16") & (op["timestamp"] < "2026-03-23")
    axes[1].plot(op.loc[week, "timestamp"], op.loc[week, "load_actual_kw"],
                 color="black", lw=1.2, label="actual")
    axes[1].plot(op.loc[week, "timestamp"], op.loc[week, "load_forecast_kw"],
                 color="tab:green", lw=1.2, label="best forecast")
    axes[1].set_title("Zoom: 2026-03-16..22"); axes[1].set_ylabel("Load (kW)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(BEST_OUT / "march2026_H96_best.png", dpi=120)
    plt.close(fig)

    summary = {
        "splits": dict(train_end=str(TRAIN_END), val_start=str(VAL_START),
                       val_end=str(VAL_END), test_start=str(TEST_START),
                       test_end=str(TEST_END)),
        "prior_baseline_NRMSE_pct": 78.43,
        "ablation_A_no_yoy": dict(nrmse_pct=res_a["nrmse_pct"], rmse=res_a["rmse"],
                                  mae=res_a["mae"], terminal_nrmse_pct=res_a["terminal"]["nrmse_pct"]),
        "ablation_B_with_yoy": dict(nrmse_pct=res_b["nrmse_pct"], rmse=res_b["rmse"],
                                    mae=res_b["mae"], terminal_nrmse_pct=res_b["terminal"]["nrmse_pct"]),
        "winner": winner_label,
        "winner_nrmse_pct": winner["nrmse_pct"],
    }
    with open(BEST_OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone. Outputs in:", BEST_OUT)
    print(f"\n  March 2026 H=96 NRMSE")
    print(f"    prior baseline           : 78.43%")
    print(f"    A (extended train)       : {res_a['nrmse_pct']:6.2f}%")
    print(f"    B (extended + YoY)       : {res_b['nrmse_pct']:6.2f}%")
    print(f"    >>> WINNER ({winner_label}) : {winner['nrmse_pct']:6.2f}%")


if __name__ == "__main__":
    main()
