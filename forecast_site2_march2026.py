"""Site-2 forecaster: train on data through 2026-02-28, predict 2026-03.

Dataset: 2nd DataSet.xlsx — columns [timestamp, pv_p, load_p], 15-min res,
2024-11-25 .. 2026-03-31. No temperature, no prices, no battery.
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

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "2nd DataSet.xlsx"
OUT_DIR = HERE / "site2_outputs"
OUT_DIR.mkdir(exist_ok=True)

TRAIN_END = pd.Timestamp("2026-01-31 23:45:00")
VAL_START = pd.Timestamp("2026-02-01 00:00:00")
VAL_END = pd.Timestamp("2026-02-28 23:45:00")
TEST_START = pd.Timestamp("2026-03-01 00:00:00")
TEST_END = pd.Timestamp("2026-03-31 23:45:00")

RANDOM_STATE = 42
TARGET = "load_p"

ITALIAN_HOLIDAYS = pd.to_datetime([
    # 2024
    "2024-11-01", "2024-12-08", "2024-12-25", "2024-12-26",
    # 2025
    "2025-01-01", "2025-01-06", "2025-04-21", "2025-04-25",
    "2025-05-01", "2025-06-02", "2025-08-15", "2025-11-01",
    "2025-12-08", "2025-12-25", "2025-12-26",
    # 2026
    "2026-01-01", "2026-01-06", "2026-04-06", "2026-04-25",
    "2026-05-01", "2026-06-02", "2026-08-15", "2026-11-01",
    "2026-12-08", "2026-12-25", "2026-12-26",
]).normalize()


# ----------------------------------------------------------------------------
# Load + clean
# ----------------------------------------------------------------------------
def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

    # Negative loads -> 0; zero loads kept (likely real low-occupancy)
    df["load_p"] = df["load_p"].clip(lower=0.0)
    df["pv_p"] = df["pv_p"].clip(lower=0.0)

    # Treat extreme zero-runs as NaN + interpolate (very short gaps only)
    is_zero = df["load_p"] == 0
    # only interpolate isolated zeros (run length <=2 surrounded by non-zero)
    df["load_p"] = df["load_p"].mask(is_zero & is_zero.shift(1, fill_value=False))
    df["load_p"] = df["load_p"].interpolate(limit=4).ffill().bfill()
    return df


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def add_temporal(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    df["day_of_week"] = ts.dt.dayofweek
    df["day_of_month"] = ts.dt.day
    df["month"] = ts.dt.month
    df["quarter"] = ts.dt.quarter
    df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    df["is_holiday"] = ts.dt.normalize().isin(ITALIAN_HOLIDAYS).astype(int)

    h = df["hour"] + ts.dt.minute / 60
    df["hour_sin"] = np.sin(2 * np.pi * h / 24)
    df["hour_cos"] = np.cos(2 * np.pi * h / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    doy = ts.dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365)

    # Italian ToU bands
    is_hol = df["is_holiday"] == 1
    is_sun = df["day_of_week"] == 6
    is_sat = df["day_of_week"] == 5
    is_wd = (~is_hol) & (df["day_of_week"] < 5)
    h_int = df["hour"]
    df["is_F1"] = (is_wd & (h_int >= 8) & (h_int < 19)).astype(int)
    df["is_F2"] = (
        (is_wd & (((h_int >= 7) & (h_int < 8)) | ((h_int >= 19) & (h_int < 23))))
        | (is_sat & (~is_hol) & (h_int >= 7) & (h_int < 23))
    ).astype(int)
    df["is_F3"] = (1 - df["is_F1"] - df["is_F2"]).astype(int)
    return df


LAGS = [1, 2, 3, 4, 8, 12, 24, 48, 96, 192, 288, 384, 480, 672]


def add_lag_rolling(df: pd.DataFrame) -> pd.DataFrame:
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
    return df


def add_pv_features(df: pd.DataFrame) -> pd.DataFrame:
    """PV is exogenous — known for the test month, so we can use the current value."""
    pv = df["pv_p"]
    df["pv_now"] = pv
    df["pv_lag_1"] = pv.shift(1)
    df["pv_lag_4"] = pv.shift(4)
    df["pv_lag_96"] = pv.shift(96)
    df["pv_mean_1h"] = pv.shift(1).rolling(4).mean()
    df["pv_mean_24h"] = pv.shift(1).rolling(96).mean()
    df["pv_max_24h"] = pv.shift(1).rolling(96).max()
    df["pv_same_hour_3d_mean"] = (pv.shift(96) + pv.shift(192) + pv.shift(288)) / 3
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_temporal(df)
    df = add_lag_rolling(df)
    df = add_pv_features(df)
    return df


# ----------------------------------------------------------------------------
# Models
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
}


def train_xgb(name, params, X_tr, y_tr, X_val, y_val):
    t0 = time.time()
    model = xgb.XGBRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    elapsed = time.time() - t0
    best_iter = getattr(model, "best_iteration", None)
    print(f"  [{name}] best_iter={best_iter}  elapsed={elapsed:.1f}s")
    return model


def train_lgb(X_tr, y_tr, X_val, y_val):
    t0 = time.time()
    model = lgb.LGBMRegressor(
        objective="huber", alpha=0.9, n_estimators=4000, learning_rate=0.03,
        num_leaves=63, min_child_samples=15, feature_fraction=0.85,
        bagging_fraction=0.85, bagging_freq=5,
        random_state=RANDOM_STATE + 4, verbose=-1,
    )
    model.fit(
        X_tr, y_tr, eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )
    elapsed = time.time() - t0
    print(f"  [lgb_huber] best_iter={model.best_iteration_}  elapsed={elapsed:.1f}s")
    return model


# ----------------------------------------------------------------------------
# Ensemble
# ----------------------------------------------------------------------------
def optimal_weights(preds_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """NNLS weights minimising val RMSE. Falls back to uniform on failure."""
    try:
        w, _ = nnls(preds_val, y_val)
        if w.sum() < 1e-6:
            raise ValueError
        return w / w.sum()
    except Exception:
        n = preds_val.shape[1]
        return np.ones(n) / n


def metrics(y_true, y_pred):
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    nrmse = rmse / float(np.mean(y_true)) * 100
    bias = float(np.mean(err))
    return rmse, mae, nrmse, bias


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    print("[1] Loading + cleaning")
    df = load_and_clean(DATA_PATH)
    print(f"    rows={len(df)}  range={df['timestamp'].min()} -> {df['timestamp'].max()}")

    print("[2] Building features")
    feat = build_features(df.copy())
    feature_cols = [
        c for c in feat.columns
        if c not in ("timestamp", "load_p", "pv_p")
    ]
    print(f"    {len(feature_cols)} features")

    feat = feat.dropna(subset=feature_cols + [TARGET]).reset_index(drop=True)
    ts = feat["timestamp"]
    tr_mask = ts <= TRAIN_END
    val_mask = (ts >= VAL_START) & (ts <= VAL_END)
    te_mask = (ts >= TEST_START) & (ts <= TEST_END)

    X_tr, y_tr = feat.loc[tr_mask, feature_cols], feat.loc[tr_mask, TARGET]
    X_val, y_val = feat.loc[val_mask, feature_cols], feat.loc[val_mask, TARGET]
    X_te, y_te = feat.loc[te_mask, feature_cols], feat.loc[te_mask, TARGET]
    print(f"    train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}")

    print("[3] Training ensemble")
    models = {}
    for name, p in MODEL_CONFIGS.items():
        models[name] = train_xgb(name, p, X_tr, y_tr, X_val, y_val)
    models["lgb_huber"] = train_lgb(X_tr, y_tr, X_val, y_val)

    print("[4] Ensemble weights (NNLS on val)")
    val_preds = np.column_stack([m.predict(X_val) for m in models.values()])
    weights = optimal_weights(val_preds, y_val.values)
    for name, w in zip(models.keys(), weights):
        print(f"    {name:14s} -> {w:.4f}")

    blended_val = val_preds @ weights
    bias = float(np.mean(y_val.values - blended_val))
    print(f"    global bias correction = {bias:+.4f} kW")

    print("[5] Predicting March 2026")
    test_preds = np.column_stack([m.predict(X_te) for m in models.values()])
    blended_te = test_preds @ weights + bias
    blended_te = np.clip(blended_te, 0.0, None)

    rmse, mae, nrmse, b = metrics(y_te.values, blended_te)
    print(f"    March 2026: RMSE={rmse:.4f}  MAE={mae:.4f}  NRMSE={nrmse:.2f}%  bias={b:+.4f}")

    val_rmse, val_mae, val_nrmse, val_bias = metrics(y_val.values, blended_val + bias)
    tr_preds = np.column_stack([m.predict(X_tr) for m in models.values()]) @ weights + bias
    tr_rmse, tr_mae, tr_nrmse, tr_bias = metrics(y_tr.values, tr_preds)

    # ---------- Outputs ----------
    print("[6] Writing outputs")
    out_csv = pd.DataFrame({
        "timestamp": feat.loc[te_mask, "timestamp"].values,
        "load_actual_kw": y_te.values,
        "load_forecast_kw": blended_te,
        "residual_kw": y_te.values - blended_te,
        "pv_kw": feat.loc[te_mask, "pv_now"].values,
    })
    out_csv.to_csv(OUT_DIR / "forecast_march2026.csv", index=False)

    with open(OUT_DIR / "metrics_march2026.txt", "w") as f:
        f.write("Site-2 forecaster — train through 2026-02-28, predict 2026-03\n")
        f.write("=" * 64 + "\n\n")
        f.write(f"Train  ({len(X_tr):>6} rows): RMSE={tr_rmse:.4f}  MAE={tr_mae:.4f}  "
                f"NRMSE={tr_nrmse:.2f}%  bias={tr_bias:+.4f}\n")
        f.write(f"Val    ({len(X_val):>6} rows): RMSE={val_rmse:.4f}  MAE={val_mae:.4f}  "
                f"NRMSE={val_nrmse:.2f}%  bias={val_bias:+.4f}\n")
        f.write(f"Test   ({len(X_te):>6} rows): RMSE={rmse:.4f}  MAE={mae:.4f}  "
                f"NRMSE={nrmse:.2f}%  bias={b:+.4f}\n\n")
        f.write("Ensemble weights:\n")
        for name, w in zip(models.keys(), weights):
            f.write(f"  {name:14s} {w:.4f}\n")
        f.write(f"\nGlobal bias correction: {bias:+.6f} kW\n")
        f.write(f"\nFeatures used ({len(feature_cols)}):\n")
        for c in feature_cols:
            f.write(f"  - {c}\n")

    cfg = {
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "ensemble_weights": dict(zip(models.keys(), [float(x) for x in weights])),
        "global_bias_kw": bias,
        "splits": {
            "train_end": str(TRAIN_END), "val_start": str(VAL_START),
            "val_end": str(VAL_END), "test_start": str(TEST_START),
            "test_end": str(TEST_END),
        },
        "metrics": {
            "train": dict(rmse=tr_rmse, mae=tr_mae, nrmse_pct=tr_nrmse, bias=tr_bias),
            "val": dict(rmse=val_rmse, mae=val_mae, nrmse_pct=val_nrmse, bias=val_bias),
            "test_march2026": dict(rmse=rmse, mae=mae, nrmse_pct=nrmse, bias=b),
        },
    }
    with open(OUT_DIR / "model_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    # Feature importance
    gains = []
    for name, m in models.items():
        if name.startswith("xgb"):
            score = m.get_booster().get_score(importance_type="gain")
            arr = np.array([score.get(f"f{i}", 0.0) for i in range(len(feature_cols))])
        else:
            arr = m.booster_.feature_importance(importance_type="gain").astype(float)
        if arr.sum() > 0:
            arr = arr / arr.sum()
        gains.append(arr)
    imp = np.mean(gains, axis=0)
    order = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feature_cols[i] for i in order][::-1], imp[order][::-1])
    ax.set_xlabel("Mean ensemble gain (normalised)")
    ax.set_title("Site-2 — top 15 features")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)

    # March plot — full month + 1 zoomed week
    march_ts = feat.loc[te_mask, "timestamp"].values
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
    axes[0].plot(march_ts, y_te.values, label="actual", lw=0.7, color="black")
    axes[0].plot(march_ts, blended_te, label="forecast", lw=0.7, color="tab:blue", alpha=0.85)
    axes[0].set_title(f"Site 2 — March 2026 actual vs forecast  "
                      f"(RMSE={rmse:.3f}  NRMSE={nrmse:.1f}%)")
    axes[0].set_ylabel("Load (kW)")
    axes[0].legend(loc="upper right")

    week3 = (
        (feat.loc[te_mask, "timestamp"] >= "2026-03-16")
        & (feat.loc[te_mask, "timestamp"] < "2026-03-23")
    ).values
    axes[1].plot(march_ts[week3], y_te.values[week3], label="actual",
                 lw=1.2, color="black")
    axes[1].plot(march_ts[week3], blended_te[week3], label="forecast",
                 lw=1.2, color="tab:blue")
    axes[1].fill_between(march_ts[week3],
                         (y_te.values - blended_te)[week3], 0,
                         alpha=0.3, color="tab:red", label="residual")
    axes[1].set_title("Zoom: 2026-03-16 .. 2026-03-22")
    axes[1].set_ylabel("Load (kW)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "march2026_actual_vs_forecast.png", dpi=120)
    plt.close(fig)

    print("\nDone. Outputs in:", OUT_DIR)
    print(f"  - forecast_march2026.csv   ({len(out_csv)} rows)")
    print(f"  - metrics_march2026.txt")
    print(f"  - model_config.json")
    print(f"  - feature_importance.png")
    print(f"  - march2026_actual_vs_forecast.png")
    print(f"\nFINAL March 2026 NRMSE = {nrmse:.2f}%  (RMSE={rmse:.4f}  MAE={mae:.4f})")


if __name__ == "__main__":
    main()
