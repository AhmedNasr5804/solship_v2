"""
Residential Load Forecaster — Energy AI Hackathon 2026
======================================================

Implements the pipeline described in:
  - FORECASTER_BUILD_PROOF_PLAN.md
  - IMPLEMENTATION_CHECKLIST.md
  - EXECUTIVE_SUMMARY.md
  - DATA_INSIGHTS_COMPREHENSIVE.md

Pipeline:
  1. Load CSV, clean (drop duplicate timestamps, ffill missing prices,
     interpolate zero loads, sort).
  2. Train / Val / Test split:
       Train: 2024-01-01 .. 2024-09-30
       Val:   2024-10-01 .. 2024-12-31
       Test:  2025-01-01 .. 2025-12-31
  3. Feature engineering (3 tiers):
       Tier 1 — temporal (hour, dow, month, holiday, ToU, cyclical encodings)
       Tier 2 — autoregressive lags + rolling stats
       Tier 3 — temperature (raw, HDD, CDD, squared)
  4. Ensemble (XGBoost x3 with different depths/regularisation).
       Weights optimised on validation set.
  5. Validation gate: NRMSE < 20% on 2024 holdout.
  6. Produce forecast_2025.csv plus all required artefacts.

Outputs (saved next to this script):
  - forecast_2025.csv
  - forecast_metrics_2025.txt
  - validation_report.txt
  - feature_importance.png
  - march_week3_dispatch_plot.png
  - model_config.json
  - model_training_log.txt
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

try:
    import lightgbm as lgb  # optional fourth ensemble member
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "ENERGY_Hackathon_DataSet.csv"
OUT_DIR = HERE / "forecaster_outputs"
OUT_DIR.mkdir(exist_ok=True)

TRAIN_END = pd.Timestamp("2024-09-30 23:45:00")
VAL_START = pd.Timestamp("2024-10-01 00:00:00")
VAL_END = pd.Timestamp("2024-12-31 23:45:00")
TEST_START = pd.Timestamp("2025-01-01 00:00:00")

RANDOM_STATE = 42

# Italian national holidays (2024 + 2025).  Used for is_holiday / ToU F3.
ITALIAN_HOLIDAYS = pd.to_datetime(
    [
        # Fixed-date holidays
        "2024-01-01", "2024-01-06", "2024-04-25", "2024-05-01",
        "2024-06-02", "2024-08-15", "2024-11-01", "2024-12-08",
        "2024-12-25", "2024-12-26",
        "2025-01-01", "2025-01-06", "2025-04-25", "2025-05-01",
        "2025-06-02", "2025-08-15", "2025-11-01", "2025-12-08",
        "2025-12-25", "2025-12-26",
        # Easter Monday (movable)
        "2024-04-01",  # Easter Monday 2024
        "2025-04-21",  # Easter Monday 2025
    ]
).normalize()


# ---------------------------------------------------------------------------
# 1. Data loading & cleaning
# ---------------------------------------------------------------------------
def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    n0 = len(df)
    df = df.drop_duplicates(subset=["timestamp"], keep="first")
    n1 = len(df)

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Forward-fill missing selling prices (8 records per analysis)
    df["Selling_price_eur_kwh"] = df["Selling_price_eur_kwh"].ffill().bfill()
    df["buying_price_eur_kwh"] = df["buying_price_eur_kwh"].ffill().bfill()

    # Interpolate suspicious zero-load points (16 records per analysis).
    # We treat exact zeros as missing and interpolate them.
    zero_mask = df["load_p"] == 0
    df.loc[zero_mask, "load_p"] = np.nan
    df["load_p"] = df["load_p"].interpolate(method="linear", limit=4)
    # Anything still NaN after limited interpolation -> ffill
    df["load_p"] = df["load_p"].ffill().bfill()

    # Temperature: forward-fill any gaps (rare) so feature pipeline is clean
    df["temperature_celsius"] = (
        df["temperature_celsius"].interpolate(method="linear").ffill().bfill()
    )

    print(
        f"  Loaded {n0:,} rows -> {n1:,} after dedupe -> {len(df):,} after cleaning"
    )
    print(
        f"  Date span: {df['timestamp'].min()} .. {df['timestamp'].max()}"
    )
    return df


# ---------------------------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------------------------
def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    df["day_of_week"] = ts.dt.dayofweek
    df["day_of_month"] = ts.dt.day
    df["month"] = ts.dt.month
    df["quarter"] = ts.dt.quarter
    df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    holiday_dates = set(ITALIAN_HOLIDAYS)
    df["is_holiday"] = ts.dt.normalize().isin(holiday_dates).astype(int)

    # Cyclical encodings
    df["hour_sin"] = np.sin(2 * np.pi * df["minute_of_day"] / (24 * 60))
    df["hour_cos"] = np.cos(2 * np.pi * df["minute_of_day"] / (24 * 60))
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    df["doy_sin"] = np.sin(2 * np.pi * ts.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * ts.dt.dayofyear / 365.25)

    # Italian Time-of-Use bands (deterministic from timestamp)
    h = df["hour"]
    dow = df["day_of_week"]
    is_hol = df["is_holiday"] == 1
    weekday = (dow <= 4) & (~is_hol)
    saturday = (dow == 5) & (~is_hol)
    sunday_or_hol = (dow == 6) | is_hol

    f1 = weekday & (h >= 8) & (h < 19)
    f2 = (
        (weekday & (((h == 7)) | ((h >= 19) & (h < 23))))
        | (saturday & (h >= 7) & (h < 23))
    )
    f3 = ~(f1 | f2)  # everything else is F3

    df["is_F1"] = f1.astype(int)
    df["is_F2"] = f2.astype(int)
    df["is_F3"] = f3.astype(int)

    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag and rolling-window features computed on load_p.

    All values use shift(>=1) so the feature at row t never depends on the
    target at row t — no leakage.
    """
    load = df["load_p"]

    # Autoregressive lags (in 15-min steps)
    lag_steps = {
        "load_lag_1": 1,        # 15 min ago        <- strongest short-term
        "load_lag_2": 2,        # 30 min ago
        "load_lag_3": 3,        # 45 min ago
        "load_lag_4": 4,        # 1 hour ago
        "load_lag_8": 8,        # 2 hours ago
        "load_lag_12": 12,      # 3 hours ago
        "load_lag_24": 24,      # 6 hours ago
        "load_lag_48": 48,      # 12 hours ago
        "load_lag_96": 96,      # 1 day ago         <-- critical
        "load_lag_192": 192,    # 2 days ago
        "load_lag_288": 288,    # 3 days ago
        "load_lag_384": 384,    # 1 week ago
        "load_lag_480": 480,    # 5 days ago
        "load_lag_672": 672,    # 1 week ago (extra)
    }
    for name, k in lag_steps.items():
        df[name] = load.shift(k)

    # Rolling stats on the *previous* 24h window (shift first to avoid leak)
    prev = load.shift(1)
    df["load_mean_24h"] = prev.rolling(96, min_periods=12).mean()
    df["load_std_24h"] = prev.rolling(96, min_periods=12).std()
    df["load_max_24h"] = prev.rolling(96, min_periods=12).max()
    df["load_min_24h"] = prev.rolling(96, min_periods=12).min()

    # Rolling 1-hour stats (recent momentum)
    df["load_mean_1h"] = prev.rolling(4, min_periods=2).mean()
    df["load_std_1h"] = prev.rolling(4, min_periods=2).std()

    # Rolling 7-day mean (captures longer-term occupancy baseline)
    df["load_mean_7d"] = prev.rolling(96 * 7, min_periods=96).mean()
    df["load_max_7d"] = prev.rolling(96 * 7, min_periods=96).max()

    # Differentials (slope / momentum signals)
    df["load_diff_lag1"] = df["load_lag_1"] - df["load_lag_2"]
    df["load_diff_lag4"] = df["load_lag_1"] - df["load_lag_4"]
    df["load_diff_lag96"] = df["load_lag_96"] - df["load_lag_192"]
    df["load_ratio_lag96"] = df["load_lag_1"] / (df["load_lag_96"] + 0.05)

    # Same-time-of-day average over previous 3 days (seasonal anchor)
    df["load_same_hour_3d_mean"] = (
        df[["load_lag_96", "load_lag_192", "load_lag_288"]].mean(axis=1)
    )
    # Same-time-of-week average over previous 2 weeks
    df["load_same_hour_2w_mean"] = (
        df[["load_lag_384", "load_lag_672"]].mean(axis=1)
    )

    return df


def add_temperature_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["temperature_celsius"]
    df["temperature"] = t
    df["heating_degree_days"] = (18.0 - t).clip(lower=0)
    df["cooling_degree_days"] = (t - 20.0).clip(lower=0)
    df["temp_squared"] = t ** 2

    # Rolling temperature stats (use shift to avoid leak, 24h window)
    prev_t = t.shift(1)
    df["temp_mean_24h"] = prev_t.rolling(96, min_periods=12).mean()
    df["temp_min_24h"] = prev_t.rolling(96, min_periods=12).min()
    df["temp_max_24h"] = prev_t.rolling(96, min_periods=12).max()
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_temporal_features(df)
    df = add_lag_and_rolling_features(df)
    df = add_temperature_features(df)
    return df


FEATURE_COLS = [
    # Tier 1 — temporal
    "hour", "minute_of_day", "day_of_week", "day_of_month", "month",
    "quarter", "week_of_year", "is_weekend", "is_holiday",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "is_F1", "is_F2", "is_F3",
    # Tier 2 — autoregressive
    "load_lag_1", "load_lag_2", "load_lag_3", "load_lag_4",
    "load_lag_8", "load_lag_12", "load_lag_24", "load_lag_48",
    "load_lag_96", "load_lag_192", "load_lag_288",
    "load_lag_384", "load_lag_480", "load_lag_672",
    "load_mean_1h", "load_std_1h",
    "load_mean_24h", "load_std_24h", "load_max_24h", "load_min_24h",
    "load_mean_7d", "load_max_7d",
    "load_diff_lag1", "load_diff_lag4", "load_diff_lag96",
    "load_ratio_lag96",
    "load_same_hour_3d_mean", "load_same_hour_2w_mean",
    # Tier 3 — temperature
    "temperature", "heating_degree_days", "cooling_degree_days",
    "temp_squared", "temp_mean_24h", "temp_min_24h", "temp_max_24h",
]
TARGET = "load_p"


# ---------------------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------------------
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mean_y = float(np.mean(y_true))
    nrmse = 100.0 * rmse / mean_y if mean_y > 0 else float("nan")
    bias = float(np.mean(err))
    return {"MAE": mae, "RMSE": rmse, "NRMSE_%": nrmse, "bias": bias,
            "mean_actual": mean_y, "n": int(len(y_true))}


def fmt_metrics(m: dict) -> str:
    return (f"MAE={m['MAE']:.4f} kW  RMSE={m['RMSE']:.4f} kW  "
            f"NRMSE={m['NRMSE_%']:.2f}%  bias={m['bias']:+.4f}  n={m['n']:,}")


# ---------------------------------------------------------------------------
# 4. Model training (3-XGBoost ensemble)
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "xgb_deep": dict(
        objective="reg:squarederror", eval_metric="rmse",
        max_depth=8, learning_rate=0.03,
        subsample=0.85, colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=1.0, reg_alpha=0.0,
        n_estimators=4000, random_state=RANDOM_STATE,
        n_jobs=-1, verbosity=0, early_stopping_rounds=150,
    ),
    "xgb_shallow": dict(
        objective="reg:squarederror", eval_metric="rmse",
        max_depth=5, learning_rate=0.03,
        subsample=0.75, colsample_bytree=0.75,
        min_child_weight=4,
        reg_lambda=2.0, reg_alpha=0.1,
        n_estimators=4000, random_state=RANDOM_STATE + 1,
        n_jobs=-1, verbosity=0, early_stopping_rounds=150,
    ),
    "xgb_robust": dict(
        # Pseudo-Huber loss is robust to spikes without losing gradient signal
        objective="reg:pseudohubererror", huber_slope=0.5,
        eval_metric="mae",
        max_depth=7, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1.5,
        n_estimators=4000, random_state=RANDOM_STATE + 2,
        n_jobs=-1, verbosity=0, early_stopping_rounds=150,
    ),
}


def train_xgb(name: str, params: dict, X_tr, y_tr, X_val, y_val):
    print(f"\n  Training {name}...")
    t0 = time.time()
    model = xgb.XGBRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    dt = time.time() - t0
    best_it = getattr(model, "best_iteration", None)
    print(f"    done in {dt:.1f}s  best_iter={best_it}")
    return model


def train_lgb(X_tr, y_tr, X_val, y_val):
    print("\n  Training lgb_huber...")
    t0 = time.time()
    model = lgb.LGBMRegressor(
        objective="huber", alpha=0.9,
        n_estimators=4000, learning_rate=0.03,
        num_leaves=63, max_depth=-1,
        min_child_samples=15,
        feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=5,
        reg_lambda=1.0, reg_alpha=0.1,
        random_state=RANDOM_STATE + 3, n_jobs=-1, verbose=-1,
    )
    model.fit(
        X_tr, y_tr, eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)],
    )
    print(f"    done in {time.time() - t0:.1f}s  best_iter={model.best_iteration_}")
    return model


def optimal_ensemble_weights(preds_val: dict, y_val: np.ndarray) -> dict:
    """Solve a non-negative least-squares weight blend on the validation
    set.  Handles any number of models. Falls back to a uniform blend if
    the NNLS solver fails."""
    from scipy.optimize import nnls
    names = list(preds_val.keys())
    P = np.column_stack([preds_val[n] for n in names])  # (n_samples, n_models)
    try:
        w, _ = nnls(P, y_val)
        s = w.sum()
        if s > 0:
            w = w / s
        else:
            w = np.full(len(names), 1.0 / len(names))
    except Exception:
        w = np.full(len(names), 1.0 / len(names))
    return {n: float(wi) for n, wi in zip(names, w)}


# ---------------------------------------------------------------------------
# 5. Plotting
# ---------------------------------------------------------------------------
def plot_feature_importance(models: dict, feature_cols: list, out_path: Path):
    # Average gain importance across the ensemble for stability.
    # Each model's importances are normalised to sum=1 first so a single
    # high-magnitude model can't drown out the others.
    imps = []
    for m in models.values():
        vec = np.zeros(len(feature_cols))
        if isinstance(m, xgb.XGBRegressor):
            score = m.get_booster().get_score(importance_type="gain")
            for k, v in score.items():
                idx = int(k.replace("f", ""))
                if idx < len(vec):
                    vec[idx] = v
        else:  # LightGBM
            try:
                vec = m.booster_.feature_importance(importance_type="gain")
                vec = np.asarray(vec, dtype=float)
                if len(vec) != len(feature_cols):
                    vec = np.zeros(len(feature_cols))
            except Exception:
                vec = np.zeros(len(feature_cols))
        s = vec.sum()
        if s > 0:
            vec = vec / s
        imps.append(vec)
    avg = np.mean(np.stack(imps, axis=0), axis=0)
    order = np.argsort(avg)[::-1][:15]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([feature_cols[i] for i in order][::-1], avg[order][::-1],
            color="#2e7dba")
    ax.set_xlabel("Mean gain (XGBoost ensemble)")
    ax.set_title("Top 15 feature importances")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_march_week3(df_test: pd.DataFrame, out_path: Path):
    start = pd.Timestamp("2025-03-17")  # week 3 Monday
    end = start + pd.Timedelta(days=7)
    sub = df_test[(df_test["timestamp"] >= start) & (df_test["timestamp"] < end)]
    if sub.empty:
        print("  [warn] No data for March Week 3 — skipping plot")
        return
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1]})
    ax = axes[0]
    ax.plot(sub["timestamp"], sub["load_actual_kw"], label="Actual",
            color="#222", lw=1.0)
    ax.plot(sub["timestamp"], sub["load_forecast_kw"], label="Forecast",
            color="#d8651a", lw=1.0, alpha=0.85)
    ax.set_ylabel("Load (kW)")
    ax.set_title("March Week 3 2025 — Actual vs Forecast")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(sub["timestamp"], sub["residual_kw"], color="#444", lw=0.8)
    ax2.axhline(0, color="red", lw=0.6, ls="--")
    ax2.set_ylabel("Residual (kW)")
    ax2.set_xlabel("Time")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Reusable training pipeline (exported for rolling_horizon.py)
# ---------------------------------------------------------------------------
def prepare_feature_matrix(data_path: Path = DATA_PATH):
    """Load CSV, clean, build features, drop warm-up rows.  Returns
    (df_raw, feat_df) where feat_df has all 55 features ready to use."""
    df = load_and_clean(data_path)
    df = build_features(df)
    feat_df = df.dropna(subset=FEATURE_COLS + [TARGET]).reset_index(drop=True)
    return df, feat_df


def train_pipeline(feat_df: pd.DataFrame,
                    train_end: pd.Timestamp = TRAIN_END,
                    val_start: pd.Timestamp = VAL_START,
                    val_end: pd.Timestamp = VAL_END,
                    test_start: pd.Timestamp = TEST_START,
                    feature_cols=FEATURE_COLS,
                    verbose: bool = True) -> dict:
    """Run the full 1-step training pipeline.

    Returns a dict containing the trained models, ensemble weights, the
    fitted global bias, and the train/val/test slices (with X / y arrays
    already extracted as float32 for downstream use).
    """
    train_mask = feat_df["timestamp"] <= train_end
    val_mask = (feat_df["timestamp"] >= val_start) & (feat_df["timestamp"] <= val_end)
    test_mask = feat_df["timestamp"] >= test_start

    df_tr = feat_df.loc[train_mask].reset_index(drop=True)
    df_val = feat_df.loc[val_mask].reset_index(drop=True)
    df_te = feat_df.loc[test_mask].reset_index(drop=True)

    X_tr = df_tr[feature_cols].values.astype(np.float32)
    y_tr = df_tr[TARGET].values.astype(np.float32)
    X_val = df_val[feature_cols].values.astype(np.float32)
    y_val = df_val[TARGET].values.astype(np.float32)
    X_te = df_te[feature_cols].values.astype(np.float32)
    y_te = df_te[TARGET].values.astype(np.float32)

    if verbose:
        print(f"  Train: {len(df_tr):,}   Val: {len(df_val):,}   Test: {len(df_te):,}")

    models = {}
    for name, cfg in MODEL_CONFIGS.items():
        models[name] = train_xgb(name, cfg, X_tr, y_tr, X_val, y_val)
    if HAVE_LGB:
        models["lgb_huber"] = train_lgb(X_tr, y_tr, X_val, y_val)

    preds_val = {n: m.predict(X_val) for n, m in models.items()}
    weights = optimal_ensemble_weights(preds_val, y_val)
    val_blend_raw = sum(weights[n] * preds_val[n] for n in models)
    global_bias = float(np.mean(y_val - val_blend_raw))

    return {
        "models": models,
        "weights": weights,
        "global_bias": global_bias,
        "feature_cols": list(feature_cols),
        "df_tr": df_tr, "df_val": df_val, "df_te": df_te,
        "X_tr": X_tr, "y_tr": y_tr,
        "X_val": X_val, "y_val": y_val,
        "X_te": X_te, "y_te": y_te,
        "preds_val": preds_val,
    }


# ---------------------------------------------------------------------------
# 7. Main pipeline (1-step forecaster, full outputs)
# ---------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("LOAD FORECASTER — Energy AI Hackathon 2026")
    print("=" * 78)

    # --- Load + clean -----------------------------------------------------
    print("\n[1/6] Loading and cleaning data...")
    df = load_and_clean(DATA_PATH)

    # --- Build features ---------------------------------------------------
    print("\n[2/6] Building features...")
    df = build_features(df)

    # Drop rows where the long lag windows are still NaN.
    feat_df = df.dropna(subset=FEATURE_COLS + [TARGET]).reset_index(drop=True)
    print(f"  Feature matrix: {feat_df.shape[0]:,} rows, "
          f"{len(FEATURE_COLS)} features")

    # --- Splits -----------------------------------------------------------
    train_mask = feat_df["timestamp"] <= TRAIN_END
    val_mask = (feat_df["timestamp"] >= VAL_START) & (feat_df["timestamp"] <= VAL_END)
    test_mask = feat_df["timestamp"] >= TEST_START

    df_tr = feat_df.loc[train_mask]
    df_val = feat_df.loc[val_mask]
    df_te = feat_df.loc[test_mask]
    print(f"  Train: {len(df_tr):,} rows  ({df_tr['timestamp'].min()} ..  "
          f"{df_tr['timestamp'].max()})")
    print(f"  Val:   {len(df_val):,} rows  ({df_val['timestamp'].min()} ..  "
          f"{df_val['timestamp'].max()})")
    print(f"  Test:  {len(df_te):,} rows  ({df_te['timestamp'].min()} ..  "
          f"{df_te['timestamp'].max()})")

    X_tr, y_tr = df_tr[FEATURE_COLS].values, df_tr[TARGET].values
    X_val, y_val = df_val[FEATURE_COLS].values, df_val[TARGET].values
    X_te, y_te = df_te[FEATURE_COLS].values, df_te[TARGET].values

    # --- Train ensemble ---------------------------------------------------
    n_members = 3 + (1 if HAVE_LGB else 0)
    print(f"\n[3/6] Training ensemble ({n_members} models)...")
    models = {}
    for name, cfg in MODEL_CONFIGS.items():
        models[name] = train_xgb(name, cfg, X_tr, y_tr, X_val, y_val)
    if HAVE_LGB:
        models["lgb_huber"] = train_lgb(X_tr, y_tr, X_val, y_val)

    # --- Validation -------------------------------------------------------
    print("\n[4/6] Validation on 2024 Oct-Dec holdout...")
    preds_val = {n: m.predict(X_val) for n, m in models.items()}
    per_model_val = {n: metrics(y_val, p) for n, p in preds_val.items()}
    for n, m in per_model_val.items():
        print(f"  {n:12s}  {fmt_metrics(m)}")

    weights = optimal_ensemble_weights(preds_val, y_val)
    print(f"\n  Ensemble weights: "
          + ", ".join(f"{n}={w:.2f}" for n, w in weights.items()))

    val_blend_raw = sum(weights[n] * preds_val[n] for n in models)

    # Global bias correction fitted on the validation set.  A single scalar
    # generalises better than per-hour correction (the val window is winter
    # only, so per-hour bias does not transfer cleanly to summer).
    global_bias = float(np.mean(y_val - val_blend_raw))
    val_blend = np.clip(val_blend_raw + global_bias, 0.0, None)
    val_metrics = metrics(y_val, val_blend)
    print(f"  ENSEMBLE+bc  {fmt_metrics(val_metrics)}  "
          f"(global bias = {global_bias:+.4f})")

    # Pre-correction metrics for the report
    val_metrics_raw = metrics(y_val, np.clip(val_blend_raw, 0.0, None))

    # --- Train metrics for the report ------------------------------------
    preds_tr = {n: m.predict(X_tr) for n, m in models.items()}
    tr_blend_raw = sum(weights[n] * preds_tr[n] for n in models)
    tr_blend = np.clip(tr_blend_raw + global_bias, 0.0, None)
    tr_metrics = metrics(y_tr, tr_blend)
    print(f"  TRAIN ENS    {fmt_metrics(tr_metrics)}")

    # --- Per-hour and per-month diagnostics on val -----------------------
    val_diag = df_val[["timestamp", "hour", "month"]].copy()
    val_diag["actual"] = y_val
    val_diag["pred"] = val_blend

    def _rmse(g):
        e = g["actual"] - g["pred"]
        return float(np.sqrt(np.mean(e ** 2)))

    hourly_rmse = val_diag.groupby("hour", group_keys=False).apply(_rmse)
    monthly_rmse = val_diag.groupby("month", group_keys=False).apply(_rmse)

    # --- Forecast 2025 ----------------------------------------------------
    print("\n[5/6] Forecasting 2025...")
    preds_te = {n: m.predict(X_te) for n, m in models.items()}
    test_blend_raw = sum(weights[n] * preds_te[n] for n in models)
    test_blend = np.clip(test_blend_raw + global_bias, 0.0, None)
    test_metrics = metrics(y_te, test_blend)
    print(f"  TEST 2025    {fmt_metrics(test_metrics)}")

    # Build forecast frame and re-index to all original 2025 timestamps so
    # the CSV has every 15-min slot (rows skipped during feature warm-up are
    # filled with the same-hour climatology mean from training).
    forecast = df_te[["timestamp"]].copy()
    forecast["load_actual_kw"] = y_te
    forecast["load_forecast_kw"] = test_blend
    forecast["residual_kw"] = forecast["load_actual_kw"] - forecast["load_forecast_kw"]

    # Patch any 2025 timestamps that were dropped during feature warm-up
    test_full = df.loc[df["timestamp"] >= TEST_START,
                       ["timestamp", "load_p", "hour", "month"]].copy()
    if len(test_full) != len(forecast):
        clim = (df_tr.assign(hm=df_tr["hour"].astype(int) * 100 + df_tr["month"].astype(int))
                       .groupby("hm")[TARGET].mean())
        test_full["hm"] = test_full["hour"].astype(int) * 100 + test_full["month"].astype(int)
        merged = test_full.merge(forecast, on="timestamp", how="left")
        miss = merged["load_forecast_kw"].isna()
        merged.loc[miss, "load_forecast_kw"] = merged.loc[miss, "hm"].map(clim).fillna(
            float(np.mean(y_tr)))
        merged.loc[miss, "load_actual_kw"] = merged.loc[miss, "load_p"]
        merged["residual_kw"] = merged["load_actual_kw"] - merged["load_forecast_kw"]
        forecast = merged[["timestamp", "load_actual_kw",
                           "load_forecast_kw", "residual_kw"]]

    # --- Outputs ----------------------------------------------------------
    print("\n[6/6] Writing outputs...")
    forecast_csv = OUT_DIR / "forecast_2025.csv"
    forecast.to_csv(forecast_csv, index=False, float_format="%.6f")
    print(f"  -> {forecast_csv}  ({len(forecast):,} rows)")

    metrics_txt = OUT_DIR / "forecast_metrics_2025.txt"
    with open(metrics_txt, "w") as f:
        f.write("Forecast Metrics — 2025 Test Set\n")
        f.write("=" * 50 + "\n")
        f.write(f"RMSE  = {test_metrics['RMSE']:.4f} kW\n")
        f.write(f"MAE   = {test_metrics['MAE']:.4f} kW\n")
        f.write(f"NRMSE = {test_metrics['NRMSE_%']:.2f} %\n")
        f.write(f"bias  = {test_metrics['bias']:+.4f} kW\n")
        f.write(f"n     = {test_metrics['n']:,}\n")
    print(f"  -> {metrics_txt}")

    val_report = OUT_DIR / "validation_report.txt"
    with open(val_report, "w") as f:
        f.write("Validation Report\n")
        f.write("=" * 60 + "\n\n")
        f.write("Train (2024-01-01 .. 2024-09-30)\n")
        f.write(f"  {fmt_metrics(tr_metrics)}\n\n")
        f.write("Validation (2024-10-01 .. 2024-12-31)\n")
        f.write(f"  ENSEMBLE+bc  {fmt_metrics(val_metrics)}\n")
        f.write(f"  ENSEMBLE     {fmt_metrics(val_metrics_raw)}\n")
        for n, mm in per_model_val.items():
            f.write(f"  {n:12s} {fmt_metrics(mm)}\n")
        f.write("\nTest (2025)\n")
        f.write(f"  {fmt_metrics(test_metrics)}\n\n")
        f.write("Ensemble weights:\n")
        for n, w in weights.items():
            f.write(f"  {n:12s}  {w:.4f}\n")
        f.write(f"\nGlobal bias correction added to forecast: {global_bias:+.4f} kW\n")
        f.write("\nPer-hour RMSE (validation, post bias correction):\n")
        for h, v in hourly_rmse.items():
            f.write(f"  hour {h:02d}: RMSE={v:.4f} kW\n")
        f.write("\nPer-month RMSE (validation):\n")
        for mo, v in monthly_rmse.items():
            f.write(f"  month {mo:02d}: RMSE={v:.4f} kW\n")
    print(f"  -> {val_report}")

    fi_path = OUT_DIR / "feature_importance.png"
    plot_feature_importance(models, FEATURE_COLS, fi_path)
    print(f"  -> {fi_path}")

    march_path = OUT_DIR / "march_week3_dispatch_plot.png"
    plot_march_week3(forecast, march_path)
    print(f"  -> {march_path}")

    cfg_path = OUT_DIR / "model_config.json"
    config_out = {
        "feature_columns": FEATURE_COLS,
        "n_features": len(FEATURE_COLS),
        "ensemble_weights": weights,
        "global_bias_correction_kw": global_bias,
        "model_params": {n: {k: v for k, v in p.items()
                              if not callable(v)} for n, p in MODEL_CONFIGS.items()},
        "lightgbm_in_ensemble": HAVE_LGB,
        "splits": {
            "train_end": str(TRAIN_END),
            "val_start": str(VAL_START),
            "val_end": str(VAL_END),
            "test_start": str(TEST_START),
        },
        "metrics": {"train": tr_metrics, "val": val_metrics,
                    "val_no_bc": val_metrics_raw, "test": test_metrics},
    }
    with open(cfg_path, "w") as f:
        json.dump(config_out, f, indent=2, default=str)
    print(f"  -> {cfg_path}")

    log_path = OUT_DIR / "model_training_log.txt"
    with open(log_path, "w") as f:
        f.write("Training log\n")
        f.write("=" * 60 + "\n")
        f.write(f"train: {fmt_metrics(tr_metrics)}\n")
        f.write(f"val  : {fmt_metrics(val_metrics)}\n")
        f.write(f"test : {fmt_metrics(test_metrics)}\n\n")
        for n, m in models.items():
            f.write(f"{n}: best_iter={getattr(m, 'best_iteration', None)} "
                    f"best_score={getattr(m, 'best_score', None)}\n")
        f.write(f"\nensemble weights: {weights}\n")
    print(f"  -> {log_path}")

    # --- Decision gates ---------------------------------------------------
    print("\n" + "=" * 78)
    print("DECISION GATES")
    print("=" * 78)

    def gate(name, value, ok, warn):
        status = "PASS" if value < ok else ("WARN" if value < warn else "FAIL")
        print(f"  {name:32s} {value:8.3f}   [{status}]")

    gate("Val NRMSE < 15% (target)",  val_metrics["NRMSE_%"], 15, 20)
    gate("Val MAE  < 0.4  kW",         val_metrics["MAE"],     0.4, 0.55)
    gate("Val RMSE < 0.55 kW",         val_metrics["RMSE"],    0.55, 0.75)
    gate("Test NRMSE < 15% (target)", test_metrics["NRMSE_%"], 15, 20)

    print("\nDone.")


if __name__ == "__main__":
    main()
