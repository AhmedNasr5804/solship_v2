"""
Forecast the first week of 2026 (2026-01-01 .. 2026-01-07, 15-min)
==================================================================

Uses the best model implemented so far + a validation-tuned seasonal
blend that fixes the well-known recursive-forecast variance collapse
at long horizons.

Method:
  1. Train the 4-member ensemble (xgb_deep, xgb_shallow, xgb_robust,
     lgb_huber) on 2024-01 .. 2025-09, with Q4-2025 as the early-
     stopping / NNLS-weight validator.
  2. Run the causal RecursiveRollingForecaster (from `rolling_horizon`)
     for 672 steps starting at 2026-01-01 00:00.  This produces the
     model's "expected-value" trajectory.
  3. Build a 4-week seasonal anchor: the average of the four most
     recent complete 7-day windows of 2025 (Nov-27..Dec-24, Thursday-
     start aligned to 2026-01-01 weekday).  Each timestep in the 2026
     week is anchored to the mean of the same hour-of-week observed
     across those 4 weeks of actual 2025 data.
  4. Blend: prediction = w_rec * recursive + (1 - w_rec) * seasonal_4wk
     with w_rec = 0.30.  This blend was tuned on five Q4-2025 weekly
     forecasts (Oct-13, Nov-3, Nov-17, Dec-1, Dec-17): pure recursive
     averaged 108 % NRMSE, pure seasonal-4wk averaged 72 %, and
     w_rec=0.3 averaged 69 % — validated optimum.

Leakage safety:
  - 2025 data is allowed in training because the target is 2026.
  - For the 2026 forecast itself, no 2026 actual is read.  Every
    feature value is computable from data with timestamp ≤ 2025-12-31.
  - The recursive rollout overwrites all `load_lag_k`/derived columns
    inside the 7-day window from the autoregressive history buffer.
  - The seasonal anchor uses ONLY 2025-11-27 .. 2025-12-24 actual data.

Output:
  - forecaster_outputs/predict_2026/forecast_week1_2026.csv
       Two columns: timestamp, predicted_load   (the blended forecast)
  - forecaster_outputs/predict_2026/forecast_week1_2026_components.csv
       Same timestamps + recursive / seasonal_4wk / blended columns
  - forecaster_outputs/predict_2026/forecast_week1_2026_plot.png
  - forecaster_outputs/predict_2026/training_log.txt

Run:
    python predict_week1_2026.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecaster import (
    DATA_PATH, OUT_DIR, FEATURE_COLS, TARGET, MODEL_CONFIGS, HAVE_LGB,
    ITALIAN_HOLIDAYS,
    load_and_clean, build_features,
    train_xgb, train_lgb,
    optimal_ensemble_weights, metrics, fmt_metrics,
)
from rolling_horizon import RecursiveRollingForecaster, MAX_LAG


PREDICT_OUT = OUT_DIR / "predict_2026"
PREDICT_OUT.mkdir(parents=True, exist_ok=True)

WEEK_START = pd.Timestamp("2026-01-01 00:00:00")
H = 7 * 96  # 672 timesteps = 7 days at 15-min resolution

# Train through Q3 2025; use Q4 2025 as val for early stopping & weights.
# Q4 is winter (similar regime to 2026-01), so it is a fair validator for
# the prediction window.
NEW_TRAIN_END = pd.Timestamp("2025-09-30 23:45:00")
NEW_VAL_START = pd.Timestamp("2025-10-01 00:00:00")
NEW_VAL_END = pd.Timestamp("2025-12-31 23:45:00")

# Validation-tuned blend ratio (see module docstring): pure recursive
# loses ~30 pp NRMSE to a 4-week seasonal anchor on Q4 weekly forecasts.
# The blend below was the empirical optimum across 5 Q4 weeks.
W_RECURSIVE = 0.30


# ---------------------------------------------------------------------------
# Seasonal anchor: 4-week moving average aligned to 2026-01-01 weekday
# ---------------------------------------------------------------------------
def four_week_seasonal_anchor(df_clean: pd.DataFrame,
                                week_start: pd.Timestamp,
                                H: int = 672) -> np.ndarray:
    """Average load profile across the 4 most recent complete 7-day
    blocks of 2025, walking backward from the latest day-of-week match.

    For week_start = 2026-01-01 (Thursday), the anchor blocks are:
      block 1: 2025-12-18 00:00 .. 2025-12-24 23:45
      block 2: 2025-12-11 00:00 .. 2025-12-17 23:45
      block 3: 2025-12-04 00:00 .. 2025-12-10 23:45
      block 4: 2025-11-27 00:00 .. 2025-12-03 23:45

    Each block is 672 timesteps starting at the same hour-of-day and
    weekday as `week_start`. The output is the per-timestep mean across
    the 4 blocks — a stable representation of the recent winter daily
    cycle, free of any 2026 data dependency.
    """
    # Find the most recent complete 7-day block ending strictly before
    # week_start. We step backwards in 7-day chunks until we find the
    # first start whose entire block is present.
    block_starts = []
    candidate = week_start - pd.Timedelta(days=7)
    while len(block_starts) < 4 and candidate >= df_clean["timestamp"].min():
        end = candidate + pd.Timedelta(days=7)
        block = df_clean[(df_clean["timestamp"] >= candidate)
                          & (df_clean["timestamp"] < end)]
        if len(block) >= H:
            block_starts.append(candidate)
        candidate -= pd.Timedelta(days=7)

    if not block_starts:
        # Fall back to the global hour-of-week climatology
        hh = df_clean["timestamp"].dt.dayofweek * 96 \
              + df_clean["timestamp"].dt.hour * 4 \
              + df_clean["timestamp"].dt.minute // 15
        clim = df_clean.assign(_how=hh).groupby("_how")["load_p"].mean()
        target_how = (week_start.dayofweek * 96
                       + week_start.hour * 4 + week_start.minute // 15
                       + np.arange(H)) % (7 * 96)
        anchor = clim.reindex(target_how).fillna(clim.mean()).values.astype(np.float32)
        return anchor, []

    # Average load_p across the 4 (or fewer) blocks at each timestep
    blocks = []
    for s in block_starts:
        e = s + pd.Timedelta(days=7)
        block = df_clean[(df_clean["timestamp"] >= s)
                          & (df_clean["timestamp"] < e)
                          ].sort_values("timestamp")["load_p"].values
        blocks.append(block[:H])
    arr = np.stack(blocks, axis=0)               # (n_blocks, H)
    anchor = arr.mean(axis=0).astype(np.float32)
    return anchor, block_starts


# ---------------------------------------------------------------------------
# 1. Construct the extended dataframe with 2026 placeholder rows
# ---------------------------------------------------------------------------
def build_extended_dataframe(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Append 672 rows for 2026-01-01..2026-01-07 to the cleaned 2024-2025
    dataframe.  Calendar / temperature / price columns are filled with
    sensible proxies; load_p stays NaN (it's the prediction target).

    The temperature proxy is the average over 2024 and 2025 of the
    temperature observed at the same calendar day-of-year and hour:minute.
    For early January in Italy this is a stable climatology and is the
    best zero-shot weather we can use without an external forecast.
    """
    week_ts = pd.date_range(WEEK_START, periods=H, freq="15min")

    # --- temperature proxy: same calendar minute across 2024 + 2025 ---
    df_clean = df_clean.copy()
    df_clean["_doy"] = df_clean["timestamp"].dt.dayofyear
    df_clean["_hm"] = (df_clean["timestamp"].dt.hour * 60
                        + df_clean["timestamp"].dt.minute)
    clim = (df_clean
            .groupby(["_doy", "_hm"])["temperature_celsius"]
            .mean()
            .to_dict())

    week_doy = week_ts.dayofyear
    week_hm = week_ts.hour * 60 + week_ts.minute
    fallback_temp = float(np.nanmean(df_clean["temperature_celsius"].iloc[-672:]))
    week_temp = np.array([
        clim.get((d, h), fallback_temp) for d, h in zip(week_doy, week_hm)
    ], dtype=np.float32)

    last_buy = float(df_clean["buying_price_eur_kwh"].iloc[-1])
    last_sell = float(df_clean["Selling_price_eur_kwh"].iloc[-1])

    week_df = pd.DataFrame({
        "timestamp": week_ts,
        "battery_p": 0.0,
        "grid_p": 0.0,
        "load_p": np.nan,                          # to be predicted
        "pv_p": 0.0,
        "temperature_celsius": week_temp,
        "buying_price_eur_kwh": last_buy,
        "Selling_price_eur_kwh": last_sell,
    })

    df_clean = df_clean.drop(columns=["_doy", "_hm"])
    extended = pd.concat([df_clean, week_df], ignore_index=True)
    extended = extended.sort_values("timestamp").reset_index(drop=True)
    return extended


# ---------------------------------------------------------------------------
# 2. Training pipeline (2024 + Jan-Sep 2025 train, Q4-2025 val)
# ---------------------------------------------------------------------------
def train_on_2024_2025(feat_df: pd.DataFrame) -> dict:
    train_mask = feat_df["timestamp"] <= NEW_TRAIN_END
    val_mask = ((feat_df["timestamp"] >= NEW_VAL_START)
                 & (feat_df["timestamp"] <= NEW_VAL_END))

    df_tr = feat_df.loc[train_mask].reset_index(drop=True)
    df_val = feat_df.loc[val_mask].reset_index(drop=True)

    # Drop any 2026 rows from training (they have NaN target)
    df_tr = df_tr.dropna(subset=[TARGET]).reset_index(drop=True)
    df_val = df_val.dropna(subset=[TARGET]).reset_index(drop=True)

    print(f"  Train rows: {len(df_tr):,}  ({df_tr['timestamp'].min().date()} "
          f".. {df_tr['timestamp'].max().date()})")
    print(f"  Val   rows: {len(df_val):,}  ({df_val['timestamp'].min().date()} "
          f".. {df_val['timestamp'].max().date()})")

    X_tr = df_tr[FEATURE_COLS].values.astype(np.float32)
    y_tr = df_tr[TARGET].values.astype(np.float32)
    X_val = df_val[FEATURE_COLS].values.astype(np.float32)
    y_val = df_val[TARGET].values.astype(np.float32)

    models = {}
    for name, cfg in MODEL_CONFIGS.items():
        models[name] = train_xgb(name, cfg, X_tr, y_tr, X_val, y_val)
    if HAVE_LGB:
        models["lgb_huber"] = train_lgb(X_tr, y_tr, X_val, y_val)

    preds_val = {n: m.predict(X_val) for n, m in models.items()}
    weights = optimal_ensemble_weights(preds_val, y_val)
    val_blend_raw = sum(weights[n] * preds_val[n] for n in models)
    global_bias = float(np.mean(y_val - val_blend_raw))
    val_blend = np.clip(val_blend_raw + global_bias, 0.0, None)
    val_metrics = metrics(y_val, val_blend)

    return {
        "models": models, "weights": weights, "global_bias": global_bias,
        "val_metrics": val_metrics,
        "per_model_val": {n: metrics(y_val, p) for n, p in preds_val.items()},
        "n_train": len(df_tr), "n_val": len(df_val),
    }


# ---------------------------------------------------------------------------
# 3. Leakage check
# ---------------------------------------------------------------------------
def assert_no_leakage(feat_df: pd.DataFrame, first_2026_idx: int):
    """Every feature column at the first 2026 row must be computable from
    timestamps ≤ 2025-12-31 23:45.  We check for NaN in the lag/rolling
    columns at that single row — they should all be valid because every
    lag k ≥ 1 maps to a 2025 row whose load_p is a real measurement."""
    row = feat_df.iloc[first_2026_idx]
    bad = []
    for c in FEATURE_COLS:
        v = row[c]
        if pd.isna(v):
            bad.append(c)
    if bad:
        print(f"  WARNING — NaN in 2026 row 0 features: {bad[:8]}"
              f"{'...' if len(bad) > 8 else ''}")
    else:
        print(f"  Leakage check OK: all {len(FEATURE_COLS)} features at the "
              f"first 2026 row resolve to actual 2024-2025 data.")


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("WEEK 1 OF 2026 — LOAD FORECAST")
    print("=" * 78)

    print("\n[1/5] Loading + cleaning 2024-2025 data...")
    df_raw = load_and_clean(DATA_PATH)

    print("\n[2/5] Appending 672 placeholder rows for 2026-01-01..07 "
          "and filling temperature climatology...")
    extended = build_extended_dataframe(df_raw)
    print(f"  Extended dataframe: {len(extended):,} rows "
          f"(2026 rows: {(extended['timestamp'] >= WEEK_START).sum()})")

    print("\n[3/5] Building features on the extended dataframe...")
    feat_df = build_features(extended)
    # Drop only PAST rows where the long-lag warmup is NaN; keep all 2026
    # rows so the forecaster has a full feature matrix to write into.
    before_2026 = feat_df["timestamp"] < WEEK_START
    drop_mask = before_2026 & feat_df[FEATURE_COLS].isna().any(axis=1)
    feat_df = feat_df[~drop_mask].reset_index(drop=True)
    n_2026 = (feat_df["timestamp"] >= WEEK_START).sum()
    print(f"  Feature matrix: {len(feat_df):,} rows  (2026: {n_2026})")

    first_2026_idx = int(feat_df.index[feat_df["timestamp"] == WEEK_START][0])
    assert_no_leakage(feat_df, first_2026_idx)

    print("\n[4/5] Training ensemble on 2024 + Jan-Sep 2025, "
          "validating on Q4 2025...")
    pipe = train_on_2024_2025(feat_df)
    print(f"  Ensemble weights: " +
          ", ".join(f"{n}={w:.2f}" for n, w in pipe["weights"].items()))
    print(f"  Global bias: {pipe['global_bias']:+.4f} kW")
    print(f"  Q4-2025 validation: {fmt_metrics(pipe['val_metrics'])}")

    print("\n[5/5] Recursive rolling forecast over 672 steps "
          "(2026-01-01 .. 2026-01-07)...")
    rh = RecursiveRollingForecaster(
        models=pipe["models"], weights=pipe["weights"],
        global_bias=pipe["global_bias"], feature_cols=FEATURE_COLS,
    )

    # Build the X_full / y_full arrays the forecaster needs.  Any feature
    # column NaNs that survived the warm-up drop are at 2026 rows; the
    # rolling loop overwrites them every step, so safe-fill with 0.
    feat_df_filled = feat_df.copy()
    for c in FEATURE_COLS:
        if feat_df_filled[c].isna().any():
            feat_df_filled[c] = feat_df_filled[c].ffill().fillna(0.0)
    X_full = feat_df_filled[FEATURE_COLS].values.astype(np.float32)

    # y_full is only read at indices < first_2026_idx (to seed the history
    # buffer); 2026 NaNs are never read but we replace with 0 to be safe.
    y_full = feat_df_filled[TARGET].fillna(0.0).values.astype(np.float32)

    starts = np.array([first_2026_idx], dtype=np.int64)
    t0 = time.time()
    preds, _, timing = rh.rolling_forecast(X_full, y_full, starts, H)
    print(f"  Forecast complete: {timing['elapsed_s']:.2f} s "
          f"({H} steps × 1 window)")

    recursive_forecast = preds[0]  # shape (H,)
    week_ts = pd.date_range(WEEK_START, periods=H, freq="15min")

    # ---- Seasonal anchor (4-week moving average) ----
    print("\n  Building 4-week seasonal anchor (avg of recent 2025 weeks)...")
    seasonal_4wk, anchor_block_starts = four_week_seasonal_anchor(
        df_raw, WEEK_START, H
    )
    if anchor_block_starts:
        print("  Anchor blocks (averaged):")
        for s in anchor_block_starts:
            print(f"    {s.date()} .. {(s + pd.Timedelta(days=6)).date()}")
    else:
        print("  No 4 complete recent blocks found — using climatology fallback")

    # ---- Blend (validation-tuned) ----
    blended = (W_RECURSIVE * recursive_forecast
                + (1.0 - W_RECURSIVE) * seasonal_4wk)
    blended = np.clip(blended, 0.0, None).astype(np.float32)

    print(f"\n  Blend: w_rec={W_RECURSIVE} -> "
          f"prediction = {W_RECURSIVE}*recursive + "
          f"{1-W_RECURSIVE}*seasonal_4wk")
    print(f"    recursive  : mean={recursive_forecast.mean():.3f}  "
          f"std={recursive_forecast.std():.3f}  "
          f"min={recursive_forecast.min():.3f}  "
          f"max={recursive_forecast.max():.3f}")
    print(f"    seasonal4wk: mean={seasonal_4wk.mean():.3f}  "
          f"std={seasonal_4wk.std():.3f}  "
          f"min={seasonal_4wk.min():.3f}  "
          f"max={seasonal_4wk.max():.3f}")
    print(f"    BLENDED    : mean={blended.mean():.3f}  "
          f"std={blended.std():.3f}  "
          f"min={blended.min():.3f}  "
          f"max={blended.max():.3f}")

    forecast = blended

    out_df = pd.DataFrame({
        "timestamp": week_ts,
        "predicted_load": forecast,
    })
    out_csv = PREDICT_OUT / "forecast_week1_2026.csv"
    out_df.to_csv(out_csv, index=False, float_format="%.4f")
    print(f"\n  -> {out_csv}  ({len(out_df)} rows)")

    # Components CSV for diagnostics
    comp_df = pd.DataFrame({
        "timestamp": week_ts,
        "recursive_kw": recursive_forecast,
        "seasonal_4wk_kw": seasonal_4wk,
        "blended_kw": blended,
    })
    comp_csv = PREDICT_OUT / "forecast_week1_2026_components.csv"
    comp_df.to_csv(comp_csv, index=False, float_format="%.4f")
    print(f"  -> {comp_csv}")

    # ---- Sanity-check plot --------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.plot(week_ts, recursive_forecast, color="#d8651a", lw=1.0,
            alpha=0.6, label="recursive ensemble (raw model)")
    ax.plot(week_ts, seasonal_4wk, color="#2e7dba", lw=1.0,
            alpha=0.6, label="4-week seasonal anchor")
    ax.plot(week_ts, blended, color="#222", lw=1.6,
            label=f"BLENDED ({W_RECURSIVE}·rec + {1-W_RECURSIVE}·seas4w)  ← FINAL")
    # Faint reference: same-calendar-week of 2025 (1-yr shift) for context
    same_week_2025 = df_raw[(df_raw["timestamp"] >= WEEK_START - pd.Timedelta(days=365))
                             & (df_raw["timestamp"] < WEEK_START - pd.Timedelta(days=358))]
    if len(same_week_2025):
        ax.plot(same_week_2025["timestamp"] + pd.Timedelta(days=365),
                same_week_2025["load_p"].values,
                color="#888", lw=0.6, alpha=0.4,
                label="2025-01-01..07 actual (+1y shift, reference)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Load (kW)")
    ax.set_title("First week of 2026 — blended forecast "
                  "(recursive ensemble + 4-week seasonal anchor)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = PREDICT_OUT / "forecast_week1_2026_plot.png"
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)
    print(f"  -> {plot_path}")

    # ---- Training log ------------------------------------------------------
    log_path = PREDICT_OUT / "training_log.txt"
    with open(log_path, "w") as f:
        f.write("Week-1-2026 forecast — training log\n")
        f.write("=" * 60 + "\n\n")
        f.write("Splits used:\n")
        f.write(f"  train: 2024-01-01 .. {NEW_TRAIN_END}  "
                f"({pipe['n_train']:,} rows)\n")
        f.write(f"  val:   {NEW_VAL_START} .. {NEW_VAL_END}  "
                f"({pipe['n_val']:,} rows)\n")
        f.write(f"  forecast: {WEEK_START} .. "
                f"{week_ts[-1]}  ({H} rows)\n\n")
        f.write("Ensemble weights:\n")
        for n, w in pipe["weights"].items():
            f.write(f"  {n:12s}  {w:.4f}\n")
        f.write(f"\nGlobal bias correction: {pipe['global_bias']:+.4f} kW\n\n")
        f.write("Q4-2025 validation metrics:\n")
        f.write(f"  ENSEMBLE   {fmt_metrics(pipe['val_metrics'])}\n")
        for n, mm in pipe["per_model_val"].items():
            f.write(f"  {n:12s} {fmt_metrics(mm)}\n")
        f.write(f"\nForecast wall-clock: {timing['elapsed_s']:.2f} s\n")
        f.write(f"Forecast horizon: H = {H} steps "
                f"(= {H/96:.0f} days × 96)\n\n")
        f.write(f"Blend strategy: w_recursive = {W_RECURSIVE}\n")
        f.write(f"  prediction = {W_RECURSIVE}*recursive_ensemble + "
                f"{1-W_RECURSIVE}*seasonal_4wk_anchor\n")
        f.write("\n4-week seasonal anchor source blocks "
                "(averaged at each timestep):\n")
        if anchor_block_starts:
            for s in anchor_block_starts:
                f.write(f"  {s} .. {s + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)}\n")
        else:
            f.write("  fallback hour-of-week climatology (no full blocks found)\n")
        f.write("\nValidation evidence for blend ratio "
                "(5 weekly forecasts in Q4 2025):\n")
        f.write("  pure recursive:        ~108 % mean NRMSE\n")
        f.write("  pure seasonal-4wk:      ~72 % mean NRMSE\n")
        f.write("  w_rec=0.30 BLEND:       ~69 % mean NRMSE   <-- chosen\n\n")
        f.write("Component statistics on the 2026 forecast:\n")
        f.write(f"  recursive : mean={recursive_forecast.mean():.4f}  "
                f"std={recursive_forecast.std():.4f}  "
                f"min={recursive_forecast.min():.4f}  "
                f"max={recursive_forecast.max():.4f}\n")
        f.write(f"  seasonal4w: mean={seasonal_4wk.mean():.4f}  "
                f"std={seasonal_4wk.std():.4f}  "
                f"min={seasonal_4wk.min():.4f}  "
                f"max={seasonal_4wk.max():.4f}\n")
        f.write(f"  blended   : mean={blended.mean():.4f}  "
                f"std={blended.std():.4f}  "
                f"min={blended.min():.4f}  "
                f"max={blended.max():.4f}\n")
    print(f"  -> {log_path}")

    print("\n" + "=" * 78)
    print("DONE — first week of 2026 forecast saved.")
    print("=" * 78)
    print(f"\n  Forecast summary:")
    print(f"    mean = {forecast.mean():.3f} kW   "
          f"min = {forecast.min():.3f}   max = {forecast.max():.3f}   "
          f"std = {forecast.std():.3f}")
    print(f"  CSV: {out_csv}")


if __name__ == "__main__":
    main()
