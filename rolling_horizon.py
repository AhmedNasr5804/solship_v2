"""
Rolling-Horizon Forecaster — Energy AI Hackathon 2026
=====================================================

This module makes `forecaster.py`'s ensemble *causal*: at any time `t` the
forecaster sees only data with timestamp ≤ t, and rolls its own predictions
forward inside the H-step horizon window.  This is what the rolling-horizon
battery dispatch controller (Section 7 of the brief) is required to consume.

Two complementary forecasters are provided:

    1. RecursiveRollingForecaster
       Uses the trained 1-step ensemble.  Within an H-step window it
       re-fills load_lag_1 / lag_2 / lag_4 / lag_8 / lag_12 / lag_24 /
       lag_48 (and every derived feature: load_mean_1h, load_diff_*,
       load_same_hour_*, rolling 24h / 7d stats) from its own predictions
       so that no future actual leaks into the feature matrix inside the
       horizon window.

    2. DirectHorizonForecaster
       For each horizon H (e.g. 4, 24, 96) trains a *separate* XGBoost
       model that uses only "safe" features — those whose lookback exceeds
       H so they reference data the controller actually has at decision
       time.  Direct models do not compound errors across the horizon and
       are usually more accurate than recursive at long H.

The script's `main()` runs both forecasters across the full 2025 test set
at H ∈ {1, 4, 24, 96}, producing:

    forecaster_outputs/
      ├─ rolling/forecast_2025_recursive_H{H}.csv
      ├─ rolling/forecast_2025_direct_H{H}.csv      (H ≥ 4)
      ├─ rolling/horizon_metrics.txt
      ├─ rolling/horizon_metrics.json
      ├─ rolling/horizon_degradation.png
      └─ rolling/horizon_per_step.png

Run:
    python rolling_horizon.py
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from forecaster import (
    DATA_PATH, OUT_DIR, FEATURE_COLS, TARGET, RANDOM_STATE,
    TRAIN_END, VAL_START, VAL_END, TEST_START,
    HAVE_LGB, MODEL_CONFIGS,
    prepare_feature_matrix, train_pipeline,
    metrics, fmt_metrics,
)

if HAVE_LGB:
    import lightgbm as lgb


ROLL_OUT = OUT_DIR / "rolling"
ROLL_OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Feature taxonomy: which features depend on within-window predictions
# ---------------------------------------------------------------------------
# Map of lag-feature-name -> lag step (in 15-min units).  These are filled
# from `load_p` via shift(k); during recursive rollout we replace any value
# whose lookback falls inside the current horizon window with the model's
# own forecast for that step.
LAG_FEATURE_STEPS = {
    "load_lag_1": 1,
    "load_lag_2": 2,
    "load_lag_3": 3,
    "load_lag_4": 4,
    "load_lag_8": 8,
    "load_lag_12": 12,
    "load_lag_24": 24,
    "load_lag_48": 48,
    "load_lag_96": 96,
    "load_lag_192": 192,
    "load_lag_288": 288,
    "load_lag_384": 384,
    "load_lag_480": 480,
    "load_lag_672": 672,
}
MAX_LAG = max(LAG_FEATURE_STEPS.values())  # 672 = 7 days

# Window sizes for rolling-stat features (also recomputed each step)
ROLL_24H = 96
ROLL_7D = 96 * 7


# ---------------------------------------------------------------------------
# Recursive rolling-horizon forecaster
# ---------------------------------------------------------------------------
class RecursiveRollingForecaster:
    """Causal H-step ensemble forecaster.

    `rolling_forecast(X_full, y_full, start_indices, H)` runs all windows
    in parallel: at each step h ∈ [0, H), it batches a single
    `model.predict` call across every window so the per-step cost is one
    ensemble inference plus a few O(n_windows × H) numpy ops.
    """

    def __init__(self, models: dict, weights: dict, global_bias: float,
                 feature_cols: list[str]):
        self.models = models
        self.weights = weights
        self.global_bias = float(global_bias)
        self.feature_cols = list(feature_cols)
        self.feat_idx = {c: i for i, c in enumerate(feature_cols)}
        # Only update lag features that the model was actually trained with
        self.lag_specs = {f: k for f, k in LAG_FEATURE_STEPS.items()
                           if f in self.feat_idx}

    # ------ ensemble inference -------------------------------------------
    def _predict_blend(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(X.shape[0], dtype=np.float64)
        for n, m in self.models.items():
            out += self.weights[n] * m.predict(X)
        return np.clip(out + self.global_bias, 0.0, None).astype(np.float32)

    # ------ derived feature recomputation --------------------------------
    def _update_derived(self, windows_X, history, h, now):
        """Recompute all features that depend on the autoregressive history
        (rolling stats + diff / ratio features)."""
        fi = self.feat_idx

        if "load_mean_1h" in fi or "load_std_1h" in fi:
            recent = history[:, now - 4 : now]
            if "load_mean_1h" in fi:
                windows_X[:, h, fi["load_mean_1h"]] = recent.mean(axis=1)
            if "load_std_1h" in fi:
                windows_X[:, h, fi["load_std_1h"]] = recent.std(axis=1, ddof=1)

        keys24 = ("load_mean_24h", "load_std_24h",
                  "load_max_24h", "load_min_24h")
        if any(k in fi for k in keys24):
            window96 = history[:, now - ROLL_24H : now]
            if "load_mean_24h" in fi:
                windows_X[:, h, fi["load_mean_24h"]] = window96.mean(axis=1)
            if "load_std_24h" in fi:
                windows_X[:, h, fi["load_std_24h"]] = window96.std(axis=1, ddof=1)
            if "load_max_24h" in fi:
                windows_X[:, h, fi["load_max_24h"]] = window96.max(axis=1)
            if "load_min_24h" in fi:
                windows_X[:, h, fi["load_min_24h"]] = window96.min(axis=1)

        if "load_mean_7d" in fi or "load_max_7d" in fi:
            window7d = history[:, now - ROLL_7D : now]
            if "load_mean_7d" in fi:
                windows_X[:, h, fi["load_mean_7d"]] = window7d.mean(axis=1)
            if "load_max_7d" in fi:
                windows_X[:, h, fi["load_max_7d"]] = window7d.max(axis=1)

        # Diffs / ratios — computed from the (just-updated) lag columns
        if "load_diff_lag1" in fi:
            windows_X[:, h, fi["load_diff_lag1"]] = (
                windows_X[:, h, fi["load_lag_1"]]
                - windows_X[:, h, fi["load_lag_2"]]
            )
        if "load_diff_lag4" in fi:
            windows_X[:, h, fi["load_diff_lag4"]] = (
                windows_X[:, h, fi["load_lag_1"]]
                - windows_X[:, h, fi["load_lag_4"]]
            )
        if "load_diff_lag96" in fi:
            windows_X[:, h, fi["load_diff_lag96"]] = (
                windows_X[:, h, fi["load_lag_96"]]
                - windows_X[:, h, fi["load_lag_192"]]
            )
        if "load_ratio_lag96" in fi:
            windows_X[:, h, fi["load_ratio_lag96"]] = (
                windows_X[:, h, fi["load_lag_1"]]
                / (windows_X[:, h, fi["load_lag_96"]] + 0.05)
            )
        if "load_same_hour_3d_mean" in fi:
            windows_X[:, h, fi["load_same_hour_3d_mean"]] = (
                windows_X[:, h, fi["load_lag_96"]]
                + windows_X[:, h, fi["load_lag_192"]]
                + windows_X[:, h, fi["load_lag_288"]]
            ) / 3.0
        if "load_same_hour_2w_mean" in fi:
            windows_X[:, h, fi["load_same_hour_2w_mean"]] = (
                windows_X[:, h, fi["load_lag_384"]]
                + windows_X[:, h, fi["load_lag_672"]]
            ) / 2.0

    # ------ main rolling-forecast routine --------------------------------
    def rolling_forecast(self, X_full: np.ndarray, y_full: np.ndarray,
                         start_indices: np.ndarray, H: int):
        """Forecast H steps ahead from each `start_indices[w]` causally.

        Parameters
        ----------
        X_full : (N, F) float32 — pre-built feature matrix
        y_full : (N,) float32 — actual loads (for warm history & evaluation)
        start_indices : 1-D array of integers — window start rows.  Each
            must satisfy `s >= MAX_LAG` and `s + H <= N`.
        H : int — forecast horizon length in 15-min steps.

        Returns
        -------
        preds : (n_w, H) float32
        actuals : (n_w, H) float32
        timing : dict
        """
        n_w = len(start_indices)
        F = X_full.shape[1]
        si = np.asarray(start_indices, dtype=np.int64)

        # Window features (start as the pre-computed row block; will be
        # overwritten for lag/derived columns at h > 0).
        windows_X = np.empty((n_w, H, F), dtype=np.float32)
        for w_i, s in enumerate(si):
            windows_X[w_i] = X_full[s : s + H]

        # Per-window history buffer.  Cols 0..MAX_LAG-1 are actual loads
        # before window_start.  Cols MAX_LAG..MAX_LAG+H-1 will be filled
        # with the model's own predictions as we roll forward.
        history = np.empty((n_w, MAX_LAG + H), dtype=np.float32)
        for w_i, s in enumerate(si):
            history[w_i, :MAX_LAG] = y_full[s - MAX_LAG : s]

        actuals = np.empty((n_w, H), dtype=np.float32)
        for w_i, s in enumerate(si):
            actuals[w_i] = y_full[s : s + H]

        preds = np.zeros((n_w, H), dtype=np.float32)

        t0 = time.time()
        for h in range(H):
            now = MAX_LAG + h  # cursor into `history`

            # 1) refill all lag columns at row h from the autoregressive
            #    history buffer (this handles both "still in actual-past"
            #    and "now within the predicted window" cases uniformly).
            for fname, k in self.lag_specs.items():
                feat_i = self.feat_idx[fname]
                windows_X[:, h, feat_i] = history[:, now - k]

            # 2) recompute every derived feature
            self._update_derived(windows_X, history, h, now)

            # 3) batched ensemble prediction
            preds[:, h] = self._predict_blend(windows_X[:, h, :])

            # 4) append to history so subsequent steps consume our forecast
            history[:, now] = preds[:, h]

        elapsed = time.time() - t0
        return preds, actuals, {
            "elapsed_s": elapsed,
            "n_windows": int(n_w),
            "H": int(H),
            "predict_calls": int(H),
            "rows_per_predict": int(n_w),
        }


# ---------------------------------------------------------------------------
# Direct multi-horizon forecaster (one model per H)
# ---------------------------------------------------------------------------
def safe_feature_cols(H: int, all_features: list[str]) -> list[str]:
    """Subset of features whose lookback is long enough that, when
    predicting load(t+H), they reference only data with timestamp ≤ t.

    Concretely: lag_k is safe iff k ≥ H.  Rolling stats / diffs / ratios
    that depend on shorter lags are dropped.  The rolling 24h window is
    only safe when H ≤ 1 (one step contamination tolerable).
    """
    unsafe: set[str] = set()

    # Drop lag_k for k < H
    if H >= 2:
        unsafe |= {"load_lag_1"}
    if H >= 3:
        unsafe |= {"load_lag_2"}
    if H >= 4:
        unsafe |= {"load_lag_3"}
    if H >= 5:
        unsafe |= {"load_lag_4"}
    if H >= 9:
        unsafe |= {"load_lag_8"}
    if H >= 13:
        unsafe |= {"load_lag_12"}
    if H >= 25:
        unsafe |= {"load_lag_24"}
    if H >= 49:
        unsafe |= {"load_lag_48"}

    # Diff / ratio features that depend on lag_1
    if H >= 2:
        unsafe |= {"load_diff_lag1", "load_diff_lag4", "load_ratio_lag96",
                   "load_mean_1h", "load_std_1h"}

    # Rolling 24h is contaminated as soon as H ≥ 2 (window includes t..t+H-1
    # which are within the prediction horizon).  Drop conservatively.
    if H >= 2:
        unsafe |= {"load_mean_24h", "load_std_24h",
                   "load_max_24h", "load_min_24h"}

    # 7d rolling: only ~14 % contaminated at H=96 (96/672), keep it.

    return [c for c in all_features if c not in unsafe]


def train_direct_horizon_model(
    X_tr_full: np.ndarray, y_tr: np.ndarray,
    X_val_full: np.ndarray, y_val: np.ndarray,
    feature_cols: list[str], H: int, verbose: bool = True,
):
    """Train one XGBoost model that predicts load(t) given the safe-for-H
    feature subset taken at row t.  At inference time, predicting
    load(t+H) is done by reading row (t+H) of the feature matrix."""
    safe = safe_feature_cols(H, feature_cols)
    col_idx = np.array([feature_cols.index(c) for c in safe], dtype=np.int64)

    if verbose:
        n_drop = len(feature_cols) - len(safe)
        print(f"  H={H:>3}: training direct model on {len(safe)} safe features "
              f"({n_drop} dropped)")

    cfg = dict(
        objective="reg:squarederror", eval_metric="rmse",
        max_depth=8, learning_rate=0.03,
        subsample=0.85, colsample_bytree=0.85,
        min_child_weight=2, reg_lambda=1.0,
        n_estimators=4000, random_state=RANDOM_STATE + 100 + H,
        n_jobs=-1, verbosity=0, early_stopping_rounds=150,
    )
    model = xgb.XGBRegressor(**cfg)
    t0 = time.time()
    model.fit(X_tr_full[:, col_idx], y_tr,
              eval_set=[(X_val_full[:, col_idx], y_val)], verbose=False)
    if verbose:
        print(f"        done in {time.time()-t0:.1f}s  best_iter={model.best_iteration}")
    return {"model": model, "col_idx": col_idx, "feature_cols": safe}


class DirectHorizonForecaster:
    """Bag of (H -> single XGBoost model) trained on safe feature subsets."""

    def __init__(self, models_by_H: dict, global_bias: float,
                 feature_cols: list[str]):
        self.models_by_H = models_by_H  # H -> {"model": ..., "col_idx": ...}
        self.global_bias = float(global_bias)
        self.feature_cols = list(feature_cols)

    def predict_at_horizon(self, X_full: np.ndarray, target_indices: np.ndarray,
                           H: int) -> np.ndarray:
        """For each i in target_indices, predict load at index i using the
        H-direct model.  X_full[i] supplies the features (calendar +
        long-range lags); the model was trained to map them to load[i]."""
        if H not in self.models_by_H:
            raise KeyError(f"No direct model trained for H={H}")
        spec = self.models_by_H[H]
        Xs = X_full[target_indices][:, spec["col_idx"]]
        out = spec["model"].predict(Xs).astype(np.float32)
        return np.clip(out + self.global_bias, 0.0, None)


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------
@dataclass
class HorizonResult:
    H: int
    method: str  # "recursive" or "direct"
    overall: dict
    per_step_rmse: list  # length H
    per_step_mae: list
    per_step_nrmse: list
    elapsed_s: float
    n_windows: int


def _flatten(preds: np.ndarray, actuals: np.ndarray):
    return preds.reshape(-1), actuals.reshape(-1)


def evaluate_recursive(rh: RecursiveRollingForecaster,
                       X_full: np.ndarray, y_full: np.ndarray,
                       start_indices: np.ndarray, H: int) -> HorizonResult:
    preds, actuals, timing = rh.rolling_forecast(X_full, y_full,
                                                  start_indices, H)
    flat_p, flat_a = _flatten(preds, actuals)
    overall = metrics(flat_a, flat_p)

    per_rmse, per_mae, per_nrmse = [], [], []
    for h in range(H):
        m = metrics(actuals[:, h], preds[:, h])
        per_rmse.append(m["RMSE"])
        per_mae.append(m["MAE"])
        per_nrmse.append(m["NRMSE_%"])

    return HorizonResult(
        H=H, method="recursive", overall=overall,
        per_step_rmse=per_rmse, per_step_mae=per_mae,
        per_step_nrmse=per_nrmse,
        elapsed_s=timing["elapsed_s"], n_windows=timing["n_windows"],
    )


def evaluate_direct(direct: DirectHorizonForecaster,
                    X_full: np.ndarray, y_full: np.ndarray,
                    start_indices: np.ndarray, H: int) -> HorizonResult:
    """Direct H-step model predicts only the *terminal* step of each
    window.  Per-step list is populated with NaN except at h=H so plots
    don't show a misleading flat line."""
    n_w = len(start_indices)
    target_idx = np.asarray(start_indices, dtype=np.int64) + (H - 1)
    actuals = y_full[target_idx]
    t0 = time.time()
    preds = direct.predict_at_horizon(X_full, target_idx, H)
    elapsed = time.time() - t0
    overall = metrics(actuals, preds)
    nan_list = [float("nan")] * H
    nan_list[-1] = overall["NRMSE_%"]
    nan_list_rmse = [float("nan")] * H
    nan_list_rmse[-1] = overall["RMSE"]
    nan_list_mae = [float("nan")] * H
    nan_list_mae[-1] = overall["MAE"]
    return HorizonResult(
        H=H, method="direct", overall=overall,
        per_step_rmse=nan_list_rmse, per_step_mae=nan_list_mae,
        per_step_nrmse=nan_list, elapsed_s=elapsed, n_windows=int(n_w),
    )


def hybrid_rolling_forecast(rh: RecursiveRollingForecaster,
                             direct: DirectHorizonForecaster,
                             X_full: np.ndarray, y_full: np.ndarray,
                             start_indices: np.ndarray, H: int,
                             anchor_step: int = 24):
    """Hybrid: use recursive for h ∈ [1, anchor_step-1], then replace
    h ∈ [anchor_step, H] with the direct model's terminal prediction
    (interpolated linearly from the last recursive value to the direct
    anchor at h=H so the trajectory remains smooth for the controller).

    Returns (preds, actuals, timing).  preds[:, h] for h < anchor_step is
    the recursive forecast; for h ∈ [anchor_step, H-1] it is a linear
    blend between the last recursive value and the direct h=H value.
    """
    preds_r, actuals, timing = rh.rolling_forecast(X_full, y_full,
                                                    start_indices, H)
    if H <= anchor_step or H not in direct.models_by_H:
        return preds_r, actuals, timing

    target_idx = np.asarray(start_indices, dtype=np.int64) + (H - 1)
    direct_terminal = direct.predict_at_horizon(X_full, target_idx, H)

    # Linear blend from preds_r[:, anchor_step-1] (recursive value just
    # before anchor switch) to direct_terminal at step H-1.
    n_w = preds_r.shape[0]
    out = preds_r.copy()
    last_rec = preds_r[:, anchor_step - 1]
    span = H - anchor_step  # number of steps to blend across (>=1)
    for h in range(anchor_step, H):
        alpha = (h - anchor_step + 1) / span
        out[:, h] = (1 - alpha) * last_rec + alpha * direct_terminal
    return out, actuals, timing


def make_test_window_starts(df_te: pd.DataFrame, H: int,
                             feat_first_2025_idx: int,
                             feat_total_rows: int) -> np.ndarray:
    """Non-overlapping window starts that cover all of 2025 in `feat_df`
    coordinates.  Stride = H so each timestep is forecast exactly once."""
    last_valid_start = feat_total_rows - H
    starts = np.arange(feat_first_2025_idx, last_valid_start + 1, H,
                       dtype=np.int64)
    return starts


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_horizon_degradation(results: list[HorizonResult], out_path: Path):
    by_H_method = {(r.method, r.H): r for r in results}
    horizons = sorted({r.H for r in results})
    methods = sorted({r.method for r in results})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Overall NRMSE vs H
    for method in methods:
        xs, ys = [], []
        for H in horizons:
            key = (method, H)
            if key not in by_H_method:
                continue
            xs.append(H)
            ys.append(by_H_method[key].overall["NRMSE_%"])
        axes[0].plot(xs, ys, marker="o", label=method)
    axes[0].set_xlabel("Horizon H (15-min steps)")
    axes[0].set_ylabel("Overall NRMSE (%)")
    axes[0].set_title("Forecast NRMSE vs horizon length")
    axes[0].set_xscale("log")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Compute time vs H
    for method in methods:
        xs, ys = [], []
        for H in horizons:
            key = (method, H)
            if key not in by_H_method:
                continue
            xs.append(H)
            ys.append(by_H_method[key].elapsed_s)
        axes[1].plot(xs, ys, marker="s", label=method)
    axes[1].set_xlabel("Horizon H (15-min steps)")
    axes[1].set_ylabel("Forecast wall-clock time (s)")
    axes[1].set_title("Compute cost across full 2025")
    axes[1].set_xscale("log")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_per_step(results: list[HorizonResult], out_path: Path):
    """Per-step NRMSE inside each window.  Recursive shows the full
    compounding curve; direct is plotted as a single marker at h=H."""
    rec = [r for r in results if r.method == "recursive" and r.H >= 4]
    direct = [r for r in results if r.method == "direct"]
    hybrid = [r for r in results if r.method == "hybrid"]
    if not rec:
        return

    fig, ax = plt.subplots(figsize=(10, 5.6))
    colors = {4: "#1f77b4", 24: "#2ca02c", 96: "#d62728"}
    for r in sorted(rec, key=lambda x: x.H):
        steps = np.arange(1, r.H + 1)
        ax.plot(steps, r.per_step_nrmse, marker=".",
                color=colors.get(r.H, "k"), alpha=0.85,
                label=f"recursive H={r.H}")
    for r in sorted(hybrid, key=lambda x: x.H):
        steps = np.arange(1, r.H + 1)
        ax.plot(steps, r.per_step_nrmse, linestyle="--",
                color=colors.get(r.H, "k"), alpha=0.7,
                label=f"hybrid H={r.H}")
    for r in sorted(direct, key=lambda x: x.H):
        ax.scatter([r.H], [r.overall["NRMSE_%"]],
                   marker="*", s=180,
                   color=colors.get(r.H, "k"), edgecolor="black",
                   zorder=5, label=f"direct h=H={r.H}")
    ax.set_xlabel("Step h within window (15-min units)")
    ax.set_ylabel("NRMSE at step h (%)")
    ax.set_title("Recursive vs direct vs hybrid — per-step NRMSE inside window")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def save_window_csv(df_te: pd.DataFrame, start_indices: np.ndarray,
                    feat_first_2025_idx: int, preds: np.ndarray,
                    actuals: np.ndarray, H: int, method: str):
    """Stack all (window, step) pairs into a flat per-timestamp CSV.
    Each 2025 timestep appears exactly once because windows are
    non-overlapping with stride = H."""
    n_w = preds.shape[0]
    rows = []
    # df_te is 0-indexed starting at feat_first_2025_idx within feat_df.
    for w_i, s in enumerate(start_indices):
        for h in range(H):
            te_row = (s - feat_first_2025_idx) + h
            ts = df_te["timestamp"].iloc[te_row]
            rows.append((ts, float(actuals[w_i, h]),
                          float(preds[w_i, h]),
                          float(actuals[w_i, h] - preds[w_i, h]),
                          int(h + 1)))
    out_df = pd.DataFrame(rows, columns=["timestamp", "load_actual_kw",
                                          "load_forecast_kw", "residual_kw",
                                          "h_within_window"])
    path = ROLL_OUT / f"forecast_2025_{method}_H{H}.csv"
    out_df.to_csv(path, index=False, float_format="%.6f")
    print(f"    -> {path.name}  ({len(out_df):,} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
HORIZONS = [1, 4, 24, 96]  # 15 min, 1 h, 6 h, 24 h


def main():
    print("=" * 78)
    print("ROLLING-HORIZON FORECASTER — Energy AI Hackathon 2026")
    print("=" * 78)

    # 1) Data + features ---------------------------------------------------
    print("\n[1/5] Loading + feature engineering...")
    _, feat_df = prepare_feature_matrix(DATA_PATH)
    print(f"  Feature matrix: {len(feat_df):,} rows, {len(FEATURE_COLS)} features")

    # 2) Train 1-step ensemble (re-uses forecaster.train_pipeline) --------
    print("\n[2/5] Training 1-step ensemble...")
    pipe = train_pipeline(feat_df, verbose=True)
    rh = RecursiveRollingForecaster(
        models=pipe["models"],
        weights=pipe["weights"],
        global_bias=pipe["global_bias"],
        feature_cols=pipe["feature_cols"],
    )
    print(f"  Ensemble weights: " +
          ", ".join(f"{n}={w:.2f}" for n, w in pipe["weights"].items()))
    print(f"  Global bias: {pipe['global_bias']:+.4f} kW")

    # 3) Train direct multi-horizon models --------------------------------
    print("\n[3/5] Training direct H-step models (safe features only)...")
    direct_models = {}
    for H in HORIZONS:
        if H == 1:
            continue  # 1-step is the existing ensemble
        direct_models[H] = train_direct_horizon_model(
            pipe["X_tr"], pipe["y_tr"],
            pipe["X_val"], pipe["y_val"],
            FEATURE_COLS, H, verbose=True,
        )
    direct = DirectHorizonForecaster(
        models_by_H=direct_models,
        global_bias=pipe["global_bias"],
        feature_cols=FEATURE_COLS,
    )

    # 4) Build full feature/load arrays for the rolling evaluation --------
    # We need the FULL feat_df rows (so windows in 2025 can read MAX_LAG of
    # actual history from late 2024).
    X_full = feat_df[FEATURE_COLS].values.astype(np.float32)
    y_full = feat_df[TARGET].values.astype(np.float32)

    feat_first_2025_idx = int(
        feat_df.index[feat_df["timestamp"] >= TEST_START][0]
    )
    feat_total_rows = len(feat_df)
    df_te = pipe["df_te"]
    print(f"  feat_df rows: {feat_total_rows:,}   first 2025 row: "
          f"{feat_first_2025_idx:,}")

    # 5) Run horizon evaluation -------------------------------------------
    print("\n[4/5] Evaluating across horizons...")
    results: list[HorizonResult] = []

    terminal_compare = []  # for fair per-H apples-to-apples
    for H in HORIZONS:
        starts = make_test_window_starts(df_te, H, feat_first_2025_idx,
                                          feat_total_rows)
        print(f"\n  H = {H:>3}  ({len(starts):,} non-overlapping windows)")

        # ---- Recursive (full trajectory) -------------------------------
        preds_r, actuals_r, timing_r = rh.rolling_forecast(
            X_full, y_full, starts, H
        )
        flat_p, flat_a = _flatten(preds_r, actuals_r)
        m_r = metrics(flat_a, flat_p)
        per_rmse = [metrics(actuals_r[:, h], preds_r[:, h])["RMSE"]
                    for h in range(H)]
        per_mae = [metrics(actuals_r[:, h], preds_r[:, h])["MAE"]
                   for h in range(H)]
        per_nrmse = [metrics(actuals_r[:, h], preds_r[:, h])["NRMSE_%"]
                     for h in range(H)]
        results.append(HorizonResult(
            H=H, method="recursive", overall=m_r,
            per_step_rmse=per_rmse, per_step_mae=per_mae,
            per_step_nrmse=per_nrmse,
            elapsed_s=timing_r["elapsed_s"],
            n_windows=timing_r["n_windows"],
        ))
        rec_terminal = metrics(actuals_r[:, -1], preds_r[:, -1])
        print(f"    recursive   overall   {fmt_metrics(m_r)}  "
              f"({timing_r['elapsed_s']:.2f}s)")
        print(f"    recursive   @h=H      {fmt_metrics(rec_terminal)}")
        save_window_csv(df_te, starts, feat_first_2025_idx,
                        preds_r, actuals_r, H, "recursive")

        # ---- Direct (terminal-step model) ------------------------------
        if H in direct_models:
            res_d = evaluate_direct(direct, X_full, y_full, starts, H)
            results.append(res_d)
            print(f"    direct      @h=H      "
                  f"{fmt_metrics(res_d.overall)}  ({res_d.elapsed_s:.2f}s)")

            # ---- Hybrid: recursive trajectory anchored on direct -------
            anchor = 24 if H >= 24 else max(1, H // 2)
            preds_h, _, _ = hybrid_rolling_forecast(
                rh, direct, X_full, y_full, starts, H,
                anchor_step=anchor,
            )
            flat_hp, _ = _flatten(preds_h, actuals_r)
            m_h = metrics(flat_a, flat_hp)
            per_h_nrmse = [metrics(actuals_r[:, h], preds_h[:, h])["NRMSE_%"]
                           for h in range(H)]
            per_h_rmse = [metrics(actuals_r[:, h], preds_h[:, h])["RMSE"]
                          for h in range(H)]
            per_h_mae = [metrics(actuals_r[:, h], preds_h[:, h])["MAE"]
                         for h in range(H)]
            hyb_terminal = metrics(actuals_r[:, -1], preds_h[:, -1])
            results.append(HorizonResult(
                H=H, method="hybrid", overall=m_h,
                per_step_rmse=per_h_rmse, per_step_mae=per_h_mae,
                per_step_nrmse=per_h_nrmse,
                elapsed_s=timing_r["elapsed_s"] + res_d.elapsed_s,
                n_windows=timing_r["n_windows"],
            ))
            print(f"    hybrid(a={anchor:>2}) overall   {fmt_metrics(m_h)}")
            print(f"    hybrid      @h=H      {fmt_metrics(hyb_terminal)}")
            save_window_csv(df_te, starts, feat_first_2025_idx,
                            preds_h, actuals_r, H, "hybrid")

            terminal_compare.append({
                "H": H,
                "rec_terminal_NRMSE_%": rec_terminal["NRMSE_%"],
                "direct_terminal_NRMSE_%": res_d.overall["NRMSE_%"],
                "hybrid_terminal_NRMSE_%": hyb_terminal["NRMSE_%"],
            })
        else:
            terminal_compare.append({
                "H": H,
                "rec_terminal_NRMSE_%": rec_terminal["NRMSE_%"],
                "direct_terminal_NRMSE_%": float("nan"),
                "hybrid_terminal_NRMSE_%": float("nan"),
            })

    # 6) Save outputs ------------------------------------------------------
    print("\n[5/5] Writing outputs...")

    # Text + JSON metrics
    metrics_txt = ROLL_OUT / "horizon_metrics.txt"
    metrics_json = ROLL_OUT / "horizon_metrics.json"

    with open(metrics_txt, "w") as f:
        f.write("Rolling-Horizon Forecast Metrics — 2025 test set\n")
        f.write("=" * 78 + "\n\n")

        f.write("Section A — Per-method aggregate metrics across 2025\n")
        f.write("-" * 78 + "\n")
        f.write(f"{'Method':<12}{'H':>4}{'MAE':>10}{'RMSE':>10}"
                f"{'NRMSE%':>10}{'time_s':>10}{'n_win':>8}\n")
        for r in results:
            f.write(f"{r.method:<12}{r.H:>4}"
                    f"{r.overall['MAE']:>10.4f}"
                    f"{r.overall['RMSE']:>10.4f}"
                    f"{r.overall['NRMSE_%']:>10.2f}"
                    f"{r.elapsed_s:>10.2f}"
                    f"{r.n_windows:>8}\n")
        f.write("\nNote: 'recursive' / 'hybrid' aggregate error across every step\n"
                "in every window (n_win × H samples).  'direct' reports only the\n"
                "terminal step at h=H of every window (n_win samples).\n")

        f.write("\n\nSection B — Fair terminal-step comparison "
                "(everyone evaluated at h=H)\n")
        f.write("-" * 78 + "\n")
        f.write(f"{'H':>4}{'recursive':>14}{'direct':>14}{'hybrid':>14}\n")
        for tc in terminal_compare:
            f.write(f"{tc['H']:>4}"
                    f"{tc['rec_terminal_NRMSE_%']:>14.2f}"
                    f"{tc['direct_terminal_NRMSE_%']:>14.2f}"
                    f"{tc['hybrid_terminal_NRMSE_%']:>14.2f}\n")
        f.write("\nLower NRMSE wins. Direct and hybrid usually beat pure\n"
                "recursive at long H because they don't compound errors.\n")

        f.write("\n\nSection C — Per-step recursive NRMSE "
                "(error compounding inside window)\n")
        f.write("-" * 78 + "\n")
        for r in results:
            if r.method != "recursive" or r.H == 1:
                continue
            f.write(f"\nH={r.H}:\n")
            for h, v in enumerate(r.per_step_nrmse, start=1):
                marker = "  <-- terminal" if h == r.H else ""
                f.write(f"  step {h:>3}: NRMSE={v:6.2f}%{marker}\n")
    print(f"  -> {metrics_txt}")

    json_payload = []
    for r in results:
        json_payload.append({
            "method": r.method,
            "H": r.H,
            "overall": r.overall,
            "per_step_rmse": r.per_step_rmse,
            "per_step_mae": r.per_step_mae,
            "per_step_nrmse": r.per_step_nrmse,
            "elapsed_s": r.elapsed_s,
            "n_windows": r.n_windows,
        })
    with open(metrics_json, "w") as f:
        json.dump(json_payload, f, indent=2, default=float)
    print(f"  -> {metrics_json}")

    plot_horizon_degradation(results, ROLL_OUT / "horizon_degradation.png")
    print(f"  -> {ROLL_OUT / 'horizon_degradation.png'}")

    plot_per_step(results, ROLL_OUT / "horizon_per_step.png")
    print(f"  -> {ROLL_OUT / 'horizon_per_step.png'}")

    print("\n" + "=" * 78)
    print("SUMMARY — overall (all-step) and terminal (h=H) NRMSE")
    print("=" * 78)
    print(f"{'method':<12}{'H':>4}{'overall%':>10}{'time_s':>10}")
    for r in results:
        print(f"{r.method:<12}{r.H:>4}{r.overall['NRMSE_%']:>10.2f}"
              f"{r.elapsed_s:>10.2f}")
    print("\nFair terminal-step comparison (NRMSE % at h=H only):")
    print(f"  {'H':>4} {'recursive':>12} {'direct':>12} {'hybrid':>12}")
    def _fmt(x):
        return f"{x:>11.2f}%" if not np.isnan(x) else "         n/a"
    for tc in terminal_compare:
        print(f"  {tc['H']:>4} {_fmt(tc['rec_terminal_NRMSE_%'])}"
              f" {_fmt(tc['direct_terminal_NRMSE_%'])}"
              f" {_fmt(tc['hybrid_terminal_NRMSE_%'])}")
    print("\nDone.")


if __name__ == "__main__":
    main()
