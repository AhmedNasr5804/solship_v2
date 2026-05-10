"""Site-2 causal rolling-horizon forecaster.

Issues a non-overlapping H-step forecast and slides forward by H steps each
window. At step h within a window, every load_lag_k feature with k <= h is
filled from the model's own previous predictions (no future-data leakage).
PV features always use the true (exogenous) PV signal.

Tests H in {1, 4, 24, 96} (15min, 1h, 6h, 24h) on March 2026 and saves the
H=96 trajectory as the operational forecast.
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
    DATA_PATH, OUT_DIR, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END,
    TARGET, MODEL_CONFIGS, RANDOM_STATE, LAGS,
    load_and_clean, build_features, train_xgb, train_lgb,
    optimal_weights, metrics,
)

ROLL_OUT = OUT_DIR / "rolling"
ROLL_OUT.mkdir(exist_ok=True)

HORIZONS = [1, 4, 24, 96]
MAX_LAG = max(LAGS)  # 672

# Features that depend purely on past load values
LAG_COLS = {f"load_lag_{k}": k for k in LAGS}
ROLL_24H = 96
ROLL_7D = 672


# ----------------------------------------------------------------------------
# Recursive rolling-horizon forecaster
# ----------------------------------------------------------------------------
class RecursiveRollingForecaster:
    def __init__(self, models, weights, bias, feature_cols):
        self.models = list(models.values())
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.feature_cols = feature_cols
        self.col_idx = {c: i for i, c in enumerate(feature_cols)}

    def _ensemble_predict(self, X):
        preds = np.column_stack([m.predict(X) for m in self.models])
        return preds @ self.weights + self.bias

    def rollout(self, X_full: np.ndarray, y_full: np.ndarray, starts: np.ndarray, H: int):
        """Produce H-step forecasts for each window start.

        Returns preds shape (n_windows, H).
        """
        n_w = len(starts)
        F = X_full.shape[1]
        preds = np.zeros((n_w, H), dtype=np.float64)

        # History buffer: real past + predictions filled in as we go
        # Shape (n_w, MAX_LAG + H) so col idx (MAX_LAG + h) == prediction at step h
        hist = np.zeros((n_w, MAX_LAG + H), dtype=np.float64)
        for i, s in enumerate(starts):
            hist[i, :MAX_LAG] = y_full[s - MAX_LAG:s]

        # Pre-collect per-window feature slices
        windows_X = np.stack([X_full[s:s + H] for s in starts])  # (n_w, H, F)

        # column indices we will overwrite
        lag_idx_pairs = [(self.col_idx[c], k) for c, k in LAG_COLS.items()
                         if c in self.col_idx]
        idx = self.col_idx
        i_mean1h = idx.get("load_mean_1h")
        i_std1h = idx.get("load_std_1h")
        i_mean24 = idx.get("load_mean_24h")
        i_std24 = idx.get("load_std_24h")
        i_max24 = idx.get("load_max_24h")
        i_min24 = idx.get("load_min_24h")
        i_mean7d = idx.get("load_mean_7d")
        i_max7d = idx.get("load_max_7d")
        i_diff1 = idx.get("load_diff_lag1")
        i_diff4 = idx.get("load_diff_lag4")
        i_diff96 = idx.get("load_diff_lag96")
        i_ratio96 = idx.get("load_ratio_lag96")
        i_sh3d = idx.get("load_same_hour_3d_mean")
        i_sh2w = idx.get("load_same_hour_2w_mean")

        for h in range(H):
            now = MAX_LAG + h
            X_h = windows_X[:, h, :].copy()
            # 1) refill load lags
            for col_i, k in lag_idx_pairs:
                X_h[:, col_i] = hist[:, now - k]
            # 2) refill rolling stats from history window
            if i_mean1h is not None:
                w = hist[:, now - 4:now]
                X_h[:, i_mean1h] = w.mean(axis=1)
                if i_std1h is not None:
                    X_h[:, i_std1h] = w.std(axis=1, ddof=0)
            if i_mean24 is not None:
                w = hist[:, now - ROLL_24H:now]
                X_h[:, i_mean24] = w.mean(axis=1)
                if i_std24 is not None:
                    X_h[:, i_std24] = w.std(axis=1, ddof=0)
                if i_max24 is not None:
                    X_h[:, i_max24] = w.max(axis=1)
                if i_min24 is not None:
                    X_h[:, i_min24] = w.min(axis=1)
            if i_mean7d is not None:
                w = hist[:, now - ROLL_7D:now]
                X_h[:, i_mean7d] = w.mean(axis=1)
                if i_max7d is not None:
                    X_h[:, i_max7d] = w.max(axis=1)
            # 3) diffs / ratios / same-hour
            l1 = hist[:, now - 1]; l2 = hist[:, now - 2]
            l4 = hist[:, now - 4]; l96 = hist[:, now - 96]
            l192 = hist[:, now - 192]; l288 = hist[:, now - 288]
            l384 = hist[:, now - 384]; l672 = hist[:, now - 672]
            if i_diff1 is not None:  X_h[:, i_diff1] = l1 - l2
            if i_diff4 is not None:  X_h[:, i_diff4] = l1 - l4
            if i_diff96 is not None: X_h[:, i_diff96] = l1 - l96
            if i_ratio96 is not None: X_h[:, i_ratio96] = l1 / (l96 + 0.05)
            if i_sh3d is not None: X_h[:, i_sh3d] = (l96 + l192 + l288) / 3
            if i_sh2w is not None: X_h[:, i_sh2w] = (l384 + l672) / 2

            # 4) batched predict
            yhat = self._ensemble_predict(X_h)
            yhat = np.clip(yhat, 0.0, None)
            preds[:, h] = yhat
            hist[:, now] = yhat
        return preds


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def make_window_starts(test_start_idx: int, test_end_idx: int, H: int) -> np.ndarray:
    """Non-overlapping windows of length H beginning at test_start_idx."""
    starts = np.arange(test_start_idx, test_end_idx - H + 2, H)
    return starts


def per_step_nrmse(preds, actuals, H):
    out = []
    mean_y = actuals.mean()
    for h in range(H):
        err = preds[:, h] - actuals[:, h]
        rmse = float(np.sqrt(np.mean(err ** 2)))
        out.append(rmse / mean_y * 100)
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    print("[1] Loading + features")
    raw = load_and_clean(DATA_PATH)
    feat = build_features(raw.copy())
    feature_cols = [c for c in feat.columns if c not in ("timestamp", "load_p", "pv_p")]
    feat = feat.dropna(subset=feature_cols + [TARGET]).reset_index(drop=True)

    ts = feat["timestamp"]
    tr_mask = ts <= TRAIN_END
    val_mask = (ts >= VAL_START) & (ts <= VAL_END)
    te_mask = (ts >= TEST_START) & (ts <= TEST_END)

    X_tr, y_tr = feat.loc[tr_mask, feature_cols], feat.loc[tr_mask, TARGET]
    X_val, y_val = feat.loc[val_mask, feature_cols], feat.loc[val_mask, TARGET]
    X_te, y_te = feat.loc[te_mask, feature_cols], feat.loc[te_mask, TARGET]
    print(f"    train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}  features={len(feature_cols)}")

    print("[2] Training ensemble (same config as 1-step forecaster)")
    models = {}
    for name, p in MODEL_CONFIGS.items():
        models[name] = train_xgb(name, p, X_tr, y_tr, X_val, y_val)
    models["lgb_huber"] = train_lgb(X_tr, y_tr, X_val, y_val)

    print("[3] Ensemble weights")
    val_preds = np.column_stack([m.predict(X_val) for m in models.values()])
    weights = optimal_weights(val_preds, y_val.values)
    bias = float(np.mean(y_val.values - val_preds @ weights))
    for name, w in zip(models.keys(), weights):
        print(f"    {name:14s} {w:.4f}")
    print(f"    bias = {bias:+.4f}")

    rollf = RecursiveRollingForecaster(models, weights, bias, feature_cols)

    # Build full arrays so windows can pull continuous history
    X_full = feat[feature_cols].to_numpy(dtype=np.float64)
    y_full = feat[TARGET].to_numpy(dtype=np.float64)

    test_start_idx = int(np.where(te_mask)[0][0])
    test_end_idx = int(np.where(te_mask)[0][-1])

    print(f"[4] Rolling-horizon evaluation on March 2026 ({test_end_idx - test_start_idx + 1} steps)")
    results = {}
    march_ts = feat.loc[te_mask, "timestamp"].values
    march_actual = y_te.values

    operational_csv = None  # will store H=96 trajectory

    for H in HORIZONS:
        starts = make_window_starts(test_start_idx, test_end_idx, H)
        # collect actuals in the same shape
        actuals = np.stack([y_full[s:s + H] for s in starts])
        t0 = time.time()
        preds = rollf.rollout(X_full, y_full, starts, H)
        elapsed = time.time() - t0

        flat_pred = preds.reshape(-1)
        flat_act = actuals.reshape(-1)
        rmse, mae, nrmse, b = metrics(flat_act, flat_pred)
        per_step = per_step_nrmse(preds, actuals, H)
        # terminal step (h = H-1) only — this is what the controller relies on at the
        # furthest lookahead before re-forecasting
        term = preds[:, -1]
        term_act = actuals[:, -1]
        t_rmse, t_mae, t_nrmse, t_bias = metrics(term_act, term)

        results[H] = dict(
            n_windows=len(starts), elapsed_s=elapsed,
            aggregate=dict(rmse=rmse, mae=mae, nrmse_pct=nrmse, bias=b),
            terminal_step=dict(rmse=t_rmse, mae=t_mae, nrmse_pct=t_nrmse, bias=t_bias),
            per_step_nrmse=per_step,
        )
        print(f"    H={H:>3} ({len(starts):>3} windows, {elapsed:.2f}s):  "
              f"all-step NRMSE={nrmse:6.2f}%   terminal NRMSE={t_nrmse:6.2f}%")

        # save per-H trajectory CSV
        # Each (window_idx, h) -> timestamp at feat index s+h
        rows = []
        for i, s in enumerate(starts):
            for h in range(H):
                idx = s + h
                rows.append((
                    feat["timestamp"].iat[idx],
                    float(y_full[idx]),
                    float(preds[i, h]),
                    float(y_full[idx] - preds[i, h]),
                    h + 1,
                    i,
                ))
        df_out = pd.DataFrame(
            rows,
            columns=["timestamp", "load_actual_kw", "load_forecast_kw",
                     "residual_kw", "h_within_window", "window_idx"],
        )
        df_out.to_csv(ROLL_OUT / f"forecast_march2026_H{H}.csv", index=False)
        if H == 96:
            operational_csv = df_out

    # -------- Summary outputs --------
    print("[5] Writing summary")
    with open(ROLL_OUT / "horizon_metrics.txt", "w") as f:
        f.write("Site-2 causal rolling-horizon evaluation — March 2026\n")
        f.write("=" * 64 + "\n\n")
        f.write("Aggregate (every step inside every window):\n")
        f.write(f"  {'H':>4} {'windows':>8} {'time_s':>8} {'RMSE':>8} {'MAE':>8} "
                f"{'NRMSE%':>8} {'bias':>8}\n")
        for H, r in results.items():
            a = r["aggregate"]
            f.write(f"  {H:>4} {r['n_windows']:>8} {r['elapsed_s']:>8.2f} "
                    f"{a['rmse']:>8.4f} {a['mae']:>8.4f} {a['nrmse_pct']:>8.2f} "
                    f"{a['bias']:>+8.4f}\n")
        f.write("\nTerminal step only (h = H, hardest single-step prediction):\n")
        f.write(f"  {'H':>4} {'RMSE':>8} {'MAE':>8} {'NRMSE%':>8}\n")
        for H, r in results.items():
            t = r["terminal_step"]
            f.write(f"  {H:>4} {t['rmse']:>8.4f} {t['mae']:>8.4f} {t['nrmse_pct']:>8.2f}\n")
        f.write("\nOperational choice: H = 96 (24 hours).\n")
        f.write("Re-forecast and re-optimise once per day.\n\n")
        f.write("Per-step NRMSE for H=96 (within-window compounding):\n")
        for h, v in enumerate(results[96]["per_step_nrmse"]):
            f.write(f"  step {h+1:>3} ({(h+1)*15:>4} min):  {v:6.2f}%\n")

    with open(ROLL_OUT / "horizon_metrics.json", "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)

    # Plot 1: NRMSE vs H (aggregate + terminal)
    Hs = list(results.keys())
    agg = [results[H]["aggregate"]["nrmse_pct"] for H in Hs]
    term = [results[H]["terminal_step"]["nrmse_pct"] for H in Hs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(Hs, agg, "o-", label="all-step NRMSE")
    ax.plot(Hs, term, "s--", label="terminal-step NRMSE")
    ax.set_xscale("log")
    ax.set_xticks(Hs); ax.set_xticklabels([str(h) for h in Hs])
    ax.set_xlabel("Horizon H (15-min steps)")
    ax.set_ylabel("NRMSE (%)")
    ax.set_title("Site 2 — rolling-horizon degradation, March 2026")
    ax.axvline(96, color="gray", lw=0.7, ls=":")
    ax.text(96, ax.get_ylim()[1] * 0.95, "  H=96 (24h, operational)",
            color="gray", va="top")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(ROLL_OUT / "horizon_degradation.png", dpi=120)
    plt.close(fig)

    # Plot 2: per-step NRMSE for H=96
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pH = results[96]["per_step_nrmse"]
    ax.plot(np.arange(1, 97), pH, lw=1.4)
    ax.set_xlabel("Step within 24h window (15-min)")
    ax.set_ylabel("NRMSE (%)")
    ax.set_title("Site 2 — per-step NRMSE inside H=96 window")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROLL_OUT / "horizon_per_step_H96.png", dpi=120)
    plt.close(fig)

    # Plot 3: H=96 trajectory vs actual, full month + zoomed week
    op = operational_csv.sort_values("timestamp").reset_index(drop=True)
    rmse96 = results[96]["aggregate"]["rmse"]
    nrmse96 = results[96]["aggregate"]["nrmse_pct"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    axes[0].plot(op["timestamp"], op["load_actual_kw"], color="black", lw=0.7, label="actual")
    axes[0].plot(op["timestamp"], op["load_forecast_kw"], color="tab:blue", lw=0.7, alpha=0.85,
                 label="H=96 rolling forecast (re-issued daily)")
    axes[0].set_title(f"Site 2 — March 2026 H=96 rolling forecast  "
                      f"(RMSE={rmse96:.3f}, NRMSE={nrmse96:.1f}%)")
    axes[0].set_ylabel("Load (kW)"); axes[0].legend(loc="upper right")
    week = (op["timestamp"] >= "2026-03-16") & (op["timestamp"] < "2026-03-23")
    axes[1].plot(op.loc[week, "timestamp"], op.loc[week, "load_actual_kw"],
                 color="black", lw=1.2, label="actual")
    axes[1].plot(op.loc[week, "timestamp"], op.loc[week, "load_forecast_kw"],
                 color="tab:blue", lw=1.2, label="H=96 forecast")
    axes[1].set_title("Zoom: 2026-03-16 .. 2026-03-22"); axes[1].set_ylabel("Load (kW)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(ROLL_OUT / "march2026_H96_actual_vs_forecast.png", dpi=120)
    plt.close(fig)

    print("\nDone. Outputs in:", ROLL_OUT)
    for H in HORIZONS:
        print(f"  - forecast_march2026_H{H}.csv")
    print("  - horizon_metrics.txt")
    print("  - horizon_metrics.json")
    print("  - horizon_degradation.png")
    print("  - horizon_per_step_H96.png")
    print("  - march2026_H96_actual_vs_forecast.png")
    print("\nSUMMARY (March 2026 NRMSE):")
    print(f"  {'H':>4} {'all-step':>10} {'terminal':>10}")
    for H in HORIZONS:
        a = results[H]["aggregate"]["nrmse_pct"]
        t = results[H]["terminal_step"]["nrmse_pct"]
        print(f"  {H:>4} {a:>9.2f}% {t:>9.2f}%")
    print(f"\nOperational choice: H = 96 (24h) — re-forecast every day at 00:00.")


if __name__ == "__main__":
    main()
