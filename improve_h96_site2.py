"""Push Site-2 H=96 NRMSE below the naive recursive 78%.

Approach:
  1. Recursive H=96 (baseline)
  2. Direct anchor models at h in {24, 48, 72, 96} with safe-feature subsets
     - "Safe" = no load lag/rolling that would peek inside the H window
     - PV exogenous features stay because PV is known
  3. Stitched-direct trajectory: piecewise-linear interpolation between anchors
  4. Seasonal-4wk anchor: for each (dow, hour, minute) take mean of the 4 most
     recent same-weekday-same-time loads in the training history
  5. Tune blend weights on February 2026 (val), apply on March 2026 (test)

Outputs land in site2_outputs/improve_h96/ .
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

from forecast_site2_march2026 import (
    DATA_PATH, OUT_DIR, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END,
    TARGET, MODEL_CONFIGS, RANDOM_STATE, LAGS,
    load_and_clean, build_features, train_xgb, train_lgb,
    optimal_weights, metrics,
)
from rolling_horizon_site2 import (
    RecursiveRollingForecaster, make_window_starts, MAX_LAG,
)

IMP_OUT = OUT_DIR / "improve_h96"
IMP_OUT.mkdir(exist_ok=True)

DIRECT_ANCHORS = [24, 48, 72, 96]
H_OP = 96


def safe_feature_cols(H: int, all_cols: list[str]) -> list[str]:
    """Drop load lag/rolling features that would peek inside the H window."""
    drop = set()
    for k in LAGS:
        if k < H:
            drop.add(f"load_lag_{k}")
    if H >= 2:
        drop.update({"load_diff_lag1", "load_diff_lag4",
                     "load_ratio_lag96", "load_mean_1h", "load_std_1h"})
    if H >= 2:
        drop.update({"load_mean_24h", "load_std_24h",
                     "load_max_24h", "load_min_24h"})
    return [c for c in all_cols if c not in drop]


def train_direct(H: int, X_tr, y_tr_h, X_val, y_val_h, safe_cols):
    """Direct XGB model predicting load at exactly horizon h ahead."""
    params = dict(
        objective="reg:squarederror", eval_metric="rmse",
        max_depth=8, learning_rate=0.03, subsample=0.85,
        colsample_bytree=0.85, min_child_weight=3, reg_lambda=1.0,
        n_estimators=4000, early_stopping_rounds=150,
        tree_method="hist", random_state=RANDOM_STATE + 100 + H,
    )
    t0 = time.time()
    m = xgb.XGBRegressor(**params)
    m.fit(X_tr[safe_cols], y_tr_h, eval_set=[(X_val[safe_cols], y_val_h)], verbose=False)
    print(f"  [direct h={H:>2}] safe_feat={len(safe_cols)}  "
          f"best_iter={m.best_iteration}  elapsed={time.time()-t0:.1f}s")
    return m


def seasonal_4wk_anchor(load_series: pd.Series, ts_series: pd.Series,
                        target_ts: pd.Series) -> np.ndarray:
    """For each timestamp in target_ts, average the load values at the same
    (dow, hour, minute) from the 4 most recent same-weekday observations
    in the training history (i.e. 1, 2, 3, 4 weeks back).
    """
    full = pd.DataFrame({"timestamp": ts_series, "load": load_series.values})
    full = full.set_index("timestamp")
    out = np.zeros(len(target_ts))
    for i, ts in enumerate(target_ts):
        vals = []
        for w in (1, 2, 3, 4):
            past = ts - pd.Timedelta(weeks=w)
            if past in full.index:
                vals.append(full.loc[past, "load"])
        out[i] = float(np.mean(vals)) if vals else np.nan
    return out


def stitch_direct_trajectory(direct_anchors: dict, H: int) -> np.ndarray:
    """Piecewise-linear interpolation across direct-anchor predictions.
    direct_anchors: {h_anchor: array shape (n_windows,)}
    Returns shape (n_windows, H). Uses the value at h=1 from recursive baseline
    (passed in via direct_anchors[1] if present)."""
    anchors = sorted(direct_anchors.keys())
    n_w = direct_anchors[anchors[0]].shape[0]
    out = np.zeros((n_w, H))
    for h in range(1, H + 1):
        # find bounding anchors
        prev = max([a for a in anchors if a <= h], default=anchors[0])
        nxt = min([a for a in anchors if a >= h], default=anchors[-1])
        if prev == nxt:
            out[:, h - 1] = direct_anchors[prev]
        else:
            frac = (h - prev) / (nxt - prev)
            out[:, h - 1] = (1 - frac) * direct_anchors[prev] + frac * direct_anchors[nxt]
    return out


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

    print(f"    train={len(X_tr)}  val={len(X_val)}  test={te_mask.sum()}")

    print("[2] Training base recursive ensemble")
    models = {}
    for name, p in MODEL_CONFIGS.items():
        models[name] = train_xgb(name, p, X_tr, y_tr, X_val, y_val)
    models["lgb_huber"] = train_lgb(X_tr, y_tr, X_val, y_val)
    val_preds = np.column_stack([m.predict(X_val) for m in models.values()])
    weights = optimal_weights(val_preds, y_val.values)
    bias = float(np.mean(y_val.values - val_preds @ weights))
    rec = RecursiveRollingForecaster(models, weights, bias, feature_cols)

    # ----- Build train targets for direct horizons --------------------------
    # X_full row i represents features at time i. For horizon h we predict y at
    # time i+h. Training pairs: (X[i], y[i+h]).
    X_full = feat[feature_cols].to_numpy(dtype=np.float64)
    y_full = feat[TARGET].to_numpy(dtype=np.float64)
    ts_full = feat["timestamp"]

    print("[3] Training direct anchors at h in", DIRECT_ANCHORS)
    direct_models = {}
    direct_safe = {}
    for h in DIRECT_ANCHORS:
        safe = safe_feature_cols(h, feature_cols)
        direct_safe[h] = safe
        # build per-h pairs (X[i], y[i+h])
        n = len(feat)
        valid_idx = np.arange(n - h)
        Xh = feat.iloc[valid_idx][safe]
        yh = pd.Series(y_full[valid_idx + h], index=Xh.index)
        ts_h = ts_full.iloc[valid_idx]
        tr_m = ts_h.values <= np.datetime64(TRAIN_END)
        val_m = (ts_h.values >= np.datetime64(VAL_START)) & (ts_h.values <= np.datetime64(VAL_END))
        direct_models[h] = train_direct(h, Xh.loc[tr_m], yh.loc[tr_m].values,
                                        Xh.loc[val_m], yh.loc[val_m].values, safe)

    # ----- Helper to score a strategy on an arbitrary window collection -----
    def evaluate_on(starts: np.ndarray, label: str):
        """Returns dict of trajectories: {recursive, direct_stitched, seasonal4wk}
        each shape (n_windows, H_OP), plus actuals."""
        H = H_OP
        actuals = np.stack([y_full[s:s + H] for s in starts])
        rec_traj = rec.rollout(X_full, y_full, starts, H)

        # Direct anchors evaluated at each window start
        direct_at = {}
        # Use h=1 from recursive for stitched (so stitched starts smoothly)
        direct_at[1] = rec_traj[:, 0]
        for h in DIRECT_ANCHORS:
            X_at_starts = X_full[starts][:, [feature_cols.index(c) for c in direct_safe[h]]]
            yhat = direct_models[h].predict(X_at_starts)
            direct_at[h] = np.clip(yhat, 0.0, None)
        direct_traj = stitch_direct_trajectory(direct_at, H)

        # Seasonal 4wk: per-step compute from training history available at window start
        # For efficiency compute once for the whole window's timestamps
        # NOTE: only uses real loads strictly before the window start (no leak)
        seasonal_traj = np.zeros((len(starts), H))
        # Build fast lookup: for each timestamp index, mean of loads at the same
        # (dow, hour, minute) from indices that are >= 1 week old AND <= 4 weeks old
        # AND strictly earlier than the window start.
        # Implementation: for each window separately, slice y_full[:s] then average.
        for i, s in enumerate(starts):
            s_ts = ts_full.iat[s]
            for h in range(H):
                t = s_ts + pd.Timedelta(minutes=15 * h)
                vals = []
                for w in (1, 2, 3, 4):
                    past = t - pd.Timedelta(weeks=w)
                    j = ts_full.searchsorted(past)
                    if j < s and j < len(ts_full) and ts_full.iat[j] == past:
                        vals.append(y_full[j])
                seasonal_traj[i, h] = float(np.mean(vals)) if vals else np.nan
        # Backfill any NaN with recursive
        nan_mask = np.isnan(seasonal_traj)
        seasonal_traj[nan_mask] = rec_traj[nan_mask]

        return dict(actuals=actuals, recursive=rec_traj,
                    direct=direct_traj, seasonal=seasonal_traj)

    def score(traj, actuals):
        flat = traj.reshape(-1)
        flat_a = actuals.reshape(-1)
        return metrics(flat_a, flat)

    # ----- Tune blend on FEB 2026 val ----------------------------------------
    print("[4] Tuning blend on Feb 2026 val")
    val_starts_feb = make_window_starts(
        int(np.where(val_mask)[0][0]),
        int(np.where(val_mask)[0][-1]),
        H_OP,
    )
    print(f"    val windows at H=96: {len(val_starts_feb)}")
    val_traj = evaluate_on(val_starts_feb, "Feb-val")

    val_score_lines = []
    val_score_lines.append("Feb 2026 H=96 component scores:")
    for k in ("recursive", "direct", "seasonal"):
        rmse, mae, nrmse, b = score(val_traj[k], val_traj["actuals"])
        val_score_lines.append(f"  {k:10s}  RMSE={rmse:.4f}  NRMSE={nrmse:6.2f}%  bias={b:+.3f}")
        print("   ", val_score_lines[-1].strip())

    # Grid search 3-way convex blend (alpha_rec, alpha_dir, alpha_seas) sum=1
    print("    grid search 3-way blend...")
    best = None
    grid = np.linspace(0, 1, 11)
    for ar in grid:
        for ad in grid:
            asn = 1 - ar - ad
            if asn < -1e-9 or asn > 1 + 1e-9:
                continue
            asn = max(0.0, asn)
            blend = (ar * val_traj["recursive"]
                     + ad * val_traj["direct"]
                     + asn * val_traj["seasonal"])
            r, _, n, _ = score(blend, val_traj["actuals"])
            if best is None or n < best[3]:
                best = (ar, ad, asn, n, r)
    ar, ad, asn, val_nrmse_blend, val_rmse_blend = best
    print(f"    BEST blend (val): rec={ar:.2f}  dir={ad:.2f}  seas={asn:.2f}  "
          f"-> NRMSE={val_nrmse_blend:.2f}% (RMSE={val_rmse_blend:.4f})")

    # Also try a horizon-aware schedule: heavier seasonal in mid-window
    print("    trying horizon-aware schedule...")
    H = H_OP
    # ramp: recursive dominates at h<=8, then linear handoff to (direct+seasonal)
    h_arr = np.arange(1, H + 1)
    w_rec = np.where(h_arr <= 8, 1.0, np.maximum(0.0, 1.0 - (h_arr - 8) / 16))
    w_rec = np.clip(w_rec, 0.0, 1.0)
    # within the non-recursive part, split direct/seasonal 50/50
    w_dir = (1 - w_rec) * 0.5
    w_seas = (1 - w_rec) * 0.5
    sched_blend = (w_rec[None, :] * val_traj["recursive"]
                   + w_dir[None, :] * val_traj["direct"]
                   + w_seas[None, :] * val_traj["seasonal"])
    r_s, _, n_s, _ = score(sched_blend, val_traj["actuals"])
    print(f"    schedule blend (val): NRMSE={n_s:.2f}% (RMSE={r_s:.4f})")

    use_schedule = n_s < val_nrmse_blend
    print(f"    -> using {'horizon-aware schedule' if use_schedule else 'flat 3-way blend'}")

    # ----- Apply to MARCH 2026 test ------------------------------------------
    print("[5] Evaluating on March 2026 test")
    test_starts = make_window_starts(
        int(np.where(te_mask)[0][0]),
        int(np.where(te_mask)[0][-1]),
        H_OP,
    )
    print(f"    test windows at H=96: {len(test_starts)}")
    te_traj = evaluate_on(test_starts, "March-test")

    test_results = {}
    for k in ("recursive", "direct", "seasonal"):
        r, m, n, b = score(te_traj[k], te_traj["actuals"])
        test_results[k] = dict(rmse=r, mae=m, nrmse_pct=n, bias=b)
        print(f"    {k:10s}  RMSE={r:.4f}  MAE={m:.4f}  NRMSE={n:6.2f}%")

    if use_schedule:
        blend_te = (w_rec[None, :] * te_traj["recursive"]
                    + w_dir[None, :] * te_traj["direct"]
                    + w_seas[None, :] * te_traj["seasonal"])
        chosen = "schedule"
    else:
        blend_te = (ar * te_traj["recursive"]
                    + ad * te_traj["direct"]
                    + asn * te_traj["seasonal"])
        chosen = f"flat(rec={ar:.2f}, dir={ad:.2f}, seas={asn:.2f})"
    blend_te = np.clip(blend_te, 0.0, None)

    r_b, m_b, n_b, bb = score(blend_te, te_traj["actuals"])
    test_results["blended"] = dict(rmse=r_b, mae=m_b, nrmse_pct=n_b, bias=bb,
                                   strategy=chosen)
    print(f"    BLENDED  ({chosen})  RMSE={r_b:.4f}  MAE={m_b:.4f}  NRMSE={n_b:6.2f}%")

    # ----- Save outputs ------------------------------------------------------
    print("[6] Writing outputs")
    rows = []
    for i, s in enumerate(test_starts):
        for h in range(H_OP):
            idx = s + h
            rows.append((
                feat["timestamp"].iat[idx],
                float(y_full[idx]),
                float(blend_te[i, h]),
                float(te_traj["recursive"][i, h]),
                float(te_traj["direct"][i, h]),
                float(te_traj["seasonal"][i, h]),
                float(y_full[idx] - blend_te[i, h]),
                h + 1, i,
            ))
    df_out = pd.DataFrame(rows, columns=[
        "timestamp", "load_actual_kw", "load_blended_kw",
        "load_recursive_kw", "load_direct_kw", "load_seasonal4wk_kw",
        "residual_kw", "h_within_window", "window_idx",
    ])
    df_out.to_csv(IMP_OUT / "forecast_march2026_H96_blended.csv", index=False)

    summary = {
        "val_blend_chosen": chosen,
        "val_metrics": {k: list(v) if isinstance(v, tuple) else v
                        for k, v in {"flat_blend_NRMSE_pct": float(val_nrmse_blend),
                                     "schedule_blend_NRMSE_pct": float(n_s),
                                     "best_flat_weights": (float(ar), float(ad), float(asn))}.items()},
        "test_results_march2026": test_results,
    }
    with open(IMP_OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(IMP_OUT / "summary.txt", "w") as f:
        f.write("Site-2 H=96 improvement run\n")
        f.write("=" * 64 + "\n\n")
        f.write("Feb 2026 (val) component NRMSE:\n")
        for line in val_score_lines:
            f.write("  " + line + "\n")
        f.write(f"\n  best flat blend: rec={ar:.2f}  dir={ad:.2f}  seas={asn:.2f}  "
                f"-> NRMSE={val_nrmse_blend:.2f}%\n")
        f.write(f"  schedule blend                                           "
                f"-> NRMSE={n_s:.2f}%\n")
        f.write(f"  chosen: {chosen}\n\n")
        f.write("March 2026 (test) NRMSE @ H=96:\n")
        for k in ("recursive", "direct", "seasonal", "blended"):
            r = test_results[k]
            f.write(f"  {k:12s}  RMSE={r['rmse']:.4f}  MAE={r['mae']:.4f}  "
                    f"NRMSE={r['nrmse_pct']:6.2f}%  bias={r['bias']:+.3f}\n")

    # plot per-step NRMSE for each component on test
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, ls in [("recursive", "-"), ("direct", "--"), ("seasonal", ":"),
                  ("blended", "-")]:
        traj = blend_te if k == "blended" else te_traj[k]
        per_step = []
        mean_y = te_traj["actuals"].mean()
        for h in range(H_OP):
            err = traj[:, h] - te_traj["actuals"][:, h]
            per_step.append(float(np.sqrt(np.mean(err ** 2))) / mean_y * 100)
        lw = 2.0 if k == "blended" else 1.0
        ax.plot(np.arange(1, H_OP + 1), per_step, ls, lw=lw, label=k)
    ax.set_xlabel("Step within H=96 window")
    ax.set_ylabel("NRMSE (%)")
    ax.set_title("Site 2 — March 2026 per-step NRMSE by strategy")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(IMP_OUT / "per_step_strategies.png", dpi=120)
    plt.close(fig)

    # plot full month: actual vs blended
    op = df_out.sort_values("timestamp").reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    axes[0].plot(op["timestamp"], op["load_actual_kw"], color="black", lw=0.7, label="actual")
    axes[0].plot(op["timestamp"], op["load_blended_kw"], color="tab:green", lw=0.7,
                 alpha=0.85, label=f"blended  NRMSE={n_b:.1f}%")
    axes[0].plot(op["timestamp"], op["load_recursive_kw"], color="tab:blue", lw=0.4,
                 alpha=0.4, label=f"recursive  NRMSE={test_results['recursive']['nrmse_pct']:.1f}%")
    axes[0].set_title("Site 2 — March 2026 H=96, blended vs baseline")
    axes[0].set_ylabel("Load (kW)"); axes[0].legend(loc="upper right")
    week = (op["timestamp"] >= "2026-03-16") & (op["timestamp"] < "2026-03-23")
    axes[1].plot(op.loc[week, "timestamp"], op.loc[week, "load_actual_kw"],
                 color="black", lw=1.2, label="actual")
    axes[1].plot(op.loc[week, "timestamp"], op.loc[week, "load_blended_kw"],
                 color="tab:green", lw=1.2, label="blended")
    axes[1].plot(op.loc[week, "timestamp"], op.loc[week, "load_recursive_kw"],
                 color="tab:blue", lw=0.8, alpha=0.6, label="recursive")
    axes[1].set_title("Zoom: 2026-03-16..22"); axes[1].set_ylabel("Load (kW)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(IMP_OUT / "march2026_blended_vs_actual.png", dpi=120)
    plt.close(fig)

    print("\nDone. Outputs in:", IMP_OUT)
    print(f"\n  March 2026 H=96 NRMSE")
    print(f"    recursive baseline : {test_results['recursive']['nrmse_pct']:6.2f}%")
    print(f"    direct stitched    : {test_results['direct']['nrmse_pct']:6.2f}%")
    print(f"    seasonal-4wk       : {test_results['seasonal']['nrmse_pct']:6.2f}%")
    print(f"    >>> BLENDED        : {n_b:6.2f}%  ({chosen})")


if __name__ == "__main__":
    main()
