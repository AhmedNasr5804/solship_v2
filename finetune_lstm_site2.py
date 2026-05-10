"""Fine-tune the Site-1 seq2seq GRU on Site-2 data, then compare it
point-to-point against the best classical model (extended-train + YoY XGB
ensemble, March 2026 H=96 NRMSE = 74.69%).

Schema mismatch handling:
  Site 1 past channels were [load_z, temp_z, *11 calendar] (13 dims).
  Site 2 has no temperature — we swap that channel for PV (z-scored on Site-2
  train). Architecture / shape are identical so the saved checkpoint loads
  cleanly; only the *meaning* of the second numeric channel changes, and the
  encoder weights for that channel adapt during fine-tuning.

Splits (same as the best classical run):
  train  : 2024-11-25 .. 2026-02-14
  val    : 2026-02-15 .. 2026-02-28
  test   : 2026-03-01 .. 2026-03-31
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lstm_forecaster import (
    Seq2SeqGRU, SeqWindowDataset, CAL_FEATURES, N_PAST_FEAT, N_FUTURE_FEAT,
    L, H_TRAIN, HIDDEN, NUM_LAYERS, DROPOUT, BATCH_SIZE, HUBER_DELTA,
    add_calendar, metrics_block, make_train_starts, make_eval_starts,
    train_model, predict_dataset, DEVICE, EVAL_HORIZONS,
)
from forecast_site2_march2026 import load_and_clean as site2_load_and_clean

HERE = Path(__file__).resolve().parent
SITE2_PATH = HERE / "2nd DataSet.xlsx"
SITE1_CKPT = HERE / "forecaster_outputs" / "lstm" / "model_lstm.pt"
XGB_BEST_CSV = HERE / "site2_outputs" / "best_h96" / "forecast_march2026_H96_best.csv"
OUT_DIR = HERE / "site2_outputs" / "lstm_finetune"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Matching the best classical run's splits
TRAIN_END = pd.Timestamp("2026-02-14 23:45:00")
VAL_START = pd.Timestamp("2026-02-15 00:00:00")
VAL_END = pd.Timestamp("2026-02-28 23:45:00")
TEST_START = pd.Timestamp("2026-03-01 00:00:00")
TEST_END = pd.Timestamp("2026-03-31 23:45:00")

# Fine-tune hyperparameters: lower LR, more patience, more dropout via reuse
FT_LR = 3e-4
FT_MAX_EPOCHS = 30
FT_PATIENCE = 8

torch.manual_seed(42)
np.random.seed(42)


# ----------------------------------------------------------------------------
# Site-2 features: identical to Site-1 except PV replaces temperature
# ----------------------------------------------------------------------------
def build_site2_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_calendar(df)
    return df


def main():
    print(f"Device: {DEVICE}")

    print("[1] Loading Site-2 data + features")
    df = site2_load_and_clean(SITE2_PATH)
    df = build_site2_features(df)
    print(f"    rows={len(df)}  range={df['timestamp'].min()} -> {df['timestamp'].max()}")

    ts = df["timestamp"]
    train_idx = np.where(ts <= TRAIN_END)[0]
    val_idx = np.where((ts >= VAL_START) & (ts <= VAL_END))[0]
    test_idx = np.where((ts >= TEST_START) & (ts <= TEST_END))[0]
    print(f"    train rows in period: {len(train_idx)}  "
          f"val: {len(val_idx)}  test: {len(test_idx)}")

    # ---- Z-score on Site-2 train only (load + PV) ----
    train_load = df.iloc[train_idx]["load_p"].values
    train_pv = df.iloc[train_idx]["pv_p"].values
    mean_load, std_load = float(train_load.mean()), float(train_load.std())
    mean_pv, std_pv = float(train_pv.mean()), float(train_pv.std())
    print(f"    load mean={mean_load:.3f}  std={std_load:.3f}")
    print(f"    pv   mean={mean_pv:.3f}  std={std_pv:.3f}")

    load_z = ((df["load_p"] - mean_load) / std_load).values.astype(np.float32)
    pv_z = ((df["pv_p"] - mean_pv) / std_pv).values.astype(np.float32)
    cal_arr = df[CAL_FEATURES].to_numpy(dtype=np.float32)
    load_raw = df["load_p"].values.astype(np.float32)

    # Past channels: [load_z, pv_z, *calendar]  -- swap of Site-1's [load_z, temp_z, ...]
    past_arr = np.column_stack([load_z, pv_z, cal_arr])    # (N, 13)
    future_cal_arr = cal_arr                                # (N, 11)
    target_arr_z = load_z

    print("[2] Building train / val window starts")
    train_lo, train_hi = int(train_idx[0]), int(train_idx[-1])
    val_lo, val_hi = int(val_idx[0]), int(val_idx[-1])
    test_lo, test_hi = int(test_idx[0]), int(test_idx[-1])

    # Train: full windows entirely inside train period
    # Note: train starts must be >= L so past has L valid samples.
    # With Site-2 starting on 2024-11-25, the very first L=96 samples are unusable.
    train_starts = make_train_starts(max(train_lo, L), train_hi, L, H_TRAIN)
    val_starts = make_eval_starts(val_lo, val_hi, len(df), L, H_TRAIN, stride=H_TRAIN)
    print(f"    train windows: {len(train_starts)}  val windows: {len(val_starts)}")

    train_ds = SeqWindowDataset(past_arr, future_cal_arr, target_arr_z,
                                train_starts, L, H_TRAIN)
    val_ds = SeqWindowDataset(past_arr, future_cal_arr, target_arr_z,
                              val_starts, L, H_TRAIN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

    print("[3] Loading Site-1 checkpoint as warm start")
    if not SITE1_CKPT.exists():
        raise FileNotFoundError(f"Run lstm_forecaster.py first to produce {SITE1_CKPT}")
    ckpt = torch.load(SITE1_CKPT, map_location=DEVICE, weights_only=False)
    model = Seq2SeqGRU(N_PAST_FEAT, N_FUTURE_FEAT,
                       hidden=HIDDEN, num_layers=NUM_LAYERS,
                       dropout=DROPOUT, h_max=H_TRAIN).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    loaded GRU(hidden={HIDDEN}, layers={NUM_LAYERS}) -> {n_params:,} params")

    print("[4] Fine-tuning on Site-2")
    log_lines: list = []
    log_lines.append(f"FINE-TUNE on Site-2  device={DEVICE}  params={n_params}")
    log_lines.append(f"L={L} H_train={H_TRAIN} batch={BATCH_SIZE} lr={FT_LR} "
                     f"max_ep={FT_MAX_EPOCHS} patience={FT_PATIENCE}")
    t0 = time.time()
    model, best_val = train_model(
        model, train_loader, val_loader,
        max_epochs=FT_MAX_EPOCHS, patience=FT_PATIENCE, lr=FT_LR,
        log_lines=log_lines,
    )
    ft_secs = time.time() - t0
    print(f"    fine-tuning done in {ft_secs:.1f}s  best val Huber={best_val:.4f}")

    print("[5] Test eval @ multiple horizons (March 2026)")
    results = {}
    op_csv_df = None
    for H in EVAL_HORIZONS:
        eval_starts = make_eval_starts(test_lo, test_hi, len(df), L, H_TRAIN, stride=H)
        if len(eval_starts) == 0:
            print(f"    H={H}: no windows"); continue
        eval_ds = SeqWindowDataset(past_arr, future_cal_arr, target_arr_z,
                                   eval_starts, L, H_TRAIN)
        eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False)

        t0 = time.time()
        preds_full = predict_dataset(model, eval_loader, mean_load, std_load, H_TRAIN)
        preds = preds_full[:, :H]
        actuals = np.stack([load_raw[s:s + H] for s in eval_starts])
        elapsed = time.time() - t0

        m = metrics_block(actuals.reshape(-1), preds.reshape(-1))
        m_term = metrics_block(actuals[:, -1], preds[:, -1])
        per_step = []
        mean_y = float(actuals.mean())
        for h in range(H):
            err = preds[:, h] - actuals[:, h]
            per_step.append(float(np.sqrt(np.mean(err ** 2))) / mean_y * 100)
        results[H] = dict(
            n_windows=int(len(eval_starts)), elapsed_s=float(elapsed),
            aggregate=m, terminal=m_term, per_step_nrmse=per_step,
        )
        print(f"    H={H:>3}  windows={len(eval_starts):>4}  "
              f"NRMSE={m['nrmse_pct']:6.2f}%  RMSE={m['rmse']:.4f}  "
              f"MAE={m['mae']:.4f}  terminal={m_term['nrmse_pct']:6.2f}%")

        rows = []
        for i, s in enumerate(eval_starts):
            for h in range(H):
                rows.append((
                    df["timestamp"].iat[s + h],
                    float(actuals[i, h]), float(preds[i, h]),
                    float(actuals[i, h] - preds[i, h]),
                    h + 1, i,
                ))
        out_df = pd.DataFrame(rows, columns=[
            "timestamp", "load_actual_kw", "load_forecast_kw",
            "residual_kw", "h_within_window", "window_idx",
        ])
        out_df.to_csv(OUT_DIR / f"forecast_march2026_lstmft_H{H}.csv", index=False)
        if H == 96:
            op_csv_df = out_df

    # ----------------------------------------------------------------------
    # [6] Point-to-point comparison vs best classical XGB on H=96
    # ----------------------------------------------------------------------
    print("[6] Point-to-point comparison vs best XGB (H=96)")
    if not XGB_BEST_CSV.exists():
        print(f"    !! XGB best CSV not found: {XGB_BEST_CSV}")
        print("    Run best_h96_site2.py to generate it. Skipping comparison.")
        return

    xgb_df = pd.read_csv(XGB_BEST_CSV, parse_dates=["timestamp"])
    lstm_df = op_csv_df.copy()
    lstm_df["timestamp"] = pd.to_datetime(lstm_df["timestamp"])

    # Align on (timestamp, h_within_window) — the natural window-aware key
    merged = lstm_df.merge(
        xgb_df[["timestamp", "load_actual_kw", "load_forecast_kw",
                "h_within_window", "window_idx"]],
        on=["timestamp", "h_within_window"],
        suffixes=("_lstm", "_xgb"),
    )
    print(f"    matched rows: {len(merged)} / {len(lstm_df)} (lstm) "
          f"/ {len(xgb_df)} (xgb)")

    # The two CSVs use different zero-load cleaning, so their "actuals" differ
    # slightly. For a fair p2p comparison, score both predictions against the
    # RAW dataset value at each timestamp.
    raw = pd.read_excel(SITE2_PATH)[["timestamp", "load_p"]]
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw.rename(columns={"load_p": "load_actual_raw_kw"})
    merged = merged.merge(raw, on="timestamp", how="left")
    diff_lstm = (merged["load_actual_kw_lstm"] - merged["load_actual_raw_kw"]).abs()
    diff_xgb = (merged["load_actual_kw_xgb"] - merged["load_actual_raw_kw"]).abs()
    print(f"    cleaning diff vs raw: max(|lstm_actual-raw|)={diff_lstm.max():.4f}  "
          f"max(|xgb_actual-raw|)={diff_xgb.max():.4f}")
    actual = merged["load_actual_raw_kw"].to_numpy()
    p_lstm = merged["load_forecast_kw_lstm"].to_numpy()
    p_xgb = merged["load_forecast_kw_xgb"].to_numpy()
    res_lstm = actual - p_lstm
    res_xgb = actual - p_xgb

    m_lstm = metrics_block(actual, p_lstm)
    m_xgb = metrics_block(actual, p_xgb)

    # Per-timestep absolute-error comparison
    abs_lstm = np.abs(res_lstm)
    abs_xgb = np.abs(res_xgb)
    lstm_better = abs_lstm < abs_xgb
    pct_lstm_better = float(lstm_better.mean()) * 100

    # Wins by horizon-step within the 24h window
    by_step_better = (
        merged.assign(lstm_better=lstm_better)
              .groupby("h_within_window")["lstm_better"].mean() * 100
    )

    print(f"    LSTM-FT  : RMSE={m_lstm['rmse']:.4f}  MAE={m_lstm['mae']:.4f}  "
          f"NRMSE={m_lstm['nrmse_pct']:.2f}%  bias={m_lstm['bias']:+.3f}")
    print(f"    XGB best : RMSE={m_xgb['rmse']:.4f}  MAE={m_xgb['mae']:.4f}  "
          f"NRMSE={m_xgb['nrmse_pct']:.2f}%  bias={m_xgb['bias']:+.3f}")
    print(f"    LSTM beats XGB at {pct_lstm_better:.1f}% of timestamps")

    # Combined CSV
    cmp_csv = pd.DataFrame({
        "timestamp": merged["timestamp"],
        "h_within_window": merged["h_within_window"],
        "load_actual_kw": actual,
        "lstm_pred_kw": p_lstm,
        "xgb_pred_kw": p_xgb,
        "lstm_residual_kw": res_lstm,
        "xgb_residual_kw": res_xgb,
        "lstm_better": lstm_better.astype(int),
    })
    cmp_csv.to_csv(OUT_DIR / "p2p_comparison_H96.csv", index=False)

    # Summary text
    def _safe(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(str(type(o)))

    with open(OUT_DIR / "summary.txt", "w") as f:
        f.write("LSTM fine-tune on Site 2 + point-to-point vs best XGB\n")
        f.write("=" * 64 + "\n\n")
        f.write(f"Fine-tune wall-clock: {ft_secs:.1f}s   "
                f"best val Huber: {best_val:.4f}\n\n")
        f.write("Multi-horizon NRMSE on March 2026 (Site 2):\n")
        f.write(f"  {'H':>4} {'LSTM-FT %':>10} {'terminal %':>11}\n")
        for H in EVAL_HORIZONS:
            if H not in results:
                continue
            agg = results[H]["aggregate"]["nrmse_pct"]
            term = results[H]["terminal"]["nrmse_pct"]
            f.write(f"  {H:>4} {agg:>9.2f}% {term:>10.2f}%\n")
        f.write("\nPoint-to-point H=96 (matched timestamps):\n")
        f.write(f"  LSTM-FT  RMSE={m_lstm['rmse']:.4f}  MAE={m_lstm['mae']:.4f}  "
                f"NRMSE={m_lstm['nrmse_pct']:.2f}%  bias={m_lstm['bias']:+.3f}\n")
        f.write(f"  XGB best RMSE={m_xgb['rmse']:.4f}  MAE={m_xgb['mae']:.4f}  "
                f"NRMSE={m_xgb['nrmse_pct']:.2f}%  bias={m_xgb['bias']:+.3f}\n")
        f.write(f"  LSTM beats XGB at {pct_lstm_better:.1f}% of {len(merged)} timestamps\n\n")
        f.write("Win-rate by horizon step (% of windows where LSTM has lower abs error):\n")
        for h, pct in by_step_better.items():
            f.write(f"  step {int(h):>3}  LSTM wins {pct:5.1f}%\n")

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump({
            "lstm": {"horizon_results": {str(k): v for k, v in results.items()},
                     "best_val_huber": float(best_val), "ft_secs": float(ft_secs)},
            "p2p_H96": {
                "lstm": m_lstm, "xgb": m_xgb,
                "n_matched_timestamps": int(len(merged)),
                "pct_timestamps_lstm_better": float(pct_lstm_better),
                "win_rate_by_step": {int(k): float(v) for k, v in by_step_better.items()},
            },
        }, f, indent=2, default=_safe)

    # Save fine-tuned model
    torch.save({
        "state_dict": model.state_dict(),
        "n_past_feat": N_PAST_FEAT, "n_future_feat": N_FUTURE_FEAT,
        "hidden": HIDDEN, "num_layers": NUM_LAYERS, "dropout": DROPOUT,
        "L": L, "H_train": H_TRAIN,
        "load_mean": mean_load, "load_std": std_load,
        "pv_mean": mean_pv, "pv_std": std_pv,
        "past_feat_order": ["load_p", "pv_p"] + CAL_FEATURES,
        "future_feat_order": CAL_FEATURES,
    }, OUT_DIR / "model_lstm_finetuned_site2.pt")

    with open(OUT_DIR / "training_log.txt", "w") as f:
        f.write("\n".join(log_lines))

    # Plots
    # 1. NRMSE vs H — LSTM-FT only (no classical multi-H comparison cached for site 2)
    Hs = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(Hs, [results[H]["aggregate"]["nrmse_pct"] for H in Hs], "o-",
            label="LSTM-FT (all-step)")
    ax.plot(Hs, [results[H]["terminal"]["nrmse_pct"] for H in Hs], "s--",
            label="LSTM-FT (terminal)")
    ax.axhline(74.69, color="tab:red", ls=":", lw=1, label="XGB best H=96 (74.69%)")
    ax.set_xscale("log")
    ax.set_xticks(Hs); ax.set_xticklabels([str(h) for h in Hs])
    ax.set_xlabel("Horizon H (15-min steps)"); ax.set_ylabel("NRMSE (%)")
    ax.set_title("Site 2 -- LSTM-FT NRMSE across horizons")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "lstmft_horizons.png", dpi=120)
    plt.close(fig)

    # 2. Per-step win-rate
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(by_step_better.index, by_step_better.values, lw=1.4)
    ax.axhline(50, color="gray", ls=":")
    ax.set_xlabel("Step within H=96 window")
    ax.set_ylabel("% of windows LSTM beats XGB at this step")
    ax.set_title("Site 2 -- per-step LSTM-vs-XGB win rate (>50%% = LSTM wins)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "win_rate_per_step.png", dpi=120)
    plt.close(fig)

    # 3. Side-by-side trajectory plot (zoom on March 16-22)
    op = cmp_csv.sort_values("timestamp").reset_index(drop=True)
    week_mask = (op["timestamp"] >= "2026-03-16") & (op["timestamp"] < "2026-03-23")
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    axes[0].plot(op["timestamp"], op["load_actual_kw"], color="black", lw=0.6, label="actual")
    axes[0].plot(op["timestamp"], op["xgb_pred_kw"], color="tab:blue", lw=0.6, alpha=0.8,
                 label=f"XGB best  NRMSE={m_xgb['nrmse_pct']:.1f}%")
    axes[0].plot(op["timestamp"], op["lstm_pred_kw"], color="tab:purple", lw=0.6, alpha=0.8,
                 label=f"LSTM-FT  NRMSE={m_lstm['nrmse_pct']:.1f}%")
    axes[0].set_title("Site 2 -- March 2026 H=96, LSTM-FT vs XGB best vs actual")
    axes[0].set_ylabel("Load (kW)"); axes[0].legend(loc="upper right")
    axes[1].plot(op.loc[week_mask, "timestamp"], op.loc[week_mask, "load_actual_kw"],
                 color="black", lw=1.2, label="actual")
    axes[1].plot(op.loc[week_mask, "timestamp"], op.loc[week_mask, "xgb_pred_kw"],
                 color="tab:blue", lw=1.0, label="XGB best")
    axes[1].plot(op.loc[week_mask, "timestamp"], op.loc[week_mask, "lstm_pred_kw"],
                 color="tab:purple", lw=1.0, label="LSTM-FT")
    axes[1].set_title("Zoom: 2026-03-16..22"); axes[1].set_ylabel("Load (kW)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "p2p_trajectory_H96.png", dpi=120)
    plt.close(fig)

    # 4. Residual scatter
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(np.abs(res_xgb), np.abs(res_lstm), s=2, alpha=0.25)
    lim = max(np.abs(res_xgb).max(), np.abs(res_lstm).max())
    ax.plot([0, lim], [0, lim], color="black", lw=0.7, ls="--")
    ax.set_xlabel("|XGB residual| (kW)")
    ax.set_ylabel("|LSTM-FT residual| (kW)")
    ax.set_title(f"Per-timestamp |residual| H=96  "
                 f"(below diagonal = LSTM better, {pct_lstm_better:.1f}% of points)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "residual_scatter_H96.png", dpi=120)
    plt.close(fig)

    print(f"\nDone. Outputs in: {OUT_DIR}")
    print(f"\n  March 2026 H=96 NRMSE (point-to-point matched timestamps)")
    print(f"    XGB best (extended+YoY)  : {m_xgb['nrmse_pct']:6.2f}%   "
          f"RMSE={m_xgb['rmse']:.4f}  MAE={m_xgb['mae']:.4f}")
    print(f"    LSTM-FT                   : {m_lstm['nrmse_pct']:6.2f}%   "
          f"RMSE={m_lstm['rmse']:.4f}  MAE={m_lstm['mae']:.4f}")
    delta = m_xgb['nrmse_pct'] - m_lstm['nrmse_pct']
    winner = "LSTM-FT" if delta > 0 else "XGB best"
    print(f"    >>> WINNER: {winner}  ({abs(delta):.2f} pp better)")
    print(f"    LSTM beats XGB at {pct_lstm_better:.1f}% of matched timestamps")


if __name__ == "__main__":
    main()
