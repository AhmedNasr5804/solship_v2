"""Seq2Seq GRU forecaster for the Site-1 (original) dataset.

Architecture: open-loop encoder-decoder (no autoregressive feedback at decode
time, so no exposure bias / no error compounding).

  Encoder: GRU over the past L=96 timesteps of [load, temp, calendar].
  Decoder: GRU over the next H=96 timesteps of future calendar features only,
           initialised from the encoder's final hidden state.
  Head:    Linear projection from decoder hidden state to a scalar load value
           at each future timestep.

Causality (the judges will scrutinise this):
  - The encoder only sees data with index < t (the window start).
  - The decoder only sees CALENDAR features at indices [t, t+H), which are
    fully deterministic from the timestamp -- no leak.
  - Future temperature is NOT used as an input (it would be future weather and
    we have no real forecast).
  - Future load is NEVER passed to the model. It is only consumed by the loss
    function during training.

A single trained model produces a 96-step forecast. To evaluate at H<96 we
simply slice the first H predictions, which corresponds exactly to "issue a
24-h-ahead forecast and act on the first H steps before re-forecasting."

Splits: train 2024-01-01..2024-09-30, val 2024-10-01..2024-12-31, test 2025.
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
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "ENERGY_Hackathon_DataSet.csv"
OUT_DIR = HERE / "forecaster_outputs" / "lstm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Splits ----------------------------------------------------------------
TRAIN_START = pd.Timestamp("2024-01-01 00:00:00")
TRAIN_END = pd.Timestamp("2024-09-30 23:45:00")
VAL_START = pd.Timestamp("2024-10-01 00:00:00")
VAL_END = pd.Timestamp("2024-12-31 23:45:00")
TEST_START = pd.Timestamp("2025-01-01 00:00:00")
TEST_END = pd.Timestamp("2025-12-31 23:59:00")

# ---- Hyperparameters -------------------------------------------------------
L = 96                  # past-window length (24h)
H_TRAIN = 96            # train decoder length (24h)
HIDDEN = 128
NUM_LAYERS = 2
DROPOUT = 0.2
LR = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 50
PATIENCE = 6
HUBER_DELTA = 1.0

EVAL_HORIZONS = [1, 4, 24, 96]

# Italian holidays (same list as the XGBoost forecaster)
ITALIAN_HOLIDAYS = pd.to_datetime([
    "2024-01-01", "2024-01-06", "2024-04-01", "2024-04-25",
    "2024-05-01", "2024-06-02", "2024-08-15", "2024-11-01",
    "2024-12-08", "2024-12-25", "2024-12-26",
    "2025-01-01", "2025-01-06", "2025-04-21", "2025-04-25",
    "2025-05-01", "2025-06-02", "2025-08-15", "2025-11-01",
    "2025-12-08", "2025-12-25", "2025-12-26",
]).normalize()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)


# ----------------------------------------------------------------------------
# Data loading + cleaning + feature columns
# ----------------------------------------------------------------------------
def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    # Forward-fill missing prices, interpolate temperature, fix zero-load events
    df["Selling_price_eur_kwh"] = df["Selling_price_eur_kwh"].ffill()
    df["buying_price_eur_kwh"] = df["buying_price_eur_kwh"].ffill()
    df["temperature_celsius"] = df["temperature_celsius"].interpolate(limit=8).ffill().bfill()
    s = df["load_p"].mask(df["load_p"] == 0)
    df["load_p"] = s.interpolate(limit=4).ffill().bfill().clip(lower=0)
    return df


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["minute_of_hour"] = ts.dt.minute
    h = df["hour"] + df["minute_of_hour"] / 60
    df["hour_sin"] = np.sin(2 * np.pi * h / 24)
    df["hour_cos"] = np.cos(2 * np.pi * h / 24)
    dow = ts.dt.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    month = ts.dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["is_weekend"] = (dow >= 5).astype(np.float32)
    df["is_holiday"] = ts.dt.normalize().isin(ITALIAN_HOLIDAYS).astype(np.float32)

    # Italian Time-of-Use bands (deterministic from timestamp - safe as future feature)
    is_hol = df["is_holiday"] == 1
    is_sun = dow == 6
    is_sat = dow == 5
    is_wd = (~is_hol) & (dow < 5)
    h_int = df["hour"]
    df["is_F1"] = (is_wd & (h_int >= 8) & (h_int < 19)).astype(np.float32)
    df["is_F2"] = (
        (is_wd & (((h_int >= 7) & (h_int < 8)) | ((h_int >= 19) & (h_int < 23))))
        | (is_sat & (~is_hol) & (h_int >= 7) & (h_int < 23))
    ).astype(np.float32)
    df["is_F3"] = (1 - df["is_F1"] - df["is_F2"]).astype(np.float32)
    return df


# Past sequence channels: 2 numeric (z-scored) + 11 calendar
PAST_NUMERIC = ["load_p", "temperature_celsius"]
CAL_FEATURES = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "is_weekend", "is_holiday",
    "is_F1", "is_F2", "is_F3",
]

N_PAST_FEAT = len(PAST_NUMERIC) + len(CAL_FEATURES)   # 13
N_FUTURE_FEAT = len(CAL_FEATURES)                      # 11


# ----------------------------------------------------------------------------
# Sliding-window dataset
# ----------------------------------------------------------------------------
class SeqWindowDataset(Dataset):
    """
    Each item is (past_seq, future_cal, future_load) for a window starting at
    index `t`:
        past_seq:    array (L, N_PAST_FEAT)  -- data at indices [t-L, t)
        future_cal:  array (H, N_FUTURE_FEAT) -- calendar at indices [t, t+H)
        future_load: array (H,)              -- load at indices [t, t+H)
                                                (target only, not fed in)

    `start_indices` controls which `t` values are valid windows. The caller is
    responsible for ensuring t-L >= 0 and t+H-1 < total_len.
    """

    def __init__(self, past_arr: np.ndarray, future_cal_arr: np.ndarray,
                 load_arr: np.ndarray, start_indices: np.ndarray, L: int, H: int):
        self.past = past_arr.astype(np.float32)
        self.fcal = future_cal_arr.astype(np.float32)
        self.load = load_arr.astype(np.float32)
        self.starts = start_indices.astype(np.int64)
        self.L = L
        self.H = H

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        t = int(self.starts[i])
        past = self.past[t - self.L:t]              # (L, F_past)
        fcal = self.fcal[t:t + self.H]              # (H, F_fut)
        fload = self.load[t:t + self.H]             # (H,)
        return (
            torch.from_numpy(past),
            torch.from_numpy(fcal),
            torch.from_numpy(fload),
        )


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class Seq2SeqGRU(nn.Module):
    """Open-loop encoder-decoder GRU. No autoregressive feedback at decode time."""

    def __init__(self, n_past: int, n_future: int,
                 hidden: int = HIDDEN, num_layers: int = NUM_LAYERS,
                 dropout: float = DROPOUT, h_max: int = H_TRAIN):
        super().__init__()
        self.encoder = nn.GRU(
            input_size=n_past, hidden_size=hidden, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.GRU(
            input_size=n_future, hidden_size=hidden, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.h_max = h_max

    def forward(self, past_seq: torch.Tensor, future_cal: torch.Tensor) -> torch.Tensor:
        # past_seq:   (B, L, F_past)
        # future_cal: (B, H, F_future)
        _, h = self.encoder(past_seq)               # h: (num_layers, B, hidden)
        out, _ = self.decoder(future_cal, h)        # out: (B, H, hidden)
        y = self.head(out).squeeze(-1)              # (B, H)
        return y


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def metrics_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    nrmse = rmse / float(np.mean(y_true)) * 100
    bias = float(np.mean(err))
    return dict(rmse=rmse, mae=mae, nrmse_pct=nrmse, bias=bias)


def make_train_starts(train_lo: int, train_hi: int, L: int, H: int) -> np.ndarray:
    """Window starts t such that [t-L, t+H-1] is fully inside [train_lo, train_hi]."""
    lo = train_lo + L
    hi = train_hi - H + 1
    return np.arange(lo, hi + 1)


def make_eval_starts(eval_lo: int, eval_hi: int, total_len: int,
                     L: int, H: int, stride: int) -> np.ndarray:
    """Non-overlapping windows for fair eval; past can extend before eval_lo
    (that data was observed by the time the forecast is issued)."""
    lo = max(eval_lo, L)
    hi = min(eval_hi - H + 1, total_len - H)
    return np.arange(lo, hi + 1, stride)


# ----------------------------------------------------------------------------
# Train + evaluate
# ----------------------------------------------------------------------------
def train_model(model, train_loader, val_loader, max_epochs: int, patience: int,
                lr: float, log_lines: list):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    loss_fn = nn.HuberLoss(delta=HUBER_DELTA)

    best_val = math.inf
    best_state = None
    bad = 0

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0; tr_n = 0
        for past, fcal, ftarget in train_loader:
            past = past.to(DEVICE, non_blocking=True)
            fcal = fcal.to(DEVICE, non_blocking=True)
            ftarget = ftarget.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            yhat = model(past, fcal)
            loss = loss_fn(yhat, ftarget)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += loss.item() * past.size(0)
            tr_n += past.size(0)
        tr_loss = tr_loss_sum / tr_n

        # Validation
        model.eval()
        val_loss_sum = 0.0; val_n = 0
        with torch.no_grad():
            for past, fcal, ftarget in val_loader:
                past = past.to(DEVICE, non_blocking=True)
                fcal = fcal.to(DEVICE, non_blocking=True)
                ftarget = ftarget.to(DEVICE, non_blocking=True)
                yhat = model(past, fcal)
                val_loss_sum += loss_fn(yhat, ftarget).item() * past.size(0)
                val_n += past.size(0)
        val_loss = val_loss_sum / val_n

        sched.step(val_loss)
        elapsed = time.time() - t0
        line = (f"epoch {epoch:>2}  train_huber={tr_loss:.4f}  "
                f"val_huber={val_loss:.4f}  lr={opt.param_groups[0]['lr']:.5f}  "
                f"elapsed={elapsed:.1f}s")
        print("  " + line)
        log_lines.append(line)

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                line = f"early stop @ epoch {epoch}  best val={best_val:.4f}"
                print("  " + line); log_lines.append(line)
                break

    model.load_state_dict(best_state)
    return model, best_val


@torch.no_grad()
def predict_dataset(model, loader, mean_load: float, std_load: float, H: int) -> np.ndarray:
    """Return predictions in original kW units, shape (n_windows, H)."""
    model.eval()
    preds = []
    for past, fcal, _ in loader:
        past = past.to(DEVICE, non_blocking=True)
        fcal = fcal.to(DEVICE, non_blocking=True)
        yhat = model(past, fcal)        # (B, H) in z-scored load units
        yhat = yhat * std_load + mean_load
        preds.append(yhat.cpu().numpy())
    return np.concatenate(preds, axis=0)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    print(f"Device: {DEVICE}")
    print("[1] Loading + cleaning")
    df = load_and_clean(DATA_PATH)
    df = add_calendar(df)
    print(f"    rows={len(df)}  range={df['timestamp'].min()} -> {df['timestamp'].max()}")

    # ---- Split indices ----
    ts = df["timestamp"]
    train_idx = np.where((ts >= TRAIN_START) & (ts <= TRAIN_END))[0]
    val_idx = np.where((ts >= VAL_START) & (ts <= VAL_END))[0]
    test_idx = np.where((ts >= TEST_START) & (ts <= TEST_END))[0]
    print(f"    train rows in period: {len(train_idx)}  "
          f"val: {len(val_idx)}  test: {len(test_idx)}")

    # ---- z-score numerics on TRAIN ONLY ----
    train_load = df.iloc[train_idx]["load_p"].values
    train_temp = df.iloc[train_idx]["temperature_celsius"].values
    mean_load, std_load = float(train_load.mean()), float(train_load.std())
    mean_temp, std_temp = float(train_temp.mean()), float(train_temp.std())
    print(f"    load mean={mean_load:.3f}  std={std_load:.3f}")
    print(f"    temp mean={mean_temp:.3f}  std={std_temp:.3f}")

    # ---- Build feature arrays ----
    load_z = ((df["load_p"] - mean_load) / std_load).values.astype(np.float32)
    temp_z = ((df["temperature_celsius"] - mean_temp) / std_temp).values.astype(np.float32)
    cal_arr = df[CAL_FEATURES].to_numpy(dtype=np.float32)
    load_raw = df["load_p"].values.astype(np.float32)

    past_arr = np.column_stack([load_z, temp_z, cal_arr])  # (N, N_PAST_FEAT)
    future_cal_arr = cal_arr                                # (N, N_FUTURE_FEAT)
    # We'll feed the SCALED load to the loss as well (so loss is in z-units;
    # we de-scale only at evaluation time).
    target_arr_z = load_z

    print("[2] Building train / val window starts")
    train_lo, train_hi = int(train_idx[0]), int(train_idx[-1])
    val_lo, val_hi = int(val_idx[0]), int(val_idx[-1])

    train_starts = make_train_starts(train_lo, train_hi, L, H_TRAIN)
    # Val starts: use non-overlapping H-stride windows entirely inside val period.
    # Past sequence at val_lo+L can extend back into late train -- that's fine.
    val_starts = make_eval_starts(val_lo, val_hi, len(df), L, H_TRAIN, stride=H_TRAIN)
    print(f"    train windows: {len(train_starts)}  val windows: {len(val_starts)}")

    # Sanity-check: every train window's past+future is inside the train period
    assert (train_starts - L >= train_lo).all() and (train_starts + H_TRAIN - 1 <= train_hi).all(), \
        "train window leak"

    train_ds = SeqWindowDataset(past_arr, future_cal_arr, target_arr_z,
                                train_starts, L, H_TRAIN)
    val_ds = SeqWindowDataset(past_arr, future_cal_arr, target_arr_z,
                              val_starts, L, H_TRAIN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

    print("[3] Building model")
    model = Seq2SeqGRU(N_PAST_FEAT, N_FUTURE_FEAT,
                       hidden=HIDDEN, num_layers=NUM_LAYERS,
                       dropout=DROPOUT, h_max=H_TRAIN).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    GRU(hidden={HIDDEN}, layers={NUM_LAYERS})  params={n_params:,}")

    print("[4] Training")
    log_lines: list = []
    log_lines.append(f"device={DEVICE}, params={n_params}, "
                     f"L={L}, H_train={H_TRAIN}, batch={BATCH_SIZE}")
    t0 = time.time()
    model, best_val = train_model(
        model, train_loader, val_loader,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, lr=LR, log_lines=log_lines,
    )
    train_secs = time.time() - t0
    print(f"    training done in {train_secs:.1f}s, best val Huber={best_val:.4f}")

    print("[5] Test evaluation @ multiple horizons")
    test_lo, test_hi = int(test_idx[0]), int(test_idx[-1])
    results = {}
    op_csv_df = None
    for H in EVAL_HORIZONS:
        # Non-overlapping windows; the model still outputs H_TRAIN steps but
        # we only score the first H of each prediction. Window stride = H.
        eval_starts = make_eval_starts(test_lo, test_hi, len(df), L, H_TRAIN, stride=H)
        if len(eval_starts) == 0:
            print(f"    H={H}: no windows"); continue
        eval_ds = SeqWindowDataset(past_arr, future_cal_arr, target_arr_z,
                                   eval_starts, L, H_TRAIN)
        eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False)

        t0 = time.time()
        preds_full = predict_dataset(model, eval_loader, mean_load, std_load, H_TRAIN)
        preds = preds_full[:, :H]                          # (n_w, H)
        actuals = np.stack([load_raw[s:s + H] for s in eval_starts])  # (n_w, H)
        elapsed = time.time() - t0

        m = metrics_block(actuals.reshape(-1), preds.reshape(-1))
        m_term = metrics_block(actuals[:, -1], preds[:, -1])
        per_step = []
        mean_y = actuals.mean()
        for h in range(H):
            err = preds[:, h] - actuals[:, h]
            per_step.append(float(np.sqrt(np.mean(err ** 2))) / mean_y * 100)
        results[H] = dict(
            n_windows=len(eval_starts), elapsed_s=elapsed,
            aggregate=m, terminal=m_term, per_step_nrmse=per_step,
        )
        print(f"    H={H:>3}  windows={len(eval_starts):>5}  "
              f"NRMSE={m['nrmse_pct']:6.2f}%  RMSE={m['rmse']:.4f}  "
              f"MAE={m['mae']:.4f}  terminal_NRMSE={m_term['nrmse_pct']:6.2f}%")

        # Save per-H CSV
        rows = []
        for i, s in enumerate(eval_starts):
            for h in range(H):
                rows.append((
                    df["timestamp"].iat[s + h],
                    float(actuals[i, h]),
                    float(preds[i, h]),
                    float(actuals[i, h] - preds[i, h]),
                    h + 1, i,
                ))
        out_df = pd.DataFrame(rows, columns=[
            "timestamp", "load_actual_kw", "load_forecast_kw",
            "residual_kw", "h_within_window", "window_idx",
        ])
        out_df.to_csv(OUT_DIR / f"forecast_2025_lstm_H{H}.csv", index=False)
        if H == 96:
            op_csv_df = out_df

    # ---- Compare table vs prior XGBoost results -------------------------------
    print("[6] Writing summary")
    xgb_recursive = {1: 47.05, 4: 60.63, 24: 71.97, 96: 77.00}     # from handover
    xgb_direct = {4: 64.18, 24: 75.82, 96: 70.20}

    with open(OUT_DIR / "lstm_metrics.txt", "w") as f:
        f.write("Seq2Seq GRU forecaster -- Site 1, 2025 test\n")
        f.write("=" * 64 + "\n\n")
        f.write(f"Device: {DEVICE}\n")
        f.write(f"Model: GRU(hidden={HIDDEN}, layers={NUM_LAYERS}, dropout={DROPOUT})\n")
        f.write(f"L={L}  H_train={H_TRAIN}  batch={BATCH_SIZE}  lr={LR}\n")
        f.write(f"Params: {n_params:,}\n")
        f.write(f"Train wall-clock: {train_secs:.1f}s   "
                f"best val Huber: {best_val:.4f}\n\n")
        f.write("Per-horizon comparison vs prior XGBoost results:\n")
        f.write(f"  {'H':>4} {'LSTM agg%':>10} {'LSTM term%':>11} "
                f"{'XGB rec%':>10} {'XGB direct%':>12}\n")
        for H in EVAL_HORIZONS:
            if H not in results:
                continue
            agg = results[H]["aggregate"]["nrmse_pct"]
            term = results[H]["terminal"]["nrmse_pct"]
            xr = xgb_recursive.get(H, float("nan"))
            xd = xgb_direct.get(H, float("nan"))
            f.write(f"  {H:>4} {agg:>9.2f}% {term:>10.2f}% "
                    f"{xr:>9.2f}% {xd:>11.2f}%\n")
        f.write("\nFull metric blocks:\n")
        for H in EVAL_HORIZONS:
            if H not in results:
                continue
            r = results[H]
            f.write(f"\n  H = {H}  (n_windows={r['n_windows']}, time={r['elapsed_s']:.2f}s)\n")
            for k, v in r["aggregate"].items():
                f.write(f"    aggregate.{k:8s} = {v:.4f}\n")
            for k, v in r["terminal"].items():
                f.write(f"    terminal.{k:8s} = {v:.4f}\n")

    def _json_safe(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(f"not json-serializable: {type(o).__name__}")

    with open(OUT_DIR / "lstm_metrics.json", "w") as f:
        json.dump({
            "model": dict(hidden=HIDDEN, num_layers=NUM_LAYERS, dropout=DROPOUT,
                          L=L, H_train=H_TRAIN, n_params=int(n_params)),
            "train": dict(epochs_run=len([l for l in log_lines if l.startswith("epoch")]),
                          best_val_huber=float(best_val), train_secs=float(train_secs)),
            "results": {str(H): r for H, r in results.items()},
        }, f, indent=2, default=_json_safe)

    with open(OUT_DIR / "training_log.txt", "w") as f:
        f.write("\n".join(log_lines))

    # Save model
    torch.save({
        "state_dict": model.state_dict(),
        "n_past_feat": N_PAST_FEAT, "n_future_feat": N_FUTURE_FEAT,
        "hidden": HIDDEN, "num_layers": NUM_LAYERS, "dropout": DROPOUT,
        "L": L, "H_train": H_TRAIN,
        "load_mean": mean_load, "load_std": std_load,
        "temp_mean": mean_temp, "temp_std": std_temp,
        "past_feat_order": ["load_p", "temperature_celsius"] + CAL_FEATURES,
        "future_feat_order": CAL_FEATURES,
    }, OUT_DIR / "model_lstm.pt")

    # Plots
    Hs = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(Hs, [results[H]["aggregate"]["nrmse_pct"] for H in Hs], "o-",
            label="LSTM seq2seq (all-step)")
    ax.plot(Hs, [results[H]["terminal"]["nrmse_pct"] for H in Hs], "s--",
            label="LSTM seq2seq (terminal)")
    ax.plot(Hs, [xgb_recursive[H] for H in Hs], "^:", label="XGB recursive (handover)")
    ax.set_xscale("log")
    ax.set_xticks(Hs); ax.set_xticklabels([str(h) for h in Hs])
    ax.set_xlabel("Horizon H (15-min steps)"); ax.set_ylabel("NRMSE (%)")
    ax.set_title("Site 1 -- LSTM vs XGBoost across horizons")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "lstm_vs_xgb_horizons.png", dpi=120)
    plt.close(fig)

    if 96 in results:
        ps = results[96]["per_step_nrmse"]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(np.arange(1, len(ps) + 1), ps, lw=1.4, label="LSTM seq2seq H=96")
        ax.set_xlabel("Step within H=96 window"); ax.set_ylabel("NRMSE (%)")
        ax.set_title("Site 1 -- per-step NRMSE inside H=96 window")
        ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "lstm_per_step_H96.png", dpi=120)
        plt.close(fig)

        # March-week-3 zoom for visual sanity
        if op_csv_df is not None:
            op = op_csv_df.sort_values("timestamp").reset_index(drop=True)
            week = (op["timestamp"] >= "2025-03-17") & (op["timestamp"] < "2025-03-24")
            fig, ax = plt.subplots(figsize=(13, 4))
            ax.plot(op.loc[week, "timestamp"], op.loc[week, "load_actual_kw"],
                    color="black", lw=1.0, label="actual")
            ax.plot(op.loc[week, "timestamp"], op.loc[week, "load_forecast_kw"],
                    color="tab:purple", lw=1.0, alpha=0.85, label="LSTM H=96")
            ax.set_title("Site 1 -- 2025-03-17..23 LSTM H=96 forecast")
            ax.set_ylabel("Load (kW)"); ax.legend(loc="upper right")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(OUT_DIR / "march_week3_lstm_H96.png", dpi=120)
            plt.close(fig)

    print(f"\nDone. Outputs in: {OUT_DIR}")
    print("  - model_lstm.pt")
    print("  - lstm_metrics.txt / .json")
    print("  - training_log.txt")
    for H in EVAL_HORIZONS:
        if H in results:
            print(f"  - forecast_2025_lstm_H{H}.csv")
    print("  - lstm_vs_xgb_horizons.png")
    print("  - lstm_per_step_H96.png")
    if 96 in results:
        print("  - march_week3_lstm_H96.png")

    print("\nSUMMARY (NRMSE %):")
    print(f"  {'H':>4} {'LSTM agg':>10} {'LSTM term':>11} {'XGB rec':>10} {'XGB direct':>11}")
    for H in EVAL_HORIZONS:
        if H not in results:
            continue
        agg = results[H]["aggregate"]["nrmse_pct"]
        term = results[H]["terminal"]["nrmse_pct"]
        xr = xgb_recursive.get(H, float("nan"))
        xd = xgb_direct.get(H, float("nan"))
        xd_s = f"{xd:>10.2f}%" if not math.isnan(xd) else f"{'-':>10s} "
        print(f"  {H:>4} {agg:>9.2f}% {term:>10.2f}% {xr:>9.2f}% {xd_s}")


if __name__ == "__main__":
    main()
