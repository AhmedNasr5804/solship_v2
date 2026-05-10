"""make_dispatch_plot.py -- April Week 3 dispatch plot for H=96 stride-1 controller.

Runs H=96 stride-1 LP on April 2025 only, then plots Week 3 (Apr 14-20).
Saves: controller_outputs/v2/apr_week3_dispatch_h96.png
"""

from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecaster import prepare_feature_matrix, train_pipeline, DATA_PATH
from rolling_horizon import RecursiveRollingForecaster

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "controller_outputs" / "v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAP_KWH    = 16.0
P_BATT_MAX = 8.0
P_GRID_MAX = 6.0
ETA        = float(np.sqrt(0.9))
DT         = 0.25
SOC_MIN    = 0.05
SOC_MAX    = 0.95


def solve_lp(soc0, load_fc, pv_fc, buy, sell, terminal_value=0.05):
    H = len(load_fc)
    n = 4 * H
    bounds = ([(0.0, P_BATT_MAX)] * H + [(0.0, P_BATT_MAX)] * H
              + [(0.0, P_GRID_MAX)] * H + [(0.0, P_GRID_MAX)] * H)
    c = np.zeros(n)
    c[2*H:3*H] =  buy * DT
    c[3*H:4*H] = -sell * DT
    c[0:H]    += -terminal_value * ETA * DT
    c[H:2*H]  += +terminal_value * DT / ETA

    A_eq = np.zeros((H, n))
    b_eq = load_fc - pv_fc
    rng = np.arange(H)
    A_eq[rng, rng]     = -1.0
    A_eq[rng, H+rng]   = +1.0
    A_eq[rng, 2*H+rng] = +1.0
    A_eq[rng, 3*H+rng] = -1.0

    pc_coef = ETA * DT / CAP_KWH
    pd_coef = -DT / (ETA * CAP_KWH)
    tri = np.tri(H, dtype=float)
    A_ub = np.zeros((2*H, n))
    b_ub = np.zeros(2*H)
    A_ub[:H, 0:H]   = tri * pc_coef
    A_ub[:H, H:2*H] = tri * pd_coef
    b_ub[:H]        = 1.0 - soc0
    A_ub[H:, 0:H]   = -tri * pc_coef
    A_ub[H:, H:2*H] = -tri * pd_coef
    b_ub[H:]        = soc0

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs", options={"disp": False})
    if not res.success:
        return None
    x = res.x
    return x[0:H], x[H:2*H], x[2*H:3*H], x[3*H:4*H]


def execute_step(p_b_plan, actual_load, actual_pv, buy, sell, soc):
    p_b = float(np.clip(p_b_plan, -P_BATT_MAX, P_BATT_MAX))
    if p_b > 0:
        max_disch = soc * CAP_KWH * ETA / DT
        p_b = min(p_b, max_disch)
    else:
        max_chg = (1.0 - soc) * CAP_KWH / (ETA * DT)
        p_b = max(p_b, -max_chg)

    p_g = actual_load - actual_pv - p_b
    if p_g > P_GRID_MAX:
        extra = p_g - P_GRID_MAX
        extra = min(extra, P_BATT_MAX - max(0.0, p_b))
        extra = min(extra, soc * CAP_KWH * ETA / DT - max(0.0, p_b))
        p_b += extra
        p_g = min(actual_load - actual_pv - p_b, P_GRID_MAX)
    elif p_g < -P_GRID_MAX:
        extra = -P_GRID_MAX - p_g
        extra = min(extra, P_BATT_MAX - max(0.0, -p_b))
        extra = min(extra, (1.0 - soc) * CAP_KWH / (ETA * DT) - max(0.0, -p_b))
        p_b -= extra
        p_g = max(actual_load - actual_pv - p_b, -P_GRID_MAX)

    if p_b >= 0:
        new_soc = soc - p_b * DT / (ETA * CAP_KWH)
    else:
        new_soc = soc + (-p_b) * ETA * DT / CAP_KWH
    new_soc = float(np.clip(new_soc, 0.0, 1.0))
    cost = p_g * buy * DT if p_g >= 0 else p_g * sell * DT
    return float(p_b), float(p_g), new_soc, float(cost)


def main():
    print("Loading data and training ensemble...")
    df_raw, feat_df = prepare_feature_matrix(DATA_PATH)
    pipeline  = train_pipeline(feat_df)
    models    = pipeline["models"]
    weights   = pipeline["weights"]
    bias      = pipeline["global_bias"]
    feat_cols = pipeline["feature_cols"]
    X_full    = feat_df[feat_cols].to_numpy(dtype=np.float32)
    y_full    = feat_df["load_p"].to_numpy(dtype=np.float32)
    ts_full   = feat_df["timestamp"]
    print(f"  X_full: {X_full.shape}")

    rfcaster = RecursiveRollingForecaster(models, weights, bias, feat_cols)

    print("Loading raw 2025 dataset...")
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["Selling_price_eur_kwh"] = df["Selling_price_eur_kwh"].ffill()
    df["buying_price_eur_kwh"]  = df["buying_price_eur_kwh"].ffill()
    s = df["load_p"].mask(df["load_p"] == 0)
    df["load_p"] = s.interpolate(limit=4).ffill().bfill().clip(lower=0)
    df2025 = df[df["timestamp"].dt.year == 2025].reset_index(drop=True)

    m_start = pd.Timestamp("2025-04-01")
    m_end   = pd.Timestamp("2025-04-30 23:45")
    mask    = (df2025["timestamp"] >= m_start) & (df2025["timestamp"] <= m_end)
    sub     = df2025[mask].reset_index(drop=True)
    N       = len(sub)
    ts_month = sub["timestamp"].to_numpy()
    load  = sub["load_p"].to_numpy(dtype=np.float64)
    pv    = sub["pv_p"].to_numpy(dtype=np.float64)
    buy   = sub["buying_price_eur_kwh"].to_numpy(dtype=np.float64)
    sell  = sub["Selling_price_eur_kwh"].to_numpy(dtype=np.float64)
    print(f"  April: N={N}")

    feat_mask = (ts_full >= m_start) & (ts_full <= m_end)
    feat_idx  = np.where(feat_mask)[0]
    start_idx = int(feat_idx[0])
    H = 96

    print(f"Generating stride-1 forecasts H={H}...")
    max_valid = X_full.shape[0] - H
    N_fc = min(N, max_valid - start_idx)
    start_indices = np.arange(start_idx, start_idx + N_fc, dtype=np.int64)
    preds, actuals, timing = rfcaster.rolling_forecast(X_full, y_full, start_indices, H)
    forecasts = np.asarray(preds, dtype=np.float32)
    print(f"  forecasts shape: {forecasts.shape}")

    print("Running H=96 stride-1 LP controller...")
    p_batt = np.zeros(N_fc)
    p_grid = np.zeros(N_fc)
    soc_arr = np.empty(N_fc + 1)
    soc_arr[0] = 0.5
    cost_arr = np.zeros(N_fc)
    soc = 0.5
    n_fail = 0

    for t in range(N_fc):
        load_fc = np.clip(forecasts[t], 0.0, None)
        pv_win  = pv[t:t+H]  if t+H <= N_fc else np.pad(pv[t:N_fc],  (0, t+H-N_fc), "edge")
        buy_win = buy[t:t+H] if t+H <= N_fc else np.pad(buy[t:N_fc], (0, t+H-N_fc), "edge")
        sel_win = sell[t:t+H] if t+H <= N_fc else np.pad(sell[t:N_fc],(0, t+H-N_fc), "edge")

        res = solve_lp(soc, load_fc, pv_win, buy_win, sel_win)
        if res is None:
            n_fail += 1
            p_b_plan = 0.0
        else:
            pc, pd_, _, _ = res
            p_b_plan = float(pd_[0] - pc[0])

        p_b_act, p_g, soc, cost = execute_step(p_b_plan, load[t], pv[t], buy[t], sell[t], soc)
        p_batt[t] = p_b_act
        p_grid[t] = p_g
        soc_arr[t+1] = soc
        cost_arr[t] = cost

    print(f"  LP failures: {n_fail}/{N_fc}  total bill: EUR {cost_arr.sum():.2f}")

    # ------ Week 3: April 14-20 (Mon-Sun) ------
    w3_start = pd.Timestamp("2025-04-14")
    w3_end   = pd.Timestamp("2025-04-20 23:45")
    ts_pd    = pd.to_datetime(ts_month[:N_fc])
    w3_mask  = (ts_pd >= w3_start) & (ts_pd <= w3_end)
    ts_w3    = ts_pd[w3_mask]
    load_w3  = load[:N_fc][w3_mask]
    pv_w3    = pv[:N_fc][w3_mask]
    pb_w3    = p_batt[w3_mask]
    pg_w3    = p_grid[w3_mask]
    soc_w3   = soc_arr[:-1][w3_mask]
    buy_w3   = buy[:N_fc][w3_mask]

    print(f"  Week 3 points: {w3_mask.sum()}")

    # ------ Plot ------
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2.5, 2.5, 1.5]})
    fig.suptitle("April 2025  Week 3 (Apr 14–20)  |  H=96 Stride-1 LP Controller",
                 fontsize=13, fontweight="bold", y=0.98)

    # Panel 1: Power flows
    ax = axes[0]
    ax.plot(ts_w3, load_w3, color="#1A5276", lw=1.2, label="Load (actual)")
    ax.plot(ts_w3, pv_w3,   color="#F4D03F", lw=1.2, label="PV (actual)")
    ax.fill_between(ts_w3, 0, pv_w3, color="#F4D03F", alpha=0.2)
    ax.fill_between(ts_w3, 0, pb_w3,
                    where=pb_w3 > 0, color="#E74C3C", alpha=0.55, label="Battery discharge")
    ax.fill_between(ts_w3, 0, pb_w3,
                    where=pb_w3 < 0, color="#2ECC71", alpha=0.55, label="Battery charge")
    ax.set_ylabel("Power (kW)")
    ax.set_ylim(-P_BATT_MAX - 0.5, None)
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.legend(loc="upper left", fontsize=8, ncol=4)
    ax.set_title("Power flows", fontsize=9, loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 2: Grid import/export
    ax = axes[1]
    ax.fill_between(ts_w3, 0, pg_w3,
                    where=pg_w3 >= 0, color="#2471A3", alpha=0.7, label="Grid import")
    ax.fill_between(ts_w3, 0, pg_w3,
                    where=pg_w3 < 0,  color="#1ABC9C", alpha=0.7, label="Grid export")
    ax.axhline(P_GRID_MAX, color="grey", lw=0.7, ls=":", label=f"Grid limit ±{P_GRID_MAX}kW")
    ax.axhline(-P_GRID_MAX, color="grey", lw=0.7, ls=":")
    ax.set_ylabel("Grid power (kW)")
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    ax.set_title("Grid exchange (+ = import, – = export)", fontsize=9, loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 3: SoC + tariff
    ax3 = axes[2]
    ax3.plot(ts_w3, soc_w3 * 100, color="#8E44AD", lw=1.5, label="SoC (%)")
    ax3.set_ylabel("SoC (%)")
    ax3.set_ylim(0, 105)
    ax3.axhline(SOC_MIN * 100, color="#E74C3C", lw=0.7, ls="--", alpha=0.6)
    ax3.axhline(SOC_MAX * 100, color="#2ECC71", lw=0.7, ls="--", alpha=0.6)

    ax3b = ax3.twinx()
    ax3b.step(ts_w3, buy_w3, where="post", color="#E67E22", lw=0.9, alpha=0.6, label="Buy price")
    ax3b.set_ylabel("€/kWh", color="#E67E22", fontsize=8)
    ax3b.tick_params(axis="y", labelcolor="#E67E22")

    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8, ncol=2)
    ax3.set_title("State of Charge + tariff", fontsize=9, loc="left")
    ax3.spines[["top", "right"]].set_visible(False)

    # X-axis formatting
    axes[-1].xaxis.set_major_locator(mdates.DayLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a\n%b %d"))
    axes[-1].xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
    plt.setp(axes[-1].get_xticklabels(), fontsize=8)

    # Annotation box
    bill_w3 = float(cost_arr[w3_mask].sum())
    fig.text(0.99, 0.01, f"Week 3 bill: €{bill_w3:.2f}  |  April total: €{cost_arr.sum():.2f}",
             ha="right", va="bottom", fontsize=8, color="grey")

    plt.tight_layout(rect=[0, 0.01, 1, 0.97])
    out_path = OUT_DIR / "apr_week3_dispatch_h96.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
