"""make_submission.py -- Generate hackathon submission files.

Outputs (in submission/ folder):
  solship_submission.xlsx   -- multi-sheet Excel with all required data
  bills_savings_plot.png    -- screenshot-ready bills & savings chart
"""

from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecaster import prepare_feature_matrix, train_pipeline, DATA_PATH
from rolling_horizon import RecursiveRollingForecaster

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# System constants
CAP_KWH    = 16.0
P_BATT_MAX = 8.0
P_GRID_MAX = 6.0
ETA        = float(np.sqrt(0.9))
DT         = 0.25

MONTHS = {
    "April_2025":     (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-30 23:45")),
    "September_2025": (pd.Timestamp("2025-09-01"), pd.Timestamp("2025-09-30 23:45")),
}

# Pre-computed reference bills (from prior runs)
REFERENCE_BILLS = {
    "Baseline_B":       {"April_2025": 26.08, "September_2025": 42.87},
    "Baseline_A":       {"April_2025": -5.39, "September_2025":  7.86},
    "Controller_H96":   {"April_2025": -0.05, "September_2025": 16.04},  # our best
    "Oracle_H24":       {"April_2025": -7.96, "September_2025": 12.59},
}


# ── LP helpers ────────────────────────────────────────────────────────────────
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
        p_b = min(p_b, soc * CAP_KWH * ETA / DT)
    else:
        p_b = max(p_b, -(1.0 - soc) * CAP_KWH / (ETA * DT))
    p_g = actual_load - actual_pv - p_b
    if p_g > P_GRID_MAX:
        extra = min(p_g - P_GRID_MAX, P_BATT_MAX - max(0.0, p_b),
                    soc * CAP_KWH * ETA / DT - max(0.0, p_b))
        p_b += extra
        p_g = min(actual_load - actual_pv - p_b, P_GRID_MAX)
    elif p_g < -P_GRID_MAX:
        extra = min(-P_GRID_MAX - p_g, P_BATT_MAX - max(0.0, -p_b),
                    (1.0 - soc) * CAP_KWH / (ETA * DT) - max(0.0, -p_b))
        p_b -= extra
        p_g = max(actual_load - actual_pv - p_b, -P_GRID_MAX)
    new_soc = (soc - p_b * DT / (ETA * CAP_KWH) if p_b >= 0
               else soc + (-p_b) * ETA * DT / CAP_KWH)
    new_soc = float(np.clip(new_soc, 0.0, 1.0))
    cost = p_g * buy * DT if p_g >= 0 else p_g * sell * DT
    return float(p_b), float(p_g), new_soc, float(cost)


def run_lp_stride1(load, pv, buy, sell, forecasts_H, H, soc0=0.5):
    N = len(load)
    p_batt   = np.zeros(N)
    p_grid   = np.zeros(N)
    soc_arr  = np.empty(N + 1); soc_arr[0] = soc0
    cost_arr = np.zeros(N)
    soc = soc0
    for t in range(N):
        load_fc = np.clip(forecasts_H[t], 0.0, None)
        def _pad(arr):
            return arr[t:t+H] if t+H <= N else np.pad(arr[t:], (0, t+H-N), "edge")
        res = solve_lp(soc, load_fc, _pad(pv), _pad(buy), _pad(sell))
        p_b_plan = float(res[1][0] - res[0][0]) if res is not None else 0.0
        p_b, p_g, soc, cost = execute_step(p_b_plan, load[t], pv[t], buy[t], sell[t], soc)
        p_batt[t] = p_b; p_grid[t] = p_g; soc_arr[t+1] = soc; cost_arr[t] = cost
    return p_batt, p_grid, soc_arr, cost_arr


def baseline_A(load, pv, batt_raw, buy, sell, soc0=0.5):
    N = len(load)
    soc = np.empty(N + 1); soc[0] = soc0
    pb = np.zeros(N); pg = np.zeros(N); cost = np.zeros(N)
    for t in range(N):
        b = float(np.clip(batt_raw[t], -P_BATT_MAX, P_BATT_MAX))
        ns = soc[t] - b * DT / (ETA * CAP_KWH) if b >= 0 else soc[t] + (-b) * ETA * DT / CAP_KWH
        if ns < 0.0: b = soc[t] * ETA * CAP_KWH / DT; ns = 0.0
        elif ns > 1.0: b = -((1.0 - soc[t]) * CAP_KWH / (ETA * DT)); ns = 1.0
        pb[t] = b; soc[t+1] = ns
        g = float(np.clip(load[t] - pv[t] - b, -P_GRID_MAX, P_GRID_MAX))
        pg[t] = g; cost[t] = g * buy[t] * DT if g >= 0 else g * sell[t] * DT
    return pb, pg, soc, cost


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Solship Hackathon -- Submission Generator")
    print("=" * 60)

    # 1. Train model
    print("\n[1] Training ensemble...")
    df_raw, feat_df = prepare_feature_matrix(DATA_PATH)
    pipeline  = train_pipeline(feat_df)
    models    = pipeline["models"]
    weights   = pipeline["weights"]
    bias      = pipeline["global_bias"]
    feat_cols = pipeline["feature_cols"]
    X_full    = feat_df[feat_cols].to_numpy(dtype=np.float32)
    y_full    = feat_df["load_p"].to_numpy(dtype=np.float32)
    ts_full   = feat_df["timestamp"]
    rfcaster  = RecursiveRollingForecaster(models, weights, bias, feat_cols)
    print(f"   X_full: {X_full.shape}")

    # 2. Load raw dataset
    print("\n[2] Loading raw dataset...")
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["Selling_price_eur_kwh"] = df["Selling_price_eur_kwh"].ffill()
    df["buying_price_eur_kwh"]  = df["buying_price_eur_kwh"].ffill()
    s = df["load_p"].mask(df["load_p"] == 0)
    df["load_p"] = s.interpolate(limit=4).ffill().bfill().clip(lower=0)
    df2025 = df[df["timestamp"].dt.year == 2025].reset_index(drop=True)

    # 3. Process each month
    sheets = {}      # Excel sheets
    month_bills = {} # for summary sheet and plot

    for month_label, (m_start, m_end) in MONTHS.items():
        print(f"\n[3] Processing {month_label}...")
        mask   = (df2025["timestamp"] >= m_start) & (df2025["timestamp"] <= m_end)
        sub    = df2025[mask].reset_index(drop=True)
        N      = len(sub)
        ts_arr = sub["timestamp"].to_numpy()
        load   = sub["load_p"].to_numpy(dtype=np.float64)
        pv     = sub["pv_p"].to_numpy(dtype=np.float64)
        buy    = sub["buying_price_eur_kwh"].to_numpy(dtype=np.float64)
        sell   = sub["Selling_price_eur_kwh"].to_numpy(dtype=np.float64)
        braw   = sub["battery_p"].to_numpy(dtype=np.float64)
        print(f"   N={N}  load_mean={load.mean():.3f}kW")

        # Find feat_df start index
        fm    = (ts_full >= m_start) & (ts_full <= m_end)
        fidx  = np.where(fm)[0]
        si    = int(fidx[0])
        H     = 96

        # Generate stride-1 H=96 forecasts
        print(f"   Generating stride-1 H={H} forecasts...")
        max_valid = X_full.shape[0] - H
        N_fc = min(N, max_valid - si)
        start_indices = np.arange(si, si + N_fc, dtype=np.int64)
        preds, actuals, _ = rfcaster.rolling_forecast(X_full, y_full, start_indices, H)
        forecasts = np.asarray(preds, dtype=np.float64)   # (N_fc, H)
        fc_1step = forecasts[:, 0]                         # 1-step-ahead forecast

        # Run H=96 stride-1 LP controller (our best)
        print("   Running H=96 stride-1 LP controller...")
        pb_ctrl, pg_ctrl, soc_ctrl, cost_ctrl = run_lp_stride1(
            load[:N_fc], pv[:N_fc], buy[:N_fc], sell[:N_fc], forecasts, H)

        # Baseline A
        print("   Running Baseline A...")
        pb_A, pg_A, soc_A, cost_A = baseline_A(
            load[:N_fc], pv[:N_fc], braw[:N_fc], buy[:N_fc], sell[:N_fc])

        # Baseline B (no battery)
        net_B  = np.clip(load[:N_fc] - pv[:N_fc], -P_GRID_MAX, P_GRID_MAX)
        imp_B  = np.maximum(net_B, 0.0)
        exp_B  = np.maximum(-net_B, 0.0)
        cost_B = imp_B * buy[:N_fc] * DT - exp_B * sell[:N_fc] * DT

        # Error metrics on 1-step forecast
        err    = fc_1step - load[:N_fc]
        rmse   = float(np.sqrt(np.mean(err**2)))
        mae    = float(np.mean(np.abs(err)))
        bias   = float(np.mean(err))
        nrmse  = rmse / load[:N_fc].mean() * 100

        # Cumulative cost for savings column
        cum_cost_ctrl = np.cumsum(cost_ctrl)
        cum_cost_A    = np.cumsum(cost_A)
        cum_saving    = cum_cost_A - cum_cost_ctrl   # positive = we save vs A

        # Build per-timestep DataFrame
        n = N_fc
        df_month = pd.DataFrame({
            "timestamp":              pd.to_datetime(ts_arr[:n]),
            "actual_load_kW":         np.round(load[:n], 4),
            "actual_pv_kW":           np.round(pv[:n], 4),
            "forecast_load_kW_1step": np.round(fc_1step, 4),
            "forecast_error_kW":      np.round(err, 4),
            "buy_price_eur_kwh":      np.round(buy[:n], 4),
            "sell_price_eur_kwh":     np.round(sell[:n], 4),
            # Controller output
            "ctrl_p_battery_kW":      np.round(pb_ctrl, 4),
            "ctrl_p_grid_kW":         np.round(pg_ctrl, 4),
            "ctrl_soc_pct":           np.round(soc_ctrl[:n] * 100, 2),
            "ctrl_step_cost_eur":     np.round(cost_ctrl, 5),
            "ctrl_cumulative_cost_eur": np.round(cum_cost_ctrl, 4),
            # Baseline A output
            "baseA_p_battery_kW":     np.round(pb_A, 4),
            "baseA_p_grid_kW":        np.round(pg_A, 4),
            "baseA_soc_pct":          np.round(soc_A[:n] * 100, 2),
            "baseA_step_cost_eur":    np.round(cost_A, 5),
            # Baseline B output
            "baseB_p_grid_kW":        np.round(net_B, 4),
            "baseB_step_cost_eur":    np.round(cost_B, 5),
            # Incremental saving (ctrl vs Baseline A, cumulative)
            "saving_vs_baseA_cum_eur": np.round(cum_saving, 4),
        })
        sheets[month_label] = df_month

        # Store bills
        month_bills[month_label] = {
            "Baseline_B":     float(cost_B.sum()),
            "Baseline_A":     float(cost_A.sum()),
            "Controller_H96": float(cost_ctrl.sum()),
            # Use pre-computed Oracle (Oracle needs full run; use stored values)
            "Oracle_H24":     REFERENCE_BILLS["Oracle_H24"][month_label],
        }
        print(f"   Bills -> B: {cost_B.sum():.2f}  A: {cost_A.sum():.2f}  "
              f"Ctrl: {cost_ctrl.sum():.2f}  Oracle: {month_bills[month_label]['Oracle_H24']:.2f}")

        # Build error metrics DataFrame
        sheets[f"Metrics_{month_label}"] = pd.DataFrame([{
            "Metric": "1-Step Ahead Forecast Error",
            "RMSE_kW": round(rmse, 4),
            "MAE_kW":  round(mae, 4),
            "Bias_kW": round(bias, 4),
            "NRMSE_%": round(nrmse, 2),
            "n_steps": n,
            "load_mean_kW": round(load[:n].mean(), 4),
        }])

    # 4. Summary sheet
    print("\n[4] Building summary sheet...")
    strategies = ["Baseline_B", "Baseline_A", "Controller_H96", "Oracle_H24"]
    strategy_labels = {
        "Baseline_B":     "Baseline B (no battery)",
        "Baseline_A":     "Baseline A (on-site controller)",
        "Controller_H96": "Our Controller — H=96 stride-1 LP",
        "Oracle_H24":     "Oracle H=24 (perfect foresight)",
    }
    rows = []
    for strat in strategies:
        apr = month_bills["April_2025"][strat]
        sep = month_bills["September_2025"][strat]
        tot = apr + sep
        b_A_tot = (month_bills["April_2025"]["Baseline_A"]
                   + month_bills["September_2025"]["Baseline_A"])
        rows.append({
            "Strategy":          strategy_labels[strat],
            "April_2025_EUR":    round(apr, 2),
            "September_2025_EUR":round(sep, 2),
            "Total_EUR":         round(tot, 2),
            "Saving_vs_BaseA_EUR": round(b_A_tot - tot, 2),
            "Saving_vs_BaseA_%":   round((b_A_tot - tot) / abs(b_A_tot) * 100
                                         if b_A_tot else 0, 1),
        })
    sheets["Summary_Bills"] = pd.DataFrame(rows)

    # 5. Write Excel
    print("\n[5] Writing Excel file...")
    xlsx_path = OUT_DIR / "solship_submission.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        # Sheet order
        order = ["Summary_Bills",
                 "April_2025", "Metrics_April_2025",
                 "September_2025", "Metrics_September_2025"]
        for sname in order:
            if sname in sheets:
                sheets[sname].to_excel(writer, sheet_name=sname, index=False)
    print(f"   Saved: {xlsx_path}")

    # 6. Bills & savings plot
    print("\n[6] Generating bills & savings plot...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor("#F8F9FA")

    labels     = [strategy_labels[s] for s in strategies]
    apr_bills  = [month_bills["April_2025"][s]     for s in strategies]
    sep_bills  = [month_bills["September_2025"][s] for s in strategies]
    tot_bills  = [a + b for a, b in zip(apr_bills, sep_bills)]

    colors = ["#E74C3C", "#95A5A6", "#2471A3", "#27AE60"]
    x = np.arange(len(strategies))
    w = 0.32

    # Left: per-month grouped bars
    ax = axes[0]
    ax.set_facecolor("#FDFEFE")
    b1 = ax.bar(x - w/2, apr_bills, w, label="April 2025",     color="#2471A3", alpha=0.85, zorder=3)
    b2 = ax.bar(x + w/2, sep_bills, w, label="September 2025", color="#E8A020", alpha=0.85, zorder=3)
    ax.axhline(0, color="black", lw=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" — ", "\n").replace(" (", "\n(") for s in labels],
                       fontsize=8.5, ha="center")
    ax.set_ylabel("Electricity Bill (EUR)", fontsize=10)
    ax.set_title("Monthly Bills by Strategy", fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.4, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, val in list(zip(b1, apr_bills)) + list(zip(b2, sep_bills)):
        ypos = bar.get_height()
        va   = "bottom" if ypos >= 0 else "top"
        off  = 0.4 if ypos >= 0 else -0.4
        ax.text(bar.get_x() + bar.get_width()/2, ypos + off,
                f"€{val:.2f}", ha="center", va=va, fontsize=7.5, fontweight="bold")

    # Right: total bills horizontal bar
    ax2 = axes[1]
    ax2.set_facecolor("#FDFEFE")
    ypos = np.arange(len(strategies))
    bars = ax2.barh(ypos, tot_bills, color=colors, alpha=0.85, zorder=3, height=0.55)
    ax2.axvline(0, color="black", lw=0.8, zorder=2)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([s.replace(" — ", "\n").replace(" (", "\n(") for s in labels],
                        fontsize=8.5)
    ax2.set_xlabel("Total Bill Apr + Sep (EUR)", fontsize=10)
    ax2.set_title("Total Bills & Savings vs Baseline A", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(axis="x", alpha=0.4, zorder=1)
    ax2.spines[["top", "right"]].set_visible(False)
    b_A_tot = month_bills["April_2025"]["Baseline_A"] + month_bills["September_2025"]["Baseline_A"]
    for bar, val, strat in zip(bars, tot_bills, strategies):
        save = b_A_tot - val
        label_txt = f"€{val:.2f}"
        if strat != "Baseline_A":
            label_txt += f"  (save €{save:+.2f} vs A)"
        xoff = 0.3 if val >= 0 else -0.3
        ha   = "left" if val >= 0 else "right"
        ax2.text(val + xoff, bar.get_y() + bar.get_height()/2,
                 label_txt, va="center", ha=ha, fontsize=8, fontweight="bold")

    # Annotation box
    ctrl_save = b_A_tot - (month_bills["April_2025"]["Controller_H96"] +
                           month_bills["September_2025"]["Controller_H96"])
    fig.text(0.5, 0.01,
             f"Our controller (H=96 stride-1 LP) saves €{ctrl_save:.2f} vs Baseline A  "
             f"|  System: 9kWp PV, 16kWh battery, ±8kW, Italian ToU tariff",
             ha="center", fontsize=9, color="#555555",
             bbox=dict(boxstyle="round,pad=0.3", fc="#EBF5FB", ec="#AED6F1"))

    plt.suptitle("Solship Hackathon 2026  —  Energy Optimization Results\n"
                 "Site 1 (Residential, Italy)  |  Apr + Sep 2025",
                 fontsize=13, fontweight="bold", y=1.01)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plot_path = OUT_DIR / "bills_savings_plot.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   Saved: {plot_path}")

    # 7. Print summary to console
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    df_sum = sheets["Summary_Bills"]
    print(df_sum.to_string(index=False))
    print(f"\nFiles written to: {OUT_DIR}")
    print(f"  solship_submission.xlsx")
    print(f"  bills_savings_plot.png")


if __name__ == "__main__":
    main()
