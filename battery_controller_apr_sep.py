"""Site-1 controller, scored on Apr + Sep 2025 (per instructor note).

  - Each month is treated independently with SoC = 0.5 at its start.
  - The H=96 rolling-horizon LP is re-solved every K=4 steps (hourly).
  - Baseline A uses the dataset's `battery_p` column with SoC reconstructed
    from scratch (the brief warns this column has multi-week inconsistencies;
    we report any physical-feasibility violations).
  - Baseline B is no-battery: P_grid = clip(load - pv, +-6).
  - Oracle is the same LP with actual load fed in as "forecast" (perfect
    foresight) -- upper bound on possible savings.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from battery_controller import (
    DATA_PATH, FC_DIR, CAP_KWH, P_BATT_MAX, P_GRID_MAX, ETA, DT, SOC0,
    solve_window, execute_window, run_controller, load_forecast_csv,
    bill_baseline_B,
)

OUT_DIR = Path(__file__).resolve().parent / "controller_outputs" / "apr_sep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MONTHS = {
    "April 2025":     (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-30 23:45")),
    "September 2025": (pd.Timestamp("2025-09-01"), pd.Timestamp("2025-09-30 23:45")),
}


# ----------------------------------------------------------------------------
# Baseline A with proper SoC reconstruction + feasibility check
# ----------------------------------------------------------------------------
def baseline_A_reconstructed(load: np.ndarray, pv: np.ndarray,
                             battery_p_dataset: np.ndarray,
                             buy: np.ndarray, sell: np.ndarray,
                             soc0: float = 0.5,
                             cap: float = CAP_KWH, eta: float = ETA,
                             dt: float = DT, p_max: float = P_BATT_MAX,
                             g_max: float = P_GRID_MAX) -> dict:
    """Apply the dataset's battery_p (clipped to capability) starting from
    soc0; report violations; compute the resulting bill from the *implied*
    grid power = load - pv - battery_actual, clipped to grid limits.

    Sign convention: battery_p > 0 = discharging; battery_p < 0 = charging.
    """
    N = len(load)
    soc = np.empty(N + 1)
    soc[0] = soc0
    p_batt = np.zeros(N)
    p_grid = np.zeros(N)
    cost_step = np.zeros(N)
    n_batt_clipped = 0          # how many steps were clipped to +-p_max
    n_soc_clipped = 0           # how many steps would have left [0,1]
    n_grid_clipped = 0          # how many steps had to clip grid power

    for t in range(N):
        pb_req = float(np.clip(battery_p_dataset[t], -p_max, p_max))
        if pb_req != battery_p_dataset[t]:
            n_batt_clipped += 1
        # SoC update for the requested action (discharge when pb>0)
        if pb_req >= 0:
            new_soc = soc[t] - pb_req * dt / (eta * cap)
        else:
            new_soc = soc[t] + (-pb_req) * eta * dt / cap

        # If new_soc would be outside [0,1], scale pb back to the maximum
        # action that keeps SoC inside bounds (this is what a physical
        # battery would actually do).
        if new_soc < 0.0:
            n_soc_clipped += 1
            # max discharge limited by available SoC: pb*dt/(eta*cap) <= soc[t]
            pb_req = soc[t] * eta * cap / dt
            new_soc = 0.0
        elif new_soc > 1.0:
            n_soc_clipped += 1
            # max charge limited by available headroom
            pb_req = -((1.0 - soc[t]) * cap / (eta * dt))
            new_soc = 1.0
        p_batt[t] = pb_req
        soc[t + 1] = new_soc

        # Grid power follows from physical balance with realised battery
        pg = load[t] - pv[t] - pb_req
        if pg > g_max:
            n_grid_clipped += 1; pg = g_max
        elif pg < -g_max:
            n_grid_clipped += 1; pg = -g_max
        p_grid[t] = pg
        if pg >= 0:
            cost_step[t] = pg * buy[t] * dt
        else:
            cost_step[t] = pg * sell[t] * dt

    return dict(
        bill_eur=float(cost_step.sum()),
        p_batt=p_batt, p_grid=p_grid, soc=soc,
        cost_step=cost_step,
        n_batt_clipped=n_batt_clipped,
        n_soc_clipped=n_soc_clipped,
        n_grid_clipped=n_grid_clipped,
    )


# ----------------------------------------------------------------------------
# Run a single month
# ----------------------------------------------------------------------------
def run_month(test_df: pd.DataFrame, fc_full: np.ndarray, fc_ts0: np.ndarray,
              start: pd.Timestamp, end: pd.Timestamp, label: str) -> dict:
    print(f"\n=== {label}  [{start} .. {end}] ===")
    mask = (test_df["timestamp"] >= start) & (test_df["timestamp"] <= end)
    sub = test_df.loc[mask].reset_index(drop=True)
    N = len(sub)
    load = sub["load_p"].to_numpy()
    pv = sub["pv_p"].to_numpy()
    buy = sub["buying_price_eur_kwh"].to_numpy()
    sell = sub["Selling_price_eur_kwh"].to_numpy()
    grid_actual = sub["grid_p"].to_numpy()
    batt_actual = sub["battery_p"].to_numpy()
    print(f"    rows: {N}")

    # ----- Baseline A (dataset historical with reconstructed SoC) -----
    print("  Baseline A: reconstructing SoC from dataset battery_p")
    A = baseline_A_reconstructed(load, pv, batt_actual, buy, sell, soc0=0.5)
    bill_A_raw = float(np.sum(np.maximum(grid_actual, 0.0) * buy * DT
                              - np.maximum(-grid_actual, 0.0) * sell * DT))
    print(f"    bill (reconstructed):                EUR {A['bill_eur']:>9.2f}")
    print(f"    bill (using dataset grid_p as-is):   EUR {bill_A_raw:>9.2f}")
    print(f"    SoC range over month:                [{A['soc'].min():.3f}, {A['soc'].max():.3f}]")
    print(f"    end-of-month SoC:                    {A['soc'][-1]:.3f}")
    print(f"    feasibility violations:")
    print(f"      battery_p clipped to +-{P_BATT_MAX} kW : {A['n_batt_clipped']:>5} of {N}")
    print(f"      SoC would have left [0,1]            : {A['n_soc_clipped']:>5} of {N}")
    print(f"      grid_p clipped to +-{P_GRID_MAX} kW    : {A['n_grid_clipped']:>5} of {N}")
    diff = A['bill_eur'] - bill_A_raw
    if abs(diff) > 0.5:
        print(f"    !! bill diff (reconstructed vs dataset grid_p): EUR {diff:+.2f}")

    # ----- Baseline B (no battery) -----
    bill_B, p_grid_B = bill_baseline_B(load, pv, buy, sell)
    print(f"  Baseline B (no battery):               EUR {bill_B:>9.2f}")

    # ----- Find forecast windows that fall in this month -----
    in_month = (fc_ts0 >= start) & (fc_ts0 <= end)
    fc_w_idx = np.where(in_month)[0]
    print(f"  forecast windows starting in month: {len(fc_w_idx)}")

    # Slice forecast: take only the windows for this month, contiguously.
    # We need the forecast matrix to be contiguous starting at the first window.
    fc_month = fc_full[fc_w_idx]                 # shape (n_windows, 96)
    n_cov = fc_month.shape[0] * 96
    if n_cov < N:
        load_use = load[:n_cov]; pv_use = pv[:n_cov]
        buy_use = buy[:n_cov]; sell_use = sell[:n_cov]
        sub_use = sub.iloc[:n_cov]
    else:
        load_use, pv_use, buy_use, sell_use = load, pv, buy, sell
        sub_use = sub

    # ----- Controller H=96 K=4 hourly re-solve, SoC starts at 0.5 -----
    print("  Controller H=96 K=4 (hourly re-solve, SoC0=0.5):")
    res = run_controller(load_use, fc_month, pv_use, buy_use, sell_use,
                         H=96, K=4, soc0=0.5,
                         terminal_value=0.0, forecast_block_size=96)

    # ----- Oracle: perfect foresight ----------------------------------
    print("  Oracle (perfect foresight, SoC0=0.5):")
    actual_fc = load_use[:fc_month.shape[0] * 96].reshape(fc_month.shape[0], 96)
    oracle = run_controller(load_use, actual_fc, pv_use, buy_use, sell_use,
                            H=96, K=4, soc0=0.5,
                            terminal_value=0.0, forecast_block_size=96)

    return dict(
        label=label, n_rows=int(N), n_cov=int(n_cov),
        sub=sub_use,
        baseline_A=A, baseline_A_bill_raw=float(bill_A_raw),
        baseline_B_bill=float(bill_B), baseline_B_p_grid=p_grid_B,
        controller=res, oracle=oracle,
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    print("[1] Loading dataset")
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["Selling_price_eur_kwh"] = df["Selling_price_eur_kwh"].ffill()
    df["buying_price_eur_kwh"] = df["buying_price_eur_kwh"].ffill()
    df["temperature_celsius"] = df["temperature_celsius"].interpolate(limit=8).ffill().bfill()
    s = df["load_p"].mask(df["load_p"] == 0)
    df["load_p"] = s.interpolate(limit=4).ffill().bfill().clip(lower=0)
    test_df = df[df["timestamp"].dt.year == 2025].reset_index(drop=True)
    print(f"    2025 rows: {len(test_df)}")

    print("[2] Loading H=96 forecast")
    fc_path = FC_DIR / "forecast_2025_recursive_H96.csv"
    fc96, ts0 = load_forecast_csv(fc_path, H=96)
    print(f"    forecast windows: {fc96.shape[0]}  first: {ts0[0]}  last: {ts0[-1]}")

    # Run both months
    months = {}
    for label, (start, end) in MONTHS.items():
        months[label] = run_month(test_df, fc96, ts0, start, end, label)

    # ---------- Aggregate results ----------
    print("\n[3] Aggregate (Apr + Sep 2025)")
    sums = dict(
        baseline_A=sum(m["baseline_A"]["bill_eur"] for m in months.values()),
        baseline_A_raw=sum(m["baseline_A_bill_raw"] for m in months.values()),
        baseline_B=sum(m["baseline_B_bill"] for m in months.values()),
        controller=sum(m["controller"].bill_eur for m in months.values()),
        oracle=sum(m["oracle"].bill_eur for m in months.values()),
    )

    def _row(label, bill, ref):
        save = ref - bill
        pct = save / abs(ref) * 100 if ref else 0.0
        return f"{label:<42} {bill:>10.2f} {save:>+10.2f} {pct:>+8.2f}%"

    rows = []
    print(f"\n  {'Strategy':<42} {'Bill EUR':>10} {'Save vs A':>10} {'Save %':>9}")
    for label, key in [
        ("Baseline A (reconstructed SoC)", "baseline_A"),
        ("Baseline A (dataset grid_p as-is)", "baseline_A_raw"),
        ("Baseline B (no battery)", "baseline_B"),
        ("Controller H=96 K=4", "controller"),
        ("Oracle (perfect foresight)", "oracle"),
    ]:
        row = _row(label, sums[key], sums["baseline_A"])
        rows.append(row); print("  " + row)

    # Per-month breakdown
    print("\n  Per-month breakdown:")
    print(f"  {'Month':<18} {'A_recon':>10} {'A_raw':>10} {'B':>10} "
          f"{'Ctrl':>10} {'Oracle':>10}")
    for label, m in months.items():
        print(f"  {label:<18} {m['baseline_A']['bill_eur']:>10.2f} "
              f"{m['baseline_A_bill_raw']:>10.2f} {m['baseline_B_bill']:>10.2f} "
              f"{m['controller'].bill_eur:>10.2f} {m['oracle'].bill_eur:>10.2f}")

    # Oracle gap
    save_oracle = sums["baseline_A"] - sums["oracle"]
    save_ctrl = sums["baseline_A"] - sums["controller"]
    if save_oracle != 0:
        gap_pct = (save_oracle - save_ctrl) / save_oracle * 100
    else:
        gap_pct = float("nan")
    print(f"\n  Oracle gap: EUR {save_oracle - save_ctrl:.2f} "
          f"({gap_pct:.1f}% of oracle savings missed)")

    # ---------- Save dispatch CSVs + summary ----------
    print("\n[4] Saving outputs")
    for label, m in months.items():
        sub = m["sub"]
        ctrl = m["controller"]
        n = len(ctrl.p_batt)
        out_df = pd.DataFrame({
            "timestamp": sub["timestamp"].values[:n],
            "load_actual_kw": sub["load_p"].values[:n],
            "pv_actual_kw": sub["pv_p"].values[:n],
            "p_battery_kw_ctrl": ctrl.p_batt,
            "p_grid_kw_ctrl": ctrl.p_grid,
            "soc_ctrl": ctrl.soc[:n],
            "p_battery_kw_baselineA": m["baseline_A"]["p_batt"][:n],
            "p_grid_kw_baselineA": m["baseline_A"]["p_grid"][:n],
            "soc_baselineA": m["baseline_A"]["soc"][:n],
            "buy_price_eur_per_kwh": sub["buying_price_eur_kwh"].values[:n],
            "sell_price_eur_per_kwh": sub["Selling_price_eur_kwh"].values[:n],
            "cost_step_eur_ctrl": ctrl.cost_step,
            "cost_step_eur_baselineA": m["baseline_A"]["cost_step"][:n],
        })
        slug = label.lower().replace(" ", "_")
        out_df.to_csv(OUT_DIR / f"dispatch_{slug}.csv", index=False)

    # Summary JSON
    def _safe(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(str(type(o)))

    summary = {
        "system": dict(cap_kwh=CAP_KWH, p_batt_max=P_BATT_MAX,
                       p_grid_max=P_GRID_MAX, eta=ETA, dt=DT,
                       soc_initial_each_month=0.5),
        "two_month_totals_eur": sums,
        "savings_vs_A": {
            "controller": float(sums["baseline_A"] - sums["controller"]),
            "controller_pct": float((sums["baseline_A"] - sums["controller"]) / abs(sums["baseline_A"]) * 100),
            "oracle": float(sums["baseline_A"] - sums["oracle"]),
            "oracle_pct": float((sums["baseline_A"] - sums["oracle"]) / abs(sums["baseline_A"]) * 100),
        },
        "oracle_gap_eur": float(save_oracle - save_ctrl),
        "per_month": {
            label: {
                "rows": m["n_rows"],
                "baseline_A_recon": m["baseline_A"]["bill_eur"],
                "baseline_A_raw": m["baseline_A_bill_raw"],
                "baseline_B": m["baseline_B_bill"],
                "controller": m["controller"].bill_eur,
                "oracle": m["oracle"].bill_eur,
                "feasibility_violations_baseline_A": {
                    "battery_clipped": int(m["baseline_A"]["n_batt_clipped"]),
                    "soc_left_bounds": int(m["baseline_A"]["n_soc_clipped"]),
                    "grid_clipped": int(m["baseline_A"]["n_grid_clipped"]),
                },
                "soc_range_baseline_A": [float(m["baseline_A"]["soc"].min()),
                                         float(m["baseline_A"]["soc"].max())],
                "soc_end_baseline_A": float(m["baseline_A"]["soc"][-1]),
            }
            for label, m in months.items()
        },
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=_safe)

    with open(OUT_DIR / "summary.txt", "w") as f:
        f.write("Site-1 controller -- Apr + Sep 2025\n")
        f.write("=" * 64 + "\n\n")
        f.write("Settings:\n  SoC = 0.5 at start of each month (per instructor note).\n"
                "  Controller: H=96, K=4 (hourly re-solve), terminal_value=0.\n"
                "  Forecast: rolling H=96 recursive (forecast_2025_recursive_H96.csv).\n\n")
        f.write("Two-month totals:\n")
        f.write(f"  {'Strategy':<42} {'Bill EUR':>10} {'Save vs A':>10} {'Save %':>9}\n")
        for r in rows:
            f.write("  " + r + "\n")
        f.write(f"\n  Oracle gap: EUR {save_oracle - save_ctrl:.2f} "
                f"({gap_pct:.1f}% of oracle savings missed)\n\n")
        f.write("Per-month breakdown:\n")
        f.write(f"  {'Month':<18} {'A_recon':>10} {'A_raw':>10} {'B':>10} "
                f"{'Ctrl':>10} {'Oracle':>10}\n")
        for label, m in months.items():
            f.write(f"  {label:<18} {m['baseline_A']['bill_eur']:>10.2f} "
                    f"{m['baseline_A_bill_raw']:>10.2f} {m['baseline_B_bill']:>10.2f} "
                    f"{m['controller'].bill_eur:>10.2f} {m['oracle'].bill_eur:>10.2f}\n")
        f.write("\nBaseline A feasibility check:\n")
        for label, m in months.items():
            A = m["baseline_A"]
            f.write(f"  {label}\n")
            f.write(f"    battery_p clipped to +-{P_BATT_MAX} kW : {A['n_batt_clipped']:>5} of {m['n_rows']}\n")
            f.write(f"    SoC would have left [0,1]            : {A['n_soc_clipped']:>5} of {m['n_rows']}\n")
            f.write(f"    grid_p clipped to +-{P_GRID_MAX} kW    : {A['n_grid_clipped']:>5} of {m['n_rows']}\n")
            f.write(f"    SoC range:    [{A['soc'].min():.3f}, {A['soc'].max():.3f}]\n")
            f.write(f"    end-of-month SoC: {A['soc'][-1]:.3f}\n")
            diff = A['bill_eur'] - m['baseline_A_bill_raw']
            f.write(f"    bill diff (recon - raw): EUR {diff:+.2f}\n")

    # ---------- Plots ----------
    # Per-month dispatch (week-3 by default for both)
    for label, m in months.items():
        sub = m["sub"]; ctrl = m["controller"]
        n = len(ctrl.p_batt)
        ts = sub["timestamp"].values[:n]
        # Use the third week of the month for the zoom (15-21st)
        month_num = sub["timestamp"].iloc[0].month
        year = sub["timestamp"].iloc[0].year
        zstart = np.datetime64(f"{year}-{month_num:02d}-15")
        zend = np.datetime64(f"{year}-{month_num:02d}-22")
        zmask = (ts >= zstart) & (ts < zend)

        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
        axes[0].plot(ts[zmask], sub["load_p"].values[:n][zmask], color="black", lw=1.0, label="load")
        axes[0].plot(ts[zmask], sub["pv_p"].values[:n][zmask], color="tab:orange", lw=1.0, label="PV")
        axes[0].set_ylabel("kW"); axes[0].legend(loc="upper right")
        axes[0].set_title(f"Site 1 -- {label} dispatch (zoom: 15-21)  "
                          f"Bill_ctrl=EUR{ctrl.bill_eur:.2f}  Bill_A=EUR{m['baseline_A']['bill_eur']:.2f}")

        axes[1].plot(ts[zmask], ctrl.p_batt[zmask], color="tab:green", lw=1.0,
                     label="P_battery ctrl (>0 disch)")
        axes[1].plot(ts[zmask], ctrl.p_grid[zmask], color="tab:blue", lw=1.0,
                     label="P_grid ctrl (>0 import)")
        axes[1].plot(ts[zmask], m["baseline_A"]["p_batt"][:n][zmask],
                     color="tab:gray", lw=0.7, alpha=0.7, label="P_battery A")
        axes[1].axhline(0, color="gray", lw=0.4)
        axes[1].set_ylabel("kW"); axes[1].legend(loc="upper right", fontsize=8)

        axes[2].plot(ts[zmask], ctrl.soc[:n][zmask], color="tab:red", lw=1.0, label="SoC ctrl")
        axes[2].plot(ts[zmask], m["baseline_A"]["soc"][:n][zmask],
                     color="tab:gray", lw=0.7, alpha=0.7, label="SoC A (recon)")
        axes[2].set_ylim(-0.05, 1.05); axes[2].set_ylabel("SoC")
        axes[2].axhline(0, color="gray", lw=0.4); axes[2].axhline(1, color="gray", lw=0.4)
        axes[2].legend(loc="upper right")

        fig.tight_layout()
        slug = label.lower().replace(" ", "_")
        fig.savefig(OUT_DIR / f"dispatch_{slug}_zoom.png", dpi=120)
        plt.close(fig)

    # Bar chart: bills comparison
    labels = ["Baseline A", "Baseline B", "Controller", "Oracle"]
    keys = ["baseline_A", "baseline_B", "controller", "oracle"]
    apr_vals = [months["April 2025"][k]["bill_eur"] if k == "baseline_A"
                else months["April 2025"][k.replace("baseline_A", "baseline_A_recon")] if False
                else (months["April 2025"]["controller"].bill_eur if k == "controller"
                      else (months["April 2025"]["oracle"].bill_eur if k == "oracle"
                            else (months["April 2025"]["baseline_A"]["bill_eur"] if k == "baseline_A"
                                  else months["April 2025"]["baseline_B_bill"])))
                for k in keys]
    sep_vals = [months["September 2025"][k]["bill_eur"] if k == "baseline_A"
                else (months["September 2025"]["controller"].bill_eur if k == "controller"
                      else (months["September 2025"]["oracle"].bill_eur if k == "oracle"
                            else months["September 2025"]["baseline_B_bill"]))
                for k in keys]
    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, apr_vals, w, label="April")
    ax.bar(x + w/2, sep_vals, w, label="September")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Bill (EUR)")
    ax.set_title("Site 1 -- per-month bill comparison")
    ax.legend()
    for i, (av, sv) in enumerate(zip(apr_vals, sep_vals)):
        ax.text(i - w/2, av, f"{av:.0f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w/2, sv, f"{sv:.0f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bills_per_month.png", dpi=120)
    plt.close(fig)

    print(f"\nDone. Outputs in: {OUT_DIR}")
    print("  - dispatch_april_2025.csv / dispatch_september_2025.csv")
    print("  - dispatch_*_zoom.png (week-3 zoom each month)")
    print("  - bills_per_month.png")
    print("  - summary.txt / summary.json")


if __name__ == "__main__":
    main()
