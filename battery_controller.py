"""Causal rolling-horizon battery dispatch controller -- Site 1 -- 2025.

System parameters (per brief):
  PV       : 9 kWp, exogenous (provided by dataset)
  Battery  : 16 kWh capacity, +-8 kW power, 90% round-trip (sqrt 0.9 / leg)
  Grid    : +-6 kW
  SoC0    : 0.5 at start of 2025
  Δt       : 0.25 h (15 min)

Sign convention (brief):
  P_battery < 0 charging | > 0 discharging
  P_grid    > 0 import   | < 0 export

Objective: minimise 2025 electricity bill.

Causality: at decision time t we only use data with index < t (history) plus a
load forecast for [t, t+H). PV is treated as known exogenous (standard MPC
assumption for residential -- PV is highly deterministic from solar position;
flagged in README as a simplification).

Rolling horizon: solve LP over H steps, execute first K decisions, advance K,
re-solve. K = H => "open-loop daily MPC" (re-solve once per H window). This
matches the 'optimiser runs every 24h' design from the forecaster discussion.

Baselines (per brief):
  A: dataset's `battery_p` column (existing on-site controller).
  B: zero intelligence -- battery never used.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "ENERGY_Hackathon_DataSet.csv"
FC_DIR = HERE / "forecaster_outputs" / "rolling"
OUT_DIR = HERE / "controller_outputs"
OUT_DIR.mkdir(exist_ok=True)

# ---- System constants ------------------------------------------------------
CAP_KWH = 16.0
P_BATT_MAX = 8.0
P_GRID_MAX = 6.0
ETA = float(np.sqrt(0.9))      # 0.9487 each leg => 0.9 round trip
DT = 0.25
SOC0 = 0.5
TERMINAL_VALUE_EUR_PER_KWH = 0.20  # value of energy left in battery at window end


# ----------------------------------------------------------------------------
# LP solver for one window
# ----------------------------------------------------------------------------
def solve_window(soc0: float, load_fc: np.ndarray, pv_fc: np.ndarray,
                 buy: np.ndarray, sell: np.ndarray,
                 cap: float = CAP_KWH, p_max: float = P_BATT_MAX,
                 g_max: float = P_GRID_MAX, eta: float = ETA, dt: float = DT,
                 terminal_value: float = TERMINAL_VALUE_EUR_PER_KWH):
    """Solve dispatch LP over H steps. Returns (pc, pd, gi, ge, soc_traj) or None.

    Variables (ordered):
        x = [pc[0..H-1], pd[0..H-1], gi[0..H-1], ge[0..H-1]]   length 4H

    Power balance per step (equality):
        pv[h] + pd[h] - pc[h] + gi[h] - ge[h] = load[h]
        => -pc[h] + pd[h] + gi[h] - ge[h] = load[h] - pv[h]

    SoC dynamics (cumulative inequality on internal SoC):
        soc[h+1] = soc0 + sum_{k<=h} (eta*pc[k] - pd[k]/eta) * dt / cap
        0 <= soc[h+1] <= 1

    Objective:
        minimise  sum_h (buy[h]*gi[h] - sell[h]*ge[h])*dt
                  - terminal_value * cap * soc[H]      (incentive to keep charge)
    """
    H = len(load_fc)
    n = 4 * H

    # Bounds
    bounds = ([(0.0, p_max)] * H + [(0.0, p_max)] * H
              + [(0.0, g_max)] * H + [(0.0, g_max)] * H)

    # Objective vector
    c = np.zeros(n)
    # Grid cost
    c[2 * H:3 * H] = buy * dt
    c[3 * H:4 * H] = -sell * dt
    # Terminal value: -terminal_value * cap * soc[H]
    # soc[H] = soc0 + sum_h (eta*pc[h] - pd[h]/eta) * dt/cap
    # contribution to cost (negate):
    # pc coef: -terminal_value * eta * dt
    # pd coef: +terminal_value * dt / eta
    c[0:H] += -terminal_value * eta * dt
    c[H:2 * H] += +terminal_value * dt / eta

    # Equality: power balance
    A_eq = np.zeros((H, n))
    b_eq = load_fc - pv_fc
    rng = np.arange(H)
    A_eq[rng, rng] = -1.0                   # -pc[h]
    A_eq[rng, H + rng] = 1.0                # +pd[h]
    A_eq[rng, 2 * H + rng] = 1.0            # +gi[h]
    A_eq[rng, 3 * H + rng] = -1.0           # -ge[h]

    # Inequality: SoC bounds at end of each step
    # cumulative_change[h] = sum_{k<=h} (eta*pc[k] - pd[k]/eta) * dt/cap
    # upper: cumulative_change[h] <=  1 - soc0
    # lower: -cumulative_change[h] <= soc0
    A_ub = np.zeros((2 * H, n))
    b_ub = np.zeros(2 * H)
    pc_coef = eta * dt / cap
    pd_coef = -dt / (eta * cap)
    cum_pc = np.tri(H, dtype=float) * pc_coef           # lower-triangular ones
    cum_pd = np.tri(H, dtype=float) * pd_coef
    A_ub[:H, 0:H] = cum_pc                              # +pc cumulative
    A_ub[:H, H:2 * H] = cum_pd                          # +pd cumulative
    b_ub[:H] = 1.0 - soc0
    A_ub[H:2 * H, 0:H] = -cum_pc
    A_ub[H:2 * H, H:2 * H] = -cum_pd
    b_ub[H:2 * H] = soc0

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        return None
    x = res.x
    pc = x[0:H]; pd = x[H:2 * H]; gi = x[2 * H:3 * H]; ge = x[3 * H:4 * H]
    soc_traj = np.empty(H + 1)
    soc_traj[0] = soc0
    for h in range(H):
        soc_traj[h + 1] = soc_traj[h] + (eta * pc[h] - pd[h] / eta) * dt / cap
        soc_traj[h + 1] = float(np.clip(soc_traj[h + 1], 0.0, 1.0))
    return pc, pd, gi, ge, soc_traj


# ----------------------------------------------------------------------------
# Apply one window's decisions against ACTUAL load/PV (closed-loop rollout)
# ----------------------------------------------------------------------------
def execute_window(pc: np.ndarray, pd: np.ndarray,
                   actual_load: np.ndarray, actual_pv: np.ndarray,
                   buy: np.ndarray, sell: np.ndarray, soc0: float,
                   cap: float = CAP_KWH, eta: float = ETA, dt: float = DT,
                   p_max: float = P_BATT_MAX, g_max: float = P_GRID_MAX):
    """Execute the K=H planned battery actions against ACTUAL load + PV.
    Battery action is the LP plan; grid power becomes the slack that absorbs
    the forecast-vs-actual difference. If grid-power limit is exceeded, we
    clip the battery action to bring grid back into bounds (this happens only
    rarely with a reasonable forecast).

    Returns dict of per-step actuals (p_batt, p_grid, soc, cost_eur).
    """
    K = len(pc)
    p_batt = np.zeros(K)
    p_grid = np.zeros(K)
    soc = np.empty(K + 1)
    cost_step = np.zeros(K)
    soc[0] = soc0
    for h in range(K):
        # Planned battery power (signed: positive = discharge)
        p_b = pd[h] - pc[h]
        # Grid required to satisfy power balance with actual load/PV
        p_g = actual_load[h] - actual_pv[h] - p_b

        # If grid violates limits, adjust battery (push or pull more) within capability
        if p_g > g_max:                  # importing too much -> discharge more
            extra = p_g - g_max
            extra_disch = min(extra, p_max - max(0.0, p_b))   # available headroom
            # Also limited by SoC: can't discharge below 0
            soc_avail_kwh = soc[h] * cap
            extra_disch = min(extra_disch, soc_avail_kwh / dt * eta)
            p_b += extra_disch
            p_g = actual_load[h] - actual_pv[h] - p_b
            if p_g > g_max:
                p_g = g_max              # remaining slack: violation (rare)
        elif p_g < -g_max:               # exporting too much -> charge more
            extra = -g_max - p_g
            extra_charge = min(extra, p_max - max(0.0, -p_b))
            soc_room_kwh = (1.0 - soc[h]) * cap
            extra_charge = min(extra_charge, soc_room_kwh / dt / eta)
            p_b -= extra_charge
            p_g = actual_load[h] - actual_pv[h] - p_b
            if p_g < -g_max:
                p_g = -g_max

        # Update SoC from REALISED p_b
        if p_b >= 0:                     # discharging
            soc[h + 1] = soc[h] - p_b * dt / (eta * cap)
        else:                            # charging
            soc[h + 1] = soc[h] + (-p_b) * eta * dt / cap
        soc[h + 1] = float(np.clip(soc[h + 1], 0.0, 1.0))

        p_batt[h] = p_b
        p_grid[h] = p_g
        if p_g >= 0:
            cost_step[h] = p_g * buy[h] * dt
        else:
            cost_step[h] = p_g * sell[h] * dt   # negative => revenue

    return dict(p_batt=p_batt, p_grid=p_grid, soc=soc, cost_step=cost_step)


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
def bill_baseline_A(grid_p: np.ndarray, buy: np.ndarray, sell: np.ndarray,
                    dt: float = DT) -> float:
    """Use dataset's actual grid_p column (existing on-site controller)."""
    imp = np.maximum(grid_p, 0.0)
    exp = np.maximum(-grid_p, 0.0)
    return float(np.sum(imp * buy * dt - exp * sell * dt))


def bill_baseline_B(load: np.ndarray, pv: np.ndarray, buy: np.ndarray,
                    sell: np.ndarray, g_max: float = P_GRID_MAX,
                    dt: float = DT) -> tuple[float, np.ndarray]:
    """Battery never used. p_grid = load - pv, clipped to grid limits."""
    p_grid = np.clip(load - pv, -g_max, g_max)
    imp = np.maximum(p_grid, 0.0)
    exp = np.maximum(-p_grid, 0.0)
    bill = float(np.sum(imp * buy * dt - exp * sell * dt))
    return bill, p_grid


# ----------------------------------------------------------------------------
# Rolling-horizon driver
# ----------------------------------------------------------------------------
@dataclass
class ControllerResult:
    H: int
    n_windows: int
    bill_eur: float
    p_batt: np.ndarray
    p_grid: np.ndarray
    soc: np.ndarray
    cost_step: np.ndarray
    elapsed_s: float


def run_controller(load_actual: np.ndarray, load_forecast_full: np.ndarray,
                   pv_actual: np.ndarray, buy: np.ndarray, sell: np.ndarray,
                   H: int, K: int, soc0: float = SOC0,
                   terminal_value: float = TERMINAL_VALUE_EUR_PER_KWH,
                   forecast_block_size: int | None = None) -> ControllerResult:
    """Rolling-horizon driver.

    load_forecast_full: shape (n_fc_windows, fc_horizon).
        forecast_block_size = the H of the underlying forecast file (e.g. 96).
        We re-solve LP every K steps; for each LP we slice the most recent
        forecast block from step (current_step mod fc_block) to fc_block, then
        if the LP horizon H requires more, we extend by repeating the last
        forecast value (best we can do without a fresher forecast).
    """
    N = len(load_actual)
    fc_block = forecast_block_size or H
    p_batt_all = np.zeros(N)
    p_grid_all = np.zeros(N)
    soc_all = np.empty(N + 1)
    cost_all = np.zeros(N)
    soc_all[0] = soc0

    n_windows = (N + K - 1) // K
    t0 = time.time()
    failed = 0
    soc = soc0
    for w in range(n_windows):
        start = w * K
        end = min(start + K, N)
        steps = end - start
        # Identify which forecast block we're in and our offset within it
        fc_w = min(start // fc_block, len(load_forecast_full) - 1)
        offset = start - fc_w * fc_block
        # Build H-step load forecast from the current block, padding by repeating
        # the next block's start if needed
        load_fc = np.empty(H)
        remaining_in_block = fc_block - offset
        take = min(remaining_in_block, H)
        load_fc[:take] = load_forecast_full[fc_w, offset:offset + take]
        h_done = take
        next_w = fc_w + 1
        while h_done < H and next_w < len(load_forecast_full):
            grab = min(fc_block, H - h_done)
            load_fc[h_done:h_done + grab] = load_forecast_full[next_w, :grab]
            h_done += grab
            next_w += 1
        if h_done < H:
            load_fc[h_done:] = load_fc[h_done - 1] if h_done > 0 else 0.0
        load_fc = np.clip(load_fc, 0.0, None)

        # PV + prices: actual values for [start, start+H)
        def _slice(arr):
            if start + H <= N:
                return arr[start:start + H].copy()
            return np.concatenate([arr[start:], np.full(start + H - N, arr[-1])])
        pv_fc = _slice(pv_actual)
        buy_w = _slice(buy)
        sell_w = _slice(sell)

        sol = solve_window(soc, load_fc, pv_fc, buy_w, sell_w,
                           terminal_value=terminal_value)
        if sol is None:
            failed += 1
            pc = np.zeros(H); pd = np.zeros(H)
        else:
            pc, pd, gi, ge, _ = sol

        out = execute_window(pc[:steps], pd[:steps],
                             load_actual[start:end], pv_actual[start:end],
                             buy[start:end], sell[start:end], soc)
        p_batt_all[start:end] = out["p_batt"]
        p_grid_all[start:end] = out["p_grid"]
        soc_all[start + 1:end + 1] = out["soc"][1:]
        cost_all[start:end] = out["cost_step"]
        soc = out["soc"][-1]
    elapsed = time.time() - t0
    print(f"    H={H:>3}  K={K:>3}  windows={n_windows}  failed={failed}  "
          f"elapsed={elapsed:.1f}s  bill=EUR{cost_all.sum():.2f}")
    return ControllerResult(H=H, n_windows=n_windows, bill_eur=float(cost_all.sum()),
                            p_batt=p_batt_all, p_grid=p_grid_all,
                            soc=soc_all[:N + 1], cost_step=cost_all,
                            elapsed_s=elapsed)


# ----------------------------------------------------------------------------
# Forecast loader
# ----------------------------------------------------------------------------
def load_forecast_csv(path: Path, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (forecast_matrix shape (n_windows, H), aligned timestamps of
    each window's first step)."""
    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    # Reshape: rows are h_within_window 1..H repeating. Group by window via
    # cumulative h==1.
    starts_mask = df["h_within_window"] == 1
    n_windows = starts_mask.sum()
    fc = df["load_forecast_kw"].to_numpy().reshape(n_windows, H)
    ts0 = df.loc[starts_mask, "timestamp"].to_numpy()
    return fc, ts0


# ----------------------------------------------------------------------------
# Italian ToU buy price (for cross-check; we use dataset column primarily)
# ----------------------------------------------------------------------------
ITALIAN_HOLIDAYS = pd.to_datetime([
    "2024-01-01", "2024-01-06", "2024-04-01", "2024-04-25",
    "2024-05-01", "2024-06-02", "2024-08-15", "2024-11-01",
    "2024-12-08", "2024-12-25", "2024-12-26",
    "2025-01-01", "2025-01-06", "2025-04-21", "2025-04-25",
    "2025-05-01", "2025-06-02", "2025-08-15", "2025-11-01",
    "2025-12-08", "2025-12-25", "2025-12-26",
]).normalize()


def tou_buy_price(ts: pd.Series) -> np.ndarray:
    dow = ts.dt.dayofweek
    h = ts.dt.hour
    is_hol = ts.dt.normalize().isin(ITALIAN_HOLIDAYS)
    is_sun = dow == 6
    is_sat = dow == 5
    is_wd = (~is_hol) & (dow < 5)
    F1 = is_wd & (h >= 8) & (h < 19)
    F2 = ((is_wd & (((h >= 7) & (h < 8)) | ((h >= 19) & (h < 23))))
          | (is_sat & (~is_hol) & (h >= 7) & (h < 23)))
    p = np.full(len(ts), 0.2440)
    p[F2.values] = 0.2682
    p[F1.values] = 0.2540
    return p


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

    test_mask = df["timestamp"].dt.year == 2025
    test_df = df.loc[test_mask].reset_index(drop=True)
    N = len(test_df)
    print(f"    2025 rows: {N}  range={test_df['timestamp'].min()} -> {test_df['timestamp'].max()}")

    load = test_df["load_p"].to_numpy()
    pv = test_df["pv_p"].to_numpy()
    buy_data = test_df["buying_price_eur_kwh"].to_numpy()
    sell = test_df["Selling_price_eur_kwh"].to_numpy()
    grid_actual = test_df["grid_p"].to_numpy()
    batt_actual = test_df["battery_p"].to_numpy()

    # Cross-check the dataset buy price against derived ToU
    buy_tou = tou_buy_price(test_df["timestamp"])
    if np.abs(buy_data - buy_tou).max() < 1e-3:
        print(f"    buy price: dataset == ToU computation (max diff {np.abs(buy_data-buy_tou).max():.4f})")
    else:
        print(f"    NOTE: dataset buy differs from ToU by max {np.abs(buy_data-buy_tou).max():.4f} -- using dataset.")
    buy = buy_data

    print("[2] Baselines")
    bill_A = bill_baseline_A(grid_actual, buy, sell)
    bill_B, p_grid_B = bill_baseline_B(load, pv, buy, sell)
    print(f"    Baseline A (dataset historical):   EUR {bill_A:>10.2f}")
    print(f"    Baseline B (zero intelligence):    EUR {bill_B:>10.2f}")
    print(f"    Headroom B - A:                    EUR {bill_B - bill_A:>10.2f}")

    print("[3] Loading H=96 forecast for the controller")
    fc_path = FC_DIR / "forecast_2025_recursive_H96.csv"
    if not fc_path.exists():
        raise FileNotFoundError(f"Run rolling_horizon.py first to produce {fc_path}")
    fc96, ts0_96 = load_forecast_csv(fc_path, H=96)
    # Align: forecast covers the first len(fc96)*96 = 34848 steps. Test has 34941.
    # Truncate test to forecast coverage for fair scoring of the controller.
    n_cov = fc96.shape[0] * 96
    print(f"    forecast windows: {fc96.shape[0]}  coverage: {n_cov} / {N} 2025 steps "
          f"({n_cov/N*100:.1f}%)")

    # ---- main controller run @ H=96, K=4 (re-solve every hour) -------------
    # Empirically: K=H (re-solve once per day) is too slow to react to forecast
    # error. K=4 (re-solve hourly) using the same locked-in 96-step forecast
    # block lets the LP re-plan against the current SoC, much closer to MPC.
    # Terminal value zeroed: with K<<H the next LP re-injects future plans, so
    # the original terminal incentive caused unnecessary grid charging.
    print("[4] Running controller @ H=96, K=4 (re-solve hourly, terminal=0)")
    res96 = run_controller(load[:n_cov], fc96, pv[:n_cov],
                           buy[:n_cov], sell[:n_cov], H=96, K=4,
                           terminal_value=0.0, forecast_block_size=96)

    print("[4b] Sanity: H=96 K=96 (the original blind-execute setup)")
    res96_blind = run_controller(load[:n_cov], fc96, pv[:n_cov],
                                 buy[:n_cov], sell[:n_cov], H=96, K=96,
                                 terminal_value=0.0, forecast_block_size=96)

    # ---- Extension 1: H sensitivity (re-solve hourly each H) ---------------
    print("[5] Extension-1: horizon sensitivity (controller savings vs H)")
    ext_results = {96: res96}
    for H in (4, 24):
        path = FC_DIR / f"forecast_2025_recursive_H{H}.csv"
        if not path.exists():
            print(f"    (skip H={H} -- {path.name} not found)")
            continue
        fc_h, _ = load_forecast_csv(path, H=H)
        n_cov_h = fc_h.shape[0] * H
        n_use = min(n_cov_h, n_cov)
        n_win_use = n_use // H
        fc_h_use = fc_h[:n_win_use]
        # Re-solve every step (or every H if H<=4). Use the natural fc block.
        K_h = max(1, min(H, 4))
        ext_results[H] = run_controller(load[:n_use], fc_h_use, pv[:n_use],
                                        buy[:n_use], sell[:n_use],
                                        H=H, K=K_h, terminal_value=0.0,
                                        forecast_block_size=H)

    # ---- Oracle: solve LP using ACTUAL load (perfect foresight) ------------
    print("[6] Oracle (perfect-foresight) @ H=96 -- upper bound on savings")
    n_win96 = n_cov // 96
    actual_fc96 = load[:n_win96 * 96].reshape(n_win96, 96)
    oracle = run_controller(load[:n_win96 * 96], actual_fc96, pv[:n_win96 * 96],
                            buy[:n_win96 * 96], sell[:n_win96 * 96],
                            H=96, K=4, terminal_value=0.0, forecast_block_size=96)

    # Re-compute baselines on the same coverage so savings %s are apples-apples
    bill_A_cov = bill_baseline_A(grid_actual[:n_cov], buy[:n_cov], sell[:n_cov])
    bill_B_cov, _ = bill_baseline_B(load[:n_cov], pv[:n_cov],
                                    buy[:n_cov], sell[:n_cov])

    print("[7] Results table")
    rows = []
    rows.append(("Baseline A (dataset historical)", bill_A_cov, 0.0, 0.0))
    rows.append(("Baseline B (zero intel)", bill_B_cov, bill_A_cov - bill_B_cov,
                 (bill_A_cov - bill_B_cov) / abs(bill_A_cov) * 100 if bill_A_cov else 0))
    for H, r in ext_results.items():
        save = bill_A_cov - r.bill_eur
        pct = save / abs(bill_A_cov) * 100 if bill_A_cov else 0
        rows.append((f"Controller H={H}", r.bill_eur, save, pct))
    rows.append(("Oracle (perfect foresight)", oracle.bill_eur,
                 bill_A_cov - oracle.bill_eur,
                 (bill_A_cov - oracle.bill_eur) / abs(bill_A_cov) * 100 if bill_A_cov else 0))

    print(f"    {'Strategy':<35} {'Bill EUR':>12} {'Save vs A':>12} {'Save %':>9}")
    for label, bill, save, pct in rows:
        print(f"    {label:<35} {bill:>12.2f} {save:>+12.2f} {pct:>+8.2f}%")

    oracle_gap = (bill_A_cov - oracle.bill_eur) - (bill_A_cov - res96.bill_eur)
    if (bill_A_cov - oracle.bill_eur) != 0:
        oracle_gap_pct = oracle_gap / (bill_A_cov - oracle.bill_eur) * 100
    else:
        oracle_gap_pct = 0
    print(f"    Oracle gap (savings missed vs perfect): EUR {oracle_gap:.2f} "
          f"({oracle_gap_pct:.1f}% of oracle savings)")

    # ---- March Week 3 dispatch plot (mandatory) ----------------------------
    print("[8] March Week 3 dispatch plot")
    ts_arr = test_df["timestamp"].iloc[:n_cov].to_numpy()
    week_mask = ((ts_arr >= np.datetime64("2025-03-17"))
                 & (ts_arr < np.datetime64("2025-03-24")))
    ts_w = ts_arr[week_mask]
    load_w = load[:n_cov][week_mask]
    pv_w = pv[:n_cov][week_mask]
    pb_w = res96.p_batt[week_mask]
    pg_w = res96.p_grid[week_mask]
    soc_w = res96.soc[:n_cov][week_mask]

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(ts_w, load_w, color="black", lw=1.0, label="load")
    axes[0].plot(ts_w, pv_w, color="tab:orange", lw=1.0, label="PV")
    axes[0].set_ylabel("kW"); axes[0].legend(loc="upper right")
    axes[0].set_title("Site 1 -- March Week 3 dispatch (H=96 controller)")

    axes[1].plot(ts_w, pb_w, color="tab:green", lw=1.0, label="P_battery (>0 discharge)")
    axes[1].plot(ts_w, pg_w, color="tab:blue", lw=1.0, label="P_grid (>0 import)")
    axes[1].axhline(0, color="gray", lw=0.5)
    axes[1].axhline(P_GRID_MAX, color="tab:blue", lw=0.4, ls="--", alpha=0.5)
    axes[1].axhline(-P_GRID_MAX, color="tab:blue", lw=0.4, ls="--", alpha=0.5)
    axes[1].axhline(P_BATT_MAX, color="tab:green", lw=0.4, ls=":", alpha=0.5)
    axes[1].axhline(-P_BATT_MAX, color="tab:green", lw=0.4, ls=":", alpha=0.5)
    axes[1].set_ylabel("kW"); axes[1].legend(loc="upper right")

    axes[2].plot(ts_w, soc_w, color="tab:red", lw=1.0, label="SoC")
    axes[2].set_ylim(-0.05, 1.05); axes[2].set_ylabel("SoC")
    axes[2].axhline(0, color="gray", lw=0.4); axes[2].axhline(1, color="gray", lw=0.4)
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "march_week3_dispatch.png", dpi=120)
    plt.close(fig)

    # ---- Save outputs ------------------------------------------------------
    print("[9] Saving outputs")
    out_df = pd.DataFrame({
        "timestamp": ts_arr,
        "load_actual_kw": load[:n_cov],
        "pv_actual_kw": pv[:n_cov],
        "p_battery_kw": res96.p_batt,
        "p_grid_kw": res96.p_grid,
        "soc": res96.soc[:n_cov],
        "buy_price_eur_per_kwh": buy[:n_cov],
        "sell_price_eur_per_kwh": sell[:n_cov],
        "cost_step_eur": res96.cost_step,
    })
    out_df.to_csv(OUT_DIR / "dispatch_2025_H96.csv", index=False)

    summary = {
        "system": dict(cap_kwh=CAP_KWH, p_batt_max=P_BATT_MAX,
                       p_grid_max=P_GRID_MAX, eta=ETA, dt=DT, soc0=SOC0,
                       terminal_value_eur_per_kwh=TERMINAL_VALUE_EUR_PER_KWH),
        "coverage_steps": int(n_cov),
        "bills_eur": {
            "baseline_A_dataset": float(bill_A_cov),
            "baseline_B_no_battery": float(bill_B_cov),
            "controller_H96": float(res96.bill_eur),
            "oracle_H96": float(oracle.bill_eur),
        },
        "savings_vs_A_eur": {
            "controller_H96": float(bill_A_cov - res96.bill_eur),
            "oracle_H96": float(bill_A_cov - oracle.bill_eur),
        },
        "savings_vs_A_pct": {
            "controller_H96": float((bill_A_cov - res96.bill_eur) / abs(bill_A_cov) * 100) if bill_A_cov else 0.0,
            "oracle_H96": float((bill_A_cov - oracle.bill_eur) / abs(bill_A_cov) * 100) if bill_A_cov else 0.0,
        },
        "extension1_horizon_sensitivity": {
            str(H): dict(bill_eur=float(r.bill_eur),
                         savings_eur=float(bill_A_cov - r.bill_eur),
                         savings_pct=float((bill_A_cov - r.bill_eur) / abs(bill_A_cov) * 100) if bill_A_cov else 0.0,
                         compute_s=float(r.elapsed_s))
            for H, r in ext_results.items()
        },
        "oracle_gap_eur": float(oracle_gap),
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(OUT_DIR / "summary.txt", "w") as f:
        f.write("Site-1 battery dispatch controller -- 2025\n")
        f.write("=" * 64 + "\n\n")
        f.write(f"Coverage: {n_cov} / {N} 2025 timesteps "
                f"({n_cov/N*100:.1f}%)\n\n")
        f.write(f"{'Strategy':<35} {'Bill EUR':>12} {'Save vs A':>12} {'Save %':>9}\n")
        for label, bill, save, pct in rows:
            f.write(f"{label:<35} {bill:>12.2f} {save:>+12.2f} {pct:>+8.2f}%\n")
        f.write(f"\nOracle gap: EUR {oracle_gap:.2f} "
                f"({oracle_gap_pct:.1f}% of oracle savings missed)\n\n")
        f.write("Extension 1 - controller savings vs horizon H:\n")
        f.write(f"  {'H':>4} {'bill':>12} {'save EUR':>12} {'save %':>9} {'compute s':>10}\n")
        for H, r in ext_results.items():
            save = bill_A_cov - r.bill_eur
            pct = save / abs(bill_A_cov) * 100 if bill_A_cov else 0
            f.write(f"  {H:>4} {r.bill_eur:>12.2f} {save:>+12.2f} {pct:>+8.2f}% {r.elapsed_s:>9.2f}s\n")

    # H sensitivity plot
    Hs = sorted(ext_results.keys())
    saves = [bill_A_cov - ext_results[H].bill_eur for H in Hs]
    pcts = [s / abs(bill_A_cov) * 100 for s in saves]
    times = [ext_results[H].elapsed_s for H in Hs]
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.bar([str(h) for h in Hs], pcts, color="tab:green", alpha=0.7)
    ax1.set_xlabel("Horizon H (steps)"); ax1.set_ylabel("Savings % vs Baseline A")
    ax1.set_title("Extension 1 -- controller savings vs H")
    for h, p in zip(Hs, pcts):
        ax1.text(str(h), p, f"{p:+.1f}%", ha="center", va="bottom")
    ax2 = ax1.twinx()
    ax2.plot([str(h) for h in Hs], times, "o--", color="tab:red", label="compute s")
    ax2.set_ylabel("Compute (s)", color="tab:red")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "extension1_horizon_sensitivity.png", dpi=120)
    plt.close(fig)

    print(f"\nDone. Outputs in: {OUT_DIR}")
    print("  - dispatch_2025_H96.csv")
    print("  - march_week3_dispatch.png")
    print("  - extension1_horizon_sensitivity.png")
    print("  - summary.txt / summary.json")


if __name__ == "__main__":
    main()
