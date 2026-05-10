"""battery_controller_v2.py  --  Multi-strategy controller comparison on Apr + Sep 2025.

Strategies tested (SoC=0.5 reset at start of each month):
  0. Baseline A reconstructed  (on-site controller)
  1. Rule-based heuristic       (no forecast: PV-surplus + price-band rules)
  2. LP H=4,  K=1  stride-1    (1h lookahead, re-solve every 15 min)
  3. LP H=16, K=1  stride-1    (4h lookahead, re-solve every 15 min)
  4. LP H=24, K=1  stride-1    (6h lookahead, re-solve every 15 min)
  5. LP H=96, K=4  stride-96   (existing reference from battery_controller_apr_sep.py)

Forecast for LP strategies: RecursiveRollingForecaster (same ensemble as forecaster.py),
stride-1: fresh H-step forecast generated at EVERY timestep.

PV is treated as known exogenous (standard MPC assumption for residential solar --
highly predictable from solar position at short horizons).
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
from scipy.optimize import linprog

# ---- Import trained pipeline from forecaster.py ----------------------------
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecaster import prepare_feature_matrix, train_pipeline, DATA_PATH
from rolling_horizon import RecursiveRollingForecaster

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "controller_outputs" / "v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- System constants (per brief) ------------------------------------------
CAP_KWH    = 16.0
P_BATT_MAX = 8.0
P_GRID_MAX = 6.0
ETA        = float(np.sqrt(0.9))   # 0.9487 per direction
DT         = 0.25                  # hours per step
SOC_MIN    = 0.05                  # safety margin (battery health)
SOC_MAX    = 0.95

MONTHS = {
    "April 2025":     (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-30 23:45")),
    "September 2025": (pd.Timestamp("2025-09-01"), pd.Timestamp("2025-09-30 23:45")),
}


# ============================================================================
# LP solver (same as battery_controller.py but configurable terminal value)
# ============================================================================
def solve_lp(soc0: float, load_fc: np.ndarray, pv_fc: np.ndarray,
             buy: np.ndarray, sell: np.ndarray,
             terminal_value: float = 0.0) -> tuple | None:
    H = len(load_fc)
    n = 4 * H
    bounds = ([(0.0, P_BATT_MAX)] * H + [(0.0, P_BATT_MAX)] * H
              + [(0.0, P_GRID_MAX)] * H + [(0.0, P_GRID_MAX)] * H)
    c = np.zeros(n)
    c[2*H:3*H] = buy * DT
    c[3*H:4*H] = -sell * DT
    c[0:H]    += -terminal_value * ETA * DT
    c[H:2*H]  += +terminal_value * DT / ETA

    A_eq = np.zeros((H, n))
    b_eq = load_fc - pv_fc
    rng = np.arange(H)
    A_eq[rng, rng]        = -1.0   # -pc[h]
    A_eq[rng, H+rng]      = +1.0   # +pd[h]
    A_eq[rng, 2*H+rng]    = +1.0   # +gi[h]
    A_eq[rng, 3*H+rng]    = -1.0   # -ge[h]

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
                  bounds=bounds, method="highs",
                  options={"disp": False, "presolve": True})
    if not res.success:
        return None
    x = res.x
    return x[0:H], x[H:2*H], x[2*H:3*H], x[3*H:4*H]   # pc, pd, gi, ge


def execute_step(p_b_plan: float, actual_load: float, actual_pv: float,
                 buy: float, sell: float, soc: float) -> tuple[float, float, float, float]:
    """Execute one planned battery action against actual data. Returns (p_batt, p_grid, new_soc, cost)."""
    p_b = float(np.clip(p_b_plan, -P_BATT_MAX, P_BATT_MAX))
    # SoC check: clip if needed
    if p_b > 0:  # discharging
        max_disch = soc * CAP_KWH * ETA / DT
        p_b = min(p_b, max_disch)
    else:        # charging
        max_chg = (1.0 - soc) * CAP_KWH / (ETA * DT)
        p_b = max(p_b, -max_chg)

    p_g = actual_load - actual_pv - p_b
    # Grid clip: adjust battery to stay within grid limit
    if p_g > P_GRID_MAX:
        extra = p_g - P_GRID_MAX
        extra = min(extra, P_BATT_MAX - max(0.0, p_b))
        extra = min(extra, soc * CAP_KWH * ETA / DT - max(0.0, p_b))
        p_b += extra
        p_g = actual_load - actual_pv - p_b
        p_g = min(p_g, P_GRID_MAX)
    elif p_g < -P_GRID_MAX:
        extra = -P_GRID_MAX - p_g
        extra = min(extra, P_BATT_MAX - max(0.0, -p_b))
        extra = min(extra, (1.0 - soc) * CAP_KWH / (ETA * DT) - max(0.0, -p_b))
        p_b -= extra
        p_g = actual_load - actual_pv - p_b
        p_g = max(p_g, -P_GRID_MAX)

    # SoC update
    if p_b >= 0:
        new_soc = soc - p_b * DT / (ETA * CAP_KWH)
    else:
        new_soc = soc + (-p_b) * ETA * DT / CAP_KWH
    new_soc = float(np.clip(new_soc, 0.0, 1.0))

    cost = p_g * buy * DT if p_g >= 0 else p_g * sell * DT
    return float(p_b), float(p_g), new_soc, float(cost)


# ============================================================================
# Baseline A (SoC reconstructed from dataset battery_p)
# ============================================================================
def baseline_A_reconstructed(load, pv, battery_p_raw, buy, sell, soc0=0.5):
    N = len(load)
    soc = np.empty(N + 1); soc[0] = soc0
    p_batt = np.zeros(N); p_grid = np.zeros(N); cost = np.zeros(N)
    n_soc_clip = 0
    for t in range(N):
        pb = float(np.clip(battery_p_raw[t], -P_BATT_MAX, P_BATT_MAX))
        new_soc = soc[t] - pb * DT / (ETA * CAP_KWH) if pb >= 0 else soc[t] + (-pb) * ETA * DT / CAP_KWH
        if new_soc < 0.0:
            n_soc_clip += 1; pb = soc[t] * ETA * CAP_KWH / DT; new_soc = 0.0
        elif new_soc > 1.0:
            n_soc_clip += 1; pb = -((1.0 - soc[t]) * CAP_KWH / (ETA * DT)); new_soc = 1.0
        p_batt[t] = pb; soc[t+1] = new_soc
        pg = float(np.clip(load[t] - pv[t] - pb, -P_GRID_MAX, P_GRID_MAX))
        p_grid[t] = pg
        cost[t] = pg * buy[t] * DT if pg >= 0 else pg * sell[t] * DT
    return dict(bill=float(cost.sum()), p_batt=p_batt, p_grid=p_grid, soc=soc,
                cost=cost, n_soc_clip=n_soc_clip)


# ============================================================================
# Rule-based heuristic controller (no forecast)
# ============================================================================
def run_rule_based(load, pv, buy, sell, soc0=0.5):
    """Solar-arbitrage rule: charge on PV surplus; discharge during F1/F2 peak."""
    N = len(load)
    p_batt = np.zeros(N); p_grid = np.zeros(N)
    soc_arr = np.empty(N + 1); soc_arr[0] = soc0
    cost_arr = np.zeros(N)
    soc = soc0
    for t in range(N):
        net = load[t] - pv[t]   # positive = deficit, negative = surplus
        is_peak = (buy[t] >= 0.254 - 1e-6)   # F1 (0.254) or F2 (0.268)

        if net < -0.05:   # PV surplus -> charge battery
            surplus = -net
            room = (SOC_MAX - soc) * CAP_KWH / (ETA * DT)
            p_b = -min(surplus, P_BATT_MAX, max(0.0, room))   # charging = negative
        elif is_peak and soc > SOC_MIN + 0.01:   # peak hours -> discharge
            avail = (soc - SOC_MIN) * CAP_KWH * ETA / DT
            p_b = min(net, P_BATT_MAX, max(0.0, avail))       # discharging = positive
        else:
            p_b = 0.0   # do nothing

        p_b_actual, p_g, soc, cost = execute_step(p_b, load[t], pv[t], buy[t], sell[t], soc)
        p_batt[t] = p_b_actual; p_grid[t] = p_g; soc_arr[t+1] = soc; cost_arr[t] = cost

    return dict(bill=float(cost_arr.sum()), p_batt=p_batt, p_grid=p_grid,
                soc=soc_arr, cost=cost_arr)


# ============================================================================
# Stride-1 LP controller: fresh H-step forecast at every timestep
# ============================================================================
def run_lp_stride1(load, pv, buy, sell,
                   forecasts_H: np.ndarray,   # shape (N, H) -- pre-generated
                   H: int, soc0: float = 0.5,
                   terminal_value: float = 0.05) -> dict:
    """LP controller with stride-1 forecasts.

    forecasts_H[t, :] = load forecast for steps t..t+H-1.
    PV is actual (known exogenous).
    """
    N = len(load)
    p_batt = np.zeros(N); p_grid = np.zeros(N)
    soc_arr = np.empty(N + 1); soc_arr[0] = soc0
    cost_arr = np.zeros(N)
    soc = soc0
    n_lp_fail = 0

    for t in range(N):
        load_fc = np.clip(forecasts_H[t], 0.0, None)
        pv_win  = pv[t:t+H] if t+H <= N else np.pad(pv[t:], (0, t+H-N), mode="edge")
        buy_win = buy[t:t+H] if t+H <= N else np.pad(buy[t:], (0, t+H-N), mode="edge")
        sel_win = sell[t:t+H] if t+H <= N else np.pad(sell[t:], (0, t+H-N), mode="edge")

        res = solve_lp(soc, load_fc, pv_win, buy_win, sel_win,
                       terminal_value=terminal_value)
        if res is None:
            n_lp_fail += 1
            p_b_plan = 0.0   # fallback: do nothing
        else:
            pc, pd, _, _ = res
            p_b_plan = float(pd[0] - pc[0])   # first step: discharge - charge

        p_b_act, p_g, soc, cost = execute_step(p_b_plan, load[t], pv[t], buy[t], sell[t], soc)
        p_batt[t] = p_b_act; p_grid[t] = p_g; soc_arr[t+1] = soc; cost_arr[t] = cost

    if n_lp_fail:
        print(f"    LP failures: {n_lp_fail}/{N}")
    return dict(bill=float(cost_arr.sum()), p_batt=p_batt, p_grid=p_grid,
                soc=soc_arr, cost=cost_arr)


# ============================================================================
# Stride-H LP controller (reference: same as existing apr_sep script)
# ============================================================================
def run_lp_strideH(load, pv, buy, sell,
                   forecasts_H: np.ndarray,   # shape (n_windows, H)
                   H: int, K: int, soc0: float = 0.5,
                   terminal_value: float = 0.0) -> dict:
    N = len(load)
    n_w = (N + K - 1) // K
    p_batt = np.zeros(N); p_grid = np.zeros(N)
    soc_arr = np.empty(N + 1); soc_arr[0] = soc0
    cost_arr = np.zeros(N)
    soc = soc0
    pc_plan = pd_plan = None

    for w in range(n_w):
        start = w * K
        end = min(start + K, N)
        fc_w = min(w * K // H, len(forecasts_H) - 1)
        offset = (w * K) % H
        load_fc = np.empty(H)
        take = min(H - offset, H)
        load_fc[:H-offset] = forecasts_H[fc_w, offset:offset+H-offset]
        if H - offset < H:
            nxt = min(fc_w+1, len(forecasts_H)-1)
            load_fc[H-offset:] = forecasts_H[nxt, :offset]
        load_fc = np.clip(load_fc, 0.0, None)
        pv_fc  = pv[start:start+H]  if start+H <= N else np.pad(pv[start:],  (0, start+H-N), "edge")
        buy_fc = buy[start:start+H] if start+H <= N else np.pad(buy[start:], (0, start+H-N), "edge")
        sel_fc = sell[start:start+H] if start+H <= N else np.pad(sell[start:],(0, start+H-N), "edge")

        res = solve_lp(soc, load_fc, pv_fc, buy_fc, sel_fc, terminal_value=terminal_value)
        if res is not None:
            pc_plan, pd_plan = res[0], res[1]
        else:
            pc_plan = pd_plan = np.zeros(H)

        for h, t in enumerate(range(start, end)):
            if h < len(pc_plan):
                p_b_plan = float(pd_plan[h] - pc_plan[h])
            else:
                p_b_plan = 0.0
            p_b_act, p_g, soc, cost = execute_step(p_b_plan, load[t], pv[t], buy[t], sell[t], soc)
            p_batt[t] = p_b_act; p_grid[t] = p_g; soc_arr[t+1] = soc; cost_arr[t] = cost

    return dict(bill=float(cost_arr.sum()), p_batt=p_batt, p_grid=p_grid,
                soc=soc_arr, cost=cost_arr)


# ============================================================================
# Generate stride-1 forecasts for one month using RecursiveRollingForecaster
# ============================================================================
def generate_stride1_forecasts(rfcaster: RecursiveRollingForecaster,
                                X_full: np.ndarray, y_full: np.ndarray,
                                start_idx_month: int, N: int, H: int) -> np.ndarray:
    """Return shape (N, H): row t = H-step forecast starting at start_idx_month + t.
    Clips N so that start_idx + N + H - 1 stays within X_full bounds.
    """
    max_valid = X_full.shape[0] - H
    N_safe = min(N, max_valid - start_idx_month)
    start_indices = np.arange(start_idx_month, start_idx_month + N_safe, dtype=np.int64)
    preds, actuals, timing = rfcaster.rolling_forecast(X_full, y_full, start_indices, H)
    return np.asarray(preds, dtype=np.float32)   # shape (N_safe, H)


# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 68)
    print("battery_controller_v2.py  --  Multi-strategy comparison Apr+Sep 2025")
    print("=" * 68)

    # ---- [1] Load + train --------------------------------------------------
    print("\n[1] Preparing feature matrix and training ensemble ...")
    t_train0 = time.time()
    df_raw, feat_df = prepare_feature_matrix(DATA_PATH)
    pipeline = train_pipeline(feat_df)
    models    = pipeline["models"]
    weights   = pipeline["weights"]
    bias      = pipeline["global_bias"]
    feat_cols = pipeline["feature_cols"]
    X_full    = feat_df[feat_cols].to_numpy(dtype=np.float32)
    y_full    = feat_df["load_p"].to_numpy(dtype=np.float32)
    ts_full   = feat_df["timestamp"]   # Series of Timestamps
    print(f"    Training done in {time.time()-t_train0:.1f}s  "
          f"| features: {len(feat_cols)}  X_full: {X_full.shape}")

    rfcaster = RecursiveRollingForecaster(models, weights, bias, feat_cols)

    # ---- [2] Load raw dataset for actual load/PV/prices --------------------
    print("\n[2] Loading raw 2025 dataset ...")
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["Selling_price_eur_kwh"] = df["Selling_price_eur_kwh"].ffill()
    df["buying_price_eur_kwh"]  = df["buying_price_eur_kwh"].ffill()
    s = df["load_p"].mask(df["load_p"] == 0)
    df["load_p"] = s.interpolate(limit=4).ffill().bfill().clip(lower=0)
    df2025 = df[df["timestamp"].dt.year == 2025].reset_index(drop=True)
    print(f"    2025 rows: {len(df2025)}")

    # ---- [3] Oracle load (perfect foresight from feat_df) ------------------
    # feat_df has cleaned load_p aligned to X_full rows
    # For 2025, oracle forecast = actual cleaned load from feat_df

    # Results storage
    all_results = {}

    print("\n[3] Running strategies on each month ...")

    for month_label, (m_start, m_end) in MONTHS.items():
        print(f"\n--- {month_label} ---")

        # Slice 2025 data for this month
        mask2025 = (df2025["timestamp"] >= m_start) & (df2025["timestamp"] <= m_end)
        sub = df2025[mask2025].reset_index(drop=True)
        N = len(sub)
        load = sub["load_p"].to_numpy(dtype=np.float64)
        pv   = sub["pv_p"].to_numpy(dtype=np.float64)
        buy  = sub["buying_price_eur_kwh"].to_numpy(dtype=np.float64)
        sell = sub["Selling_price_eur_kwh"].to_numpy(dtype=np.float64)
        batt_raw = sub["battery_p"].to_numpy(dtype=np.float64)
        print(f"    N={N}  load_mean={load.mean():.3f}kW  pv_mean={pv.mean():.3f}kW")

        # Find start index in feat_df for this month
        feat_month_mask = (ts_full >= m_start) & (ts_full <= m_end)
        feat_month_idx  = np.where(feat_month_mask)[0]
        if len(feat_month_idx) == 0:
            print(f"    ERROR: no feat_df rows for {month_label}"); continue
        start_idx_feat = int(feat_month_idx[0])
        N_feat = len(feat_month_idx)
        print(f"    feat_df start_idx={start_idx_feat}  N_feat={N_feat}")
        # Use the smaller of N and N_feat to be safe
        N_run = min(N, N_feat)

        month_res = {}

        # -- Baseline A (reconstructed SoC) --
        print("    [A] Baseline A ...")
        A = baseline_A_reconstructed(load[:N_run], pv[:N_run], batt_raw[:N_run],
                                     buy[:N_run], sell[:N_run], soc0=0.5)
        month_res["baseline_A"] = A
        print(f"        bill: EUR {A['bill']:>8.2f}  soc_violations: {A['n_soc_clip']}")

        # -- Baseline B --
        net_B = np.clip(load[:N_run] - pv[:N_run], -P_GRID_MAX, P_GRID_MAX)
        imp_B = np.maximum(net_B, 0.0); exp_B = np.maximum(-net_B, 0.0)
        bill_B = float(np.sum(imp_B * buy[:N_run] * DT - exp_B * sell[:N_run] * DT))
        month_res["baseline_B"] = {"bill": bill_B}
        print(f"    [B] Baseline B bill: EUR {bill_B:>8.2f}")

        # -- Rule-based --
        print("    [C] Rule-based heuristic ...")
        t0 = time.time()
        RB = run_rule_based(load[:N_run], pv[:N_run], buy[:N_run], sell[:N_run], soc0=0.5)
        month_res["rule_based"] = RB
        print(f"        bill: EUR {RB['bill']:>8.2f}  time: {time.time()-t0:.1f}s")

        # -- LP strategies at different horizons --
        for H in [1, 4, 16, 24, 96]:
            tag = f"lp_H{H}"
            print(f"    [LP H={H}] stride-1 forecast generation ...")
            t0 = time.time()
            # Cap N_run to avoid going past X_full bounds
            N_fc = min(N_run, X_full.shape[0] - start_idx_feat - H)
            fc = generate_stride1_forecasts(rfcaster, X_full, y_full,
                                             start_idx_feat, N_fc, H)
            print(f"        forecast shape: {fc.shape}  gen_time: {time.time()-t0:.1f}s")

            print(f"        running LP ...")
            t0 = time.time()
            res = run_lp_stride1(load[:N_fc], pv[:N_fc], buy[:N_fc], sell[:N_fc],
                                  fc, H=H, soc0=0.5, terminal_value=0.05)
            month_res[tag] = res
            print(f"        bill: EUR {res['bill']:>8.2f}  time: {time.time()-t0:.1f}s")

        # -- Oracle (perfect foresight, stride-1, H=24) --
        print("    [Oracle H=24] perfect foresight LP ...")
        t0 = time.time()
        N_oc = min(N_run, X_full.shape[0] - start_idx_feat - 24)
        # Oracle forecast = actual load from feat_df
        oracle_fc = np.zeros((N_oc, 24), dtype=np.float32)
        for t in range(N_oc):
            idx = start_idx_feat + t
            end = min(idx + 24, len(y_full))
            take = end - idx
            oracle_fc[t, :take] = y_full[idx:end]
            if take < 24:
                oracle_fc[t, take:] = y_full[end-1] if end > 0 else 0.0
        oracle_res = run_lp_stride1(load[:N_oc], pv[:N_oc], buy[:N_oc], sell[:N_oc],
                                     oracle_fc, H=24, soc0=0.5, terminal_value=0.05)
        month_res["oracle"] = oracle_res
        print(f"        bill: EUR {oracle_res['bill']:>8.2f}  time: {time.time()-t0:.1f}s")

        all_results[month_label] = month_res

    # ---- [4] Aggregate and print -------------------------------------------
    print("\n" + "=" * 68)
    print("AGGREGATE RESULTS  (Apr + Sep 2025)")
    print("=" * 68)

    strategy_keys = [
        ("Baseline A (reconstructed SoC)", "baseline_A",   "bill"),
        ("Baseline B (no battery)",         "baseline_B",  "bill"),
        ("Rule-based heuristic",            "rule_based",   "bill"),
        ("LP  H=1  K=1 stride-1 (15min)",   "lp_H1",        "bill"),
        ("LP  H=4  K=1 stride-1 (1h)",     "lp_H4",        "bill"),
        ("LP  H=16 K=1 stride-1 (4h)",     "lp_H16",       "bill"),
        ("LP  H=24 K=1 stride-1 (6h)",     "lp_H24",       "bill"),
        ("LP  H=96 K=1 stride-1 (24h)",    "lp_H96",       "bill"),
        ("Oracle H=24 perfect foresight",   "oracle",       "bill"),
    ]

    totals = {}
    for name, key, field in strategy_keys:
        tot = 0.0
        for m_label in MONTHS:
            m = all_results.get(m_label, {})
            entry = m.get(key, {})
            if isinstance(entry, dict):
                val = entry.get(field, entry.get("bill_eur", float("nan")))
            else:
                val = entry
            tot += val if val == val else 0.0
        totals[key] = tot

    bill_A = totals["baseline_A"]

    print(f"\n{'Strategy':<42} {'Total EUR':>10} {'vs A EUR':>10} {'vs A %':>8}")
    print("-" * 75)
    lines_txt = []
    for name, key, _ in strategy_keys:
        bill = totals[key]
        save = bill_A - bill
        pct  = save / abs(bill_A) * 100 if bill_A else 0.0
        marker = " <-- BEST" if key == min(
            [k for _, k, _ in strategy_keys if k != "oracle"],
            key=lambda k: totals[k]) else ""
        line = f"{name:<42} {bill:>10.2f} {save:>+10.2f} {pct:>+7.2f}%{marker}"
        print("  " + line); lines_txt.append(line)

    print("\n  Per-month breakdown:")
    print(f"  {'Month':<18} " + "  ".join(f"{k:<8}" for _, k, _ in strategy_keys))
    for m_label in MONTHS:
        m = all_results.get(m_label, {})
        row = f"  {m_label:<18} "
        for _, key, field in strategy_keys:
            entry = m.get(key, {})
            val = entry.get(field, entry.get("bill_eur", float("nan"))) if isinstance(entry, dict) else entry
            row += f"{val:>10.2f}  "
        print(row)

    # ---- [5] Save summary text ---------------------------------------------
    summary_path = OUT_DIR / "summary_v2.txt"
    with open(summary_path, "w") as f:
        f.write("battery_controller_v2 -- Apr + Sep 2025\n")
        f.write("=" * 64 + "\n\n")
        f.write("Settings: SoC=0.5 reset each month, PV treated as known exogenous.\n")
        f.write("Forecast: RecursiveRollingForecaster, stride-1 (fresh per step).\n\n")
        f.write(f"{'Strategy':<42} {'Total EUR':>10} {'vs A EUR':>10} {'vs A %':>8}\n")
        f.write("-" * 75 + "\n")
        for line in lines_txt:
            f.write("  " + line + "\n")
        f.write("\nPer-month breakdown:\n")
        for m_label in MONTHS:
            m = all_results.get(m_label, {})
            for _, key, field in strategy_keys:
                entry = m.get(key, {})
                val = entry.get(field, entry.get("bill_eur", float("nan"))) if isinstance(entry, dict) else entry
            f.write(f"  {m_label}\n")
            for name, key, field in strategy_keys:
                entry = m.get(key, {})
                val = entry.get(field, entry.get("bill_eur", float("nan"))) if isinstance(entry, dict) else entry
                f.write(f"    {name:<42}: EUR {val:>8.2f}\n")
            f.write("\n")

    # ---- [6] Bar chart comparison ------------------------------------------
    labels  = [n.split("(")[0].strip() for n, _, _ in strategy_keys]
    apr_vals = []
    sep_vals = []
    for _, key, field in strategy_keys:
        for vals_list, m_label in [(apr_vals, "April 2025"), (sep_vals, "September 2025")]:
            entry = all_results.get(m_label, {}).get(key, {})
            val = entry.get(field, entry.get("bill_eur", 0.0)) if isinstance(entry, dict) else entry
            vals_list.append(float(val))

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(labels)); w = 0.35
    bars_a = ax.bar(x - w/2, apr_vals, w, label="April 2025", color="#2471A3", alpha=0.85)
    bars_s = ax.bar(x + w/2, sep_vals, w, label="September 2025", color="#E8A020", alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Bill (EUR)"); ax.set_title("Strategy Comparison -- Apr + Sep 2025")
    ax.legend()
    for bar, val in list(zip(bars_a, apr_vals)) + list(zip(bars_s, sep_vals)):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.3 if val >= 0 else -1.0),
                f"{val:.1f}", ha="center", va="bottom" if val >= 0 else "top",
                fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "strategy_comparison.png", dpi=130)
    plt.close(fig)

    print(f"\nDone.  Results saved to: {OUT_DIR}")
    print(f"  summary_v2.txt")
    print(f"  strategy_comparison.png")


if __name__ == "__main__":
    main()
