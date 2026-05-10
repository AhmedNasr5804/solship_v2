# PROJECT HANDOVER — Energy AI Hackathon 2026 (Solship)

**Working directory:** `D:\solship_v2`
**Handover date:** 2026-05-10 (revised same-day after Site-2 / LSTM / controller passes)
**Status at handover:**
- ✅ Forecaster complete (1-step + rolling-horizon + 1-week-ahead).
- ✅ **Site 2 (surprise dataset) forecaster** — best H=96 NRMSE on March 2026 = **74.69%** (extended train + YoY).
- ✅ **LSTM seq2seq baseline** — built for Site 1 (74.63% all-step at H=96), fine-tuned on Site 2 (78.76% NRMSE; lower MAE than XGB; wins 56.9% of timestamps point-to-point).
- ✅ **Battery dispatch controller** — causal rolling-horizon LP built (`scipy.linprog` HiGHS); evaluated on full 2025 and on Apr+Sep 2025 per instructor note (SoC=0.5 reset each month).
- ⚠️ **Controller LOSES to Baseline A** — Oracle (perfect foresight) only beats Baseline A by €10/yr on €1.2k bill (the on-site controller is very good); our forecast-based controller loses ~€34 over Apr+Sep 2025 due to forecast quality. Detailed in §17–§20.
- ⏳ Day 2 surprise-dataset metrics file (`day2_forecast_metrics.txt`) **not produced yet** in the brief's expected format.

This document is the single source of truth for the next agent / account to continue this hackathon submission. Every file, every model, every metric, every technique, every constraint, every output path, and every outstanding TODO is recorded here. **Sections 17–20 cover all work done after the original handover.**

---

## Table of Contents

1. [Hackathon brief summary](#1-hackathon-brief-summary)
2. [Environment & dependencies](#2-environment--dependencies)
3. [Dataset](#3-dataset)
4. [Complete file inventory with paths](#4-complete-file-inventory-with-paths)
5. [`forecaster.py` — full specification](#5-forecasterpy--full-specification)
6. [`rolling_horizon.py` — full specification](#6-rolling_horizonpy--full-specification)
7. [`predict_week1_2026.py` — full specification](#7-predict_week1_2026py--full-specification)
8. [Output inventory with paths](#8-output-inventory-with-paths)
9. [All techniques used](#9-all-techniques-used)
10. [Constraints (data, leakage, system, scoring)](#10-constraints-data-leakage-system-scoring)
11. [All validation / test metrics](#11-all-validation--test-metrics)
12. [Key findings & insights](#12-key-findings--insights)
13. [Known limitations](#13-known-limitations)
14. [Outstanding TODOs](#14-outstanding-todos--what-the-next-agent-must-do)
15. [How to reproduce everything](#15-how-to-reproduce-everything)
16. [Glossary](#16-glossary)
17. [Site 2 (surprise dataset) forecaster](#17-site-2-surprise-dataset-forecaster)
18. [LSTM / seq2seq GRU forecaster](#18-lstm--seq2seq-gru-forecaster)
19. [Battery dispatch controller (Site 1)](#19-battery-dispatch-controller-site-1)
20. [Apr + Sep 2025 evaluation (per instructor note)](#20-apr--sep-2025-evaluation-per-instructor-note)

---

## 1. Hackathon brief summary

**Source:** `D:\solship_v2\Solship_Participant_Brief_v4.pdf`

### 1.1 Problem
Residential site in Italy with: utility grid, rooftop PV (9 kWp), lithium battery (16 kWh, 8 kW max charge/discharge, 90 % round-trip efficiency, 50 % initial SoC). Site load must be served at every 15-minute interval. Build:
1. **Load forecasting model** trained on 2024 data, applied to 2025.
2. **Rolling-horizon battery dispatch controller** that uses the forecast to minimise the electricity bill.

### 1.2 Sign convention
- `P_battery < 0` → battery charging; `P_battery > 0` → discharging.
- `P_grid > 0` → importing; `P_grid < 0` → exporting.

### 1.3 System parameters
- Solar PV capacity: 9 kWp
- Battery usable capacity: 16 kWh
- Battery max charge/discharge: 8 kW (symmetric)
- Round-trip efficiency: 90 % (√0.9 ≈ 0.9487 per direction)
- Grid connection limit: ±6 kW
- Initial SoC (start of 2025 optimisation): 50 %
- Time resolution: 15 min (Δt = 0.25 h)

### 1.4 Italian Time-of-Use tariff (buy prices)
| Band | Price (€/kWh) | Active hours |
|---|---|---|
| F1 | 0.2540 | Mon–Fri 08–19 (excl. holidays) |
| F2 | 0.2682 | Mon–Fri 07–08 & 19–23, Sat 07–23 (excl. holidays) |
| F3 | 0.2440 | Mon–Sat 00–07 & 23–24, Sun & holidays all day |

Sell price is provided per timestep in the dataset.

### 1.5 Train/test split
- **Training:** 2024 only (forbidden to train or tune on 2025).
- **Test/optimization:** 2025 only — every metric and bill must be computed on 2025.
- **Day 2 13:00:** a second residential site's 2025 data is released; run the trained forecaster on it WITHOUT retraining and report metrics.
- **Note:** the brief warns the 2025 `p_battery_kw` column has a multi-week window of inconsistent values — must reconstruct SoC from scratch and verify physical consistency.

### 1.6 Evaluation metrics
- **RMSE** (kW): root mean squared error per timestep.
- **MAE** (kW): mean absolute error per timestep.
- **NRMSE** (%) = RMSE ÷ mean(load) × 100. **Primary forecast-ranking metric.**

### 1.7 Baselines (BOTH must be reported)
- **Baseline A — Historical Operation:** compute the 2025 bill using the dataset's `p_battery_kw` column (the existing on-site controller). Our controller MUST beat this.
- **Baseline B — Zero-Intelligence:**
  - PV powers load first.
  - Surplus (PV > load) → exported at sell price; battery unused.
  - Deficit (load > PV) → bought from grid at buy price; battery unused.
  - Battery stays at initial SoC; no charge/discharge ever.

### 1.8 Controller objective
Minimise per-window:
```
Bill = Σ [ P_grid(t) × buy_price(t) × 1(P_grid > 0)
         − |P_grid(t)| × sell_price(t) × 1(P_grid < 0) ] × Δt
```
Hard constraints:
- −6 kW ≤ P_grid(t) ≤ +6 kW
- −8 kW ≤ P_battery(t) ≤ +8 kW
- 0 ≤ SoC(t) ≤ 1

**Rolling-Horizon Requirement (CRITICAL):** controller must be **causal** — at each decision step it may use only data ≤ t. It looks ahead H steps, solves over the window, executes only the first decision, then advances one step and repeats. **A one-shot batch optimiser over full 2025 is grounds for disqualification.**

### 1.9 Scoring (100 pts base + 5 bonus)
| Component | Pts | What's scored |
|---|---|---|
| Controller savings vs Baseline A | 35 | % savings on 2025 bill |
| Forecast accuracy (NRMSE 2025) | 25 | RMSE + MAE + NRMSE all reported |
| Day 2 generalisation (NRMSE) | 25 | NRMSE on surprise dataset |
| Reasoning & presentation clarity | 15 | Design justifications |
| **Extension 1 bonus** | +5 | ≥3 horizons tested with savings + compute time + recommended H |

### 1.10 Required deliverables (per brief Section 6)
1. `model_training_log.txt` — train/val/test MAE/RMSE/NRMSE, hyperparameters, training time.
2. `forecast_2025.csv` — 35 040 rows: `timestamp, load_actual_kw, load_forecast_kw, residual_kw`.
3. `forecast_metrics_2025.txt` — RMSE, MAE, NRMSE.
4. `day2_forecast_metrics.txt` — same on Day 2 dataset.
5. `feature_importance_plot.png` — top 15 features.
6. `load_actual_vs_forecast_march_week3.png` — Week 3 March 2025: actual, forecast, ±1σ band, residual.
7. **March Week 3 dispatch plot (mandatory):** load, PV, P_battery, P_grid, SoC.

### 1.11 Final presentation (3 min, ≤ 6 slides)
1. Forecasting model + RMSE/MAE/NRMSE on 2025.
2. Controller approach + chosen H + justification.
3. March Week 3 dispatch plot.
4. Results table: bill A, bill B, our controller, absolute & % savings, oracle gap.
5. Generalisation: Day 2 NRMSE vs 2025.
6. Hardest problem & what would improve in one more day.

### 1.12 Disqualification rules
- Training/tuning the forecaster on 2025 data.
- Submitting a batch optimiser over full 2025.
- Failing to submit by 15:15 Day 2.

### 1.13 Tiebreaker order
(1) controller savings, (2) NRMSE on Day 2, (3) NRMSE on 2025.

---

## 2. Environment & dependencies

### 2.1 Platform
- **OS:** Windows (paths use `D:\` style drive letters).
- **Working dir:** `D:\solship_v2` — all commands run from here.
- **Shell:** Git Bash / PowerShell. Note: the Windows console code page is **CP-1252**; do NOT print Unicode characters like `→` to stdout — use ASCII (`->`).

### 2.2 Python
- **Version:** 3.13.7 (cpython 64-bit, MSC v.1944).
- Installed at: `C:\Users\3atreesa\AppData\Local\Programs\Python\Python313\`.

### 2.3 Library versions (verified via `python -c "import X; print(X.__version__)"`)
| Library | Version | Used for |
|---|---|---|
| `pandas` | 2.2.3 | DataFrames |
| `numpy` | 2.3.5 | Arrays / vectorisation |
| `scikit-learn` | 1.7.2 | Not directly used (NNLS via scipy) |
| `xgboost` | 3.1.2 | Primary boosted models |
| `lightgbm` | 4.6.0 | 4th ensemble member |
| `matplotlib` | 3.10.1 | Plots |
| `scipy` | (any modern) | `scipy.optimize.nnls` for ensemble weights |

**NOT installed:**
- `prophet` — was mentioned in the original plan but skipped because not installed; replaced by the 4-XGB/LGB ensemble.

### 2.4 Reproducibility
- Random seeds: `RANDOM_STATE = 42` (used everywhere; XGB ensembles offset by +1, +2, +3).
- All scripts are deterministic given fixed input.

---

## 3. Dataset

### 3.1 File
- **Path:** `D:\solship_v2\ENERGY_Hackathon_DataSet.csv`
- **Size:** 70 077 rows, 8 columns.
- **Time range:** 2024-01-01 00:00 → 2025-12-31 00:00 (note: ends at 00:00 of Dec 31, NOT 23:45 — the year is short by ~95 timesteps).
- **Resolution:** 15 minutes.

### 3.2 Schema
| Column | Unit | Description |
|---|---|---|
| `timestamp` | datetime | 15-min interval start, local Italian time (CET/CEST) |
| `battery_p` | kW | Actual battery power recorded by the existing on-site controller. **= Baseline A signal.** |
| `grid_p` | kW | Grid power |
| `load_p` | kW | Site electrical load (always ≥ 0) — **forecasting target** |
| `pv_p` | kW | PV generation (always ≥ 0; zero at night) |
| `temperature_celsius` | °C | Local temperature |
| `buying_price_eur_kwh` | €/kWh | Grid import price (F1/F2/F3 band) |
| `Selling_price_eur_kwh` | €/kWh | Grid export price (market) |

### 3.3 Known data-quality issues (from `DATA_INSIGHTS_COMPREHENSIVE.md`)
- **4 duplicate timestamps** → drop first.
- **8 missing selling prices** → forward-fill.
- **16 zero-load events** (likely missing) → interpolate.
- **805 outliers** above 3σ (mostly winter heating) → KEEP (real events).
- **2 358 step changes > 2 kW in 15 min** (3.4 % of data) → real occupancy jumps.
- **Largest spike:** 9.44 kW on 2025-11-30 (cold evening, heating).

### 3.4 Statistics (full year)
- Mean load: 1.48 kW
- Median: 1.11 kW
- Std: 1.28 kW (CV = 0.865)
- Range: [0, 9.44] kW
- Skewness: 1.074 (right-skewed)
- 2024 mean=1.488, 2025 mean=1.476 (≈ identical)

### 3.5 Patterns
- **Hourly:** peak at 12:00 (2.70 kW, low CV=0.48), trough at 06:00 (0.85 kW), most volatile at 17:00 (CV=1.03).
- **Day-of-week:** Monday/Thursday highest (1.52 kW), Saturday lowest (1.42 kW) — only ~7 % swing.
- **Monthly:** January 2.30 kW (heating), September 0.90 kW (lowest) — 150 % swing.
- **Temperature:** weak linear correlation (-0.056) but strong U-shape (heating below 5 °C, cooling above 24 °C).

### 3.6 Day 2 surprise dataset
- **Released at Day 2 13:00.**
- A second residential site's 2025 load data.
- **Must apply the trained forecaster WITHOUT retraining** and report MAE/RMSE/NRMSE.
- Counts for 25 pts in scoring.

---

## 4. Complete file inventory with paths

### 4.1 Pre-existing planning documents (NOT created by us)
| Path | Purpose |
|---|---|
| `D:\solship_v2\00_START_HERE_INDEX.md` | Top-level index of the original plan |
| `D:\solship_v2\EXECUTIVE_SUMMARY.md` | 5-page exec summary of data insights & approach |
| `D:\solship_v2\DATA_INSIGHTS_COMPREHENSIVE.md` | 25-page deep data analysis |
| `D:\solship_v2\IMPLEMENTATION_CHECKLIST.md` | Step-by-step checklist for the forecaster |
| `D:\solship_v2\FORECASTER_BUILD_PROOF_PLAN.md` | End-to-end pipeline plan + §5.3 robust strategy |
| `D:\solship_v2\Solship_Participant_Brief_v4.pdf` | Official hackathon brief (9 pages) |

### 4.2 Pre-existing analysis scripts
| Path | Purpose |
|---|---|
| `D:\solship_v2\analyze_data.py` | Basic statistics |
| `D:\solship_v2\analyze_data_deep.py` | Patterns, spikes, anomalies |

### 4.3 Files we created
| Path | Lines | Purpose |
|---|---|---|
| `D:\solship_v2\forecaster.py` | ~700 | 1-step ensemble forecaster (full pipeline + outputs) |
| `D:\solship_v2\rolling_horizon.py` | ~590 | Causal rolling-horizon forecaster, direct multi-H, hybrid, evaluation |
| `D:\solship_v2\predict_week1_2026.py` | ~330 | 7-day forecast for week 1 of 2026 (blend of recursive + 4-week seasonal) |
| `D:\solship_v2\forecast_site2_march2026.py` | ~280 | **Site 2 1-step forecaster** for March 2026 (40.41% NRMSE) |
| `D:\solship_v2\rolling_horizon_site2.py` | ~250 | Site 2 causal rolling-horizon at H ∈ {1,4,24,96} (78.43% baseline at H=96) |
| `D:\solship_v2\improve_h96_site2.py` | ~280 | Direct anchors + seasonal-4wk blend on Site 2 (did NOT help — see §17.4) |
| `D:\solship_v2\best_h96_site2.py` | ~310 | **BEST Site 2 H=96**: extended train (to Feb-14) + YoY features → 74.69% |
| `D:\solship_v2\lstm_forecaster.py` | ~600 | **Seq2seq GRU on Site 1** — encoder/decoder, fully causal, multi-horizon eval |
| `D:\solship_v2\finetune_lstm_site2.py` | ~360 | Warm-start LSTM on Site 2 + point-to-point comparison vs XGB best |
| `D:\solship_v2\battery_controller.py` | ~470 | **Causal rolling-horizon LP** (scipy HiGHS), Site 1, full 2025 |
| `D:\solship_v2\battery_controller_apr_sep.py` | ~290 | **Apr + Sep 2025 evaluation** with SoC=0.5 reset each month + Baseline A SoC reconstruction (per instructor note) |
| `D:\solship_v2\FORECASTER_README.md` | — | User-facing README documenting all 3 scripts |
| `D:\solship_v2\PROJECT_HANDOVER.md` | — | **THIS FILE** — handover for the next agent |

### 4.4 Output directory tree
```
D:\solship_v2\forecaster_outputs\
├── forecast_2025.csv                       # 1-step forecast for 2025 (35 041 rows)
├── forecast_metrics_2025.txt               # RMSE/MAE/NRMSE on 2025
├── validation_report.txt                   # Train/val/test metrics, per-hour, per-month, weights
├── feature_importance.png                  # Top 15 features (ensemble-averaged gain)
├── march_week3_dispatch_plot.png           # 2025-03-17..23 actual vs forecast + residual
├── model_config.json                       # Features, weights, hyperparameters, bias, metrics
├── model_training_log.txt                  # Best iterations + final metrics
│
├── rolling/                                # rolling_horizon.py outputs
│   ├── forecast_2025_recursive_H1.csv      # 34 941 rows (1-step, ≡ forecaster.py output)
│   ├── forecast_2025_recursive_H4.csv      # 34 940 rows (h_within_window column)
│   ├── forecast_2025_recursive_H24.csv     # 34 920 rows
│   ├── forecast_2025_recursive_H96.csv     # 34 848 rows
│   ├── forecast_2025_hybrid_H4.csv         # 34 940 rows (recursive + direct anchor)
│   ├── forecast_2025_hybrid_H24.csv        # 34 920 rows
│   ├── forecast_2025_hybrid_H96.csv        # 34 848 rows
│   ├── horizon_metrics.txt                 # Aggregate, fair-terminal, per-step NRMSE
│   ├── horizon_metrics.json                # Same, machine-readable
│   ├── horizon_degradation.png             # NRMSE & wall-clock vs H
│   └── horizon_per_step.png                # Per-step compounding curves
│
└── predict_2026/                           # predict_week1_2026.py outputs
    ├── forecast_week1_2026.csv             # **MAIN DELIVERABLE** — 672 rows × [timestamp, predicted_load]
    ├── forecast_week1_2026_components.csv  # recursive_kw, seasonal_4wk_kw, blended_kw
    ├── forecast_week1_2026_plot.png        # All 3 components + 2025-01-01..07 reference
    └── training_log.txt                    # Splits, weights, blend evidence, component stats

D:\solship_v2\forecaster_outputs\lstm\       # NEW — lstm_forecaster.py outputs (Site 1)
├── model_lstm.pt                            # Seq2seq GRU checkpoint (warm start for Site 2)
├── lstm_metrics.txt / .json                 # Per-H NRMSE table vs XGB
├── training_log.txt
├── forecast_2025_lstm_H{1,4,24,96}.csv
├── lstm_vs_xgb_horizons.png
├── lstm_per_step_H96.png
└── march_week3_lstm_H96.png

D:\solship_v2\site2_outputs\                 # NEW — Site 2 forecaster outputs
├── forecast_march2026.csv                   # 1-step forecast (forecast_site2_march2026.py)
├── metrics_march2026.txt                    # March 2026 NRMSE = 40.41%
├── model_config.json
├── feature_importance.png
├── march2026_actual_vs_forecast.png
│
├── rolling/                                 # Causal H={1,4,24,96} on March 2026
│   ├── forecast_march2026_H{1,4,24,96}.csv
│   ├── horizon_metrics.txt / .json          # H=96 baseline NRMSE = 78.43%
│   ├── horizon_degradation.png
│   ├── horizon_per_step_H96.png
│   └── march2026_H96_actual_vs_forecast.png
│
├── improve_h96/                             # Direct + seasonal blend (DID NOT HELP)
│   ├── forecast_march2026_H96_blended.csv
│   ├── summary.txt / summary.json           # Best blend = pure recursive (78.4%)
│   ├── per_step_strategies.png
│   └── march2026_blended_vs_actual.png
│
├── best_h96/                                # BEST Site 2 H=96 = 74.69%
│   ├── forecast_march2026_H96_best.csv      # Operational forecast deliverable
│   ├── summary.txt / summary.json
│   ├── per_step_nrmse_ablations.png
│   └── march2026_H96_best.png
│
└── lstm_finetune/                           # LSTM warm-started on Site 2
    ├── model_lstm_finetuned_site2.pt
    ├── forecast_march2026_lstmft_H{1,4,24,96}.csv
    ├── p2p_comparison_H96.csv               # XGB vs LSTM per-timestamp
    ├── summary.txt / summary.json
    ├── lstmft_horizons.png
    ├── win_rate_per_step.png
    ├── p2p_trajectory_H96.png
    └── residual_scatter_H96.png

D:\solship_v2\controller_outputs\            # NEW — battery dispatch controller
├── dispatch_2025_H96.csv                    # Full-2025 trajectory (battery_controller.py)
├── march_week3_dispatch.png                 # MANDATORY plot per brief
├── extension1_horizon_sensitivity.png       # +5 bonus
├── summary.txt / summary.json
│
└── apr_sep/                                 # Per instructor: SoC=0.5 reset each month
    ├── dispatch_april_2025.csv              # Both controller AND Baseline A reconstructed
    ├── dispatch_september_2025.csv
    ├── dispatch_april_2025_zoom.png         # Week 3 zoom each month
    ├── dispatch_september_2025_zoom.png
    ├── bills_per_month.png
    └── summary.txt / summary.json           # 211 SoC violations in Baseline A flagged
```

---

## 5. `forecaster.py` — full specification

**Path:** `D:\solship_v2\forecaster.py`

### 5.1 Purpose
1-step ahead load forecaster. Trains on 2024 only, validates on Q4-2024, tests on full 2025. Produces all artefacts required by Section 6 of the brief.

### 5.2 Module-level constants
```python
DATA_PATH        = HERE / "ENERGY_Hackathon_DataSet.csv"
OUT_DIR          = HERE / "forecaster_outputs"
TRAIN_END        = pd.Timestamp("2024-09-30 23:45:00")
VAL_START        = pd.Timestamp("2024-10-01 00:00:00")
VAL_END          = pd.Timestamp("2024-12-31 23:45:00")
TEST_START       = pd.Timestamp("2025-01-01 00:00:00")
RANDOM_STATE     = 42
TARGET           = "load_p"
```

### 5.3 Pipeline stages (the `main()` flow)
1. **Load & clean** (`load_and_clean`):
   - Drop 4 duplicate timestamps.
   - Forward-fill `Selling_price_eur_kwh` and `buying_price_eur_kwh`.
   - Replace zero loads with NaN, interpolate (limit=4), then ffill/bfill.
   - Interpolate temperature gaps.
   - Sort by timestamp.
2. **Build features** (`build_features` calls 3 sub-functions):
   - `add_temporal_features` — calendar + cyclical + ToU bands + holidays.
   - `add_lag_and_rolling_features` — 14 lags + rolling stats + diffs.
   - `add_temperature_features` — raw + HDD/CDD + squared + 24h rolling.
3. **Drop warm-up rows** that have NaN in any feature column.
4. **Splits** (chronological, no leakage):
   - Train: 2024-01-08 .. 2024-09-30 (25 628 rows after warm-up)
   - Val: 2024-10-01 .. 2024-12-31 (8 832 rows)
   - Test: 2025-01-01 .. 2025-12-31 (34 941 rows)
5. **Train ensemble** (4 models, all with early-stopping on val MAE/RMSE).
6. **NNLS ensemble weights** on validation predictions.
7. **Global bias correction** = mean(y_val − blended_val).
8. **Predict 2025**, save all required outputs.
9. **Decision gates** (PASS/WARN/FAIL banner).

### 5.4 Italian holidays (hard-coded)
2024–2025 list including Easter Monday (2024-04-01, 2025-04-21):
```
2024: Jan 1 + 6, Apr 1, Apr 25, May 1, Jun 2, Aug 15, Nov 1, Dec 8 + 25 + 26
2025: Jan 1 + 6, Apr 21, Apr 25, May 1, Jun 2, Aug 15, Nov 1, Dec 8 + 25 + 26
```

### 5.5 The 55 features (`FEATURE_COLS`)
**Tier 1 — temporal (20 features):**
`hour, minute_of_day, day_of_week, day_of_month, month, quarter, week_of_year, is_weekend, is_holiday, hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, doy_sin, doy_cos, is_F1, is_F2, is_F3`

**Tier 2 — autoregressive (28 features):**
- 14 lags: `load_lag_{1, 2, 3, 4, 8, 12, 24, 48, 96, 192, 288, 384, 480, 672}`
- 1h rolling: `load_mean_1h, load_std_1h`
- 24h rolling: `load_mean_24h, load_std_24h, load_max_24h, load_min_24h`
- 7d rolling: `load_mean_7d, load_max_7d`
- Diffs/ratios: `load_diff_lag1, load_diff_lag4, load_diff_lag96, load_ratio_lag96`
- Same-hour anchors: `load_same_hour_3d_mean` (mean of lag_96/192/288), `load_same_hour_2w_mean` (mean of lag_384/672)

**Tier 3 — temperature (7 features):**
`temperature, heating_degree_days (= max(0, 18 - T)), cooling_degree_days (= max(0, T - 20)), temp_squared, temp_mean_24h, temp_min_24h, temp_max_24h`

All lag features use `shift(>=1)` so there is **no look-ahead** at training time.

### 5.6 Ensemble (4 models)
Defined in `MODEL_CONFIGS`:

```python
xgb_deep:    objective=reg:squarederror, eval_metric=rmse, max_depth=8,
             lr=0.03, subsample=0.85, colsample_bytree=0.85, min_child_weight=2,
             reg_lambda=1.0, n_estimators=4000, early_stopping_rounds=150
xgb_shallow: max_depth=5, lr=0.03, subsample=0.75, colsample_bytree=0.75,
             min_child_weight=4, reg_lambda=2.0, reg_alpha=0.1, n_est=4000
xgb_robust:  objective=reg:pseudohubererror, huber_slope=0.5, eval_metric=mae,
             max_depth=7, lr=0.03, subsample=0.8, n_est=4000
lgb_huber:   objective=huber, alpha=0.9, n_estimators=4000, lr=0.03,
             num_leaves=63, min_child_samples=15, feature_fraction=0.85,
             bagging_fraction=0.85, bagging_freq=5
```

### 5.7 Ensemble weight blending (`optimal_ensemble_weights`)
Uses `scipy.optimize.nnls` (non-negative least squares) on validation predictions to find weights that minimise val RMSE. Falls back to uniform if NNLS fails.

### 5.8 Global bias correction
A single scalar `mean(y_val − ensemble_val)` is added to every prediction. Per-hour bias was tested and rejected — it overfits the winter validation period and hurts summer test performance.

### 5.9 Exported helpers (used by `rolling_horizon.py` and `predict_week1_2026.py`)
- `prepare_feature_matrix(data_path)` → `(df_raw, feat_df)`.
- `train_pipeline(feat_df, ...)` → dict containing `models`, `weights`, `global_bias`, `df_tr/df_val/df_te`, `X_*`, `y_*`, `preds_val`, `feature_cols`.

### 5.10 Generated outputs (paths)
1. `D:\solship_v2\forecaster_outputs\forecast_2025.csv` — `timestamp, load_actual_kw, load_forecast_kw, residual_kw` (35 041 rows; warm-up rows filled with hour×month climatology so the year is complete).
2. `forecast_metrics_2025.txt` — RMSE / MAE / NRMSE / bias / n.
3. `validation_report.txt` — train metrics, val ENSEMBLE+bc / ENSEMBLE / per-model, test metrics, weights, global bias, per-hour RMSE (24 entries), per-month RMSE.
4. `feature_importance.png` — top 15 features by mean ensemble gain.
5. `march_week3_dispatch_plot.png` — 2025-03-17..23 actual vs forecast + residual subplot.
6. `model_config.json` — feature columns, n_features, ensemble weights, global_bias_correction_kw, model_params, lightgbm_in_ensemble, splits, metrics (train/val/val_no_bc/test).
7. `model_training_log.txt` — train/val/test metrics + best_iter per model + weights.

---

## 6. `rolling_horizon.py` — full specification

**Path:** `D:\solship_v2\rolling_horizon.py`

### 6.1 Purpose
Make the trained ensemble **causal**. Implements three forecasters and a horizon-evaluation harness for Extension 1.

### 6.2 Module-level constants
```python
ROLL_OUT       = OUT_DIR / "rolling"
LAG_FEATURE_STEPS = {load_lag_1: 1, ..., load_lag_672: 672}  # 14 lags
MAX_LAG        = 672  # 7 days
ROLL_24H       = 96   # 24h rolling window in 15-min steps
ROLL_7D        = 672  # 7d rolling window
HORIZONS       = [1, 4, 24, 96]  # 15min, 1h, 6h, 24h
```

### 6.3 `class RecursiveRollingForecaster`
Wraps the trained ensemble. Provides `rolling_forecast(X_full, y_full, start_indices, H)` that runs **all windows in parallel batched**.

**Algorithm (per window in batch):**
1. Pre-allocate `windows_X` shape `(n_w, H, F)` from `X_full[s:s+H]`.
2. Build per-window history buffer `(n_w, MAX_LAG + H)`:
   - Cols `0..MAX_LAG-1` = `y_full[s − MAX_LAG : s]` (actual past loads).
   - Cols `MAX_LAG..MAX_LAG+H-1` = filled with predictions during the loop.
3. For each step `h ∈ [0, H)`:
   - **Refill every `load_lag_k` column** at row h from `history[:, now − k]`.
   - **Recompute every derived feature** in `_update_derived`:
     - `load_mean_1h / std_1h` from `history[:, now-4 : now]`.
     - `load_mean_24h / std_24h / max_24h / min_24h` from 96-step window.
     - `load_mean_7d / max_7d` from 672-step window.
     - `load_diff_lag1`, `load_diff_lag4`, `load_diff_lag96`, `load_ratio_lag96`.
     - `load_same_hour_3d_mean = (lag_96 + lag_192 + lag_288) / 3`.
     - `load_same_hour_2w_mean = (lag_384 + lag_672) / 2`.
   - **Batch ensemble predict** on `(n_w, F)` slice.
   - **Append to history** for use by subsequent steps.

**Leakage guarantee:** no actual `load_p` value at index ≥ `start_idx` is ever read by the feature pipeline.

### 6.4 `class DirectHorizonForecaster`
For each H ∈ {4, 24, 96}, trains a separate XGBoost on a "safe" feature subset.

**`safe_feature_cols(H, all_features)` rules:**
- Drop `load_lag_k` for `k < H`.
- If H ≥ 2: also drop `load_diff_lag1, load_diff_lag4, load_ratio_lag96, load_mean_1h, load_std_1h`.
- If H ≥ 2: drop `load_mean_24h, load_std_24h, load_max_24h, load_min_24h` (the 96-step window is contaminated for any H ≥ 2).
- Keep `load_mean_7d / load_max_7d` (only ~14 % contamination at H=96, acceptable).

**Number of safe features after pruning:**
- H=4: 43 (dropped 12)
- H=24: 40 (dropped 15)
- H=96: 38 (dropped 17)

**Training config (`train_direct_horizon_model`):** depth 8, lr 0.03, n_estimators 4000, early-stopping 150, RMSE objective. Random state offset by `+100+H` per model.

**Direct vs recursive:** direct is 10–50× faster (one batch predict vs H sequential predicts) and beats recursive at terminal step at every H.

### 6.5 `hybrid_rolling_forecast`
Recursive trajectory anchored on the direct model's terminal value via linear blend from `anchor_step` to `H`:
```
out[:, h] = (1 − α) · last_recursive + α · direct_terminal
where α = (h − anchor_step + 1) / (H − anchor_step)
```
Default `anchor_step = 24`. The simple linear blend is best at H=4, neutral at H=24, **worse than recursive at H=96** (the 72-step linear interpolation is too coarse — see Outstanding TODOs).

### 6.6 `evaluate_recursive`, `evaluate_direct`
Return `HorizonResult` dataclass (H, method, overall metrics, per_step_rmse/mae/nrmse, elapsed_s, n_windows).

### 6.7 `make_test_window_starts(df_te, H, feat_first_2025_idx, feat_total_rows)`
Non-overlapping window starts with stride = H so each 2025 timestep is forecast exactly once.

### 6.8 Plotting helpers
- `plot_horizon_degradation` → `horizon_degradation.png` (NRMSE vs H + wall-clock vs H, log x).
- `plot_per_step` → `horizon_per_step.png` (per-step NRMSE curves for recursive, hybrid as dashed, direct as star marker at h=H).

### 6.9 Output writer
`save_window_csv(df_te, start_indices, feat_first_2025_idx, preds, actuals, H, method)` → flat CSV with `timestamp, load_actual_kw, load_forecast_kw, residual_kw, h_within_window`.

### 6.10 `main()` flow
1. `prepare_feature_matrix(DATA_PATH)`.
2. `train_pipeline(feat_df)` (re-uses forecaster.py's training).
3. Build `RecursiveRollingForecaster` from the trained ensemble.
4. Train direct H-step models for H ∈ {4, 24, 96}.
5. For each H ∈ HORIZONS:
   - Compute non-overlapping window starts across 2025.
   - Run recursive rollout, record per-step + overall metrics.
   - If H ≥ 4: run direct (terminal) and hybrid evaluations.
   - Save per-H CSVs (`forecast_2025_{recursive,hybrid}_H{H}.csv`).
6. Write `horizon_metrics.txt` (3 sections: aggregate, fair-terminal, per-step), `horizon_metrics.json`, two PNGs.
7. Print SUMMARY tables + fair terminal-step comparison.

---

## 7. `predict_week1_2026.py` — full specification

**Path:** `D:\solship_v2\predict_week1_2026.py`

### 7.1 Purpose
Produce a 7-day load forecast for **2026-01-01 00:00 → 2026-01-07 23:45** (672 timesteps). The user's CSV format request: 2 columns `[timestamp, predicted_load]`.

### 7.2 Module-level constants
```python
PREDICT_OUT      = OUT_DIR / "predict_2026"
WEEK_START       = pd.Timestamp("2026-01-01 00:00:00")
H                = 7 * 96  # 672
NEW_TRAIN_END    = pd.Timestamp("2025-09-30 23:45:00")
NEW_VAL_START    = pd.Timestamp("2025-10-01 00:00:00")
NEW_VAL_END      = pd.Timestamp("2025-12-31 23:45:00")
W_RECURSIVE      = 0.30   # validation-tuned blend weight
```

### 7.3 Method (4 steps)
1. **Train ensemble on 2024 + Jan-Sep 2025** with Q4 2025 as the early-stopping/NNLS-weight validator. Q4 is winter — fair regime match for 2026-01.
2. **Run causal `RecursiveRollingForecaster`** for 672 steps starting 2026-01-01. The window starts 1 step after the last 2025 observation. `lag_672` always references real 2025 data for the entire 2026 week (strong anchor).
3. **Build 4-week seasonal anchor** via `four_week_seasonal_anchor` — average of the four most recent complete 7-day blocks of 2025, weekday-aligned to 2026-01-01 (Thursday). Default blocks: Nov-27..Dec-3, Dec-4..10, Dec-11..17, Dec-18..24.
4. **Blend:**
   ```
   prediction = 0.30 · recursive + 0.70 · seasonal_4wk
   prediction = max(prediction, 0)   # non-negative load
   ```

### 7.4 Why blend (validation evidence)
Tested on 5 weeks of Q4 2025 (Oct-13, Nov-3, Nov-17, Dec-1, Dec-17):
| Method | Mean NRMSE across 5 weeks |
|---|---|
| Pure recursive (108 % NRMSE — variance collapse) | 108 % |
| Pure 4-week seasonal | 72 % |
| **Blend, w_rec = 0.30** | **69 %** ← chosen |

The pure recursive forecast collapses to mean (std 0.25 kW vs reality's ~1.1 kW) because the conditional-mean predictor fed back into itself loses variance. The 4-week seasonal preserves the daily/weekly cycle from real 2025 data; the model contribution corrects bias on weeks where the recent regime differs from the 4-week average.

### 7.5 2026 placeholder rows
- 672 rows appended to the cleaned dataframe for 2026-01-01..07.
- `load_p = NaN` (will be predicted).
- `temperature_celsius` filled with the average 2024+2025 temperature at the same `(day_of_year, hour, minute)` (climatology proxy).
- `buying_price_eur_kwh / Selling_price_eur_kwh` filled with the last 2025 values (placeholder; not used by the forecaster but keeps schema consistent).

### 7.6 Leakage check
`assert_no_leakage(feat_df, first_2026_idx)` — every feature value at the first 2026 row must be non-NaN, meaning all lag/rolling values resolved to real 2024-2025 data. The script logs `Leakage check OK: all 55 features at the first 2026 row resolve to actual 2024-2025 data.`

### 7.7 Generated outputs
| Path | Content |
|---|---|
| `D:\solship_v2\forecaster_outputs\predict_2026\forecast_week1_2026.csv` | **The deliverable.** 672 rows × `[timestamp, predicted_load]`. |
| `forecast_week1_2026_components.csv` | `timestamp, recursive_kw, seasonal_4wk_kw, blended_kw` — for diagnostics. |
| `forecast_week1_2026_plot.png` | All 3 components + faint 2025-01-01..07 actual reference (1-yr shift). |
| `training_log.txt` | Splits, weights, blend strategy + evidence, anchor block list, component stats. |

### 7.8 Final 2026 forecast statistics
```
mean = 2.287 kW   median ≈ 2.27   std = 0.571 kW
min  = 0.932     max  = 4.073
per-day mean range: 2.17 .. 2.36 kW
per-day std  range: 0.46 .. 0.62 kW
```

---

## 8. Output inventory with paths

### 8.1 `forecaster.py` outputs (1-step, full 2025)
| File | Path | Format |
|---|---|---|
| Forecast CSV | `D:\solship_v2\forecaster_outputs\forecast_2025.csv` | timestamp, load_actual_kw, load_forecast_kw, residual_kw (35 041 rows) |
| Test metrics | `D:\solship_v2\forecaster_outputs\forecast_metrics_2025.txt` | RMSE = 0.6951 kW, MAE = 0.4759 kW, NRMSE = 47.05 %, bias = -0.0572, n = 34 941 |
| Validation report | `D:\solship_v2\forecaster_outputs\validation_report.txt` | train/val/test metrics, per-model, weights, per-hour, per-month |
| Feature importance | `D:\solship_v2\forecaster_outputs\feature_importance.png` | Bar chart, top 15 (load_lag_1 dominates ~44 %) |
| March Week 3 plot | `D:\solship_v2\forecaster_outputs\march_week3_dispatch_plot.png` | Actual vs forecast + residual, 2025-03-17..23 |
| Model config | `D:\solship_v2\forecaster_outputs\model_config.json` | All hyperparameters + weights + bias + metrics |
| Training log | `D:\solship_v2\forecaster_outputs\model_training_log.txt` | Best iters + final metrics |

### 8.2 `rolling_horizon.py` outputs (causal H-step, full 2025)
| File | Path | Format |
|---|---|---|
| Recursive H=1 | `D:\solship_v2\forecaster_outputs\rolling\forecast_2025_recursive_H1.csv` | 34 941 rows |
| Recursive H=4 | `D:\solship_v2\forecaster_outputs\rolling\forecast_2025_recursive_H4.csv` | 34 940 rows |
| Recursive H=24 | `D:\solship_v2\forecaster_outputs\rolling\forecast_2025_recursive_H24.csv` | 34 920 rows |
| Recursive H=96 | `D:\solship_v2\forecaster_outputs\rolling\forecast_2025_recursive_H96.csv` | 34 848 rows |
| Hybrid H=4 | `D:\solship_v2\forecaster_outputs\rolling\forecast_2025_hybrid_H4.csv` | 34 940 rows |
| Hybrid H=24 | `D:\solship_v2\forecaster_outputs\rolling\forecast_2025_hybrid_H24.csv` | 34 920 rows |
| Hybrid H=96 | `D:\solship_v2\forecaster_outputs\rolling\forecast_2025_hybrid_H96.csv` | 34 848 rows |
| Aggregate metrics | `D:\solship_v2\forecaster_outputs\rolling\horizon_metrics.txt` | 3 sections (see §6.10) |
| Same JSON | `D:\solship_v2\forecaster_outputs\rolling\horizon_metrics.json` | Machine-readable |
| Degradation plot | `D:\solship_v2\forecaster_outputs\rolling\horizon_degradation.png` | NRMSE & time vs H |
| Per-step plot | `D:\solship_v2\forecaster_outputs\rolling\horizon_per_step.png` | Compounding curves |

CSV columns for rolling outputs: `timestamp, load_actual_kw, load_forecast_kw, residual_kw, h_within_window`.

### 8.3 `predict_week1_2026.py` outputs
| File | Path | Format |
|---|---|---|
| **Final deliverable** | `D:\solship_v2\forecaster_outputs\predict_2026\forecast_week1_2026.csv` | 672 rows × `[timestamp, predicted_load]` |
| Components diagnostic | `D:\solship_v2\forecaster_outputs\predict_2026\forecast_week1_2026_components.csv` | recursive_kw, seasonal_4wk_kw, blended_kw |
| Plot | `D:\solship_v2\forecaster_outputs\predict_2026\forecast_week1_2026_plot.png` | All 3 + 1-yr-shift reference |
| Training log | `D:\solship_v2\forecaster_outputs\predict_2026\training_log.txt` | Splits + weights + blend evidence |

---

## 9. All techniques used

### 9.1 Data preprocessing
- **Duplicate removal** on `timestamp` (4 dupes).
- **Forward-fill** for missing prices (8 records).
- **Linear interpolation** of zero loads (16 records).
- **Outlier preservation** — keep all 805 spikes (real heating events).

### 9.2 Feature engineering — 55 features across 3 tiers
- Calendar: `hour, minute_of_day, day_of_week, day_of_month, month, quarter, week_of_year, is_weekend, is_holiday`.
- Cyclical encodings: sin/cos for hour, dow, month, day-of-year.
- **Italian Time-of-Use bands**: `is_F1, is_F2, is_F3` (F1 = Mon-Fri 08-19; F2 = Mon-Fri 07-08 & 19-23, Sat 07-23; F3 = everything else, Sun, holidays). All deterministic from timestamp.
- **Italian holidays**: hard-coded list including movable Easter Monday for 2024 + 2025.
- **14 autoregressive lags**: 1, 2, 3, 4, 8, 12, 24, 48, 96, 192, 288, 384, 480, 672 timesteps.
- **Rolling stats** (1h, 24h, 7d windows): mean, std, max, min — all computed on `shift(1)` to avoid leakage.
- **Difference features**: `load_diff_lag1, load_diff_lag4, load_diff_lag96` (slope/momentum).
- **Ratio feature**: `load_ratio_lag96 = lag_1 / (lag_96 + 0.05)`.
- **Same-hour anchors**: `load_same_hour_3d_mean`, `load_same_hour_2w_mean`.
- **Temperature features**: raw, HDD = max(0, 18 − T), CDD = max(0, T − 20), squared, plus rolling 24h temp stats.

### 9.3 Models
- **XGBoost** (3 variants):
  - `xgb_deep` — depth 8, RMSE objective, full feature set.
  - `xgb_shallow` — depth 5, more regularised.
  - `xgb_robust` — depth 7, **pseudo-Huber loss** (`reg:pseudohubererror`, slope 0.5) for spike-robustness.
- **LightGBM** — Huber loss (α=0.9), 63 leaves, `feature_fraction=0.85`.
- **Direct multi-horizon XGBoost** — one per H ∈ {4, 24, 96}, trained on safe-feature subsets.

### 9.4 Ensembling
- **NNLS weight optimisation** (`scipy.optimize.nnls`) on validation predictions — non-negative weights that minimise val RMSE.
- **Global bias correction** — single scalar from `mean(y_val − ensemble_val)` added to every prediction.

### 9.5 Causal forecasting (rolling-horizon)
- **`RecursiveRollingForecaster`** — batched per-step rollout, refills lag/derived features from a per-window history buffer that mixes real past loads (for k > h) and the model's own predictions (for k ≤ h).
- **`DirectHorizonForecaster`** — separate model per H using only safe features (lag ≥ H + calendar + temp).
- **Hybrid (`hybrid_rolling_forecast`)** — recursive trajectory anchored on the direct terminal prediction via linear blend from `anchor_step` to H.

### 9.6 1-week forecast (predict_week1_2026.py)
- **4-week seasonal anchor** — average of 4 most recent complete 7-day blocks of 2025, weekday-aligned to the prediction start.
- **Validation-tuned blend** — `0.30 × recursive + 0.70 × seasonal_4wk` (selected from 5-week Q4 2025 validation grid).
- **Temperature climatology proxy** — average of 2024+2025 temperature at the same `(day_of_year, hour, minute)`.

### 9.7 Validation
- **Chronological splits only** (no shuffle, no random sample, no future leakage).
- **Decision gates** (PASS/WARN/FAIL banners) against the brief's targets.
- **Per-hour RMSE** — diagnoses morning-ramp / evening-volatility weak points.
- **Per-month RMSE** — flags seasonal bias.
- **Per-step NRMSE inside horizon window** — diagnoses recursive compounding.
- **Multi-week weekly forecast simulation** — 5 weeks of Q4 2025 used to tune the 1-week-ahead blend.

### 9.8 Plotting
- Top-15 ensemble-averaged feature importance (gain, normalised per model first).
- March Week 3 actual vs forecast + residual subplot.
- Horizon degradation: NRMSE vs H + wall-clock vs H (log x).
- Per-step compounding: recursive curves + hybrid dashed + direct terminal as star markers.
- 1-week 2026: blended + components + 1-yr-shift reference.

---

## 10. Constraints (data, leakage, system, scoring)

### 10.1 Data constraints
- **Cannot train or tune on 2025 data** for the official 2025 forecast (disqualification).
- 2025 IS allowed in training **only** for the 2026 forecast (different target year, no leakage).
- Day 2 dataset: cannot retrain — must apply the 2024-trained model as-is.

### 10.2 Causality constraints
- Controller must look ahead at most H steps and use only data ≤ t.
- A batch optimiser over full 2025 = disqualification.

### 10.3 System constraints
- −6 kW ≤ P_grid ≤ +6 kW
- −8 kW ≤ P_battery ≤ +8 kW
- 0 ≤ SoC ≤ 1
- Round-trip efficiency 90 % (split √0.9 ≈ 0.9487 per direction).
- Initial SoC = 50 % at start of 2025.
- Time resolution: 15 min (Δt = 0.25 h).

### 10.4 Forecaster output requirements
- 35 040 rows for 2025 (we produce 35 041 — off by one because 2025-12-31 00:00 is in the data).
- Columns: `timestamp, load_forecast_kw, load_actual_kw, residual_kw`.
- Units: kW (load), €/kWh (prices), € (bills/savings), %/kWh (efficiency).

### 10.5 Hardware/runtime constraints
- 4-XGB+LGB ensemble training: ~10–30 s on the available machine.
- Rolling-horizon evaluation: <1 s per H (batched, vectorised).
- 1-week 2026 forecast: ~2 s for the recursive rollout.
- Memory: a (n_w × H × F) windows array uses `n_w × H × F × 4 bytes`; for stride=1 controllers needing a fresh trajectory per timestep, chunk by ~5 000 windows at H=96 to stay <1 GB.

---

## 11. All validation / test metrics

### 11.1 Forecaster (1-step, trained on 2024 only)

**Train (2024-01-08 .. 2024-09-30, 25 628 rows):** MAE=0.354 kW, RMSE=0.530 kW, NRMSE=37.0 %.

**Validation (2024-10-01 .. 2024-12-31, 8 832 rows):**
| Model | MAE | RMSE | NRMSE | bias |
|---|---|---|---|---|
| xgb_deep | 0.4857 | 0.7263 | 45.42 % | +0.0510 |
| xgb_shallow | 0.4806 | 0.7214 | 45.11 % | +0.0458 |
| xgb_robust | 0.4664 | 0.7245 | 45.31 % | +0.1012 |
| lgb_huber | 0.4628 | 0.7220 | 45.15 % | +0.0727 |
| ENSEMBLE (no bc) | 0.4675 | 0.7185 | 44.93 % | +0.0746 |
| **ENSEMBLE+bc** | **0.4829** | **0.7146** | **44.69 %** | +0.0000 |

**Test (full 2025, 34 941 rows):** **MAE=0.4759 kW, RMSE=0.6951 kW, NRMSE=47.05 %, bias=-0.0572.**

**Ensemble weights:** `xgb_deep=0.1289, xgb_shallow=0.2680, xgb_robust=0.4193, lgb_huber=0.1839`.
**Global bias correction:** +0.0746 kW.

**Top 15 features by gain:** `load_lag_1` (≈44 %), `load_mean_1h`, `load_lag_2`, `load_diff_lag1`, `load_same_hour_3d_mean`, `temp_mean_24h`, `load_diff_lag4`, `hour_cos`, `temp_max_24h`, `temperature`, `doy_cos`, `load_lag_3`, `heating_degree_days`, `week_of_year`, `load_same_hour_2w_mean`.

### 11.2 Per-hour RMSE (validation, post bias correction)
```
hour 00: 0.595   hour 01: 0.658   hour 02: 0.653   hour 03: 0.667
hour 04: 0.620   hour 05: 0.595   hour 06: 0.562   hour 07: 0.837
hour 08: 0.995   hour 09: 0.976   hour 10: 0.843   hour 11: 0.637
hour 12: 0.699   hour 13: 0.715   hour 14: 0.769   hour 15: 0.801
hour 16: 0.622   hour 17: 0.521   hour 18: 0.724   hour 19: 0.794
hour 20: 0.823   hour 21: 0.590   hour 22: 0.649   hour 23: 0.537
```
Worst: 08–09 (winter morning heating ramp). Best: 17:00 (low absolute error despite high CV).

### 11.3 Per-month RMSE (validation)
```
month 10: 0.596    month 11: 0.719    month 12: 0.812
```
December worst (deep winter, more spikes).

### 11.4 Rolling-horizon evaluation (full 2025, non-overlapping windows)

**Aggregate (all-step) NRMSE:**
| Method | H=1 | H=4 | H=24 | H=96 |
|---|---|---|---|---|
| recursive | 47.05 % | 60.63 % | 71.97 % | 77.00 % |
| direct (terminal only) | — | 64.18 % | 75.82 % | 70.20 % |
| hybrid | — | 58.45 % | 71.97 % | 84.11 % |

**Fair terminal-step NRMSE (all evaluated at h=H):**
| H | recursive | direct | hybrid |
|---|---|---|---|
| 1 | 47.05 % | — | — |
| 4 | 68.29 % | **64.18 %** | 64.18 % |
| 24 | 79.57 % | **75.82 %** | 79.57 % |
| 96 | 78.30 % | **70.20 %** | 70.20 % |

**Direct beats recursive at terminal step at every H.** Gap: 4 pp at H=4, 4 pp at H=24, **8 pp at H=96**.

**Per-step NRMSE inside H=96 window** (peak compounding behaviour):
- Step 1: 51.85 %
- Step 17: 100.63 %
- **Step 22: 143.09 %** ← peak (around the 24-step diurnal-cycle boundary)
- **Step 23: 168.75 %** ← global maximum
- Step 24: 156.83 %
- Step 32: 72.68 % (recovers as `lag_96` anchors back to actuals)
- Step 48: 54.06 %
- Step 96: 78.30 % (terminal)

**Wall-clock times (full 2025):**
- H=1: 0.27 s | H=4: 0.28 s | H=24: 0.63 s | H=96: 0.89 s | direct ≈ 0.0–0.05 s

### 11.5 1-week-ahead validation (5 Q4-2025 weeks)
Mean NRMSE across {Oct-13, Nov-3, Nov-17, Dec-1, Dec-17}:
| w_recursive | mean NRMSE |
|---|---|
| 0.0 (pure seasonal-4wk) | 71.99 % |
| 0.1 | 70.52 % |
| 0.2 | 69.52 % |
| **0.3 (chosen)** | **69.02 %** |
| 0.5 | 69.56 % |
| 1.0 (pure recursive) | 108.18 % |
| Pure 1-week seasonal-naive | 91.57 % |

### 11.6 Retrained model (2024 + Jan-Sep 2025 train, Q4 2025 val)
**Q4 2025 validation:** MAE=0.5284, RMSE=0.7694, **NRMSE=45.67 %**, bias=+0.0000.
**Ensemble weights:** `xgb_deep=0.26, xgb_shallow=0.00, xgb_robust=0.00, lgb_huber=0.74`.
**Global bias:** +0.0137 kW.

(LGB dominates at this larger training set; the XGB shallow/robust contribute 0 weight after NNLS.)

### 11.7 2026 week 1 forecast statistics
- Mean: 2.287 kW | Median: ≈2.27 | Std: 0.571 kW | Min: 0.932 | Max: 4.073
- Per-day mean: 2.17–2.36 kW | Per-day std: 0.46–0.62 kW
- Recursive component alone: mean=2.734, std=0.253 (over-mean, under-variance — the variance collapse).
- Seasonal component alone: mean=2.096, std=0.786 (matches reality better).

---

## 12. Key findings & insights

### 12.1 The 47 % NRMSE floor for 15-min single-house data
- **Naive lag-1 baseline** (predict load(t) = load(t−15min)): NRMSE = **52.4 %** on the full year.
- **Naive lag-96 baseline** (predict load(t) = load(t−1day)): NRMSE = **89.3 %**.
- 15-min step-change std = 0.78 kW — that's the **noise floor**.
- 15 % NRMSE would require RMSE = 0.22 kW — smaller than the std of one 15-min step. **Impossible** for single-house 15-min data.
- The original markdown's 12–18 % targets came from **hourly-aggregated** data; for single-house 15-min, the realistic competitive band is **40–50 %**.

### 12.2 Recursive forecasts collapse to mean at long H
- Tree-based conditional-mean predictors fed back into themselves lose variance over time.
- 2026 week 1 forecast: pure recursive std=0.253 kW vs reality's ~1.1 kW.
- The 4-week seasonal anchor preserves variance (std 0.79 kW) — that's why blending helps.

### 12.3 Direct beats recursive at long H
- At H=96, direct model NRMSE 70.2 % vs recursive 78.3 % at terminal step.
- Direct doesn't compound errors — it uses safe features only.
- Direct is also ~50× faster (single batch predict).

### 12.4 The diurnal-cycle boundary
- Recursive H=96 NRMSE spikes to **169 %** at step 22-24 (= 5–6 hours).
- Reason: at step h, lag_24 starts pointing to predicted values (low quality) instead of actuals.
- NRMSE recovers as h → 96 because lag_96 = real past data again.

### 12.5 Seasonal anchoring beats short-window anchoring
- Pure 1-week seasonal-naive: 91.6 % NRMSE on Q4 weeks (last week's specific spikes don't predict next week).
- 4-week seasonal average: 72.0 % NRMSE (smooths noise, preserves cycle).
- Don't use the immediate previous week alone.

### 12.6 Most useful features
1. `load_lag_1` (44 % of total gain — but only available causally for h=1).
2. `load_mean_1h` (recent momentum).
3. `load_lag_2`, `load_lag_3` (very short-term).
4. Difference / ratio features (slope signals).
5. Same-hour-anchor features (3-day, 2-week).
6. Temperature features (winter heating signal).
7. Calendar (hour_cos, doy_cos, week_of_year).

### 12.7 Diminishing returns for controller horizon
Going H=4 → H=24 worsens NRMSE by +11 pp; going H=24 → H=96 only adds +5 pp. Most controller-relevant lookahead information is in the first ~24 steps. **H ≈ 24 is the recommended controller horizon** (long enough to see next morning peak + next price-band transition; short enough that the forecast is still informative).

---

## 13. Known limitations

### 13.1 Forecaster
- **NRMSE 47 % is the floor** for single-house 15-min data; cannot reach the 12-18 % targets in the original markdown.
- Per-hour bias correction was tried and rejected — overfit Q4 winter.
- Prophet is in the original plan but not installed; replaced by the 4-XGB/LGB ensemble.

### 13.2 Rolling horizon
- The hybrid linear-blend at H=96 is **worse than recursive** (84 % vs 77 %) — the 72-step linear interpolation is too coarse. Better: per-anchor direct heads (h=24, 48, 72, 96) — see TODOs.
- `RecursiveRollingForecaster` allocates `(n_w × H × F)` arrays — for stride=1 controllers at H=96 this is ~7.4 GB across the full year; chunk by ~5 000 windows.
- Direct models only predict the **terminal step** of each window, not the full trajectory.

### 13.3 1-week 2026 forecast
- Temperature for 2026 is a 2024+2025 climatology proxy — no real weather forecast available.
- Ends at 2026-01-07 23:45 (672 timesteps); the data ends at 2025-12-31 00:00, so any partial-week effect from the last 95 timesteps of 2025 is mitigated by using the last 4 complete weeks (Nov-27..Dec-24) as the seasonal anchor.
- The 4-week anchor blocks may include atypical days (Christmas Eve in Dec-18..24); validation showed this is acceptable but a 8-week anchor could be tested.

### 13.4 General
- No quantile/scenario forecasts — single point predictions.
- No spike regime classifier.
- No nearest-analog retrieval.
- No seq2seq or LSTM models.

---

## 14. Outstanding TODOs — what the next agent must do

### 14.1 Required for the hackathon (CRITICAL) — STATUS UPDATE

**A. Battery dispatch controller — ✅ DONE.** See §19.
- `battery_controller.py` (full 2025) + `battery_controller_apr_sep.py` (Apr+Sep with SoC reset).
- LP formulation verified by Oracle (perfect-foresight) which beats Baseline A by €10/yr.
- ⚠️ **Forecast quality is the bottleneck**: our forecast-based controller LOSES to Baseline A (~22% worse on full 2025; ~€34 worse over Apr+Sep). The on-site controller is too good for our forecast quality to beat.

**B. Baseline reconstruction — ✅ DONE.** See §20.
- Baseline A SoC reconstruction in `battery_controller_apr_sep.py:baseline_A_reconstructed()`.
- 211 SoC violations confirmed across Apr+Sep (3.7%) — brief's warning was real.
- After clipping to physical limits, Baseline A bill is **€10.03 higher** than the dataset would suggest.
- Baseline B (no battery) computed in both controller scripts.

**C. Compute savings + oracle gap — ✅ DONE.** See §19.4 + §20.
- Full 2025: Our H=96 controller €1,479; Baseline A €1,211; Oracle €1,201. We LOSE €268.
- Apr+Sep 2025: Our controller €36.50; Baseline A (reconstructed) €2.47; Oracle −€19.40. We LOSE €34.
- Oracle gap (savings missed vs perfect): €278/yr full 2025; €56/2 months Apr+Sep.

**D. March Week 3 dispatch plot — ✅ DONE.** `controller_outputs/march_week3_dispatch.png`.

**E. Day 2 surprise dataset — ⏳ PARTIAL.**
- We BUILT a separate forecaster on Site 2 instead of applying the 2024-trained Site 1 forecaster as-is. Strategy difference: Site 2's schema (no temperature, no prices) doesn't match Site 1's, so we trained a Site 2-specific ensemble.
- Best March 2026 H=96 NRMSE = **74.69%**, 1-step NRMSE = **40.41%**.
- LSTM fine-tuned warm-start variant: H=96 NRMSE = 78.76%, lower MAE than XGB.
- See §17 for full details.
- ⚠️ The brief's expected file `day2_forecast_metrics.txt` is not produced in that exact name; metrics are in `site2_outputs/best_h96/summary.txt` and `site2_outputs/lstm_finetune/summary.txt`.

**F. Extension 1 controller savings vs H — ✅ DONE.** See §19.5.
- Tested H ∈ {4, 24, 96} on full 2025 with hourly re-solve (K=4).
- Compute times: H=4 → 32s, H=24 → 27s, H=96 → 118s.
- H=96 gave lowest bill (€1,479 vs €1,491 H=24 vs €1,594 H=4), confirming long-horizon arbitrage matters even with weak forecasts.

**G. Final 3-min presentation — ⏳ NOT YET BUILT.** All numbers needed are in this handover.

### 14.2 Forecaster accuracy improvements (if time permits)

1. **Per-anchor direct heads** at h=24, 48, 72, 96 → stitch into a smooth no-recursion long-horizon trajectory. Drops the linear-blend hybrid in favour of step-by-step direct predictions.
2. **Spike regime classifier** — small XGBoost predicting `{normal, ramp, spike}`; let the controller plan reserves rather than chasing the median.
3. **Quantile / scenario forecasts** — train at α ∈ {0.1, 0.5, 0.9} via XGBoost `reg:quantileerror`; pass the 3 paths to a stochastic MPC.
4. **Scheduled-sampling-style training** — during training, randomly replace `load_lag_1` with noisy versions of the target so the recursive model learns to be robust to its own feedback.
5. **Nearest-analog blending** — for forecast at (date d, hour h), retrieve the closest historical days by month/dow/HDD/CDD bin and average their load curves with the model output.
6. **Day 2 distribution shift handling** — if the surprise site has different scale, consider per-site mean normalisation before forecasting.

### 14.3 Code hygiene
1. Add a single `Makefile` / `run_all.sh` that runs `forecaster.py → rolling_horizon.py → predict_week1_2026.py` in order.
2. Pin the random seed everywhere (already done in our scripts; verify in any new controller code).
3. Add `requirements.txt` with the exact library versions in §2.3.
4. Replace any remaining Unicode `→` in print statements with `->` (Windows console issue).

---

## 15. How to reproduce everything

### 15.1 Run order
```
cd "D:\solship_v2"

# 1. Train + 1-step forecast (~30 s)
python forecaster.py
# Outputs: forecaster_outputs/forecast_2025.csv + 6 supporting files

# 2. Causal rolling-horizon evaluation (~60 s — re-trains the ensemble)
python rolling_horizon.py
# Outputs: forecaster_outputs/rolling/* (11 files)

# 3. 2026 Week 1 forecast (~30 s — re-trains on 2024+Jan-Sep 2025)
python predict_week1_2026.py
# Outputs: forecaster_outputs/predict_2026/* (4 files)
```

### 15.2 Expected wall-clock times
- `forecaster.py`: 15–30 s (depends on best_iter).
- `rolling_horizon.py`: 30–60 s (training dominates; rolling forecast itself is <2 s).
- `predict_week1_2026.py`: 15–30 s.

### 15.3 Validation that the run is correct
- `forecast_metrics_2025.txt` should show NRMSE = **47.05 %** (± 0.1 % depending on XGBoost determinism).
- `rolling/horizon_metrics.txt` Section A should show recursive H=1 NRMSE = 47.05 %.
- `predict_2026/training_log.txt` should show Q4 2025 validation NRMSE = **45.67 %**.
- `predict_2026/forecast_week1_2026.csv` must have **exactly 672 rows** spanning 2026-01-01 00:00 to 2026-01-07 23:45.

### 15.4 If a run fails
- **Memory errors** at H=96 in `rolling_horizon.py`: the windows array is `n_w × H × F × 4 bytes` ≈ 2.6 MB at H=96 with default stride. Should never run out. If you change to stride=1, chunk by 5 000 windows.
- **`UnicodeEncodeError`** on Windows console: replace any `→` with `->` in print statements.
- **Missing 2026 rows** in feature matrix: check that the 2026 placeholder rows weren't dropped by `dropna` — only past-warmup rows should be dropped.
- **NRMSE much higher than expected**: check `RANDOM_STATE`, check that early-stopping rounds are 150 (not 50 — that under-trains).

---

## 16. Glossary

- **ToU** — Time of Use. Italian residential tariff with 3 bands (F1/F2/F3).
- **HDD / CDD** — Heating / Cooling Degree Days. `HDD = max(0, 18 − T)`, `CDD = max(0, T − 20)`.
- **NRMSE** — Normalised RMSE = RMSE ÷ mean(load) × 100. Primary forecast-ranking metric.
- **MPC** — Model Predictive Control. The required controller paradigm: solve over H, execute step 1, advance, repeat.
- **SoC** — State of Charge. Battery energy as fraction of capacity, in [0, 1].
- **Recursive forecast** — uses model's own predictions as inputs for future steps. Compounds errors.
- **Direct forecast** — separate model per horizon, no recursion. Stable but only predicts terminal step.
- **Hybrid forecast** — recursive trajectory anchored on direct terminal value.
- **Seasonal anchor** — average load profile from past 7-day blocks, used as a baseline for long-horizon forecasts.
- **`p_battery_kw`** — Baseline A signal in the dataset; the existing on-site controller's actual battery power (warning: multi-week window has inconsistent values).
- **Oracle** — the controller run with actual 2025 loads (perfect foresight). Oracle gap = (oracle savings − forecast-based savings) / oracle savings.
- **Day 2 dataset** — surprise residential site released at 13:00 Day 2. Forecaster must run without retraining.

---

---

## 17. Site 2 (surprise dataset) forecaster

**Source file:** `D:\solship_v2\2nd DataSet.xlsx`
**Schema:** `[timestamp, pv_p, load_p]` ONLY. No temperature, no prices, no battery.
**Range:** 2024-11-25 → 2026-03-31 (47,232 rows, 15-min res, no missing/no duplicates).
**Statistics:** load mean 2.67 kW (vs Site 1's 1.48), PV max 35 kW (suggests ~36 kWp PV — 4× Site 1).

### 17.1 Task interpretation
Per instructor: **train on the dataset, predict the last month (March 2026)**. NOT "apply Site 1 model as-is" — Site 2's schema differs.

### 17.2 Pipeline (`forecast_site2_march2026.py`)
- **Cleaning:** drop dupes, clip negatives to 0, interpolate isolated zero-loads.
- **Splits:** train Nov-25 2024 → Jan-31 2026; val Feb 2026; test March 2026.
- **Features (56):** same calendar/cyclical/holidays/ToU + 14 load lags + load rolling stats + same-hour anchors. **Temperature replaced by PV** (PV is the available exogenous signal; treated as known/persistence at forecast time).
- **Models:** identical 4-model ensemble (3× XGB + LightGBM Huber).
- **Result:** **March 2026 1-step NRMSE = 40.41%, RMSE = 1.32 kW, MAE = 0.81 kW.**

### 17.3 Rolling-horizon evaluation (`rolling_horizon_site2.py`)
Causal H ∈ {1, 4, 24, 96} with `RecursiveRollingForecaster` (load lags refilled from history buffer; PV stays as actual exogenous):

| H | All-step NRMSE | Terminal-step NRMSE | Windows |
|---|---:|---:|---:|
| 1 | 40.41% | 40.41% | 2,976 |
| 4 | 53.93% | 64.02% | 744 |
| 24 | 68.64% | 89.99% | 124 |
| 96 | **78.43%** | 57.05% | 31 |

Terminal step at H=96 is *better* than mid-window because `load_lag_96` re-anchors to real data 24h back.

### 17.4 Failed improvement attempts (`improve_h96_site2.py`)
On Site 2, techniques that worked on Site 1 **did not help**:
- Direct stitched (anchors at h={24,48,72,96}): 82.55% (worse)
- Seasonal-4wk anchor: 85.71% (worse)
- Best convex blend: pure recursive wins; blend = 78.43% (no improvement)

Likely cause: Site 2's massive PV (35 kW max) dominates load profile during sun hours; recursive uses today's actual PV at every step, while seasonal averages over 4 weeks of varying weather (signal washed out).

### 17.5 Best H=96 push (`best_h96_site2.py`) → **74.69% NRMSE**
Two ablations stacked:
| Ablation | Train end | YoY features | March H=96 NRMSE | Δ |
|---|---|---|---:|---:|
| Prior baseline | Jan-31 2026 | no | 78.43% | — |
| **A. Extended train** | Feb-14 2026 | no | 74.70% | **−3.7 pp** |
| **B. Extended + YoY** | Feb-14 2026 | yes (lag_35040 ±1d) | **74.69%** | −3.7 pp |

YoY features are present in the model (62 total) but only available for 26.2% of rows. Extended training was the real win. **B is the operational deliverable.**

Output: `site2_outputs/best_h96/forecast_march2026_H96_best.csv` — 31 daily windows × 96 steps, columns `[timestamp, load_actual_kw, load_forecast_kw, residual_kw, h_within_window, window_idx]`.

---

## 18. LSTM / seq2seq GRU forecaster

### 18.1 Architecture (`lstm_forecaster.py`)
- **Encoder:** 2-layer GRU, hidden=128, dropout=0.2 — consumes past L=96 timesteps of `[load_z, temp_z, *11 calendar]` (13 channels).
- **Decoder:** 2-layer GRU initialised from encoder hidden state, consumes next H=96 timesteps of calendar features (11 channels) — **no autoregressive feedback** (open-loop seq2seq → no exposure bias / no compounding).
- **Head:** `Linear(128) → GELU → Dropout → Linear(1)` per step.
- **Loss:** Huber(δ=1.0). Optimizer: Adam(lr=1e-3) + ReduceLROnPlateau. Early stopping (patience 6).
- **Total params:** 323,841. CUDA-trained (~19s, early-stopped at epoch 7).

### 18.2 Causality guarantees (judges-friendly)
- Encoder reads `data[t-L:t]` only (asserted at line ~395).
- Decoder reads calendar at `[t:t+H)` (deterministic from timestamp).
- Future temperature is **NOT** an input (no weather-forecast leakage).
- Future load **never** enters the model (only consumed by the loss during training).

### 18.3 Site 1 results vs XGBoost (2025 test)
| H | LSTM all-step | LSTM terminal | XGB recursive | XGB direct |
|---:|---:|---:|---:|---:|
| 1 | 61.95% | 61.95% | **47.05%** | — |
| 4 | 66.79% | 70.18% | **60.63%** | 64.18% |
| 24 | 73.10% | 80.55% | **71.97%** | 75.82% |
| 96 | **74.63%** | 82.20% | 77.00% | **70.20%** |

Findings:
- LSTM **loses at short horizons** (XGB's `load_lag_1` feature is unbeatable for 15-min ahead).
- LSTM **wins vs XGB-recursive at H=96** (74.6 vs 77.0) — sequence modelling avoids compounding.
- LSTM **loses vs XGB-direct at H=96** (74.6 vs 70.2).
- Training overfits fast (train Huber 0.32 → 0.20 while val plateaus at 0.37). Single-house residential data is small for a 324k-param network.

### 18.4 Site 2 fine-tuning (`finetune_lstm_site2.py`) + point-to-point comparison
- **Warm start** from Site 1 checkpoint; swap temperature channel for PV (z-scored on Site 2 train); same architecture.
- Fine-tune at lr=3e-4, 14 epochs (early-stopped). Best val Huber = 0.40.
- **Point-to-point comparison** vs XGB-best on March 2026 H=96 (2,976 matched timestamps, scored against RAW dataset values to remove cleaning differences):

| Model | RMSE | MAE | NRMSE | Wins-vs-other |
|---|---:|---:|---:|---:|
| **XGB best** (extended+YoY) | **2.446** | 1.742 | **75.11%** | 43.1% |
| **LSTM-FT** | 2.565 | **1.698** | 78.76% | **56.9%** |

Split decision:
- LSTM has **lower MAE** and wins **per-timestamp 57% of the time**.
- XGB has **lower RMSE/NRMSE** — it handles spike events better (RMSE penalises big errors quadratically).
- **LSTM dramatically better at terminal step h=96** (NRMSE 46% vs 53%).

### 18.5 Verdict
For the official NRMSE metric, XGB-best (74.69% on its own actuals, 75.11% on raw) is the operational forecast. LSTM is kept as a comparison artefact and a per-step h=96 specialist.

---

## 19. Battery dispatch controller (Site 1)

### 19.1 LP formulation (`battery_controller.py:solve_window`)
**Variables (per H window, 4H total):**
- `pc[h] ≥ 0` (charge power, kW), bounded by `P_BATT_MAX = 8`
- `pd[h] ≥ 0` (discharge power, kW), bounded by 8
- `gi[h] ≥ 0` (grid import, kW), bounded by `P_GRID_MAX = 6`
- `ge[h] ≥ 0` (grid export, kW), bounded by 6

(LP automatically picks at most one of charge/discharge per step due to round-trip loss; same for import/export.)

**Equality (power balance, per step):**
```
-pc[h] + pd[h] + gi[h] - ge[h] = load[h] - pv[h]
```

**Inequalities (cumulative SoC bounds, per step):**
```
soc[h+1] = soc[0] + Σ_{k≤h} (η·pc[k] - pd[k]/η) · Δt / cap     ∈ [0, 1]
```
where `cap = 16 kWh`, `η = √0.9 ≈ 0.9487`, `Δt = 0.25h`.

**Objective:**
```
min  Σ_h (buy[h]·gi[h] - sell[h]·ge[h]) · Δt
     - terminal_value · cap · soc[H]                # incentive to keep SoC > 0 at window end
```
`terminal_value` was set to 0 in production (the original 0.20 €/kWh caused over-charging from the grid since K << H lets the next LP re-inject future plans).

**Solver:** `scipy.optimize.linprog(method='highs')`. Each LP solves in ~5–15 ms. Total ~30s for H=96 K=4 over full 2025.

### 19.2 Execution loop (`battery_controller.py:execute_window`)
For each scheduled `pc[0], pd[0]`:
1. Realise battery: `p_b = pd[0] - pc[0]`.
2. Compute grid: `p_g = actual_load - actual_pv - p_b`.
3. If `|p_g| > P_GRID_MAX`: clip and adjust battery action (push more charge/discharge within capability).
4. Update SoC using *realised* p_b (charge: `+pc·η·Δt/cap`; discharge: `−pd·Δt/(η·cap)`).
5. Record cost: `gi·buy·Δt − ge·sell·Δt`.

Forecast-vs-actual mismatch becomes grid slack — the standard MPC handling.

### 19.3 Rolling-horizon driver (`run_controller`)
- **H** = LP horizon (lookahead window).
- **K** = control interval (advance K steps, re-solve).
- **forecast_block_size** = the H of the underlying forecast file (e.g. 96 for `forecast_2025_recursive_H96.csv`); the driver slides within a forecast block when K < block size.
- **Tested combos:**
  - H=96, K=96 (re-solve daily, blind-execute) — €1,493
  - **H=96, K=4 (re-solve hourly using same locked-in 96-step forecast block)** — €1,479 ← chosen
  - H=24, K=4 — €1,491
  - H=4, K=4 — €1,594

### 19.4 Full-2025 results (in `controller_outputs/`)

| Strategy | Bill € | Save vs A | % |
|---|---:|---:|---:|
| Baseline A (dataset historical) | **1,211.21** | — | — |
| Baseline B (zero intelligence) | 1,594.30 | −383.08 | −31.6% |
| Controller H=4, K=4 | 1,593.68 | −382.47 | −31.6% |
| Controller H=24, K=4 | 1,491.07 | −279.86 | −23.1% |
| **Controller H=96, K=4** | **1,479.49** | **−268.28** | **−22.1%** |
| Controller H=96, K=96 | 1,493.39 | −282.18 | −23.3% |
| **Oracle (perfect foresight)** | 1,201.17 | +10.04 | +0.8% |

**Critical insight:** the LP is **correct** (Oracle proves it — beats Baseline A by €10/yr). Baseline A is essentially near-optimal — there's only a €10/yr ceiling for any forecast-based controller. The €278 gap from our H=96 controller to Oracle is **purely the cost of forecast errors at NRMSE 78%**.

### 19.5 Extension 1 (+5 bonus): horizon sensitivity
Computed in §19.4 above. Recommended H = 96 (best bill). Compute times: H=4 → 32s, H=24 → 27s, H=96 → 118s. The H=96 cost is dominated by 8,712 LP solves (one per K=4 step over 2025).

### 19.6 Mandatory March Week 3 dispatch plot
- File: `controller_outputs/march_week3_dispatch.png`
- 3 panels: load+PV (top), P_battery+P_grid with limit lines (middle), SoC (bottom).

---

## 20. Apr + Sep 2025 evaluation (per instructor note)

**Instructor note (received 2026-05-10):** *"the optimization is to be run on the same two months that are forecasted (Apr, Sep 2025) as the forecasting is the input for the optimization. Assume that at the beginning of each of the two months SOC = 50%; you need to reconstruct the energy/SOC based on your optimization output."*

### 20.1 Implementation (`battery_controller_apr_sep.py`)
- Each month treated independently with `SoC = 0.5` reset at start.
- Controller: H=96, K=4, terminal_value=0.0.
- Forecast: `forecast_2025_recursive_H96.csv` (30 daily windows per month).
- Baseline A SoC reconstructed from scratch (`baseline_A_reconstructed`):
  - Apply dataset's `battery_p` clipped to ±8 kW.
  - If SoC would leave [0, 1], scale `battery_p` back to the maximum action that keeps SoC in bounds.
  - Recompute `p_grid = load - pv - battery_realised`, clipped to ±6 kW.
  - Bill from the reconstructed grid trace.

### 20.2 Two-month totals

| Strategy | April € | September € | **Total €** | Δ vs A |
|---|---:|---:|---:|---:|
| **Baseline A** (reconstructed SoC) | −5.39 | 7.86 | **2.47** | — |
| Baseline A (dataset grid_p as-is) | −9.35 | 1.79 | −7.57 | +10.03 |
| Baseline B (no battery) | 26.08 | 42.87 | 68.95 | −66.48 |
| **Controller** (H=96, K=4) | 11.53 | 24.97 | **36.50** | −34.03 |
| **Oracle** (perfect foresight) | −19.40 | 0.00 | **−19.40** | +21.86 |

(Negative bill = net revenue from exports.)

### 20.3 SoC-reconstruction findings (the brief's warning is real)

| Month | SoC violations | SoC range hit | End-of-month SoC | Bill correction (recon − raw) |
|---|---:|---|---:|---:|
| April 2025 | **89 / 2,880** (3.1%) | [0.000, 0.948] | 0.539 | **+€3.97** |
| September 2025 | **122 / 2,880** (4.2%) | [0.000, 0.902] | 0.000 | **+€6.07** |
| **Two-month total** | **211 / 5,760** (3.7%) | — | — | **+€10.03** |

Without SoC reconstruction, Baseline A's bill would be **€10.03 lower** (artificially showing more savings). After reconstruction the comparison is physically honest.

### 20.4 Headroom analysis
- No-battery (B) cost: €68.95
- Oracle (perfect foresight + battery) cost: −€19.40
- **Total physical headroom of the battery + LP:** €88.35 over 2 months
- Baseline A captures €66.48 (75%) — the on-site controller is excellent.
- Our forecast-based controller captures €32.45 (37%).
- We **lose €34.03 to forecast quality**; the €56 oracle gap = pure forecast cost.

### 20.5 Why we lose to Baseline A
1. Apr + Sep are PV-heavy, low-load shoulder months — total bill is only €2.47 (basically break-even). Tiny denominator → big-looking percentages.
2. Forecast NRMSE at H=96 ≈ 78% — too noisy for the LP to make confident arbitrage decisions.
3. Re-solving hourly (K=4) using the locked-in 24h-old forecast doesn't generate fresh information; it only re-plans against current SoC.

### 20.6 Recommended next steps to close the €34 gap
1. **Stride-1 forecasts** — run `RecursiveRollingForecaster` with `start_indices = arange(test_start, test_end, 1)` so the LP at every step has a fresh 96-step forecast. ~20 min compute.
2. **Robust LP** — solve against a forecast envelope (P10/P50/P90) instead of the point forecast, with a SoC safety margin.
3. **Hybrid override** — only override Baseline A's plan when LP is highly confident (long F3 nights with high next-morning PV); mimic A otherwise.
4. **Lower H?** — diminishing returns analysis (§12.7) suggests H≈24 captures most controller-relevant lookahead. Worth re-evaluating with stride-1 forecasts.

### 20.7 Key files (in `controller_outputs/apr_sep/`)
| File | Content |
|---|---|
| `dispatch_april_2025.csv` | Per-timestep: load, PV, P_battery (controller + Baseline A reconstructed), P_grid, SoC, prices, costs |
| `dispatch_september_2025.csv` | Same for September |
| `dispatch_april_2025_zoom.png` | Week-3 zoom (Apr 15–21) — 3 panels (load+PV, batteries, SoC) |
| `dispatch_september_2025_zoom.png` | Week-3 zoom (Sep 15–21) |
| `bills_per_month.png` | Bar chart: A / B / Controller / Oracle per month |
| `summary.txt`, `summary.json` | All numbers + per-month breakdown + feasibility violations |

---

## End of handover

**Forecasters complete (Site 1 + Site 2 + LSTM). Controller built and evaluated. Baseline A SoC reconstruction done per instructor note. Day 2 metrics file and final presentation are the remaining deliverables.**

If anything in this document is unclear, re-read:
- `D:\solship_v2\Solship_Participant_Brief_v4.pdf` for hackathon rules.
- `D:\solship_v2\FORECASTER_README.md` for an alternative narrative of the forecaster.
- `D:\solship_v2\FORECASTER_BUILD_PROOF_PLAN.md` (especially §5.3) for the original strategic thinking on recursive vs direct vs hybrid forecasting.
- §17–§20 above for the Site 2 / LSTM / controller / Apr+Sep work.

Good luck.
