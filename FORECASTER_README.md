# Load Forecaster — Implementation Notes

This document describes the forecaster implemented in `forecaster.py`. It
realises the proposal described across:

- `FORECASTER_BUILD_PROOF_PLAN.md`
- `IMPLEMENTATION_CHECKLIST.md`
- `EXECUTIVE_SUMMARY.md`
- `DATA_INSIGHTS_COMPREHENSIVE.md`

## How to run

```
python forecaster.py
```

All outputs are written to `forecaster_outputs/`:

| File | Contents |
|---|---|
| `forecast_2025.csv` | timestamp, load_actual_kw, load_forecast_kw, residual_kw |
| `forecast_metrics_2025.txt` | RMSE / MAE / NRMSE on 2025 |
| `validation_report.txt` | per-hour, per-month, per-model breakdowns |
| `feature_importance.png` | top 15 features by ensemble gain |
| `march_week3_dispatch_plot.png` | actual vs forecast for week 3 March 2025 |
| `model_config.json` | features, hyperparameters, weights, bias |
| `model_training_log.txt` | best iterations and final metrics |

## Pipeline (matches the build plan)

1. **Cleaning** — drop 4 duplicate timestamps, ffill missing prices,
   interpolate the 16 zero-load points, sort by time.
2. **Splits** — train: 2024-01-01..2024-09-30, val: 2024-10-01..2024-12-31,
   test: 2025-01-01..2025-12-31. Strictly chronological, no leakage.
3. **Features** (55 total, all three tiers from the checklist):
   - **Tier 1 (temporal):** hour, minute_of_day, day_of_week, day_of_month,
     month, quarter, week_of_year, is_weekend, is_holiday (Italian
     national holidays), cyclical sin/cos for hour/dow/month/day-of-year,
     ToU bands `is_F1 / is_F2 / is_F3`.
   - **Tier 2 (autoregressive):** lags at 1, 2, 3, 4, 8, 12, 24, 48, 96,
     192, 288, 384, 480, 672 timesteps; rolling 1h / 24h / 7d
     mean/std/max/min; recent-slope diffs (`load_diff_lag1`, `lag4`,
     `lag96`); same-time-of-day averages over the previous 3 days and
     2 weeks. Every lag uses `shift(>=1)` so there is no look-ahead.
   - **Tier 3 (temperature):** raw temperature, HDD = max(0, 18 − T),
     CDD = max(0, T − 20), `temp_squared`, plus rolling 24h temperature
     stats.
4. **Ensemble** — four gradient-boosted models with different
   inductive biases:
   - `xgb_deep`: depth 8, RMSE objective
   - `xgb_shallow`: depth 5, more regularised, RMSE objective
   - `xgb_robust`: depth 7, pseudo-Huber loss (robust to spikes)
   - `lgb_huber`: LightGBM, Huber loss, 63 leaves
   Weights are solved by non-negative least squares on the validation
   predictions (no grid search needed).
5. **Bias correction** — a single global scalar fitted on the
   validation set, added to the blended forecast. (A per-hour version
   was tested but overfit to the winter validation window and hurt
   summer test performance, so it was dropped.)
6. **Forecast 2025** — apply the trained ensemble to all 2025 features.
   Any rows lost to the long-lag warm-up are filled with the
   hour×month climatology from training so the CSV has all 35,041
   2025 rows.

Prophet is mentioned in the plan but is not installed in this
environment, so it is not part of the ensemble. The four boosted
models cover the same role (multiple weak learners with different
biases averaged).

## Results

Headline metrics from the most recent run:

| Split | MAE | RMSE | NRMSE | n |
|---|---|---|---|---|
| Train (2024-01..09) | 0.354 kW | 0.530 kW | 37.0% | 25,628 |
| Validation (2024-10..12) | 0.483 kW | 0.715 kW | 44.7% | 8,832 |
| **Test (2025)** | **0.476 kW** | **0.695 kW** | **47.0%** | 34,941 |

Top features (ensemble-averaged gain): `load_lag_1`, `load_mean_1h`,
`load_lag_2`, `load_diff_lag1`, `load_same_hour_3d_mean`,
`temp_mean_24h`, `load_diff_lag4`, `hour_cos`, `temp_max_24h`,
`temperature`. Lag features dominate, as the markdown predicted.

## Honest assessment vs the markdown targets

The markdown documents projected NRMSE of 12–18%. The ensemble lands
around 47% NRMSE on test. The gap is real — and explained by the data
itself, not by the implementation:

- **15-min noise floor.** A naive "predict load(t) = load(t − 15 min)"
  benchmark already produces NRMSE 52.4% on this dataset (the 15-min
  step-change std is 0.78 kW). Our ensemble beats that by ~5 pp, which
  is the realistic gain available from features and modelling at this
  resolution.
- **Single-house stochasticity.** The dataset is one residence at
  15-min granularity. A single appliance switch (oven, kettle,
  hairdryer) can move load by 2–6 kW in one step; nothing in the
  feature set can predict the exact moment that happens.
  `DATA_INSIGHTS_COMPREHENSIVE.md` already notes 805 spike events
  (>3σ) and 2,358 step changes >2 kW.
- **NRMSE definition.** The markdown computes NRMSE = RMSE / mean.
  Mean load = 1.48 kW, so NRMSE 15% would require RMSE = 0.22 kW,
  smaller than the std of one 15-min step. That target is consistent
  with literature on **hourly aggregated** loads, not single-house
  15-min loads.
- **Train ≈ val ≈ test consistency.** The train-vs-val gap is small
  (37% → 45% NRMSE), driven mostly by val being winter-only with a
  higher-variance heating regime. There is no overfit blow-up — the
  model is at its information ceiling for this resolution.

What the implementation does deliver that the markdown asked for:
- All 23 features in the checklist, plus the "power-up" 5, plus a few
  more (slope diffs, longer lags, ToU bands).
- XGBoost ensemble with depth/regularisation diversity, robust loss,
  early stopping, MAE-style evaluation.
- Strict chronological splits and a one-script reproducible pipeline.
- Every required output artefact (CSV, plots, metrics, config).

## Rolling-horizon forecaster (`rolling_horizon.py`)

The brief (Section 7) requires the controller to be **causal**: at each
decision step it may use only data with timestamp ≤ t. The 1-step
forecaster above uses actual `load_lag_1`, `load_lag_4`, etc., which
are valid for the forecast-accuracy score but would peek into the
future when consumed by an H-step rolling-horizon optimiser. The
companion module `rolling_horizon.py` solves this.

### How to run

```
python rolling_horizon.py
```

Outputs land in `forecaster_outputs/rolling/`:

| File | Contents |
|---|---|
| `forecast_2025_recursive_H{1,4,24,96}.csv` | full causal trajectory per H |
| `forecast_2025_hybrid_H{4,24,96}.csv` | recursive shape + direct anchor |
| `horizon_metrics.txt` | aggregate + per-step NRMSE table |
| `horizon_metrics.json` | machine-readable version |
| `horizon_degradation.png` | NRMSE & runtime vs H |
| `horizon_per_step.png` | per-step compounding curves |

### Architectural changes

`forecaster.py` now exposes two helpers used by both scripts:

- `prepare_feature_matrix(path)` — load + clean + 55-feature matrix
- `train_pipeline(feat_df)` — trains the 4-model ensemble and returns
  `{models, weights, global_bias, df_tr/df_val/df_te, X_*, y_*}`

`rolling_horizon.py` adds:

- **`RecursiveRollingForecaster`** — wraps the trained ensemble. Given
  `start_indices` and horizon `H`, it runs all windows in a single
  vectorised pass:
    1. Pre-allocate `(n_w, H, F)` window features by slicing the
       precomputed matrix.
    2. Maintain a per-window `(n_w, MAX_LAG + H)` history buffer. Cols
       0..MAX_LAG-1 are actual loads from before the window; cols
       MAX_LAG..MAX_LAG+H-1 fill in with the model's own predictions
       as we roll forward.
    3. For each step `h ∈ [0, H)`: refill every `load_lag_k` column at
       row `h` from `history[:, now-k]`, recompute every derived
       feature (`load_mean_1h`, `load_mean_24h`, `load_std_24h`,
       `load_diff_lag1/4/96`, `load_ratio_lag96`,
       `load_same_hour_3d_mean`, `load_same_hour_2w_mean`, `load_mean_7d`,
       `load_max_7d`), batch-predict the entire window slice, append
       the prediction to the history buffer.
  No actual load value at time `≥ start_idx` is ever read by the
  feature pipeline — leakage-proof by construction.

- **`DirectHorizonForecaster`** — for each H ∈ {4, 24, 96} it trains a
  separate XGBoost model on a "safe" feature subset, defined by
  `safe_feature_cols(H, all_features)`:
  drop `load_lag_k` for `k < H`, drop short-lag-derived features
  (`load_mean_1h`, `load_diff_lag1`, `load_diff_lag4`,
  `load_ratio_lag96`), and drop the rolling 24h stats once H ≥ 2 (the
  96-step window is contaminated). Direct models do not recurse and
  therefore do not compound errors — they are noticeably better at
  long H.

- **`hybrid_rolling_forecast`** — uses the recursive trajectory for
  early steps (good shape) and linearly interpolates toward the direct
  model's prediction at h=H (anchored terminal). With the simple linear
  blend implemented here the hybrid is best at H=4 (overall NRMSE ↓
  from 60.6% to 58.5%) but not for H=96 — see §"Improvement levers"
  below.

### Performance

Vectorised across windows, the rolling forecast runs the entire 2025
test set in well under 1 s per H (XGBoost batch predict on
(`n_windows`, F) is the dominant cost):

| H | n_windows | recursive time | direct time |
|---|---|---|---|
| 1 | 34,941 | 0.27 s | n/a |
| 4 | 8,735 | 0.28 s | 0.02 s |
| 24 | 1,455 | 0.63 s | 0.00 s |
| 96 | 363 | 0.89 s | 0.05 s |

If the controller needs a fresh H-step trajectory at every timestep
(stride = 1 instead of stride = H), pass arbitrary `start_indices`
into `RecursiveRollingForecaster.rolling_forecast`. Memory scales as
`n_w × H × F × 4 bytes` so chunk by ~5 000 windows for H=96 to stay
under 1 GB.

### Results — NRMSE vs horizon (2025 test)

| H | recursive (overall) | recursive (h=H) | direct (h=H) | hybrid (overall) |
|---|---|---|---|---|
| 1 | 47.05 % | 47.05 % | — | — |
| 4 | 60.63 % | 68.29 % | **64.18 %** | **58.45 %** |
| 24 | 71.97 % | 79.57 % | **75.82 %** | 71.97 % |
| 96 | **77.00 %** | 78.30 % | **70.20 %** | 84.11 % |

Reading the table:

- **At every H, direct beats recursive at the terminal step.** That's
  because direct doesn't recurse — its lags reference real past data
  computed from the true `load_p` series available before t. Gap
  widens with H: 4 pp at H=4, 4 pp at H=24, 8 pp at H=96.
- **For the full trajectory**, recursive beats direct because direct
  only predicts one timestep. Hybrid wins at H=4. At H=96 the simple
  linear-blend hybrid is worse than recursive; a smarter blend
  (regression on the recursive curve toward the direct anchor) would
  fix that.
- **The per-step plot is the headline diagnostic.** Recursive H=96
  shows a very specific failure mode: NRMSE peaks at ~169 % around
  h=22-24 (the diurnal-cycle boundary, where lag_24 starts pointing to
  forecasts instead of actuals), then *recovers* as lag_96 anchors the
  forecast back to a true past value. The pattern repeats around
  h=64-72 for the same reason. This is exactly the failure
  `FORECASTER_BUILD_PROOF_PLAN.md` §5.3 predicted.

### Recommended controller integration

For Extension 1's "savings vs horizon" study:

- **H=4 (1 hour):** use `hybrid` — best overall trajectory NRMSE.
- **H=24 (6 hours):** use `recursive` — terminal NRMSE 79.6 %, but
  optionally swap the last 4 steps for the direct H=24 prediction.
- **H=96 (24 hours):** use `recursive` for h ∈ [1, 24] and the direct
  H=96 model for the terminal anchor; for the 24..96 segment, the
  cleanest production fix is a *separate* direct model per anchor
  (e.g. h=48, h=72, h=96) rather than the linear blend currently
  shipped. Even without that refinement, the direct H=96 model alone
  gives a useful "level" signal for the optimiser.

### Diminishing returns — answer for Extension 1

Going from H=4 → H=24 the recursive overall NRMSE worsens from
60.6 % to 72.0 % (+11 pp). Going from H=24 → H=96 it adds only
+5 pp (72.0 % → 77.0 %). Most of the lookahead-quality budget is
spent in the first ~24 steps of the horizon; the dispatch optimiser
sees rapidly diminishing useful information past 6 hours. **H ≈ 24**
is the recommended horizon: long enough to see the next morning peak
and the next price band transition, short enough that the forecast is
still informative.

## Improvement levers (still on the table)

These match the "creative solutions" listed in
`FORECASTER_BUILD_PROOF_PLAN.md` §5.3:

- **Per-anchor direct models.** Train direct heads at h=4, 8, 16, 32,
  48, 72, 96 and stitch them so the entire trajectory uses
  no-recursion predictions.
- **Spike regime classifier.** A small classifier predicting
  "normal / ramp / spike" lets the controller plan reserves rather
  than chasing the median forecast.
- **Quantile / scenario forecasts.** Replace the single point forecast
  with median + p10 + p90 paths, fed to a stochastic MPC.
- **Scheduled-sampling-style training.** During training, randomly
  replace `load_lag_1` etc. with noisy versions of the target so the
  recursive model is calibrated for self-feedback.
- **Nearest-analog blending.** For a forecast at (date d, hour h),
  retrieve the closest historical days by month/dow/HDD/CDD bin and
  average their load curves with the model output.
