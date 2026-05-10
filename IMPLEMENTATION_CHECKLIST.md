# Implementation Checklist: Load Forecaster
## Quick Reference from Data Analysis

**Generated:** May 9, 2026  
**Status:** Ready to Code

---

## ✅ DATA PREP CHECKLIST

### Data Cleaning
- [ ] **CRITICAL**: Remove 4 duplicate timestamps
  ```python
  df = df.drop_duplicates(subset=['timestamp'], keep='first')
  ```
- [ ] **CRITICAL**: Fill 8 missing selling prices
  ```python
  df['Selling_price_eur_kwh'].fillna(method='ffill', inplace=True)
  ```
- [ ] **OPTIONAL**: Interpolate 16 zero-load events
  ```python
  df.loc[df['load_p'] == 0, 'load_p'] = np.nan
  df['load_p'].interpolate(method='linear', inplace=True)
  ```
- [ ] Sort by timestamp
  ```python
  df.sort_values('timestamp', inplace=True)
  ```

### Train/Val/Test Split
- [ ] **TRAIN**: 2024-01-01 to 2024-09-30 (35,136 records, 50.1%)
- [ ] **VAL**: 2024-10-01 to 2024-12-31 (8,800 records after cleaning)
- [ ] **TEST**: 2025-01-01 to 2025-12-31 (34,941 records, 49.9%)
- [ ] Verify NO temporal leakage

---

## 🎯 FEATURE ENGINEERING CHECKLIST

### Tier 1: Essential (MUST HAVE)
These features account for ~75% of predictability.

- [ ] **hour_of_day** [0-23]
  - Peak at hour 12 (2.7 kW) → Easy win
  - Low at hour 6 (0.85 kW) → Clear signal
  
- [ ] **month** [1-12]
  - January (2.3 kW) vs September (0.9 kW) → 150% variation!
  - Strongest feature for seasonality
  
- [ ] **day_of_week** [0-6]
  - Monday=1.517 kW, Saturday=1.419 kW → 8% difference
  - Include `is_weekend` binary flag
  
- [ ] **Cyclical encodings**
  ```python
  hour_sin = np.sin(df['hour'] * 2 * np.pi / 24)
  hour_cos = np.cos(df['hour'] * 2 * np.pi / 24)
  dow_sin = np.sin(df['day_of_week'] * 2 * np.pi / 7)
  dow_cos = np.cos(df['day_of_week'] * 2 * np.pi / 7)
  month_sin = np.sin(df['month'] * 2 * np.pi / 12)
  month_cos = np.cos(df['month'] * 2 * np.pi / 12)
  ```

### Tier 2: Autoregressive (RECOMMENDED)
These capture momentum and occupancy memory.

- [ ] **load_lag_1** = load[t-1] (15 min ago)
- [ ] **load_lag_4** = load[t-4] (1 hour ago)
- [ ] **load_lag_24** = load[t-24] (6 hours ago)
- [ ] **load_lag_96** = load[t-96] (1 day ago) ← CRITICAL
- [ ] **load_lag_384** = load[t-384] (1 week ago)

- [ ] **Rolling statistics**
  ```python
  df['load_mean_24h'] = df['load_p'].rolling(96, min_periods=1).mean()
  df['load_std_24h'] = df['load_p'].rolling(96, min_periods=1).std()
  df['load_max_24h'] = df['load_p'].rolling(96, min_periods=1).max()
  ```

### Tier 3: External (OPTIONAL but IMPACTFUL)
Temperature features capture non-linear effects.

- [ ] **temperature** (raw value)
- [ ] **heating_degree_days** = max(0, 18 - temp)
  - Strongest in winter months (captures heating)
  
- [ ] **cooling_degree_days** = max(0, temp - 20)
  - Moderate effect (July spikes)
  
- [ ] **temp_squared** = temp^2
  - Captures U-shaped relationship

**Expected combined impact of Tier 1+2+3:**
- Baseline (hour only): NRMSE ~30%
- + Month, dow: NRMSE ~18%
- + Lags: NRMSE ~14%
- + Temperature features: NRMSE ~12%

---

## 🤖 MODEL CONFIGURATION CHECKLIST

### Primary Model: XGBoost

```python
xgb_params = {
    'objective': 'reg:squarederror',
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'n_estimators': 500,
    'early_stopping_rounds': 50,
    'eval_metric': 'mae',
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': 0
}
```

- [ ] Set max_depth = 6 (bimodal distribution 0.34-2.36 kW)
- [ ] Set learning_rate = 0.05 (slower is more stable)
- [ ] Enable early stopping (watch validation MAE)
- [ ] Set eval_metric = 'mae' (robust to spikes)

### Secondary Model: Prophet Baseline
```python
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=True,
    changepoint_prior_scale=0.05,
    interval_width=0.95
)
```

- [ ] Enable yearly seasonality (winter peak detected)
- [ ] Enable weekly seasonality (8% weekday effect)
- [ ] Enable daily seasonality (strong hourly cycle)

### Ensemble Strategy
```python
# Weights based on expected performance
pred_ensemble = 0.6 * pred_xgb1 + 0.3 * pred_xgb2 + 0.1 * pred_prophet
```

- [ ] Train XGBoost depth=6 (primary)
- [ ] Train XGBoost depth=4 (variance reduction)
- [ ] Train Prophet (trend/seasonality baseline)
- [ ] Ensemble with weights: 60/30/10

---

## 📊 VALIDATION CHECKLIST

### Validation Targets (on 2024 holdout Oct-Dec)
- [ ] **MAE < 0.4 kW** (average error)
- [ ] **RMSE < 0.55 kW** (penalizes spikes)
- [ ] **NRMSE < 20%** (normalized by mean 1.48 kW)

### Validation Breakdowns (diagnose where model struggles)
- [ ] Per-hour RMSE:
  ```python
  hourly_rmse = val_df.groupby('hour').apply(
      lambda x: np.sqrt(np.mean((x['actual'] - x['pred'])**2))
  )
  ```
  - Expect: Hours 11-13 RMSE < 0.3 kW (easy)
  - Expect: Hours 16-17 RMSE > 0.5 kW (hard)

- [ ] Per-month RMSE:
  ```python
  monthly_rmse = val_df.groupby('month').apply(
      lambda x: np.sqrt(np.mean((x['actual'] - x['pred'])**2))
  )
  ```
  - Expect: All months similar (no systematic bias)

- [ ] Residual histogram:
  - Should be roughly normal (except tails)
  - Mean near zero
  - Std ~0.6 kW

### Data Quality Checks
- [ ] No NaN in predictions
- [ ] Predictions in realistic range [0, 10] kW
- [ ] No NaN in features
- [ ] Train and val have same feature statistics (within 5%)

---

## 🎯 DECISION GATES

### Gate 1: Validation NRMSE
```
✓ NRMSE < 15%   → Excellent, proceed to test
⚠ NRMSE < 20%   → Good, proceed with caution
✗ NRMSE > 20%   → STOP, debug and retrain
```

**If failing this gate, check:**
1. Are lags computed correctly? (No forward leakage?)
2. Are categorical features one-hot encoded?
3. Is scaler fitted only on train set?
4. Are features normalized/standardized?

### Gate 2: Test NRMSE (on 2025)
```
✓ NRMSE < 15%   → Target achieved!
⚠ NRMSE < 18%   → Good enough
✗ NRMSE > 20%   → May underperform battery controller
```

### Gate 3: Day 2 Generalization
```
✓ NRMSE < 20%   → Model generalizes to other sites
⚠ NRMSE < 25%   → Borderline
✗ NRMSE > 25%   → Likely overfitted to Site 1
```

---

## 🔍 DEBUGGING CHECKLIST (If Not Meeting Targets)

### Symptom: Underfitting (train & val RMSE both high)
- [ ] Add more features (temperature, squared terms)
- [ ] Increase model complexity (max_depth 6→8)
- [ ] Use different algorithm (try LightGBM)
- [ ] Check features are scaled correctly

### Symptom: Overfitting (train RMSE low, val RMSE high)
- [ ] Reduce max_depth (6→4)
- [ ] Increase subsample (0.8→0.5)
- [ ] Early stopping (check patience)
- [ ] Check for data leakage (are lags in training set?)

### Symptom: Systematic bias (predictions always too high/low)
- [ ] Check for seasonal trend (is Jan inflated?)
- [ ] Verify scaler is fitted on train only
- [ ] Check for missing hour/month in training data
- [ ] Visualize residuals by month

### Symptom: Afternoon volatility (hours 16-17 fail)
- [ ] Add hour-specific features (one-hot for difficult hours)
- [ ] Try quantile loss (focus on median, not mean)
- [ ] Ensemble separate models per hour
- [ ] Increase regularization for afternoon predictions

---

## 📈 TESTING CHECKLIST

### 2025 Test Set
- [ ] Apply trained models to full 2025 (34,941 records)
- [ ] Compute RMSE, MAE, NRMSE on 2025
- [ ] Save predictions to CSV with columns:
  - timestamp
  - load_actual_kw
  - load_forecast_kw
  - residual_kw

### Oracle Test (with actual loads)
- [ ] Re-run battery controller with perfect load knowledge
- [ ] Compare: oracle_savings vs forecast_savings
- [ ] Calculate gap in € and %
- [ ] Expected gap < 5% indicates good forecast

### Day 2 Surprise Dataset (released at Day 2 13:00)
- [ ] Apply trained models WITHOUT retraining
- [ ] Use SAME scaler (fitted on Site 1, 2024)
- [ ] Compute RMSE, MAE, NRMSE on Day 2
- [ ] Document any surprises

---

## 📊 REQUIRED OUTPUTS

Save these files before presentation:

- [ ] `forecast_2025.csv`
  - Columns: timestamp, load_actual_kw, load_forecast_kw, residual_kw
  - 35,040 rows

- [ ] `forecast_metrics_2025.txt`
  - RMSE = X.XX kW
  - MAE = X.XX kW
  - NRMSE = X.XX %

- [ ] `feature_importance.png`
  - Bar chart of top 15 features

- [ ] `validation_report.txt`
  - Train RMSE, MAE, NRMSE
  - Val RMSE, MAE, NRMSE
  - Per-hour breakdown
  - Per-month breakdown

- [ ] `march_week3_dispatch_plot.png`
  - Plot load_actual vs load_forecast for Week 3 March 2025
  - Include residuals below
  - Must show physical correctness

- [ ] `model_config.json`
  - Hyperparameters used
  - Feature list
  - Training time
  - Ensemble weights

---

## ⏱️ TIME ALLOCATION

| Phase | Time | Deliverables |
|-------|------|--------------|
| Data Prep | 2 hrs | Clean CSV, train/val/test split |
| Features | 1.5 hrs | All 23 features computed |
| Training | 2 hrs | XGBoost + Prophet trained |
| Validation | 1 hr | RMSE < 20% confirmed |
| Testing | 1 hr | 2025 metrics computed |
| Visualization | 1 hr | Plots and reports |
| **TOTAL** | **8.5 hrs** | **Ready for integration** |

---

## 🎨 Expected Performance

### Conservative Estimate
- **RMSE:** 0.6 kW
- **MAE:** 0.4 kW
- **NRMSE:** 18%
- *Implementation time: 8 hours*

### Moderate Estimate
- **RMSE:** 0.5 kW
- **MAE:** 0.3 kW
- **NRMSE:** 15%
- *Implementation time: 10 hours*

### Optimistic Estimate
- **RMSE:** 0.42 kW
- **MAE:** 0.28 kW
- **NRMSE:** 12%
- *Implementation time: 12 hours (with tuning)*

---

## 🚀 START HERE

1. **Data Prep**: Run data cleaning script
2. **Feature Eng**: Create all Tier 1 + Tier 2 features
3. **Model Train**: Train XGBoost on 2024 train set
4. **Validate**: Check NRMSE < 20% on 2024 holdout
5. **Test**: Forecast 2025
6. **Visualize**: Generate required plots
7. **Report**: Document findings

**Estimated total time: 8-12 hours**  
**Ready to begin? ✅**
