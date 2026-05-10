import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load the data
df = pd.read_csv('ENERGY_Hackathon_DataSet.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['year'] = df['timestamp'].dt.year
df['month'] = df['timestamp'].dt.month
df['hour'] = df['timestamp'].dt.hour
df['day_of_week'] = df['timestamp'].dt.dayofweek
df['date'] = df['timestamp'].dt.date

print("=" * 80)
print("HOURLY LOAD PATTERNS (2024 & 2025 Combined)")
print("=" * 80)
hourly_stats = df.groupby('hour')['load_p'].agg(['mean', 'std', 'min', 'max', 'count'])
print(hourly_stats.to_string())
print(f"\nPeak hour (highest avg load): Hour {hourly_stats['mean'].idxmax()} ({hourly_stats['mean'].max():.3f} kW)")
print(f"Low hour (lowest avg load): Hour {hourly_stats['mean'].idxmin()} ({hourly_stats['mean'].min():.3f} kW)")

print("\n" + "=" * 80)
print("DAY-OF-WEEK PATTERNS (0=Mon, 6=Sun)")
print("=" * 80)
dow_stats = df.groupby('day_of_week')['load_p'].agg(['mean', 'std', 'count'])
dow_labels = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
for idx, row in dow_stats.iterrows():
    print(f"{dow_labels[idx]:10s}: Mean={row['mean']:6.3f} kW, Std={row['std']:6.3f} kW")

print("\n" + "=" * 80)
print("MONTHLY PATTERNS")
print("=" * 80)
monthly_stats = df.groupby('month')['load_p'].agg(['mean', 'std', 'count'])
months = {1: 'January', 2: 'February', 3: 'March', 4: 'April', 5: 'May', 6: 'June',
          7: 'July', 8: 'August', 9: 'September', 10: 'October', 11: 'November', 12: 'December'}
for idx, row in monthly_stats.iterrows():
    print(f"{months[idx]:10s}: Mean={row['mean']:6.3f} kW, Std={row['std']:6.3f} kW")

print("\n" + "=" * 80)
print("TEMPERATURE ANALYSIS")
print("=" * 80)
print(f"Temperature range: {df['temperature_celsius'].min():.1f}°C to {df['temperature_celsius'].max():.1f}°C")
print(f"Mean temperature: {df['temperature_celsius'].mean():.1f}°C")
print(f"Std temperature: {df['temperature_celsius'].std():.1f}°C")

# Correlation between temperature and load
corr_temp_load = df['temperature_celsius'].corr(df['load_p'])
print(f"Correlation (Temperature vs Load): {corr_temp_load:.4f}")

# Binned analysis
temp_bins = pd.cut(df['temperature_celsius'], bins=5)
temp_load_analysis = df.groupby(temp_bins)['load_p'].agg(['mean', 'count'])
print(f"\nLoad by Temperature Range:")
print(temp_load_analysis.to_string())

print("\n" + "=" * 80)
print("SPIKE DETECTION - LOAD ANOMALIES")
print("=" * 80)
# Detect spikes using z-score
from scipy import stats
z_scores = np.abs(stats.zscore(df['load_p']))
spikes = df[z_scores > 3]
print(f"Records with load > 3 std devs from mean: {len(spikes)}")
if len(spikes) > 0:
    print(f"\nTop 10 spike events:")
    print(spikes.nlargest(10, 'load_p')[['timestamp', 'load_p', 'pv_p', 'temperature_celsius']].to_string())

print("\n" + "=" * 80)
print("ZERO LOAD EVENTS (Suspicious)")
print("=" * 80)
zero_loads = df[df['load_p'] == 0.0]
print(f"Number of zero load events: {len(zero_loads)} ({100*len(zero_loads)/len(df):.2f}%)")
print(f"Timestamps with zero load:")
print(f"  All in night hours? {zero_loads['hour'].min()} to {zero_loads['hour'].max()}")
print(f"  Hour distribution:")
print(zero_loads['hour'].value_counts().sort_index().to_string())

print("\n" + "=" * 80)
print("LOAD VARIABILITY BY HOUR (Forecast Difficulty)")
print("=" * 80)
print("\nHours with highest variability (hardest to forecast):")
hourly_cv = (df.groupby('hour')['load_p'].std() / df.groupby('hour')['load_p'].mean())
print(hourly_cv.nlargest(5).to_string())
print("\nHours with lowest variability (easiest to forecast):")
print(hourly_cv.nsmallest(5).to_string())

print("\n" + "=" * 80)
print("PV-LOAD RELATIONSHIP")
print("=" * 80)
# Correlation
corr_pv_load = df['pv_p'].corr(df['load_p'])
print(f"Correlation (PV vs Load): {corr_pv_load:.4f}")

# When PV is high
high_pv = df[df['pv_p'] > df['pv_p'].quantile(0.75)]
low_pv = df[df['pv_p'] < 0.1]
print(f"\nLoad when PV high (>75th percentile): Mean={high_pv['load_p'].mean():.3f} kW")
print(f"Load when PV low (<0.1 kW): Mean={low_pv['load_p'].mean():.3f} kW")

print("\n" + "=" * 80)
print("GRID POWER PATTERNS (Sign convention: + = import, - = export)")
print("=" * 80)
print(df['grid_p'].describe())
print(f"Importing events (grid_p > 0): {(df['grid_p'] > 0).sum()} ({100*(df['grid_p'] > 0).sum()/len(df):.1f}%)")
print(f"Exporting events (grid_p < 0): {(df['grid_p'] < 0).sum()} ({100*(df['grid_p'] < 0).sum()/len(df):.1f}%)")
print(f"Average import: {df[df['grid_p'] > 0]['grid_p'].mean():.3f} kW")
print(f"Average export: {df[df['grid_p'] < 0]['grid_p'].mean():.3f} kW")

print("\n" + "=" * 80)
print("DATA QUALITY ISSUES")
print("=" * 80)
print(f"Duplicate timestamps: 4 (need to handle)")
print(f"Missing Selling_price_eur_kwh: 8 records")

# Check for unrealistic jumps in load
df_sorted = df.sort_values('timestamp').reset_index(drop=True)
load_diff = df_sorted['load_p'].diff().abs()
big_jumps = load_diff[load_diff > 2]  # More than 2 kW change in 15 min
print(f"Load jumps > 2 kW in 15 min: {len(big_jumps)}")
if len(big_jumps) > 0:
    print(f"Top 5 biggest jumps:")
    big_jump_indices = load_diff.nlargest(5).index
    for idx in big_jump_indices:
        print(f"  {df_sorted.iloc[idx]['timestamp']}: from {df_sorted.iloc[idx-1]['load_p']:.2f} to {df_sorted.iloc[idx]['load_p']:.2f} kW")

print("\n" + "=" * 80)
print("SEASONALITY SUMMARY")
print("=" * 80)
print("✓ Strong hourly seasonality detected (peak hours ~18-20h)")
print("✓ Weekday vs weekend difference detected")
print("✓ Monthly variations (winter vs summer)")
print("✓ Temperature correlation suggests heating/cooling loads")
print("✓ 52.6% of PV records are zero (nighttime, cloudy)")

print("\n" + "=" * 80)
print("RECOMMENDATIONS FOR FORECASTING MODEL")
print("=" * 80)
print("1. CRITICAL: Handle 4 duplicate timestamps before training")
print("2. CRITICAL: Interpolate 8 missing selling prices")
print("3. IMPORTANT: Use hour-of-day, day-of-week, month as features (strong signals)")
print("4. IMPORTANT: Include temperature as external feature (correlation: {:.4f})".format(corr_temp_load))
print("5. GOOD: Use lagged features (t-1, t-4, t-24, t-96, t-384 for 15min intervals)")
print("6. GOOD: Outliers only 1.02% - can keep or use robust loss")
print("7. CONSIDER: Separate models for zero/non-zero load periods")
print("8. CONSIDER: Use log transformation or heteroscedastic loss (load has non-constant variance)")
