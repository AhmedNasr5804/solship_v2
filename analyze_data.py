import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load the data
df = pd.read_csv('ENERGY_Hackathon_DataSet.csv')

print("=" * 80)
print("DATA LOADING & BASIC INFO")
print("=" * 80)
print(f"Shape: {df.shape} (rows, columns)")
print(f"\nColumn names: {list(df.columns)}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nLast 5 rows:")
print(df.tail())

print("\n" + "=" * 80)
print("MISSING VALUES & DATA INTEGRITY")
print("=" * 80)
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")

# Check for duplicate timestamps
if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    print(f"Duplicate timestamps: {df['timestamp'].duplicated().sum()}")

print("\n" + "=" * 80)
print("DESCRIPTIVE STATISTICS - LOAD (kW)")
print("=" * 80)
print(df['load_p'].describe())
print(f"\nSkewness: {df['load_p'].skew():.4f}")
print(f"Kurtosis: {df['load_p'].kurtosis():.4f}")
print(f"Coefficient of Variation (CV): {(df['load_p'].std() / df['load_p'].mean()):.4f}")
print(f"Min value: {df['load_p'].min():.4f}")
print(f"Max value: {df['load_p'].max():.4f}")
print(f"Range: {df['load_p'].max() - df['load_p'].min():.4f}")

# Percentiles
print(f"\nPercentiles:")
print(f"  5th: {df['load_p'].quantile(0.05):.4f}")
print(f"  25th: {df['load_p'].quantile(0.25):.4f}")
print(f"  50th (median): {df['load_p'].quantile(0.50):.4f}")
print(f"  75th: {df['load_p'].quantile(0.75):.4f}")
print(f"  95th: {df['load_p'].quantile(0.95):.4f}")
print(f"  99th: {df['load_p'].quantile(0.99):.4f}")

# Outlier detection
Q1 = df['load_p'].quantile(0.25)
Q3 = df['load_p'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df['load_p'] < Q1 - 1.5*IQR) | (df['load_p'] > Q3 + 1.5*IQR)]
print(f"\nOutliers (IQR method): {len(outliers)} records ({100*len(outliers)/len(df):.2f}%)")

print("\n" + "=" * 80)
print("DESCRIPTIVE STATISTICS - PV (kW)")
print("=" * 80)
print(df['pv_p'].describe())
print(f"\nMin: {df['pv_p'].min():.4f}, Max: {df['pv_p'].max():.4f}")
print(f"Records with PV > 0: {(df['pv_p'] > 0).sum()}")
print(f"Records with PV = 0: {(df['pv_p'] == 0).sum()}")
print(f"Percentage of zeros: {100*(df['pv_p'] == 0).sum()/len(df):.2f}%")

print("\n" + "=" * 80)
print("PRICE ANALYSIS")
print("=" * 80)
print(f"\nBuy Price Stats:")
print(df['buying_price_eur_kwh'].describe())
print(f"\nSell Price Stats:")
print(df['Selling_price_eur_kwh'].describe())
print(f"\nSpread (Buy - Sell):")
spread = df['buying_price_eur_kwh'] - df['Selling_price_eur_kwh']
print(f"  Mean: {spread.mean():.4f}")
print(f"  Min: {spread.min():.4f}")
print(f"  Max: {spread.max():.4f}")

print("\n" + "=" * 80)
print("BATTERY POWER ANALYSIS")
print("=" * 80)
if 'battery_p' in df.columns:
    print(df['battery_p'].describe())
    print(f"\nCharging events (battery_p < 0): {(df['battery_p'] < 0).sum()}")
    print(f"Discharging events (battery_p > 0): {(df['battery_p'] > 0).sum()}")
    print(f"Idle events (battery_p = 0): {(df['battery_p'] == 0).sum()}")
else:
    print("battery_p column not found")

# Extract year column
df['year'] = df['timestamp'].dt.year

print("\n" + "=" * 80)
print("YEAR SPLIT")
print("=" * 80)
for year in sorted(df['year'].unique()):
    year_df = df[df['year'] == year]
    print(f"{year}: {len(year_df)} records ({100*len(year_df)/len(df):.1f}%) | Load mean: {year_df['load_p'].mean():.3f} kW | Load std: {year_df['load_p'].std():.3f} kW")

EOF
