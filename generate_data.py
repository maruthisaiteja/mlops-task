"""
generate_data.py
Generates a realistic OHLCV data.csv with 10,000 rows.
Seeded for reproducibility (seed=42).
Run once: python generate_data.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 10000
dates = pd.date_range(start="2020-01-01", periods=N, freq="1min")

# Simulate a realistic price series using geometric Brownian motion
price = 100.0
prices = [price]
for _ in range(N - 1):
    ret = np.random.normal(loc=0.0001, scale=0.002)
    price = price * (1 + ret)
    prices.append(round(price, 4))

prices = np.array(prices)

# Generate OHLCV from close prices
open_prices  = np.roll(prices, 1)
open_prices[0] = prices[0]
high_prices  = prices * (1 + np.abs(np.random.normal(0, 0.001, N)))
low_prices   = prices * (1 - np.abs(np.random.normal(0, 0.001, N)))
volume       = np.random.randint(100, 10000, N)

df = pd.DataFrame({
    "timestamp": dates,
    "open":      np.round(open_prices, 4),
    "high":      np.round(high_prices, 4),
    "low":       np.round(low_prices, 4),
    "close":     np.round(prices, 4),
    "volume":    volume,
})

df.to_csv("data.csv", index=False)
print(f"data.csv written: {len(df)} rows")
