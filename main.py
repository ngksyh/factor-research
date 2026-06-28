# %% [markdown]
# # Factor Research: S&P 500 Cross-Sectional Equity Factors
#
# **Universe:** S&P 500  
# **Frequency:** Monthly rebalancing  
# **Period:** 2018–2024  
#
# This notebook tests whether simple price-based factors have
# predictive power for next-month cross-sectional returns.
#
# **Factors implemented:**
# - Momentum (12-1 month, Jegadeesh & Titman 1993 specification)
# - Short-term Reversal (1 month)
# - Low Volatility (12-month realized vol)
#
# **Methodology:**
# 1. Compute factor scores cross-sectionally each month
# 2. Winsorize (1st/99th pct) and z-score
# 3. Sort into quintiles, compute equal-weighted forward returns
# 4. Report IC, ICIR, quintile spread, IC decay

# %% [markdown]
# ## 1. Setup

# %%
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import matplotlib.pyplot as plt

from data.fetcher import fetch_prices, compute_monthly_returns
from factors import MomentumFactor, ReversalFactor, VolatilityFactor
from backtest.engine import run_backtest, compute_ic_decay
from analysis.report import full_report

# %matplotlib inline
plt.rcParams["figure.dpi"] = 120

# %% [markdown]
# ## 2. Load Data

# %%
# First run: downloads ~500 stocks from 2015-2024. Takes a few minutes.
# Subsequent runs: loads from local parquet cache instantly.
prices = fetch_prices(start="2015-01-01", end="2024-12-31")
returns = compute_monthly_returns(prices)

print(f"Price data: {prices.shape[0]} months × {prices.shape[1]} stocks")
print(f"Date range: {prices.index[0].date()} to {prices.index[-1].date()}")

# Magnificent 7 tickers
#MAG7 = ["AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "AMZN", "META", "TSLA"]

# Drop them from prices and returns
#prices = prices.drop(columns=[t for t in MAG7 if t in prices.columns])
#returns = returns.drop(columns=[t for t in MAG7 if t in returns.columns])

#print(f"After removing Mag7: {prices.shape[1]} stocks remaining")

# %% [markdown]
# ## 3. Choose Factor
#
# Change this cell to switch factors. Everything else stays the same.

# %%
# --- CHANGE THIS to switch factors ---
#FACTOR = MomentumFactor(lookback=12, skip=1)
#FACTOR = ReversalFactor(lookback=1)
FACTOR = VolatilityFactor(lookback=12)
#FACTOR = MomentumFactor(lookback=6, skip=1)
#FACTOR = MomentumFactor(lookback=3, skip=4)

# Other options:
# FACTOR = MomentumFactor(lookback=6, skip=1)   # shorter lookback
# FACTOR = ReversalFactor(lookback=1)
# FACTOR = VolatilityFactor(lookback=12)
# -------------------------------------

print(f"Running: {FACTOR.name}")

# %% [markdown]
# ## 4. Compute Scores

# %%
# Standardized scores: winsorized + z-scored cross-sectionally
scores = FACTOR.compute_standardized(prices)

# Restrict backtest to 2018 onwards
# (2015-2017 data is used for factor lookback but not evaluated)
BACKTEST_START = "2018-01-01"
scores_bt = scores.loc[BACKTEST_START:]
returns_bt = returns.loc[BACKTEST_START:]

print(f"Backtest window: {scores_bt.index[0].date()} to {scores_bt.index[-1].date()}")
print(f"Months: {len(scores_bt)}")

# %% [markdown]
# ## 5. Run Backtest

# %%
results = run_backtest(scores_bt, returns_bt, n_quantiles=5)

print(f"Backtest complete: {len(results['ic_series'])} valid months")
print(f"Mean IC: {results['ic_series'].mean():.4f}")
print(f"ICIR:    {results['ic_series'].mean() / results['ic_series'].std():.3f}")

# %% [markdown]
# ## 6. IC Decay

# %%
ic_decay = compute_ic_decay(scores_bt, returns_bt, max_lag=6)
print("\nIC by forward lag:")
print(ic_decay.round(4).to_string())

# %% [markdown]
# ## 7. Full Report


#save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/lowvol_12m")

# %%
# Display all charts and print summary table
# To save instead: full_report(results, ic_decay, FACTOR.name, save_dir="./output")
summary = full_report(results, ic_decay, FACTOR.name)

# %% [markdown]
# ## 8. Parameter Sensitivity
#
# How sensitive is the momentum IC to the lookback window?

# %%
print("\n=== Momentum IC by Lookback Window ===")
for lb in [1, 3, 6, 9, 12]:
    f = MomentumFactor(lookback=lb, skip=1)
    s = f.compute_standardized(prices).loc[BACKTEST_START:]
    r = run_backtest(s, returns_bt, n_quantiles=5)
    mean_ic = r["ic_series"].mean()
    icir = mean_ic / r["ic_series"].std()
    print(f"  Lookback={lb:2d}m  |  Mean IC={mean_ic:+.4f}  |  ICIR={icir:+.3f}")
