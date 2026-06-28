# Factor Research: Cross-Sectional Equity Factors

Cross-sectional factor research framework on S&P 500 equities.
Tests whether price-based signals have predictive power for next-month returns.

## Structure

```
factor_research/
├── data/
│   └── fetcher.py       # yfinance data pull + local parquet cache
├── factors/
│   ├── base.py          # Abstract Factor class (compute → standardize)
│   ├── momentum.py      # 12-1 month momentum (Jegadeesh & Titman 1993)
│   ├── reversal.py      # Short-term reversal
│   └── volatility.py    # Low-volatility anomaly
├── backtest/
│   └── engine.py        # Quintile sort, IC computation, IC decay
├── analysis/
│   └── report.py        # Summary stats, 3 charts
└── main.py              # Run everything (also works as Jupyter notebook)
```

## Methodology

**Universe:** S&P 500 (current composition — survivorship bias noted as limitation)  
**Frequency:** Monthly rebalancing  
**Backtest period:** 2018–2024 (2015–2017 used for factor lookback only)

**Pipeline (per month t):**
1. Compute raw factor scores using only data available at time t
2. Winsorize cross-sectionally at 1st/99th percentile
3. Z-score cross-sectionally
4. Sort into 5 quintiles by score
5. Measure equal-weighted returns in month t+1
6. Compute Spearman IC between scores and forward returns

**No look-ahead bias:** all factor scores use `shift()` to ensure only
past data is used. Forward returns are strictly the *next* month's realized returns.

## Outputs

| Metric | Description |
|--------|-------------|
| Mean IC | Average monthly Spearman rank correlation between scores and forward returns |
| ICIR | Mean IC / Std IC — measures signal stability |
| Ann. L/S Return | Annualized compounded return of Q5 minus Q1 portfolio |
| L/S Sharpe | Annualized Sharpe of the long-short portfolio |


**Charts:**
- Cumulative quintile returns (Q1 through Q5 + L/S)
- Monthly IC over time with 12M rolling mean
- IC decay by forward lag (1–6 months)

## Setup

```bash
pip install yfinance pandas numpy scipy matplotlib jupyter
```

```python
# Run backtest
from data.fetcher import fetch_prices, compute_monthly_returns
from factors import MomentumFactor
from backtest.engine import run_backtest, compute_ic_decay
from analysis.report import full_report

prices  = fetch_prices()
returns = compute_monthly_returns(prices)

factor  = MomentumFactor(lookback=12, skip=1)
scores  = factor.compute_standardized(prices)

results   = run_backtest(scores, returns)
ic_decay  = compute_ic_decay(scores, returns)

full_report(results, ic_decay, factor.name)
```

## Switching Factors

```python
from factors import MomentumFactor, ReversalFactor, VolatilityFactor

factor = MomentumFactor(lookback=12, skip=1)  # classic momentum
factor = MomentumFactor(lookback=6, skip=1)   # shorter window
factor = ReversalFactor(lookback=1)            # 1-month reversal
factor = VolatilityFactor(lookback=12)         # low-vol anomaly
```

## Adding a New Factor

Create a new file in `factors/`, subclass `Factor`, implement `compute()`:

```python
from .base import Factor
import pandas as pd

class MyFactor(Factor):
    def __init__(self):
        super().__init__(name="MyFactor")

    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        # return a DataFrame of raw scores, same shape as prices
        # use shift() to avoid look-ahead bias
        ...
```

Register it in `factors/__init__.py`. Done.

## General data:

| Metric | Mean IC | ICIR | Ann. L/S Return | L/S Sharpe |                                                                  
|--------|---------|------|-----------------|------------|
| Momentum 12m skip1* | 0.0011 | 0.006 | -1.4% | -0.011 |
| Momentum 6m skip1* | 0.0049 | 0.026 | 2.3% | 0.236 |
| Momentum 3m skip4* | 0.009 | 0.057 | 1.5% | 0.185 |
| Reversal 1m | 0.0132 | 0.078 | 3.1% | 0.297 |
| LowVol 12m | -0.026 | -0.118 |  -13.5% | -0.684 |

## Findings

Initially I ran tests on the following Factors: **Momentum with 12mo Lookback Window and 1mo Skip(Momentum 12m skip1)**, 
**Reversal in 1mo(Reversal 1m)**, **Volatility with 12mo Lookback Window(Low Vol 12m)**. And I found that

 1.**Momentum 12m skip1** Momentum with 12 months lookback window didn't observe a significant impact on stock returns 
 on S&P 500 data over 2018-2024. Although I observed some interesting signals in IC decay which suggests the signal of the factor 
 tends to be more significant around ~5th month.

### Momentum 12m skip1

![Quintile Returns](results/Momentum_12m_skip1/Momentum_12m_skip1_quintile_returns.png)
![IC Series](results/Momentum_12m_skip1/Momentum_12m_skip1_ic_series.png)
![IC Decay](results/Momentum_12m_skip1/Momentum_12m_skip1_ic_decay.png)
 
 In a later time I further ran two tests with different lookback periods to see whether momentum factor would be more 
 significant with previously described time changes, and the result was positive. **Momentum 6m skip1** and **Momentum 
 3m skip4** both observed stronger signal. This could suggest that modern market, as compared to 
 when momentum was introduced in 1993, has developed faster paces, which may attribute to the development of modern 
 information technology that allowed faster spread of information, and also may attribute to modern algorithmic trading.
 But it is also worth noting that, since we used the same data for evaluation, there could be potential limitation on this 
 speculation.



### Momentum 6m skip1

![Quintile Returns](results/Momentum_6m_skip1/Momentum_6m_skip1_quintile_returns.png)
![IC Series](results/Momentum_6m_skip1/Momentum_6m_skip1_ic_series.png)
![IC Decay](results/Momentum_6m_skip1/Momentum_6m_skip1_ic_decay.png)

### Momentum 3m skip4

![Quintile Returns](results/Momentum_3m_skip4/Momentum_3m_skip4_quintile_returns.png)
![IC Series](results/Momentum_3m_skip4/Momentum_3m_skip4_ic_series.png)
![IC Decay](results/Momentum_3m_skip4/Momentum_3m_skip4_ic_decay.png)

 2.**Reversal 1m** Reversal observed a higher but still mild predictive signal. The data in particular shows a relatively strong 
 indication that around 2019-2020 the reversal signal became stronger, which can be caused by bounce-back of market after COVID 
 period. Moreover, the persistence of short-term reversal is consistent with liquidity-driven price pressure rather than 
 fundamental mispricing, and may be amplified by algorithmic trading increasing short-term price impact.

### Reversal 1m

![Quintile Returns](results/Reversal_1m/MReversal_1m_quintile_returns.png)
![IC Series](results/Reversal_1m/Reversal_1m_ic_series.png)
![IC Decay](results/Reversal_1m/Reversal_1m_ic_decay.png)

 3.**Low Vol 12m** Volatility observed strongest signal amongst all three, although in the opposite direction as traditionally 
 potrayed, especially after 2020, the signal indicates that the lower the score(negative, hence higher volatility), the 
 higher the return. The low-volatility anomaly is reversed in the S&P 500 2018–2024 period, consistent with the post-2020 
 speculative environment where high-volatility growth stocks dramatically outperformed, driven by zero interest rate 
 conditions inflating risk assets.

### Low Vol 12m

![Quintile Returns](results/LowVol_12m/LowVol_12m_quintile_returns.png)
![IC Series](results/LowVol_12m/LowVol_12m_ic_series.png)
![IC Decay](results/LowVol_12m/LowVol_12m_ic_decay.png)

To assess whether Magnificent 7 concentration drove results, factors were re-run excluding these tickers. But the 
difference between results was insignificant, which could also be caused by the standardization we did to dataset.



## Limitations

- **Survivorship bias:** used current S&P 500 composition, not historical. Overstates returns slightly.
- **Transaction costs:** not modeled. Monthly turnover in quintile portfolios would reduce net returns.
- **Volatility factor:** estimated from monthly returns (12 observations). Daily returns would give more precise estimates.
- **No industry neutralization:** factor scores are not adjusted for sector exposures.
- **In-sample parameter optimization caveat for momentum 3m skip4:** tests were re-run on same data and conclusion may be undergeneralised.
- **Standardization absorbs Mag7 influence:** removal had minimal effect, consistent with Spearman's invariance to monotone transformation.
