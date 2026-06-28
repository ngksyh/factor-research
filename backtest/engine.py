"""
backtest/engine.py

The backtest engine takes factor scores and prices, and produces
portfolio returns for each quintile at each month.

This is the core of the pipeline. The logic is:

For each month t:
    1. Take the cross-sectional factor scores at t
    2. Assign each stock to a quintile (1=lowest, 5=highest score)
    3. The quintile portfolio return = equal-weighted average of
       next month's (t+1) returns for stocks in that quintile

The engine itself is factor-agnostic — it only sees scores and returns.
Swapping the factor is done outside this module.
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr


def run_backtest(
    scores: pd.DataFrame,
    returns: pd.DataFrame,
    n_quantiles: int = 5,
    min_stocks: int = 50,
) -> dict:
    """
    Run the quintile backtest.

    Parameters
    ----------
    scores : pd.DataFrame
        Standardized factor scores, shape (months, stocks).
        scores.loc[t] is the signal computed at start of month t.
    returns : pd.DataFrame
        Monthly returns, shape (months, stocks).
        returns.loc[t] is the return realized *during* month t.
    n_quantiles : int
        Number of quantile buckets. Default 5 (quintiles).
    min_stocks : int
        Minimum number of stocks with valid scores to run the sort.
        Months with fewer valid stocks are skipped.

    Returns
    -------
    dict with keys:
        'quantile_returns' : pd.DataFrame, shape (months, n_quantiles)
            Equal-weighted return of each quantile each month.
        'long_short_returns' : pd.Series
            Return of Q5 minus Q1 each month.
        'ic_series' : pd.Series
            Spearman IC at each month.
        'quantile_labels' : list of str
            e.g. ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']
    """
    quantile_labels = [f"Q{i+1}" for i in range(n_quantiles)]
    quantile_returns = []
    ic_values = []
    dates = []

    # Align scores and returns on the same index
    common_index = scores.index.intersection(returns.index)
    scores = scores.loc[common_index]
    returns = returns.loc[common_index]

    for i, t in enumerate(scores.index):
        score_t = scores.loc[t].dropna()

        if len(score_t) < min_stocks:
            continue

        # Forward returns: what happened in month t+1
        # We need the *next* row in the returns DataFrame
        if i + 1 >= len(returns):
            continue

        next_month = returns.index[i + 1]
        fwd_returns_t = returns.loc[next_month]

        # Only keep stocks that have both a score and a forward return
        valid = score_t.index.intersection(fwd_returns_t.dropna().index)
        if len(valid) < min_stocks:
            continue

        s = score_t.loc[valid]
        r = fwd_returns_t.loc[valid]

        # --- Quintile sort ---
        # pd.qcut assigns quantile labels based on rank
        try:
            quantile_assignments = pd.qcut(
                s, q=n_quantiles, labels=quantile_labels, duplicates="drop"
            )
        except ValueError:
            # Can happen if scores have too many ties
            continue

        # Equal-weighted return of each quantile
        q_returns = r.groupby(quantile_assignments).mean()

        # Ensure all quantiles present (fill missing with NaN)
        q_returns = q_returns.reindex(quantile_labels)

        quantile_returns.append(q_returns)

        # --- IC: Spearman rank correlation ---
        ic, _ = spearmanr(s.values, r.values)
        ic_values.append(ic)
        dates.append(t)

    quantile_returns_df = pd.DataFrame(quantile_returns, index=dates)
    long_short = quantile_returns_df[f"Q{n_quantiles}"] - quantile_returns_df["Q1"]
    ic_series = pd.Series(ic_values, index=dates, name="IC")

    return {
        "quantile_returns": quantile_returns_df,
        "long_short_returns": long_short,
        "ic_series": ic_series,
        "quantile_labels": quantile_labels,
    }


def compute_ic_decay(
    scores: pd.DataFrame,
    returns: pd.DataFrame,
    max_lag: int = 6,
    min_stocks: int = 50,
) -> pd.Series:
    """
    Compute mean IC at each forward lag from 1 to max_lag months.

    At lag l: IC(t, l) = Spearman corr(scores_t, returns_{t+l})

    This tells you how quickly the factor signal decays.
    A momentum factor typically shows slow decay (signal persists 3-6 months).
    A reversal factor typically decays within 1-2 months.

    Returns
    -------
    pd.Series indexed by lag (1, 2, ..., max_lag), values = mean IC at that lag.
    """
    common_cols = scores.columns.intersection(returns.columns)
    scores = scores[common_cols]
    returns = returns[common_cols]
    common_index = scores.index.intersection(returns.index)
    scores = scores.loc[common_index]
    returns = returns.loc[common_index]

    mean_ics = {}

    for lag in range(1, max_lag + 1):
        ic_values = []

        for i, t in enumerate(scores.index):
            fwd_i = i + lag
            ## For a sorted index, we can use break
            if fwd_i >= len(returns):
                continue

            score_t = scores.iloc[i].dropna()
            fwd_ret = returns.iloc[fwd_i].dropna()

            valid = score_t.index.intersection(fwd_ret.index)
            if len(valid) < min_stocks:
                continue

            ic, _ = spearmanr(score_t.loc[valid].values, fwd_ret.loc[valid].values)
            ic_values.append(ic)

        mean_ics[lag] = np.mean(ic_values) if ic_values else np.nan

    return pd.Series(mean_ics, name="Mean IC by Lag")
