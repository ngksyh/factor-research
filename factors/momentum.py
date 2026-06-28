"""
factors/momentum.py

Momentum factor: stocks that have risen over the past k months
tend to continue rising next month.

Classic specification (Jegadeesh & Titman, 1993):
- Lookback: 12 months
- Skip: most recent 1 month (avoids short-term reversal contaminating signal)
- Score: cumulative return from t-12 to t-1
"""

import pandas as pd
from .base import Factor


class MomentumFactor(Factor):
    """
    Cross-sectional momentum factor.

    Parameters
    ----------
    lookback : int
        Number of months to look back for the return calculation.
        Default 12 (standard in literature).
    skip : int
        Number of most recent months to exclude.
        Default 1 (standard "skip-one-month" convention).

    Score formula:
        score_i(t) = P_i(t - skip) / P_i(t - skip - lookback) - 1

    In plain English: the net return of stock i over the window
    [t - skip - lookback, t - skip].
    """

    def __init__(self, lookback: int = 12, skip: int = 1):
        super().__init__(name=f"Momentum_{lookback}m_skip{skip}")
        self.lookback = lookback
        self.skip = skip

    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute momentum scores for all stocks at all months.

        For each month t:
            end_price   = prices.shift(skip).iloc[t]      # price at t-skip
            start_price = prices.shift(skip+lookback).iloc[t]  # price at t-skip-lookback
            score       = end_price / start_price - 1

        Using shift() ensures we never touch future data:
        shift(n) moves data n periods into the future,
        so at row t we see the value that was at row t-n.
        No look-ahead bias possible.
        """
        end_price = prices.shift(self.skip)
        start_price = prices.shift(self.skip + self.lookback)
        scores = end_price / start_price - 1
        return scores
