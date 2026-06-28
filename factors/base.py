"""
factors/base.py

Abstract base class that every factor must implement.

The design contract is simple:
- Input:  prices DataFrame (months × stocks)
- Output: scores DataFrame (months × stocks), same shape

A score at (t, stock_i) represents how attractive stock_i looks
at the START of month t, using only data available at time t.
The backtest engine will then look at returns in month t+1.

Adding a new factor = creating a new file that subclasses Factor
and implements compute(). Nothing else changes.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class Factor(ABC):
    """
    Base class for all factors.

    Subclasses must implement:
        compute(prices) -> pd.DataFrame of raw factor scores

    The base class handles:
        - Cross-sectional winsorization (clip outliers)
        - Cross-sectional standardization (z-score)
    """

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute raw factor scores from price history.

        Parameters
        ----------
        prices : pd.DataFrame
            Monthly adjusted close prices, shape (months, stocks).

        Returns
        -------
        pd.DataFrame
            Raw factor scores, same shape as prices.
            NaN is acceptable where insufficient history exists.
        """
        pass

    def compute_standardized(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute factor scores, then winsorize and z-score cross-sectionally.

        This is what the backtest engine actually uses.
        Raw scores are only used for debugging.

        Winsorization: clip values beyond the 1st and 99th percentile
        at each month. This prevents a single outlier stock from
        dominating the quintile sort.

        Z-scoring: subtract cross-sectional mean, divide by std.
        After this, scores are comparable across different months
        regardless of market conditions.
        """
        raw = self.compute(prices)
        return raw.apply(self._standardize_row, axis=1)

    @staticmethod
    def _standardize_row(row: pd.Series) -> pd.Series:
        """
        Winsorize then z-score a single cross-section (one month).
        Applied row-by-row across the scores DataFrame.
        """
        # Drop NaNs for percentile calculation, but keep index intact
        valid = row.dropna()
        if len(valid) < 10:
            # Not enough stocks to rank meaningfully
            return pd.Series(np.nan, index=row.index)

        # Winsorize at 1st / 99th percentile
        lo = valid.quantile(0.01)
        hi = valid.quantile(0.99)
        clipped = row.clip(lower=lo, upper=hi)

        # Z-score
        mu = clipped.mean()
        sigma = clipped.std()
        if sigma == 0:
            return pd.Series(np.nan, index=row.index)

        return (clipped - mu) / sigma
