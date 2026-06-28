"""
factors/reversal.py

Short-term reversal factor: stocks that fell the most last month
tend to bounce back next month.

This is the *opposite* of momentum and operates at a much shorter horizon.
The signal is the negative of last month's return — stocks with the
lowest recent return get the highest score (we expect them to reverse).

Academic reference: Jegadeesh (1990), Lehmann (1990).
"""

import pandas as pd
from .base import Factor


class ReversalFactor(Factor):
    """
    Short-term reversal factor.

    Parameters
    ----------
    lookback : int
        Number of months to look back. Default 1 (pure 1-month reversal).
        Can be extended to 2-3 months for a slightly longer reversal window.

    Score formula:
        score_i(t) = - (P_i(t) / P_i(t - lookback) - 1)
                   = - return_i over past lookback months

    Negative sign: we expect *low* recent return → *high* future return.
    After this negation, a high score means "this stock fell a lot recently
    and we expect it to bounce."
    """

    def __init__(self, lookback: int = 1):
        super().__init__(name=f"Reversal_{lookback}m")
        self.lookback = lookback

    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute reversal scores for all stocks at all months.

        shift(0) gives price at t (current month end).
        shift(lookback) gives price at t-lookback.

        We negate the return so that the sorting direction is consistent
        with all other factors: high score = expected to outperform.
        """
        recent_return = prices / prices.shift(self.lookback) - 1
        scores = -recent_return  # negate: losers become high-score
        return scores
