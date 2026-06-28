"""
factors/volatility.py

Low-volatility anomaly: stocks with lower realized volatility
tend to outperform high-volatility stocks on a risk-adjusted basis.

This seems to contradict basic finance theory (higher risk = higher return),
but it's one of the most robust empirical anomalies documented across
markets and time periods.

Academic reference: Ang et al. (2006), Baker et al. (2011).
"""

import pandas as pd
import numpy as np
from .base import Factor


class VolatilityFactor(Factor):
    """
    Low-volatility factor.

    Parameters
    ----------
    lookback : int
        Number of months over which to compute realized volatility.
        Default 12 months (annualized).

    Score formula:
        vol_i(t) = std of monthly returns over past lookback months, annualized
        score_i(t) = -vol_i(t)

    Negative sign: low volatility → high score → expected to outperform.
    """

    def __init__(self, lookback: int = 12):
        super().__init__(name=f"LowVol_{lookback}m")
        self.lookback = lookback

    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute low-volatility scores.

        Steps:
        1. Compute monthly log returns: r_t = log(P_t / P_{t-1})
        2. Rolling std over lookback months (using only past data via min_periods)
        3. Annualize: multiply by sqrt(12) since we have monthly returns
        4. Negate: low vol → high score
        """
        log_returns = np.log(prices / prices.shift(1))

        # Rolling std: at each month t, uses returns from t-lookback to t-1
        # shift(1) ensures we don't include current month's return
        realized_vol = (
            log_returns
            .shift(1)
            .rolling(window=self.lookback, min_periods=int(self.lookback * 0.8))
            .std()
            * np.sqrt(12)  # annualize
        )

        scores = -realized_vol  # negate for low-vol anomaly direction
        return scores
