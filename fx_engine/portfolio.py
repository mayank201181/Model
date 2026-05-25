"""Portfolio construction — rank composite scores, long top-3 / short bottom-3.

Dollar-neutral by construction. Optional trend-leverage overlay scales the
entire book up to 1.5× in TREND_UP regimes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .combiner import TREND_LEVERAGE_MULTS


class PortfolioConstructor:
    def __init__(self, n_long: int = 3, n_short: int = 3, apply_trend_leverage: bool = True):
        self.n_long = n_long
        self.n_short = n_short
        self.apply_trend_leverage = apply_trend_leverage

    def build(
        self,
        composite: pd.DataFrame,
        trend_regime: pd.Series | None = None,
    ) -> pd.DataFrame:
        n = composite.shape[1]
        if n < self.n_long + self.n_short:
            raise ValueError(f"need >= {self.n_long + self.n_short} pairs, got {n}")

        weights = pd.DataFrame(0.0, index=composite.index, columns=composite.columns)

        for date in composite.index:
            row = composite.loc[date].dropna()
            if len(row) < self.n_long + self.n_short:
                continue
            sorted_pairs = row.sort_values()
            shorts = sorted_pairs.index[: self.n_short]
            longs = sorted_pairs.index[-self.n_long :]
            weights.loc[date, longs] = 1.0 / self.n_long
            weights.loc[date, shorts] = -1.0 / self.n_short

        if self.apply_trend_leverage and trend_regime is not None:
            lev = trend_regime.map(TREND_LEVERAGE_MULTS).reindex(weights.index).fillna(1.0)
            weights = weights.mul(lev, axis=0)

        return weights
