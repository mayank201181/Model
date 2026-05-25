"""Backtest engine — weekly rebalancing with half-spread transaction costs.

P&L computation:
  - Weights are set on rebalance days (default: Friday close).
  - Held flat between rebalances.
  - Daily P&L = weight × log return of underlying spot.
  - Costs deducted on rebalance days, proportional to |Δweight|.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import HALF_SPREADS
from .data_loader import to_foreign_value_usd


@dataclass
class BacktestResult:
    pnl_net: pd.Series
    pnl_gross: pd.Series
    weights: pd.DataFrame
    returns: pd.DataFrame
    costs: pd.Series

    @property
    def equity(self) -> pd.Series:
        return self.pnl_net.cumsum()

    @property
    def equity_gross(self) -> pd.Series:
        return self.pnl_gross.cumsum()

    def drawdown(self) -> pd.Series:
        eq = self.equity
        peak = eq.cummax()
        return eq - peak

    def max_drawdown(self) -> float:
        return float(self.drawdown().min())

    def sharpe(self, periods_per_year: int = 252) -> float:
        r = self.pnl_net.dropna()
        if r.std() == 0 or len(r) < 30:
            return 0.0
        return float(r.mean() / r.std() * np.sqrt(periods_per_year))

    def annual_return(self) -> float:
        r = self.pnl_net.dropna()
        if r.empty:
            return 0.0
        days = (r.index[-1] - r.index[0]).days
        if days <= 0:
            return 0.0
        total = float(r.sum())
        years = days / 365.25
        return total / years if years > 0 else 0.0

    def calmar(self) -> float:
        dd = abs(self.max_drawdown())
        if dd == 0:
            return 0.0
        return self.annual_return() / dd

    def annual_returns(self) -> pd.Series:
        return self.pnl_net.groupby(self.pnl_net.index.year).sum()

    def monthly_returns(self) -> pd.DataFrame:
        m = self.pnl_net.groupby([self.pnl_net.index.year, self.pnl_net.index.month]).sum()
        return m.unstack()

    def pair_attribution(self) -> pd.Series:
        attr = (self.weights.shift(1) * self.returns).sum()
        days = (self.returns.index[-1] - self.returns.index[0]).days
        years = max(days / 365.25, 1.0)
        return attr / years


class Backtester:
    def __init__(
        self,
        prices: pd.DataFrame,
        weights: pd.DataFrame,
        half_spreads: dict[str, float] | None = None,
        rebalance: str = "W-FRI",
    ):
        self.prices = prices
        self.target_weights = weights
        self.half_spreads = half_spreads or HALF_SPREADS
        self.rebalance = rebalance

    def _rebalance_dates(self) -> pd.DatetimeIndex:
        all_dates = self.target_weights.index
        offset = pd.tseries.frequencies.to_offset(self.rebalance)
        rebal = pd.date_range(start=all_dates[0], end=all_dates[-1], freq=offset)
        rebal = all_dates[all_dates.searchsorted(rebal, side="right") - 1]
        return rebal.unique()

    def run(self) -> BacktestResult:
        common_cols = [c for c in self.target_weights.columns if c in self.prices.columns]
        prices = to_foreign_value_usd(self.prices[common_cols]).reindex(self.target_weights.index).ffill()
        tgt = self.target_weights[common_cols]

        rebal_dates = self._rebalance_dates()
        held = pd.DataFrame(np.nan, index=tgt.index, columns=common_cols)
        held.loc[rebal_dates] = tgt.loc[rebal_dates].values
        held = held.ffill().fillna(0.0)

        log_ret = np.log(prices / prices.shift(1))

        daily_pnl_gross = (held.shift(1) * log_ret).sum(axis=1)

        cost_series = pd.Series(0.0, index=tgt.index)
        prev = pd.Series(0.0, index=common_cols)
        spread_arr = np.array([self.half_spreads.get(c, 1.0e-4) for c in common_cols])
        for d in rebal_dates:
            new = held.loc[d]
            turnover = (new - prev).abs().values
            cost_series.loc[d] = float((turnover * spread_arr).sum())
            prev = new

        daily_pnl_net = daily_pnl_gross - cost_series

        return BacktestResult(
            pnl_net=daily_pnl_net,
            pnl_gross=daily_pnl_gross,
            weights=held,
            returns=log_ret,
            costs=cost_series,
        )
