"""CLI runner — fetches data, builds features, runs backtest, prints summary.

Usage:
    python run_backtest.py
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from fx_engine import (
    Backtester,
    DataLoader,
    FeatureBuilder,
    HALF_SPREADS,
    PortfolioConstructor,
    RegimeClassifier,
    SignalCombiner,
)
from fx_engine.config import DEFAULT_END, DEFAULT_START, IS_END, OOS_START


def main(start: str = DEFAULT_START, end: str = DEFAULT_END) -> int:
    print(f"[1/6] Loading data ({start} → {end})...")
    dl = DataLoader()
    fx = dl.fetch_fx_spot(start=start, end=end)
    macro = dl.fetch_macro(start=start, end=end)
    rates = dl.fetch_short_rates(start=start, end=end)
    carry = dl.carry_diff(rates)
    cot = dl.fetch_cot_all(start=start, end=end)
    print(f"      FX rows: {len(fx)} / macro rows: {len(macro)} / carry rows: {carry.notna().any().sum()} pairs / cot pairs: {cot.notna().any().sum()}")

    print("[2/6] Building features...")
    fb = FeatureBuilder(fx_spot=fx, carry=carry, cot=cot)
    feats = fb.build_all()
    print(f"      pairs: {list(feats.keys())}")

    print("[3/6] Classifying regimes...")
    rc = RegimeClassifier(macro)
    regimes = rc.classify()

    print("[4/6] Combining signals...")
    combiner = SignalCombiner(features=feats)
    composite, family_scores = combiner.combine(
        risk_regime=regimes["risk_regime"],
        trend_regime=regimes["trend_regime"],
    )

    print("[5/6] Building portfolio...")
    pc = PortfolioConstructor()
    weights = pc.build(composite, trend_regime=regimes["trend_regime"])

    print("[6/6] Running backtest...")
    bt = Backtester(prices=fx, weights=weights, half_spreads=HALF_SPREADS)
    result = bt.run()

    pnl = result.pnl_net.dropna()
    is_pnl = pnl[pnl.index <= IS_END]
    oos_pnl = pnl[pnl.index >= OOS_START]

    def sharpe(s):
        return s.mean() / s.std() * (252 ** 0.5) if s.std() > 0 else 0.0

    def ann(s):
        days = (s.index[-1] - s.index[0]).days
        return s.sum() / (days / 365.25) if days > 0 else 0.0

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Period:       {pnl.index[0].date()} → {pnl.index[-1].date()}")
    print(f"Sharpe full:  {result.sharpe():.3f}")
    print(f"Sharpe IS:    {sharpe(is_pnl):.3f}  ({len(is_pnl)} days)")
    print(f"Sharpe OOS:   {sharpe(oos_pnl):.3f}  ({len(oos_pnl)} days)")
    print(f"Ann return:   {result.annual_return()*100:.2f}%")
    print(f"Max DD:       {result.max_drawdown()*100:.2f}%")
    print(f"Calmar:       {result.calmar():.2f}")
    print()
    print("Annual returns:")
    for yr, ret in result.annual_returns().items():
        print(f"  {yr}: {ret*100:+6.2f}%")
    print()
    print("Pair attribution (annualised, net):")
    for pair, val in result.pair_attribution().sort_values(ascending=False).items():
        print(f"  {pair}: {val*100:+6.2f}%")
    return 0


if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_START
    end = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_END
    sys.exit(main(start, end))
