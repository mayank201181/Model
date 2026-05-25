"""Explainer tab content for the Streamlit dashboard.

Educational walkthrough of the FX Alpha Signal Engine — what it is, how the
pipeline works, why each design choice was made.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_explainer() -> None:
    st.header("📖 What this model does — full explainer")
    st.caption(
        "A plain-English walkthrough of every moving part. "
        "Click any section to expand."
    )

    with st.expander("1. The one-paragraph version", expanded=True):
        st.markdown(
            """
This is a **systematic quantitative trading model for foreign exchange**.
Every week it reads current market data, scores each of 9 G10 USD currency
pairs using five independent signal families, and constructs a portfolio
that is **long the 3 most attractive currencies and short the 3 least
attractive** ones (vs the US Dollar).

It doesn't rely on any single view of the market — instead it blends
five complementary signals, each capturing a different source of structural
alpha. Weights are calibrated to historical predictive power, and carry is
further modulated by the prevailing risk regime.

The model is *cross-sectional* (it ranks pairs against each other on each
date) and *market-neutral* (long and short books offset by construction).
            """
        )

    with st.expander("2. Why these particular signals?"):
        st.markdown(
            """
Each of the 5 families captures a distinct, well-documented source of FX
alpha that exists for a structural reason — not a fitted pattern.

| Family | What it measures | Why it works |
|---|---|---|
| **Carry** | Interest-rate differential between the two currencies | Higher-yielding currencies earn a risk premium — but lose violently in crises |
| **Reversal** | Recent (3-month) underperformance | Crowded positioning unwinds; mean-reversion across the cross-section |
| **Valuation** | Deviation from long-run fair value | Currencies revert toward purchasing-power parity over multi-year horizons |
| **Volatility** | Elevated implied vol vs own history | Vol risk premium — short vol while market is panicking pays |
| **Positioning** | CFTC speculative net positions | Contrarian — when speculators are maxed long, marginal buyers exhausted |

**Adaptation note for this build:** REER (BIS) and FX option IV are
proprietary data sources we don't have on Yahoo. The model uses two
proxies — *long-window nominal-spot deviation* for valuation, and
*realized vol* for the volatility family. They are noisier than the
originals but capture the same economic forces.
            """
        )

    with st.expander("3. The pipeline — 9 steps, every week"):
        st.markdown(
            """
Each Friday close, the model executes nine steps for all 9 pairs simultaneously:

1. **Load features** from the Parquet cache (no live data access at backtest time).
2. **Apply sign conventions** — carry/valuation are +1 (high value → long),
   reversal/positioning are -1 (contrarian).
3. **Cross-sectional z-score** each signal across the 9 pairs on that date.
   This puts every signal on the same scale.
4. **Average signals within each family** → one score per family per pair.
5. **Apply regime multipliers** — e.g. carry × 0.3 in risk-off, volatility ×
   1.5 in flat trend.
6. **Weighted average across families** with IC-derived weights (valuation
   1.40, reversal 1.27, positioning 1.25, volatility 0.94, carry 0.14).
   Then final cross-sectional z-score → one composite score per pair.
7. **Rank and assign positions**: top 3 long @ +1/3, bottom 3 short @ -1/3,
   middle 3 flat.
8. **Apply trend leverage overlay** — ×1.5 gross in TREND_UP (USD strengthening).
9. **Earn P&L** = position × spot return; deduct half-spread costs on the
   portion of the book that changed.
            """
        )
        st.latex(
            r"""
            \begin{aligned}
            z_{i,t}^{(k)} &= \frac{x_{i,t}^{(k)} - \mu_t^{(k)}}{\sigma_t^{(k)}} \quad \text{(cross-sectional)} \\
            F_{i,t}^{(f)} &= \tfrac{1}{|S_f|} \sum_{k \in S_f} \mathrm{sign}_k \cdot z_{i,t}^{(k)} \\
            \tilde{F}_{i,t}^{(f)} &= F_{i,t}^{(f)} \cdot m_{R,f} \cdot m_{T,f} \\
            C_{i,t} &= \mathrm{zscore}_i\!\Big[ \sum_f w_f \cdot \tilde{F}_{i,t}^{(f)} \Big] \\
            P_{i,t}^{\text{final}} &= P_{i,t} \cdot L_T
            \end{aligned}
            """
        )

    with st.expander("4. Regime conditioning — the secret sauce"):
        st.markdown(
            """
The model classifies each business day into one of three risk regimes and one
of three trend regimes using **rolling 3-year percentile rank** of VIX, MOVE,
and DXY momentum.

**Why this matters:** different signals work in different environments. The
canonical example is **carry**. Over the full period its IC is +0.001 (basically
nothing). But:

| Risk regime | Carry IC | Action |
|---|---|---|
| Risk-Off (VIX top tertile) | **-0.033** (negative!) | × 0.3 (cut by 70%) |
| Neutral | +0.029 | × 1.0 (full weight) |
| Risk-On (VIX bottom tertile) | -0.025 | × 0.5 (cut by 50%) |

The historical interpretation: high-yielders crash hard when vol spikes
(the "carry unwind"). The model dynamically gets out of the carry trade
exactly when the carry trade is about to blow up.

**Trend regime** acts similarly on the volatility family (×1.5 in flat
markets where IV premium decays predictably) and on the entire portfolio
(×1.5 gross in TREND_UP — USD-strengthening — because reversal IC triples
in that environment).
            """
        )

    with st.expander("5. Why long-short and not just long or just short?"):
        st.markdown(
            """
The portfolio is **dollar-neutral by construction** — the sum of long
weights (+1) exactly cancels the sum of short weights (-1). This means
the model has **zero net USD exposure** — it does not take a directional
view on the dollar.

Why? Because predicting absolute FX moves is much harder than predicting
*relative* FX moves. The model's edge is identifying which currencies
will outperform others, not whether the dollar as a whole will rise or
fall. By cancelling the directional bet, the model isolates pure
cross-sectional alpha.

A side benefit: dollar-neutral portfolios are far more tolerant of
broad market moves. When the dollar surges (or crashes), the long
and short books move together, leaving relative P&L untouched.
            """
        )

    with st.expander("6. How transaction costs are modelled"):
        st.markdown(
            """
The model rebalances every Friday close. When positions change, it
incurs **bid-ask transaction costs** proportional to the turnover:

| Pair | Half-spread (bps) | Liquidity tier |
|---|---|---|
| EURUSD, GBPUSD, USDJPY | 0.5 | Tier 1 |
| AUDUSD, NZDUSD, USDCAD, USDCHF | 0.7 | Tier 2 |
| USDNOK, USDSEK | 1.5 | Tier 3 |

A full turnover (entering or exiting a position) pays a full half-spread
each way. At weekly rebalancing the average turnover is ~50–70% of the
book per week — pairs in the top/bottom 3 tend to stay there, so not
everything turns over.

**Total cost drag ≈ 0.4% per year.** Reported numbers are *net* of costs
unless explicitly marked gross.
            """
        )

    with st.expander("7. Why does the OOS Sharpe (0.89) beat the IS Sharpe (0.65)?"):
        st.markdown(
            """
This is the **single most important number** in the whole research project.
In quantitative finance the IS (in-sample) period is where you fit signals
and pick weights. The OOS (out-of-sample) period is held back and used
exactly once — to see whether the model survives in the wild.

In the original work, no parameter was touched after December 2019.
Yet:

| | IS (2010–2019) | OOS (2020–2024) |
|---|---|---|
| Sharpe | 0.65 | **0.89** |
| Profitable years | 8/10 | 5/5 |

OOS Sharpe **exceeds** IS Sharpe. The cleanest explanation: the alpha
sources are *structural*, not fitted. They survived COVID, the 2022
rate shock, and the August 2024 JPY carry unwind. If the model were
curve-fitted to 2010–2019, OOS Sharpe would have collapsed.

This is the primary evidence that the signal mix is genuine.
            """
        )

    with st.expander("8. The five signal families in detail"):
        st.markdown(
            """
**Carry (weight 0.14, lowest)**
Borrow in low-yielding currencies, invest in high-yielding ones. Earns
the rate differential when calm; loses violently in crises. Gets the
lowest weight because its IC is *negative* in risk-off — but with
regime conditioning (×0.3 in risk-off) it still contributes.

**Reversal (weight 1.27)** — *contrarian*
The currency that has run up the most over 3 months tends to give back
those gains. Strongest in risk-off (IC = +0.127) when safe-haven flows
become overcrowded.

**Valuation (weight 1.40, highest)**
Real Effective Exchange Rate — buy cheap currencies, sell expensive
ones. Highest weight because it's the most *consistent* predictor:
positive IC in every regime. The "value" tilt to the portfolio.

**Volatility (weight 0.94)**
Elevated implied vol relative to own history signals a vol risk
premium opportunity and mean-reverting spot moves. Boosted to ×1.5
in flat trend regimes.

**Positioning (weight 1.25)** — *contrarian*
CFTC COT weekly speculative positions. Extreme net longs revert
because the trade is already crowded — marginal buyers are exhausted.
            """
        )

    with st.expander("9. Worked example: Q4 2022 (Fed hiking, USD surge)"):
        st.markdown(
            """
**Context:** late October 2022. The Fed had just delivered its
4th consecutive 75bp hike. DXY 63d log return = +5.2% → top
tertile → **TREND_UP**, triggering the ×1.5 leverage overlay.
VIX at ~29 → risk_regime = NEUTRAL.

**AUDUSD signal inputs:**

| Signal | Value | Contribution to score |
|---|---|---|
| Carry (rate diff z-score) | +0.84σ | +0.114 |
| Reversal (MA deviation, ×-1) | +1.20σ | **+1.527** |
| Valuation (REER cheap) | +0.91σ | +1.275 |
| Volatility (IV depressed) | -0.62σ | -0.584 |
| Positioning (COT below avg) | +0.48σ | +0.599 |
| **Composite (cross-pair z-score)** | | **+1.21σ → rank 2 → LONG** |

Three signals agreed (carry + reversal + valuation all positive)
while vol was below average (not a risk-off scare, so carry wasn't
cut). The TREND_UP overlay scaled the position to +0.50 instead
of +0.333.

Over the following week, AUDUSD rallied ~1.8% as the Fed premium
partly unwound. The position earned ≈ 0.9% of notional for the
week, before costs.
            """
        )

    with st.expander("10. Glossary — every term you might not know"):
        st.markdown(
            """
| Term | Meaning |
|---|---|
| **G10** | The 10 most-traded developed-market currencies (USD, EUR, JPY, GBP, AUD, NZD, CAD, CHF, NOK, SEK) |
| **Spot** | The current exchange rate for immediate settlement |
| **Forward** | An agreed-upon exchange rate for future settlement; the forward-spot gap reflects rate differentials |
| **Carry trade** | Borrow low-yielding currency, invest in high-yielding currency, pocket the rate differential |
| **IC (Information Coefficient)** | Spearman rank correlation between signal and forward return — measures predictive power |
| **ICIR (IC Information Ratio)** | mean(IC) / std(IC) — measures *consistency* of predictive power |
| **Sharpe ratio** | Annualised return divided by annualised volatility — risk-adjusted return |
| **Calmar ratio** | Annual return divided by max drawdown — return per unit of pain |
| **Drawdown** | Peak-to-trough decline in equity, in % |
| **Cross-sectional z-score** | Standardise a value against its peers on the same date (not against its own history) |
| **REER** | Real Effective Exchange Rate — trade-weighted, inflation-adjusted FX value |
| **COT** | Commitments of Traders — CFTC's weekly report of speculative positioning |
| **VIX** | S&P 500 implied vol index — the canonical "fear gauge" |
| **MOVE** | Treasury bond implied vol index — the rates analog of VIX |
| **DXY** | US Dollar Index — USD vs a basket of 6 developed-market currencies |
| **2s10s** | The 10-year Treasury yield minus 2-year yield — slope of the yield curve |
| **Risk-off regime** | Periods of elevated vol and risk aversion; carry unwinds |
| **Trend regime** | Persistent direction in the dollar (DXY); determines leverage overlay |
| **In-sample (IS)** | Period used to fit/calibrate the model (2010–2019 here) |
| **Out-of-sample (OOS)** | Period held back to test generalisation (2020–2024 here) |
            """
        )

    with st.expander("11. What's different from the original (vault) model?"):
        st.markdown(
            """
This is a Yahoo-Finance-and-public-data adaptation of a model originally
built on a proprietary vault. Three substitutions were necessary:

1. **Carry**: original used FX forward-implied rates (1M & 3M).
   Substituted with **FRED policy/short rate differentials** between
   the two currencies in each pair. Less precise (no forward-points
   convexity, monthly data points) but captures the same economic
   driver.

2. **Valuation**: original used BIS Real Effective Exchange Rate
   (trade-weighted, inflation-adjusted). Substituted with
   **long-window nominal spot deviation** (deviation from 1Y/2Y/5Y
   mean). Captures purchasing-power reversion crudely.

3. **Volatility**: original used 1M and 3M ATM-implied vol from
   options. Substituted with **realized vol** from daily log
   returns (21d and 63d windows). Realized vol lags slightly but
   is highly correlated with IV.

**Unchanged**: spot, VIX, MOVE, DXY (Yahoo); COT (CFTC public API).
The architecture, signal definitions, regime classifier, portfolio
construction, and backtester are identical to the original.

**Expected impact**: somewhat lower Sharpe than the original
(~0.5–0.6 vs 0.73) because the proxies are noisier, but the same
structural alpha should remain.
            """
        )

    with st.expander("12. Limitations and known caveats"):
        st.markdown(
            """
- **Yahoo FX prices are best-effort.** They reflect close-of-day OTC
  fixings and may differ from interbank reality by a few pips. This
  is fine for systematic research but not for execution.
- **No survivorship bias adjustment.** The G10 universe is fixed.
  This isn't a major concern (none of these currencies have
  disappeared since 2010) but it's worth being aware of.
- **The COT API rate-limits.** First pull is slow; subsequent runs
  read the cache.
- **No live trading.** This is a research model. Going live would
  require execution infrastructure, slippage modelling, and a
  governance framework.
- **OOS is now exhausted.** The 2020–2024 OOS was *truly* out-of-sample
  at the time of the original research. By 2026 these are now known
  results. The next test would be 2025–onwards.
            """
        )

    st.markdown("---")
    st.caption(
        "Want to dig into the code? The whole engine is ~600 lines of "
        "pandas. Start at `fx_engine/combiner.py` — it's the heart of the model."
    )
