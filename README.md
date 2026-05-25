# FX Alpha Signal Engine

A systematic cross-sectional model for G10 currency pairs, packaged as a
Streamlit web app. Uses Yahoo Finance (FX spot, VIX, MOVE, DXY), FRED
(policy/short rates → carry proxy), and the CFTC public API
(speculative positioning).

## What it does

Every week the model:
1. Scores 9 G10 USD pairs across 5 signal families (carry, reversal,
   valuation, volatility, positioning).
2. Conditions signal weights on the prevailing market regime (risk / trend).
3. Goes long the top-3 highest-scoring pairs and short the bottom-3,
   sized to a dollar-neutral portfolio.
4. Applies a ×1.5 trend-leverage overlay in USD-strengthening regimes.
5. Rebalances Friday close; transaction costs deducted on the changed book.

The full educational walkthrough lives in the **Explainer** tab.

## Quick start

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

In the sidebar, set the date range and click **Run / refresh backtest**.
The first run downloads ~5 MB from Yahoo, FRED, and CFTC (30–60s);
subsequent runs read the local Parquet cache under `data/`.

Or run the CLI:

```bash
python run_backtest.py 2010-01-01 2024-12-31
```

## Project layout

```
fx_engine/
├── config.py          # Universe, half-spreads, data symbols
├── data_loader.py     # Yahoo + FRED + CFTC fetchers (replaces vault)
├── features.py        # ~30 features per pair, all backward-looking
├── regime.py          # VIX/MOVE/DXY → risk + trend tertiles
├── combiner.py        # 5 families, IC-weighted, regime-conditioned
├── portfolio.py       # Rank + assign top-3 / bottom-3
└── backtester.py      # Weekly rebalance + transaction costs

streamlit_app.py       # Web app with tabs: Overview / Performance /
                       #   Signals / Regimes / Portfolio / Explainer
explainer.py           # Explainer tab content
run_backtest.py        # CLI runner
```

## Adaptation from the original (proprietary) model

| Original input | Substitution in this build | Trade-off |
|---|---|---|
| FX forwards (carry) | FRED policy/short rate differentials | Lower precision, monthly data |
| BIS REER (valuation) | Long-window nominal-spot deviation | PPP-style proxy, less accurate |
| ATM-IV from options (volatility) | Realized vol from log returns | Slight lag but highly correlated |
| Spot, VIX, MOVE, DXY | Yahoo Finance | Identical |
| COT | CFTC public API | Identical (but slower) |

Expected impact: Sharpe ~0.5–0.6 vs the original 0.73, since proxies are
noisier. Structure and alpha drivers are unchanged.

## Deploy

Push to GitHub, then deploy free via [Streamlit Cloud](https://streamlit.io/cloud):
connect the repo, point at `streamlit_app.py`, and Streamlit handles the
Python environment from `requirements.txt`.
