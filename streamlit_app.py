"""FX Alpha Signal Engine — Streamlit dashboard.

A web app implementation of the systematic cross-sectional G10 FX model.
Run with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fx_engine import (
    Backtester,
    DataLoader,
    FeatureBuilder,
    G10_PAIRS,
    HALF_SPREADS,
    PortfolioConstructor,
    RegimeClassifier,
    SignalCombiner,
)
from fx_engine.combiner import FAMILY_BASE_WEIGHTS, SIGNAL_SPECS
from fx_engine.config import DEFAULT_END, DEFAULT_START, IS_END, OOS_START

st.set_page_config(
    page_title="FX Alpha Signal Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_data(start: str, end: str):
    dl = DataLoader()
    fx = dl.fetch_fx_spot(start=start, end=end)
    macro = dl.fetch_macro(start=start, end=end)
    rates = dl.fetch_short_rates(start=start, end=end)
    carry = dl.carry_diff(rates)
    cot = dl.fetch_cot_all(start=start, end=end)
    return fx, macro, rates, carry, cot


@st.cache_data(show_spinner=False)
def build_features(fx: pd.DataFrame, carry: pd.DataFrame, cot: pd.DataFrame):
    fb = FeatureBuilder(fx_spot=fx, carry=carry, cot=cot)
    feats = fb.build_all()
    return feats


@st.cache_data(show_spinner=False)
def run_pipeline(start: str, end: str):
    fx, macro, rates, carry, cot = load_data(start, end)
    feats = build_features(fx, carry, cot)
    rc = RegimeClassifier(macro)
    regimes = rc.classify()
    combiner = SignalCombiner(features=feats)
    composite, family_scores = combiner.combine(
        risk_regime=regimes["risk_regime"],
        trend_regime=regimes["trend_regime"],
    )
    pc = PortfolioConstructor()
    weights = pc.build(composite, trend_regime=regimes["trend_regime"])
    bt = Backtester(prices=fx, weights=weights, half_spreads=HALF_SPREADS)
    result = bt.run()
    return {
        "fx": fx,
        "macro": macro,
        "carry": carry,
        "cot": cot,
        "features": feats,
        "regimes": regimes,
        "composite": composite,
        "family_scores": family_scores,
        "weights": weights,
        "result": result,
    }


def fmt_pct(x: float) -> str:
    return f"{x*100:.2f}%"


def fmt_num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def metrics_table(result, label: str = "Full") -> dict:
    return {
        "Period": label,
        "Sharpe": fmt_num(result.sharpe(), 3),
        "Ann. Return": fmt_pct(result.annual_return()),
        "Max DD": fmt_pct(result.max_drawdown()),
        "Calmar": fmt_num(result.calmar(), 2),
    }


def sub_result(result, mask: pd.Series):
    from fx_engine.backtester import BacktestResult
    return BacktestResult(
        pnl_net=result.pnl_net[mask],
        pnl_gross=result.pnl_gross[mask],
        weights=result.weights.loc[mask],
        returns=result.returns.loc[mask],
        costs=result.costs[mask],
    )


with st.sidebar:
    st.title("FX Alpha")
    st.caption("Systematic G10 cross-sectional model")
    start = st.text_input("Start date", value=DEFAULT_START)
    end = st.text_input("End date", value=DEFAULT_END)
    st.markdown("---")
    run_clicked = st.button("Run / refresh backtest", type="primary", use_container_width=True)
    if st.button("Clear cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.markdown("---")
    st.caption(
        "Data sources: Yahoo Finance (FX spot, VIX, MOVE, DXY), "
        "FRED (short rates → carry proxy), CFTC public API (COT). "
        "First run downloads ~5MB and takes 30–60s. Subsequent runs read the local Parquet cache."
    )

st.title("📈 FX Alpha Signal Engine")
st.caption(
    "A systematic cross-sectional G10 FX model · 5 signal families · 3 regime dimensions · weekly rebalancing"
)

if "ran" not in st.session_state:
    st.session_state["ran"] = False

if run_clicked or st.session_state["ran"]:
    if run_clicked:
        with st.spinner("Fetching data and running backtest..."):
            data = run_pipeline(start, end)
            st.session_state["data"] = data
            st.session_state["ran"] = True
    else:
        data = st.session_state["data"]

    result = data["result"]
    pnl = result.pnl_net.dropna()
    is_mask = pnl.index <= IS_END
    oos_mask = pnl.index >= OOS_START
    is_res = sub_result(result, pnl.index <= IS_END)
    oos_res = sub_result(result, pnl.index >= OOS_START)
    annual = result.annual_returns()

    tabs = st.tabs([
        "Overview",
        "Performance",
        "Signals",
        "Regimes",
        "Portfolio",
        "Explainer",
    ])

    with tabs[0]:
        st.subheader("Key Metrics")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Sharpe (Full)", fmt_num(result.sharpe(), 2))
        c2.metric("Sharpe (OOS)", fmt_num(oos_res.sharpe(), 2))
        c3.metric("Ann. Return", fmt_pct(result.annual_return()))
        c4.metric("Max Drawdown", fmt_pct(result.max_drawdown()))
        c5.metric("Calmar", fmt_num(result.calmar(), 2))
        profitable_years = int((annual > 0).sum())
        c6.metric("Profitable Years", f"{profitable_years} / {len(annual)}")

        st.markdown("---")
        st.subheader("Cumulative Net P&L")
        eq = result.pnl_net.cumsum() * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines", name="Net P&L (%)",
                                 line=dict(width=2, color="#2E86AB")))
        try:
            fig.add_vrect(
                x0=pnl.index[0], x1=pd.Timestamp(IS_END),
                fillcolor="lightgray", opacity=0.2, line_width=0,
                annotation_text="In-sample", annotation_position="top left",
            )
        except Exception:
            pass
        fig.update_layout(
            height=400, hovermode="x unified", yaxis_title="Cumulative net P&L (%)",
            xaxis_title="", template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("IS vs OOS")
        st.dataframe(
            pd.DataFrame([
                metrics_table(result, "Full"),
                metrics_table(is_res, f"IS ({start[:4]}–{IS_END[:4]})"),
                metrics_table(oos_res, f"OOS ({OOS_START[:4]}–{end[:4]})"),
            ]).set_index("Period"),
            use_container_width=True,
        )

    with tabs[1]:
        st.subheader("Annual Net Returns")
        ann_df = (annual * 100).reset_index()
        ann_df.columns = ["Year", "Net Return %"]
        bar = px.bar(
            ann_df, x="Year", y="Net Return %",
            color="Net Return %", color_continuous_scale=["#D7263D", "#FFFFFF", "#1B998B"],
            color_continuous_midpoint=0,
        )
        bar.update_layout(height=350, template="plotly_white", showlegend=False)
        st.plotly_chart(bar, use_container_width=True)

        st.subheader("Drawdown")
        dd = result.drawdown() * 100
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd.values, fill="tozeroy",
                                    line=dict(color="#D7263D"), name="Drawdown (%)"))
        fig_dd.update_layout(height=300, template="plotly_white", yaxis_title="Drawdown (%)")
        st.plotly_chart(fig_dd, use_container_width=True)

        st.subheader("Monthly Returns (%)")
        m = (result.monthly_returns() * 100).round(2)
        st.dataframe(m, use_container_width=True)

        st.subheader("Per-Pair Attribution (Annualised, Net)")
        attr = (result.pair_attribution() * 100).sort_values(ascending=False)
        attr_df = attr.reset_index()
        attr_df.columns = ["Pair", "Annualised P&L %"]
        fig_attr = px.bar(
            attr_df, x="Pair", y="Annualised P&L %",
            color="Annualised P&L %", color_continuous_scale=["#D7263D", "#FFFFFF", "#1B998B"],
            color_continuous_midpoint=0,
        )
        fig_attr.update_layout(height=350, template="plotly_white", showlegend=False)
        st.plotly_chart(fig_attr, use_container_width=True)

    with tabs[2]:
        st.subheader("Signal Specification")
        spec_df = pd.DataFrame(SIGNAL_SPECS, columns=["Feature", "Family", "Sign"])
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

        st.subheader("Family Weights")
        fw_df = pd.DataFrame(list(FAMILY_BASE_WEIGHTS.items()), columns=["Family", "Weight"])
        fig_w = px.bar(fw_df, x="Family", y="Weight", color="Family")
        fig_w.update_layout(height=350, template="plotly_white", showlegend=False)
        st.plotly_chart(fig_w, use_container_width=True)
        st.caption(
            "Weights are proportional to the in-sample IC Information Ratio "
            "(mean IC / std IC, h=21d). Carry's low weight reflects its IC collapsing in risk-off."
        )

        st.subheader("IC by Family (full period)")
        ic_rows = []
        fwd_ret = pd.DataFrame({p: data["features"][p]["fwd_ret_21d"] for p in data["features"]})
        for fam in ["carry", "reversal", "valuation", "volatility", "positioning"]:
            score = data["family_scores"].get(fam)
            if score is None or score.empty:
                continue
            score = score.reindex(index=fwd_ret.index, columns=fwd_ret.columns)
            stacked_s = score.stack()
            stacked_r = fwd_ret.stack()
            common = stacked_s.index.intersection(stacked_r.index)
            if len(common) < 30:
                continue
            ic = stacked_s.loc[common].corr(stacked_r.loc[common], method="spearman")
            ic_rows.append({"Family": fam, "IC": ic})
        if ic_rows:
            ic_df = pd.DataFrame(ic_rows)
            fig_ic = px.bar(
                ic_df, x="Family", y="IC",
                color="IC", color_continuous_scale=["#D7263D", "#FFFFFF", "#1B998B"],
                color_continuous_midpoint=0,
            )
            fig_ic.update_layout(height=350, template="plotly_white", showlegend=False)
            st.plotly_chart(fig_ic, use_container_width=True)

        st.subheader("Recent composite scores")
        comp = data["composite"].tail(10).round(3)
        st.dataframe(comp, use_container_width=True)

    with tabs[3]:
        regimes = data["regimes"]
        st.subheader("Regime distribution 2010–2024")
        risk_counts = regimes["risk_regime"].value_counts().sort_index()
        risk_counts.index = risk_counts.index.map({-1: "Risk-Off", 0: "Neutral", 1: "Risk-On"})
        trend_counts = regimes["trend_regime"].value_counts().sort_index()
        trend_counts.index = trend_counts.index.map({-1: "USD Weakening", 0: "Flat", 1: "USD Strengthening"})

        c1, c2 = st.columns(2)
        with c1:
            fig_r = px.pie(values=risk_counts.values, names=risk_counts.index, title="Risk regime",
                           color_discrete_sequence=["#D7263D", "#F2A65A", "#1B998B"])
            st.plotly_chart(fig_r, use_container_width=True)
        with c2:
            fig_t = px.pie(values=trend_counts.values, names=trend_counts.index, title="Trend regime",
                           color_discrete_sequence=["#2E86AB", "#A9D6E5", "#003F88"])
            st.plotly_chart(fig_t, use_container_width=True)

        st.subheader("Performance by risk regime")
        rows = []
        for state, label in [(-1, "Risk-Off"), (0, "Neutral"), (1, "Risk-On")]:
            mask = regimes["risk_regime"].reindex(result.pnl_net.index).fillna(0) == state
            r = result.pnl_net[mask]
            if r.empty:
                continue
            days = len(r)
            ann = r.mean() * 252
            sr = (r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0
            rows.append({"Regime": label, "Days": days, "Ann Return": fmt_pct(ann), "Sharpe": fmt_num(sr, 2)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.subheader("Risk-regime time series")
        fig_rt = go.Figure()
        fig_rt.add_trace(go.Scatter(
            x=regimes.index, y=regimes["risk_regime"], mode="lines",
            line=dict(width=1, color="#D7263D"), name="Risk regime",
        ))
        fig_rt.update_layout(
            height=250, template="plotly_white",
            yaxis=dict(tickmode="array", tickvals=[-1, 0, 1],
                       ticktext=["Risk-Off", "Neutral", "Risk-On"]),
        )
        st.plotly_chart(fig_rt, use_container_width=True)

    with tabs[4]:
        st.subheader("Current portfolio")
        latest_w = data["weights"].iloc[-1]
        latest_c = data["composite"].iloc[-1]
        port_df = pd.DataFrame({
            "Composite score": latest_c.round(3),
            "Weight": latest_w.round(3),
            "Position": latest_w.apply(lambda x: "LONG" if x > 0 else ("SHORT" if x < 0 else "FLAT")),
        })
        port_df = port_df.sort_values("Composite score", ascending=False)
        st.dataframe(port_df, use_container_width=True)
        st.caption(f"As of {data['weights'].index[-1].date()}.")

        st.subheader("Gross exposure over time")
        gross = data["weights"].abs().sum(axis=1)
        fig_g = go.Figure()
        fig_g.add_trace(go.Scatter(x=gross.index, y=gross.values, mode="lines",
                                   line=dict(color="#2E86AB"), name="Gross exposure"))
        fig_g.update_layout(height=300, template="plotly_white", yaxis_title="Gross")
        st.plotly_chart(fig_g, use_container_width=True)

        st.subheader("Position weights — last 60 days")
        st.dataframe(data["weights"].tail(60).round(3), use_container_width=True)

    with tabs[5]:
        from explainer import render_explainer
        render_explainer()

else:
    st.info(
        "Click **Run / refresh backtest** in the sidebar to fetch data and run the model. "
        "First run downloads from Yahoo Finance, FRED, and CFTC (30–60s)."
    )
    with st.expander("Quick read: what is this?", expanded=True):
        st.markdown(
            """
**FX Alpha Signal Engine** is a systematic, market-neutral trading model for G10
currencies. Every week it scores 9 G10 USD pairs across five signal families
(**carry, reversal, valuation, volatility, positioning**), takes long positions
in the 3 highest-scoring pairs and short positions in the 3 lowest-scoring
ones, and re-evaluates.

The model conditions signal weights on the prevailing market regime — for
example, **carry is cut by 70% in risk-off** because high-yielders crash in
crises. In USD-strengthening regimes, the entire book is scaled to **1.5× gross
leverage** because the reversal signal triples in predictive power.

Open the **Explainer** tab after running the backtest for a full walkthrough.
            """
        )
