from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st


def metric_cards(table: pd.DataFrame) -> None:
    if table.empty:
        st.info("No metrics available yet.")
        return
    best = table.sort_values("sharpe", ascending=False).iloc[0]
    cols = st.columns(4)
    cols[0].metric("Best method", str(best["method"]))
    cols[1].metric("Sharpe", f"{float(best.get('sharpe', 0.0)):.2f}")
    cols[2].metric("CAGR", f"{float(best.get('cagr', 0.0)):.1%}")
    cols[3].metric("Max DD", f"{float(best.get('max_drawdown', 0.0)):.1%}")


def nav_chart(nav: pd.DataFrame, title: str = "NAV") -> None:
    if nav.empty:
        st.info("No curve data available yet.")
        return
    fig = px.line(nav, x="date", y="nav", color="method", title=title)
    fig.update_layout(height=460, legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)


def drawdown_chart(drawdown: pd.DataFrame) -> None:
    if drawdown.empty:
        st.info("No drawdown data available yet.")
        return
    fig = px.line(drawdown, x="date", y="drawdown", color="method", title="Drawdown")
    fig.update_layout(height=360, legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)


def weights_heatmap(weights: pd.DataFrame) -> None:
    if weights.empty:
        st.info("No weights available yet.")
        return
    methods = sorted(weights["method"].unique())
    method = st.selectbox("Method", methods, key="weights_method")
    local = weights[weights["method"] == method].drop(columns=["method"])
    long = local.melt(id_vars="date", var_name="symbol", value_name="weight")
    fig = px.density_heatmap(long, x="date", y="symbol", z="weight", title="Allocation heatmap", color_continuous_scale="Viridis")
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)
