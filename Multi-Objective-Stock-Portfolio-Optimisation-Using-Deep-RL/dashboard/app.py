"""Streamlit analytics dashboard for the Multi-Objective Portfolio Optimization platform."""

import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.environ.get("PORTFOLIO_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Multi-Objective RL Portfolio Optimizer", layout="wide")
st.title("Multi-Objective Portfolio Optimization (Deep RL & Classical Baselines)")
st.caption("Academic research & simulation prototype — does not place real brokerage orders.")

with st.sidebar:
    st.header("Configuration")
    capital = st.number_input("Initial Capital (INR)", min_value=10_000.0, value=1_000_000.0, step=50_000.0)
    risk_profile = st.selectbox("Risk Tolerance", ["conservative", "moderate", "aggressive"], index=1)
    horizon = st.selectbox("Horizon", ["Short-term (6M)", "Medium-term (1Y)", "Out-of-sample (2024–2026)"], index=2)
    assets = st.multiselect(
        "Asset Universe",
        ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
        default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
    )
    use_regime = st.checkbox("Regime-Aware PPO", value=True)
    enforce_35_cap = st.checkbox("Enforce 35% Cap Guardrail", value=True)
    generate_btn = st.button("Generate & Rebalance Virtually", type="primary")

tab1, tab2, tab3, tab4 = st.tabs([
    "Recommended Allocation",
    "Benchmark Comparison",
    "Model Explainability",
    "Virtual Trading Log",
])

if "last_response" not in st.session_state:
    st.session_state.last_response = None

if generate_btn and assets:
    try:
        resp = requests.post(
            f"{API_URL}/portfolio/generate",
            json={
                "capital": capital,
                "risk_profile": risk_profile,
                "assets": assets,
                "use_regime": use_regime,
                "enforce_35_cap": enforce_35_cap,
                "execute_virtual": True,
            },
            timeout=10,
        )
        if resp.ok:
            st.session_state.last_response = resp.json()
        else:
            st.error(f"API error: {resp.text}")
    except Exception as exc:
        st.error(f"Could not reach FastAPI backend at {API_URL}: {exc}")

with tab1:
    st.subheader("Recommended Portfolio Allocation")
    data = st.session_state.last_response
    if data:
        w_df = pd.DataFrame(
            [{"Asset": k, "Weight (%)": round(v * 100.0, 2)} for k, v in data["weights"].items()]
        )
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(w_df, names="Asset", values="Weight (%)", hole=0.45, title="Target Allocation")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.metric("Active Market Regime", data["regime"])
            st.metric("Position Cap", f"{data['position_cap']*100:.0f}%")
            st.dataframe(w_df, use_container_width=True)
    else:
        st.info("Click 'Generate & Rebalance Virtually' in the sidebar to compute an allocation.")

with tab2:
    st.subheader("Out-of-Sample Benchmark Comparison")
    try:
        m_resp = requests.get(f"{API_URL}/metrics", timeout=5)
        if m_resp.ok and m_resp.json().get("results"):
            st.dataframe(pd.DataFrame(m_resp.json()["results"]), use_container_width=True)
        else:
            st.info("Run `python -m evaluation.generate_research_tables` to populate benchmark results.")
    except Exception:
        st.warning("Backend offline — start FastAPI to load stored metrics.")

with tab3:
    st.subheader("Market Regime & Asset Volatility")
    try:
        ms = requests.get(f"{API_URL}/market-status", timeout=5)
        as_resp = requests.get(f"{API_URL}/assets", timeout=5)
        if ms.ok:
            st.json(ms.json())
        if as_resp.ok:
            st.dataframe(pd.DataFrame(as_resp.json()["assets"]), use_container_width=True)
    except Exception:
        st.warning("Backend offline — start FastAPI to inspect market status.")

with tab4:
    st.subheader("Virtual Trading Simulator Log")
    data = st.session_state.last_response
    if data and data.get("execution"):
        exec_info = data["execution"]
        st.write(f"Execution mode: **{exec_info.get('mode')}**")
        st.metric("Total Transaction Fees (INR)", exec_info.get("total_fees", 0.0))
        st.metric("Remaining Cash Balance (INR)", exec_info.get("cash_balance", 0.0))
        st.dataframe(pd.DataFrame(exec_info.get("fills", [])), use_container_width=True)
    else:
        st.info("No virtual rebalance executed yet.")
