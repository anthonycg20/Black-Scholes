"""
Terminal Interactiva de Valoración de Opciones y Griegas (Black-Scholes-Merton)
Aplicación principal en Streamlit.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import streamlit as st

from src.bsm_engine import bsm_greeks, bsm_price
from src.charts import plot_bsm_vs_market, plot_greek_surface, plot_volatility_smile
from src.data_loader import get_option_chain, get_risk_free_rate, get_stock_snapshot

st.set_page_config(
    page_title="Terminal BSM & Griegas",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(ttl=300)
def cached_snapshot(ticker: str):
    return get_stock_snapshot(ticker)


@st.cache_data(ttl=300)
def cached_chain(
    ticker: str,
    expiration: str,
    option_type: str,
    spot: float,
    base_vol: float,
    div_yield: float,
    force_synthetic: bool,
):
    return get_option_chain(ticker, expiration, option_type, spot, base_vol, div_yield, force_synthetic)


@st.cache_data(ttl=3600)
def cached_rf_rate():
    return get_risk_free_rate()


st.title("📈 Terminal de Derivados: Black-Scholes-Merton & Griegas")
st.caption("Valoración en tiempo real, superficies de sensibilidad 3D y comparación contra cadenas de opciones.")

# --- BARRA LATERAL ---
with st.sidebar:
    st.header("⚙️ Parámetros de Mercado")
    ticker_input = st.text_input("Ticker del subyacente", value="SPY").upper().strip()
    option_type = st.radio("Tipo de Opción", ["call", "put"], horizontal=True, format_func=str.upper)

    snapshot = cached_snapshot(ticker_input)
    data_mode = st.radio(
        "Modo de Datos",
        ["Automático (Yahoo + Respaldo)", "Simulación Offline"],
        index=0,
    )
    force_synth = data_mode == "Simulación Offline" or snapshot.get("simulated_market", False)

    expiration = st.selectbox("Fecha de Vencimiento", snapshot["expirations"])

    df_chain, T = cached_chain(
        ticker_input,
        expiration,
        option_type,
        snapshot["spot"],
        snapshot["hist_vol"],
        snapshot["dividend_yield"],
        force_synth,
    )

    strikes = df_chain["strike"].tolist()
    atm_idx = int(np.argmin(np.abs(np.array(strikes) - snapshot["spot"])))
    selected_strike = st.selectbox("Precio de Ejercicio (Strike)", strikes, index=atm_idx)

    selected_row = df_chain[df_chain["strike"] == selected_strike].iloc[0]
    market_iv = (
        float(selected_row["impliedVolatility"])
        if pd.notna(selected_row["impliedVolatility"]) and selected_row["impliedVolatility"] > 0.001
        else snapshot["hist_vol"]
    )

    st.divider()
    st.subheader("📐 Supuestos del Modelo")
    vol_mode = st.selectbox(
        "Fuente de Volatilidad (σ)",
        ["Volatilidad Implícita (Mercado)", "Volatilidad Histórica (252d)", "Manual"],
    )

    if vol_mode == "Volatilidad Implícita (Mercado)":
        sigma = max(market_iv, 0.01)
    elif vol_mode == "Volatilidad Histórica (252d)":
        sigma = max(snapshot["hist_vol"], 0.01)
    else:
        sigma = st.slider("Volatilidad Manual (σ)", 0.05, 1.50, float(np.clip(market_iv, 0.05, 1.50)), 0.01)

    default_rf = cached_rf_rate()
    r = st.slider("Tasa Libre de Riesgo (r)", 0.00, 0.12, float(np.clip(default_rf, 0.0, 0.12)), 0.0025, format="%.4f")
    q = st.number_input(
        "Dividend Yield (q)",
        min_value=0.0,
        max_value=0.20,
        value=float(snapshot["dividend_yield"]),
        step=0.001,
        format="%.4f",
    )

# --- CÁLCULOS PRINCIPALES ---
S = snapshot["spot"]
theo_call = float(bsm_price(S, selected_strike, T, r, sigma, "call", q))
theo_put = float(bsm_price(S, selected_strike, T, r, sigma, "put", q))
theo_selected = theo_call if option_type == "call" else theo_put

market_price = float(selected_row["midPrice"])
edge_abs = theo_selected - market_price
edge_pct = (edge_abs / market_price * 100.0) if market_price > 0 else 0.0

greeks = bsm_greeks(S, selected_strike, T, r, sigma, option_type, q)

# --- KPIs SUPERIORES ---
st.subheader(f"{snapshot['name']} ({snapshot['symbol']}) — Vencimiento: {expiration} ({int(round(T * 365))} días)")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Precio Spot (S)", f"${S:,.2f}")
k2.metric(f"Teórico BSM ({option_type.upper()})", f"${theo_selected:,.2f}")
k3.metric("Mercado (Mid/Last)", f"${market_price:,.2f}", help=f"Fuente: {selected_row['priceSource']}")
k4.metric("Diferencial (BSM - Mkt)", f"${edge_abs:+,.2f}", f"{edge_pct:+.1f}%")
k5.metric("Volatilidad usada (σ)", f"{sigma * 100:.2f}%")

if "Simulada" in str(selected_row["priceSource"]):
    st.info("ℹ️ Yahoo Finance limitó la cadena de opciones desde este servidor cloud; se cargó una cadena con Volatility Skew realista usando el precio Spot actual.")
elif selected_row["priceSource"] != "Mid (Bid/Ask)":
    st.info("ℹ️ Bid o Ask es 0 (mercado cerrado o baja liquidez). Se utiliza `lastPrice` como respaldo.")

# --- TARJETAS DE GRIEGAS ---
st.markdown("#### Sensibilidades (Griegas)")
g1, g2, g3, g4, g5 = st.columns(5)
g1.metric("Delta (Δ)", f"{greeks['delta']:.4f}")
g2.metric("Gamma (Γ)", f"{greeks['gamma']:.4f}")
g3.metric("Vega (ν / 1% vol)", f"{greeks['vega']:.4f}")
g4.metric("Theta (Θ / día)", f"{greeks['theta']:.4f}")
g5.metric("Rho (ρ / 1% tasa)", f"{greeks['rho']:.4f}")

# --- PESTAÑAS VISUALES ---
tab1, tab2, tab3 = st.tabs(["🌐 Superficies 3D y Heatmaps", "📊 BSM vs Mercado Real", "📋 Cadena de Opciones"])

with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        greek_choice = st.selectbox("Griega a visualizar", ["Delta", "Gamma", "Vega", "Theta", "Rho"])
    with c2:
        chart_mode = st.radio("Tipo de gráfico", ["3D Surface", "2D Heatmap"], horizontal=True)

    fig_greek = plot_greek_surface(
        S_spot=S,
        K=selected_strike,
        T_max=T,
        r=r,
        sigma=sigma,
        option_type=option_type,
        greek_name=greek_choice,
        q=q,
        chart_mode=chart_mode,
    )
    st.plotly_chart(fig_greek, use_container_width=True)

with tab2:
    df_comp = df_chain[(df_chain["strike"] >= S * 0.75) & (df_chain["strike"] <= S * 1.25)].copy()
    if df_comp.empty:
        df_comp = df_chain.copy()

    df_comp["bsmPrice"] = bsm_price(
        S=S,
        K=df_comp["strike"].values,
        T=T,
        r=r,
        sigma=sigma,
        option_type=option_type,
        q=q,
    )

    st.plotly_chart(plot_bsm_vs_market(df_comp, S, option_type), use_container_width=True)
    st.plotly_chart(plot_volatility_smile(df_comp, S), use_container_width=True)

with tab3:
    df_display = df_chain.copy()
    df_display["bsmPrice"] = bsm_price(S, df_display["strike"].values, T, r, sigma, option_type, q)
    df_display["mispricing"] = df_display["bsmPrice"] - df_display["midPrice"]
    st.dataframe(
        df_display[
            ["contractSymbol", "strike", "bid", "ask", "midPrice", "bsmPrice", "mispricing", "impliedVolatility", "volume", "openInterest"]
        ],
        use_container_width=True,
        hide_index=True,
    )
