"""
Módulo de ingesta y limpieza de datos de mercado usando yfinance.
"""

from datetime import datetime
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import yfinance as yf


def get_risk_free_rate(default: float = 0.045) -> float:
    """Obtiene la tasa libre de riesgo desde el bono del Tesoro a 13 semanas (^IRX)."""
    try:
        irx = yf.Ticker("^IRX").history(period="5d")
        if not irx.empty:
            return float(irx["Close"].iloc[-1]) / 100.0
    except Exception:
        pass
    return default


def get_stock_snapshot(ticker_symbol: str) -> Dict:
    """Descarga precio spot, volatilidad histórica (252d), dividend yield y vencimientos."""
    ticker = yf.Ticker(ticker_symbol.upper().strip())
    hist = ticker.history(period="1y")

    if hist.empty:
        raise ValueError(f"No se encontraron datos de mercado para el ticker '{ticker_symbol}'.")

    spot = float(hist["Close"].iloc[-1])
    log_returns = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
    hist_vol = float(log_returns.std() * np.sqrt(252)) if len(log_returns) > 5 else 0.25

    info = {}
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    div_yield = float(info.get("dividendYield") or 0.0)
    # yfinance a veces retorna dividendYield en porcentaje (> 1) o decimal
    if div_yield > 0.5:
        div_yield = div_yield / 100.0

    # Filtrar vencimientos futuros válidos (T > 0)
    today = datetime.now().date()
    valid_expirations: List[str] = []
    for exp in ticker.options:
        exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
        if (exp_date - today).days > 0:
            valid_expirations.append(exp)

    return {
        "symbol": ticker_symbol.upper().strip(),
        "name": info.get("shortName", ticker_symbol.upper().strip()),
        "spot": spot,
        "hist_vol": hist_vol,
        "dividend_yield": div_yield,
        "expirations": valid_expirations,
    }


def get_option_chain(ticker_symbol: str, expiration: str, option_type: str = "call") -> Tuple[pd.DataFrame, float]:
    """Descarga la cadena de opciones limpia y calcula el tiempo al vencimiento T en años."""
    ticker = yf.Ticker(ticker_symbol.upper().strip())
    chain = ticker.option_chain(expiration)
    df = chain.calls.copy() if option_type.lower() == "call" else chain.puts.copy()

    exp_date = datetime.strptime(expiration, "%Y-%m-%d").date()
    days_to_exp = max((exp_date - datetime.now().date()).days, 1)
    T = days_to_exp / 365.0

    # Calcular Mid-Price con respaldo en lastPrice cuando Bid o Ask es 0
    df["midPrice"] = np.where(
        (df["bid"] > 0) & (df["ask"] > 0),
        (df["bid"] + df["ask"]) / 2.0,
        df["lastPrice"],
    )
    df["priceSource"] = np.where(
        (df["bid"] > 0) & (df["ask"] > 0),
        "Mid (Bid/Ask)",
        "Last Price (fallback)",
    )

    cols = [
        "contractSymbol",
        "strike",
        "bid",
        "ask",
        "lastPrice",
        "midPrice",
        "priceSource",
        "impliedVolatility",
        "volume",
        "openInterest",
        "inTheMoney",
    ]
    existing_cols = [c for c in cols if c in df.columns]
    return df[existing_cols].sort_values("strike").reset_index(drop=True), T
