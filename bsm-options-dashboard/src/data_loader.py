"""
Módulo de ingesta y limpieza de datos de mercado usando yfinance,
con respaldo automático realista cuando Yahoo Finance bloquea IPs en la nube.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import yfinance as yf
from src.bsm_engine import bsm_price

FALLBACK_TICKERS = {
    "SPY": {"name": "SPDR S&P 500 ETF Trust", "spot": 595.0, "vol": 0.16, "div": 0.012},
    "AAPL": {"name": "Apple Inc.", "spot": 235.0, "vol": 0.24, "div": 0.004},
    "NVDA": {"name": "NVIDIA Corporation", "spot": 140.0, "vol": 0.45, "div": 0.0003},
    "MSFT": {"name": "Microsoft Corporation", "spot": 430.0, "vol": 0.22, "div": 0.007},
    "TSLA": {"name": "Tesla, Inc.", "spot": 340.0, "vol": 0.55, "div": 0.0},
    "KO": {"name": "The Coca-Cola Company", "spot": 63.0, "vol": 0.15, "div": 0.031},
    "QQQ": {"name": "Invesco QQQ Trust", "spot": 510.0, "vol": 0.20, "div": 0.006},
}


def _default_expirations() -> List[str]:
    today = datetime.now().date()
    days_list = [7, 14, 30, 45, 60, 90, 180]
    return [(today + timedelta(days=d)).strftime("%Y-%m-%d") for d in days_list]


def get_risk_free_rate(default: float = 0.043) -> float:
    """Obtiene la tasa libre de riesgo desde el bono del Tesoro a 13 semanas (^IRX)."""
    try:
        irx = yf.Ticker("^IRX").history(period="5d")
        if not irx.empty:
            return float(irx["Close"].iloc[-1]) / 100.0
    except Exception:
        pass
    return default


def get_stock_snapshot(ticker_symbol: str) -> Dict:
    """Descarga precio spot, volatilidad histórica, dividend yield y vencimientos."""
    sym = ticker_symbol.upper().strip()
    ticker = yf.Ticker(sym)

    spot = None
    hist_vol = 0.25
    name = sym
    div_yield = 0.0
    valid_expirations: List[str] = []
    simulated_market = False

    try:
        hist = ticker.history(period="1y")
        if not hist.empty:
            spot = float(hist["Close"].iloc[-1])
            log_returns = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
            if len(log_returns) > 5:
                hist_vol = float(log_returns.std() * np.sqrt(252))
    except Exception:
        pass

    try:
        info = ticker.info or {}
        name = info.get("shortName", sym)
        raw_div = float(info.get("dividendYield") or 0.0)
        div_yield = raw_div / 100.0 if raw_div > 0.5 else raw_div
    except Exception:
        pass

    try:
        today = datetime.now().date()
        for exp in ticker.options:
            exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
            if (exp_date - today).days > 0:
                valid_expirations.append(exp)
    except Exception:
        valid_expirations = []

    # Respaldo si Yahoo Finance bloquea la consulta desde el servidor cloud
    if spot is None:
        preset = FALLBACK_TICKERS.get(sym, {"name": f"{sym} (Simulado)", "spot": 150.0, "vol": 0.28, "div": 0.01})
        spot = preset["spot"]
        hist_vol = preset["vol"]
        name = preset["name"]
        div_yield = preset["div"]
        simulated_market = True

    if not valid_expirations:
        valid_expirations = _default_expirations()
        simulated_market = True

    return {
        "symbol": sym,
        "name": name,
        "spot": spot,
        "hist_vol": hist_vol,
        "dividend_yield": div_yield,
        "expirations": valid_expirations,
        "simulated_market": simulated_market,
    }


def _generate_synthetic_chain(
    sym: str,
    spot: float,
    base_vol: float,
    div_yield: float,
    expiration: str,
    option_type: str,
    T: float,
) -> pd.DataFrame:
    """Genera una cadena de opciones sintética realista con Volatility Smile/Skew."""
    step = 5.0 if spot >= 250 else (2.5 if spot >= 80 else 1.0)
    center = round(spot / step) * step
    strikes = np.arange(center - 12 * step, center + 13 * step, step)
    strikes = strikes[strikes > 0]

    # Volatility skew realista: puts OTM tienen mayor volatilidad implícita
    moneyness = np.log(strikes / spot)
    iv_curve = np.clip(base_vol + 0.25 * (moneyness ** 2) - 0.12 * moneyness, 0.08, 1.50)

    r_est = 0.043
    theo_prices = bsm_price(spot, strikes, T, r_est, iv_curve, option_type=option_type, q=div_yield)
    mid_prices = np.maximum(np.round(theo_prices, 2), 0.05)
    spread = np.maximum(np.round(mid_prices * 0.03, 2), 0.02)

    opt_code = "C" if option_type.lower() == "call" else "P"
    exp_compact = expiration.replace("-", "")[2:]

    df = pd.DataFrame(
        {
            "contractSymbol": [f"{sym}{exp_compact}{opt_code}{int(k * 1000):08d}" for k in strikes],
            "strike": strikes,
            "bid": np.maximum(np.round(mid_prices - spread / 2, 2), 0.01),
            "ask": np.round(mid_prices + spread / 2, 2),
            "lastPrice": mid_prices,
            "midPrice": mid_prices,
            "priceSource": "Cadena Simulada (Yahoo bloqueado en nube)",
            "impliedVolatility": np.round(iv_curve, 4),
            "volume": np.random.RandomState(42).randint(50, 2500, size=len(strikes)),
            "openInterest": np.random.RandomState(7).randint(200, 15000, size=len(strikes)),
            "inTheMoney": (strikes < spot) if option_type.lower() == "call" else (strikes > spot),
        }
    )
    return df


def get_option_chain(
    ticker_symbol: str,
    expiration: str,
    option_type: str = "call",
    spot: float = 150.0,
    base_vol: float = 0.25,
    div_yield: float = 0.0,
    force_synthetic: bool = False,
) -> Tuple[pd.DataFrame, float]:
    """Descarga la cadena de opciones limpia o genera respaldo sintético si falla Yahoo."""
    sym = ticker_symbol.upper().strip()
    exp_date = datetime.strptime(expiration, "%Y-%m-%d").date()
    days_to_exp = max((exp_date - datetime.now().date()).days, 1)
    T = days_to_exp / 365.0

    if not force_synthetic:
        try:
            ticker = yf.Ticker(sym)
            chain = ticker.option_chain(expiration)
            df = chain.calls.copy() if option_type.lower() == "call" else chain.puts.copy()

            if not df.empty:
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
        except Exception:
            pass

    df_synth = _generate_synthetic_chain(sym, spot, base_vol, div_yield, expiration, option_type, T)
    return df_synth, T
