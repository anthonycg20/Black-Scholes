"""
Motor cuantitativo Black-Scholes-Merton (BSM) vectorizado.
Soporta dividendos continuos (q), cálculo de las 5 Griegas analíticas
y resolución de Volatilidad Implícita.
"""

from typing import Dict, Union
import numpy as np
from scipy.stats import norm

ArrayLike = Union[float, np.ndarray]


def _d1_d2(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: float, sigma: ArrayLike, q: float = 0.0):
    """Calcula d1 y d2 de forma segura evitando divisiones por cero."""
    T_safe = np.maximum(T, 1e-8)
    sigma_safe = np.maximum(sigma, 1e-8)
    sqrt_T = np.sqrt(T_safe)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma_safe ** 2) * T_safe) / (sigma_safe * sqrt_T)
    d2 = d1 - sigma_safe * sqrt_T
    return d1, d2, T_safe, sigma_safe, sqrt_T


def bsm_price(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: float,
    sigma: ArrayLike,
    option_type: str = "call",
    q: float = 0.0,
) -> ArrayLike:
    """Calcula el precio teórico Call o Put bajo Black-Scholes-Merton."""
    d1, d2, T_safe, _, _ = _d1_d2(S, K, T, r, sigma, q)
    opt = option_type.lower()

    if opt == "call":
        price = S * np.exp(-q * T_safe) * norm.cdf(d1) - K * np.exp(-r * T_safe) * norm.cdf(d2)
    elif opt == "put":
        price = K * np.exp(-r * T_safe) * norm.cdf(-d2) - S * np.exp(-q * T_safe) * norm.cdf(-d1)
    else:
        raise ValueError("option_type debe ser 'call' o 'put'.")
    return price


def bsm_greeks(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: float,
    sigma: ArrayLike,
    option_type: str = "call",
    q: float = 0.0,
) -> Dict[str, ArrayLike]:
    """
    Calcula las Griegas analíticas de forma vectorizada:
    - Delta: cambio por $1 en S
    - Gamma: cambio en Delta por $1 en S
    - Vega: cambio por cada 1% (0.01) en volatilidad
    - Theta: decaimiento diario (anual / 365)
    - Rho: cambio por cada 1% (0.01) en tasa libre de riesgo
    """
    d1, d2, T_safe, sigma_safe, sqrt_T = _d1_d2(S, K, T, r, sigma, q)
    pdf_d1 = norm.pdf(d1)
    disc_q = np.exp(-q * T_safe)
    disc_r = np.exp(-r * T_safe)
    opt = option_type.lower()

    gamma = (disc_q * pdf_d1) / (S * sigma_safe * sqrt_T)
    vega = (S * disc_q * pdf_d1 * sqrt_T) / 100.0

    if opt == "call":
        delta = disc_q * norm.cdf(d1)
        theta_annual = (
            -(S * disc_q * pdf_d1 * sigma_safe) / (2 * sqrt_T)
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = (K * T_safe * disc_r * norm.cdf(d2)) / 100.0
    elif opt == "put":
        delta = disc_q * (norm.cdf(d1) - 1.0)
        theta_annual = (
            -(S * disc_q * pdf_d1 * sigma_safe) / (2 * sqrt_T)
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = (-K * T_safe * disc_r * norm.cdf(-d2)) / 100.0
    else:
        raise ValueError("option_type debe ser 'call' o 'put'.")

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta_annual / 365.0,
        "rho": rho,
    }
