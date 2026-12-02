"""
Pruebas unitarias para el motor Black-Scholes-Merton.
Verifica la paridad Put-Call y propiedades fundamentales de las Griegas.
"""

import numpy as np
from src.bsm_engine import bsm_greeks, bsm_price


def test_put_call_parity():
    S, K, T, r, sigma, q = 150.0, 145.0, 0.5, 0.045, 0.25, 0.01
    call = bsm_price(S, K, T, r, sigma, "call", q)
    put = bsm_price(S, K, T, r, sigma, "put", q)

    lhs = call - put
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert np.isclose(lhs, rhs, atol=1e-6)


def test_greeks_signs_and_bounds():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    call_g = bsm_greeks(S, K, T, r, sigma, "call")
    put_g = bsm_greeks(S, K, T, r, sigma, "put")

    assert 0.0 < call_g["delta"] < 1.0
    assert -1.0 < put_g["delta"] < 0.0
    assert np.isclose(call_g["gamma"], put_g["gamma"], atol=1e-8)
    assert call_g["gamma"] > 0
    assert call_g["vega"] > 0
