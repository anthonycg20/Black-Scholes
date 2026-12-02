"""
Gráficos interactivos con Plotly:
- Superficie 3D y Mapa de Calor 2D para las Griegas
- Comparación en vivo BSM vs Mercado
- Volatility Smile / Skew
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from src.bsm_engine import bsm_greeks


def plot_greek_surface(
    S_spot: float,
    K: float,
    T_max: float,
    r: float,
    sigma: float,
    option_type: str,
    greek_name: str,
    q: float = 0.0,
    chart_mode: str = "3D Surface",
) -> go.Figure:
    """Genera una superficie 3D o un mapa de calor 2D de una Griega vs Precio Spot y Tiempo."""
    s_grid = np.linspace(S_spot * 0.80, S_spot * 1.20, 45)
    t_grid = np.linspace(max(1 / 365.0, T_max * 0.05), max(T_max, 2 / 365.0), 40)
    S_mesh, T_mesh = np.meshgrid(s_grid, t_grid)

    greeks = bsm_greeks(S_mesh, K, T_mesh, r, sigma, option_type=option_type, q=q)
    Z = greeks[greek_name.lower()]
    t_days = t_grid * 365.0

    title = f"{greek_name.capitalize()} ({option_type.upper()}) — Strike ${K:.2f}"

    if chart_mode == "3D Surface":
        fig = go.Figure(
            data=[
                go.Surface(
                    x=s_grid,
                    y=t_days,
                    z=Z,
                    colorscale="Viridis",
                    colorbar=dict(title=greek_name.capitalize()),
                )
            ]
        )
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title="Precio Spot ($)",
                yaxis_title="Días al Vencimiento",
                zaxis_title=greek_name.capitalize(),
            ),
            height=520,
            margin=dict(l=0, r=0, b=0, t=40),
        )
    else:
        fig = go.Figure(
            data=go.Heatmap(
                x=np.round(s_grid, 2),
                y=np.round(t_days, 1),
                z=Z,
                colorscale="Viridis",
                colorbar=dict(title=greek_name.capitalize()),
            )
        )
        fig.add_vline(x=S_spot, line_dash="dash", line_color="white", annotation_text="Spot")
        fig.update_layout(
            title=title,
            xaxis_title="Precio Spot ($)",
            yaxis_title="Días al Vencimiento",
            height=480,
            margin=dict(l=20, r=20, b=40, t=45),
        )

    return fig


def plot_bsm_vs_market(df_chain: pd.DataFrame, S_spot: float, option_type: str) -> go.Figure:
    """Compara el precio teórico BSM contra el precio de mercado a lo largo de los strikes."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df_chain["strike"],
            y=df_chain["bsmPrice"],
            mode="lines+markers",
            name="Precio Teórico (BSM)",
            line=dict(color="#00CC96", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_chain["strike"],
            y=df_chain["midPrice"],
            mode="markers",
            name="Precio Mercado (Mid/Last)",
            marker=dict(color="#EF553B", size=8, symbol="diamond"),
        )
    )

    fig.add_vline(x=S_spot, line_dash="dot", line_color="#636EFA", annotation_text=f"Spot ${S_spot:.2f}")
    fig.update_layout(
        title=f"BSM Teórico vs Mercado Real ({option_type.upper()})",
        xaxis_title="Strike ($)",
        yaxis_title="Prima de la Opción ($)",
        hovermode="x unified",
        height=440,
    )
    return fig


def plot_volatility_smile(df_chain: pd.DataFrame, S_spot: float) -> go.Figure:
    """Grafica el Volatility Smile / Skew reportado por el mercado."""
    df_iv = df_chain[df_chain["impliedVolatility"] > 0.001].copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_iv["strike"],
            y=df_iv["impliedVolatility"] * 100.0,
            mode="lines+markers",
            name="Implied Volatility (%)",
            line=dict(color="#AB63FA", width=2.5),
        )
    )
    fig.add_vline(x=S_spot, line_dash="dot", line_color="#636EFA", annotation_text=f"Spot ${S_spot:.2f}")
    fig.update_layout(
        title="Volatility Smile / Skew del Mercado",
        xaxis_title="Strike ($)",
        yaxis_title="Volatilidad Implícita (%)",
        hovermode="x unified",
        height=400,
    )
    return fig
