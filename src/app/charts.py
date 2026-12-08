"""Graphiques Plotly de l'application D07 (titres et unités toujours indiqués)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TEAL, CORAL, NAVY, GREY, SAND = "#1f7a8c", "#e4572e", "#1b2a33", "#9e9e9e", "#f2a541"
PALETTE = [TEAL, CORAL, NAVY, SAND, "#7fb7be", "#4e6e58", "#8e6c8a", GREY]
SPLIT_COLORS = {"train": "rgba(31,122,140,0.06)", "validation": "rgba(242,165,65,0.10)",
                "test": "rgba(228,87,46,0.08)", "paper": "rgba(27,42,51,0.10)"}


def _layout(fig: go.Figure, title: str, height: int = 420, y_title: str = "") -> go.Figure:
    fig.update_layout(title=dict(text=title, y=0.98, yanchor="top"), height=height, margin=dict(l=10, r=10, t=95, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0), hovermode="x unified",
                      template="plotly_white")
    if y_title:
        fig.update_yaxes(title_text=y_title)
    return fig


def shade_splits(fig: go.Figure, bounds: dict, start, end, row=None, col=None) -> go.Figure:
    for name, (a, b) in bounds.items():
        if name not in SPLIT_COLORS:
            continue
        a, b = max(a, pd.Timestamp(start)), min(b or pd.Timestamp(end), pd.Timestamp(end))
        if a < b:
            fig.add_vrect(x0=a, x1=b, fillcolor=SPLIT_COLORS[name], line_width=0, layer="below",
                          annotation_text=name, annotation_position="top left", row=row, col=col)
    return fig


def price_volume(x: pd.DataFrame, ticker: str, bounds: dict) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.5, 0.2, 0.3], vertical_spacing=0.04,
                        subplot_titles=("Prix (USD)", "Volume (parts)", "Rendement log ajusté (%)"))
    fig.add_trace(go.Scatter(x=x.index, y=x["close"], name="Clôture", line=dict(color=NAVY, width=1.2)), 1, 1)
    fig.add_trace(go.Scatter(x=x.index, y=x["adj_close"], name="Clôture ajustée (dividendes)",
                             line=dict(color=TEAL, width=1.2)), 1, 1)
    fig.add_trace(go.Bar(x=x.index, y=x["volume"], name="Volume", marker_color=GREY), 2, 1)
    fig.add_trace(go.Bar(x=x.index, y=x["rendement_%"], name="Rendement", marker_color=TEAL), 3, 1)
    shade_splits(fig, bounds, x.index.min(), x.index.max(), row=1, col=1)
    return _layout(fig, f"{ticker} : prix, volume et rendements quotidiens", height=640)


def cumulative(frames: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for i, (k, x) in enumerate(frames.items()):
        fig.add_trace(go.Scatter(x=x.index, y=x["cumul_%"], name=k, line=dict(color=PALETTE[i], width=1.5)))
    return _layout(fig, "Performance cumulée sur la période (dividendes réinvestis)", 360, "Rendement cumulé (%)")


def forecast_vs_actual(frame: pd.DataFrame, cols: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=frame.index, y=100 * frame["y"], name="Rendement réalisé", marker_color="#d0d7da"))
    for i, c in enumerate(cols):
        fig.add_trace(go.Scatter(x=frame.index, y=100 * frame[c], name=c, line=dict(color=PALETTE[i % 8], width=1.4)))
    return _layout(fig, title, 400, "Rendement (%)")


def cumulative_errors(frame: pd.DataFrame, cols: list[str], bench: str = "zero") -> go.Figure:
    """Somme cumulée de (erreur² référence − erreur² modèle) : monte quand le modèle fait mieux."""
    fig = go.Figure()
    e0 = (frame["y"] - frame[bench]) ** 2
    for i, c in enumerate(cols):
        gain = (e0 - (frame["y"] - frame[c]) ** 2).cumsum() * 1e4
        fig.add_trace(go.Scatter(x=frame.index, y=gain, name=c, line=dict(color=PALETTE[i % 8], width=1.4)))
    fig.add_hline(y=0, line_color="black", line_width=0.7)
    return _layout(fig, "Gain cumulé d'erreur quadratique face à la marche aléatoire (au-dessus de 0 = mieux)",
                   380, "Σ (e²₀ − e²) × 10⁴")


def residuals(frame: pd.DataFrame, col: str) -> go.Figure:
    e = 100 * (frame["y"] - frame[col])
    fig = make_subplots(rows=1, cols=2, column_widths=[0.65, 0.35],
                        subplot_titles=("Erreur de prévision dans le temps (%)", "Distribution des erreurs (%)"))
    fig.add_trace(go.Scatter(x=frame.index, y=e, mode="lines", name="erreur", line=dict(color=TEAL, width=1)), 1, 1)
    fig.add_trace(go.Histogram(x=e, nbinsx=50, name="histogramme", marker_color=TEAL), 1, 2)
    fig.update_layout(showlegend=False)
    return _layout(fig, f"Résidus hors échantillon : {col}", 340)


def ratio_bars(metrics: pd.DataFrame, title: str) -> go.Figure:
    m = metrics.sort_values("ratio_RMSE_zero")
    colors = [TEAL if v < 1 else CORAL for v in m["ratio_RMSE_zero"]]
    fig = go.Figure(go.Bar(x=m["ratio_RMSE_zero"], y=m.index, orientation="h", marker_color=colors,
                           text=[f"{v:.4f}" for v in m["ratio_RMSE_zero"]], textposition="outside"))
    fig.add_vline(x=1, line_color="black", line_width=1)
    lo, hi = m["ratio_RMSE_zero"].min(), m["ratio_RMSE_zero"].max()
    fig.update_xaxes(range=[min(lo, 1) - 0.02, max(hi, 1) + 0.03], title_text="RMSE / RMSE marche aléatoire (< 1 : mieux)")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, 60 + 34 * len(m))


def volatility(risk: pd.DataFrame, models: dict[str, str]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=risk.index, y=risk["r_%"].abs(), name="|r| réalisé (%)", marker_color="#d0d7da"))
    for i, (col, label) in enumerate(models.items()):
        fig.add_trace(go.Scatter(x=risk.index, y=risk[col], name=label, line=dict(color=PALETTE[i], width=1.4)))
    return _layout(fig, "Volatilité conditionnelle prévue la veille (σ, % par séance) et ampleur réalisée", 400, "% par séance")


def var_backtest(risk: pd.DataFrame, prefix: str, level: str, label: str) -> go.Figure:
    var, es, r = risk[f"{prefix}_VaR{level}"], risk[f"{prefix}_ES{level}"], risk["r_%"]
    hit = r < -var
    fig = go.Figure()
    fig.add_trace(go.Bar(x=r.index, y=r, name="Rendement réalisé (%)", marker_color="#c5d3d6"))
    fig.add_trace(go.Scatter(x=r.index, y=-var, name=f"−VaR{level}", line=dict(color=TEAL, width=1.4)))
    fig.add_trace(go.Scatter(x=r.index, y=-es, name=f"−ES{level}", line=dict(color=NAVY, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=r.index[hit], y=r[hit], mode="markers", name=f"Dépassements ({int(hit.sum())})",
                             marker=dict(color=CORAL, size=8, symbol="x")))
    return _layout(fig, f"{label} : VaR et ES à {level} % prévues la veille, et dépassements", 420, "Rendement (%)")


def exposure(risk: pd.DataFrame, col: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=risk.index, y=100 * risk[col], fill="tozeroy", line=dict(color=TEAL, width=1.2),
                               name="Exposition max"))
    fig.update_yaxes(range=[0, 105])
    return _layout(fig, "Contrainte de position : exposition maximale telle que VaR99 ≤ 2 % du capital", 320,
                   "% du capital")


def equity(curves: dict[str, pd.Series], highlight: str | None = None, capital: float = 100_000) -> go.Figure:
    fig = go.Figure()
    for i, (k, v) in enumerate(curves.items()):
        width = 2.6 if k == highlight else 1.4
        fig.add_trace(go.Scatter(x=v.index, y=v, name=k, line=dict(color=PALETTE[i % 8], width=width)))
    fig.add_hline(y=capital, line_dash="dot", line_color="black", line_width=0.7)
    return _layout(fig, "Courbe de capital, nette de frais et de glissement", 420, "Valeur du portefeuille (USD)")


def drawdown(curves: dict[str, pd.Series]) -> go.Figure:
    fig = go.Figure()
    for i, (k, v) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=v.index, y=100 * (v / v.cummax() - 1), name=k, line=dict(color=PALETTE[i % 8], width=1.3)))
    return _layout(fig, "Drawdown : baisse depuis le dernier sommet", 320, "%")


def signal_chart(sig: pd.DataFrame, theta: float) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06,
                        subplot_titles=("Rendement prévu r̂ (%) et seuils ±θ", "Poids cible (% du capital)"))
    fig.add_trace(go.Scatter(x=sig.index, y=100 * sig["signal"], name="r̂", line=dict(color=TEAL, width=1.2)), 1, 1)
    for s in (1, -1):
        fig.add_hline(y=100 * s * theta, line_dash="dash", line_color=CORAL, line_width=1, row=1, col=1)
    fig.add_trace(go.Scatter(x=sig.index, y=100 * sig["target"], name="poids cible", fill="tozeroy",
                             line=dict(color=NAVY, width=1), line_shape="hv"), 2, 1)
    fig.update_yaxes(range=[0, 105], row=2, col=1)
    return _layout(fig, "Signaux datés : prévision, seuil et position décidée", 520)


def paper_equity(curves: pd.DataFrame, capital: float = 100_000) -> go.Figure:
    """Portefeuille fictif face au buy-and-hold, séance par séance (marqueurs : peu de points)."""
    fig = go.Figure()
    for i, k in enumerate(curves.columns):
        fig.add_trace(go.Scatter(x=curves.index, y=curves[k], name=k, mode="lines+markers",
                                 line=dict(color=[NAVY, TEAL][i % 2], width=2.4 if i == 0 else 1.4)))
    fig.add_hline(y=capital, line_dash="dot", line_color="black", line_width=0.7)
    fig.update_xaxes(tickformat="%d/%m", dtick=86_400_000, rangebreaks=[dict(bounds=["sat", "mon"])])  # sans week-ends
    return _layout(fig, "Paper trading : valeur du portefeuille fictif et buy-and-hold XLV (avant frais)", 380,
                   "Valeur (USD)")
