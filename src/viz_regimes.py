"""Graphiques Plotly pour les régimes (utilisés par le notebook et la page Streamlit)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ["#2E86AB", "#F6AE2D", "#D1495B", "#6A4C93", "#3D9970"]


def _name(r, labels):
    return labels[r] if labels and r < len(labels) else f"régime {r}"


def fig_regimes_on_series(series: pd.Series, regimes: pd.Series, labels=None, title="Régimes dans le temps"):
    """Série (prix, volatilité...) en gris, points colorés par régime."""
    s = series.reindex(regimes.index).dropna()
    fig = go.Figure(go.Scattergl(x=s.index, y=s.values, mode="lines", line=dict(color="#BBBBBB", width=1),
                                 name=series.name or "série", hoverinfo="skip"))
    for r in sorted(regimes.dropna().unique()):
        sel = s[regimes.reindex(s.index) == r]
        fig.add_trace(go.Scattergl(x=sel.index, y=sel.values, mode="markers", marker=dict(size=3, color=PALETTE[int(r) % len(PALETTE)]),
                                   name=_name(int(r), labels)))
    fig.update_layout(title=title, height=420, margin=dict(l=10, r=10, t=50, b=10), legend_title="Régime")
    return fig


def fig_profiles(profiles: pd.DataFrame, cols, title="Profil moyen de chaque régime"):
    """Barres par variable (moyenne de chaque régime)."""
    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=[c for c in cols])
    for j, c in enumerate(cols, start=1):
        fig.add_trace(go.Bar(x=profiles["label"], y=profiles[f"{c}_mean"],
                             marker_color=[PALETTE[int(r) % len(PALETTE)] for r in profiles["regime"]],
                             showlegend=False), row=1, col=j)
    fig.update_layout(title=title, height=340, margin=dict(l=10, r=10, t=60, b=10))
    return fig


def fig_k_selection(table: pd.DataFrame, y: str, color=None, title=""):
    fig = px.line(table, x="k", y=y, color=color, markers=True, title=title)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_contingency(ct: pd.DataFrame, title="K-Means (lignes) vs GMM (colonnes) : nombre de jours"):
    fig = px.imshow(ct.values, x=[f"GMM {c}" for c in ct.columns], y=[f"K-Means {i}" for i in ct.index],
                    text_auto=True, color_continuous_scale="Blues", title=title)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_proba_area(proba: pd.DataFrame, labels=None, title="Probabilités d'appartenance (GMM)"):
    fig = go.Figure()
    for i, c in enumerate(proba.columns):
        fig.add_trace(go.Scatter(x=proba.index, y=proba[c], stackgroup="one", mode="none",
                                 fillcolor=PALETTE[i % len(PALETTE)], name=_name(i, labels)))
    fig.update_layout(title=title, height=320, yaxis_range=[0, 1], margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_bar(df: pd.DataFrame, x: str, y: str, title="", error_y=None):
    fig = px.bar(df, x=x, y=y, error_y=error_y, title=title)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
    return fig
