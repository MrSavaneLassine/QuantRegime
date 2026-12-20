"""Page « Robustesse » : un paramètre change à la fois autour du scénario de référence."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import get_path, load_config
from src.strategies import COLORS, NAMES

st.set_page_config(page_title="Robustesse", layout="wide")
st.title("Robustesse : la conclusion dépend-elle de nos choix ?")
st.caption("Écart entre chaque stratégie et sa baseline à exposition égale. À droite de 0, la stratégie fait mieux. "
           "Ces tests sont descriptifs : ils n'ont servi à régler aucun paramètre.")

OUT = get_path(load_config(), "outputs_dir")
SUFFIX = "" if (OUT / "robustness_gaps.csv").exists() else "_dev"
try:
    gaps = pd.read_csv(OUT / f"robustness_gaps{SUFFIX}.csv")
    sub = pd.read_csv(OUT / f"subperiods{SUFFIX}.csv")
except FileNotFoundError:
    st.error("Fichiers introuvables. Lancer d'abord : `python scripts/run_all.py --final`")
    st.stop()

MODELS = {"kmeans": "K-Means", "gmm": "GMM"}
PERIODS = {n: p for n, p in (("Test final", "test"), ("Développement", "dev")) if p in set(gaps["period"])}
MEASURES = {"Écart de Sharpe": "sharpe_gap", "Écart de drawdown maximal": "drawdown_gap"}
period = PERIODS[st.sidebar.radio("Période", list(PERIODS))]
measure = MEASURES[st.sidebar.radio("Mesure", list(MEASURES))]
fmt = "+.2f" if measure == "sharpe_gap" else "+.1%"
g = gaps[(gaps["period"] == period) & (gaps["axis"] != "référence")]

cols = st.columns(2)
for col, (m, name) in zip(cols, MODELS.items()):
    v = g[(g["model"] == m) & ~g["reference"]]
    col.metric(f"{name} : variantes où la stratégie fait mieux", f"{(v[measure] > 0).sum()} sur {len(v)}")

tab1, tab2, tab3 = st.tabs(["Toutes les variantes", "Un paramètre", "Sous-périodes"])
with tab1:
    d = g[~g["reference"]]
    order = (d["axis"] + " : " + d["variant"]).drop_duplicates().tolist()[::-1]
    fig = go.Figure()
    for m, name in MODELS.items():
        x = d[d["model"] == m]
        fig.add_trace(go.Scatter(x=x[measure], y=x["axis"] + " : " + x["variant"], mode="markers", name=name,
                                 marker=dict(size=10, color=COLORS[f"strat_{m}"], symbol="circle" if m == "kmeans" else "diamond"),
                                 hovertemplate="%{y}<br>%{x:" + fmt + "}<extra>" + name + "</extra>"))
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(height=720, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.04),
                      yaxis=dict(categoryorder="array", categoryarray=order), xaxis_tickformat=fmt)
    st.plotly_chart(fig, width="stretch")
with tab2:
    axis = st.selectbox("Paramètre", g["axis"].drop_duplicates().tolist())
    x = g[g["axis"] == axis]
    t = x.assign(model=x["model"].map(MODELS), reference=x["reference"].map({True: "oui", False: ""}))[
        ["variant", "reference", "model", "sharpe", "sharpe_expo", "sharpe_gap", "max_drawdown", "drawdown_gap", "turnover_annual"]]
    t.columns = ["Variante", "Scénario de référence", "Modèle", "Sharpe", "Sharpe exposition égale", "Écart de Sharpe",
                 "Drawdown max", "Écart de drawdown", "Turnover annuel"]
    st.dataframe(t.style.format({"Sharpe": "{:.2f}", "Sharpe exposition égale": "{:.2f}", "Écart de Sharpe": "{:+.2f}",
                                 "Drawdown max": "{:.1%}", "Écart de drawdown": "{:+.1%}", "Turnover annuel": "{:.2f}"}),
                 hide_index=True, width="stretch")
with tab3:
    col = "sharpe" if measure == "sharpe_gap" else "max_drawdown"
    s = sub.pivot(index="period", columns="strategy", values=col)
    fig = go.Figure([go.Bar(x=s.index, y=s[f"strat_{m}"] - s[f"expo_{m}"], name=name, marker_color=COLORS[f"strat_{m}"],
                            hovertemplate="%{x}<br>%{y:" + fmt + "}<extra>" + name + "</extra>") for m, name in MODELS.items()])
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=fmt, xaxis_type="category",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.caption("2021-2022 et 2023-2025 appartiennent au test final. L'avantage se concentre sur 2006-2009 : "
               "il repose sur un seul épisode, la crise de 2008.")
    st.dataframe(s.rename(columns=NAMES).style.format("{:.2f}" if col == "sharpe" else "{:.1%}"))
