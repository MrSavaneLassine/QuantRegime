"""Page 1 du dashboard : exploration des données (prix, rendements, corrélations, variables)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import explore as ex
from src.config import get_path, load_config
from src.split import describe_split

st.set_page_config(page_title="Données", layout="wide")

COLORS = {"SPY": "#1f77b4", "IEF": "#2ca02c", "SHY": "#ff7f0e"}


@st.cache_data
def load_data():
    cfg = load_config()
    processed = get_path(cfg, "processed_dir")
    prices = pd.read_parquet(processed / "prices.parquet")
    feats = pd.read_parquet(processed / "features.parquet")
    return cfg, prices, feats


def add_episodes(fig, episodes, row=None, label=True):
    """Bandes grises sur les épisodes de stress."""
    for name, (a, b) in episodes.items():
        kwargs = dict(x0=a, x1=b, fillcolor="grey", opacity=0.18, line_width=0)
        if label:
            kwargs.update(annotation_text=name, annotation_position="top left",
                          annotation_font_size=10)
        if row is None:
            fig.add_vrect(**kwargs)
        else:
            fig.add_vrect(row=row, col=1, **kwargs)


def add_split_lines(fig, cfg, include_test, row=None):
    marks = [(cfg["split"]["train_end"], "fin train")]
    marks.append((cfg["split"]["val_end"], "fin validation"))
    for date, text in marks:
        if not include_test and text == "fin validation":
            continue
        kwargs = dict(x=date, line_dash="dot", line_color="black", opacity=0.5)
        if row is None:
            fig.add_vline(annotation_text=text, annotation_position="bottom right",
                          annotation_font_size=10, **kwargs)
        else:
            fig.add_vline(row=row, col=1, **kwargs)


# --------------------------------------------------------------------------- données
st.title("Données")
st.caption("Description historique des données. Ce n'est pas un conseil en investissement.")

try:
    cfg, prices_all, feats_all = load_data()
except FileNotFoundError:
    st.error("Fichiers introuvables dans data/processed/. Lance d'abord : `python scripts/run_data.py`")
    st.stop()

td = cfg["features"]["trading_days"]
risky = cfg["data"]["tickers_risky"]
risky = risky[0] if isinstance(risky, (list, tuple)) else risky

st.sidebar.header("Options")
tickers = st.sidebar.multiselect("ETF affichés", list(prices_all.columns), default=list(prices_all.columns))
include_test = st.sidebar.checkbox("Inclure la période de test (description seulement)", value=False)
st.sidebar.caption(
    "Par défaut, seuls le train et la validation sont affichés. "
    "Le test final ne sert à régler aucun paramètre : il n'est montré qu'à titre descriptif."
)
if not tickers:
    st.warning("Sélectionne au moins un ETF.")
    st.stop()

prices = ex.select_period(prices_all, cfg, include_test)[tickers]
feats = ex.select_period(feats_all, cfg, include_test)
returns = prices.pct_change().dropna()
episodes = ex.available_episodes(cfg, include_test)

c1, c2, c3 = st.columns(3)
c1.metric("Période affichée", f"{prices.index[0].year} - {prices.index[-1].year}")
c2.metric("Jours de bourse", f"{len(prices):,}".replace(",", " "))
c3.metric("ETF", ", ".join(tickers))

with st.expander("Découpage chronologique"):
    st.dataframe(describe_split(feats_all, cfg), hide_index=True)
    st.caption(
        "Découpage fixé avant tout résultat, sans mélange aléatoire. "
        "Les jours indiqués sont ceux des variables, après suppression du warm-up (252 jours)."
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Prix", "Rendements", "Corrélations", "Variables de régime", "Volatilité et régimes"]
)

# --------------------------------------------------------------------------- prix
with tab1:
    base100 = prices / prices.iloc[0] * 100
    fig = go.Figure()
    for t in tickers:
        fig.add_trace(go.Scatter(x=base100.index, y=base100[t], name=t,
                                 line=dict(color=COLORS.get(t), width=1.5)))
    add_episodes(fig, episodes)
    add_split_lines(fig, cfg, include_test)
    fig.update_layout(title="Prix ajustés, base 100 au début de la période", height=480,
                      yaxis_title="Base 100", hovermode="x unified", legend_orientation="h")
    st.plotly_chart(fig)
    st.caption("Zones grises : épisodes de stress repères. Pointillés : limites train / validation.")

# --------------------------------------------------------------------------- rendements
with tab2:
    st.subheader("Statistiques descriptives")
    stats = ex.descriptive_stats(prices, td)
    pct_cols = ["rendement annualisé", "volatilité annualisée", "pire jour", "meilleur jour", "drawdown max"]
    st.dataframe(
        stats.style.format({**{c: "{:.2%}" for c in pct_cols},
                            "asymétrie": "{:.2f}", "kurtosis (excès)": "{:.1f}"}),
    )
    st.caption("Un kurtosis en excès nettement supérieur à 0 signale des queues épaisses : "
               "les gros mouvements sont plus fréquents que sous une loi normale.")

    st.subheader("Distribution des rendements journaliers")
    choice = st.selectbox("ETF", tickers, index=tickers.index(risky) if risky in tickers else 0)
    r = returns[choice]
    xs = np.linspace(r.min(), r.max(), 400)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=r, histnorm="probability density", nbinsx=120,
                               name="Observé", marker_color=COLORS.get(choice), opacity=0.6))
    fig.add_trace(go.Scatter(x=xs, y=ex.normal_pdf(xs, r.mean(), r.std()), name="Loi normale",
                             line=dict(color="black", dash="dash")))
    fig.update_layout(height=400, xaxis_title="Rendement journalier", yaxis_title="Densité",
                      yaxis_type="log", yaxis_range=[-1, None], legend_orientation="h")
    st.plotly_chart(fig)
    st.caption("Échelle logarithmique en ordonnée : elle met en évidence les queues, "
               "là où la loi normale sous-estime les événements extrêmes.")

# --------------------------------------------------------------------------- corrélations
with tab3:
    corr = returns.corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale="RdBu", reversescale=True,
                               text=np.round(corr.values, 2), texttemplate="%{text}"))
    fig.update_layout(title="Corrélation des rendements journaliers", height=380)
    st.plotly_chart(fig)

    if {risky, "IEF"} <= set(returns.columns):
        rc = ex.rolling_corr(returns, risky, "IEF", window=td).dropna()
        fig = go.Figure(go.Scatter(x=rc.index, y=rc, line=dict(color="#6a3d9a")))
        fig.add_hline(y=0, line_dash="dot", line_color="black")
        add_episodes(fig, episodes)
        fig.update_layout(title=f"Corrélation glissante {risky} / IEF ({td} jours)", height=380,
                          yaxis_title="Corrélation")
        st.plotly_chart(fig)
        st.caption("Une corrélation négative signifie que les obligations amortissent les chutes des actions. "
                   "Elle n'est pas stable : la protection n'est pas garantie.")

# --------------------------------------------------------------------------- variables
with tab4:
    st.caption("Calculées sur SPY, avec le passé uniquement. Le warm-up de 252 jours est supprimé.")
    names = {"ret_63d": "Rendement sur 63 jours", "vol_21d": "Volatilité 21 jours (annualisée)",
             "drawdown": "Drawdown (par rapport au plus haut sur 252 jours)"}
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=list(names.values()))
    for i, col in enumerate(names, start=1):
        fig.add_trace(go.Scatter(x=feats.index, y=feats[col], line=dict(color="#1f77b4", width=1.2),
                                 showlegend=False), row=i, col=1)
        add_episodes(fig, episodes, row=i, label=(i == 1))
        add_split_lines(fig, cfg, include_test, row=i)
    fig.update_layout(height=760, hovermode="x unified")
    st.plotly_chart(fig)

    st.subheader("Résumé par ensemble")
    train_m = feats.index <= pd.Timestamp(cfg["split"]["train_end"])
    labels = np.where(train_m, "train",
                      np.where(feats.index <= pd.Timestamp(cfg["split"]["val_end"]), "validation", "test"))
    summary = feats.groupby(labels).agg(["mean", "std", "min", "max"]).round(3)
    st.dataframe(summary)

# --------------------------------------------------------------------------- volatilité
with tab5:
    st.subheader("Le regroupement de la volatilité")
    st.write(
        "Si les régimes existent, une journée agitée est suivie d'autres journées agitées : "
        "les rendements au carré (une mesure de l'agitation) sont corrélés dans le temps, "
        "même quand les rendements eux-mêmes ne le sont pas."
    )
    nlags = 40
    ac_sq, band = ex.acf(returns[risky] ** 2, nlags) if risky in returns else (None, None)
    ac_r, _ = ex.acf(returns[risky], nlags) if risky in returns else (None, None)
    if ac_sq is not None:
        lags = list(range(1, nlags + 1))
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Rendements {risky}", f"Rendements {risky} au carré"))
        fig.add_trace(go.Bar(x=lags, y=ac_r, marker_color="#7f7f7f", showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(x=lags, y=ac_sq, marker_color="#d62728", showlegend=False), row=1, col=2)
        for col in (1, 2):
            for sign in (band, -band):
                fig.add_hline(y=sign, line_dash="dot", line_color="black", row=1, col=col)
        fig.update_layout(height=380, xaxis_title="Retard (jours)", xaxis2_title="Retard (jours)",
                          yaxis_title="Autocorrélation")
        st.plotly_chart(fig)
        st.caption("Pointillés : seuil de significativité à 95 % sous l'hypothèse d'absence d'autocorrélation. "
                   "Des barres au-dessus du seuil à droite indiquent un regroupement de volatilité.")

    st.subheader("Épisodes de stress")
    table = ex.episode_table(prices, feats, episodes, td, risky=risky)
    if table.empty:
        st.info("Aucun épisode dans la période affichée.")
    else:
        pct = [c for c in table.columns if c.startswith(("rendement", "volatilité", "drawdown"))]
        st.dataframe(table.style.format({**{c: "{:.1%}" for c in pct},
                                         f"corrélation {risky}/IEF": "{:.2f}"}),
                     hide_index=True)
