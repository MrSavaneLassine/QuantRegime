# app/pages/3_Backtest.py
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "outputs"

st.set_page_config(page_title="Backtest", layout="wide")
st.title("Backtest : comparaison des stratégies")
st.warning("Prototype scientifique, pas un conseil en investissement. "
           "Les résultats simulés ne garantissent pas les performances futures.")

# ---------- Chargement ----------
NOMS = {"strat_kmeans": "Stratégie K-Means", "strat_gmm": "Stratégie GMM",
        "baseline": "Baseline 60/40", "spy_only": "SPY seul"}
COULEURS = {"strat_kmeans": "#1f77b4", "strat_gmm": "#2ca02c",
            "baseline": "#7f7f7f", "spy_only": "#ff7f0e"}


@st.cache_data
def charger():
    bt = pd.read_csv(OUT / "backtest_results.csv", parse_dates=["date"], index_col="date")
    metrics = pd.read_csv(OUT / "metrics.csv")
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return bt, metrics, cfg


try:
    bt, metrics, cfg = charger()
except FileNotFoundError as e:
    st.error(f"Fichier introuvable : {e.filename}. Lance d'abord : python -m scripts.run_backtest")
    st.stop()

# Début du test final : lendemain de val_end (config d'équipe)
split = cfg.get("split", {})
if "val_end" in split:
    test_start = pd.Timestamp(split["val_end"]) + pd.Timedelta(days=1)
elif "test_start" in split:
    test_start = pd.Timestamp(split["test_start"])
else:
    test_start = None

a_test = test_start is not None and bool((bt.index >= test_start).any())
bt_cfg = cfg.get("backtest", {})

# ---------- Hypothèses ----------
with st.expander("Hypothèses du backtest", expanded=False):
    st.markdown(f"""
- **Décalage** : un signal calculé à la clôture de *t* n'est appliqué qu'à partir de *t+{bt_cfg.get('lag', 1)}*
- **Rebalancement** : {bt_cfg.get('rebalance', '?')}
- **Coûts de transaction** : {bt_cfg.get('cost_bps', '?')} bps × turnover
- **Taux sans risque** (Sharpe) : {bt_cfg.get('risk_free', '?')}
- Toutes les stratégies sont évaluées sur **les mêmes dates**, avec les mêmes coûts.
- Poids supposés constants entre deux rebalancements (pas de dérive).
""")

# ---------- Statut dev / test ----------
if a_test:
    st.success(f"Test final inclus : à partir du {test_start.date()} "
               "(zone orange sur les graphiques).")
else:
    st.info("Seule la période de **développement** est affichée. "
            "Le test final sera ajouté quand la règle sera figée (`--final`).")

# ---------- Sélection ----------
colonnes = [c for c in NOMS if c in bt.columns] + [c for c in bt.columns if c not in NOMS]
choix = st.multiselect("Stratégies affichées", colonnes, default=colonnes,
                       format_func=lambda c: NOMS.get(c, c))
echelle_log = st.checkbox("Échelle logarithmique", value=False)
if not choix:
    st.info("Sélectionne au moins une stratégie.")
    st.stop()


def zone_test(fig):
    if a_test:
        fig.add_vrect(x0=test_start, x1=bt.index.max(), fillcolor="orange", opacity=0.15,
                      line_width=0, annotation_text="Test final", annotation_position="top left")
    return fig


tab1, tab2, tab3 = st.tabs(["Valeur du portefeuille", "Drawdown", "Métriques"])

# ---------- Courbes de valeur ----------
with tab1:
    fig = go.Figure()
    for c in choix:
        fig.add_trace(go.Scatter(x=bt.index, y=bt[c], name=NOMS.get(c, c), mode="lines",
                                 line=dict(color=COULEURS.get(c))))
    zone_test(fig)
    fig.update_layout(height=500, yaxis_title="Valeur (départ = 1)", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15))
    if echelle_log:
        fig.update_yaxes(type="log")
    st.plotly_chart(fig, width="stretch")

# ---------- Drawdown ----------
with tab2:
    fig = go.Figure()
    for c in choix:
        dd = bt[c] / bt[c].cummax() - 1
        fig.add_trace(go.Scatter(x=bt.index, y=dd, name=NOMS.get(c, c), mode="lines",
                                 line=dict(color=COULEURS.get(c))))
    zone_test(fig)
    fig.update_layout(height=450, yaxis_title="Écart au dernier sommet",
                      yaxis_tickformat=".0%", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

# ---------- Métriques ----------
FORMATS = {"ann_return": "{:.1%}", "ann_vol": "{:.1%}", "sharpe": "{:.2f}",
           "max_drawdown": "{:.1%}", "turnover_annual": "{:.2f}"}
LIBELLES = {"ann_return": "Rendement annualisé", "ann_vol": "Volatilité annualisée",
            "sharpe": "Sharpe", "max_drawdown": "Drawdown max", "turnover_annual": "Turnover annuel"}


def tableau(periode):
    m = metrics[(metrics["period"] == periode) & (metrics["strategy"].isin(choix))]
    m = m.set_index("strategy").loc[[c for c in choix if c in m["strategy"].values],
                                    list(FORMATS)]
    m.index = [NOMS.get(i, i) for i in m.index]
    m = m.rename(columns=LIBELLES)
    fmt = {LIBELLES[k]: v for k, v in FORMATS.items()}
    return m.style.format(fmt)


with tab3:
    periodes = ["dev"] + (["test"] if (metrics["period"] == "test").any() else [])
    st.subheader("Développement")
    st.caption("Train + validation : les modèles ont été ajustés sur une partie de ces jours, "
               "les résultats sont donc optimistes (dans l'échantillon).")
    st.dataframe(tableau("dev"), width="stretch")
    if "test" in periodes:
        st.subheader("Test final")
        st.caption("Période jamais vue lors de l'ajustement ni du choix de la règle (hors échantillon). "
                   "C'est ce résultat qui fait foi.")
        st.dataframe(tableau("test"), width="stretch")
    else:
        st.info("Les métriques du test final apparaîtront après `--final`.")
    st.caption("Sharpe calculé avec le taux sans risque du protocole. "
               "Métriques calculées séparément sur chaque période.")