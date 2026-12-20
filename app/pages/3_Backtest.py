"""Page « Backtest » : comparaison des stratégies, développement et test final séparés."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import get_path, load_config
from src.strategies import COLORS, DASHED, NAMES, ROLES

st.set_page_config(page_title="Backtest", layout="wide")
st.title("Backtest : comparaison des stratégies")
st.caption("Résultats simulés, sans garantie pour l'avenir. Ce n'est pas un conseil en investissement.")

cfg = load_config()
OUT = get_path(cfg, "outputs_dir")
SUFFIX = "" if (OUT / "metrics.csv").exists() else "_dev"      # test final s'il a été calculé
VAL_END = pd.Timestamp(cfg["split"]["val_end"])


@st.cache_data
def charger(suffix, _stamp):
    series = {n: pd.read_csv(OUT / f"{n}{suffix}.csv", parse_dates=["date"], index_col="date")
              for n in ("backtest_results", "exposure_risky")}
    return (series["backtest_results"], series["exposure_risky"], pd.read_csv(OUT / f"metrics{suffix}.csv"),
            pd.read_csv(OUT / f"sharpe_diff{suffix}.csv"),
            pd.read_csv(OUT / "exposure_matched_weights.csv", index_col="strategy"),
            pd.read_csv(OUT / f"decisions{suffix}.csv", parse_dates=["date"]))


try:
    stamp = (OUT / f"metrics{SUFFIX}.csv").stat().st_mtime      # relit les fichiers s'ils changent
    bt, expo, metrics, diff, matched, decisions = charger(SUFFIX, stamp)
except FileNotFoundError:
    st.error("Fichiers introuvables. Lancer d'abord : `python scripts/run_all.py --final`")
    st.stop()

a_test = bool((bt.index > VAL_END).any())
b = cfg["backtest"]

# ---------- Période et sélection ----------
options = (["Test final"] if a_test else []) + ["Développement"] + (["Tout"] if a_test else [])
periode = st.sidebar.radio("Période", options)
defaut = ["strat_kmeans", "expo_kmeans", "strat_gmm", "expo_gmm", "baseline", "spy_only"]
choix = st.sidebar.multiselect("Stratégies", [c for c in NAMES if c in bt], default=[c for c in defaut if c in bt],
                               format_func=NAMES.get)
echelle_log = st.sidebar.checkbox("Échelle logarithmique", value=False)
if not choix:
    st.info("Sélectionne au moins une stratégie.")
    st.stop()

if periode == "Test final":
    st.success("**Test final** (2021-2025) : jamais utilisé pour ajuster les modèles ou choisir la règle. "
               "C'est ce résultat qui fait foi.")
elif periode == "Développement":
    st.info("**Développement** (2006-2020) : les modèles ont été ajustés sur une partie de ces jours, "
            "les résultats y sont donc optimistes.")
last_dev = bt.index[bt.index <= VAL_END][-1]
fenetre = {"Test final": bt.index >= last_dev, "Développement": bt.index <= last_dev, "Tout": bt.index == bt.index}[periode]
v = bt.loc[fenetre, choix] / bt.loc[fenetre, choix].iloc[0]


def courbe(df, c, **kw):
    return go.Scatter(x=df.index, y=df[c], name=NAMES[c], mode="lines",
                      line=dict(color=COLORS[c], width=1.5 if c in DASHED else 2, dash="dash" if c in DASHED else "solid"), **kw)


def figure(df, titre_y, fmt, hauteur=480, **axe):
    fig = go.Figure([courbe(df, c) for c in df.columns])
    if periode == "Tout":
        fig.add_vrect(x0=VAL_END, x1=df.index.max(), fillcolor="grey", opacity=0.12, line_width=0,
                      annotation_text="Test final", annotation_position="top left")
    fig.update_layout(height=hauteur, yaxis_title=titre_y, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.12), yaxis_tickformat=fmt)
    fig.update_yaxes(hoverformat=fmt, **axe)
    return fig


tabs = st.tabs(["Métriques", "Valeur", "Drawdown", "Exposition et décisions", "Hypothèses"])

# ---------- Métriques ----------
FORMATS = {"ann_return": "{:.1%}", "ann_vol": "{:.1%}", "sharpe": "{:.2f}", "max_drawdown": "{:.1%}",
           "turnover_annual": "{:.2f}", "avg_risky_weight": "{:.0%}"}
LIBELLES = {"ann_return": "Rendement annualisé", "ann_vol": "Volatilité annualisée", "sharpe": "Sharpe",
            "max_drawdown": "Drawdown max", "turnover_annual": "Turnover annuel", "avg_risky_weight": "Part moyenne de SPY"}
with tabs[0]:
    for p in {"Test final": ["test"], "Développement": ["dev", "train", "val"], "Tout": ["test", "dev"]}[periode]:
        st.subheader({"test": "Test final", "dev": "Développement", "train": "dont entraînement", "val": "dont validation"}[p])
        m = metrics[metrics["period"] == p].set_index("strategy").loc[choix, list(FORMATS)].rename(columns=LIBELLES)
        m.insert(0, "Rôle", [ROLES[i] for i in m.index])
        m.index = [NAMES[i] for i in m.index]
        st.dataframe(m.style.format({LIBELLES[k]: f for k, f in FORMATS.items()}), width="stretch")
    st.subheader("L'écart de Sharpe est-il distinguable du hasard ?")
    p = "dev" if periode == "Développement" else ("test" if a_test else "dev")
    d = diff[diff["period"] == p]
    fig = go.Figure()
    for r in d.iloc[::-1].itertuples():
        fig.add_trace(go.Scatter(
            x=[r.diff], y=[f"{NAMES[r.strategy]}<br>contre {NAMES[r.reference]}"], mode="markers", showlegend=False,
            marker=dict(size=11, color=COLORS[r.strategy]),
            error_x=dict(type="data", symmetric=False, array=[r.ci_high - r.diff], arrayminus=[r.diff - r.ci_low], thickness=2),
            hovertemplate=f"{r.diff:+.2f} [{r.ci_low:+.2f} ; {r.ci_high:+.2f}]<extra></extra>"))
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Écart de Sharpe (stratégie moins référence), intervalle à 95 %")
    st.plotly_chart(fig, width="stretch")
    st.caption("Bootstrap par blocs de 21 jours. Un intervalle qui contient 0 signifie que l'écart n'est pas établi.")

# ---------- Courbes ----------
with tabs[1]:
    st.plotly_chart(figure(v, "Valeur (départ = 1)", ".2f", type="log" if echelle_log else "linear"), width="stretch")
with tabs[2]:
    st.plotly_chart(figure(v / v.cummax() - 1, "Écart au plus haut", ".0%"), width="stretch")

# ---------- Exposition ----------
with tabs[3]:
    dyn = [c for c in ("strat_kmeans", "expo_kmeans", "strat_gmm", "expo_gmm") if c in choix]
    if dyn:
        st.plotly_chart(figure(expo.loc[fenetre, dyn], "Part de SPY", ".0%", 360, rangemode="tozero"), width="stretch")
    st.subheader("Mois passés en retrait")
    st.caption("Décisions prises en régime agité. Un retrait est utile si SPY a fait moins bien que SHY le mois suivant. "
               "Lecture après coup, jamais utilisée comme signal.")
    e = decisions[decisions["useful_exit"].notna()]
    if periode != "Tout":
        e = e[e["period"] == ("test" if periode == "Test final" else "dev")]
    r = e.groupby("model").agg(**{"Mois en retrait": ("regime", "size"), "Retraits utiles": ("useful_exit", "sum"),
                                  "Rendement moyen de SPY le mois suivant": ("next_SPY", "mean")})
    r.index = [NAMES[f"strat_{i}"] for i in r.index]
    st.dataframe(r.style.format({"Retraits utiles": "{:.0f}", "Rendement moyen de SPY le mois suivant": "{:+.1%}"}))

# ---------- Hypothèses ----------
with tabs[4]:
    frequence = {"daily": "quotidien", "weekly": "hebdomadaire", "monthly": "mensuel", "quarterly": "trimestriel"}[b["rebalance"]]
    st.markdown(f"""
- **Décalage** : un signal calculé à la clôture de *t* s'applique à partir de *t+{b['lag']}*.
- **Rebalancement** : {frequence}, le même pour toutes les stratégies. Entre deux dates, les poids
  {'dérivent avec les prix' if b['drift'] else 'restent constants'}.
- **Coûts** : {b['cost_bps']} points de base x turnover (achats + ventes).
- **Taux sans risque** pour le Sharpe : {b['risk_free']:.0%} par an, constant.
- Mêmes dates et mêmes coûts pour toutes les stratégies.
""")
    st.write("**Poids des baselines à exposition égale**, calculés sur le développement uniquement :")
    matched.index = [NAMES[i] for i in matched.index]
    st.dataframe(matched.style.format("{:.1%}"))
