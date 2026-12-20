"""Accueil du dashboard QuantRegime.   Lancer : streamlit run app/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.config import get_path, load_config
from src.strategies import MODELS, NAMES

st.set_page_config(page_title="QuantRegime", layout="wide")
st.title("QuantRegime : régimes de marché et allocation dynamique")
st.warning("Prototype scientifique. Ce n'est pas un conseil en investissement. "
           "Les performances simulées ne garantissent pas les performances futures.")

cfg = load_config()
OUT = get_path(cfg, "outputs_dir")

st.markdown("""
**Question.** Détecter des régimes de marché par clustering améliore-t-il le profil rendement-risque d'une
allocation, hors échantillon et après coûts de transaction ?

**Démarche.** Deux modèles non supervisés (K-Means et GMM) classent chaque jour en régime *calme* ou *agité* à partir
du rendement sur 63 jours, de la volatilité sur 21 jours et du drawdown de SPY. Une règle fixe détient 70 % de SPY en régime
calme et 5 % en régime agité. Chaque stratégie est comparée à une **allocation fixe de même exposition moyenne** :
si elle ne fait pas mieux, changer d'exposition au fil des régimes n'apporte rien.
""")

path = OUT / "sharpe_diff.csv"
if path.exists():
    d, m = pd.read_csv(path), pd.read_csv(OUT / "metrics.csv")
    st.subheader("Résultat sur le test final (2021-2025)")
    cols = st.columns(2)
    improved = False
    for col, model in zip(cols, MODELS):
        r = d[(d["period"] == "test") & (d["strategy"] == f"strat_{model}") & (d["reference"] == f"expo_{model}")].iloc[0]
        s = m[(m["period"] == "test") & (m["strategy"] == f"strat_{model}")].iloc[0]
        improved |= r["ci_low"] > 0
        col.metric(f"Sharpe, {NAMES[f'strat_{model}']}", f"{s['sharpe']:.2f}",
                   f"{r['diff']:+.2f} par rapport à l'exposition égale")
        col.caption(f"Intervalle à 95 % de l'écart : [{r['ci_low']:+.2f} ; {r['ci_high']:+.2f}]")
    if improved:
        st.success("Au moins une stratégie dynamique fait mieux que sa baseline à exposition égale.")
    else:
        st.info("Aucune stratégie dynamique ne fait mieux que sa baseline à exposition égale sur le test. "
                "Le gain de drawdown observé en développement vient de la crise de 2008 et ne se reproduit pas.")
else:
    st.info("Test final non calculé : lancer `python scripts/run_all.py --final`.")

st.subheader("Pages")
st.markdown("""
- **Données** : prix, rendements, corrélations, variables de régime
- **Régimes** : régimes dans le temps, profils, choix de k, K-Means contre GMM, cas difficiles
- **Backtest** : valeur, drawdown, exposition et métriques, en séparant développement et test final
- **Robustesse** : effet des coûts, du rebalancement, de k, des fenêtres et des sous-périodes
""")
