"""Page « Régimes de marché » du dashboard.

Lit uniquement data/processed/ et data/outputs/ (fichiers produits par scripts/run_models.py).
"""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import viz_regimes as viz            # noqa: E402
from src.models import regime_labels          # noqa: E402

OUT, PROC = ROOT / "data" / "outputs", ROOT / "data" / "processed"

st.set_page_config(page_title="Régimes de marché", layout="wide")


@st.cache_data
def load_csv(name, **kw):
    p = OUT / name
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_data
def load_series():
    p = PROC / "prices.parquet"
    return pd.read_parquet(p) if p.exists() else None


st.title("Régimes de marché : K-Means et GMM")
st.caption("Régimes détectés sans supervision à partir du rendement glissant, de la volatilité réalisée et du drawdown. "
           "Numérotés par volatilité croissante (0 = le plus calme). Outil de démonstration scientifique, pas un conseil en investissement.")

reg = {"K-Means": load_csv("regimes_kmeans.csv", parse_dates=["date"]),
       "GMM": load_csv("regimes_gmm.csv", parse_dates=["date"])}
profiles = load_csv("cluster_profiles.csv")
if reg["K-Means"] is None or profiles is None:
    st.warning("Fichiers manquants dans data/outputs/. Lancer d'abord : python scripts/run_models.py")
    st.stop()

with st.sidebar:
    model_name = st.radio("Modèle", ["K-Means", "GMM"])
    period = st.radio("Période affichée", ["Développement (train + validation)", "Test final", "Tout"])
code = "kmeans" if model_name == "K-Means" else "gmm"

df = reg[model_name].set_index("date")
k = int(df["regime"].max()) + 1
labels = regime_labels(k)
if period.startswith("Dév"):
    view = df[df["split"] != "test"]
elif period == "Test final":
    view = df[df["split"] == "test"]
    st.warning("Période de test final : "
               "les régimes y sont prédits par un modèle ajusté uniquement sur le train.")
else:
    view = df

tabs = st.tabs(["Régimes dans le temps", "Profils des clusters", "Choix de k", "K-Means vs GMM",
                "Erreurs et cas difficiles", "Importance des variables"])

with tabs[0]:
    prices = load_series()
    if prices is not None:
        s = prices["SPY"]
        title = f"{s.name} et régimes {model_name}"
    else:
        s = reg[model_name].set_index("date")["regime"].astype(float)
        title = f"Régimes {model_name} (prix non disponibles)"
    st.plotly_chart(viz.fig_regimes_on_series(s, view["regime"], labels, title))
    share = view["regime"].value_counts(normalize=True).sort_index()
    st.dataframe(pd.DataFrame({"régime": [labels[i] if i < len(labels) else i for i in share.index],
                               "part des jours": (share.values * 100).round(1)}), hide_index=True)

with tabs[1]:
    p = profiles[profiles["model"] == code]
    st.caption("Statistiques calculées sur la période de développement (train + validation) uniquement.")
    feats = [c[:-5] for c in p.columns if c.endswith("_mean")]
    st.plotly_chart(viz.fig_profiles(p, feats))
    st.dataframe(p.round(3), hide_index=True)

with tabs[2]:
    t = load_csv(f"model_selection_{code}.csv")
    if t is not None:
        st.caption("Critères calculés sur train / validation. Le test n'intervient jamais dans le choix de k.")
        if code == "kmeans":
            st.plotly_chart(viz.fig_k_selection(t, "silhouette_val", title="Silhouette (validation)"))
        else:
            st.plotly_chart(viz.fig_k_selection(t, "bic_train", "covariance_type", "BIC (train), plus bas = mieux"))
        st.dataframe(t.round(3), hide_index=True)
    wf = load_csv("walkforward_summary.csv")
    if wf is not None:
        st.subheader("Validation walk-forward (2012-2020)")
        st.caption("Neuf plis : ajustement sur tout le passé, évaluation sur l'année suivante. `folds_all_regimes` compte les "
                   "années où tous les régimes apparaissent ; la silhouette n'est définie que si au moins deux régimes sont présents.")
        st.dataframe(wf[wf["model"] == code].dropna(axis=1, how="all").round(3), hide_index=True)
    if code == "gmm":
        st.info("Le BIC seul choisirait k = 3. L'équipe a retenu k = 2 pour les deux modèles : meilleure silhouette, régimes plus "
                "souvent observés d'une année à l'autre, même règle d'allocation. k = 3 et k = 4 sont testés en robustesse.")

with tabs[3]:
    ct = load_csv("agreement_matrix.csv", index_col=0)
    es = load_csv("errors_summary.csv")
    if ct is not None:
        st.plotly_chart(viz.fig_contingency(ct))
    if es is not None:
        d = dict(zip(es["metric"], es["value"]))
        c1, c2 = st.columns(2)
        c1.metric("Indice de Rand ajusté (dév.)", f"{float(d['ari_kmeans_vs_gmm_dev']):.2f}")
        c2.metric("Jours avec le même numéro de régime", f"{float(d['same_label_share_dev']) * 100:.0f} %")

with tabs[4]:
    ts = load_csv("transition_stats.csv")
    if ts is not None:
        st.subheader("Transitions rapides")
        st.dataframe(ts[ts["model"] == code].round(2), hide_index=True)
    if code == "gmm":
        st.subheader("Jours à faible confiance (GMM)")
        thr = st.slider("Seuil de probabilité maximale", 0.4, 0.9, 0.6, 0.05)
        pcols = [c for c in view.columns if c.startswith("p_")]
        maxp = view[pcols].max(axis=1)
        st.metric("Part de jours sous le seuil", f"{(maxp < thr).mean() * 100:.1f} %")
        st.plotly_chart(viz.fig_proba_area(view[pcols], labels))
    ep = load_csv("episodes_regimes.csv")
    if ep is not None:
        st.subheader("Épisodes atypiques")
        st.caption("Part des jours de chaque épisode passée dans chaque régime.")
        ep = ep[ep["model"] == code]
        if period.startswith("Dév"):
            ep = ep[ep["period"] == "dev"]
        elif period == "Test final":
            ep = ep[ep["period"] == "test"]
        e = ep.pivot(index="episode", columns="regime", values="share").fillna(0).round(2)
        e.columns = [labels[int(c)] if int(c) < len(labels) else c for c in e.columns]
        st.dataframe(e)

with tabs[5]:
    pm = load_csv("permutation_importance.csv")
    if pm is not None:
        st.caption("Si on mélange aléatoirement une variable, quelle part des jours change de régime ?")
        q = pm[pm["model"] == code]
        st.plotly_chart(viz.fig_bar(q, "feature", "share_changed_mean", error_y="share_changed_std"))
