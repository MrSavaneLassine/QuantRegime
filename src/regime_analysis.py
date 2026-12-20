"""Interprétation des régimes, analyse des erreurs et des cas difficiles.

Toutes les fonctions sont descriptives : elles
n'ajustent aucun modèle sur les données qu'on leur donne.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

DEFAULT_EPISODES = {
    "Crise financière 2008": ("2008-09-01", "2009-03-31"),
    "Covid 2020": ("2020-02-15", "2020-04-30"),
    "Inflation et hausse des taux 2022": ("2022-01-01", "2022-10-31"),
    "Année calme 2017": ("2017-01-01", "2017-12-31"),
}


# --- Stabilité dans le temps : transitions rapides ----------------------------
def run_lengths(regimes: pd.Series) -> pd.DataFrame:
    """Une ligne par période continue passée dans un même régime."""
    r = regimes.dropna().sort_index()
    blocks = (r != r.shift()).cumsum().to_numpy()
    idx = r.index.to_series()
    return pd.DataFrame({
        "regime": r.groupby(blocks).first().astype(int),
        "start": idx.groupby(blocks).first(),
        "end": idx.groupby(blocks).last(),
        "length": r.groupby(blocks).size(),
    }).reset_index(drop=True)


def transition_stats(regimes: pd.Series, short_days: int = 5) -> pd.DataFrame:
    """Nombre de changements par an, durée moyenne/médiane des périodes et part
    des périodes très courtes (<= short_days jours) : mesure des transitions rapides."""
    sp = run_lengths(regimes)
    years = max((regimes.index[-1] - regimes.index[0]).days / 365.25, 1e-9)

    def row(scope, s):
        return {"scope": scope, "n_spells": len(s), "mean_length": s["length"].mean(),
                "median_length": s["length"].median(),
                "share_short_spells": float((s["length"] <= short_days).mean())}

    rows = [row("all", sp)] + [row(f"regime_{r}", g) for r, g in sp.groupby("regime")]
    out = pd.DataFrame(rows)
    out["changes_per_year"] = np.nan
    out.loc[out["scope"] == "all", "changes_per_year"] = (len(sp) - 1) / years
    return out


def yearly_distribution(regimes: pd.Series) -> pd.DataFrame:
    """Part de chaque régime par année."""
    return pd.crosstab(regimes.index.year, regimes, normalize="index")


def episodes_table(regimes: pd.Series, episodes: dict | None = None) -> pd.DataFrame:
    """Répartition des régimes pendant des épisodes connus (crises, année calme)."""
    rows = []
    for name, (a, b) in (episodes or DEFAULT_EPISODES).items():
        sub = regimes.loc[a:b]
        if len(sub) == 0:
            continue
        for r, share in sub.value_counts(normalize=True).sort_index().items():
            rows.append({"episode": name, "n_days": len(sub), "regime": int(r), "share": float(share)})
    return pd.DataFrame(rows)


# --- Jours difficiles à classer ----------------------------------------------
def low_confidence(proba: pd.DataFrame, threshold: float = 0.6):
    """GMM : jours dont la probabilité maximale est sous le seuil."""
    maxp = proba.max(axis=1)
    flagged = maxp[maxp < threshold]
    return float(len(flagged) / len(maxp)), flagged.rename("max_proba")


def ambiguous_days(margin_ratio: pd.Series, threshold: float = 0.8):
    """K-Means : jours presque équidistants de deux centres (ratio > seuil)."""
    flagged = margin_ratio[margin_ratio > threshold]
    return float(len(flagged) / len(margin_ratio)), flagged


# --- Comparaison K-Means / GMM -------------------------------------------------
def agreement(r_a: pd.Series, r_b: pd.Series) -> dict:
    a, b = r_a.align(r_b, join="inner")
    return {"ari": float(adjusted_rand_score(a, b)),
            "same_label_share": float((a == b).mean()),
            "contingency": pd.crosstab(a.rename("kmeans"), b.rename("gmm"))}


# --- Importance par permutation (question précise) ----------------------------
def permutation_impact(model, X: pd.DataFrame, n_repeats: int = 20, seed: int = 42) -> pd.DataFrame:
    """Question : « si je mélange aléatoirement une variable, quelle part des jours
    change de régime ? » Plus la part est grande, plus le régime dépend de cette variable."""
    rng = np.random.default_rng(seed)
    base = model.predict(X).to_numpy()
    rows = []
    for c in model.feature_cols:
        shares = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            shares.append(float(np.mean(model.predict(Xp).to_numpy() != base)))
        rows.append({"feature": c, "share_changed_mean": np.mean(shares), "share_changed_std": np.std(shares)})
    return pd.DataFrame(rows).sort_values("share_changed_mean", ascending=False).reset_index(drop=True)
