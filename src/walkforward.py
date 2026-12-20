"""Validation walk-forward à fenêtre croissante.

Pour chaque année A, on ajuste scaler et modèle sur toutes les données ANTÉRIEURES à A, puis on
prédit l'année A, jamais vue. On recommence l'année suivante avec une année de plus en entraînement :

    pli 2012 : ajusté jusqu'au 31/12/2011, évalué sur 2012
    pli 2013 : ajusté jusqu'au 31/12/2012, évalué sur 2013, etc.

Deux usages : comparer les valeurs de k sur le développement (`evaluate`), et mesurer en robustesse
ce que donnerait un réajustement annuel (`refit_regimes`).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src import models as M


def fit(kind, X, k, cfg, cov="full"):
    """Ajuste un modèle avec les paramètres du config."""
    mc, cols = cfg["models"], list(cfg["models"]["feature_cols"])
    if kind == "kmeans":
        return M.fit_kmeans(X, k, cfg["seed"], cols, mc["vol_col"], mc["n_init_kmeans"])
    return M.fit_gmm(X, k, cfg["seed"], cov, cols, mc["vol_col"])


def folds(index, first_year, last_year):
    """Liste de (année, masque d'entraînement, masque d'évaluation)."""
    out = []
    for y in range(first_year, last_year + 1):
        tr, ev = index.year < y, index.year == y
        if tr.any() and ev.any():
            out.append((y, tr, ev))
    return out


def evaluate(features, cfg):
    """Une ligne par (modèle, covariance, k, année), sur le développement uniquement."""
    dev = features.loc[:pd.Timestamp(cfg["split"]["val_end"])]
    mc, rows = cfg["models"], []
    specs = [("kmeans", "")] + [("gmm", c) for c in mc["gmm_covariance_types"]]
    for kind, cov in specs:
        for k in mc["k_candidates"]:
            prev = None
            for y, tr, ev in folds(dev.index, cfg["walk_forward"]["first_year"], dev.index[-1].year):
                Xtr, Xev = dev[tr], dev[ev]
                m = fit(kind, Xtr, k, cfg, cov)
                lab = m.predict(Xev)
                rows.append({
                    "model": kind, "covariance_type": cov, "k": k, "year": y, "n_train": len(Xtr),
                    "silhouette": M._safe_silhouette(m._z(Xev), lab, cfg["seed"]),
                    "n_regimes_seen": int(lab.nunique()),
                    "loglik": float(m.model.score(m._z(Xev))) if kind == "gmm" else np.nan,
                    # les régimes de l'année changent-ils si l'on ajoute un an d'entraînement ?
                    "ari_prev_fit": np.nan if prev is None else adjusted_rand_score(lab, prev.predict(Xev)),
                    "same_label_prev_fit": np.nan if prev is None else float((lab == prev.predict(Xev)).mean()),
                })
                prev = m
    return pd.DataFrame(rows)


def summarize(table):
    """Moyennes sur les plis, une ligne par modèle candidat."""
    g = table.groupby(["model", "covariance_type", "k"])
    out = g.agg(silhouette_mean=("silhouette", "mean"), silhouette_min=("silhouette", "min"),
                loglik_mean=("loglik", "mean"), loglik_min=("loglik", "min"),
                same_label_mean=("same_label_prev_fit", "mean"),
                same_label_min=("same_label_prev_fit", "min"), n_folds=("year", "size"))
    out["folds_all_regimes"] = g.apply(lambda d: int((d["n_regimes_seen"] == d.name[2]).sum()))
    return out.reset_index()


def refit_regimes(features, cfg, kind, k, cov, base, first_year, last_year):
    """Régimes avec réajustement annuel de first_year à last_year ; `base` avant first_year."""
    out = base.copy()
    for _, tr, ev in folds(features.index, first_year, last_year):
        out.loc[features.index[ev]] = fit(kind, features[tr], k, cfg, cov).predict(features[ev])
    out.attrs = dict(base.attrs)
    return out
