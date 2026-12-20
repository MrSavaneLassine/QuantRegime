"""Modèles de régimes de marché : K-Means et GMM.

Principes anti-fuite appliqués ici :
  * le découpage train / validation / test est chronologique ;
  * le scaler ET le modèle sont ajustés (fit) uniquement sur le train ;
  * validation et test sont seulement *transformés / prédits* avec ce qui a été
    appris sur le train (aucun réajustement) ;
  * le régime à la date t ne dépend que des variables à la date t
    (le décalage t+1 est appliqué plus tard, dans le backtest).

Convention de numérotation : les régimes sont numérotés par volatilité
croissante (0 = le plus calme, k-1 = le plus agité), pour que « 0 », « 1 »,
« 2 » aient le même sens quel que soit le modèle ou la graine.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

DEFAULT_FEATURES = ["ret_63d", "vol_21d", "drawdown"]
# ret_63d  = rendement sur 63 jours (environ 3 mois)
# vol_21d  = volatilité annualisée sur 21 jours (environ 1 mois)
# drawdown = écart au plus haut des 252 derniers jours (environ 1 an)
DEFAULT_VOL_COL = "vol_21d"
REGIME_LABELS = {
    2: ["calme", "agité"],
    3: ["calme", "intermédiaire", "agité"],
    4: ["calme", "modéré", "tendu", "crise"],
}


def regime_labels(k: int) -> list[str]:
    """Noms lisibles des régimes, du plus calme au plus agité."""
    return REGIME_LABELS.get(k, [f"regime_{i}" for i in range(k)])


# --------------------------------------------------------------------------- #
# Configuration et découpage chronologique
# --------------------------------------------------------------------------- #
def model_cfg(cfg: dict) -> dict:
    return cfg.get("models", {}) or {}


def get_feature_cols(cfg: dict, features: pd.DataFrame) -> list[str]:
    cols = model_cfg(cfg).get("feature_cols")
    if cols:
        return list(cols)
    cols = [c for c in DEFAULT_FEATURES if c in features.columns]
    return cols or list(features.columns)


def assign_split(index: pd.Index, cfg: dict) -> pd.Series:
    """Étiquette chaque date : 'train', 'val' ou 'test' (dates du config)."""
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    idx = pd.DatetimeIndex(index)
    lab = np.where(idx <= train_end, "train", np.where(idx <= val_end, "val", "test"))
    return pd.Series(lab, index=index, name="split")


def chrono_split(features: pd.DataFrame, cfg: dict):
    """Découpage chronologique (train, val, test). Retire les NaN de début."""
    f = features.sort_index().dropna()
    sp = assign_split(f.index, cfg)
    return f[sp == "train"], f[sp == "val"], f[sp == "test"]


# --------------------------------------------------------------------------- #
# Objet modèle : scaler + modèle + ordre des régimes
# --------------------------------------------------------------------------- #
@dataclass
class RegimeModel:
    kind: str                      # 'kmeans' ou 'gmm'
    scaler: StandardScaler
    model: object                  # KMeans ou GaussianMixture
    feature_cols: list
    order: dict                    # numéro brut -> rang de volatilité
    k: int
    params: dict

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(X[self.feature_cols].to_numpy(dtype=float))

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Régime (rang de volatilité) de chaque ligne. Aucun réajustement."""
        raw = self.model.predict(self._z(X))
        ranks = pd.Series(raw, index=X.index).map(self.order).astype(int)
        ranks.name = "regime"
        return ranks

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Probabilités d'appartenance (GMM uniquement), colonnes p_0..p_{k-1}."""
        if self.kind != "gmm":
            raise ValueError("predict_proba n'existe que pour le GMM")
        raw = self.model.predict_proba(self._z(X))
        out = np.zeros_like(raw)
        for raw_label, rank in self.order.items():
            out[:, rank] = raw[:, raw_label]
        return pd.DataFrame(out, index=X.index, columns=[f"p_{i}" for i in range(self.k)])

    def centers_raw(self) -> pd.DataFrame:
        """Centres des régimes en unités d'origine, ligne i = régime i."""
        c = self.model.cluster_centers_ if self.kind == "kmeans" else self.model.means_
        raw = pd.DataFrame(self.scaler.inverse_transform(c), columns=self.feature_cols)
        raw.index = [self.order[i] for i in range(len(raw))]
        return raw.sort_index()

    def margin_ratio(self, X: pd.DataFrame) -> pd.Series:
        """K-Means : d(centre le plus proche) / d(2e centre). Proche de 1 = jour ambigu."""
        if self.kind != "kmeans":
            raise ValueError("margin_ratio n'existe que pour K-Means")
        d = np.sort(self.model.transform(self._z(X)), axis=1)
        ratio = d[:, 0] / np.where(d[:, 1] == 0, 1e-12, d[:, 1])
        return pd.Series(ratio, index=X.index, name="margin_ratio")


def _fit_scaler(X_train: pd.DataFrame, cols: list[str]):
    values = X_train[cols].to_numpy(dtype=float)
    scaler = StandardScaler().fit(values)        # <- train uniquement
    return scaler, scaler.transform(values)


def _order_from_centers(centers_scaled, scaler, cols, vol_col) -> dict:
    if vol_col not in cols:
        raise ValueError(f"'{vol_col}' doit faire partie des variables {cols}")
    raw = scaler.inverse_transform(centers_scaled)
    vol = raw[:, cols.index(vol_col)]
    ranks = np.argsort(np.argsort(vol))
    return {int(i): int(r) for i, r in enumerate(ranks)}


def fit_kmeans(X_train, k, seed=42, feature_cols=None, vol_col=DEFAULT_VOL_COL, n_init=20) -> RegimeModel:
    cols = list(feature_cols) if feature_cols else list(X_train.columns)
    scaler, Z = _fit_scaler(X_train, cols)
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
    order = _order_from_centers(km.cluster_centers_, scaler, cols, vol_col)
    return RegimeModel("kmeans", scaler, km, cols, order, k, {"seed": seed, "n_init": n_init})


def fit_gmm(X_train, k, seed=42, covariance_type="full", feature_cols=None,
            vol_col=DEFAULT_VOL_COL, n_init=5) -> RegimeModel:
    cols = list(feature_cols) if feature_cols else list(X_train.columns)
    scaler, Z = _fit_scaler(X_train, cols)
    gm = GaussianMixture(n_components=k, covariance_type=covariance_type, n_init=n_init,
                         max_iter=500, random_state=seed).fit(Z)
    order = _order_from_centers(gm.means_, scaler, cols, vol_col)
    return RegimeModel("gmm", scaler, gm, cols, order, k,
                       {"seed": seed, "covariance_type": covariance_type, "n_init": n_init})


# --------------------------------------------------------------------------- #
# Choix de k (train / validation uniquement)
# --------------------------------------------------------------------------- #
def _safe_silhouette(Z, labels, seed=42, sample_size=3000) -> float:
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2 or len(Z) < 10:
        return float("nan")
    try:
        if len(Z) > sample_size:
            return float(silhouette_score(Z, labels, sample_size=sample_size, random_state=seed))
        return float(silhouette_score(Z, labels))
    except ValueError:
        return float("nan")


def stability_ari(fit_fn, X_train, X_val, fractions=(0.6, 0.8)) -> float:
    """Stabilité : on réajuste sur des fenêtres de train croissantes (60 %, 80 %)
    et on compare les régimes prédits sur la validation à ceux du modèle complet
    (indice de Rand ajusté, 1 = identique)."""
    ref = fit_fn(X_train).predict(X_val)
    scores = []
    for f in fractions:
        n = max(int(len(X_train) * f), 50)
        m = fit_fn(X_train.iloc[:n])
        scores.append(adjusted_rand_score(ref, m.predict(X_val)))
    return float(np.mean(scores))


def _min_share(labels: pd.Series, k: int) -> float:
    counts = labels.value_counts(normalize=True).reindex(range(k), fill_value=0.0)
    return float(counts.min())


def evaluate_kmeans(X_train, X_val, ks, seed=42, feature_cols=None, vol_col=DEFAULT_VOL_COL, n_init=20):
    rows = []
    for k in ks:
        fit = lambda X, k=k: fit_kmeans(X, k, seed, feature_cols, vol_col, n_init)
        m = fit(X_train)
        lab_tr, lab_val = m.predict(X_train), m.predict(X_val)
        rows.append({
            "k": k,
            "inertia_train": float(m.model.inertia_),
            "silhouette_train": _safe_silhouette(m._z(X_train), lab_tr, seed),
            "silhouette_val": _safe_silhouette(m._z(X_val), lab_val, seed),
            "min_share_val": _min_share(lab_val, k),
            "stability_ari": stability_ari(fit, X_train, X_val),
        })
    return pd.DataFrame(rows)


def evaluate_gmm(X_train, X_val, ks, cov_types=("full", "diag"), seed=42,
                 feature_cols=None, vol_col=DEFAULT_VOL_COL, n_init=5):
    rows = []
    for k in ks:
        for cov in cov_types:
            fit = lambda X, k=k, cov=cov: fit_gmm(X, k, seed, cov, feature_cols, vol_col, n_init)
            m = fit(X_train)
            lab_val = m.predict(X_val)
            rows.append({
                "k": k, "covariance_type": cov,
                "bic_train": float(m.model.bic(m._z(X_train))),
                "aic_train": float(m.model.aic(m._z(X_train))),
                "loglik_val": float(m.model.score(m._z(X_val))),
                "silhouette_val": _safe_silhouette(m._z(X_val), lab_val, seed),
                "min_share_val": _min_share(lab_val, k),
                "stability_ari": stability_ari(fit, X_train, X_val),
            })
    return pd.DataFrame(rows)


def choose_k_kmeans(table: pd.DataFrame, min_share=0.05, k_override=None) -> int:
    """Règle : parmi les k dont chaque cluster pèse au moins `min_share` de la
    validation, on prend la meilleure silhouette de validation."""
    if k_override:
        return int(k_override)
    ok = table[table["min_share_val"] >= min_share]
    ok = ok if len(ok) else table
    return int(ok.loc[ok["silhouette_val"].fillna(-np.inf).idxmax(), "k"])


def choose_gmm(table: pd.DataFrame, min_share=0.05, k_override=None, cov_override=None):
    """Règle : parmi les modèles dont chaque composante pèse au moins `min_share`
    de la validation, on prend le BIC (train) le plus bas. Retourne (k, covariance)."""
    t = table if not k_override else table[table["k"] == int(k_override)]
    if cov_override:
        t = t[t["covariance_type"] == cov_override]
    ok = t[t["min_share_val"] >= min_share]
    ok = ok if len(ok) else t
    row = ok.loc[ok["bic_train"].idxmin()]
    return int(row["k"]), str(row["covariance_type"])


# --------------------------------------------------------------------------- #
# Profils des régimes (interprétation)
# --------------------------------------------------------------------------- #
def cluster_profiles(features: pd.DataFrame, regimes: pd.Series, model_name: str,
                     feature_cols=None, daily_ret: pd.Series | None = None) -> pd.DataFrame:
    """Statistiques descriptives par régime : effectif, moyenne / médiane / écart-type
    de chaque variable et, si fourni, rendement et volatilité annualisés de l'actif
    sur les jours du régime (purement descriptif, pas un signal)."""
    cols = list(feature_cols) if feature_cols else list(features.columns)
    df = features[cols].join(regimes.rename("regime"), how="inner")
    if daily_ret is not None:
        df = df.join(daily_ret.rename("_r"), how="left")
    k = int(regimes.max()) + 1
    names = regime_labels(k)
    rows = []
    for r, g in df.groupby("regime"):
        row = {"model": model_name, "regime": int(r), "label": names[int(r)] if int(r) < len(names) else f"regime_{int(r)}",
               "n_days": len(g), "share": len(g) / len(df)}
        for c in cols:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_median"] = g[c].median()
            row[f"{c}_std"] = g[c].std()
        if "drawdown" in cols:
            row["drawdown_worst"] = g["drawdown"].min()
        if daily_ret is not None:
            row["ann_return"] = g["_r"].mean() * 252
            row["ann_vol"] = g["_r"].std() * np.sqrt(252)
        rows.append(row)
    return pd.DataFrame(rows)


def regimes_frame(model: RegimeModel, X: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Table d'échange : date, regime, split (+ p_0..p_{k-1} pour le GMM)."""
    out = pd.DataFrame({"regime": model.predict(X), "split": assign_split(X.index, cfg)})
    if model.kind == "gmm":
        out = out.join(model.predict_proba(X))
    out.index.name = "date"
    return out
