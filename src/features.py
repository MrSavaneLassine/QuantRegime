"""Calcul des variables de régime (sur SPY, passé uniquement).

Contrat d'interface (figé) : colonnes exactement `ret_63d`, `vol_21d`, `drawdown`,
index nommé `date`. Les noms ne changent pas même si les fenêtres changent
(robustesse), pour ne pas casser le code de Lassine et Koudouss.
"""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["ret_63d", "vol_21d", "drawdown"]


def build_features(prices, cfg, ret_window=None, vol_window=None, dd_window=None):
    """Retourne le DataFrame des variables, warm-up supprimé.

    Chaque valeur à la date t n'utilise que des prix jusqu'à t (fenêtres
    glissantes vers le passé, aucun shift négatif, aucun centrage).
    Les fenêtres par défaut viennent de config.yaml ; on peut les surcharger
    pour les tests de robustesse.
    """
    f = cfg["features"]
    ret_w = ret_window or f["ret_window"]
    vol_w = vol_window or f["vol_window"]
    dd_w = dd_window or f["dd_window"]
    td = f["trading_days"]

    risky = cfg["data"]["tickers_risky"]          # série utilisée pour les régimes (SPY)
    if isinstance(risky, (list, tuple)):
        risky = risky[0]
    p = prices[risky].astype(float)

    ret_n = p / p.shift(ret_w) - 1.0
    daily = p.pct_change()
    vol = daily.rolling(vol_w).std() * np.sqrt(td)
    # min_periods = dd_w : pas de drawdown calculé sur une fenêtre incomplète
    drawdown = p / p.rolling(dd_w, min_periods=dd_w).max() - 1.0

    feats = pd.DataFrame(
        {"ret_63d": ret_n, "vol_21d": vol, "drawdown": drawdown}
    )[FEATURE_COLUMNS]
    feats = feats.dropna()          # supprime le warm-up (les plus anciennes dates)
    feats.index.name = "date"
    return feats