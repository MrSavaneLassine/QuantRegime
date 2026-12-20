"""Métriques de performance et de risque, et incertitude sur les écarts de Sharpe."""
import numpy as np
import pandas as pd


def drawdown_series(net_ret):
    """Écart au plus haut historique du portefeuille (la valeur de départ, 1, compte)."""
    value = (1 + net_ret).cumprod()
    return value / np.maximum(value.cummax(), 1.0) - 1


def compute_metrics(net_ret, turnover, rf_annual=0.02, periods=252):
    """Métriques d'une stratégie sur une période.

    net_ret  : rendements nets quotidiens        turnover : turnover quotidien
    rf_annual: taux sans risque annuel supposé   periods  : jours de bourse par an

    Rendement annualisé géométrique ; Sharpe = (rendement annualisé - rf) / volatilité annualisée.
    """
    years = len(net_ret) / periods
    ann_ret = (1 + net_ret).prod() ** (1 / years) - 1
    ann_vol = net_ret.std() * np.sqrt(periods)
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": (ann_ret - rf_annual) / ann_vol if ann_vol > 0 else np.nan,
        "max_drawdown": drawdown_series(net_ret).min(),
        "turnover_annual": turnover.sum() / years,
    }


def _sharpe(r, rf_annual, periods):
    """Sharpe ligne par ligne (même définition que compute_metrics)."""
    ann = np.exp(np.log1p(r).mean(axis=-1) * periods) - 1
    return (ann - rf_annual) / (r.std(axis=-1, ddof=1) * np.sqrt(periods))


def bootstrap_sharpe_diff(a, b, rf_annual=0.02, periods=252, block=21, n_boot=5000, seed=42):
    """Intervalle à 95 % de Sharpe(a) - Sharpe(b) par bootstrap circulaire par blocs.

    On rééchantillonne des blocs de `block` jours consécutifs (les mêmes pour a et b), ce qui
    conserve la dépendance temporelle et la corrélation entre stratégies. Si l'intervalle contient
    0, l'écart observé ne se distingue pas du bruit d'échantillonnage.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("les deux séries doivent couvrir les mêmes dates")
    n, rng = len(a), np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for s in range(0, n_boot, 500):
        m = min(500, n_boot - s)
        starts = rng.integers(0, n, size=(m, -(-n // block)))
        idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(m, -1)[:, :n]
        diffs[s:s + m] = _sharpe(a[idx], rf_annual, periods) - _sharpe(b[idx], rf_annual, periods)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(_sharpe(a, rf_annual, periods) - _sharpe(b, rf_annual, periods)),
            "ci_low": float(low), "ci_high": float(high),
            "share_positive": float((diffs > 0).mean())}
