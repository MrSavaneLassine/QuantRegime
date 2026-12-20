"""..Fonctions d'exploration partagées par le notebook 01 et la page 1_Donnees.py.

Règle du protocole : l'exploration porte sur le train et la validation.
Le test final n'est affiché qu'à titre purement descriptif, jamais pour régler un paramètre.
"""
import numpy as np
import pandas as pd

from src.split import split_masks

# Épisodes de stress repères (dates approximatives, à but descriptif)
EPISODES = {
    "Crise financière 2008": ("2008-09-01", "2009-03-09"),
    "Covid-19": ("2020-02-19", "2020-04-30"),
    "Hausse des taux 2022": ("2022-01-03", "2022-12-30"),
}


def select_period(df, cfg, include_test=False):
    """Garde train + validation (par défaut) ou toute la série si include_test."""
    if include_test:
        return df
    train, val, _ = split_masks(df.index, cfg)
    return df[train | val]


def available_episodes(cfg, include_test=False):
    """Épisodes retenus : ceux qui commencent avant la fin de la validation, sauf si include_test."""
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    return {
        name: span for name, span in EPISODES.items()
        if include_test or pd.Timestamp(span[0]) <= val_end
    }


def descriptive_stats(prices, trading_days=252):
    """Statistiques descriptives par ETF (une ligne par ETF)."""
    rets = prices.pct_change().dropna()
    n = len(rets)
    total = prices.iloc[-1] / prices.iloc[0]
    return pd.DataFrame({
        "rendement annualisé": total ** (trading_days / n) - 1,
        "volatilité annualisée": rets.std() * np.sqrt(trading_days),
        "asymétrie": rets.skew(),
        "kurtosis (excès)": rets.kurt(),
        "pire jour": rets.min(),
        "meilleur jour": rets.max(),
        "drawdown max": (prices / prices.cummax() - 1).min(),
    })


def acf(x, nlags=40):
    """Autocorrélation empirique aux retards 1..nlags, et borne de confiance à 95 %."""
    x = pd.Series(x).dropna().to_numpy(dtype=float)
    x = x - x.mean()
    denom = np.sum(x ** 2)
    values = np.array([np.sum(x[:-k] * x[k:]) / denom for k in range(1, nlags + 1)])
    return values, 1.96 / np.sqrt(len(x))


def rolling_corr(returns, a, b, window=252):
    """Corrélation glissante entre deux colonnes de rendements."""
    return returns[a].rolling(window).corr(returns[b])


def normal_pdf(x, mean, std):
    """Densité de la loi normale (pour comparer une distribution de rendements)."""
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def episode_table(prices, feats, episodes, trading_days=252, risky="SPY", bond="IEF"):
    """Une ligne par épisode : comportement du marché pendant la période."""
    rets = prices.pct_change()
    rows = []
    for name, (a, b) in episodes.items():
        p, r = prices.loc[a:b], rets.loc[a:b]
        if len(p) < 5:
            continue
        rows.append({
            "épisode": name,
            "début": p.index[0].date(),
            "fin": p.index[-1].date(),
            f"rendement {risky}": p[risky].iloc[-1] / p[risky].iloc[0] - 1,
            f"volatilité {risky}": r[risky].std() * np.sqrt(trading_days),
            "drawdown min": feats["drawdown"].loc[a:b].min() if len(feats.loc[a:b]) else np.nan,
            f"corrélation {risky}/{bond}": r[risky].corr(r[bond]),
        })
    return pd.DataFrame(rows)