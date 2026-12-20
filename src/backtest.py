"""Backtest : décalage du signal, rebalancement, dérive des poids, turnover et coûts."""
import numpy as np
import pandas as pd

FREQ_ALIASES = {"daily": "D", "weekly": "W", "monthly": "M", "quarterly": "Q"}


def rebalance_mask(index, freq="monthly"):
    """True le dernier jour de bourse de chaque période : c'est là que l'on décide des poids."""
    freq = FREQ_ALIASES.get(str(freq).lower(), freq)
    period = pd.Series(index.to_period(freq), index=index)
    return period != period.shift(-1)


def backtest(prices, target_weights, cost_bps=5, lag=1, freq="monthly", initial=1.0, drift=True):
    """Simule un portefeuille qui suit `target_weights`.

    prices         : prix ajustés (date x actif)
    target_weights : poids cibles (date x actif) ; la ligne t n'utilise que l'information de t
    cost_bps       : coût en points de base, appliqué à chaque unité de turnover
    lag            : nombre de jours entre le signal et le premier rendement perçu (>= 1)
    freq           : daily, weekly, monthly ou quarterly
    drift          : True  = entre deux rebalancements, les poids dérivent avec les prix ;
                     False = poids maintenus constants (rebalancement quotidien implicite et gratuit)

    Déroulement avec lag = 1 et un rebalancement mensuel : le dernier jour de bourse de janvier, on
    lit le régime à la clôture ; les nouveaux poids gagnent le rendement du premier jour de février.

    turnover = somme des |poids après - poids avant| (achats + ventes). Passer de 100 % SPY à
    100 % SHY donne donc un turnover de 2. L'achat initial du portefeuille compte pour 1.

    Retourne un DataFrame : value, net_ret, turnover et les poids détenus (w_<actif>).
    """
    if lag < 1:
        raise ValueError("lag doit être >= 1 : sinon le signal de t serait appliqué à t (fuite)")
    assets = list(prices.columns)
    rets = prices.pct_change().fillna(0.0).to_numpy()
    # le signal du jour t devient utilisable au jour t + lag
    target = target_weights[assets].reindex(prices.index).ffill().shift(lag).to_numpy()
    trade = rebalance_mask(prices.index, freq).shift(lag, fill_value=False).to_numpy(copy=True)
    trade[:lag] = False
    trade[lag] = True                         # première allocation dès que le signal existe

    n, w = len(prices), np.zeros(len(assets))
    held, gross, turnover = np.zeros((n, len(assets))), np.zeros(n), np.zeros(n)
    for t in range(n):
        if trade[t]:
            turnover[t] = np.abs(target[t] - w).sum()
            w = target[t].copy()
        held[t] = w
        gross[t] = w @ rets[t]
        if drift:
            w = w * (1.0 + rets[t]) / (1.0 + gross[t])

    net = gross - turnover * cost_bps / 1e4
    out = pd.DataFrame({"value": initial * np.cumprod(1.0 + net), "net_ret": net,
                        "turnover": turnover}, index=prices.index)
    return out.join(pd.DataFrame(held, index=prices.index, columns=[f"w_{a}" for a in assets]))
