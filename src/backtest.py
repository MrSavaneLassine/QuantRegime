# src/backtest.py
import numpy as np
import pandas as pd

def rebalance_mask(index, freq="M"):
    """Fonction a revoir ensemble sur la regle de changement pour l'llocation, soit . Vote majoritaire sur les N derniers jours,soit On ne change de régime que s'il dure k jours d'affilée, Probabilités GMM"""
    ## rebalance decide quel jour on a le droit de changer de poids 
    ## cette fonction fabrique un masque qui sera utilisé par backtest pour savoir quand mettre a jour les poids
    period = pd.Series(index.to_period(freq), index=index)
    return period != period.shift(-1)       # True le dernier jour de chaque période

""""
def rebalance_mask(index, freq="M"):
    # freq entier : on rebalance tous les `freq` jours de bourse (5, 15, ...)
    if isinstance(freq, (int, np.integer)):
        if freq < 1:
            raise ValueError("freq doit être >= 1")
        return pd.Series(np.arange(len(index)) % freq == freq - 1, index=index)

    # freq texte : "W", "M", "Q"... (périodes calendaires)
    period = pd.Series(index.to_period(freq), index=index)
    return period != period.shift(-1)

"""
def backtest(prices,target_weights,cost_bps= 10,lag = 1,freq ="M",initial = 1.0):
    returns = prices.pct_change().fillna(0.0)
    ## pct_change calcule prix_t/(prix_(t-1)-1)
    """
    Elle répond à si j'avais suivi ces poids cibles, avec un décalage, un calendrier de rebalancement et des coûts, combien vaudrait mon portefeuille jour après jour ?
    prices: rendements journaliers, une colonne par actifs
    target_weights : la sortie de regime_weight. C'est un dataframe avec pour index les dates, colonnes les actifs et valeurs les poids cibles en valeur
    cost_bps: 
    """

    ## On aligne les poids cibles sur les memes dates que les prix
    target = target_weights.reindex(returns.index).ffill()
    

    ## chaque ligne de poids recoit celle de la precedente
    ## la date t recoit les poids estimés pour la date t-1
    ## un regime anoncé a une date t (regime du moment) n'est utilisable qu'a la date t+1

    ## le mask indique quel jour on prend la decision et le lag quand la decision prend effet
    target = target.shift(lag)

    # 2) Rebalancement : on ne met à jour les poids qu'aux dates de rebalancement
    ## on choisit la periode de rebalancement(jour,semaines,mois...)
    ## on decale les masques aussi. on met true au dernier jour de la periode qui nous interesse
    "le dernier jour de bourse de janvier (31), tu décides avec le régime vu à la clôture du 31. Le portefeuille détient ces nouveaux poids à partir du 3 février : c'est le rendement du 3 février qui est affecté. Sans lag, tu aurais déjà détenu ces poids pendant la journée du 31, donc avant de connaître le régime."
    mask = rebalance_mask(returns.index, freq).shift(lag, fill_value=False)

    ## avant d'obtenir un signal on alloue deja au portefeuille
    mask.iloc[lag] = True                       # première allocation dès que le signal existe
    
    ## On ne garde les poids qu'aux dates autorisées
    ## On traine le dernier poids obtenu jusqu'a changer de regime
    ## Les poids derievnt avec les marchés mais on garde le vecteur held constant par soucis de simplification
    held = target.where(mask, axis=0).ffill().fillna(0.0)
    # 3) Turnover et coûts

    ## le turnover mesure de combien a bougé le portefeuille. c'est la somme des variations absolues de poids entre la position d'hier et aujourdh'ui
    turnover = held.diff().abs().sum(axis=1).fillna(0.0)

    ## costs represente le cout de transaction
    ## costs_bps represente le cout en point de base par unite de turnover
    ## on applique un taux de frais au volume deplacé
    ## 1e4 convertit les bps en decimal
    costs = turnover * cost_bps / 1e4

    # 4) Rendement net et valeur du portefeuille
    ## gross represente ce que la strategie gagne avant frais
    ## net represente ce que j'empoche reellement
    gross = (held * returns).sum(axis=1)
    net = gross - costs
    value = initial * (1 + net).cumprod()
    return pd.DataFrame({"value": value, "net_ret": net, "turnover": turnover})



""""
def backtest_loop(prices, target_weights, cost_bps=10, lag=1, freq="M", initial=1.0):
    returns = prices.pct_change().fillna(0.0)
    target = target_weights.reindex(returns.index).ffill()
    mask = rebalance_mask(returns.index, freq)
    dates = list(returns.index)
    held_prev = np.zeros(prices.shape[1])        # on démarre en cash
    value = initial
    out = []
    for i, d in enumerate(dates):
        # peut-on rebalancer aujourd'hui ? (signal vu il y a `lag` jours)
        can = (i - lag >= 0) and (mask.iloc[i - lag] or i == lag)
        if can:
            held = target.iloc[i - lag].values   # cible connue à t - lag
        else:
            held = held_prev                     # on garde les poids
        turnover = np.abs(held - held_prev).sum()
        net = (held * returns.iloc[i].values).sum() - turnover * cost_bps / 1e4
        value *= 1 + net
        out.append((d, value, net, turnover))
        held_prev = held
    return pd.DataFrame(out, columns=["date", "value", "net_ret", "turnover"]).set_index("date")

"""