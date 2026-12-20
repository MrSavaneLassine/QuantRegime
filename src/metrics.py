# src/metrics.py
import numpy as np
import pandas as pd

def compute_metrics(net_ret, turnover,rf_annual = 0.02, periods = 252) :
    
    """ Cette fonction calcule les kpi des rendements nets quotidiens et le turnover d'un backtest
        net_ret represente les rendements nets quotidiens
        turnover: serie pandas du turnover quotidien
        rf_annual: Taux sans risque annuel
        periods: nombre de périodes par an (252 jours ouvrés)
    """

    ## value represente ce que vaut mon portefeuille a chaque dzte si je demarre avec "initial" et suis la strategie d'investissement. c'est une serie pandas
    value = (1 + net_ret).cumprod()
    ## years represente le nombre d'année que couvre mon historique(une année sur le marché fait 252 jours)
    years = len(net_ret) / periods
    ## ann_ret designe le rendemant annualisé geometrique
    ann_ret = value.iloc[-1] ** (1 / years) - 1
    ## ann_vol represente la volatilité annualisée
    ann_vol = net_ret.std() * np.sqrt(periods)
    ## le ratio de sharpe mesure la rentibilité par rapport au rique pris
    sharpe = (ann_ret - rf_annual) / ann_vol if ann_vol > 0 else np.nan
    ## le drawdown maximal, la pire chute subie par le portefeuille
    ## il s'agit de ou je me situe par rapport a la plus grande valeur de ce que j'ai obtenu
    ## 0 signifie que je suis au sommet, -0.1, je suis a -10% du sommet, etc
    ## C'est la métrique qui répond à la question « combien aurais-je pu perdre en achetant au pire moment ? ». Elle complète la volatilité, qui traite pareil les hausses et les baisses.
    max_dd = (value / value.cummax() - 1).min()
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,            # rf explicite : rf_annual
        "max_drawdown": max_dd,
        "turnover_annual": turnover.sum() / years,
    }