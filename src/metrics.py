# src/metrics.py
import numpy as np
import pandas as pd

def compute_metrics(net_ret: pd.Series, turnover: pd.Series,
                    rf_annual: float = 0.02, periods: int = 252) -> dict:
    
    """ Cette fonction calcule les kpi des rendements nets quotidiens et le turnover d'un backtest
        net_ret represente les rendements nets quotidiens
        turnover: serie pandas du turnover quotidien
        rf_annual: Taux sans risque annuel
        periods: nombre de périodes par an (252 jours ouvrés)
    """

    ## value represente ce que vaut mon portefeuille a chaque dzte si je demarre avec "initial" et suis la strategie d'investissement
    value = (1 + net_ret).cumprod()
    years = len(net_ret) / periods
    ann_ret = value.iloc[-1] ** (1 / years) - 1
    ann_vol = net_ret.std() * np.sqrt(periods)
    sharpe = (ann_ret - rf_annual) / ann_vol if ann_vol > 0 else np.nan
    max_dd = (value / value.cummax() - 1).min()
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,            # rf explicite : rf_annual
        "max_drawdown": max_dd,
        "turnover_annual": turnover.sum() / years,
    }