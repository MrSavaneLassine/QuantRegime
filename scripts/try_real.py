import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.allocation import regimes_to_weights, baseline_weights, DEFAULT_RULE
from src.backtest import backtest
from src.metrics import compute_metrics

A = ["SPY", "IEF", "SHY"]
DEV_END = "2019-12-31"        # à remplacer par la date du config.yaml

raw = pd.read_csv("data/raw/prices.csv", header=[0, 1], skiprows=[2],
                  index_col=0, parse_dates=True)
prices = raw["Close"][A].sort_index().dropna().loc[:DEV_END]

# 2) Régime PROVISOIRE (à remplacer par ceux de Lassine) :
#    volatilité 21 j de SPY, découpée en terciles calculés sur le passé uniquement
vol = prices["SPY"].pct_change().rolling(21).std() * np.sqrt(252)
q1 = vol.expanding(min_periods=252).quantile(1/3)
q2 = vol.expanding(min_periods=252).quantile(2/3)
reg = pd.Series(0, index=vol.index)
reg[vol > q1] = 1
reg[vol > q2] = 2
reg = reg[q1.notna()]                       # on retire la période de chauffe
prices = prices.loc[reg.index[0]:]

# 3) Stratégies
strategies = {
    "regime_proxy": regimes_to_weights(reg, DEFAULT_RULE, A),
    "60_40":        baseline_weights(prices.index, {"SPY": .6, "IEF": .4}, A),
    "SPY_seul":     baseline_weights(prices.index, {"SPY": 1.0}, A),
}

rows = {}
for name, w in strategies.items():
    bt = backtest(prices, w, cost_bps=10, freq="M")
    rows[name] = compute_metrics(bt["net_ret"], bt["turnover"])

print(pd.DataFrame(rows).T.round(3))