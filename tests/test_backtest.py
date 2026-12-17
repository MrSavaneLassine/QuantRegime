import numpy as np, pandas as pd
from src.allocation import regimes_to_weights, baseline_weights, DEFAULT_RULE
from src.backtest import backtest
from src.metrics import compute_metrics

A = ["SPY", "IEF", "SHY"]

def make(n=500, seed=0):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(seed)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, .01, (n, 3)), axis=0),
                          index=idx, columns=A)
    reg = pd.Series(np.repeat(rng.integers(0, 3, n // 20 + 1), 20)[:n], index=idx)
    return prices, reg

def test_no_lookahead():
    """Changer le régime en t0 ne doit rien changer avant t0+1."""
    prices, reg = make()
    t0 = 150
    reg2 = reg.copy(); reg2.iloc[t0] = (reg.iloc[t0] + 1) % 3
    for freq in ["D", "M"]:
        a = backtest(prices, regimes_to_weights(reg, DEFAULT_RULE, A), freq=freq)
        b = backtest(prices, regimes_to_weights(reg2, DEFAULT_RULE, A), freq=freq)
        assert np.allclose(a["net_ret"].iloc[:t0 + 1], b["net_ret"].iloc[:t0 + 1])

def test_costs_reduce_value():
    prices, reg = make()
    w = regimes_to_weights(reg, DEFAULT_RULE, A)
    assert backtest(prices, w, cost_bps=25)["value"].iloc[-1] < \
           backtest(prices, w, cost_bps=0)["value"].iloc[-1]

def test_baseline_has_no_turnover_after_start():
    prices, _ = make()
    w = baseline_weights(prices.index, {"SPY": .6, "IEF": .4}, A)
    assert backtest(prices, w)["turnover"].iloc[5:].sum() < 1e-12

def test_weights_sum_to_one():
    prices, reg = make()
    assert np.allclose(regimes_to_weights(reg, DEFAULT_RULE, A).sum(axis=1), 1.0)

def test_metrics():
    prices, reg = make()
    bt = backtest(prices, regimes_to_weights(reg, DEFAULT_RULE, A))
    m = compute_metrics(bt["net_ret"], bt["turnover"])
    assert set(m) == {"ann_return", "ann_vol", "sharpe", "max_drawdown", "turnover_annual"}
    assert m["max_drawdown"] <= 0