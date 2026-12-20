"""Tests du backtest, de l'allocation, des baselines et des métriques."""
import numpy as np
import pandas as pd
import pytest

from src.allocation import baseline_weights, exposure_matched_weights, proba_to_weights, regimes_to_weights
from src.backtest import backtest, rebalance_mask
from src.metrics import bootstrap_sharpe_diff, compute_metrics
from src.walkforward import folds

A = ["SPY", "IEF", "SHY"]
RULE = {0: {"SPY": 0.7, "IEF": 0.2, "SHY": 0.1}, 1: {"SPY": 0.05, "IEF": 0.2, "SHY": 0.75}}


def make(n=500, seed=0):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(seed)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, .01, (n, 3)), axis=0), index=idx, columns=A)
    reg = pd.Series(np.repeat(rng.integers(0, 2, n // 20 + 1), 20)[:n], index=idx)
    return prices, reg


@pytest.mark.parametrize("freq", ["daily", "weekly", "monthly", "quarterly"])
def test_no_lookahead(freq):
    """Changer le régime en t0 ne change aucun rendement jusqu'à t0 inclus."""
    prices, reg = make()
    t0 = int(np.flatnonzero(rebalance_mask(prices.index, freq))[2])       # un jour de décision
    reg2 = reg.copy()
    reg2.iloc[t0] = 1 - reg.iloc[t0]
    a = backtest(prices, regimes_to_weights(reg, RULE, A), freq=freq)["net_ret"]
    b = backtest(prices, regimes_to_weights(reg2, RULE, A), freq=freq)["net_ret"]
    assert np.allclose(a.iloc[:t0 + 1], b.iloc[:t0 + 1])
    assert not np.isclose(a.iloc[t0 + 1], b.iloc[t0 + 1])                 # effet dès t0 + 1


def test_lag_zero_is_refused():
    prices, reg = make()
    with pytest.raises(ValueError):
        backtest(prices, regimes_to_weights(reg, RULE, A), lag=0)


def test_hand_computed_example():
    """Petit cas recalculé à la main : achat initial, dérive, puis rebalancement coûteux."""
    idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03"])
    prices = pd.DataFrame({"SPY": [100., 110., 110.], "IEF": [100., 100., 100.], "SHY": [100., 100., 100.]}, index=idx)
    w = baseline_weights(idx, {"SPY": 0.5, "IEF": 0.5}, A)
    bt = backtest(prices, w, cost_bps=100, freq="monthly")
    # 31/01 : achat (turnover 1, coût 1 %) et SPY +10 % -> 0,5 x 10 % - 1 % = 4 %
    assert np.isclose(bt["net_ret"].iloc[1], 0.04)
    # 03/02 : SPY a dérivé à 0,55/1,05 ; on revient à 0,5 -> turnover = 2 x (0,55/1,05 - 0,5)
    expected = 2 * (0.55 / 1.05 - 0.5)
    assert np.isclose(bt["turnover"].iloc[2], expected)
    assert np.isclose(bt["net_ret"].iloc[2], -expected * 0.01)


def test_buy_and_hold_tracks_the_asset():
    prices, _ = make()
    bt = backtest(prices, baseline_weights(prices.index, {"SPY": 1.0}, A), cost_bps=0)
    assert np.isclose(bt["value"].iloc[-1], prices["SPY"].iloc[-1] / prices["SPY"].iloc[0])
    assert np.isclose(bt["turnover"].sum(), 1.0)                          # seulement l'achat initial


def test_weights_always_sum_to_one():
    prices, reg = make()
    bt = backtest(prices, regimes_to_weights(reg, RULE, A))
    assert np.allclose(bt[[f"w_{a}" for a in A]].iloc[1:].sum(axis=1), 1.0)


def test_costs_reduce_value():
    prices, reg = make()
    w = regimes_to_weights(reg, RULE, A)
    v = [backtest(prices, w, cost_bps=c)["value"].iloc[-1] for c in (0, 10, 25)]
    assert v[0] > v[1] > v[2]


def test_exposure_matched_equals_mean_weights():
    _, reg = make()
    w, share = exposure_matched_weights(reg, RULE, A), (reg == 1).mean()
    assert np.isclose(sum(w.values()), 1.0)
    assert np.isclose(w["SPY"], (1 - share) * 0.70 + share * 0.05)


def test_proba_weights_reduce_to_regime_weights():
    _, reg = make()
    p = pd.DataFrame({"p_0": (reg == 0).astype(float), "p_1": (reg == 1).astype(float)})
    assert np.allclose(proba_to_weights(p, RULE, A), regimes_to_weights(reg, RULE, A))


def test_metrics_on_known_series():
    r = pd.Series([-0.10, 0.0, 0.05])
    m = compute_metrics(r, pd.Series([1.0, 0.0, 0.0]), rf_annual=0.0, periods=3)
    assert np.isclose(m["ann_return"], 0.9 * 1.05 - 1)
    assert np.isclose(m["max_drawdown"], -0.10)      # la perte du premier jour compte
    assert np.isclose(m["turnover_annual"], 1.0)


def test_bootstrap_of_identical_series_is_zero():
    r = make()[0]["SPY"].pct_change().dropna()
    d = bootstrap_sharpe_diff(r, r, n_boot=200)
    assert d["diff"] == d["ci_low"] == d["ci_high"] == 0


def test_walkforward_trains_only_on_the_past():
    idx = pd.bdate_range("2010-01-01", "2015-12-31")
    fs = folds(idx, 2012, 2015)
    assert [y for y, _, _ in fs] == [2012, 2013, 2014, 2015]
    for _, tr, ev in fs:
        assert idx[tr].max() < idx[ev].min()
