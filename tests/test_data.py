"""Tests des données, des variables, du découpage et du config."""
import copy

import numpy as np
import pandas as pd
import pytest

from scripts.check_truncation import truncation_test
from scripts.make_fake_features import make_fake
from src.config import load_config, protocol_hash, validate_config
from src.data_loader import clean_prices
from src.features import FEATURE_COLUMNS, build_features
from src.split import split_data

CFG = load_config()


@pytest.fixture(scope="module")
def prices():
    return make_fake(0)[0]


def test_features_match_definitions(prices):
    """Les variables sont recalculées à la main à une date quelconque."""
    f, p = build_features(prices, CFG), prices["SPY"]
    t = f.index[500]
    i = p.index.get_loc(t)
    daily = p.pct_change()
    assert list(f.columns) == FEATURE_COLUMNS
    assert np.isclose(f.loc[t, "ret_63d"], p.iloc[i] / p.iloc[i - 63] - 1)
    assert np.isclose(f.loc[t, "vol_21d"], daily.iloc[i - 20:i + 1].std() * np.sqrt(252))
    assert np.isclose(f.loc[t, "drawdown"], p.iloc[i] / p.iloc[i - 251:i + 1].max() - 1)


def test_truncation(prices):
    """Couper les prix après t ne change pas les variables à t."""
    assert truncation_test(prices, CFG, n_dates=10, verbose=False)


def test_truncation_detects_a_leak(prices):
    """Le test de troncature doit échouer si l'on introduit volontairement une fuite."""
    def leaky(p, cfg):
        f = build_features(p, cfg)
        f["vol_21d"] = f["vol_21d"].rolling(5, center=True, min_periods=1).mean()
        return f
    assert not truncation_test(prices, CFG, build_fn=leaky, n_dates=10, verbose=False)


def test_split_covers_everything_in_order(prices):
    f = build_features(prices, CFG)
    tr, va, te = split_data(f, CFG)
    assert len(tr) + len(va) + len(te) == len(f)
    assert tr.index.max() <= pd.Timestamp(CFG["split"]["train_end"]) < va.index.min()
    assert va.index.max() <= pd.Timestamp(CFG["split"]["val_end"]) < te.index.min()


def test_clean_prices_removes_duplicates_and_gaps():
    idx = pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-02", "2020-01-06"])
    close = pd.DataFrame({"SPY": [2., 1., 1., 3.], "IEF": [2., 1., 1., np.nan], "SHY": [2., 1., 1., 3.]}, index=idx)
    out = clean_prices(pd.concat({"Close": close}, axis=1), ["SPY", "IEF", "SHY"])
    assert list(out.index) == list(pd.to_datetime(["2020-01-02", "2020-01-03"]))


@pytest.mark.parametrize("change", [
    lambda c: c["backtest"].update(lag=0),
    lambda c: c["allocation_rule"][2][1].update(SPY=0.5),
    lambda c: c["baseline_weights"]["main"].update(SPY=-0.6),
    lambda c: c["models"].update(k_final=7),
])
def test_invalid_config_is_rejected(change):
    bad = copy.deepcopy(CFG)
    change(bad)
    with pytest.raises(ValueError):
        validate_config(bad)


def test_protocol_hash_detects_changes():
    other = copy.deepcopy(CFG)
    assert protocol_hash(other) == protocol_hash(CFG)
    other["backtest"]["cost_bps"] = 6
    assert protocol_hash(other) != protocol_hash(CFG)
