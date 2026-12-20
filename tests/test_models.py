"""Tests de la partie modèles : fuite de données, ordre des régimes, contrat des fichiers.
Lancer :  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest

from scripts.make_fake_features import make_fake
from scripts.run_models import run
from src import models as M
from src import regime_analysis as A

CFG = {"seed": 42, "split": {"train_end": "2015-12-31", "val_end": "2019-12-31"},
       "models": {"k_candidates": [2, 3], "n_permutations": 3, "n_init_kmeans": 5}}


@pytest.fixture(scope="module")
def data():
    prices, feats, _ = make_fake(0)
    return prices, feats


@pytest.fixture(scope="module")
def splits(data):
    return M.chrono_split(data[1], CFG)


def test_split_is_chronological_and_disjoint(splits):
    tr, va, te = splits
    assert tr.index.max() < va.index.min() <= va.index.max() < te.index.min()
    assert len(tr) + len(va) + len(te) == len(data_dropna(splits))


def data_dropna(splits):
    return pd.concat(splits)


def test_scaler_fitted_on_train_only(splits):
    tr, va, te = splits
    m = M.fit_kmeans(tr, 3, 42, list(tr.columns))
    assert np.allclose(m.scaler.mean_, tr.mean().to_numpy())
    full = pd.concat(splits)
    assert not np.allclose(m.scaler.mean_, full.mean().to_numpy())


def test_predict_does_not_refit(splits):
    tr, va, te = splits
    m = M.fit_gmm(tr, 3, 42, "full", list(tr.columns))
    before = m.model.means_.copy()
    m.predict(te)
    m.predict_proba(te)
    assert np.array_equal(before, m.model.means_)


@pytest.mark.parametrize("kind", ["kmeans", "gmm"])
def test_regimes_ordered_by_volatility(splits, kind):
    tr = splits[0]
    cols = list(tr.columns)
    m = M.fit_kmeans(tr, 3, 42, cols) if kind == "kmeans" else M.fit_gmm(tr, 3, 42, "full", cols)
    vol = m.centers_raw()["vol_21d"].to_numpy()
    assert np.all(np.diff(vol) > 0)


def test_gmm_probabilities(splits):
    tr, va, _ = splits
    m = M.fit_gmm(tr, 3, 42, "full", list(tr.columns))
    p = m.predict_proba(va)
    assert np.allclose(p.sum(axis=1), 1.0)
    # la colonne la plus probable correspond au régime prédit (même numérotation)
    assert (p.to_numpy().argmax(axis=1) == m.predict(va).to_numpy()).all()


def test_truncation_invariance(splits):
    """Le régime à la date t ne dépend pas des données futures."""
    tr, va, te = splits
    m = M.fit_kmeans(tr, 3, 42, list(tr.columns))
    full = m.predict(te)
    cut = te.iloc[:500]
    assert (m.predict(cut) == full.iloc[:500]).all()


def test_permutation_shares_in_unit_interval(splits):
    tr, va, _ = splits
    m = M.fit_kmeans(tr, 3, 42, list(tr.columns))
    out = A.permutation_impact(m, va, n_repeats=3)
    assert out["share_changed_mean"].between(0, 1).all()


def test_pipeline_contract(data, tmp_path):
    prices, feats = data
    res = run(CFG, feats, prices, tmp_path, verbose=False)
    for name in ("kmeans", "gmm"):
        df = pd.read_csv(tmp_path / f"regimes_{name}.csv", parse_dates=["date"])
        assert {"date", "regime", "split"} <= set(df.columns)
        assert df["split"].isin(["train", "val", "test"]).all()
        assert df["date"].is_monotonic_increasing
    g = pd.read_csv(tmp_path / "regimes_gmm.csv")
    pc = [c for c in g.columns if c.startswith("p_")]
    assert np.allclose(g[pc].sum(axis=1), 1.0)
    prof = pd.read_csv(tmp_path / "cluster_profiles.csv")
    assert {"model", "regime", "label", "n_days", "share", "vol_21d_mean"} <= set(prof.columns)
    # profils calculés sans le test : effectifs <= jours de développement
    n_dev = (g["split"] != "test").sum()
    assert prof[prof["model"] == "gmm"]["n_days"].sum() == n_dev
