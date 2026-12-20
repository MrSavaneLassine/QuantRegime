"""Génère des données SYNTHÉTIQUES (3 régimes cachés) pour tester le pipeline
avant que Datouni livre les vraies données. À ne jamais utiliser pour le rapport.

    python scripts/make_fake_features.py --out data/fake
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_fake(seed: int = 0, start="2005-01-03", end="2025-12-31"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    mu = np.array([0.0006, 0.0002, -0.0010])
    sigma = np.array([0.007, 0.012, 0.025])
    stay = np.array([0.985, 0.97, 0.96])
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        if rng.random() < stay[state[t - 1]]:
            state[t] = state[t - 1]
        else:
            state[t] = rng.choice([s for s in range(3) if s != state[t - 1]])
    r_spy = rng.normal(mu[state], sigma[state])
    spy = 100 * np.cumprod(1 + r_spy)
    ief = 100 * np.cumprod(1 + rng.normal(0.0002, 0.004, n))
    shy = 100 * np.cumprod(1 + rng.normal(0.0001, 0.0008, n))
    prices = pd.DataFrame({"SPY": spy, "IEF": ief, "SHY": shy}, index=dates)
    prices.index.name = "date"

    ret = prices["SPY"].pct_change()
    feats = pd.DataFrame({
        "ret_63d": prices["SPY"].pct_change(63),
        "vol_21d": ret.rolling(21).std() * np.sqrt(252),
        "drawdown": prices["SPY"] / prices["SPY"].rolling(252, min_periods=252).max() - 1,
    }, index=dates)
    feats.index.name = "date"
    return prices, feats, pd.Series(state, index=dates, name="true_state")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prices, feats, _ = make_fake(a.seed)
    prices.to_parquet(out / "prices.parquet")
    feats.to_parquet(out / "features.parquet")
    print(f"Données synthétiques écrites dans {out}/")
