"""Test de troncature : preuve qu'aucune variable n'utilise le futur.

Principe : pour une date t, on coupe les prix après t, on recalcule les variables,
et la valeur à t doit être IDENTIQUE à celle obtenue avec toutes les données.
Si une variable regardait le futur, elle changerait quand on le supprime.

Lancer depuis la racine :  python scripts/check_truncation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import load_config, get_path
from src.features import build_features


def truncation_test(prices, cfg, build_fn=build_features, n_dates=30, seed=None, verbose=True):
    """Retourne True si, pour n_dates dates tirées au hasard, aucune variable ne change."""
    seed = cfg["seed"] if seed is None else seed
    full = build_fn(prices, cfg)
    rng = np.random.default_rng(seed)

    # dates tirées dans l'ensemble disponible + les deux extrémités (cas limites)
    candidates = full.index[1:-1]
    picked = list(rng.choice(candidates, size=min(n_dates, len(candidates)), replace=False))
    picked += [full.index[0], full.index[-1]]

    failures = []
    for t in picked:
        t = pd.Timestamp(t)
        truncated = build_fn(prices.loc[:t], cfg)
        if t not in truncated.index:
            failures.append((t, "date absente après troncature"))
            continue
        if not np.allclose(truncated.loc[t].values, full.loc[t].values, rtol=0, atol=1e-12):
            diff = (truncated.loc[t] - full.loc[t]).abs().to_dict()
            failures.append((t, diff))

    ok = not failures
    if verbose:
        print(f"Test de troncature : {len(picked)} dates testées, "
              f"{len(failures)} échec(s) -> {'OK, aucune fuite' if ok else 'FUITE DÉTECTÉE'}")
        for t, why in failures[:5]:
            print("  ", t.date(), why)
    return ok


def main():
    cfg = load_config()
    prices = pd.read_parquet(get_path(cfg, "processed_dir") / "prices.parquet")
    ok = truncation_test(prices, cfg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
