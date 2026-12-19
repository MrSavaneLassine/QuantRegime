# scripts/run_backtest.py


"""Usage :
    python -m scripts.run_backtest            # développement seulement
    python -m scripts.run_backtest --final    # + test final (UNE fois, règle figée)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.allocation import baseline_weights, regimes_to_weights
from src.backtest import backtest
from src.config import ROOT, load_config
from src.metrics import compute_metrics


def main(final=False, config_path=None):

    ## on lit config.yaml et on extrait les données dont on a besoin
    cfg = load_config(config_path)
    bt_cfg = cfg["backtest"]
    assets = list(cfg["tickers"])
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    rule = {int(k): v for k, v in cfg["allocation_rule"].items()}

    # 1) Prix

    ## [assets] force l'ordre des colonnes (SPY,IEF,SHY) et sort_index range les dates par ordre chronologique
    prices = pd.read_parquet(ROOT / "data/processed/prices.parquet")[assets].sort_index()

    # 2) Régimes (colonne "regime" uniquement -> Series)
    ## on construit un dictionnaire {"kmeans": Series, "gmm": Series}, ["regime"] isole une series
    ## regimes est un dictionnaire de regimes, les index sont les dates et les colonnes les valeurs des regimes
    regimes = {}
    for name in ["kmeans", "gmm"]:
        regimes[name] = pd.read_csv(
            ROOT / f"data/outputs/regimes_{name}.csv",
            parse_dates=["date"], index_col="date")["regime"].sort_index()

    # 3) Même période pour TOUTES les stratégies

    ## intersection garde les dates presentes partout, que ce soit dans kmean ou gmm
    ## sans --final on coupe avant test_start
    common = prices.index
    for r in regimes.values():
        common = common.intersection(r.index)
    if not final:
        common = common[common < test_start]          # test final non consulté
    
    ## prices.loc[common] raccourcit les prix pour qu'ils collent a la periode
    prices = prices.loc[common]
    print(f"Période : {common.min().date()} -> {common.max().date()} ({len(common)} jours)"
          f" | mode = {'FINAL (dev + test)' if final else 'développement seulement'}")

    # 4) Poids cibles
    weights = {f"strat_{n}": regimes_to_weights(r.loc[common], rule, assets)
               for n, r in regimes.items()}
    weights["baseline"] = baseline_weights(common, cfg["baseline_weights"]["main"], assets)
    weights["spy_only"] = baseline_weights(common, cfg["baseline_weights"]["spy_only"], assets)

    # 5) Backtest : mêmes coûts, même lag, même fréquence pour tout le monde
    results, rows = {}, []
    for name, w in weights.items():
        bt = backtest(prices, w, cost_bps=bt_cfg["cost_bps"], lag=bt_cfg["lag"],
                      freq=bt_cfg["rebalance"])
        results[name] = bt["value"]
        periods = [("dev", bt.index < test_start)]
        if final:
            periods.append(("test", bt.index >= test_start))
        for label, sel in periods:
            sub = bt[sel]
            rows.append({"strategy": name, "period": label,
                         **compute_metrics(sub["net_ret"], sub["turnover"], bt_cfg["rf_annual"])})

    # 6) Écriture
    out = ROOT / "data/outputs"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).rename_axis("date").to_csv(out / "backtest_results.csv")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(metrics.round(3).to_string(index=False))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true",
                    help="inclut la période de test (une seule fois, règle figée)")
    main(final=ap.parse_args().final)


"""
import pandas as pd
from src.config import load_config
from src.allocation import regimes_to_weights, baseline_weights
from src.backtest import backtest
from src.metrics import compute_metrics

cfg = load_config()
prices = pd.read_parquet("data/processed/prices.parquet")
assets = list(prices.columns)
rule = {int(k): v for k, v in cfg["allocation_rule"].items()}

strategies = {}
for name in ["kmeans", "gmm"]:
    reg = pd.read_csv(f"data/outputs/regimes_{name}.csv",
                      parse_dates=["date"], index_col="date")["regime"]
    strategies[f"strat_{name}"] = regimes_to_weights(reg, rule, assets)
strategies["baseline"] = baseline_weights(prices.index, cfg["baseline_weights"], assets)

results, rows = {}, []
test_start = pd.Timestamp(cfg["split"]["test_start"])
for name, w in strategies.items():
    bt = backtest(prices, w, cost_bps=cfg["cost_bps"],
                  lag=cfg["lag"], freq=cfg["rebalance"])
    results[name] = bt["value"]
    for period, sl in [("dev", bt.index < test_start), ("test", bt.index >= test_start)]:
        sub = bt[sl]
        rows.append({"strategy": name, "period": period,
                     **compute_metrics(sub["net_ret"], sub["turnover"], cfg["rf_annual"])})

pd.DataFrame(results).rename_axis("date").to_csv("data/outputs/backtest_results.csv")
pd.DataFrame(rows).to_csv("data/outputs/metrics.csv", index=False)
"""



"""Usage :
    python -m scripts.run_backtest            # développement seulement
    python -m scripts.run_backtest --final    # + test final (UNE fois, règle figée)
"""


