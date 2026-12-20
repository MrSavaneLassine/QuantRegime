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
    assets = list(cfg["data"]["tickers"])                                         # MODIF : tickers est dans data:
    test_start = pd.Timestamp(cfg["split"]["val_end"]) + pd.Timedelta(days=1)     # MODIF : le test commence le lendemain de val_end
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    rules_by_k = {int(k): {int(r): w for r, w in rule.items()}
                  for k, rule in cfg["allocation_rule"].items()}
    # MODIF : les lignes ks / assert / rules qui étaient ici sont déplacées plus bas (étape 2b)
   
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

        # 2b) MODIF : le k de chaque modèle est lu dans les fichiers de Lassine, puis on prend la règle correspondante
    ks = {m: int(r.max()) + 1 for m, r in regimes.items()}
    for m, k in ks.items():
        assert k in rules_by_k, f"[{m}] pas de règle pour k = {k} dans config.yaml"
        assert set(regimes[m].unique()) <= set(range(k)), f"[{m}] régimes non numérotés de 0 à k-1"
    rules = {m: rules_by_k[k] for m, k in ks.items()}
    print("k par modèle :", ks)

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
    
    ## j'aurais un dict de {"strategie_kmeans":dataframe de poids} et un de {"strategie_gmm",dataframe de poids associés}
    weights = {f"strat_{n}": regimes_to_weights(r.loc[common], rules[n], assets)
               for n, r in regimes.items()}
    weights["baseline"] = baseline_weights(common, cfg["baseline_weights"]["main"], assets)
    weights["spy_only"] = baseline_weights(common, cfg["baseline_weights"]["spy_only"], assets)
    weights["equal_weight"] = baseline_weights(common, cfg["baseline_weights"]["equal_weight"], assets)
    weights["defensive"] = baseline_weights(common, cfg["baseline_weights"]["defensive"], assets)
    weights["calm_static"] = baseline_weights(common, cfg["baseline_weights"]["calm_static"], assets)



    ## On ajoute deux autres clé qui represente les poids pour la baseline et pour la strategie de SPY only
    
    # 5) Backtest : mêmes coûts, même lag, même fréquence pour tout le monde
    results, rows = {}, []
    ## weights.item() est une liste de [(clé,valeur)] pour chaque element de notre dictionnaire
    ## pour chaque item on calcule le backtest
    ## et pour chaque item on garde la liste de valeur de notre portefeuille
    for name, w in weights.items():
        bt = backtest(prices, w, cost_bps=bt_cfg["cost_bps"], lag=bt_cfg["lag"],
                      freq=bt_cfg["rebalance"])
        results[name] = bt["value"]
        # MODIF : dev (train + val), train et val séparés ; test seulement avec --final
        periods = [
            ("dev",   bt.index < test_start),
            ("train", bt.index <= train_end),
            ("val",   (bt.index > train_end) & (bt.index <= val_end)),
        ]
        if final:
            periods.append(("test", bt.index >= test_start))
        for label, sel in periods:
            assert sel.any(), f"période {label} vide pour {name}"   # MODIF : garde-fou
            sub = bt[sel]
            ## **compute_metrics() est un deballage de dictionnaire. il insere les 5 clés de compute_metrics dans la ligne a cote de strategy et period
            rows.append({"strategy": name, "period": label,
                         **compute_metrics(sub["net_ret"], sub["turnover"], bt_cfg["risk_free"])})   # MODIF : risk_free au lieu de rf_annual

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