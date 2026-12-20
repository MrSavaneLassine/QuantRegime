"""Backtest de toutes les stratégies, avec ou sans la période de test.

    python scripts/run_backtest.py            # développement seulement  -> *_dev.csv
    python scripts/run_backtest.py --final    # développement + test final, protocole gelé

Au premier --final, l'empreinte des paramètres est enregistrée dans data/outputs/gel_protocole.json.
Si le config change ensuite, --final est refusé : le test ne doit pas servir à régler un paramètre.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.backtest import rebalance_mask
from src.config import FROZEN_SECTIONS, get_path, load_config, protocol_hash
from src.metrics import bootstrap_sharpe_diff
from src.pipeline import evaluate_regimes, load_prices, load_regimes, period_masks
from src.regime_analysis import decisions_table
from src.strategies import MODELS, NAMES


def check_freeze(cfg, out, force=False):
    """Crée le gel au premier test final ; refuse ensuite tout config différent."""
    path, digest = out / "gel_protocole.json", protocol_hash(cfg)
    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen["sha256"] == digest:
            print(f"Protocole gelé le {frozen['date_gel']} : config inchangé, reproduction à l'identique.")
            return
        if not force:
            raise SystemExit(
                "REFUS : config.yaml a été modifié depuis le gel du protocole.\n"
                "Le test final ne doit pas servir à régler un paramètre. Revenir au config gelé, ou\n"
                "relancer avec --force en signalant dans le rapport que le résultat est exploratoire.")
        print("ATTENTION : config différent du gel, résultat EXPLORATOIRE.")
        return
    path.write_text(json.dumps({"date_gel": datetime.now().strftime("%Y-%m-%d %H:%M"), "sha256": digest,
                                "sections": FROZEN_SECTIONS}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Protocole gelé : empreinte {digest[:12]}...")


def sharpe_differences(results, cfg, masks):
    """Chaque stratégie dynamique contre sa baseline à exposition égale, puis contre le 60/40."""
    b, rows = cfg["backtest"], []
    for period, sel in masks.items():
        for m in MODELS:
            for ref in (f"expo_{m}", "baseline"):
                d = bootstrap_sharpe_diff(results[f"strat_{m}"].loc[sel, "net_ret"], results[ref].loc[sel, "net_ret"],
                                          b["risk_free"], seed=cfg["seed"], **b["bootstrap"])
                rows.append({"period": period, "strategy": f"strat_{m}", "reference": ref, **d})
    return pd.DataFrame(rows)


def main(final=False, force=False, config_path=None):
    cfg = load_config(config_path)
    out = get_path(cfg, "outputs_dir")
    prices, regimes = load_prices(cfg), load_regimes(cfg)
    if final:
        check_freeze(cfg, out, force)
    results, metrics, matched = evaluate_regimes(prices, regimes, cfg, final)
    index = next(iter(results.values())).index
    masks = period_masks(index, cfg)
    b = cfg["backtest"]

    print(f"Période   : {index[0].date()} au {index[-1].date()} ({len(index)} jours), "
          f"mode {'FINAL (développement + test)' if final else 'développement seulement'}")
    print(f"Régimes   : k = { {m: r.attrs['k'] for m, r in regimes.items()} }")
    print(f"Hypothèses: signal t+{b['lag']}, rebalancement {b['rebalance']}, {b['cost_bps']} bps, rf = {b['risk_free']:.0%}")
    print("\nBaselines à exposition égale (poids fixes, calculés sur le développement) :")
    mt = pd.DataFrame(matched).T
    print(mt.round(4).to_string())

    suffix = "" if final else "_dev"
    pd.DataFrame({k: r["value"] for k, r in results.items()}).rename_axis("date").to_csv(
        out / f"backtest_results{suffix}.csv")
    risky = cfg["data"]["tickers_risky"]
    pd.DataFrame({k: r[f"w_{risky}"] for k, r in results.items()}).rename_axis("date").to_csv(
        out / f"exposure_risky{suffix}.csv")
    metrics.to_csv(out / f"metrics{suffix}.csv", index=False)
    mt.rename_axis("strategy").to_csv(out / "exposure_matched_weights.csv")
    net = pd.DataFrame({k: r["net_ret"] for k, r in results.items()})
    yearly = (1 + net).groupby(net.index.year).prod() - 1
    yearly = yearly[net.groupby(net.index.year).size() > 20]          # 2005 ne compte qu'un jour
    yearly.rename_axis("year").to_csv(out / f"yearly_returns{suffix}.csv")
    diff = sharpe_differences(results, cfg, masks)
    diff.to_csv(out / f"sharpe_diff{suffix}.csv", index=False)

    rows = []
    for m, r in regimes.items():
        d = decisions_table(r.loc[index], prices, rebalance_mask(index, b["rebalance"]), risky)
        rows.append(d.assign(model=m, period=["dev" if x <= pd.Timestamp(cfg["split"]["val_end"]) else "test"
                                              for x in d.index]))
    dec = pd.concat(rows)
    dec.to_csv(out / f"decisions{suffix}.csv")

    for period in masks:
        t = metrics[metrics["period"] == period].drop(columns="period").set_index("strategy")
        print(f"\n=== {period} ===")
        print(t.rename(index=NAMES).round(3).to_string())
    print("\n=== Écarts de Sharpe (bootstrap par blocs, intervalle à 95 %) ===")
    print(diff.replace(NAMES).round(3).to_string(index=False))
    print("\n=== Mois passés en retrait (régime agité à la décision) ===")
    ex = dec[dec["useful_exit"].notna()]
    print(ex.groupby(["model", "period"]).agg(mois=("regime", "size"), retraits_utiles=("useful_exit", "sum"),
                                              rendement_moyen_SPY=(f"next_{risky}", "mean")).round(3).to_string())
    print(f"\nFichiers écrits dans {out}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="inclut la période de test (protocole gelé)")
    ap.add_argument("--force", action="store_true", help="test malgré un config modifié (résultat exploratoire)")
    a = ap.parse_args()
    main(a.final, a.force)
