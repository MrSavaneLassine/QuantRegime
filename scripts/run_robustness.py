"""Tests de robustesse, un paramètre à la fois (grilles dans config.yaml, section `robustness`).

    python scripts/run_robustness.py            # développement seulement
    python scripts/run_robustness.py --final    # développement + test (après run_backtest.py --final)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_path, load_config, protocol_hash
from src.features import build_features
from src.pipeline import load_prices, load_regimes
from src.robustness import gaps, run_all, seed_stability, subperiods


def main(final=False):
    cfg = load_config()
    out = get_path(cfg, "outputs_dir")
    if final:
        gel = out / "gel_protocole.json"
        if not gel.exists() or json.loads(gel.read_text(encoding="utf-8"))["sha256"] != protocol_hash(cfg):
            raise SystemExit("Protocole non gelé ou config modifié : lancer d'abord run_backtest.py --final.")
    cov = json.loads((out / "run_info.json").read_text(encoding="utf-8"))["gmm_covariance"]
    prices = load_prices(cfg)
    print("Variantes calculées :")
    table = run_all(prices, cfg, final, cov)
    g = gaps(table)
    suffix = "" if final else "_dev"
    table.to_csv(out / f"robustness{suffix}.csv", index=False)
    g.to_csv(out / f"robustness_gaps{suffix}.csv", index=False)
    sub = subperiods(prices, cfg, load_regimes(cfg), final)
    sub.to_csv(out / f"subperiods{suffix}.csv", index=False)
    seeds = seed_stability(build_features(prices, cfg), cfg, cov)
    seeds.to_csv(out / "seed_stability.csv", index=False)

    for period in (["dev", "test"] if final else ["dev"]):
        t = g[(g["period"] == period) & (g["axis"] != "référence")]
        wide = t.pivot_table(index=["axis", "variant"], columns="model",
                             values=["sharpe_gap", "drawdown_gap"], sort=False)
        print(f"\n=== {period} : écart avec la baseline à exposition égale (> 0 = mieux) ===")
        print(wide.round(3).to_string())
        # les lignes « référence » de chaque axe sont le même calcul : on ne les compte pas plusieurs fois
        v = t[~t["reference"]]
        for m, d in v.groupby("model"):
            print(f"{m} : Sharpe supérieur dans {(d['sharpe_gap'] > 0).sum()} variantes sur {len(d)}, "
                  f"drawdown moins profond dans {(d['drawdown_gap'] > 0).sum()} sur {len(d)}")
    print("\n=== Sharpe et drawdown maximal par sous-période ===")
    print(sub.pivot(index="period", columns="strategy", values=["sharpe", "max_drawdown"]).round(2).to_string())
    print("\nPart minimale de jours au même régime sur 10 graines :",
          seeds.groupby("model")["same_label_share"].min().round(4).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    main(ap.parse_args().final)
