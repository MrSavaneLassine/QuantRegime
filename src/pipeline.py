"""Enchaînement régimes -> poids -> backtest -> métriques, partagé par run_backtest et run_robustness."""
import json

import pandas as pd

from src.backtest import backtest
from src.config import get_path
from src.metrics import compute_metrics
from src.strategies import MODELS, build_weights


def load_prices(cfg):
    return pd.read_parquet(get_path(cfg, "processed_dir") / "prices.parquet")[list(cfg["data"]["tickers"])].sort_index()


def load_regimes(cfg):
    """Régimes produits par run_models.py ; attrs['k'] = nombre de régimes du modèle."""
    out = get_path(cfg, "outputs_dir")
    info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    regimes = {}
    for m in MODELS:
        r = pd.read_csv(out / f"regimes_{m}.csv", parse_dates=["date"], index_col="date")["regime"].sort_index()
        r.attrs["k"] = int(info[f"k_{m}"])
        if not set(r.unique()) <= set(range(r.attrs["k"])):
            raise ValueError(f"[{m}] régimes non numérotés de 0 à {r.attrs['k'] - 1} : relancer run_models.py")
        regimes[m] = r
    return regimes


def common_index(prices, regimes, cfg, final):
    """Dates communes à toutes les stratégies ; sans `final`, le test est coupé."""
    idx = prices.index
    for r in regimes.values():
        idx = idx.intersection(r.index)
    return idx if final else idx[idx <= pd.Timestamp(cfg["split"]["val_end"])]


def period_masks(index, cfg):
    """dev = train + val ; test seulement si l'index le contient."""
    tr, va = pd.Timestamp(cfg["split"]["train_end"]), pd.Timestamp(cfg["split"]["val_end"])
    masks = {"dev": index <= va, "train": index <= tr, "val": (index > tr) & (index <= va), "test": index > va}
    return {k: m for k, m in masks.items() if m.any()}


def run_strategies(prices, weights, cfg, **overrides):
    """Backtest de chaque stratégie avec les mêmes conventions (celles du config, sauf `overrides`)."""
    b = cfg["backtest"]
    params = {"cost_bps": b["cost_bps"], "lag": b["lag"], "freq": b["rebalance"], "drift": b["drift"], **overrides}
    return {name: backtest(prices.loc[w.index], w, **params) for name, w in weights.items()}


def metrics_table(results, masks, risk_free, risky="SPY"):
    rows = []
    for name, bt in results.items():
        for period, sel in masks.items():
            sub = bt[sel]
            rows.append({"strategy": name, "period": period,
                         **compute_metrics(sub["net_ret"], sub["turnover"], risk_free),
                         "avg_risky_weight": sub[f"w_{risky}"].mean()})
    return pd.DataFrame(rows)


def evaluate_regimes(prices, regimes, cfg, final, **overrides):
    """Raccourci : régimes -> (résultats, métriques, poids des baselines à exposition égale)."""
    idx = common_index(prices, regimes, cfg, final)
    weights, matched = build_weights(regimes, cfg, idx)
    results = run_strategies(prices, weights, cfg, **overrides)
    return results, metrics_table(results, period_masks(idx, cfg), cfg["backtest"]["risk_free"],
                                  cfg["data"]["tickers_risky"]), matched
