"""Tests de robustesse : on change UN seul paramètre à la fois autour du scénario de référence.

Chaque variante recalcule ce qui dépend du paramètre (variables, modèles, baseline à exposition
égale) puis repasse par le même backtest. Les métriques utiles à la lecture sont l'écart de Sharpe et
l'écart de drawdown maximal entre la stratégie et SA baseline à exposition égale.
"""
import copy

import pandas as pd

from src import models as M
from src.features import build_features
from src.pipeline import common_index, evaluate_regimes, metrics_table, period_masks, run_strategies
from src.strategies import MODELS, build_weights, rules_by_k
from src.allocation import baseline_weights, proba_to_weights
from src.walkforward import fit, refit_regimes

GMM_ONLY = ("covariance du GMM", "règle du GMM")      # axes qui ne changent rien à K-Means
KEEP = ["strat_kmeans", "expo_kmeans", "strat_gmm", "expo_gmm", "baseline"]


def fit_regimes(features, cfg, k=None, cov="full", train_end=None):
    """Ajuste les deux modèles sur le train et prédit toutes les dates. Retourne (régimes, modèles)."""
    k = k or cfg["models"]["k_final"]
    X = features[list(cfg["models"]["feature_cols"])]
    train = X.loc[:pd.Timestamp(train_end or cfg["split"]["train_end"])]
    regimes, fitted = {}, {}
    for m in MODELS:
        fitted[m] = fit(m, train, k, cfg, cov)
        regimes[m] = fitted[m].predict(X)
        regimes[m].attrs["k"] = k
    return regimes, fitted


def with_params(cfg, section, **kw):
    c = copy.deepcopy(cfg)
    c[section].update(kw)
    return c


def run_all(prices, cfg, final=False, cov="full", log=print):
    """Toutes les variantes. Retourne une table longue : axe, variante, stratégie, période, métriques."""
    rb, b, base_k = cfg["robustness"], cfg["backtest"], cfg["models"]["k_final"]
    feats = build_features(prices, cfg)
    ref, ref_models = fit_regimes(feats, cfg, cov=cov)
    base_index = common_index(prices, ref, cfg, final)
    tables = []

    def add(axis, label, regimes, c=cfg, reference=False, **kw):
        # mêmes dates pour toutes les variantes, sinon les métriques ne sont pas comparables
        regimes = {m: r.loc[r.index.isin(base_index) | (r.index < base_index[0])] for m, r in regimes.items()}
        _, t, _ = evaluate_regimes(prices.loc[base_index], regimes, c, final, **kw)
        push(axis, label, t, reference)

    def push(axis, label, t, reference=False):
        t = t[t["strategy"].isin(KEEP)].copy()
        t.insert(0, "reference", reference)
        t.insert(0, "variant", str(label))
        t.insert(0, "axis", axis)
        tables.append(t)
        log(f"  {axis} : {label}")

    add("référence", "référence", ref, reference=True)
    for k in rb["k"]:
        add("nombre de régimes", f"k = {k}", fit_regimes(feats, cfg, k=k, cov=cov)[0], reference=k == base_k)
    for c_type in cfg["models"]["gmm_covariance_types"]:
        add("covariance du GMM", c_type, fit_regimes(feats, cfg, cov=c_type)[0], reference=c_type == cov)
    for key, name in (("ret_window", "fenêtre du rendement"), ("vol_window", "fenêtre de la volatilité"),
                      ("dd_window", "fenêtre du drawdown")):
        for w in rb[key]:
            f = build_features(prices, with_params(cfg, "features", **{key: w}))
            add(name, f"{w} jours", fit_regimes(f.loc[base_index[0]:], cfg, cov=cov)[0],
                reference=w == cfg["features"][key])
    for cols in rb["feature_sets"]:
        c = with_params(cfg, "models", feature_cols=cols)
        add("variables", " + ".join(cols), fit_regimes(feats, c, cov=cov)[0],
            reference=cols == cfg["models"]["feature_cols"])
    for d in rb["train_end"]:
        add("fin de l'entraînement", d, fit_regimes(feats, cfg, cov=cov, train_end=d)[0],
            reference=d == cfg["split"]["train_end"])
    for v in rb["cost_bps"]:
        add("coûts", f"{v} bps", ref, reference=v == b["cost_bps"], cost_bps=v)
    for v in rb["rebalance"]:
        add("rebalancement", {"weekly": "hebdomadaire", "monthly": "mensuel", "quarterly": "trimestriel"}[v],
            ref, reference=v == b["rebalance"], freq=v)
    for v in rb["lag"]:
        add("délai d'exécution", f"t+{v}", ref, reference=v == b["lag"], lag=v)
    for v in (True, False):
        add("dérive des poids", "avec" if v else "sans", ref, reference=v == b["drift"], drift=v)
    for v in rb["risk_free"]:
        add("taux sans risque", f"{v:.0%}", ref, with_params(cfg, "backtest", risk_free=v),
            reference=v == b["risk_free"])

    # GMM pondéré par les probabilités d'appartenance, avec sa propre baseline à exposition égale
    assets, rule = list(prices.columns), rules_by_k(cfg)[base_k]
    proba = ref_models["gmm"].predict_proba(feats)
    w = proba_to_weights(proba, rule, assets)
    matched = w.loc[:pd.Timestamp(cfg["split"]["val_end"])].mean()
    weights, _ = build_weights(ref, cfg, base_index)
    weights["strat_gmm"] = w.loc[base_index]
    weights["expo_gmm"] = baseline_weights(base_index, dict(matched), assets)
    res = run_strategies(prices, {s: weights[s] for s in KEEP}, cfg)
    masks = period_masks(base_index, cfg)
    push("règle du GMM", "régime le plus probable",
         tables[0].drop(columns=["axis", "variant", "reference"]), True)
    push("règle du GMM", "pondérée par les probabilités",
         metrics_table(res, masks, b["risk_free"], cfg["data"]["tickers_risky"]))

    # réajustement annuel (walk-forward) sur le test, modèle de référence avant
    if final:
        first = pd.Timestamp(cfg["split"]["val_end"]).year + 1
        wf = {m: refit_regimes(feats, cfg, m, base_k, cov, ref[m], first, base_index[-1].year) for m in MODELS}
        add("réajustement", "une seule fois (train)", ref, reference=True)
        add("réajustement", "chaque année", wf)
    return pd.concat(tables, ignore_index=True)


def gaps(table):
    """Une ligne par variante et modèle : écart stratégie - baseline à exposition égale."""
    rows = []
    for (axis, variant, ref, period), g in table.groupby(["axis", "variant", "reference", "period"], sort=False):
        if axis == "réajustement" and period != "test":
            continue                      # avant 2021 les deux variantes sont identiques par construction
        g = g.set_index("strategy")
        for m in (("gmm",) if axis in GMM_ONLY else MODELS):
            s, e = g.loc[f"strat_{m}"], g.loc[f"expo_{m}"]
            rows.append({"axis": axis, "variant": variant, "reference": ref, "period": period, "model": m,
                         "sharpe": s["sharpe"], "sharpe_expo": e["sharpe"], "sharpe_gap": s["sharpe"] - e["sharpe"],
                         "max_drawdown": s["max_drawdown"], "drawdown_gap": s["max_drawdown"] - e["max_drawdown"],
                         "ann_return": s["ann_return"], "turnover_annual": s["turnover_annual"]})
    return pd.DataFrame(rows)


def subperiods(prices, cfg, regimes, final=False):
    """Scénario de référence découpé en sous-périodes : l'avantage vient-il d'un seul épisode ?"""
    idx = common_index(prices, regimes, cfg, final)
    weights, _ = build_weights(regimes, cfg, idx)
    results = run_strategies(prices, {s: weights[s] for s in KEEP}, cfg)
    masks = {n: (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
             for n, (a, b) in cfg["robustness"]["subperiods"].items()}
    return metrics_table(results, {n: m for n, m in masks.items() if m.any()},
                         cfg["backtest"]["risk_free"], cfg["data"]["tickers_risky"])


def seed_stability(features, cfg, cov="full", seeds=range(10)):
    """Part des jours qui gardent le même régime quand on change la graine (1 = insensible)."""
    ref, _ = fit_regimes(features, cfg, cov=cov)
    rows = []
    for s in seeds:
        r, _ = fit_regimes(features, {**cfg, "seed": s}, cov=cov)
        rows += [{"model": m, "seed": s, "same_label_share": float((r[m] == ref[m]).mean())} for m in MODELS]
    return pd.DataFrame(rows)
