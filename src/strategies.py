"""Catalogue des stratégies comparées : source unique des noms, couleurs et poids cibles.

Utilisé par run_backtest, run_robustness, make_figures, les notebooks et le dashboard : une
stratégie porte ainsi le même nom et la même couleur partout.
"""
import pandas as pd

from src.allocation import baseline_weights, exposure_matched_weights, regimes_to_weights

MODELS = ("kmeans", "gmm")

# clé -> (nom affiché, couleur, rôle)
STRATEGIES = {
    "strat_kmeans": ("K-Means dynamique", "#1F5FA8", "Stratégie étudiée"),
    "strat_gmm": ("GMM dynamique", "#D97706", "Stratégie étudiée"),
    "expo_kmeans": ("Exposition égale (K-Means)", "#1F5FA8", "Baseline principale"),
    "expo_gmm": ("Exposition égale (GMM)", "#D97706", "Baseline principale"),
    "baseline": ("60/40", "#6B6B6B", "Référence classique"),
    "equal_weight": ("Équipondérée 1/3", "#4D7C0F", "Référence statique"),
    "defensive": ("Défensive statique", "#7C4DBE", "Référence statique"),
    "calm_static": ("Poids calme permanents", "#0E8A8A", "Référence statique"),
    "spy_only": ("SPY seul", "#B3261E", "Borne haute en risque"),
}
NAMES = {k: v[0] for k, v in STRATEGIES.items()}
COLORS = {k: v[1] for k, v in STRATEGIES.items()}
ROLES = {k: v[2] for k, v in STRATEGIES.items()}
# une baseline à exposition égale porte la couleur de sa stratégie, en tirets
DASHED = {"expo_kmeans", "expo_gmm"}


def rules_by_k(cfg):
    return {int(k): {int(r): w for r, w in rule.items()} for k, rule in cfg["allocation_rule"].items()}


def build_weights(regimes, cfg, index):
    """Poids cibles de toutes les stratégies sur `index`.

    regimes : {"kmeans": Series, "gmm": Series}, qui doivent couvrir toute la période de développement.
    Retourne (poids cibles par stratégie, poids fixes des baselines à exposition égale).
    """
    assets, rules = list(cfg["data"]["tickers"]), rules_by_k(cfg)
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    weights, matched = {}, {}
    for m, r in regimes.items():
        # k vient du modèle : un régime peut être absent de la période affichée
        rule = rules[r.attrs.get("k", int(r.max()) + 1)]
        weights[f"strat_{m}"] = regimes_to_weights(r.loc[index], rule, assets)
        matched[f"expo_{m}"] = exposure_matched_weights(r.loc[:val_end], rule, assets)   # dév. seulement
        weights[f"expo_{m}"] = baseline_weights(index, matched[f"expo_{m}"], assets)
    for key, name in (("baseline", "main"), ("equal_weight",) * 2, ("defensive",) * 2,
                      ("calm_static",) * 2, ("spy_only",) * 2):
        weights[key] = baseline_weights(index, cfg["baseline_weights"][name], assets)
    return {k: weights[k] for k in STRATEGIES if k in weights}, matched
