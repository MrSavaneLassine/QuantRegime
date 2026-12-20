"""Règle d'allocation : transforme des régimes ou des poids fixes en poids cibles quotidiens.

Les poids viennent tous de config.yaml (`allocation_rule`, `baseline_weights`) : aucun poids
n'est écrit dans le code. Convention : régimes ordonnés par volatilité croissante, 0 = calme.
"""
import numpy as np
import pandas as pd


def rule_matrix(rule, assets):
    """Règle {régime: {actif: poids}} -> tableau (n_régimes x n_actifs), actif absent = 0."""
    return np.array([[rule[r].get(a, 0.0) for a in assets] for r in sorted(rule)], dtype=float)


def regimes_to_weights(regimes, rule, assets):
    """Poids cibles (date x actif) : chaque jour reçoit les poids du régime de ce jour.

    Le décalage t+1 n'est pas fait ici : il est appliqué dans `backtest()`.
    """
    M = rule_matrix(rule, assets)
    return pd.DataFrame(M[regimes.to_numpy(dtype=int)], index=regimes.index, columns=assets)


def proba_to_weights(proba, rule, assets):
    """Variante GMM : poids = somme des p_i x poids du régime i (transitions plus douces)."""
    return pd.DataFrame(proba.to_numpy() @ rule_matrix(rule, assets),
                        index=proba.index, columns=assets)


def baseline_weights(index, weights, assets):
    """Stratégie statique : les mêmes poids cibles à toutes les dates (ex. 60 % SPY / 40 % IEF)."""
    row = [weights.get(a, 0.0) for a in assets]
    return pd.DataFrame([row] * len(index), index=index, columns=assets)


def exposure_matched_weights(regimes, rule, assets):
    """Baseline principale : poids FIXES égaux à l'exposition moyenne de la stratégie.

        poids = somme sur les régimes de (part des jours dans le régime x poids du régime)

    À appeler avec les régimes de la période de DÉVELOPPEMENT uniquement : utiliser les parts du
    test reviendrait à donner à la baseline une information future. Comme cette baseline détient en
    moyenne les mêmes actifs que la stratégie, l'écart entre les deux mesure l'apport du *moment* où
    l'on change d'exposition, et non le simple fait de détenir plus ou moins d'actions.
    """
    mean = regimes_to_weights(regimes, rule, assets).mean()
    return {a: float(mean[a]) for a in assets}
