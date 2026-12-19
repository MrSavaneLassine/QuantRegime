# Protocole QuanTool

Brouillon du 15/12/2026, à valider par Datouni, Lassine et Koudouss avant tout code.
Les valeurs marquées **[à valider]** sont des propositions. Une fois validées, elles sont figées dans `config.yaml`.

## 1. Question de recherche
La détection de régimes de marché par clustering (K-Means, GMM) permet-elle d'améliorer le profil rendement-risque d'une stratégie d'allocation par rapport à des stratégies de référence, lors d'une évaluation chronologique hors échantillon et après coûts de transaction ?
Un résultat négatif ou nuancé est acceptable s'il est correctement établi.

## 2. Données
- Source : Yahoo Finance via `yfinance` (`auto_adjust=True`), prix ajustés, fréquence quotidienne.
- Actifs : SPY (actions, série utilisée pour détecter les régimes), IEF (obligations d'État 7-10 ans), SHY (obligations 1-3 ans, proxy de liquidités).
- Période : du 01/01/2005 au 31/12/2025 (`end="2026-01-01"` dans yfinance, date de fin exclue). Validé par le groupe.
- Les prix bruts sont téléchargés une fois dans `data/raw/donnees_etf.csv` et figés pour la reproductibilité.

## 3. Variables (calculées sur SPY, passé uniquement)
| Variable | Définition | Fenêtre |
|---|---|---|
| `ret_63d` | rendement cumulé P_t / P_(t-63) - 1 | 63 jours |
| `vol_21d` | écart-type des rendements journaliers x racine(252) | 21 jours |
| `drawdown` | P_t / max(P sur les 252 derniers jours jusqu'à t) - 1 | 252 jours |

Les 252 premiers jours (warm-up) sont supprimés avant le découpage : les premières variables complètes tombent vers janvier 2006. **[à valider]**

## 4. Découpage chronologique
| Ensemble | Période | Rôle |
|---|---|---|
| Train | début des variables -> 31/12/2017 | ajuster scaler et modèles |
| Validation | 01/01/2018 -> 31/12/2020 | choisir k, covariance du GMM, règle d'allocation |
| Test final | 01/01/2021 -> 31/12/2025 | consulté une seule fois, règle figée |

**[à valider]** Découpage fixé avant d'avoir vu le moindre résultat.

## 5. Modèles
- **Baselines** (statiques, fixées à l'avance) : 60 % SPY / 40 % IEF, et SPY seul.
- **K-Means** : k dans {2, 3, 4}, `n_init` fixé, `random_state=42`.
- **GMM** : k dans {2, 3, 4}, covariance dans {full, diag}, choix par BIC/AIC sur train puis vérification sur validation.
- Scaler et modèles ajustés **une seule fois sur le train** (pas de réajustement périodique). **[à valider]**
- Régimes numérotés par volatilité croissante (0 = le plus calme).

## 6. Règle d'allocation (propriétaire : Koudouss)
Correspondance régime -> poids entre SPY, IEF et SHY, définie sur la période de développement uniquement, puis figée. **[à définir ensemble]**

## 7. Backtest
- Signal calculé à la clôture de t, appliqué à partir de t+1 (`lag = 1`).
- Rebalancement mensuel. **[à valider]**
- Coûts : 5 points de base x turnover. **[à valider]**
- Taux sans risque pour le Sharpe : 0 (simplification documentée, identique pour toutes les stratégies). **[à valider]**
- Toutes les stratégies sont comparées sur les mêmes périodes et avec les mêmes coûts.

## 8. Métriques
Rendement annualisé, volatilité annualisée, Sharpe, drawdown maximal, turnover. Pour le clustering : taille des groupes, stabilité, silhouette, inertie, BIC.
Chaque métrique est donnée séparément en développement (train + validation) et en test final.

## 9. Robustesse
Variations de k, des fenêtres des variables, des coûts (0, 5, 10, 25 bps), de la fréquence de rebalancement (hebdomadaire, mensuelle, trimestrielle). Bonus : CAC 40.

## 10. Règles anti-fuite
1. Découpage chronologique avant tout prétraitement, sans mélange aléatoire.
2. Scaler et modèles ajustés sur le train uniquement.
3. Chaque variable à la date t n'utilise que des données jusqu'à t (test de troncature).
4. Signal décalé de t+1.
5. Hyperparamètres choisis sur train/validation, test final consulté une seule fois.
6. Exploration visuelle limitée au train et à la validation. **[à valider]**