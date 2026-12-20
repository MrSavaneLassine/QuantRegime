# Protocole QuantRegime

Version du 19/12/2026, alignée sur `config.yaml` (source unique des paramètres : en cas de doute, c'est le config qui fait foi).

## 1. Question de recherche
La détection de régimes de marché par clustering (K-Means, GMM) permet-elle d'améliorer le profil rendement-risque d'une stratégie d'allocation par rapport à des stratégies de référence, lors d'une évaluation chronologique hors échantillon et après coûts de transaction ?
Un résultat négatif ou nuancé est acceptable s'il est correctement établi.

## 2. Données
- Source : Yahoo Finance via `yfinance` (`auto_adjust=True`), prix ajustés, fréquence quotidienne.
- Actifs : SPY (actions, série utilisée pour détecter les régimes : `tickers_risky`), IEF (obligations d'État 7-10 ans), SHY (obligations 1-3 ans, proxy de liquidités).
- Période : du 01/01/2005 au 31/12/2025 (`end="2026-01-01"` dans yfinance, date de fin exclue).
- Seules les dates communes aux trois ETF sont conservées, sans remplissage des valeurs manquantes.
- Les prix bruts sont téléchargés une fois dans `data/raw/donnees_etf.csv` et figés pour la reproductibilité.

## 3. Variables (calculées sur SPY, passé uniquement)
| Variable | Définition | Fenêtre |
|---|---|---|
| `ret_63d` | rendement cumulé P_t / P_(t-63) - 1 | 63 jours (environ 3 mois) |
| `vol_21d` | écart-type des rendements journaliers x racine(252) | 21 jours (environ 1 mois) |
| `drawdown` | P_t / max(P sur les 252 derniers jours jusqu'à t) - 1 | 252 jours (environ 1 an) |

Les 252 premiers jours (warm-up) sont supprimés avant le découpage : les premières variables complètes tombent fin décembre 2005.
Les noms de colonnes sont fixes, même si les fenêtres changent lors des tests de robustesse.

## 4. Découpage chronologique
| Ensemble | Période | Rôle |
|---|---|---|
| Train | début des variables -> 31/12/2017 | ajuster scaler et modèles |
| Validation | 01/01/2018 -> 31/12/2020 | choisir k, covariance du GMM, vérifier la règle d'allocation |
| Test final | 01/01/2021 -> 31/12/2025 | consulté une seule fois, règle figée |

Découpage fixé avant d'avoir vu le moindre résultat. Les nombres de jours exacts de chaque ensemble sont ceux affichés par `run_data.py`.

## 5. Modèles et stratégies de comparaison

**Stratégies de référence** (statiques, poids fixés à l'avance dans `baseline_weights`) :
| Nom | Poids | Rôle |
|---|---|---|
| `main` | 60 % SPY, 40 % IEF | baseline principale (portefeuille classique 60/40) |
| `spy_only` | 100 % SPY | buy-and-hold actions |
| `equal_weight` | 1/3 SPY, 1/3 IEF, 1/3 SHY | allocation naïve équipondérée |
| `defensive` | 30 % SPY, 40 % IEF, 30 % SHY | statique prudent |
| `calm_static` | 70 % SPY, 20 % IEF, 10 % SHY | poids du régime calme, appliqués en permanence : isole l'apport du changement de régime |

**K-Means** : k dans {2, 3, 4}, `n_init = 20`, `seed = 42`.

**GMM** : k dans {2, 3, 4}, covariance dans {full, diag}, choix par BIC/AIC sur train puis vérification sur validation.

**Règles communes aux deux modèles**
- Variables d'entrée : `ret_63d`, `vol_21d`, `drawdown`.
- Scaler et modèles ajustés **une seule fois sur le train**, sans réajustement périodique (`fit_once_on_train`).
- Régimes numérotés par volatilité croissante (`vol_col = vol_21d`) : 0 = le plus calme.
- Choix de k (`k_final`) fait sur la validation, séparément pour K-Means et GMM.
- Taille minimale d'un régime : 5 % des jours (`min_cluster_share`).
- `n_permutations = 20` : paramètre du pipeline de modélisation, **usage à préciser par Lassine**.

## 6. Règle d'allocation
Poids par régime (`allocation_rule`), régimes ordonnés par volatilité croissante, **écrits dans `config.yaml` et figés avant le test final**. Le jeu de poids appliqué dépend du k retenu.

| k | Régime | SPY | IEF | SHY |
|---|---|---|---|---|
| 2 | 0 calme | 70 % | 20 % | 10 % |
| 2 | 1 agité | 5 % | 20 % | 75 % |
| 3 | 0 calme | 70 % | 20 % | 10 % |
| 3 | 1 intermédiaire | 40 % | 30 % | 30 % |
| 3 | 2 agité | 5 % | 20 % | 75 % |
| 4 | 0 calme | 70 % | 20 % | 10 % |
| 4 | 1 modéré | 50 % | 25 % | 25 % |
| 4 | 2 tendu | 25 % | 25 % | 50 % |
| 4 | 3 crise | 5 % | 20 % | 75 % |

Ces poids sont fixés par jugement, **non optimisés**. Les poids du régime calme sont identiques à ceux de la baseline `calm_static`.

## 7. Backtest
- Signal calculé à la clôture de t, appliqué à partir de t+1 (`lag = 1`).
- Rebalancement mensuel.
- Coûts : 5 points de base x turnover.
- Taux sans risque constant de **2 % par an** pour le Sharpe (simplification, identique pour toutes les stratégies).
- Toutes les stratégies sont comparées sur les mêmes périodes et avec les mêmes coûts.

## 8. Métriques
Rendement annualisé, volatilité annualisée, Sharpe (excès de rendement sur 2 % divisé par la volatilité annualisée), drawdown maximal, turnover. Pour le clustering : taille des groupes, stabilité, silhouette, inertie, BIC.
Chaque métrique est donnée séparément en développement (train + validation) et en test final.

## 9. Robustesse
Variations de k, des fenêtres des variables, des coûts (0, 5, 10, 25 bps), de la fréquence de rebalancement (hebdomadaire, mensuelle, trimestrielle). Bonus : CAC 40.

## 10. Règles anti-fuite
1. Découpage chronologique avant tout prétraitement, sans mélange aléatoire.
2. Scaler et modèles ajustés sur le train uniquement.
3. Chaque variable à la date t n'utilise que des données jusqu'à t (test de troncature).
4. Signal décalé de t+1 (`lag >= 1`, contrôlé automatiquement par `validate_config`).
5. Hyperparamètres choisis sur train/validation, test final consulté une seule fois.
6. Règles d'allocation et baselines figées dans `config.yaml` avant le premier calcul sur le test final.
7. Exploration visuelle limitée au train et à la validation.