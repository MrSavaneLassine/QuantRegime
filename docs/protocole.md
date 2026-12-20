# Protocole QuantRegime

Version du 20/12/2026, alignée sur `config.yaml` (source unique des paramètres : en cas de doute, c'est le config qui fait foi).
Les modifications apportées depuis la version du 19/12/2026 ont toutes été faites **avant** la première exécution sur le test final ; elles sont listées en section 11.

## 1. Question de recherche
La détection de régimes de marché par clustering (K-Means, GMM) permet-elle d'améliorer le profil rendement-risque d'une stratégie d'allocation par rapport à des stratégies de référence, lors d'une évaluation chronologique hors échantillon et après coûts de transaction ?

Un résultat négatif ou nuancé est acceptable s'il est correctement établi.

**Critère principal, fixé avant le test :** écart de Sharpe, sur le test final, entre chaque stratégie dynamique et *sa* baseline à exposition égale, avec un intervalle à 95 % par bootstrap par blocs. L'amélioration n'est dite établie que si l'intervalle exclut 0.
**Critères secondaires :** drawdown maximal, turnover, écart avec le 60/40.

## 2. Données
- Source : Yahoo Finance via `yfinance` (`auto_adjust=True`), prix ajustés, fréquence quotidienne.
- Actifs : SPY (actions, série utilisée pour détecter les régimes : `tickers_risky`), IEF (obligations d'État 7-10 ans), SHY (obligations d'État 1-3 ans, proxy de liquidités).
- Période : du 03/01/2005 au 31/12/2025, soit 5 283 jours de bourse.
- Seules les dates communes aux trois ETF sont conservées, sans remplissage des valeurs manquantes.
- Les prix bruts sont téléchargés une fois dans `data/raw/donnees_etf.csv` et figés pour la reproductibilité.

## 3. Variables (calculées sur SPY, passé uniquement)
| Variable | Définition | Fenêtre |
|---|---|---|
| `ret_63d` | rendement cumulé P_t / P_(t-63) - 1 | 63 jours (environ 3 mois) |
| `vol_21d` | écart-type des rendements journaliers x racine(252) | 21 jours (environ 1 mois) |
| `drawdown` | P_t / max(P sur les 252 derniers jours jusqu'à t) - 1 | 252 jours (environ 1 an) |

Les 251 premiers jours (warm-up) sont supprimés avant le découpage : les premières variables complètes tombent le 30/12/2005.
Les noms de colonnes sont fixes, même si les fenêtres changent lors des tests de robustesse.

## 4. Découpage chronologique
| Ensemble | Période | Jours | Rôle |
|---|---|---|---|
| Train | 30/12/2005 -> 29/12/2017 | 3 021 | ajuster scaler et modèles |
| Validation | 02/01/2018 -> 31/12/2020 | 756 | choisir k, covariance du GMM |
| Test final | 04/01/2021 -> 31/12/2025 | 1 255 | évaluation finale, règle figée |

Train et validation forment la période de **développement**.

**Validation walk-forward (développement uniquement).** Neuf plis à fenêtre croissante : pour chaque année de 2012 à 2020, scaler et modèle sont ajustés sur toutes les données antérieures, puis évalués sur l'année. Elle sert à comparer les valeurs de k sur plusieurs années hors échantillon, et non sur la seule période 2018-2020.

## 5. Modèles et choix de k
**K-Means** : k dans {2, 3, 4}, `n_init = 20`, `seed = 42`.
**GMM** : k dans {2, 3, 4}, covariance dans {full, diag}, `n_init = 5`.

**Règles communes aux deux modèles**
- Variables d'entrée : `ret_63d`, `vol_21d`, `drawdown`, standardisées.
- Scaler et modèles ajustés **une seule fois sur le train** (`fit_once_on_train`).
- Régimes numérotés par volatilité croissante (`vol_col = vol_21d`) : 0 = le plus calme.
- Taille minimale d'un régime sur la validation : 5 % des jours (`min_cluster_share`).
- `n_permutations = 20` : nombre de mélanges aléatoires par variable pour l'importance par permutation.

**Choix retenu : k = 2 pour les deux modèles, covariance `full` pour le GMM (`k_final = 2`).**
- K-Means : k = 2 est aussi le choix automatique. C'est la meilleure silhouette de validation, et le seul k dont chaque groupe dépasse 5 % de la validation.
- GMM : la règle automatique (BIC le plus bas) donnerait **k = 3**. Nous imposons k = 2, car la silhouette de validation est meilleure (0,36 contre 0,27), les deux régimes sont observés dans 5 plis walk-forward sur 9 (contre 2 sur 9 pour les trois régimes à k = 3), et les deux modèles restent comparables avec la même règle d'allocation. Le BIC et la vraisemblance hors échantillon préfèrent k = 3 : ce choix est donc un arbitrage en faveur de la simplicité, et k = 3 et 4 sont testés en robustesse.

## 6. Règle d'allocation
Poids par régime (`allocation_rule`), écrits dans `config.yaml` et figés avant le test final. Le jeu de poids appliqué dépend du k retenu.

| k | Régime | SPY | IEF | SHY |
|---|---|---|---|---|
| **2** | **0 calme** | **70 %** | **20 %** | **10 %** |
| **2** | **1 agité** | **5 %** | **20 %** | **75 %** |
| 3 | 0 calme | 70 % | 20 % | 10 % |
| 3 | 1 intermédiaire | 40 % | 30 % | 30 % |
| 3 | 2 agité | 5 % | 20 % | 75 % |
| 4 | 0 calme | 70 % | 20 % | 10 % |
| 4 | 1 modéré | 50 % | 25 % | 25 % |
| 4 | 2 tendu | 25 % | 25 % | 50 % |
| 4 | 3 crise | 5 % | 20 % | 75 % |

Ces poids sont fixés par jugement, **non optimisés**. k = 3 et k = 4 ne servent qu'à la robustesse.

## 7. Stratégies de comparaison
**Baseline principale : allocation fixe à exposition égale** (`expo_kmeans`, `expo_gmm`). Pour chaque stratégie, poids fixes égaux à son exposition moyenne sur le développement :

    poids fixe = part des jours calmes x poids calme + part des jours agités x poids agité

| Baseline | SPY | IEF | SHY |
|---|---|---|---|
| `expo_kmeans` | 65,71 % | 20 % | 14,29 % |
| `expo_gmm` | 52,19 % | 20 % | 27,81 % |

Elle détient en moyenne les mêmes actifs que la stratégie : l'écart entre les deux mesure donc l'apport du **moment** où l'on change d'exposition, et non le simple fait d'avoir plus ou moins d'actions. Les parts de jours sont calculées sur le développement, jamais sur le test.

**Références simples** (`baseline_weights`) :
| Nom | Poids | Rôle |
|---|---|---|
| `main` | 60 % SPY, 40 % IEF | portefeuille classique 60/40 |
| `equal_weight` | 1/3 SPY, 1/3 IEF, 1/3 SHY | allocation naïve équipondérée |
| `defensive` | 30 % SPY, 40 % IEF, 30 % SHY | statique prudent |
| `calm_static` | 70 % SPY, 20 % IEF, 10 % SHY | poids du régime calme, en permanence |
| `spy_only` | 100 % SPY | buy-and-hold actions, borne haute en risque |

## 8. Backtest
- Signal calculé à la clôture de t, appliqué au rendement de t+1 (`lag = 1`). Cela suppose une exécution au cours de clôture de t ; t+2 et t+5 sont testés en robustesse.
- Rebalancement mensuel : la décision est prise le dernier jour de bourse du mois, pour **toutes** les stratégies, y compris les statiques.
- Entre deux rebalancements, les poids **dérivent avec les prix** (`drift = true`).
- Turnover = somme des |poids après - poids avant| (achats + ventes). Coût = 5 points de base x turnover.
- Taux sans risque constant de **2 % par an** pour le Sharpe, identique pour toutes les stratégies.
- Mêmes dates, mêmes coûts, mêmes conventions pour toutes les stratégies.

## 9. Métriques
Rendement annualisé géométrique, volatilité annualisée, Sharpe ((rendement annualisé - 2 %) / volatilité annualisée), drawdown maximal, turnover annuel. Pour le clustering : taille des groupes, stabilité, silhouette, inertie, BIC/AIC.
Chaque métrique est donnée séparément en développement et en test final. Écarts de Sharpe : bootstrap circulaire par blocs de 21 jours, 5 000 tirages.

## 10. Robustesse
Un seul paramètre change à la fois (grilles dans `config.yaml`, section `robustness`) : k, covariance, fenêtres des variables, variables utilisées, fin de l'entraînement, coûts, fréquence de rebalancement, délai d'exécution, dérive, taux sans risque, pondération par les probabilités du GMM, réajustement annuel, sous-périodes, graine aléatoire.
Ces tests sont descriptifs : aucun ne conduit à modifier le scénario de référence.

## 11. Règles anti-fuite et gel
1. Découpage chronologique avant tout prétraitement, sans mélange aléatoire.
2. Scaler et modèles ajustés sur le train uniquement.
3. Chaque variable à la date t n'utilise que des données jusqu'à t (test de troncature).
4. Signal décalé de t+1 (`lag >= 1`, contrôlé par `validate_config` et par `backtest`).
5. Hyperparamètres choisis sur train/validation.
6. Au premier `run_backtest.py --final`, l'empreinte SHA-256 des paramètres est écrite dans `data/outputs/gel_protocole.json`. Si le config change ensuite, le script refuse de recalculer le test.
7. Exploration visuelle limitée au train et à la validation.

**Modifications faites avant le gel** (au vu du développement seulement) :
- ajout de la baseline principale à exposition égale et du critère principal ;
- k = 2 imposé aux deux modèles (choix de l'équipe, 20/12/2026) ;
- poids qui dérivent entre deux rebalancements : la version précédente les gardait constants, ce qui offrait un rebalancement quotidien gratuit à toutes les stratégies ;
- drawdown maximal mesuré depuis la valeur de départ du portefeuille ;
- ajout de la validation walk-forward et des intervalles par bootstrap.
