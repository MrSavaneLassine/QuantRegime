# QuantRegime : détection des régimes de marché par Machine Learning et allocation dynamique de portefeuille

> **Avertissement.** Ce projet est une étude expérimentale à visée scientifique et pédagogique. Il ne constitue ni un conseil en investissement ni un outil de trading réel. Les résultats sont des simulations sur données historiques et ne garantissent aucune performance future.

Projet de Machine Learning appliqué à la finance quantitative, réalisé par une équipe de trois étudiants ingénieurs de l'École Mohammadia d'Ingénieurs (EMI).

- **Rapport :** [`report/rapport.pdf`](report/rapport.pdf)
- **Présentation :** [`report/presentation.pptx`](report/presentation.pptx)
- **Application :** `streamlit run app/app.py` en local ; déploiement en ligne décrit en [section 11](#11-dashboard-et-déploiement)

**Résultat en une phrase.** Sur le test final (2021-2025, après coûts), ni K-Means ni le GMM ne font mieux qu'une allocation fixe de même exposition moyenne ; la forte réduction du drawdown observée en développement vient de la seule crise de 2008.

---

## Table des matières

1. [Question de recherche](#1-question-de-recherche)
2. [Résumé de la démarche](#2-résumé-de-la-démarche)
3. [Structure du dépôt](#3-structure-du-dépôt)
4. [Installation](#4-installation)
5. [Reproduire les expériences](#5-reproduire-les-expériences)
6. [Données](#6-données)
7. [Méthodologie](#7-méthodologie)
8. [Allocation, baseline et backtest](#8-allocation-baseline-et-backtest)
9. [Évaluation, interprétabilité et robustesse](#9-évaluation-interprétabilité-et-robustesse)
10. [Résultats](#10-résultats)
11. [Dashboard et déploiement](#11-dashboard-et-déploiement)
12. [Limites](#12-limites)
13. [Tests](#13-tests)
14. [Équipe et répartition du travail](#14-équipe-et-répartition-du-travail)
15. [Livrables](#15-livrables)
16. [Références](#16-références)

---

## 1. Question de recherche

> La détection de régimes de marché par clustering permet-elle d'améliorer le profil rendement-risque d'une stratégie d'allocation par rapport à des stratégies de référence, lors d'une évaluation chronologique hors échantillon et après prise en compte des coûts de transaction ?

**Aucune amélioration de performance n'est présumée.** Un résultat négatif ou nuancé est scientifiquement valable s'il est correctement établi et discuté. Le projet est évalué sur la rigueur de la démarche (absence de fuite de données, comparaison équitable, transparence des hypothèses, reproductibilité), pas sur un ratio de Sharpe élevé.

## 2. Résumé de la démarche

Les marchés alternent entre des phases calmes et des phases agitées. Ces configurations sont appelées **régimes de marché**.

1. On télécharge les prix ajustés de trois ETF (SPY, IEF, SHY) et on construit des variables décrivant l'état du marché à chaque date : rendement glissant, volatilité réalisée, drawdown.
2. On laisse deux algorithmes **non supervisés** (K-Means et Gaussian Mixture Model) regrouper les jours qui se ressemblent. Personne ne leur dit quels groupes existent.
3. On décrit chaque groupe par ses statistiques et on le nomme (**calme**, **agité**).
4. Une règle d'allocation **simple, explicite et fixée à l'avance** associe chaque régime à des poids dans SPY, IEF et SHY.
5. On teste cette règle **hors échantillon**, avec décalage du signal à t+1 et coûts de transaction, et on la compare à des références statiques sur les mêmes périodes.
6. On analyse les erreurs, la stabilité des régimes et la robustesse des conclusions.

## 3. Structure du dépôt

```
QuantRegime/
├── config.yaml                  # source unique des paramètres
├── requirements.txt             # application et pipeline (lu par Streamlit Cloud)
├── requirements-dev.txt         # + notebooks, tests, figures
├── data/
│   ├── raw/                     # prix bruts Yahoo Finance, figés et versionnés
│   ├── processed/               # prices.parquet, features.parquet
│   └── outputs/                 # régimes, profils, backtest, métriques, robustesse, gel du protocole
├── src/                         # fonctions (aucune exécution)
│   ├── config.py                # lecture et contrôle du config, empreinte du protocole
│   ├── data_loader.py           # téléchargement, contrôle qualité, nettoyage
│   ├── features.py              # rendement glissant, volatilité, drawdown
│   ├── split.py, explore.py     # découpage chronologique, statistiques d'exploration
│   ├── models.py                # scaler, K-Means, GMM, choix de k, profils
│   ├── walkforward.py           # validation walk-forward à fenêtre croissante
│   ├── regime_analysis.py       # transitions, cas difficiles, permutation, décisions
│   ├── allocation.py            # régime -> poids, baseline à exposition égale
│   ├── strategies.py            # catalogue des stratégies (noms, couleurs, poids)
│   ├── backtest.py              # signal t+1, rebalancement, dérive, coûts, turnover
│   ├── metrics.py               # métriques et bootstrap des écarts de Sharpe
│   ├── pipeline.py              # enchaînement régimes -> backtest -> métriques
│   ├── robustness.py            # variantes, un paramètre à la fois
│   └── viz_regimes.py           # graphiques Plotly des régimes
├── scripts/
│   ├── run_all.py               # TOUT relancer et enregistrer les sorties du terminal
│   ├── run_data.py, run_models.py, run_walkforward.py
│   ├── run_backtest.py, run_robustness.py, make_figures.py
│   ├── check_truncation.py      # preuve d'absence de fuite dans les variables
│   └── make_fake_features.py    # données SYNTHÉTIQUES pour les tests (jamais pour le rapport)
├── notebooks/                   # 01 exploration, 02 clustering, 03 backtest, 04 robustesse
├── app/                         # dashboard Streamlit : accueil + 4 pages
├── tests/                       # tests automatisés
├── docs/                        # protocole, limites des données, checklist anti-fuite
└── report/                      # rapport (PDF et LaTeX), présentation, figures, tableaux, logs
```

**Règle de lecture :** `src/` contient les fonctions, `scripts/` les lance et produit des fichiers dans `data/`, `notebooks/` illustre, `app/` présente.

## 4. Installation

Prérequis : Python 3.12 ou plus récent et `git`. Les prix sont fournis dans le dépôt : aucun téléchargement n'est nécessaire.

```bash
git clone https://github.com/MrSavaneLassine/QuantRegime.git
cd QuantRegime

python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

pip install -r requirements.txt            # application et pipeline
pip install -r requirements-dev.txt        # optionnel : notebooks et tests
```

## 5. Reproduire les expériences

Une seule commande, depuis la racine du dépôt :

```bash
python scripts/run_all.py --final               # environ une demi-minute
python scripts/run_all.py --final --notebooks   # réexécute aussi les notebooks
```

Elle lance chaque étape dans l'ordre, s'arrête à la première erreur et **enregistre la sortie du terminal** dans `report/logs/` :

| Étape | Commande équivalente | Fichier enregistré |
|---|---|---|
| Tests automatisés | `python -m pytest tests -v` | `01_tests.txt` |
| Données et variables | `python scripts/run_data.py` | `02_donnees.txt` |
| Test de troncature | `python scripts/check_truncation.py` | `03_troncature.txt` |
| K-Means et GMM | `python scripts/run_models.py` | `04_modeles.txt` |
| Validation walk-forward | `python scripts/run_walkforward.py` | `05_walkforward.txt` |
| Backtest et test final | `python scripts/run_backtest.py --final` | `06_backtest.txt` |
| Robustesse | `python scripts/run_robustness.py --final` | `07_robustesse.txt` |
| Figures et tableaux du rapport | `python scripts/make_figures.py` | `08_figures.txt` |

Sans `--final`, `run_backtest.py` et `run_robustness.py` s'arrêtent au 31/12/2020 et écrivent des fichiers `*_dev.csv` : les résultats du test ne sont pas écrasés.

**Gel du protocole.** Au premier `--final`, l'empreinte des paramètres est enregistrée dans `data/outputs/gel_protocole.json`. Si `config.yaml` change ensuite (modèles, règle, coûts, dates...), le script refuse de recalculer le test. Relancer avec le même config reproduit les mêmes chiffres.

**Retélécharger les prix.** Supprimer `data/raw/donnees_etf.csv` puis lancer `run_data.py`. Yahoo Finance révise parfois les prix ajustés : les résultats peuvent alors s'écarter légèrement de ceux du rapport. Les fichiers fournis font foi.

## 6. Données

| Élément | Détail |
|---|---|
| Source | Yahoo Finance via la bibliothèque `yfinance` (données ouvertes, sous réserve des conditions d'utilisation du service) |
| Actifs | **SPY** (actions américaines, série principale pour la détection des régimes), **IEF** (obligations d'État américaines 7-10 ans), **SHY** (obligations d'État américaines 1-3 ans, proxy de liquidités) |
| Prix | Prix ajustés de clôture, fréquence quotidienne |
| Période | Du 03/01/2005 au 31/12/2025, 5 283 jours de bourse |
| Contrôles qualité | 0 doublon, 0 valeur manquante, dates communes aux trois ETF, aucun prix nul ou négatif |
| Rendements | Calculés à partir des prix ajustés (convention documentée dans `docs/protocole.md`) |

**Limites des données** (détaillées dans `docs/limites_donnees.md`) : biais de survivance possible, historique disponible limité aux dates de création des ETF, choix restreint de trois ETF, sensibilité à la période étudiée, dépendance à un fournisseur gratuit non garanti.

### Variables construites (uniquement avec l'information disponible à la date t)

| Variable | Définition | Fenêtre par défaut |
|---|---|---|
| `ret_63d` | Rendement de SPY sur les 63 derniers jours de bourse | 63 jours |
| `vol_21d` | Volatilité réalisée annualisée de SPY | 21 jours |
| `drawdown` | Écart du prix de SPY à son plus haut glissant | 252 jours |

Les fenêtres sont fixées dans `config.yaml` avant toute évaluation et testées en robustesse.

## 7. Méthodologie

### 7.1 Découpage chronologique

Les données sont divisées **dans l'ordre du temps** en trois périodes, **avant** tout prétraitement :

| Période | Rôle | Dates |
|---|---|---|
| Entraînement (*train*) | Ajuster le scaler et les modèles | 30/12/2005 → 29/12/2017 (3 021 jours) |
| Validation | Choisir les hyperparamètres (k, covariance du GMM) | 02/01/2018 → 31/12/2020 (756 jours) |
| Test final | Évaluation finale, règle figée | 04/01/2021 → 31/12/2025 (1 255 jours) |

Les périodes train et validation forment la **période de développement**.

**Validation walk-forward.** Sur le développement, neuf plis à fenêtre croissante : pour chaque année de 2012 à 2020, scaler et modèle sont ajustés sur tout le passé puis évalués sur l'année. Elle sert à comparer les valeurs de k sur plusieurs années hors échantillon.

### 7.2 Prévention des fuites de données

- Aucun mélange aléatoire des observations.
- Scaler (`StandardScaler`) et modèles ajustés **uniquement sur le train**, puis appliqués tels quels à la validation et au test. Aucun réajustement sur le test.
- Chaque variable à la date t n'utilise que des données jusqu'à t. Vérifié par un **test de troncature** : recalculer sur des données coupées après t doit donner la même valeur à t.
- **Décalage du signal :** un régime calculé à la clôture de t n'est appliqué qu'à partir de **t+1**.
- Hyperparamètres choisis sur train et validation. **Le test n'intervient jamais dans un choix.**
- Mêmes périodes, mêmes coûts et mêmes conventions pour toutes les stratégies comparées.
- Relecture croisée du code avec `docs/checklist_leakage.md`.

### 7.3 Modèles

| Modèle | Rôle | Principe |
|---|---|---|
| **K-Means** | Clustering non supervisé | Regroupe les observations standardisées autour de k centres ; affectation tranchée |
| **GMM** (Gaussian Mixture Model) | Clustering probabiliste | Modélise les observations comme un mélange de lois normales ; fournit des probabilités d'appartenance |

**Numérotation des régimes :** les régimes sont numérotés par **volatilité croissante** (0 = le plus calme). Le numéro a ainsi le même sens quel que soit le modèle ou la graine.

**Nombre de régimes : k = 2 pour les deux modèles**, nommés **calme** et **agité** ; k = 3 et k = 4 sont testés en robustesse.

- K-Means : k = 2 est le choix automatique (meilleure silhouette de validation, et seul k dont chaque groupe pèse au moins 5 % de la validation).
- GMM : le BIC seul choisirait k = 3. Nous imposons k = 2 (`k_final`) : meilleure silhouette de validation (0,36 contre 0,27), régimes plus souvent observés d'une année à l'autre en walk-forward, et même règle d'allocation pour les deux modèles.

Pourquoi « calme » et « agité » : les variables séparent surtout des **niveaux de risque**. « Haussier » et « baissier » décriraient une direction que le clustering ne mesure pas.

**Stabilité :** les modèles sont réajustés sur 60 % et 80 % du train, et les régimes prédits sur la validation sont comparés à ceux du modèle complet (indice de Rand ajusté).

## 8. Allocation, baseline et backtest

### 8.1 Règle d'allocation (fixée à l'avance, non optimisée sur le test)

| Régime | SPY | IEF | SHY | Total |
|---|---|---|---|---|
| **Calme** | 70 % | 20 % | 10 % | 100 % |
| **Agité** | 5 % | 20 % | 75 % | 100 % |

Le code vérifie que les poids de chaque régime somment à 100 % et qu'aucun n'est négatif. Ces poids sont un choix a priori de l'équipe, **pas le résultat d'une optimisation**.

### 8.2 Stratégies comparées

| Stratégie | Poids SPY / IEF / SHY | Rôle |
|---|---|---|
| **K-Means dynamique**, **GMM dynamique** | selon le régime | Stratégies étudiées |
| **Exposition égale (K-Means)** | 65,7 / 20 / 14,3 % | **Baseline principale** de K-Means |
| **Exposition égale (GMM)** | 52,2 / 20 / 27,8 % | **Baseline principale** du GMM |
| 60/40 | 60 / 40 / 0 % | Portefeuille classique |
| Équipondérée | 1/3 chacun | Référence naïve |
| Défensive statique | 30 / 40 / 30 % | Référence prudente |
| Poids calme permanents | 70 / 20 / 10 % | Régime calme sans jamais se retirer |
| SPY seul | 100 / 0 / 0 % | Borne haute en risque |

**Pourquoi une baseline à exposition égale ?** Une stratégie qui détient moins d'actions perd mécaniquement moins en période de chute. Pour savoir si le *moment* du retrait apporte quelque chose, il faut la comparer à un portefeuille qui détient en permanence la même quantité moyenne d'actions : `poids fixe = part des jours calmes × poids calme + part des jours agités × poids agité`, avec les parts mesurées sur le **développement** (jamais sur le test).

### 8.3 Conventions du backtest

| Paramètre | Valeur | `config.yaml`, section `backtest` |
|---|---|---|
| Exécution du signal | t+1 | `lag` |
| Rebalancement | Mensuel, identique pour toutes les stratégies | `rebalance` |
| Entre deux rebalancements | Les poids dérivent avec les prix | `drift` |
| Coûts de transaction | 5 points de base × turnover (achats + ventes) | `cost_bps` |
| Taux sans risque (Sharpe) | 2 % par an, constant | `risk_free` |
| Annualisation | 252 jours de bourse | `features.trading_days` |

## 9. Évaluation, interprétabilité et robustesse

### 9.1 Métriques

- **Stratégie :** rendement annualisé, volatilité annualisée, ratio de Sharpe, drawdown maximal, turnover ; intervalle à 95 % sur les écarts de Sharpe par bootstrap par blocs.
- **Clustering :** taille des groupes, silhouette, inertie (K-Means), BIC et AIC (GMM), stabilité (indice de Rand ajusté).

### 9.2 Interprétabilité

K-Means et GMM sont non supervisés ; l'interprétation repose donc sur :

- les **profils statistiques des régimes** (moyenne, médiane, écart-type du rendement, de la volatilité et du drawdown, rendement et volatilité annualisés du SPY sur les jours du régime), calculés sur la période de développement ;
- l'**analyse des erreurs et des cas difficiles** : transitions rapides (changements de régime par an, part de périodes très courtes), jours ambigus (K-Means : ratio de distance aux deux centres les plus proches), jours à faible confiance (GMM : probabilité maximale inférieure à 0,6), comportement pendant des épisodes atypiques (crise de 2008, Covid 2020, inflation et hausse des taux 2022, année calme 2017), accord entre K-Means et GMM, et conséquences de chaque retrait du marché ;
- l'**importance par permutation** : si l'on mélange aléatoirement une variable, quelle part des jours change de régime ?

SHAP n'est pas utilisé : il n'est pas requis pour expliquer directement un clustering.

### 9.3 Robustesse (`notebooks/04_robustesse.ipynb`)

Un paramètre à la fois : k, covariance du GMM, fenêtres et choix des variables, fin de l'entraînement, coûts, fréquence de rebalancement, délai d'exécution, dérive, taux sans risque, pondération par les probabilités du GMM, réajustement annuel, sous-périodes et graine aléatoire.

## 10. Résultats

### Test final (2021-2025, hors échantillon, après coûts)

| Stratégie | Rendement annualisé | Volatilité annualisée | Sharpe | Drawdown max | Turnover annuel |
|---|---|---|---|---|---|
| **K-Means dynamique** | 7,7 % | 12,0 % | 0,48 | -25,2 % | 1,18 |
| **GMM dynamique** | 6,1 % | 8,2 % | 0,50 | -18,1 % | 3,23 |
| Exposition égale (K-Means) | 9,3 % | 11,5 % | 0,64 | -20,1 % | 0,18 |
| Exposition égale (GMM) | 7,6 % | 9,2 % | 0,61 | -17,5 % | 0,21 |
| 60/40 | 7,8 % | 10,9 % | 0,54 | -21,3 % | 0,18 |
| Équipondérée 1/3 | 4,8 % | 6,7 % | 0,41 | -15,5 % | 0,19 |
| Défensive statique | 4,1 % | 6,4 % | 0,32 | -15,7 % | 0,18 |
| Poids calme permanents | 9,9 % | 12,2 % | 0,65 | -20,9 % | 0,16 |
| SPY seul | 14,4 % | 17,1 % | 0,72 | -24,5 % | 0,00 |

| Écart de Sharpe sur le test | Écart | Intervalle à 95 % |
|---|---|---|
| K-Means contre exposition égale | -0,16 | [-0,39 ; +0,00] |
| GMM contre exposition égale | -0,10 | [-0,72 ; +0,48] |

### Principaux constats

- **Régimes.** Le régime agité de K-Means est rare (6,6 % des jours de développement) et réservé aux crises ; celui du GMM est plus large (27,4 %). Tous les jours agités de K-Means le sont aussi pour le GMM.
- **Développement.** Les deux stratégies réduisent fortement le drawdown maximal (-23 % contre -37 % à exposition égale pour K-Means, -14 % contre -29 % pour le GMM).
- **Test final.** Cet avantage disparaît. Aucune amélioration du Sharpe n'est établie, et les deux estimations sont négatives.
- **Origine de l'avantage.** Il vient de 2008-2009. Sur les cinq sous-périodes suivantes, l'écart de Sharpe est nul ou négatif.
- **Pourquoi.** Le signal arrive tard et la décision est mensuelle : pendant le test, K-Means se retire deux fois (juillet 2022 et mai 2025) et manque deux rebonds de SPY (+9,2 % et +6,3 %).
- **Robustesse.** Sur le test, K-Means ne bat sa baseline que dans 3 variantes sur 23, le GMM dans 5 sur 25. Les coûts n'expliquent pas le résultat : il reste négatif à 0 point de base.

## 11. Dashboard et déploiement

Le dashboard Streamlit / Plotly présente : prix et rendements, variables, régimes détectés, profils des clusters, erreurs et cas difficiles, résultats du backtest et comparaison aux stratégies de référence. Il distingue clairement la **période de développement** et le **test final**.

```bash
streamlit run app/app.py
```

| Page | Contenu |
|---|---|
| Accueil (`app.py`) | Présentation, navigation, avertissement |
| 1. Données | Prix, rendements, variables, corrélations, épisodes de forte volatilité |
| 2. Régimes | Régimes dans le temps, profils, choix de k, K-Means vs GMM, erreurs, importance des variables |
| 3. Backtest | Métriques, courbes, exposition et décisions, développement ou test final |
| 4. Robustesse | Toutes les variantes, sous-périodes |

**Déploiement sur Streamlit Community Cloud** (gratuit) :

1. Pousser le projet sur GitHub (`data/processed/` et `data/outputs/` compris).
2. Se connecter sur https://share.streamlit.io avec le compte GitHub qui a accès au dépôt.
3. **Create app**, choisir le dépôt, la branche `main` et le fichier `app/app.py`.
4. Dans les paramètres avancés, choisir Python 3.12 ou 3.13, puis déployer.

La plateforme installe `requirements.txt` (ne pas y ajouter `jupyter` ni `pytest`). L'application lit les fichiers du dépôt : elle ne recalcule rien.

**En local :** suivre la section 4, puis `streamlit run app/app.py`.

## 12. Limites

- **Un modèle ajusté une seule fois.** Scaler et modèles sont ajustés sur le train et jamais réajustés sur le test. Si le marché change de structure après la période d'entraînement, les régimes du test peuvent être mal décrits. Le réajustement annuel, testé en robustesse, n'améliore pas la conclusion.
- **Régimes en échantillon.** Les régimes de la période d'entraînement sont « en échantillon ». Seuls la validation et le test sont hors échantillon.
- **Instabilité possible des régimes.** K-Means et GMM peuvent différer fortement (mesuré par l'indice de Rand ajusté). Aucun des deux n'est « la vérité ».
- **Noms des régimes.** Ils découlent de l'ordre de volatilité, pas d'une mesure de direction. Ils sont indicatifs.
- **Règle d'allocation simple.** Les poids sont un choix a priori, non optimisé. D'autres règles pourraient donner d'autres résultats.
- **Coûts simplifiés.** Les coûts sont modélisés en points de base sur le montant échangé, sans impact de marché ni écart achat-vente variable.
- **Peu de crises.** Le train ne contient qu'une crise majeure. Les intervalles sur les écarts de Sharpe sont larges : l'absence d'amélioration établie n'est pas une preuve d'inefficacité.
- **Univers restreint.** Trois ETF américains seulement ; les conclusions ne se généralisent pas telles quelles à d'autres marchés ou à d'autres périodes.
- **Données.** Fournisseur gratuit, biais de survivance possible, prix ajustés révisables dans le temps.
- **Corrélation actions-obligations.** En période d'inflation et de hausse des taux (2022), les obligations n'ont pas protégé : la règle ne couvre pas ce cas.
- **Pas de conseil en investissement.** Les performances simulées ne garantissent rien pour l'avenir.

Les résultats négatifs ou nuancés sont discutés dans le rapport.

## 13. Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

41 tests, dont :

- **données** : variables recalculées à la main, test de troncature (et vérification qu'il détecte une fuite introduite volontairement), découpage, rejet d'un config incohérent ;
- **modèles** : scaler ajusté sur le train seulement, aucun réajustement à la prédiction, régimes ordonnés par volatilité, probabilités du GMM ;
- **backtest** : un régime connu en t n'a aucun effet avant t+1 (quatre fréquences), petit exemple recalculé à la main, somme des poids, coûts, baseline à exposition égale, walk-forward ;
- **dashboard** : chaque page s'affiche sans erreur, avec toutes ses options.

## 14. Équipe et répartition du travail

| Membre | Responsabilité | Fichiers principaux |
|---|---|---|
| **Datouni** | Données, variables, protocole, assemblage du rapport et de la présentation | `data_loader.py`, `features.py`, `split.py`, `explore.py`, `run_data.py`, notebook 01, `docs/`, `1_Donnees.py` |
| **Lassine** | Modèles ML (K-Means, GMM), interprétabilité, analyse des erreurs | `models.py`, `regime_analysis.py`, `viz_regimes.py`, `run_models.py`, notebook 02, `2_Regimes.py` |
| **Koudouss** | Règle d'allocation, backtest, métriques, dashboard, déploiement | `allocation.py`, `strategies.py`, `backtest.py`, `metrics.py`, `run_backtest.py`, notebook 03, `app.py`, `3_Backtest.py` |

La validation walk-forward, la robustesse (notebook 04), la discussion et la conclusion relèvent du travail commun.

## 15. Livrables

| Livrable | Emplacement |
|---|---|
| Rapport scientifique (contexte, problématique, théorie, méthodologie, résultats, discussion, limites, conclusion) | `report/rapport.pdf` (source : `report/rapport.tex`) |
| Présentation orale avec démonstration | `report/presentation.pptx` |
| Prototype interactif | `app/` (déploiement : section 11) |
| Code source Python, notebooks, configuration, dépendances | ce dépôt |
| Données utilisées ou procédure de récupération, avec sources, période, définitions et limites | `data/raw/`, `data/processed/`, `scripts/run_data.py`, `docs/limites_donnees.md` |
| Instructions de reproduction et de lancement de l'application | sections 4, 5 et 11 de ce README |

## 16. Références

- scikit-learn, Clustering : https://scikit-learn.org/stable/modules/clustering.html
- scikit-learn, Gaussian Mixture Models : https://scikit-learn.org/stable/modules/mixture.html
- scikit-learn, Validation croisée : https://scikit-learn.org/stable/modules/cross_validation.html
- yfinance : https://github.com/ranaroussi/yfinance
- Streamlit : https://docs.streamlit.io/
- Yahoo Finance : https://finance.yahoo.com/
