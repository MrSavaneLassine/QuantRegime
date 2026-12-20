# QuantRegime : détection des régimes de marché par Machine Learning et allocation dynamique de portefeuille

> **Avertissement.** Ce projet est une étude expérimentale à visée scientifique et pédagogique. Il ne constitue ni un conseil en investissement ni un outil de trading réel. Les résultats sont des simulations sur données historiques et ne garantissent aucune performance future.

Projet de Machine Learning appliqué à la finance quantitative, réalisé par une équipe de trois étudiants ingénieurs de l'École Mohammadia d'Ingénieurs (EMI).

- **Application déployée :** **[À COMPLÉTER : lien Streamlit Community Cloud]**
- **Rapport :** `report/` **[À COMPLÉTER : nom du fichier PDF]**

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
quantool/
├── README.md
├── requirements.txt             # dépendances de l'application (lu par Streamlit Cloud)
├── requirements-dev.txt         # + jupyter, pytest (travail local)
├── config.yaml                  # paramètres partagés : seed, dates, fenêtres, coûts, règle d'allocation
├── .gitignore
│
├── data/
│   ├── raw/                     # prix bruts yfinance (non versionnés)
│   ├── processed/               # prices.parquet, features.parquet
│   └── outputs/                 # régimes, profils, backtest, métriques, tables d'analyse
│
├── src/                         # fonctions réutilisables (aucune exécution)
│   ├── config.py                # lecture de config.yaml
│   ├── data_loader.py           # téléchargement et nettoyage
│   ├── features.py              # rendement glissant, volatilité, drawdown
│   ├── split.py                 # découpage chronologique
│   ├── models.py                # scaler, K-Means, GMM, choix de k, profils
│   ├── regime_analysis.py       # transitions, jours ambigus, épisodes, permutation
│   ├── viz_regimes.py           # graphiques Plotly des régimes
│   ├── allocation.py            # règle régime -> poids
│   ├── backtest.py              # décalage t+1, rebalancement, coûts, turnover
│   └── metrics.py               # rendement, volatilité, Sharpe, drawdown max, turnover
│
├── scripts/                     # points d'entrée
│   ├── run_data.py              # télécharge, nettoie, construit les variables
│   ├── run_models.py            # entraîne K-Means et GMM, écrit les régimes
│   ├── run_backtest.py          # lance le backtest et écrit les métriques
│   └── make_fake_features.py    # données SYNTHÉTIQUES pour tester (jamais pour le rapport)
│
├── notebooks/
│   ├── 01_exploration.ipynb     # exploration des données
│   ├── 02_clustering.ipynb      # choix de k, profils, K-Means vs GMM, erreurs
│   ├── 03_backtest.ipynb        # courbes de performance et métriques
│   └── 04_robustesse.ipynb      # variantes : période, fenêtres, k, coûts, rebalancement
│
├── app/
│   ├── app.py                   # accueil du dashboard Streamlit
│   └── pages/
│       ├── 1_Donnees.py         # prix, rendements, variables
│       ├── 2_Regimes.py         # régimes, profils, erreurs, importance des variables
│       └── 3_Backtest.py        # stratégies, métriques, développement vs test final
│
├── tests/                       # tests automatisés
│
├── docs/
│   ├── protocole.md             # protocole figé avant le backtest final
│   ├── limites_donnees.md       # source, conditions d'usage, biais, limites
│   └── checklist_leakage.md     # check-list anti-fuite utilisée pour la relecture croisée
│
└── report/                      # rapport scientifique final
```

**Règle de lecture :** `src/` contient les fonctions, `scripts/` les lance et produit des fichiers dans `data/`, `notebooks/` illustre, `app/` présente.

## 4. Installation

Prérequis : Python 3.10 ou supérieur **[À VÉRIFIER : version utilisée par l'équipe]**, `git`, et un accès internet pour le téléchargement des prix.

```bash
git clone <URL-DU-DEPOT>
cd quantool

python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

pip install -r requirements.txt            # application et pipeline
pip install -r requirements-dev.txt        # optionnel : notebooks et tests
```

## 5. Reproduire les expériences

Toutes les étapes lisent leurs paramètres dans `config.yaml` (graine aléatoire fixée à 42). Exécuter depuis la racine du dépôt, dans cet ordre :

```bash
python scripts/run_data.py         # 1. données : téléchargement, nettoyage, variables
python scripts/run_models.py       # 2. régimes : K-Means et GMM (ajustés sur le train)
python scripts/run_backtest.py     # 3. stratégies : backtest, coûts, métriques
python -m scripts.run_backtest --final # pour les resultats de tests
python -m streamlit run app/app.py          # 4. dashboard
```

Les dossiers `data/processed/` et `data/outputs/` sont versionnés pour que le dashboard fonctionne sans recalcul. `data/raw/` ne l'est pas : `run_data.py` le recrée.

**Remarque sur la reproductibilité des données.** Les prix ajustés de Yahoo Finance peuvent être légèrement révisés avec le temps (dividendes, ajustements). Un nouveau téléchargement peut donc produire de faibles écarts par rapport aux résultats du rapport. Les fichiers de `data/processed/` fournis dans le dépôt font foi pour retrouver exactement les résultats présentés.

**Tester sans les vraies données** (développement uniquement) :

```bash
python scripts/make_fake_features.py --out data/fake
python scripts/run_models.py --config config.yaml \
    --features data/fake/features.parquet --prices data/fake/prices.parquet --out data/fake_out
```

Ces données synthétiques ne servent qu'à vérifier que le code tourne. Elles ne doivent jamais apparaître dans le rapport. Ne pas versionner `data/fake/` ni `data/fake_out/`.

## 6. Données

| Élément | Détail |
|---|---|
| Source | Yahoo Finance via la bibliothèque `yfinance` (données ouvertes, sous réserve des conditions d'utilisation du service) |
| Actifs | **SPY** (actions américaines, série principale pour la détection des régimes), **IEF** (obligations d'État américaines 7-10 ans), **SHY** (obligations d'État américaines 1-3 ans, proxy de liquidités) |
| Prix | Prix ajustés de clôture, fréquence quotidienne |
| Période | **[À COMPLÉTER : dates exactes, par défaut 2005-01-01 à 2025-12-31 dans `config.yaml`]** |
| Contrôles qualité | Doublons, valeurs manquantes, dates communes aux trois ETF, fréquence, cohérence des prix |
| Rendements | Calculés à partir des prix ajustés (convention documentée dans `docs/protocole.md`) |

**Limites des données** (détaillées dans `docs/limites_donnees.md`) : biais de survivance possible, historique disponible limité aux dates de création des ETF, choix restreint de trois ETF, sensibilité à la période étudiée, dépendance à un fournisseur gratuit non garanti.

### Variables construites (uniquement avec l'information disponible à la date t)

| Variable | Définition | Fenêtre par défaut |
|---|---|---|
| `ret_63d` | Rendement de SPY sur les 63 derniers jours de bourse | 63 jours |
| `vol_21d` | Volatilité réalisée annualisée de SPY | 21 jours |
| `drawdown` | Écart du prix de SPY à son plus haut glissant | 252 jours |

Les fenêtres sont fixées dans `config.yaml` avant toute évaluation. **[À VÉRIFIER : fenêtres effectivement utilisées]**

## 7. Méthodologie

### 7.1 Découpage chronologique

Les données sont divisées **dans l'ordre du temps** en trois périodes, **avant** tout prétraitement :

| Période | Rôle | Dates |
|---|---|---|
| Entraînement (*train*) | Ajuster le scaler et les modèles | début → **[À COMPLÉTER : par défaut 2015-12-31]** |
| Validation | Choisir les hyperparamètres (k, covariance du GMM) | → **[À COMPLÉTER : par défaut 2019-12-31]** |
| Test final | Évaluation finale, consultée une seule fois règle figée | après la validation |

Les périodes train et validation forment la **période de développement**.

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

**Nombre de régimes :**

- **Modèle principal : k = 2**, régimes nommés **calme** et **agité**.
- **Test de robustesse : k = 3**, régimes nommés **calme**, **intermédiaire** et **agité**. **[À SUPPRIMER si non réalisé]**

Pourquoi deux régimes : les variables retenues séparent surtout des **niveaux de risque**, dominés par la volatilité. Les noms haussier / baissier décriraient une *direction* que le clustering ne mesure pas (un régime très volatil mélange chutes et rebonds violents). Les noms retenus décrivent ce que les profils montrent.

**Choix de k** (sur train et validation uniquement) :

- K-Means : parmi les k dont le plus petit cluster pèse au moins 5 % de la validation, meilleure silhouette de validation.
- GMM : parmi les modèles dont chaque composante pèse au moins 3 % de la validation, BIC (train) le plus bas.
- Le nombre de régimes final **[À COMPLÉTER : k retenu pour chaque modèle, forcé par `k_final` ou non]** est justifié dans le rapport.

**Stabilité :** les modèles sont réajustés sur 60 % et 80 % du train, et les régimes prédits sur la validation sont comparés à ceux du modèle complet (indice de Rand ajusté).

## 8. Allocation, baseline et backtest

### 8.1 Règle d'allocation (fixée à l'avance, non optimisée sur le test)

| Régime | SPY | IEF | SHY | Total |
|---|---|---|---|---|
| **Calme** | 70 % | 20 % | 10 % | 100 % |
| **Agité** | 5 % | 20 % | 75 % | 100 % |

**[À VÉRIFIER : les poids du régime agité doivent être identiques à ceux de `config.yaml`. La somme doit valoir 100 %.]**

La règle exprime l'idée suivante : en régime calme, on s'expose surtout aux actions ; en régime agité, on se réfugie dans les obligations courtes (SHY, proxy de liquidités). Le code vérifie que les poids de chaque régime somment à 100 % et qu'aucun poids n'est négatif. Les poids sont un choix a priori de l'équipe, **pas le résultat d'une optimisation**, ce qui limite le risque de sur-ajustement.

Avec le GMM, une variante optionnelle pondère les poids par les probabilités d'appartenance (`p_calme × poids calme + p_agité × poids agité`) afin de réduire le turnover. **[À SUPPRIMER si non réalisé]**

### 8.2 Stratégies comparées

| Stratégie | Description | Ce qu'elle isole |
|---|---|---|
| **K-Means dynamique** | Règle d'allocation appliquée aux régimes K-Means | Stratégie étudiée |
| **GMM dynamique** | Règle d'allocation appliquée aux régimes GMM | Stratégie étudiée |
| **Baseline équi-pondérée** | 1/3 SPY, 1/3 IEF, 1/3 SHY, rééquilibrée à la même fréquence que les stratégies | Référence statique simple |
| **Allocation fixe à exposition égale** | Poids fixes égaux à l'exposition moyenne de la stratégie, calculée sur la période de développement | **Valeur ajoutée du timing des régimes** (comparaison la plus rigoureuse) |
| **SPY seul** | 100 % SPY | Borne haute en risque et en rendement |

L'allocation fixe à exposition égale se calcule ainsi : `poids fixe = part de jours calmes × poids calme + part de jours agités × poids agité`, avec les parts mesurées sur la **période de développement** (jamais sur le test).

La baseline équi-pondérée n'a pas la même exposition aux actions que la stratégie (33 % de SPY en permanence contre 70 % en régime calme). La comparer sur le seul rendement serait trompeur : le Sharpe et le drawdown maximal comptent davantage, et l'allocation fixe à exposition égale permet une comparaison à risque comparable.

### 8.3 Conventions du backtest

| Paramètre | Valeur | Où la modifier |
|---|---|---|
| Exécution du signal | t+1 (signal calculé à la clôture de t, appliqué à partir de t+1) | `config.yaml` : `backtest.signal_lag` |
| Rebalancement | Mensuel, identique pour toutes les stratégies | `backtest.rebalance` |
| Coûts de transaction | 10 points de base sur le montant échangé | `backtest.cost_bps` |
| Taux sans risque (Sharpe) | 0 (hypothèse explicite) | `backtest.risk_free` |
| Annualisation | 252 jours de bourse | `docs/protocole.md` |

**[À VÉRIFIER : valeurs effectivement utilisées dans `config.yaml`]**

Un basculement entre régimes déplace une part importante du portefeuille. Les coûts et le turnover sont donc au cœur de la comparaison avec les références statiques.

## 9. Évaluation, interprétabilité et robustesse

### 9.1 Métriques

- **Stratégie :** rendement annualisé, volatilité annualisée, ratio de Sharpe, drawdown maximal, turnover.
- **Clustering :** taille des groupes, silhouette, inertie (K-Means), BIC et AIC (GMM), stabilité (indice de Rand ajusté).

### 9.2 Interprétabilité

K-Means et GMM sont non supervisés ; l'interprétation repose donc sur :

- les **profils statistiques des régimes** (moyenne, médiane, écart-type du rendement, de la volatilité et du drawdown, rendement et volatilité annualisés du SPY sur les jours du régime), calculés sur la période de développement ;
- l'**analyse des erreurs et des cas difficiles** : transitions rapides (changements de régime par an, part de périodes très courtes), jours ambigus (K-Means : ratio de distance aux deux centres les plus proches), jours à faible confiance (GMM : probabilité maximale inférieure à 0,6), comportement pendant des épisodes atypiques (crise de 2008, Covid 2020, inflation et hausse des taux 2022, année calme 2017), accord entre K-Means et GMM ;
- l'**importance par permutation** : si l'on mélange aléatoirement une variable, quelle part des jours change de régime ?

SHAP n'est pas utilisé : il n'est pas requis pour expliquer directement un clustering.

### 9.3 Robustesse (`notebooks/04_robustesse.ipynb`)

Variations raisonnables de : sous-périodes, fenêtres des variables, nombre de clusters, type de covariance du GMM, coûts de transaction (0, 5, 10, 25 points de base), fréquence de rebalancement (hebdomadaire, mensuelle, trimestrielle).

**Bonus [À SUPPRIMER si non réalisé] :** test sur le CAC 40 (`^FCHI`) en appliquant les modèles figés, sans réajustement, via `python scripts/run_models.py --apply data/processed/features_cac.parquet --suffix cac`. À interpréter avec prudence : le CAC 40 est exprimé en euros et c'est un indice de prix (dividendes non inclus), donc non strictement comparable aux ETF ajustés.

## 10. Résultats

> **[À COMPLÉTER avec les chiffres réels issus de `data/outputs/metrics.csv`. Ne rien recopier d'un test sur données synthétiques.]**

### Période de test final (hors échantillon, après coûts)

| Stratégie | Rendement annualisé | Volatilité annualisée | Sharpe | Drawdown max | Turnover |
|---|---|---|---|---|---|
| K-Means dynamique | | | | | |
| GMM dynamique | | | | | |
| Baseline équi-pondérée | | | | | |
| Allocation fixe à exposition égale | | | | | |
| SPY seul | | | | | |

### Principaux constats

- **[À COMPLÉTER : régimes détectés, profils, noms confirmés ou non par les statistiques]**
- **[À COMPLÉTER : la stratégie dynamique fait-elle mieux que la baseline ? que l'allocation à exposition égale ?]**
- **[À COMPLÉTER : effet des coûts et de la fréquence de rebalancement]**
- **[À COMPLÉTER : épisodes difficiles, par exemple 2022 où actions et obligations ont baissé ensemble]**

Les conclusions doivent être présentées telles quelles, y compris si la stratégie sous-performe les références.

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
| 3. Backtest | Courbes des stratégies, métriques, développement vs test final, sensibilité aux coûts |

**Déploiement :** Streamlit Community Cloud, **[À COMPLÉTER : lien]**. Le fichier `requirements.txt` à la racine est celui lu par la plateforme (ne pas y mettre `jupyter` ni `pytest`).

**Procédure locale si le déploiement est indisponible :** suivre les sections 4 et 5, puis `streamlit run app/app.py`.

## 12. Limites

- **Un modèle ajusté une seule fois.** Scaler et modèles sont ajustés sur le train et jamais réajustés sur le test. Si le marché change de structure après la période d'entraînement, les régimes du test peuvent être mal décrits. Un réajustement *walk-forward* serait une extension naturelle.
- **Régimes en échantillon.** Les régimes de la période d'entraînement sont « en échantillon ». Seuls la validation et le test sont hors échantillon.
- **Instabilité possible des régimes.** K-Means et GMM peuvent différer fortement (mesuré par l'indice de Rand ajusté). Aucun des deux n'est « la vérité ».
- **Noms des régimes.** Ils découlent de l'ordre de volatilité, pas d'une mesure de direction. Ils sont indicatifs.
- **Règle d'allocation simple.** Les poids sont un choix a priori, non optimisé. D'autres règles pourraient donner d'autres résultats.
- **Coûts simplifiés.** Les coûts sont modélisés en points de base sur le montant échangé, sans impact de marché ni écart achat-vente variable.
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

Les tests de la partie modèles (9) vérifient notamment : découpage chronologique sans chevauchement, scaler ajusté sur le train seulement, absence de réajustement lors de la prédiction, régimes ordonnés par volatilité, probabilités du GMM sommant à 1, invariance du régime à la date t vis-à-vis des données futures, format des fichiers d'échange. **[À COMPLÉTER : tests ajoutés pour les données et le backtest, par exemple somme des poids égale à 100 %, décalage t+1, test de troncature des variables]**

## 14. Équipe et répartition du travail

| Membre | Responsabilité | Fichiers principaux |
|---|---|---|
| **Datouni** | Données, variables, protocole, assemblage du rapport et de la présentation | `data_loader.py`, `features.py`, `split.py`, `run_data.py`, notebook 01, `docs/`, `1_Donnees.py` |
| **Lassine** | Modèles ML (K-Means, GMM), interprétabilité, analyse des erreurs | `models.py`, `regime_analysis.py`, `viz_regimes.py`, `run_models.py`, notebook 02, `2_Regimes.py` |
| **Koudouss** | Règle d'allocation, backtest, métriques, dashboard, déploiement | `allocation.py`, `backtest.py`, `metrics.py`, `run_backtest.py`, notebook 03, `app.py`, `3_Backtest.py` |

**[À VÉRIFIER : noms des membres et répartition réelle]**

Chacun a rédigé les sections du rapport correspondant à sa partie ; la robustesse (notebook 04), la discussion et la conclusion ont été traitées en commun. Le contrôle anti-fuite a été fait par relecture croisée.

## 15. Livrables

| Livrable | Emplacement |
|---|---|
| Rapport scientifique (contexte, problématique, théorie, méthodologie, résultats, discussion, limites, conclusion) | `report/` |
| Présentation orale avec démonstration | **[À COMPLÉTER : fichier]** |
| Prototype interactif | `app/` et lien de déploiement |
| Code source Python, notebooks, configuration, dépendances | ce dépôt |
| Données utilisées ou procédure de récupération, avec sources, période, définitions et limites | `data/processed/`, `scripts/run_data.py`, `docs/limites_donnees.md` |
| Instructions de reproduction et de lancement de l'application | sections 4, 5 et 11 de ce README |

## 16. Références

- scikit-learn, Clustering : https://scikit-learn.org/stable/modules/clustering.html
- scikit-learn, Gaussian Mixture Models : https://scikit-learn.org/stable/modules/mixture.html
- scikit-learn, Validation croisée : https://scikit-learn.org/stable/modules/cross_validation.html
- yfinance : https://github.com/ranaroussi/yfinance
- Streamlit : https://docs.streamlit.io/
- Yahoo Finance : https://finance.yahoo.com/
