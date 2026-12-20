# Limites des données et de la méthode

## Données
- **Source non officielle** : Yahoo Finance via `yfinance`. Les prix ajustés peuvent être recalculés rétroactivement (dividendes, splits) : on fige donc une copie dans `data/raw/donnees_etf.csv`.
- **Période** : janvier 2005 à décembre 2025, soit 5 283 jours de bourse. Elle contient peu d'épisodes de stress majeurs : 2008, mars 2020, 2022. Les conclusions reposent sur très peu d'événements indépendants.
- **ETF et non indices** : SPY, IEF et SHY sont des produits cotés. Leurs prix tiennent compte de leurs frais de gestion, ce qui est réaliste pour un investisseur, mais la série n'est pas celle de l'indice sous-jacent.
- **SHY comme proxy du cash** : ce n'est pas un compte rémunéré sans risque. Sa valeur varie légèrement avec les taux.
- **Une seule classe d'actions** : les régimes sont détectés à partir de SPY (marché américain) uniquement. Aucune variable macroéconomique n'est utilisée.
- **Dates communes** : seules les dates où les trois ETF sont cotés sont conservées. Aucune valeur manquante n'est remplie ni inventée. Contrôle qualité : 5 283 lignes brutes, 0 valeur manquante, 0 doublon, 0 ligne supprimée, aucun prix nul ou négatif. Le plus grand mouvement quotidien est de +14,5 % (SPY, 13/10/2008), un mouvement réel de la crise et non une erreur.

## Variables
- Les 251 premiers jours servent de warm-up (fenêtre du drawdown) : les variables commencent le 30/12/2005.
- Les fenêtres (63, 21 et 252 jours) sont des choix de modélisation, testés en robustesse.

## Méthode et évaluation
- Les régimes sont **identifiés a posteriori** par clustering non supervisé : il n'existe pas de vérité terrain, et les étiquettes (« calme », « agité ») sont une interprétation.
- Le modèle est **ajusté une seule fois** sur le train, sans réajustement périodique. Les régimes appris sur 2005-2017 peuvent ne plus décrire correctement 2021-2025.
- **Taux sans risque constant à 2 %** pour le Sharpe : simplification identique pour toutes les stratégies. Les taux réels étaient proches de 0 % en 2009-2015 et 2020-2021, et supérieurs à 4 % en 2006-2007 et 2023-2024. Le test de sensibilité (0, 2 et 4 %) ne change pas la conclusion sur le test final.
- **Coûts de transaction simplifiés** : un coût proportionnel au turnover (5 points de base par unité de turnover). Pas de glissement (slippage), pas de fiscalité, pas d'écart achat-vente variable en période de crise.
- **Exécution à la clôture** : le signal calculé à la clôture de t gagne le rendement de t+1, ce qui suppose d'acheter au cours de clôture de t. Avec un ou quatre jours de délai en plus, la conclusion est la même.
- **Décision mensuelle** : un régime qui apparaît et disparaît entre deux fins de mois n'a aucun effet sur l'allocation.
- Pas de vente à découvert ni de levier.
- **Poids par régime fixés à la main** (`allocation_rule`), non optimisés : ce sont des choix de jugement, qu'on ne prétend pas optimaux.
- **Période de test courte** (environ 5 ans) : les intervalles à 95 % sur les écarts de Sharpe sont larges. L'absence d'amélioration établie n'est pas une preuve d'inefficacité.
- Les résultats passés ne garantissent pas les résultats futurs.
