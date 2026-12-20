# Checklist anti-fuite de données

Les preuves ci-dessous ont été obtenues en exécutant le code le 20/12/2026 ; les sorties complètes sont dans `report/logs/`.
La dernière colonne est réservée au **relecteur** (un membre qui n'a pas écrit le code concerné) : cocher après avoir vérifié soi-même.

| # | Règle | Où la vérifier | Preuve obtenue | Relu |
|---|-------|----------------|----------------|----|
| 1 | Découpage chronologique, jamais aléatoire | `src/split.py`, `config.yaml` (`split`) | `test_split_is_chronological_and_disjoint`, `test_split_covers_everything_in_order` ; 3 021 / 756 / 1 255 jours sans recouvrement | [ ] |
| 2 | Découpage fait avant tout ajustement (scaler, modèle) | `src/models.py` | `test_scaler_fitted_on_train_only` | [ ] |
| 3 | Scaler et modèles ajustés sur le train, puis seulement appliqués | `src/models.py`, `scripts/run_models.py` | `test_predict_does_not_refit` | [ ] |
| 4 | Chaque variable à la date t n'utilise que des données jusqu'à t | `src/features.py` | `check_truncation.py` : 32 dates, 0 échec. `test_truncation_detects_a_leak` vérifie que ce contrôle échoue bien quand on introduit une fuite | [ ] |
| 5 | Aucun `rolling(center=True)`, aucun `bfill`, aucun `shift` négatif sur les prix ou les variables | recherche dans `src/` | Deux `shift(-1)`, hors calcul du signal : calendrier de rebalancement (`backtest.py`) et lecture après coup des retraits (`decisions_table`) | [ ] |
| 6 | Signal calculé à la clôture de t, appliqué à partir de t+1 | `src/backtest.py`, `src/config.py` | `test_no_lookahead` (4 fréquences), `test_lag_zero_is_refused` | [ ] |
| 7 | Numérotation des régimes fixée sur le train | `src/models.py` | `test_regimes_ordered_by_volatility` ; l'ordre est stocké dans le modèle | [ ] |
| 8 | k et covariance choisis sur train/validation ; poids figés avant le test | `docs/protocole.md` (section 5), `config.yaml` | `model_selection_*.csv`, `walkforward_summary.csv` : aucune date de test | [ ] |
| 9 | Test final calculé avec une règle figée | `data/outputs/gel_protocole.json` | Empreinte SHA-256 enregistrée au premier `--final` ; tout changement est refusé | [ ] |
| 10 | Exploration limitée au train et à la validation | `notebooks/01_exploration.ipynb` | `INCLURE_TEST = False` | [ ] |
| 11 | Exposition de la baseline principale calculée sur le développement | `src/strategies.py` | `r.loc[:val_end]` dans `build_weights` | [ ] |
| 12 | Mêmes coûts et mêmes périodes pour toutes les stratégies | `src/pipeline.py` | `run_strategies` applique un seul jeu de paramètres | [ ] |
| 13 | Données brutes figées et reproductibles | `data/raw/donnees_etf.csv` | `run_data.py` relit ce fichier et ne télécharge rien s'il existe | [ ] |

## Test de troncature
- Date d'exécution : 20/12/2026 (le script se relance avec `python scripts/check_truncation.py`)
- Dates testées : 32 (30 tirées au hasard, plus la première et la dernière)
- Échecs : 0
- Conclusion : aucune variable n'utilise d'information future.

## Point de vigilance sur le test
Les régimes prédits sur 2021-2025 figuraient déjà dans les fichiers produits avant le gel (`regimes_*.csv`, `episodes_regimes.csv`), mais aucune performance de stratégie sur cette période n'apparaît dans l'historique Git avant le gel.
Les tests de robustesse sur 2021-2025 ont été calculés **après** le résultat principal. Choisir une variante parce qu'elle y fonctionne serait une fuite.

## Relecture
- Relecteur :
- Date :
- Remarques :
