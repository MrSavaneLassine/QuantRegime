# Checklist anti-fuite de données

Chaque point est vérifié par le relecteur (autre membre que l'auteur du code) avant le gel.
Cocher uniquement ce qui a été **constaté dans le code ou exécuté**.

| # | Règle | Où la vérifier | Preuve / résultat | OK |
|---|-------|----------------|-------------------|----|
| 1 | Découpage chronologique, jamais aléatoire | `src/split.py`, `config.yaml` (`split`) | Dates train/val/test affichées par `run_data.py` ; aucun recouvrement | [ ] |
| 2 | Découpage fait avant tout ajustement (scaler, modèle) | `src/models.py` | Le scaler est ajusté sur `train` uniquement | [ ] |
| 3 | Scaler et modèles (K-Means, GMM) ajustés sur le train, puis seulement appliqués à val/test | `src/models.py`, `scripts/run_models.py` | `fit` jamais appelé sur val/test | [ ] |
| 4 | Chaque variable à la date t n'utilise que des données jusqu'à t | `src/features.py` | `python scripts/check_truncation.py` : _N_ dates testées, 0 échec | [ ] |
| 5 | Aucun `shift` négatif, aucun `rolling(center=True)`, aucun `bfill` sur les prix ou variables | recherche dans `src/` | `grep -rn "shift(-\|center=True\|bfill" src/` ne renvoie rien | [ ] |
| 6 | Signal calculé à la clôture de t, appliqué à partir de t+1 (`lag = 1`, refusé si < 1 par `validate_config`) | `src/backtest.py`, `src/config.py` | Test sur un cas simple : le rendement du jour t n'utilise pas le régime de t | [ ] |
| 7 | Numérotation des régimes fixée sur le train (tri par volatilité), identique pour val/test | `src/models.py` | Ordre des centres/moyennes inchangé hors train | [ ] |
| 8 | Hyperparamètres (k, covariance du GMM) choisis sur train/validation uniquement ; `allocation_rule` et `baseline_weights` figés dans `config.yaml` avant le test final | `notebooks/02_*`, `config.yaml`, `docs/protocole.md` | Choix justifiés par des métriques de validation ; poids inchangés depuis le commit de gel | [ ] |
| 9 | Test final consulté une seule fois, règle figée avant | historique Git (`git log`) | Commit « gel » antérieur à toute exécution sur le test | [ ] |
| 10 | Exploration visuelle limitée au train et à la validation | `notebooks/01_exploration.ipynb` | Aucun graphique ne sert à choisir un paramètre à partir du test | [ ] |
| 11 | Mêmes coûts et mêmes périodes pour toutes les stratégies comparées | `src/backtest.py`, `config.yaml` | Une seule source de paramètres | [ ] |
| 12 | Données brutes figées et reproductibles | `data/raw/`, `README.md` | Test sur clone neuf réussi | [ ] |

## Résultat du test de troncature
_À compléter après exécution sur les vraies données._

- Date d'exécution :
- Nombre de dates testées :
- Échecs :
- Conclusion :

## Relecture
- Relecteur :
- Date :
- Remarques :