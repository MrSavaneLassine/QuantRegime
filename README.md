# Partie « Modèles ML et interprétabilité » (Lassine)

Pipeline complet K-Means + GMM, interprétation des régimes, analyse des erreurs, page du dashboard et tests.
Testé sur données synthétiques : 9 tests passent, le pipeline, le notebook et la page Streamlit s'exécutent sans erreur.
**Il n'a pas été testé sur les vraies données** (indisponibles ici) : le premier vrai run se fait avec `features.parquet` de Datouni.

## 1. Où copier les fichiers (la structure reproduit celle du dépôt)

| Dans ce dossier | À copier dans le dépôt | Remarque |
|---|---|---|
| `src/models.py`, `src/regime_analysis.py`, `src/viz_regimes.py` | `src/` | Tes trois modules |
| `scripts/run_models.py` | `scripts/` | Point d'entrée |
| `scripts/make_fake_features.py` | `scripts/` | Données **synthétiques** pour tester, jamais pour le rapport |
| `notebooks/02_clustering.ipynb` | `notebooks/` | Illustration, sans résultats enregistrés |
| `app/pages/2_Regimes.py` | `app/pages/` | Ta page du dashboard |
| `tests/` | `tests/` | `python -m pytest tests -q` |
| `config.example.yaml` | (ne pas copier) | Seulement la section `models:` est à reporter dans le `config.yaml` de Datouni |
| `requirements_modeles.txt` | (fusionner) | Dépendances à ajouter à `requirements.txt` |
| `src/__init__.py` | `src/` | Fichier vide, ne pas écraser s'il existe déjà |

## 2. Ordre d'exécution

```bash
pip install -r requirements.txt
python -m pytest tests -q                                  # 9 tests doivent passer

# A. Test à blanc, sans attendre Datouni
python scripts/make_fake_features.py --out data/fake
python scripts/run_models.py --config config.example.yaml \
    --features data/fake/features.parquet --prices data/fake/prices.parquet --out data/fake_out

# B. Vrai run (quand features.parquet est livré)
python scripts/run_models.py                               # lit config.yaml, data/processed/, écrit data/outputs/
python -m streamlit run app/app.py                                  # ou ouvrir directement la page 2_Regimes
```

Ne commite pas `data/fake/` ni `data/fake_out/`.

## 3. Ce que tu livres à Koudouss (fichiers d'échange)

| Fichier (dans `data/outputs/`) | Colonnes |
|---|---|
| `regimes_kmeans.csv` | `date, regime, split` |
| `regimes_gmm.csv` | `date, regime, split, p_0, p_1, ...` |
| `cluster_profiles.csv` | une ligne par `model` (kmeans/gmm) et par `regime` : `label, n_days, share`, moyenne / médiane / écart-type de chaque variable, `drawdown_worst`, `ann_return`, `ann_vol` |

À signaler à Koudouss, car ce sont des **ajouts par rapport au contrat prévu** :
- la colonne `split` (train / val / test) est ajoutée dans les fichiers de régimes ;
- `cluster_profiles.csv` contient les deux modèles, séparés par la colonne `model` ;
- les régimes sont numérotés par **volatilité croissante** (0 = calme). `label` donne un nom (calme, intermédiaire, stress pour k = 3) **fondé uniquement sur la volatilité** : vérifie sur les vrais profils que le nom colle (rendement, drawdown) avant de le garder dans le rapport.

Les profils sont calculés sur la **période de développement** (train + validation), jamais sur le test.

## 4. Clés du config.yaml (section `models`)

Toutes optionnelles sauf `k_candidates` (valeurs par défaut entre parenthèses) : `k_candidates` ([2,3,4]), `k_final` (null : choix automatique ; un entier force k pour les deux modèles), `k_final_kmeans`, `k_final_gmm`, `gmm_covariance_types` ([full, diag]), `gmm_covariance_final`, `feature_cols` (ret_63d, vol_21d, drawdown), `vol_col` (vol_21d), `min_cluster_share` (0,05), `n_init_kmeans` (20), `n_permutations` (20). Les clés `seed` et `split.train_end` / `split.val_end` sont lues à la racine du config.

## 5. Choix de k : règle et point d'attention

- K-Means : parmi les k dont le plus petit cluster pèse au moins 5 % de la validation, meilleure silhouette de validation.
- GMM : parmi les modèles dont chaque composante pèse au moins 3 % de la validation, BIC (train) le plus bas.
- Sur les données synthétiques, la règle choisit k = 2 alors que l'allocation de Koudouss prévoit 3 régimes. Si cela arrive aussi sur les vraies données, tu as deux options honnêtes : (a) garder k = 2 et Koudouss adapte sa règle ; (b) forcer `k_final: 3` et **justifier dans le rapport** (régime intermédiaire utile à l'allocation) en montrant la silhouette de k = 2 et de k = 3. À décider avec Koudouss avant jeudi 12h.

## 6. Limites à écrire dans le rapport

- Les modèles sont ajustés **une seule fois sur le train** et jamais réajustés sur le test : si le marché change de structure après 2019, les régimes du test peuvent être mal décrits. Un réajustement walk-forward serait une extension.
- Les régimes sur le train sont « en échantillon » ; seule la validation et le test sont hors échantillon.
- K-Means et GMM peuvent différer fortement (le tableau `agreement_matrix.csv` et l'indice de Rand le mesurent) : ne pas présenter l'un comme « la vérité ».
- Le décalage t+1 n'est pas appliqué ici : le régime à la date t utilise les variables à t. C'est le backtest de Koudouss qui décale le signal.

## 7. Où trouver quoi pour le rapport

| Section du rapport | Source |
|---|---|
| Théorie (K-Means, GMM, standardisation, silhouette, BIC) | à rédiger ; `src/models.py` documente les choix |
| Choix de k, stabilité | `model_selection_kmeans.csv`, `model_selection_gmm.csv` |
| Interprétation des régimes | `cluster_profiles.csv`, graphiques du notebook |
| Analyse des erreurs | `transition_stats.csv`, `errors_summary.csv`, `episodes_regimes.csv` |
| K-Means vs GMM | `agreement_matrix.csv`, `errors_summary.csv` |
| Importance par permutation (optionnelle) | `permutation_importance.csv` |

## 8. Bonus CAC 40

Quand Datouni fournit `features_cac.parquet` (mêmes colonnes) :

```bash
python scripts/run_models.py --apply data/processed/features_cac.parquet --suffix cac
```

Cela applique les modèles **figés** (scaler et modèle du train SPY) et écrit `regimes_kmeans_cac.csv` / `regimes_gmm_cac.csv`. Aucun réajustement.
