# src/allocation.py
import pandas as pd
## lassine me donne une etiquette du marché par jour et mon backtest a besoin de poids par actif et par jour

# Colonnes de prices.parquet : SPY, IEF, SHY
# Clusters ordonnés par volatilité croissante : 0 = calme, 2 = agité

## En fonction du regime (0: calme, 1: intermediare...) on a un dictionnaire d'actif et de poids

DEFAULT_RULE = {
    0: {"SPY": 1.0, "IEF": 0.0, "SHY": 0.0},   # calme : 100% actions
    1: {"SPY": 0.5, "IEF": 0.3, "SHY": 0.2},   # intermédiaire
    2: {"SPY": 0.0, "IEF": 0.3, "SHY": 0.7},   # stress : défensif
}

def regimes_to_weights(regimes: pd.Series, rule: dict, assets: list) -> pd.DataFrame:
    """regimes : Series indexée par date, valeurs entières(regimes).
        rule designe le dictionnaire de la regle
        assets designe la liste des colonnes voulues dans l'ordre
    Retourne un DataFrame de poids cibles (date x actifs)."""
    
    ## map applique une fonction a chaque valeur de la serie
    w = regimes.map(lambda r: rule[int(r)])
    ## on retourne un dataframe avec les poids selon les dates et selon les actifs en fonction du regime
    ## assests sert a reodonner mes colonnes
    return pd.DataFrame(list(w), index=regimes.index)[assets]

def baseline_weights(index, weights: dict, assets: list) -> pd.DataFrame:
    """Stratégie statique, qui ne tient pas en compte du regime du marche, ex. 60% SPY / 40% IEF.
        index represente les dates a couvrir
        weights les poids voulus
        assets la liste complete des colonnes
        """
    ## On recupere pour chaque actif a son poids dans weights, et on remplace par zero s'il n'ya rien
    row = [weights.get(a, 0.0) for a in assets]
    ## [row] est une liste de row, on multiplie par le nombre total de ligne pour avoir la repartition totale
    return pd.DataFrame([row] * len(index), index=index, columns=assets)