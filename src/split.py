"""Découpage chronologique train / validation / test (jamais de mélange aléatoire)."""
import pandas as pd


def split_masks(index, cfg):
    """Retourne trois masques booléens (train, val, test) pour un index de dates."""
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    if not train_end < val_end:
        raise ValueError("train_end doit être strictement avant val_end")

    train = index <= train_end
    val = (index > train_end) & (index <= val_end)
    test = index > val_end
    return train, val, test


def split_data(df, cfg):
    """Découpe un DataFrame indexé par date en (train, val, test)."""
    if not df.index.is_monotonic_increasing:
        raise ValueError("L'index doit être trié chronologiquement")
    train, val, test = split_masks(df.index, cfg)
    parts = df[train], df[val], df[test]
    for name, part in zip(("train", "val", "test"), parts):
        if part.empty:
            raise ValueError(f"Ensemble '{name}' vide : vérifie les dates de split")
    # garde-fou : aucun recouvrement, tout est couvert
    assert train.sum() + val.sum() + test.sum() == len(df)
    assert parts[0].index.max() < parts[1].index.min() < parts[1].index.max() < parts[2].index.min()
    return parts


def describe_split(df, cfg):
    """Petit tableau récapitulatif (à recopier dans le rapport)."""
    tr, va, te = split_data(df, cfg)
    rows = []
    for name, part in (("train", tr), ("validation", va), ("test", te)):
        rows.append({
            "ensemble": name,
            "debut": part.index.min().date(),
            "fin": part.index.max().date(),
            "n_jours": len(part),
        })
    return pd.DataFrame(rows)
