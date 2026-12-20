"""Point d'entrée : télécharge (si besoin), nettoie, calcule les variables.

Lancer depuis la racine du dépôt :  python scripts/run_data.py
Produit : data/processed/prices.parquet et data/processed/features.parquet
"""
import sys
from pathlib import Path

# permet "from src... import ..." quand on lance le script depuis scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, get_path
from src.data_loader import (
    download_raw, load_raw, quality_report, clean_prices, save_prices,
)
from src.features import build_features
from src.split import describe_split


def main():
    cfg = load_config()
    tickers = cfg["data"]["tickers"]

    raw_path = get_path(cfg, "raw_dir") / cfg["data"]["raw_file"]
    if not raw_path.exists():
        download_raw(cfg)

    raw = load_raw(cfg)

    print("\n=== Contrôle qualité (données brutes) ===")
    print(quality_report(raw["Close"][tickers]).to_string())

    prices = clean_prices(raw, tickers)
    print(f"\nPrix nettoyés : {prices.shape[0]} dates, "
          f"du {prices.index[0].date()} au {prices.index[-1].date()}")
    save_prices(cfg, prices)

    feats = build_features(prices, cfg)
    out = get_path(cfg, "processed_dir") / "features.parquet"
    feats.to_parquet(out)
    print(f"\nVariables : {feats.shape[0]} dates, "
          f"du {feats.index[0].date()} au {feats.index[-1].date()} -> {out}")

    print("\n=== Découpage chronologique ===")
    print(describe_split(feats, cfg).to_string(index=False))


if __name__ == "__main__":
    main()
