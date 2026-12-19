"""Point d'entrée : télécharge (si besoin), nettoie et écrit data/processed/.

Lancer depuis la racine du dépôt :  python scripts/run_data.py
"""
import sys
from pathlib import Path

# permet "from src... import ..." quand on lance le script depuis scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, get_path
from src.data_loader import (
    download_raw, load_raw, quality_report, clean_prices, save_prices,
)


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
    print(f"\nPrix nettoyés : {prices.shape[0]} dates, du {prices.index[0].date()} au {prices.index[-1].date()}")
    save_prices(cfg, prices)

    # À AJOUTER ensuite : build_features(prices, cfg) puis écriture de features.parquet


if __name__ == "__main__":
    main()
