"""Validation walk-forward sur la période de développement (le test n'est pas lu).

    python scripts/run_walkforward.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import get_path, load_config
from src.walkforward import evaluate, summarize


def main():
    cfg = load_config()
    feats = pd.read_parquet(get_path(cfg, "processed_dir") / "features.parquet")
    table = evaluate(feats, cfg)
    summary = summarize(table)
    out = get_path(cfg, "outputs_dir")
    table.to_csv(out / "walkforward_folds.csv", index=False)
    summary.to_csv(out / "walkforward_summary.csv", index=False)
    print(f"Plis : {table['year'].min()} à {table['year'].max()}, fenêtre d'entraînement croissante")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
