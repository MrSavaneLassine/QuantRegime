"""Lecture du fichier config.yaml (à la racine du dépôt)."""
from pathlib import Path

import yaml

# src/config.py -> src/ -> racine du dépôt
ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    """Lit config.yaml et retourne un dict.

    Le chemin est calculé à partir de l'emplacement du fichier, donc cela
    fonctionne quel que soit le dossier depuis lequel on lance le script.
    """
    config_path = Path(path) if path else ROOT / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(cfg, key):
    """Retourne un dossier du config (raw_dir, processed_dir, outputs_dir) en chemin absolu."""
    return ROOT / cfg["data"][key]