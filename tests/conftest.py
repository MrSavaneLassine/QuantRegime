import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEXT_SUFFIXES = {".py", ".md", ".csv", ".txt", ".yaml", ".yml", ".json", ".ipynb", ".tex", ".toml"}
SKIP_DIRS = {".git", ".venv", "venv", "ml_venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
             "outputs_backup", "logs_backup", "node_modules"}


def _conflict_files():
    """Fichiers texte contenant des marqueurs de conflit Git (<<<<<<< ou >>>>>>> en début de ligne)."""
    found = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES or SKIP_DIRS & set(p.relative_to(ROOT).parts):
            continue
        try:
            with p.open(encoding="utf-8", errors="ignore") as f:
                if any(line.startswith(("<<<<<<< ", ">>>>>>> ")) for line in f):
                    found.append(p.relative_to(ROOT).as_posix())
        except OSError:
            continue
    return found


def pytest_sessionstart(session):
    """Arrête les tests avec un message clair si un `git pull` / `git merge` a laissé des conflits non résolus."""
    bad = _conflict_files()
    if bad:
        shown = "\n  - ".join(bad[:15]) + (f"\n  ... et {len(bad) - 15} autres" if len(bad) > 15 else "")
        pytest.exit(
            "Marqueurs de conflit Git (<<<<<<< / >>>>>>>) trouvés dans :\n  - " + shown +
            "\n\nUn merge a été commité sans résoudre les conflits. Pour les fichiers générés "
            "(data/outputs, report/logs, notebooks), ne pas les fusionner à la main : prendre une version "
            "(git checkout --theirs <fichier>) puis relancer  python scripts/run_all.py --final --notebooks .",
            returncode=2)
