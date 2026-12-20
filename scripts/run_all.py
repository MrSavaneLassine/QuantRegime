"""Relance tout le projet dans l'ordre et enregistre la sortie du terminal de chaque étape.

    python scripts/run_all.py --final               # tout, test final compris
    python scripts/run_all.py                       # développement seulement
    python scripts/run_all.py --final --notebooks   # réexécute aussi les 4 notebooks

Chaque étape s'affiche à l'écran et s'enregistre dans report/logs/. Arrêt à la première erreur.
"""
import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "report" / "logs"


def step(name, args):
    """Lance une commande Python, affiche sa sortie et l'écrit dans report/logs/<name>.txt."""
    print(f"\n{'=' * 80}\n{name} : python {' '.join(args)}\n{'=' * 80}", flush=True)
    start = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    res = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, text=True, encoding="utf-8",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(res.stdout, flush=True)
    header = (f"Commande : python {' '.join(args)}\nDate     : {datetime.now():%Y-%m-%d %H:%M}\n"
              f"Python   : {platform.python_version()} ({platform.system()})\n"
              f"Durée    : {time.time() - start:.1f} s\nRésultat : {'OK' if res.returncode == 0 else 'ERREUR'}\n{'-' * 80}\n")
    (LOGS / f"{name}.txt").write_text(header + res.stdout.replace(str(ROOT), "."), encoding="utf-8")
    if res.returncode:
        raise SystemExit(f"Échec de l'étape {name} : voir report/logs/{name}.txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="inclut la période de test (protocole gelé)")
    ap.add_argument("--notebooks", action="store_true", help="réexécute les notebooks")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    LOGS.mkdir(parents=True, exist_ok=True)
    final = ["--final"] if a.final else []
    step("01_tests", ["-m", "pytest", "tests", "-v", "--no-header", "-p", "no:cacheprovider"])
    step("02_donnees", ["scripts/run_data.py"])
    step("03_troncature", ["scripts/check_truncation.py"])
    step("04_modeles", ["scripts/run_models.py"])
    step("05_walkforward", ["scripts/run_walkforward.py"])
    step("06_backtest", ["scripts/run_backtest.py", *final])
    step("07_robustesse", ["scripts/run_robustness.py", *final])
    if a.final:
        step("08_figures", ["scripts/make_figures.py"])
    if a.notebooks:
        step("09_notebooks", ["-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                              "--ExecutePreprocessor.timeout=600",
                              *[str(p.relative_to(ROOT)) for p in sorted((ROOT / "notebooks").glob("0*.ipynb"))]])
    print(f"\nTerminé. Sorties enregistrées dans {LOGS}")


if __name__ == "__main__":
    main()
