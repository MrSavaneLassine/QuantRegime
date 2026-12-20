"""Lecture et validation du fichier config.yaml (à la racine du dépôt)."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

# src/config.py -> src/ -> racine du dépôt
ROOT = Path(__file__).resolve().parent.parent

FEATURE_NAMES = ["ret_63d", "vol_21d", "drawdown"]
REBALANCE_OPTIONS = ["daily", "weekly", "monthly", "quarterly"]
# sections qui déterminent le résultat du test final : elles ne doivent plus changer après le gel
FROZEN_SECTIONS = ["seed", "data", "features", "split", "models", "backtest",
                   "allocation_rule", "baseline_weights"]


def load_config(path=None, validate=True):
    """Lit config.yaml, vérifie sa cohérence, et retourne un dict.

    Le chemin est calculé à partir de l'emplacement du fichier, donc cela
    fonctionne quel que soit le dossier depuis lequel on lance le script.
    """
    config_path = Path(path) if path else ROOT / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if validate:
        validate_config(cfg)
    return cfg


def get_path(cfg, key):
    """Retourne un dossier du config (raw_dir, processed_dir, outputs_dir) en chemin absolu."""
    return ROOT / cfg["data"][key]


def protocol_hash(cfg):
    """Empreinte SHA-256 des paramètres gelés : change dès qu'un seul d'entre eux est modifié."""
    frozen = {k: cfg[k] for k in FROZEN_SECTIONS}
    text = json.dumps(frozen, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_weights(name, weights, tickers, errors):
    unknown = set(weights) - set(tickers)
    if unknown:
        errors.append(f"{name} : tickers inconnus {sorted(unknown)}")
    if any(v < 0 for v in weights.values()):
        errors.append(f"{name} : poids négatif (vente à découvert interdite)")
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        errors.append(f"{name} : somme des poids = {total:.6f} (attendu 1)")


def validate_config(cfg):
    """Lève une ValueError listant toutes les incohérences du config (aucune sinon)."""
    errors = []
    d, m, b = cfg["data"], cfg["models"], cfg["backtest"]
    tickers = list(d["tickers"])

    # --- données
    risky = d["tickers_risky"]
    for t in (risky if isinstance(risky, (list, tuple)) else [risky]):
        if t not in tickers:
            errors.append(f"data.tickers_risky : '{t}' absent de data.tickers")

    # --- découpage
    if not pd.Timestamp(cfg["split"]["train_end"]) < pd.Timestamp(cfg["split"]["val_end"]):
        errors.append("split : train_end doit être strictement avant val_end")

    # --- modèles
    ks = m["k_candidates"]
    if m.get("k_final") is not None and m["k_final"] not in ks:
        errors.append(f"models.k_final = {m['k_final']} n'est pas dans k_candidates {ks}")
    if not 0 < m["min_cluster_share"] < 1:
        errors.append("models.min_cluster_share doit être entre 0 et 1")
    bad = [c for c in m["feature_cols"] if c not in FEATURE_NAMES]
    if bad:
        errors.append(f"models.feature_cols : colonnes inconnues {bad} (attendu parmi {FEATURE_NAMES})")
    if m["vol_col"] not in m["feature_cols"]:
        errors.append("models.vol_col doit faire partie de models.feature_cols")

    # --- backtest
    if b["lag"] < 1:
        errors.append("backtest.lag < 1 : le signal de t serait appliqué à t (fuite de données)")
    if b["rebalance"] not in REBALANCE_OPTIONS:
        errors.append(f"backtest.rebalance doit être parmi {REBALANCE_OPTIONS}")
    for key in ("cost_bps", "risk_free"):
        if b[key] < 0:
            errors.append(f"backtest.{key} ne peut pas être négatif")

    # --- baselines
    for name, w in cfg["baseline_weights"].items():
        _check_weights(f"baseline_weights.{name}", w, tickers, errors)

    # --- règles d'allocation : une règle complète par k candidat
    rules = cfg["allocation_rule"]
    for k in ks:
        if k not in rules:
            errors.append(f"allocation_rule : aucune règle pour k={k}")
            continue
        if sorted(rules[k]) != list(range(k)):
            errors.append(f"allocation_rule[{k}] : régimes attendus {list(range(k))}, trouvés {sorted(rules[k])}")
        for regime, w in rules[k].items():
            _check_weights(f"allocation_rule[{k}][{regime}]", w, tickers, errors)

    if errors:
        raise ValueError("config.yaml incohérent :\n - " + "\n - ".join(errors))
    return True
