"""Entraîne K-Means et GMM sur le train, prédit validation et test, écrit les
fichiers d'échange du backtest et les tables d'interprétation.

Usage (depuis la racine du dépôt) :
    python scripts/run_models.py
    python scripts/run_models.py --features data/fake/features.parquet --prices data/fake/prices.parquet --out data/fake_out
    # appliquer les modèles figés, sans réajustement, aux variables d'un autre actif
    python scripts/run_models.py --apply chemin/features_autre.parquet --suffix autre
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import models as M                       # noqa: E402
from src import regime_analysis as A              # noqa: E402
from src.config import load_config                # noqa: E402


def _log(verbose, *a):
    if verbose:
        print(*a)


def run(cfg: dict, features: pd.DataFrame, prices: pd.DataFrame | None = None,
        out_dir="data/outputs", verbose=True) -> dict:
    out = Path(out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    mc = M.model_cfg(cfg)
    seed = int(cfg.get("seed", 42))
    ks = list(mc.get("k_candidates", [2, 3, 4]))
    cov_types = list(mc.get("gmm_covariance_types", ["full", "diag"]))
    vol_col = mc.get("vol_col", M.DEFAULT_VOL_COL)
    min_share = float(mc.get("min_cluster_share", 0.05))
    n_init_km = int(mc.get("n_init_kmeans", 20))
    n_perm = int(mc.get("n_permutations", 20))

    cols = M.get_feature_cols(cfg, features)
    feats = features[cols].sort_index().dropna()
    train, val, test = M.chrono_split(feats, cfg)
    dev = pd.concat([train, val])
    _log(verbose, f"Variables : {cols}")
    _log(verbose, f"Train {len(train)} j | Validation {len(val)} j | Test {len(test)} j")
    if min(len(train), len(val)) < 100:
        raise ValueError("Train ou validation trop court : vérifier les dates de split dans config.yaml")

    daily_ret = None
    if prices is not None:
        col = cfg.get("data", {}).get("tickers_risky", "SPY")
        col = col if col in prices.columns else prices.columns[0]
        daily_ret = prices[col].pct_change()

    # ---------------- K-Means ----------------
    tab_km = M.evaluate_kmeans(train, val, ks, seed, cols, vol_col, n_init_km)
    k_km = M.choose_k_kmeans(tab_km, min_share, mc.get("k_final_kmeans") or mc.get("k_final"))
    km = M.fit_kmeans(train, k_km, seed, cols, vol_col, n_init_km)        # <- train uniquement
    _log(verbose, f"K-Means : k = {k_km}")

    # ---------------- GMM ----------------
    tab_gmm = M.evaluate_gmm(train, val, ks, cov_types, seed, cols, vol_col)
    k_gm, cov_gm = M.choose_gmm(tab_gmm, min_share, mc.get("k_final_gmm") or mc.get("k_final"),
                                mc.get("gmm_covariance_final"))
    gm = M.fit_gmm(train, k_gm, seed, cov_gm, cols, vol_col)               # <- train uniquement
    _log(verbose, f"GMM : k = {k_gm}, covariance = {cov_gm}")

    # ---------------- Fichiers d'échange ----------------
    fr_km, fr_gm = M.regimes_frame(km, feats, cfg), M.regimes_frame(gm, feats, cfg)
    fr_km.to_csv(out / "regimes_kmeans.csv")
    fr_gm.to_csv(out / "regimes_gmm.csv")
    tab_km.to_csv(out / "model_selection_kmeans.csv", index=False)
    tab_gmm.to_csv(out / "model_selection_gmm.csv", index=False)
    joblib.dump(km, out / "models" / "kmeans.joblib")
    joblib.dump(gm, out / "models" / "gmm.joblib")

    # ---------------- Interprétation : période de développement uniquement ----------------
    profiles = pd.concat([
        M.cluster_profiles(dev, fr_km.loc[dev.index, "regime"], "kmeans", cols, daily_ret),
        M.cluster_profiles(dev, fr_gm.loc[dev.index, "regime"], "gmm", cols, daily_ret)])
    profiles.to_csv(out / "cluster_profiles.csv", index=False)

    # ---------------- Erreurs et cas difficiles ----------------
    ts = []
    for name, fr in (("kmeans", fr_km), ("gmm", fr_gm)):
        for period, mask in (("dev", fr["split"] != "test"), ("test", fr["split"] == "test")):
            if mask.sum() > 2:
                t = A.transition_stats(fr.loc[mask, "regime"])
                t.insert(0, "period", period)
                t.insert(0, "model", name)
                ts.append(t)
    pd.concat(ts).to_csv(out / "transition_stats.csv", index=False)

    ag = A.agreement(fr_km.loc[dev.index, "regime"], fr_gm.loc[dev.index, "regime"])
    ag["contingency"].to_csv(out / "agreement_matrix.csv")
    amb_share, _ = A.ambiguous_days(km.margin_ratio(dev))
    low_share, _ = A.low_confidence(gm.predict_proba(dev))
    summary = pd.DataFrame([
        ("k_kmeans", k_km), ("k_gmm", k_gm), ("gmm_covariance", cov_gm),
        ("ari_kmeans_vs_gmm_dev", ag["ari"]), ("same_label_share_dev", ag["same_label_share"]),
        ("kmeans_ambiguous_share_dev", amb_share), ("gmm_low_confidence_share_dev", low_share)],
        columns=["metric", "value"])
    summary.to_csv(out / "errors_summary.csv", index=False)

    ep = pd.concat([A.episodes_table(fr_km["regime"], None).assign(model="kmeans"),
                    A.episodes_table(fr_gm["regime"], None).assign(model="gmm")])
    ep["period"] = ["test" if A.DEFAULT_EPISODES[e][0] > cfg["split"]["val_end"] else "dev" for e in ep["episode"]]
    ep.to_csv(out / "episodes_regimes.csv", index=False)

    perm = pd.concat([A.permutation_impact(km, dev, n_perm, seed).assign(model="kmeans"),
                      A.permutation_impact(gm, dev, n_perm, seed).assign(model="gmm")])
    perm.to_csv(out / "permutation_importance.csv", index=False)

    (out / "run_info.json").write_text(json.dumps({
        "seed": seed, "feature_cols": cols, "k_kmeans": k_km, "k_gmm": k_gm, "gmm_covariance": cov_gm,
        "train": [str(train.index[0].date()), str(train.index[-1].date())],
        "val": [str(val.index[0].date()), str(val.index[-1].date())],
        "test": [str(test.index[0].date()), str(test.index[-1].date())] if len(test) else None},
        indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        pd.set_option("display.width", 200, "display.max_columns", 30)
        print("\n=== Choix de k : K-Means ===\n" + tab_km.round(3).to_string(index=False))
        print("\n=== Choix de k : GMM ===\n" + tab_gmm.round(3).to_string(index=False))
        print("\n=== Profils des régimes (développement) ===")
        print(profiles[["model", "label", "n_days", "share"] + [f"{c}_mean" for c in cols]
                       + [c for c in ("ann_return", "ann_vol") if c in profiles]].round(3).to_string(index=False))
        print("\n=== Erreurs et cas difficiles ===\n" + summary.to_string(index=False))
        print("\n=== Importance par permutation ===\n" + perm.round(3).to_string(index=False))
    _log(verbose, f"\nFichiers écrits dans {out}")
    return {"kmeans": km, "gmm": gm, "tab_kmeans": tab_km, "tab_gmm": tab_gmm, "profiles": profiles,
            "regimes_kmeans": fr_km, "regimes_gmm": fr_gm, "train": train, "val": val, "test": test}


def apply_saved(models_dir, features: pd.DataFrame, cfg: dict, out_dir, suffix: str):
    """Applique les modèles FIGÉS (scaler et modèle du train) à d'autres variables."""
    models_dir, out = Path(models_dir), Path(out_dir)
    for name in ("kmeans", "gmm"):
        m = joblib.load(models_dir / f"{name}.joblib")
        X = features[m.feature_cols].dropna()
        M.regimes_frame(m, X, cfg).to_csv(out / f"regimes_{name}_{suffix}.csv")
        print(f"regimes_{name}_{suffix}.csv écrit ({len(X)} jours)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--features", default=str(ROOT / "data/processed/features.parquet"))
    ap.add_argument("--prices", default=str(ROOT / "data/processed/prices.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/outputs"))
    ap.add_argument("--apply", default=None, help="variables d'un autre actif")
    ap.add_argument("--suffix", default="autre")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.apply:
        apply_saved(Path(a.out) / "models", pd.read_parquet(a.apply), cfg, a.out, a.suffix)
        return
    features = pd.read_parquet(a.features)
    prices = pd.read_parquet(a.prices) if Path(a.prices).exists() else None
    run(cfg, features, prices, a.out)


if __name__ == "__main__":
    main()
