"""Figures et tableaux LaTeX du rapport, à partir des fichiers de data/outputs/ uniquement.

    python scripts/make_figures.py        (après run_backtest.py --final et run_robustness.py --final)

Les figures 01 à 06 (exploration) sont produites par notebooks/01_exploration.ipynb.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, get_path, load_config
from src.strategies import COLORS, DASHED, NAMES

CFG = load_config()
OUT, PROC = get_path(CFG, "outputs_dir"), get_path(CFG, "processed_dir")
FIG, TAB = ROOT / "report" / "figures", ROOT / "report" / "tables"
TRAIN_END, VAL_END = (pd.Timestamp(CFG["split"][k]) for k in ("train_end", "val_end"))
CALM, STRESS, INK, MUTED = "#2E86AB", "#C0392B", "#1A1A1A", "#666666"
MODEL_NAMES = {"kmeans": "K-Means", "gmm": "GMM"}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.edgecolor": "#AAAAAA", "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.color": MUTED, "ytick.color": MUTED})


def read(name, **kw):
    return pd.read_csv(OUT / name, **kw)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png")


def fr(x, d=2, sign=False):
    return f"{x:{'+' if sign else ''}.{d}f}".replace(".", ",").replace("-", "\u2212")


def line(ax, s, key, **kw):
    dashed = key in DASHED
    ax.plot(s.index, s, color=COLORS[key], lw=1.2 if dashed else 1.7, ls="--" if dashed else "-",
            label=NAMES[key], **kw)


# --------------------------------------------------------------------------- figures
def fig_regimes(prices, reg):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    for ax, m in zip(axes, MODEL_NAMES):
        r = reg[m]["regime"]
        p = prices["SPY"].reindex(r.index)
        ax.plot(p.index, p, color=INK, lw=0.9)
        ax.set_yscale("log")
        ax.set_yticks([60, 100, 200, 400, 600], ["60", "100", "200", "400", "600"])
        ax.minorticks_off()
        ax.fill_between(p.index, 0, 1, where=(r == 1).to_numpy(), transform=ax.get_xaxis_transform(),
                        color=STRESS, alpha=0.3, lw=0, label="régime agité")
        for d, t in ((TRAIN_END, "validation"), (VAL_END, "test final")):
            ax.axvline(d, color=MUTED, ls=":", lw=1)
            ax.text(d, 1.0, f" {t}", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=MUTED)
        dev, test = ((r[sel] == 1).mean() * 100 for sel in (r.index <= VAL_END, r.index > VAL_END))
        ax.set_title(f"{MODEL_NAMES[m]}, jours agités : {fr(dev, 1)} % en développement, {fr(test, 1)} % sur le test")
        ax.set_ylabel("SPY ajusté ($, log)")
        ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "07_regimes")


def fig_scatter(feats, reg):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, sharey=True)
    for ax, m in zip(axes, MODEL_NAMES):
        r = reg[m]["regime"].loc[:VAL_END]
        f = feats.loc[r.index]
        for v, c, n in ((0, CALM, "calme"), (1, STRESS, "agité")):
            d = f[r == v]
            ax.scatter(d["vol_21d"] * 100, d["drawdown"] * 100, s=5, color=c, alpha=0.45, lw=0, label=n)
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlabel("Volatilité 21 jours annualisée (%)")
    axes[0].set_ylabel("Drawdown 252 jours (%)")
    axes[1].legend(markerscale=3)
    fig.tight_layout()
    save(fig, "08_nuage_regimes")


def fig_selection():
    km, gm, wf = read("model_selection_kmeans.csv"), read("model_selection_gmm.csv"), read("walkforward_summary.csv")
    gm, wfg = gm[gm["covariance_type"] == "full"], wf[(wf["model"] == "gmm") & (wf["covariance_type"] == "full")]
    wfk = wf[wf["model"] == "kmeans"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    series = [("kmeans", "K-Means", "strat_kmeans"), ("gmm", "GMM", "strat_gmm")]
    for (m, n, c), t, w in zip(series, (km, gm), (wfk, wfg)):
        axes[0].plot(t["k"], t["silhouette_val"], "o-", color=COLORS[c], label=n)
        axes[1].plot(w["k"], w["silhouette_mean"], "o-", color=COLORS[c], label=n)
    axes[2].plot(gm["k"], gm["bic_train"] / 1000, "o-", color=COLORS["strat_gmm"], label="GMM")
    for ax, t in zip(axes, ("Silhouette, validation", "Silhouette, 9 plis walk-forward", "BIC du GMM, train (milliers)")):
        ax.set_title(t, fontsize=9)
        ax.set_xticks([2, 3, 4])
        ax.set_xlabel("Nombre de régimes k")
    axes[0].set_ylim(0, 0.8), axes[1].set_ylim(0, 0.8)
    axes[0].legend()
    axes[2].set_xlabel("Nombre de régimes k (plus bas = mieux)")
    fig.tight_layout()
    save(fig, "09_choix_k")


def fig_permutation():
    t = read("permutation_importance.csv")
    order = ["drawdown", "vol_21d", "ret_63d"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.3), sharey=True)
    for ax, m in zip(axes, MODEL_NAMES):
        d = t[t["model"] == m].set_index("feature").loc[order[::-1]]
        v = d["share_changed_mean"] * 100
        ax.barh(v.index, v, color=COLORS[f"strat_{m}"], height=0.55)
        for i, x in enumerate(v):
            ax.text(x, i, f" {fr(x, 1)} %", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, v.max() * 1.2)
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlabel("Jours qui changent de régime (%)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "10_permutation")


def fig_equity(bt):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    last = bt.index[bt.index <= VAL_END][-1]
    for ax, d, t in ((axes[0], bt.loc[:last], "Développement (2006-2020)"),
                     (axes[1], bt.loc[last:] / bt.loc[last], "Test final (2021-2025), base 1 au départ")):
        for k in ("spy_only", "baseline", "expo_gmm", "strat_gmm", "expo_kmeans", "strat_kmeans"):
            line(ax, d[k], k)
        ax.set_title(t)
    axes[0].set_ylabel("Valeur du portefeuille")
    axes[1].xaxis.set_major_locator(matplotlib.dates.YearLocator())
    axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    h, n = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], n[::-1], ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "11_valeur")


def fig_drawdown(bt):
    fig, axes = plt.subplots(2, 2, figsize=(9, 4.6), sharey="row", sharex="col", gridspec_kw={"width_ratios": [1.5, 1]})
    last = bt.index[bt.index <= VAL_END][-1]
    for i, m in enumerate(MODEL_NAMES):
        for j, (d, t) in enumerate(((bt.loc[:last], "développement"), (bt.loc[last:], "test final"))):
            ax = axes[i, j]
            for k in (f"expo_{m}", f"strat_{m}"):
                line(ax, (d[k] / d[k].cummax() - 1) * 100, k)
            ax.set_title(f"{MODEL_NAMES[m]}, {t}")
        axes[i, 0].set_ylabel("Drawdown (%)")
        axes[i, 0].legend(loc="lower right")
    axes[1, 1].xaxis.set_major_locator(matplotlib.dates.YearLocator())
    axes[1, 1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    fig.tight_layout()
    save(fig, "12_drawdown")


def fig_sharpe_diff():
    d = read("sharpe_diff.csv")
    d = d[d["period"].isin(["train", "val", "test"])]
    names = {"train": "Train", "val": "Validation", "test": "Test final"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
    for ax, m in zip(axes, MODEL_NAMES):
        t = d[(d["strategy"] == f"strat_{m}") & (d["reference"] == f"expo_{m}")].set_index("period").loc[["test", "val", "train"]]
        y = np.arange(3)
        ax.hlines(y, t["ci_low"], t["ci_high"], color=COLORS[f"strat_{m}"], lw=2.2)
        ax.plot(t["diff"], y, "o", color=COLORS[f"strat_{m}"], ms=8, mec="white")
        for i, x in enumerate(t["diff"]):
            ax.text(x, i + 0.17, fr(x, 2, True), ha="center", fontsize=9)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks(y, [names[p] for p in t.index])
        ax.set_ylim(-0.5, 2.6)
        ax.set_title(f"{MODEL_NAMES[m]} dynamique")
        ax.set_xlabel("Sharpe de la stratégie \u2212 Sharpe à exposition égale")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "13_ecart_sharpe")


def fig_robustness():
    g = read("robustness_gaps.csv")
    g = g[~g["reference"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 6.4), sharey=True)
    lab = g[["axis", "variant"]].drop_duplicates()
    keys = [tuple(x) for x in lab.to_numpy()][::-1]
    pos = {k: i for i, k in enumerate(keys)}
    for ax, p, t in zip(axes, ("dev", "test"), ("Développement", "Test final")):
        ax.axvline(0, color=INK, lw=0.9)
        for m in MODEL_NAMES:
            d = g[(g["period"] == p) & (g["model"] == m)]
            ax.scatter(d["sharpe_gap"], [pos[(a, v)] for a, v in zip(d["axis"], d["variant"])], s=34,
                       color=COLORS[f"strat_{m}"], marker="o" if m == "kmeans" else "D", label=MODEL_NAMES[m],
                       edgecolor="white", linewidth=0.6, zorder=3)
            ref = read("robustness_gaps.csv").query("axis == 'référence' and period == @p and model == @m")["sharpe_gap"].iloc[0]
            ax.axvline(ref, color=COLORS[f"strat_{m}"], ls=":", lw=1.2)
        ax.set_title(t)
        ax.set_xlabel("Écart de Sharpe avec l'exposition égale")
        ax.set_xlim(-0.4, 0.4)
    axes[0].set_yticks(range(len(keys)), [f"{a} : {v}" for a, v in keys], fontsize=8)
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    save(fig, "14_robustesse")


def fig_subperiods():
    s = read("subperiods.csv").pivot(index="period", columns="strategy", values=["sharpe", "max_drawdown"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    x = np.arange(len(s))
    for ax, v, scale, t in ((axes[0], "sharpe", 1, "Écart de Sharpe"),
                            (axes[1], "max_drawdown", 100, "Écart de drawdown maximal (points)")):
        for i, m in enumerate(MODEL_NAMES):
            gap = (s[v][f"strat_{m}"] - s[v][f"expo_{m}"]) * scale
            ax.bar(x + (i - 0.5) * 0.38, gap, 0.35, color=COLORS[f"strat_{m}"], label=MODEL_NAMES[m])
        ax.axhline(0, color=INK, lw=0.9)
        ax.axvspan(3.5, 5.5, color="#F0F0F0", zorder=0, lw=0)
        ax.text(4.5, 0.98, "test final", transform=ax.get_xaxis_transform(), ha="center", va="top", color=MUTED, fontsize=8)
        ax.set_xticks(x, [p.replace("-", "\n") for p in s.index], fontsize=8)
        ax.set_title(t)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", bbox_to_anchor=(0.68, 1.0))
    fig.tight_layout()
    save(fig, "15_sous_periodes")


def fig_test_exposure(prices):
    e = read("exposure_risky.csv", parse_dates=["date"], index_col="date").loc[VAL_END:]
    fig, axes = plt.subplots(3, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1, 1]})
    p = prices["SPY"].loc[e.index]
    axes[0].plot(p.index, p, color=INK, lw=1)
    axes[0].set_title("SPY ajusté ($)")
    for ax, m in zip(axes[1:], MODEL_NAMES):
        ax.fill_between(e.index, e[f"strat_{m}"] * 100, color=COLORS[f"strat_{m}"], alpha=0.35, lw=0, step="pre")
        ax.plot(e.index, e[f"expo_{m}"] * 100, color=COLORS[f"strat_{m}"], ls="--", lw=1.1)
        ax.set_ylim(0, 80)
        ax.set_title(f"Part de SPY (%), {MODEL_NAMES[m]} ; tirets : baseline à exposition égale")
    fig.tight_layout()
    save(fig, "16_exposition_test")


def fig_risk_return():
    """Ratio de Sharpe des 9 stratégies, développement et test : le classement s'inverse."""
    m = read("metrics.csv").set_index(["strategy", "period"])["sharpe"]
    keys = sorted(NAMES, key=lambda k: m[(k, "test")])
    y = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(y + 0.19, [m[(k, "dev")] for k in keys], 0.36, color="#B9C7C0", label="Développement (2006-2020)")
    ax.barh(y - 0.19, [m[(k, "test")] for k in keys], 0.36, color="#0F3D2E", label="Test final (2021-2025)")
    for i, k in enumerate(keys):
        for v, dy, c in ((m[(k, "dev")], 0.19, MUTED), (m[(k, "test")], -0.19, INK)):
            ax.text(v + 0.01, i + dy, fr(v), va="center", fontsize=8, color=c)
    ax.set_yticks(y, [NAMES[k] for k in keys])
    for t, k in zip(ax.get_yticklabels(), keys):
        if k.startswith(("strat", "expo")):
            t.set_fontweight("bold")
    ax.set_xlim(0, 0.88)
    ax.set_xlabel("Ratio de Sharpe (plus haut = mieux)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    save(fig, "18_sharpe_strategies")


def fig_key_years():
    """Rendement des stratégies sur les années qui expliquent le résultat."""
    y = read("yearly_returns.csv", index_col="year")
    years, keys = [2008, 2020, 2022, 2025], ["strat_kmeans", "expo_kmeans", "strat_gmm", "expo_gmm", "baseline", "spy_only"]
    fig, ax = plt.subplots(figsize=(9, 3.3))
    w = 0.13
    for i, k in enumerate(keys):
        v = y.loc[years, k] * 100
        ax.bar(np.arange(len(years)) + (i - 2.5) * w, v, w * 0.92, color=COLORS[k], label=NAMES[k],
               hatch="///" if k in DASHED else None, edgecolor="white" if k not in DASHED else COLORS[k],
               alpha=0.55 if k in DASHED else 1, linewidth=0.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(years)), ["2008\ncrise financière", "2020\nCovid", "2022\nhausse des taux", "2025\nchute d'avril"])
    ax.set_ylabel("Rendement de l'année (%)")
    ax.grid(axis="x", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "19_annees_cles")


# --------------------------------------------------------------------------- tableaux LaTeX
def tex(name, rows, header, align):
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    (TAB / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{align}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n" + body +
        " \\\\\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    print(f"  {name}.tex")


def num(x, d=2, sign=False, pct=False):
    x = x * 100 if pct else x
    s = f"{x:{'+' if sign else ''}.{d}f}".replace(".", "{,}")
    return f"${s}$" + ("\\,\\%" if pct else "")


def tables():
    m = read("metrics.csv")
    for period in ("dev", "test"):
        rows = []
        for k in NAMES:
            r = m[(m["strategy"] == k) & (m["period"] == period)].iloc[0]
            n = f"\\textbf{{{NAMES[k]}}}" if k.startswith("strat") else NAMES[k]
            rows.append([n, num(r["ann_return"], 1, pct=True), num(r["ann_vol"], 1, pct=True), num(r["sharpe"]),
                         num(r["max_drawdown"], 1, pct=True), num(r["turnover_annual"]), num(r["avg_risky_weight"], 0, pct=True)])
        tex(f"metriques_{period}", rows, ["Stratégie", "Rendement", "Volatilité", "Sharpe", "DD max.", "Turnover", "Part SPY"], "lrrrrrr")
    p = read("cluster_profiles.csv")
    tex("profils", [[MODEL_NAMES[r.model], r.label, f"{r.n_days}", num(r.share, 1, pct=True), num(r.ret_63d_mean, 1, pct=True),
                     num(r.vol_21d_mean, 1, pct=True), num(r.drawdown_mean, 1, pct=True), num(r.ann_return, 1, pct=True),
                     num(r.ann_vol, 1, pct=True)] for r in p.itertuples()],
        ["Modèle", "Régime", "Jours", "Part", "Rdt 63 j", "Vol. 21 j", "Drawdown", "Rdt SPY", "Vol. SPY"], "llrrrrrrr")
    km, gm = read("model_selection_kmeans.csv"), read("model_selection_gmm.csv")
    wf = read("walkforward_summary.csv").fillna({"covariance_type": ""}).set_index(["model", "covariance_type", "k"])
    rows = []
    for r in km.itertuples():
        w = wf.loc[("kmeans", "", r.k)]
        rows.append(["K-Means", str(r.k), num(r.silhouette_val), num(r.min_share_val, 1, pct=True), num(r.stability_ari), "--",
                     num(w["silhouette_mean"]), f"{int(w['folds_all_regimes'])}/{int(w['n_folds'])}"])
    for r in gm.itertuples():
        w = wf.loc[("gmm", r.covariance_type, r.k)]
        rows.append([f"GMM {r.covariance_type}", str(r.k), num(r.silhouette_val), num(r.min_share_val, 1, pct=True), num(r.stability_ari),
                     f"{r.bic_train:.0f}", num(w["silhouette_mean"]), f"{int(w['folds_all_regimes'])}/{int(w['n_folds'])}"])
    tex("choix_k", rows, ["Modèle", "$k$", "Silh. val.", "Plus petit", "ARI", "BIC", "Silh. WF", "Plis complets"], "lrrrrrrr")
    d = read("sharpe_diff.csv")
    d = d[d["period"].isin(["dev", "val", "test"])]
    pn = {"dev": "Développement", "val": "dont validation", "test": "Test final"}
    tex("ecarts_sharpe", [[pn[r.period], NAMES[r.strategy], NAMES[r.reference], num(r.diff, 2, True),
                           f"$[{num(r.ci_low, 2, True)[1:-1]}\\,;\\,{num(r.ci_high, 2, True)[1:-1]}]$"] for r in d.itertuples()],
        ["Période", "Stratégie", "Référence", "Écart", "Intervalle à 95\\,\\%"], "lllrr")
    t = read("transition_stats.csv")
    t = t[t["scope"] == "all"]
    # comparaison des deux modèles sur les mêmes critères
    m = read("metrics.csv").set_index(["strategy", "period"])
    sd = read("sharpe_diff.csv").set_index(["period", "strategy", "reference"])
    ts = read("transition_stats.csv").query("scope == 'all'").set_index(["model", "period"])
    prof = read("cluster_profiles.csv").set_index(["model", "regime"])
    ep = read("episodes_regimes.csv").query("regime == 1").set_index(["model", "episode"])["share"]
    yr = read("yearly_returns.csv", index_col="year")
    rows = [
        ("Jours agités (développement)", lambda k: num(prof.loc[(k, 1), "share"], 1, pct=True)),
        ("Volatilité moyenne du régime agité", lambda k: num(prof.loc[(k, 1), "vol_21d_mean"], 0, pct=True)),
        ("Changements de régime par an (test)", lambda k: num(ts.loc[(k, "test"), "changes_per_year"], 1)),
        ("Crise 2008 classée agitée", lambda k: num(ep.loc[(k, "Crise financière 2008")], 0, pct=True)),
        ("Covid 2020 classé agité", lambda k: num(ep.loc[(k, "Covid-19")], 0, pct=True)),
        ("Année 2022 classée agitée", lambda k: num(ep.loc[(k, "Hausse des taux 2022")], 0, pct=True)),
        ("Rendement de la stratégie en 2008", lambda k: num(yr.loc[2008, f"strat_{k}"], 1, pct=True)),
        ("Turnover annuel (test)", lambda k: num(m.loc[(f"strat_{k}", "test"), "turnover_annual"])),
        ("Drawdown max. (développement)", lambda k: num(m.loc[(f"strat_{k}", "dev"), "max_drawdown"], 1, pct=True)),
        ("Drawdown max. (test)", lambda k: num(m.loc[(f"strat_{k}", "test"), "max_drawdown"], 1, pct=True)),
        ("Sharpe (développement)", lambda k: num(m.loc[(f"strat_{k}", "dev"), "sharpe"])),
        ("Sharpe (validation)", lambda k: num(m.loc[(f"strat_{k}", "val"), "sharpe"])),
        ("Sharpe (test)", lambda k: num(m.loc[(f"strat_{k}", "test"), "sharpe"])),
        ("Écart avec l'exposition égale (test)", lambda k: num(sd.loc[("test", f"strat_{k}", f"expo_{k}"), "diff"], 2, True)),
    ]
    tex("comparaison_modeles", [[n, f("kmeans"), f("gmm")] for n, f in rows], ["Critère", "K-Means", "GMM"], "lrr")
    keys = list(NAMES)
    yy = [2008, 2020, 2022, 2025]
    tex("annees_cles", [[NAMES[k]] + [num(yr.loc[a, k], 1, pct=True) for a in yy] for k in keys],
        ["Stratégie"] + [str(a) for a in yy], "lrrrr")
    tex("transitions", [[MODEL_NAMES[r.model], {"dev": "développement", "test": "test"}[r.period], num(r.changes_per_year, 1),
                         num(r.median_length, 0), num(r.share_short_spells, 0, pct=True)] for r in t.itertuples()],
        ["Modèle", "Période", "Changements par an", "Durée médiane (jours)", "Séjours $\\leq$ 5 jours"], "llrrr")


def main():
    FIG.mkdir(parents=True, exist_ok=True), TAB.mkdir(parents=True, exist_ok=True)
    if not (OUT / "metrics.csv").exists():
        raise SystemExit("metrics.csv absent : lancer d'abord run_backtest.py --final puis run_robustness.py --final.")
    prices, feats = pd.read_parquet(PROC / "prices.parquet"), pd.read_parquet(PROC / "features.parquet")
    reg = {m: read(f"regimes_{m}.csv", parse_dates=["date"], index_col="date") for m in MODEL_NAMES}
    bt = read("backtest_results.csv", parse_dates=["date"], index_col="date")
    print("Figures et tableaux écrits dans report/ :")
    fig_regimes(prices, reg), fig_scatter(feats, reg), fig_selection(), fig_permutation(), fig_equity(bt)
    fig_drawdown(bt), fig_sharpe_diff(), fig_robustness(), fig_subperiods(), fig_test_exposure(prices)
    fig_risk_return(), fig_key_years()
    tables()


if __name__ == "__main__":
    main()
