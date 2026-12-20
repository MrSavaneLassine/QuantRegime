"""Téléchargement, contrôle qualité et nettoyage des prix ETF."""
import pandas as pd
import yfinance as yf

from src.config import get_path


def download_raw(cfg):
    """Télécharge les prix ajustés via yfinance et les sauvegarde tels quels dans data/raw/."""
    d = cfg["data"]
    raw_dir = get_path(cfg, "raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)

    data = yf.download( 
        d["tickers"],
        start=d["start"],
        end=d["end"],              # date de fin exclue
        auto_adjust=d["auto_adjust"],
    )

    # On n'écrit JAMAIS un fichier vide ou incomplet : sinon les relances
    # croiraient que les données existent déjà et ne retélécharge­raient rien.
    if data.empty:
        raise RuntimeError(
            "Téléchargement échoué (aucune donnée reçue). Vérifie la connexion "
            "(VPN, pare-feu, réseau) puis relance."
        )
    close = data["Close"]
    missing = [t for t in d["tickers"] if t not in close.columns or close[t].dropna().empty]
    if missing:
        raise RuntimeError(f"Téléchargement incomplet, tickers sans données : {missing}")

    path = raw_dir / d["raw_file"]
    data.to_csv(path)
    print(f"Données brutes sauvegardées : {path}")
    return data


def load_raw(cfg):
    """Relit le CSV brut (colonnes à deux niveaux : type de prix, ticker)."""
    path = get_path(cfg, "raw_dir") / cfg["data"]["raw_file"]
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    # yfinance ajoute parfois des lignes d'en-tête parasites ("Ticker", "Date")
    df = df[~df.index.isin(["Ticker", "Date", "Price"])]
    df.index = pd.to_datetime(df.index)
    return df.astype(float)


def quality_report(close, jump_threshold=0.15):
    """Tableau de contrôle qualité sur les prix de clôture ajustés (une ligne par ETF)."""
    rets = close.pct_change()
    report = pd.DataFrame({
        "debut": close.apply(lambda s: s.first_valid_index()),
        "fin": close.apply(lambda s: s.last_valid_index()),
        "n_lignes": close.notna().sum(),
        "n_nan": close.isna().sum(),
        "prix_min": close.min(),
        "sauts_>15%": (rets.abs() > jump_threshold).sum(),
        "rendement_abs_max": rets.abs().max(),
    })
    report.loc["(global)", "n_lignes"] = len(close)
    report.loc["(global)", "n_nan"] = int(close.isna().any(axis=1).sum())
    report.loc["(global)", "doublons_dates"] = int(close.index.duplicated().sum())
    return report


def clean_prices(raw, tickers):
    """Retourne les prix de clôture ajustés propres : index 'date', colonnes = tickers.

    Règles : tri chronologique, suppression des dates en double, conservation
    des seules dates communes aux trois ETF (aucun remplissage inventé).
    """
    close = raw["Close"][tickers].copy()
    close = close.sort_index()
    close = close[~close.index.duplicated(keep="first")]
    close = close.dropna(how="any")
    if close.empty:
        raise ValueError(
            "Aucune date commune aux trois ETF : le fichier brut est vide ou corrompu. "
            "Supprime data/raw/donnees_etf.csv et relance le téléchargement."
        )
    if (close <= 0).any().any():
        raise ValueError("Prix négatif ou nul détecté")
    close.index.name = "date"
    return close


def save_prices(cfg, prices):
    """Écrit data/processed/prices.parquet."""
    out_dir = get_path(cfg, "processed_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "prices.parquet"
    prices.to_parquet(path)
    print(f"Prix nettoyés sauvegardés : {path}")