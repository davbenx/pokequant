"""
poke_quant/data/fx_rates.py — Tassi di cambio EUR/USD storici REALI (Twelve Data),
in sostituzione della costante fissa DEFAULT_EUR_USD=1.08 usata finora per convertire
OGNI prezzo USD->EUR su tutto il periodo 2021-2026.

Il tasso reale è oscillato da 1.22 (2021) a 0.97 (fine 2022) a 1.19 (2026): usare una
costante fissa introduce un errore di conversione sistematico fino al 12% in singoli
mesi, in entrambe le direzioni, su OGNI serie storica costruita da price_fetcher.py.

data_cache/eur_usd_fx.csv contiene la serie mensile scaricata da Twelve Data
(EUR/USD, close mensile) da gennaio 2021 al mese più recente disponibile.
"""

from __future__ import annotations
import io
import time
from typing import Optional
import pandas as pd
import requests

from poke_quant.data.storage import ensure_cache_dir
from poke_quant.config import DEFAULT_EUR_USD

FX_FILENAME = "eur_usd_fx.csv"


def load_eur_usd_series() -> Optional[pd.Series]:
    path = ensure_cache_dir() / FX_FILENAME
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return df["eur_usd"]


ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
MAX_FX_AGE_DAYS = 45


def update_eur_usd_from_ecb(timeout: float = 30) -> pd.Series:
    """Aggiorna eur_usd_fx.csv con i cambi ufficiali BCE (ultimo valore di ogni mese).

    Audit 2026-12-22: il file era un download manuale fermo ad agosto 2026 e
    rate_for_month() riusava in silenzio l'ultimo valore. Con EUR/USD sceso da
    1,16 a 1,09 i prezzi in EUR di dicembre erano sottostimati del 6% e alcuni
    segnali invertiti (Destined Rivals: SELL invece di BUY). I mesi gia' in
    cache e conclusi non vengono riscritti."""
    old = load_eur_usd_series()
    start = (old.index[-1] if old is not None and not old.empty else pd.Timestamp("2021-01-01")).strftime("%Y-%m-%d")
    for attempt in range(4):  # la BCE risponde ogni tanto 504
        try:
            resp = requests.get(ECB_URL, params={"startPeriod": start, "format": "csvdata"}, timeout=timeout)
            resp.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)
    daily = pd.read_csv(io.StringIO(resp.text), parse_dates=["TIME_PERIOD"]).dropna(subset=["OBS_VALUE"])
    monthly = daily.sort_values("TIME_PERIOD").groupby(daily["TIME_PERIOD"].dt.to_period("M"))["OBS_VALUE"].last()
    monthly.index = monthly.index.to_timestamp()
    merged = monthly if old is None else pd.concat([old.iloc[:-1], monthly])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.rename("eur_usd").rename_axis("date").round(5).to_csv(ensure_cache_dir() / FX_FILENAME)
    return merged


def assert_fx_fresh(series: pd.Series, today: Optional[pd.Timestamp] = None) -> None:
    """Meglio nessun segnale che un segnale calcolato con un cambio vecchio."""
    today = today or pd.Timestamp.today()
    if (today - series.index[-1]).days > MAX_FX_AGE_DAYS:
        raise RuntimeError(f"Cambio EUR/USD fermo a {series.index[-1]:%Y-%m}: aggiornare {FX_FILENAME}")


def rate_for_month(eur_usd_series: pd.Series, date: pd.Timestamp, default: float) -> float:
    """Tasso del mese richiesto; se il mese è fuori dalla serie (troppo vecchio o
    troppo recente), usa il tasso più vicino disponibile invece di un default
    arbitrario — solo se la serie è completamente assente si usa `default`."""
    if eur_usd_series is None or eur_usd_series.empty:
        return default
    month_start = pd.Timestamp(date.year, date.month, 1)
    if month_start in eur_usd_series.index:
        return float(eur_usd_series.loc[month_start])
    # Fuori range: usa il valore più vicino (nearest), non un default fisso.
    idx_pos = eur_usd_series.index.searchsorted(month_start)
    idx_pos = min(max(idx_pos, 0), len(eur_usd_series) - 1)
    return float(eur_usd_series.iloc[idx_pos])


def get_current_eur_usd_rate(default: float = DEFAULT_EUR_USD) -> float:
    """Restituisce il tasso di cambio EUR/USD più recente disponibile nella cache reale,
    oppure il default se non disponibile."""
    s = load_eur_usd_series()
    if s is not None and not s.empty:
        return float(s.iloc[-1])
    return default

