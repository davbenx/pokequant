"""
poke_quant/data/point_in_time.py — Universo sealed ricostruito "point-in-time".

liquid_sealed_ids() decide l'universo UNA volta, con informazioni del futuro:
  - il flag data_quality="thin_unreliable" e' calcolato sull'intera serie fino
    a oggi (salti, range max/min), quindi esclude box in base a come sono
    andati DOPO;
  - un box vintage entra se il prezzo di OGGI e' <= 21,6x MSRP.
Qui l'idoneita' di un box alla data t usa solo i prezzi fino a t. I box gia'
in portafoglio restano sempre visibili alla strategia (per uscite e NAV).

Limite non correggibile con questi dati: items_metadata.json contiene solo i
box che esistono ancora su PriceCharting oggi (survivorship).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Set

import pandas as pd

from poke_quant.data.liquidity_filter import (
    DEFAULT_EXCLUDED_FRANCHISES,
    DEFAULT_EXCLUDED_LANGUAGES,
    MAX_PRICE_TO_MSRP_RATIO,
    compute_reliability_flags,
)


def sealed_candidate_pool(metadata: Dict[str, Dict[str, Any]], prices_df: pd.DataFrame) -> List[str]:
    """Tutti i box sealed nelle franchise/lingue ammesse, SENZA filtri che usano il futuro."""
    return [
        k for k, v in metadata.items()
        if v.get("type") == "sealed" and v.get("franchise") not in DEFAULT_EXCLUDED_FRANCHISES
        and v.get("language") not in DEFAULT_EXCLUDED_LANGUAGES
        and v.get("release_date") and k in prices_df.columns
    ]


def pit_sealed_eligible(metadata: Dict[str, Dict[str, Any]], prices_df: pd.DataFrame, date,
                        pool: Iterable[str], modern_era_cutoff: str = "2019-01-01",
                        max_price_msrp_ratio: float = MAX_PRICE_TO_MSRP_RATIO) -> Set[str]:
    """Box idonei alla data `date` usando solo prezzi <= date."""
    t = pd.to_datetime(date)
    hist = prices_df.loc[prices_df.index <= t, list(pool)]
    if hist.empty:
        return set()
    flags = compute_reliability_flags(hist)
    last = hist.ffill().iloc[-1]
    out = set()
    for k in pool:
        meta = metadata[k]
        if meta["release_date"] > t.strftime("%Y-%m-%d"):
            continue
        if not flags.get(k, (False, ""))[0]:
            continue
        if meta["release_date"] >= modern_era_cutoff:
            out.add(k)
            continue
        msrp = meta.get("msrp")
        px = last.get(k)
        if msrp and pd.notna(px) and px > 0 and float(px) / float(msrp) <= max_price_msrp_ratio:
            out.add(k)
    return out


class PointInTimeUniverse:
    """Avvolge una strategia: a ogni data le mostra solo i box idonei point-in-time
    (piu' quelli gia' in portafoglio). Stessa interfaccia della strategia avvolta."""

    def __init__(self, inner, metadata: Dict[str, Dict[str, Any]], prices_df: pd.DataFrame,
                 pool: Iterable[str], **eligibility_kwargs):
        self.inner = inner
        self.metadata = metadata
        self.prices_df = prices_df
        self.pool = list(pool)
        self.kw = eligibility_kwargs
        self._cache: Dict[str, Set[str]] = {}
        self.eligible_count: Dict[str, int] = {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self):
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def generate_signals(self, current_date, portfolio, market_snapshot):
        key = str(pd.to_datetime(current_date).date())
        if key not in self._cache:
            self._cache[key] = pit_sealed_eligible(self.metadata, self.prices_df, current_date, self.pool, **self.kw)
            self.eligible_count[key] = len(self._cache[key])
        keep = self._cache[key] | set(portfolio.positions)
        snap = {k: v for k, v in market_snapshot.items() if k in keep}
        return self.inner.generate_signals(current_date, portfolio, snap)
