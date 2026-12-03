"""
poke_quant/validation/realism.py — Metriche che separano l'edge dal resto.

Revisione 2026-12-03 (scripts/strategy_realism_review.py): con quantita'
realistiche (1-2 slab per acquisto) le strategie sulle singole investono solo
il 10-20% del NAV; Sharpe/CAGR calcolati sul NAV misuravano soprattutto la
cassa ferma, non l'edge. E i prezzi mensili PriceCharting sono smussati
(media di vendite recenti): rendimenti autocorrelati gonfiano lo Sharpe.

- deployed_capital_stats: rendimento sul capitale INVESTITO e capacita' in EUR.
- lo_adjusted_sharpe: Sharpe annualizzato con la correzione di Lo (2002) per
  l'autocorrelazione dei rendimenti mensili, invece di x sqrt(12).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def lo_adjusted_sharpe(monthly_returns: pd.Series, rf_annual: float = 0.0, periods: int = 12) -> float:
    """Sharpe annualizzato secondo Lo (2002), eq. 22:
        SR_q = SR_1 * q / sqrt(q + 2 * sum_{k=1}^{q-1} (q - k) * rho_k)
    Con rendimenti indipendenti coincide con SR_1 * sqrt(q). Con autocorrelazione
    positiva (prezzi smussati) e' piu' basso, con autocorrelazione negativa piu'
    alto. Le autocorrelazioni sono limitate a [-0.99, 0.99] per stabilita'."""
    r = pd.Series(monthly_returns).dropna() - rf_annual / periods
    if len(r) < periods + 2 or r.std(ddof=1) == 0:
        return float("nan")
    sr1 = r.mean() / r.std(ddof=1)
    rho = [float(np.clip(r.autocorr(k), -0.99, 0.99)) if np.isfinite(r.autocorr(k)) else 0.0
           for k in range(1, periods)]
    denom = periods + 2 * sum((periods - k) * rho[k - 1] for k in range(1, periods))
    if denom <= 0:
        return float("nan")
    return float(sr1 * periods / np.sqrt(denom))


def invested_returns(nav_history: pd.DataFrame) -> pd.Series:
    """Rendimenti mensili sul capitale INVESTITO (vedi deployed_capital_stats).
    Accetta la colonna "inventory_value" (Backtester) o "portfolio_value"
    (nav_history serializzato in data_cache)."""
    h = nav_history
    col = "inventory_value" if "inventory_value" in h else "portfolio_value"
    if h is None or h.empty or col not in h or "cash" not in h or len(h) < 3:
        return pd.Series(dtype=float)
    # Denominatore = inventario a inizio mese + acquisti del mese (uscita di
    # cassa). Dividere solo per l'inventario a inizio mese produceva rendimenti
    # < -100% (CAGR nan) nei mesi di acquisto partendo da cassa: i costi
    # d'acquisto colpiscono il NAV mentre l'inventario iniziale e' ~0.
    base = h[col].shift(1) + (h["cash"].shift(1) - h["cash"]).clip(lower=0.0)
    mask = base > 1.0
    return (h["nav"].diff()[mask] / base[mask]).replace([np.inf, -np.inf], np.nan).dropna()


def deployed_capital_stats(nav_history: pd.DataFrame, periods: int = 12) -> Dict[str, float]:
    """Rendimento sul capitale investito (non sul NAV) e capacita'.

    La cassa nel Portfolio non rende nulla, quindi la variazione mensile del NAV
    e' interamente P&L dell'inventario (al netto di fee/costi registrati):
        r_inv[t] = (nav[t] - nav[t-1]) / (inventory_value[t-1] + acquisti[t])
    con acquisti[t] = uscita di cassa del mese; solo mesi con capitale investito > 0.
    """
    h = nav_history
    if h is None or h.empty or "inventory_value" not in h or "cash" not in h or len(h) < 3:
        return {"avg_invested_eur": 0.0, "avg_invested_pct": 0.0, "invested_cagr": float("nan"),
                "invested_sharpe": float("nan"), "invested_sharpe_lo": float("nan"), "months_invested": 0}
    r = invested_returns(h)
    cagr = float(np.prod(1 + r) ** (periods / len(r)) - 1) if len(r) else float("nan")
    shp = float(r.mean() / r.std(ddof=1) * np.sqrt(periods)) if len(r) > 2 and r.std(ddof=1) > 0 else float("nan")
    return {
        "avg_invested_eur": float(h["inventory_value"].mean()),
        "avg_invested_pct": float((h["inventory_value"] / h["nav"]).mean()),
        "invested_cagr": cagr,
        "invested_sharpe": shp,
        "invested_sharpe_lo": lo_adjusted_sharpe(r, periods=periods),
        "months_invested": int(len(r)),
    }
