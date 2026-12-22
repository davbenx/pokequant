"""
poke_quant/engine/position_sizing.py — Regola esplicita di dimensionamento per età,
in sostituzione della nota qualitativa nel runbook ("pesa meno le release recenti").

Motivazione empirica (non uno sfizio, e non un parametro scelto guardando il
rendimento — solo la constatazione già riprodotta 3 volte in questa sessione su
dataset indipendenti): la coorte di asset rilasciati negli ultimi ~12-18 mesi ha
mostrato drawdown molto più ampi di quella matura (Equal-Weight: -49% sulla coorte
2023+ vs -13/-21% sulla coorte più vecchia). Qui si traduce quella constatazione in
un moltiplicatore di size, non in un filtro rigido (che in Fase 2 si è visto
distruggere la reattività della strategia sui set nuovi — vedi TimeSeriesMomentumStrategy
min_age_months=36 che azzerava i trade sulla coorte nuova).

Rampa lineare: size piena (1.0) solo dopo MATURITY_MONTHS; prima, cresce
linearmente da FLOOR_MULTIPLIER a 1.0. Non è "il numero corretto" — è una scelta
di margine di sicurezza esplicita e conservativa, documentata così com'è.
"""

from __future__ import annotations

from typing import Optional

# Quota di capitale alle singole: 0 finche' il fattore non passa un test senza senno
# di poi. Audit 2026-12-22 (audit/a_singles.py): con universo point-in-time, sul
# campione casuale, il vantaggio lordo a 3 mesi scende da +8,3% (t 8,8) a +0,8% (t 0,7).
SINGLES_VALIDATED = False

FLOOR_MULTIPLIER = 0.4
MATURITY_MONTHS = 18


def age_weight(age_months: float, floor: float = FLOOR_MULTIPLIER, maturity_months: int = MATURITY_MONTHS) -> float:
    """Moltiplicatore di dimensionamento posizione in [floor, 1.0] in funzione dell'età."""
    if age_months is None or age_months < 0:
        return floor
    if age_months >= maturity_months:
        return 1.0
    return floor + (1.0 - floor) * (age_months / maturity_months)


def inverse_vol_split(vol_a: float, vol_b: float, round_to: Optional[int] = None) -> tuple[float, float]:
    """Split di capitale per inverse-vol (risk parity) tra due sleeve: w_i ∝ 1/vol_i,
    la stessa quota di RISCHIO da ciascuna sleeve, non di capitale.

    Fonte unica: trovato in audit generale (2026-09-29) che app.py
    (get_box_singles_split) e scripts/update_monthly_cache.py reimplementavano
    questa stessa formula in due punti indipendenti - uno arrotondato a 2
    decimali, l'altro no, con guardia div-by-zero diversa - a rischio di
    divergere silenziosamente se uno viene modificato senza l'altro. Ora
    entrambi chiamano questa funzione."""
    if vol_a is None or vol_b is None or vol_a <= 0 or vol_b <= 0:
        return 0.5, 0.5
    inv_a = 1.0 / vol_a
    inv_b = 1.0 / vol_b
    w_a = inv_a / (inv_a + inv_b)
    w_b = 1.0 - w_a
    if round_to is not None:
        w_a = round(w_a, round_to)
        w_b = round(1.0 - w_a, round_to)
    return float(w_a), float(w_b)


def invested_capital_split(nav_a, nav_b, round_to: Optional[int] = None) -> tuple[float, float, float, float]:
    """Risk parity sulla volatilita' del capitale INVESTITO, non del NAV.

    Revisione 2026-12-03: con 1-2 slab per acquisto (PRODUCTION_BACKTEST_PARAMS)
    il backtest singole tiene in media ~86% di cassa ferma; la vol del suo NAV
    (1,2%/mese) misura la cassa, non il rischio delle carte, e l'inverse-vol
    sul NAV assegnava il 79% del capitale alle singole - la sleeve NON
    validata. Lo split alloca euro da investire, quindi il rischio rilevante e'
    quello per euro investito (vedi poke_quant.validation.realism.invested_returns).
    Restituisce (w_a, w_b, vol_a, vol_b)."""
    from poke_quant.validation.realism import invested_returns
    ra, rb = invested_returns(nav_a), invested_returns(nav_b)
    idx = ra.index.intersection(rb.index)
    vol_a = float(ra.loc[idx].std()) if len(idx) > 2 else float("nan")
    vol_b = float(rb.loc[idx].std()) if len(idx) > 2 else float("nan")
    if not (vol_a > 0 and vol_b > 0):
        w_a, w_b = inverse_vol_split(None, None, round_to)
    else:
        w_a, w_b = inverse_vol_split(vol_a, vol_b, round_to)
    return w_a, w_b, vol_a, vol_b
