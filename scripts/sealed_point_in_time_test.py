#!/usr/bin/env python3
"""
scripts/sealed_point_in_time_test.py — Il compra e tieni batte il momentum
anche su un universo costruito SENZA informazioni dal futuro?

Contesto (scripts/sealed_defensive_exit_test.py): con dimensionamento equo,
BH_CAP (compra e tieni, tetto 12% per box) batte il TS Momentum di
produzione nel 100% di 20 ordini casuali (Sharpe Lo 0,88 vs 0,67). Ma
l'universo liquid_sealed_ids() e' scelto con l'intera storia (flag
thin_unreliable calcolato fino al 2026; vintage ammessi se il prezzo di OGGI
e' <= 21,6x MSRP): un bias che favorisce soprattutto chi tiene tutto.

PRE-REGISTRAZIONE (scritta e committata PRIMA di eseguire):
  universo  = poke_quant.data.point_in_time: pool sealed (franchise/lingue
              ammesse), idoneita' ricalcolata a ogni data solo con prezzi <= t
  strategie = PROD (TS Momentum 12m di produzione), BH_CAP, CANDIDATO
              (compra e tieni + uscita sul momentum), stessi parametri e costi
              di sealed_defensive_exit_test.py
  ripetizioni = 20 ordini casuali del pool (seed 0-19)
  metriche  = Sharpe Lo(2002) del NAV, CAGR al netto della liquidazione finale
              (fee 5% + slippage 2% + 10 EUR/box), MaxDD
  decisione = "raccomandare BH_CAP al posto di PROD" se BH_CAP ha Sharpe Lo
              maggiore di PROD in >= 80% degli ordini E CAGR netto mediano
              maggiore. Altrimenti PROD resta.
Limite dichiarato: survivorship dei metadata (solo box ancora presenti su
PriceCharting) non correggibile con questi dati.

ESITO (eseguito 2026-12-03 sui dati di main al 2026-09, aggiunto DOPO l'esecuzione):
  Pool point-in-time 113 box; idonei: 0 a 2020-12 (serve >=6 mesi di storico
  per il controllo di affidabilita'), 21 a 2023-11, 46 a 2026-09.
  PROD       Sharpe Lo 0.69 | CAGR netto +28.2% | MaxDD -12.3%
  BH_CAP     Sharpe Lo 0.85 [p10 0.82, p90 0.91] | CAGR netto +27.2% [+24.0%, +29.7%] | MaxDD -12.1%
  CANDIDATO  Sharpe Lo 0.72 [0.65, 0.75] | CAGR netto +28.5% [+26.5%, +29.1%] | MaxDD -12.7%
  BH_CAP > PROD in Sharpe Lo nel 100% degli ordini, ma CAGR netto mediano
  inferiore -> ESITO PRE-REGISTRATO: PROD resta.
  LETTURA: senza informazioni dal futuro le tre varianti sono quasi
  equivalenti (CAGR 27-29%, MaxDD ~-12%); il compra e tieni ha meno
  volatilita', il momentum un rendimento appena piu' alto. Il rendimento viene
  dal possedere box moderni (beta dell'asset class), non dalla regola di timing.
"""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_quant.data.storage import load_metadata, load_price_matrix
from poke_quant.data.liquidity_filter import MAX_PRICE_TO_MSRP_RATIO
from poke_quant.data.point_in_time import PointInTimeUniverse, sealed_candidate_pool
from poke_quant.engine.backtester import Backtester
from poke_quant.engine.strategies.time_series_momentum import TimeSeriesMomentumStrategy
from poke_quant.validation.realism import lo_adjusted_sharpe

SEEDS = range(20)
LIQ_PCT, LIQ_SHIP = 0.07, 10.0
VARIANTS = {
    "PROD": {},
    "BH_CAP": dict(entry_ignores_momentum=True, exit_threshold=float("-inf")),
    "CANDIDATO": dict(enter_without_history=True),
}


def run_one(meta, prices, pool, kw):
    inner = TimeSeriesMomentumStrategy(prices, lookback_months=12, max_price_msrp_ratio=MAX_PRICE_TO_MSRP_RATIO, **kw)
    strat = PointInTimeUniverse(inner, meta, prices, pool)
    res = Backtester(strat, prices, meta, initial_cash=10000.0, platform="cardmarket",
                     apply_liquidity_slippage=True, apply_holding_cost=True, apply_buy_side_shipping=True).run()
    h = res.nav_history
    units = sum(p.get("quantity", 0) for p in res.open_positions) if res.open_positions else 0
    nav_liq = h["nav"].iloc[-1] - LIQ_PCT * h["inventory_value"].iloc[-1] - LIQ_SHIP * units
    years = len(res.monthly_returns) / 12
    return (lo_adjusted_sharpe(res.monthly_returns, 0.03), (nav_liq / 10000.0) ** (1 / years) - 1,
            res.max_drawdown, strat.eligible_count)


def main():
    metadata = load_metadata()
    prices_all = load_price_matrix()
    pool = sealed_candidate_pool(metadata, prices_all)
    print(f"Pool sealed point-in-time: {len(pool)} box (prima, con il filtro full-history: 46)")
    rows = {k: [] for k in VARIANTS}
    counts = None
    for seed in SEEDS:
        order = pool[:]
        random.Random(seed).shuffle(order)
        meta, prices = {k: metadata[k] for k in order}, prices_all[order]
        for name, kw in VARIANTS.items():
            lo, cagr, mdd, counts = run_one(meta, prices, order, kw)
            rows[name].append((lo, cagr, mdd))
    if counts:
        ks = sorted(counts)
        print(f"Box idonei nel tempo: {ks[0]} -> {counts[ks[0]]}, {ks[len(ks)//2]} -> {counts[ks[len(ks)//2]]}, {ks[-1]} -> {counts[ks[-1]]}")
    print(f"\n{len(SEEDS)} ordini casuali; CAGR al netto della liquidazione finale")
    for k, v in rows.items():
        a = np.array(v)
        print(f"  {k:10s} Sharpe Lo mediana {np.median(a[:,0]):5.2f} [p10 {np.percentile(a[:,0],10):5.2f}, p90 {np.percentile(a[:,0],90):5.2f}] | "
              f"CAGR netto mediana {np.median(a[:,1])*100:+5.1f}% [p10 {np.percentile(a[:,1],10)*100:+5.1f}%, p90 {np.percentile(a[:,1],90)*100:+5.1f}%] | "
              f"MaxDD mediana {np.median(a[:,2])*100:5.1f}%")
    b, p = np.array(rows["BH_CAP"]), np.array(rows["PROD"])
    share = float(np.mean(b[:, 0] > p[:, 0]))
    recommend = share >= 0.80 and np.median(b[:, 1]) > np.median(p[:, 1])
    print(f"\nBH_CAP batte PROD (Sharpe Lo) nel {share:.0%} degli ordini")
    print(f"ESITO PRE-REGISTRATO: {'raccomandare BH_CAP' if recommend else 'PROD resta'}")


if __name__ == "__main__":
    main()
