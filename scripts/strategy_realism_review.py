#!/usr/bin/env python3
"""
scripts/strategy_realism_review.py — Revisione di realismo delle due strategie
di produzione (richiesta dell'utente 2026-12-03: "la strategia per singole e
per box e' la migliore possibile?").

PRE-REGISTRAZIONE (scritta PRIMA di eseguire, non modificata dopo):

A) SINGOLE — una sola configurazione candidata, pensata per sopravvivere ai
   costi reali con 1 copia per acquisto (un'inserzione = una slab):
     max_quantity_per_trade = 1
     pavimento prezzo mediano = 60 EUR   (produzione: 20 EUR; sotto i 30 EUR
                                          spedizione+fee+slippage valgono il
                                          30-40% del prezzo a giro completo)
     rebalance_every_months = 6          (produzione: 3; ammortizza i costi)
     resto = PRODUCTION_PARAMS
   Criterio di successo (tutti): DSR >= 0,90 con N_TRIALS = 88 (massimo dei
   conteggi gia' usati nel repo, 87, +1 per questo trial) E Sharpe > 0 in
   entrambe le meta' del campione (H1/H2).
   La griglia "vicini" (pavimento 40/60/100 x rebalance 3/6/12, sempre 1
   copia) e' solo diagnostica di robustezza: NON si sceglie da li' il
   migliore. Se il candidato fallisce, l'esito e' "fallito", non "provo il
   vicino che passa".

B) BOX — TS Momentum di produzione contro il benchmark equal-weight
   buy&hold (EqualWeightBenchmarkStrategy) sullo STESSO universo liquido,
   stesso motore e stessi costi (fee, slippage, spedizione in acquisto,
   costo di detenzione). Domanda: il timing del momentum aggiunge valore
   rispetto a possedere semplicemente l'asset class? Non e' un nuovo
   trial di selezione: e' il confronto con il benchmark naturale.

Diagnostica aggiuntiva: la configurazione singole di produzione con tetto
nessuno (numero oggi in dashboard), 1 e 2 copie.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_quant.data.storage import load_metadata, load_price_matrix
from poke_quant.data.liquidity_filter import liquid_singles_ids, liquid_sealed_ids, MAX_PRICE_TO_MSRP_RATIO
from poke_quant.engine.backtester import Backtester
from poke_quant.engine.strategies.scarcity_value_factor import ScarcityValueFactorStrategy
from poke_quant.engine.strategies.time_series_momentum import TimeSeriesMomentumStrategy
from poke_quant.engine.strategies.equal_weight_benchmark import EqualWeightBenchmarkStrategy
from poke_quant.validation.metrics import sharpe
from poke_quant.validation.statistical_validation import deflated_sharpe_ratio
from scripts.generate_monthly_signal import MODERN_ERA_CUTOFF
from scripts.generate_singles_signal import PRODUCTION_PARAMS

N_TRIALS = 88
CANDIDATE = dict(PRODUCTION_PARAMS, rebalance_every_months=6, max_quantity_per_trade=1)
CANDIDATE_FLOOR_EUR = 60.0


def run_bt(strat, prices_df, metadata):
    return Backtester(strat, prices_df, metadata, initial_cash=10000.0, platform="cardmarket",
                      apply_liquidity_slippage=True, apply_holding_cost=True,
                      apply_buy_side_shipping=True).run()


def describe(label, res):
    r = res.monthly_returns.dropna()
    half = len(r) // 2
    h1, h2 = sharpe(r.iloc[:half], rf_annual=0.03), sharpe(r.iloc[half:], rf_annual=0.03)
    dsr = deflated_sharpe_ratio(observed_sr=res.sharpe / np.sqrt(12), n_trials=N_TRIALS, n_obs=len(r))
    qty = res.trades_df["quantity"].mean() if not res.trades_df.empty else 0.0
    print(f"  {label:44s} Sharpe {res.sharpe:5.2f} | CAGR {res.cagr*100:+6.1f}% | MaxDD {res.max_drawdown*100:6.1f}% "
          f"| H1 {h1:5.2f} H2 {h2:5.2f} | trade {res.total_trades:3d} qty {qty:4.1f} | DSR({N_TRIALS}) {dsr:.3f}")
    return dict(sharpe=res.sharpe, dsr=dsr, h1=h1, h2=h2)


def singles_universe(metadata, prices, floor):
    ids = liquid_singles_ids(metadata, prices, min_median_price_eur=floor)
    return {k: metadata[k] for k in ids}, prices[ids]


def main():
    metadata = load_metadata()
    g9 = load_price_matrix("historical_prices_graded_singles_grade9.csv")

    print("=== A) SINGOLE ===")
    meta20, p20 = singles_universe(metadata, g9, 20.0)
    print(f"Diagnostica produzione (pavimento 20 EUR, {len(meta20)} carte, rebalance 3m):")
    for cap in (None, 2, 1):
        describe(f"produzione, tetto copie={cap or 'nessuno'}",
                 run_bt(ScarcityValueFactorStrategy(**dict(PRODUCTION_PARAMS, max_quantity_per_trade=cap)), p20, meta20))

    metaC, pC = singles_universe(metadata, g9, CANDIDATE_FLOOR_EUR)
    print(f"\nCANDIDATO PRE-REGISTRATO (pavimento {CANDIDATE_FLOOR_EUR:.0f} EUR, {len(metaC)} carte, rebalance 6m, 1 copia):")
    c = describe("candidato", run_bt(ScarcityValueFactorStrategy(**CANDIDATE), pC, metaC))
    passed = c["dsr"] >= 0.90 and c["h1"] > 0 and c["h2"] > 0
    print(f"  ESITO PRE-REGISTRATO: {'SUPERATO' if passed else 'NON SUPERATO'}")

    print("\nRobustezza (solo diagnostica, 1 copia; NON usata per scegliere):")
    for floor in (40.0, 60.0, 100.0):
        m, p = singles_universe(metadata, g9, floor)
        for reb in (3, 6, 12):
            params = dict(PRODUCTION_PARAMS, rebalance_every_months=reb, max_quantity_per_trade=1)
            describe(f"pavimento {floor:.0f} EUR ({len(m)} carte), rebalance {reb}m", run_bt(ScarcityValueFactorStrategy(**params), p, m))

    print("\n=== B) BOX ===")
    prices_box = load_price_matrix()
    ids = liquid_sealed_ids(metadata, prices_box, modern_era_cutoff=MODERN_ERA_CUTOFF)
    mb, pb = {k: metadata[k] for k in ids}, prices_box[ids]
    print(f"Universo liquido: {len(ids)} box, stessi costi")
    describe("TS Momentum 12m (produzione)",
             run_bt(TimeSeriesMomentumStrategy(pb, lookback_months=12, max_price_msrp_ratio=MAX_PRICE_TO_MSRP_RATIO), pb, mb))
    describe("Equal-weight buy&hold (benchmark)", run_bt(EqualWeightBenchmarkStrategy("sealed"), pb, mb))


if __name__ == "__main__":
    main()
