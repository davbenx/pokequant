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

ESITO (eseguito 2026-12-03 sui dati di main al 2026-09, aggiunto DOPO l'esecuzione):
A) SINGOLE
  produzione, nessun tetto (dashboard)  Sharpe  2.44 CAGR +61.6% qty media 74.1 DSR 0.996
  produzione, 2 copie                   Sharpe  0.38 CAGR  +4.6%  H1 -0.66        DSR 0.055
  produzione, 1 copia                   Sharpe -0.62 CAGR  +1.3%  H1 -1.63        DSR 0.000
  CANDIDATO (60 EUR, 6m, 1 copia)       Sharpe -0.09 CAGR  +2.8%  H1 -1.91 H2 1.45 DSR 0.003
  -> NON SUPERATO. Nessun vicino della griglia supera la soglia (migliore:
     100 EUR / 3m, Sharpe 0.50, DSR 0.097, H1 negativo in TUTTE le 9 celle).
  Nota: con 1 copia il capitale investito e' ~10-20% del NAV, il resto e'
  cassa; Sharpe/CAGR del NAV misurano soprattutto la cassa. Il fattore e'
  reale al lordo (regge ingresso a t+1/t+2 e il campione random_control) ma
  NON e' catturabile sulle slab con quantita' realistiche.
B) BOX (46 box, stessi costi)
  TS Momentum 12m (produzione)          Sharpe 1.27 CAGR +23.9% MaxDD -10.5% H1 0.36 H2 1.85 DSR 0.670
  Equal-weight buy&hold (benchmark)     Sharpe 0.67 CAGR +17.1% MaxDD -22.4% H1 -0.24 H2 1.71 DSR 0.181
  -> nel motore con costi il momentum batte il buy&hold soprattutto evitando
     il drawdown 2021-22 (H1). Attenzione: questo benchmark compra ogni box
     all'ingresso e non ribilancia mai (molto capitale nei primi box, comprati
     al picco 2021); un confronto lordo con ribilanciamento mensile EW dava
     invece buy&hold >= momentum. Evidenza mista; DSR 0.67 resta sotto 0.90.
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
