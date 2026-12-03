#!/usr/bin/env python3
"""
scripts/sealed_defensive_exit_test.py — Il momentum sui box serve per
SCEGLIERE cosa comprare o solo per USCIRE in tempo?

Contesto (2026-12-03): corretto lo Sharpe per l'autocorrelazione da prezzi
smussati (Lo 2002), TS Momentum e buy&hold equal-weight hanno lo stesso
Sharpe (0,67); il momentum dimezza pero' il MaxDD (-10,5% vs -22,4%). Il
benchmark buy&hold usato finora pero' non e' equo: compra tutto all'ingresso
senza tetto per posizione (capitale concentrato sui primi box, al picco 2021).

PRE-REGISTRAZIONE (scritta e committata PRIMA di eseguire):
Stesso universo liquido, stesso motore e costi, stesso dimensionamento
(max_allocation_pct=0.12, tetto prezzo/MSRP) per tutte e tre:
  PROD      = TS Momentum 12m di produzione (entra solo con momentum > 0)
  BH_CAP    = compra e tieni con lo stesso dimensionamento, mai vendere
              (entry_ignores_momentum=True, exit_threshold=-inf) - benchmark
  CANDIDATO = compra e tieni con uscita difensiva: compra anche i box senza
              storico sufficiente (enter_without_history=True), entra con
              momentum > 0 o non calcolabile, esce quando il momentum 12m <= 0
Criterio "CANDIDATO migliore di PROD" (tutti):
  Sharpe corretto Lo(2002) > quello di PROD, MaxDD non peggiore di oltre
  2 punti, Sharpe > 0 in entrambe le meta' (H1/H2). DSR riportato con
  n_trials() del registro.
Lettura del "valore del momentum": PROD contro BH_CAP sulle stesse metriche
(non e' un trial di selezione).

ESITO (eseguito 2026-12-03 sui dati di main al 2026-09, aggiunto DOPO l'esecuzione):
  PROD       Sharpe 1.27 | Lo 0.67 | CAGR +23.9% | MaxDD -10.5% | H1 0.36 H2 1.85 | DSR(90) 0.667
  BH_CAP     Sharpe 1.42 | Lo 0.91 | CAGR +28.1% | MaxDD -12.2% | H1 0.65 H2 2.09 | DSR(90) 0.773
  CANDIDATO  Sharpe 1.24 | Lo 0.71 | CAGR +26.6% | MaxDD -12.2% | H1 0.20 H2 2.09 | DSR(90) 0.648
  -> criterio pre-registrato CANDIDATO > PROD: SI (di poco).
  Robustezza (20 ordini casuali dell'universo: BH_CAP compra i primi ~8 box in
  ordine di metadata, scelta arbitraria; CAGR al netto della liquidazione
  finale: fee 5% + slippage 2% + 10 EUR/box sulle posizioni aperte):
    PROD       Sharpe Lo 0.67 | CAGR netto +22.2% | MaxDD -10.5%
    BH_CAP     Sharpe Lo 0.88 [p10 0.86, p90 0.93] | CAGR netto +24.4% [+22.5%, +27.6%] | MaxDD -11.7%
    CANDIDATO  Sharpe Lo 0.68 [0.64, 0.73] | CAGR netto +22.6% | MaxDD -11.6%
    BH_CAP batte PROD in Sharpe Lo nel 100% degli ordini; CANDIDATO nel 65%.
  LETTURA: con dimensionamento equo il momentum NON aggiunge rendimento
  aggiustato per il rischio rispetto al compra e tieni sullo stesso universo;
  riduce il MaxDD di ~1-2 punti. Limiti: campione 2021-2026 quasi tutto
  rialzista per i box, universo liquido scelto con l'intera storia (bias a
  favore di chi tiene tutto), capitale fisso 10k senza nuovi versamenti.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_quant.data.storage import load_metadata, load_price_matrix
from poke_quant.data.liquidity_filter import liquid_sealed_ids, MAX_PRICE_TO_MSRP_RATIO
from poke_quant.engine.backtester import Backtester
from poke_quant.engine.strategies.time_series_momentum import TimeSeriesMomentumStrategy
from poke_quant.validation.metrics import sharpe
from poke_quant.validation.realism import deployed_capital_stats, lo_adjusted_sharpe
from poke_quant.validation.statistical_validation import deflated_sharpe_ratio
from poke_quant.validation.trial_registry import n_trials
from scripts.generate_monthly_signal import MODERN_ERA_CUTOFF


def run(strat, prices, meta):
    return Backtester(strat, prices, meta, initial_cash=10000.0, platform="cardmarket",
                      apply_liquidity_slippage=True, apply_holding_cost=True,
                      apply_buy_side_shipping=True).run()


def describe(label, res, nt):
    r = res.monthly_returns.dropna()
    half = len(r) // 2
    out = dict(
        lo=lo_adjusted_sharpe(r, 0.03), mdd=res.max_drawdown,
        h1=sharpe(r.iloc[:half], rf_annual=0.03), h2=sharpe(r.iloc[half:], rf_annual=0.03),
        dsr=deflated_sharpe_ratio(observed_sr=res.sharpe / np.sqrt(12), n_trials=nt, n_obs=len(r)),
    )
    dep = deployed_capital_stats(res.nav_history)
    print(f"  {label:10s} Sharpe {res.sharpe:5.2f} | Lo {out['lo']:5.2f} | CAGR {res.cagr*100:+6.1f}% | "
          f"MaxDD {res.max_drawdown*100:6.1f}% | H1 {out['h1']:5.2f} H2 {out['h2']:5.2f} | DSR({nt}) {out['dsr']:.3f} | "
          f"investito {dep['avg_invested_pct']:4.0%} CAGR inv {dep['invested_cagr']*100:+6.1f}% | trade {res.total_trades}")
    return out


def main():
    metadata = load_metadata()
    prices = load_price_matrix()
    ids = liquid_sealed_ids(metadata, prices, modern_era_cutoff=MODERN_ERA_CUTOFF)
    meta, p = {k: metadata[k] for k in ids}, prices[ids]
    nt = n_trials()
    print(f"Universo liquido: {len(ids)} box, {p.index[0]:%Y-%m} -> {p.index[-1]:%Y-%m}\n")
    common = dict(lookback_months=12, max_price_msrp_ratio=MAX_PRICE_TO_MSRP_RATIO)
    prod = describe("PROD", run(TimeSeriesMomentumStrategy(p, **common), p, meta), nt)
    bh = describe("BH_CAP", run(TimeSeriesMomentumStrategy(p, entry_ignores_momentum=True,
                                                          exit_threshold=float("-inf"), **common), p, meta), nt)
    cand = describe("CANDIDATO", run(TimeSeriesMomentumStrategy(p, enter_without_history=True, **common), p, meta), nt)

    better = (cand["lo"] > prod["lo"] and cand["mdd"] >= prod["mdd"] - 0.02
              and cand["h1"] > 0 and cand["h2"] > 0)
    print(f"\nESITO PRE-REGISTRATO (CANDIDATO migliore di PROD): {'SI' if better else 'NO'}")
    print(f"Valore del momentum (PROD vs BH_CAP): Sharpe Lo {prod['lo']:+.2f} vs {bh['lo']:+.2f}, "
          f"MaxDD {prod['mdd']*100:.1f}% vs {bh['mdd']*100:.1f}%")


if __name__ == "__main__":
    main()
