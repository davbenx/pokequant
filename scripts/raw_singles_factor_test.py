#!/usr/bin/env python3
"""
scripts/raw_singles_factor_test.py — Il fattore scarsita' funziona sulle carte
RAW (ungraded), dove comprare piu' copie identiche e' realistico?

Contesto (scripts/strategy_realism_review.py): sulle slab Grade 9 il fattore
e' reale al lordo ma non catturabile, perche' l'edge richiede molte copie
identiche per acquisto (media 74) e con 1-2 copie il DSR crolla a 0,00-0,06.
Le carte raw esistono invece in molte copie sullo stesso mercato (Cardmarket),
quindi l'ipotesi "piu' copie per acquisto" diventa plausibile, e la
spedizione si divide su piu' pezzi.

PRE-REGISTRAZIONE (scritta e committata PRIMA di eseguire):
  pannello   = data_cache/historical_prices_graded_singles_raw.csv (ungraded)
  universo   = liquid_singles_ids(metadata, pannello_raw, min_median_price_eur=10)
               (sotto 10 EUR la spedizione fissa da 7 EUR del motore domina)
  strategia  = PRODUCTION_PARAMS + max_quantity_per_trade=4
               (4 copie identiche raw = un "playset", offerta comune su Cardmarket)
  costi      = motore standard: fee 5%, slippage, holding cost, spedizione
               in acquisto 7 EUR per trade (conservativo per carte raw)
  successo   = TUTTI: DSR >= 0,90 con n_trials() del registro (89),
               Sharpe > 0 in H1 e in H2, CAGR sul capitale investito > 0.
Diagnostica (NON usata per scegliere): tetto 1 / 2 / nessuno; pavimento 5 / 20 EUR.

Limiti dichiarati: il prezzo raw di PriceCharting e' il venduto eBay USA
convertito in EUR; i prezzi raw di Cardmarket possono essere diversi. Le
condizioni (NM/LP/...) non sono distinte. Un esito positivo andrebbe poi
verificato con il registro delle esecuzioni (log_execution_price.py).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_quant.data.storage import load_metadata, load_price_matrix
from poke_quant.data.liquidity_filter import liquid_singles_ids
from poke_quant.engine.backtester import Backtester
from poke_quant.engine.strategies.scarcity_value_factor import ScarcityValueFactorStrategy
from poke_quant.validation.metrics import sharpe
from poke_quant.validation.realism import deployed_capital_stats, lo_adjusted_sharpe
from poke_quant.validation.statistical_validation import deflated_sharpe_ratio
from poke_quant.validation.trial_registry import n_trials
from scripts.generate_singles_signal import PRODUCTION_PARAMS

PANEL = "historical_prices_graded_singles_raw.csv"
CANDIDATE_FLOOR_EUR = 10.0
CANDIDATE_COPIES = 4


def run(metadata, panel, floor, copies):
    ids = liquid_singles_ids(metadata, panel, min_median_price_eur=floor)
    meta, prices = {k: metadata[k] for k in ids}, panel[ids]
    strat = ScarcityValueFactorStrategy(**dict(PRODUCTION_PARAMS, max_quantity_per_trade=copies))
    res = Backtester(strat, prices, meta, initial_cash=10000.0, platform="cardmarket",
                     apply_liquidity_slippage=True, apply_holding_cost=True,
                     apply_buy_side_shipping=True).run()
    return len(ids), res


def describe(label, n_univ, res, nt):
    r = res.monthly_returns.dropna()
    half = len(r) // 2
    h1, h2 = sharpe(r.iloc[:half], rf_annual=0.03), sharpe(r.iloc[half:], rf_annual=0.03)
    dsr = deflated_sharpe_ratio(observed_sr=res.sharpe / np.sqrt(12), n_trials=nt, n_obs=len(r))
    dep = deployed_capital_stats(res.nav_history)
    qty = res.trades_df["quantity"].mean() if not res.trades_df.empty else 0.0
    print(f"  {label:34s} univ {n_univ:4d} | NAV: Sharpe {res.sharpe:5.2f} (Lo {lo_adjusted_sharpe(r, 0.03):5.2f}) "
          f"CAGR {res.cagr*100:+6.1f}% MaxDD {res.max_drawdown*100:6.1f}% H1 {h1:5.2f} H2 {h2:5.2f} DSR({nt}) {dsr:.3f} "
          f"| investito: {dep['avg_invested_pct']:4.0%} ~{dep['avg_invested_eur']:6.0f}EUR CAGR {dep['invested_cagr']*100:+6.1f}% "
          f"Sharpe(Lo) {dep['invested_sharpe_lo']:5.2f} | trade {res.total_trades} qty {qty:.1f}")
    return dsr, h1, h2, dep


def main():
    metadata = load_metadata()
    raw = load_price_matrix(PANEL)
    nt = n_trials()
    print(f"Pannello raw: {raw.shape[1]} serie, {raw.index[0]:%Y-%m} -> {raw.index[-1]:%Y-%m}; n_trials={nt}\n")

    n, res = run(metadata, raw, CANDIDATE_FLOOR_EUR, CANDIDATE_COPIES)
    print("CANDIDATO PRE-REGISTRATO (raw, >=10 EUR, 4 copie):")
    dsr, h1, h2, dep = describe("candidato", n, res, nt)
    ok = dsr >= 0.90 and h1 > 0 and h2 > 0 and dep["invested_cagr"] > 0
    print(f"  ESITO PRE-REGISTRATO: {'SUPERATO' if ok else 'NON SUPERATO'}\n")

    print("Diagnostica (NON usata per scegliere):")
    for floor, copies in ((10.0, 1), (10.0, 2), (10.0, None), (5.0, 4), (20.0, 4)):
        n, res = run(metadata, raw, floor, copies)
        describe(f">= {floor:.0f} EUR, copie {copies or 'illimitate'}", n, res, nt)


if __name__ == "__main__":
    main()
