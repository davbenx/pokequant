"""
poke_quant/validation/trial_registry.py — Conteggio unico dei tentativi per il DSR.

Il Deflated Sharpe Ratio e' affidabile solo quanto il numero di configurazioni
provate. Fino al 2026-12-03 il conteggio era sparso negli script (69, 70, 87:
vedi max_quantity_retest_expanded_universe.py, one_piece_pilot_validation.py,
thin_market_ratio_drift_test.py). Base = 87 (il massimo gia' usato, scelta
conservativa); ogni nuovo trial di SELEZIONE (non gli stress-test di realismo
su una strategia gia' adottata) va aggiunto qui con data e script.
"""

BASE_TRIALS_BEFORE_REGISTRY = 87

TRIALS = [
    # (data, script, descrizione)
    ("2026-12-03", "scripts/strategy_realism_review.py", "singole: 60 EUR / 6m / 1 copia (non superato)"),
    ("2026-12-03", "scripts/raw_singles_factor_test.py", "singole raw: fattore scarsita' sul pannello ungraded"),
    ("2026-12-03", "scripts/sealed_defensive_exit_test.py", "box: compra e tieni con uscita difensiva sul momentum"),
    ("2026-12-03", "scripts/sealed_point_in_time_test.py", "box: BH_CAP vs PROD su universo point-in-time"),
    ("2026-12-22", "audit/b_box.py", "box: E1 compra e tieni"),
    ("2026-12-22", "audit/b_box.py", "box: E2 finestra eta' 6-24"),
    ("2026-12-22", "audit/b_box.py", "box: E3 prezzo <=2x MSRP"),
    ("2026-12-22", "audit/b_box.py", "box: E4 E3 + momentum"),
    ("2026-12-22", "audit/b_box.py", "box: E5 uscita sotto -15% (adottato)"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 6, uscita 0"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 6, uscita -5%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 6, uscita -10%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 6, uscita -15%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 6, uscita -20%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 6, uscita -30%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 6, uscita mai"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 9, uscita 0"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 9, uscita -5%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 9, uscita -10%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 9, uscita -15%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 9, uscita -20%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 9, uscita -30%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 9, uscita mai"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 12, uscita 0"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 12, uscita -5%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 12, uscita -10%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 12, uscita -15%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 12, uscita -20%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 12, uscita -30%"),
    ("2026-12-22", "audit/d_robust.py", "box: robustezza lookback 12, uscita mai"),
]


def n_trials() -> int:
    return BASE_TRIALS_BEFORE_REGISTRY + len(TRIALS)
