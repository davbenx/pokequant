"""scripts/stale_price_policy_test.py - Quale politica per gli asset il cui prezzo NON si aggiorna in una run?

Simula, sui dati storici reali del repo, una quota p di asset con prezzo del
mese t non aggiornato (scelti a caso) e confronta le politiche con la verita'
(tutti i prezzi aggiornati). Metriche:
  - accordo della lista BUY con quella vera (Jaccard)
  - rendimento forward medio della lista BUY (prezzi veri), differenza vs verita'

Sealed (TS momentum 12m, segnale per-asset):
  FFILL  = comportamento attuale: prezzo t = prezzo t-1
  EXCL   = asset non aggiornati tolti dalla lista BUY
Singole (fattore scarsita', regressione cross-sezionale, top 20%, max 20):
  DROP        = comportamento attuale: asset senza prezzo, fuori dal fit e dalle liste
  FFILL       = prezzo t = prezzo t-1, resta nel fit e nelle liste
  FFILL_EXCL  = prezzo t-1 nel fit (campione intatto), ma escluso dalla lista BUY
                (la lista si riempie col successivo in classifica)
Inoltre: effetto collaterale DROP sullo streak di "freschezza" (falsi 'freschi').
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from poke_quant.data.storage import load_metadata, load_price_matrix
from poke_quant.data.liquidity_filter import liquid_sealed_ids
from scripts.generate_monthly_signal import MODERN_ERA_CUTOFF, LOOKBACK_MONTHS
from scripts.generate_singles_signal import (_liquid_universe, _snapshot_for_date, PRODUCTION_PARAMS,
                                             _signal_streak)
from poke_quant.engine.strategies.scarcity_value_factor import ScarcityValueFactorStrategy

SEEDS = 20
RATES = [0.065, 0.20]
FWD_SINGLES = 3   # cadenza di ribilanciamento produzione
FWD_SEALED = 1


def jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


def fwd_ret(prices, ids, t_pos, h):
    if not ids or t_pos + h >= len(prices.index):
        return np.nan
    p0 = prices.iloc[t_pos][list(ids)]
    p1 = prices.iloc[t_pos + h][list(ids)]
    r = (p1 / p0 - 1).replace([np.inf, -np.inf], np.nan).dropna()
    return float(r.mean()) if len(r) else np.nan


# ------------------------------------------------------------------ sealed
def sealed_experiment():
    meta = load_metadata()
    prices = load_price_matrix()
    ids = liquid_sealed_ids(meta, prices, modern_era_cutoff=MODERN_ERA_CUTOFF)
    P = prices[ids]
    out = {r: {"FFILL": [], "EXCL": []} for r in RATES}
    agree = {r: {"FFILL": [], "EXCL": []} for r in RATES}
    for t_pos in range(LOOKBACK_MONTHS + 1, len(P.index) - FWD_SEALED):
        now, prev, past = P.iloc[t_pos], P.iloc[t_pos - 1], P.iloc[t_pos - LOOKBACK_MONTHS]
        valid = [i for i in ids if past[i] > 0 and now[i] > 0 and prev[i] > 0]
        mom_true = {i: now[i] / past[i] - 1 for i in valid}
        if len(valid) < 10:
            continue
        buy_true = {i for i, m in mom_true.items() if m > 0}
        base = fwd_ret(P, buy_true, t_pos, FWD_SEALED)
        for rate in RATES:
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed * 1000 + t_pos)
                stale = set(rng.choice(valid, size=max(1, int(len(valid) * rate)), replace=False))
                buy_ffill = {i for i in valid if ((prev[i] if i in stale else now[i]) / past[i] - 1) > 0}
                buy_excl = buy_true - stale
                for name, b in (("FFILL", buy_ffill), ("EXCL", buy_excl)):
                    out[rate][name].append(fwd_ret(P, b, t_pos, FWD_SEALED) - base)
                    agree[rate][name].append(jacc(b, buy_true))
    print(f"\n=== SEALED (TS momentum, {len(ids)} box, {len(P.index) - LOOKBACK_MONTHS - 2} mesi, {SEEDS} seed) ===")
    for rate in RATES:
        for name in ("FFILL", "EXCL"):
            d = np.array(out[rate][name]); d = d[~np.isnan(d)]
            print(f"  p={rate:.1%} {name:6s} Jaccard vs verita' {np.mean(agree[rate][name]):.3f} | "
                  f"delta rend. fwd {FWD_SEALED}m vs verita': {d.mean()*100:+.3f} pp (sd {d.std()*100:.3f})")


# ------------------------------------------------------------------ singles
def buy_set(strat, cur_dt, snap, exclude=frozenset()):
    res = strat._fit_residuals(cur_dt, snap)
    if not res:
        return set(), res
    n_buy = max(1, int(len(res) * strat.top_quantile))
    ranked = [i for i, _ in sorted(res.items(), key=lambda x: x[1]) if i not in exclude]
    return set(ranked[:n_buy][: strat.max_positions]), res


def singles_experiment():
    meta, P = _liquid_universe(load_metadata(), load_price_matrix("historical_prices_graded_singles_grade9.csv"))
    strat = ScarcityValueFactorStrategy(**PRODUCTION_PARAMS)
    dates = list(P.index)
    names = ("DROP", "FFILL", "FFILL_EXCL")
    out = {r: {n: [] for n in names} for r in RATES}
    agree = {r: {n: [] for n in names} for r in RATES}
    false_fresh, true_fresh_total = [], []
    true_memb = {}
    for t_pos in range(1, len(dates)):
        d = dates[t_pos]
        snap = _snapshot_for_date(P, meta, d)
        b, _ = buy_set(strat, pd.to_datetime(d), snap)
        true_memb[d] = b
    for t_pos in range(1, len(dates) - FWD_SINGLES):
        d, dp = dates[t_pos], dates[t_pos - 1]
        snap_true = _snapshot_for_date(P, meta, d)
        if len(snap_true) < 50:
            continue
        b_true = true_memb[d]
        if not b_true:
            continue
        base = fwd_ret(P, b_true, t_pos, FWD_SINGLES)
        prev_row = P.loc[dp]
        cand = [i for i in snap_true if pd.notna(prev_row.get(i)) and prev_row.get(i, 0) > 0]
        for rate in RATES:
            for seed in range(SEEDS // 2):
                rng = np.random.default_rng(seed * 1000 + t_pos)
                stale = set(rng.choice(list(snap_true), size=max(1, int(len(snap_true) * rate)), replace=False))
                snap_drop = {k: v for k, v in snap_true.items() if k not in stale}
                snap_ffill = {}
                for k, v in snap_true.items():
                    if k in stale:
                        if k in cand:
                            v = dict(v); v["current_price"] = float(prev_row[k]); snap_ffill[k] = v
                    else:
                        snap_ffill[k] = v
                cur = pd.to_datetime(d)
                sets = {
                    "DROP": buy_set(strat, cur, snap_drop)[0],
                    "FFILL": buy_set(strat, cur, snap_ffill)[0],
                    "FFILL_EXCL": buy_set(strat, cur, snap_ffill, exclude=frozenset(stale))[0],
                }
                for n, bset in sets.items():
                    out[rate][n].append(fwd_ret(P, bset, t_pos, FWD_SINGLES) - base)
                    agree[rate][n].append(jacc(bset, b_true))
        # Effetto streak: asset non aggiornati al mese t-1 (DROP), ricompaiono a t.
        if t_pos >= 4:
            check = dates[t_pos - 3: t_pos + 1]
            rng = np.random.default_rng(t_pos)
            pool = list(true_memb[dp])
            if pool:
                stale_prev = set(rng.choice(pool, size=max(1, int(len(pool) * 0.065)), replace=False))
                memb_drop = dict(true_memb); memb_drop[dp] = true_memb[dp] - stale_prev
                fresh_true = {i for i in true_memb[d] if _signal_streak(i, true_memb, check)[0] <= 3}
                fresh_drop = {i for i in true_memb[d] if _signal_streak(i, memb_drop, check)[0] <= 3}
                false_fresh.append(len(fresh_drop - fresh_true))
                true_fresh_total.append(len(fresh_true))
    print(f"\n=== SINGOLE (fattore scarsita', {P.shape[1]} carte, {SEEDS // 2} seed, fwd {FWD_SINGLES}m) ===")
    for rate in RATES:
        for n in names:
            dd = np.array(out[rate][n]); dd = dd[~np.isnan(dd)]
            print(f"  p={rate:.1%} {n:10s} Jaccard vs verita' {np.mean(agree[rate][n]):.3f} | "
                  f"delta rend. fwd vs verita': {dd.mean()*100:+.3f} pp (sd {dd.std()*100:.3f}, n={len(dd)})")
    print(f"  Streak (DROP al mese t-1, p=6.5% della lista): falsi 'freschi' medi per mese "
          f"{np.mean(false_fresh):.2f} su {np.mean(true_fresh_total):.1f} freschi veri")


if __name__ == "__main__":
    sealed_experiment()
    singles_experiment()
