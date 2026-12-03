"""Test per poke_quant/validation/realism.py e trial_registry.py."""
import numpy as np
import pandas as pd

from poke_quant.validation.realism import lo_adjusted_sharpe, deployed_capital_stats
from poke_quant.validation.trial_registry import n_trials, BASE_TRIALS_BEFORE_REGISTRY, TRIALS


def test_lo_sharpe_matches_sqrt12_for_iid_returns():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.01, 0.03, 5000))
    naive = r.mean() / r.std(ddof=1) * np.sqrt(12)
    assert abs(lo_adjusted_sharpe(r) - naive) < 0.1 * abs(naive)


def test_lo_sharpe_penalises_smoothed_returns():
    rng = np.random.default_rng(1)
    e = rng.normal(0.01, 0.03, 3000)
    smooth = pd.Series(pd.Series(e).rolling(3).mean().dropna().values)  # prezzi "smussati"
    naive = smooth.mean() / smooth.std(ddof=1) * np.sqrt(12)
    assert lo_adjusted_sharpe(smooth) < 0.75 * naive


def test_deployed_capital_return_ignores_idle_cash():
    idx = pd.date_range("2024-01-01", periods=4, freq="MS")
    # 9.000 EUR in cassa ferma, 1.000 investiti che rendono il 10% al mese
    inv = [1000.0, 1100.0, 1210.0, 1331.0]
    h = pd.DataFrame({"cash": 9000.0, "inventory_value": inv}, index=idx)
    h["nav"] = h["cash"] + h["inventory_value"]
    s = deployed_capital_stats(h)
    assert s["months_invested"] == 3
    assert abs(s["invested_cagr"] - (1.1 ** 12 - 1)) < 1e-6
    assert abs(s["avg_invested_pct"] - (h["inventory_value"] / h["nav"]).mean()) < 1e-12


def test_trial_registry_counts_base_plus_registered():
    assert n_trials() == BASE_TRIALS_BEFORE_REGISTRY + len(TRIALS)
    assert n_trials() >= 88


def test_deployed_capital_return_stays_finite_when_buying_from_cash():
    # Mese 1: tutto cassa; mese 2: acquisto con 7 EUR di spedizione -> NAV cala
    idx = pd.date_range("2024-01-01", periods=3, freq="MS")
    h = pd.DataFrame({"cash": [1000.0, 893.0, 893.0], "inventory_value": [0.0, 100.0, 110.0]}, index=idx)
    h["nav"] = h["cash"] + h["inventory_value"]
    s = deployed_capital_stats(h)
    assert np.isfinite(s["invested_cagr"])
    assert s["months_invested"] == 2


def test_invested_capital_split_ignores_idle_cash():
    """Una sleeve con ~90% di cassa ferma ha vol del NAV bassa ma rischio per
    euro investito alto: lo split non deve premiarla per la cassa."""
    import numpy as np
    import pandas as pd
    from poke_quant.engine.position_sizing import invested_capital_split, inverse_vol_split

    idx = pd.date_range("2021-01-01", periods=40, freq="MS")
    rng = np.random.default_rng(0)
    r = rng.normal(0.01, 0.06, len(idx))  # stessa vol per euro investito

    def hist(invested_frac):
        inv, cash, rows = 0.0, 10000.0, []
        for i, ri in enumerate(r):
            if i == 0:
                rows.append((cash, 0.0)); continue
            if inv == 0.0:
                inv, cash = 10000.0 * invested_frac, 10000.0 * (1 - invested_frac)
            else:
                inv *= 1 + ri
            rows.append((cash + inv, inv))
        return pd.DataFrame({"nav": [a for a, _ in rows], "cash": cash, "inventory_value": [b for _, b in rows]}, index=idx)

    full, mostly_cash = hist(0.9), hist(0.1)
    nav_split = inverse_vol_split(full["nav"].pct_change().std(), mostly_cash["nav"].pct_change().std())
    assert nav_split[1] > 0.8  # il vecchio metodo premiava la cassa
    w_a, w_b, va, vb = invested_capital_split(full, mostly_cash)
    assert abs(w_a - 0.5) < 0.05 and abs(va - vb) < 1e-9

    # nav_history serializzato (colonna portfolio_value) da' lo stesso risultato
    ser = mostly_cash.rename(columns={"inventory_value": "portfolio_value"})
    assert invested_capital_split(full, ser)[:2] == (w_a, w_b)
