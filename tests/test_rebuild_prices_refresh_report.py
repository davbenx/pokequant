"""
tests/test_rebuild_prices_refresh_report.py — rebuild_prices_with_real_fx.py
deve dichiarare quali asset NON sono stati aggiornati (prima: prezzo vecchio
mantenuto in silenzio e, per i sealed, esteso al mese corrente dal ffill) e
fallire solo se la quota supera la soglia. Nessuna rete, nessun file reale.
"""

import json

import pandas as pd
import pytest

import scripts.rebuild_prices_with_real_fx as rb


def _setup(monkeypatch, tmp_path, n_items: int, failing: set):
    meta = {f"it{i}": {"game_slug": "g", "item_slug": f"s{i}", "type": "sealed"} for i in range(n_items)}
    idx = pd.to_datetime(["2026-10-01", "2026-11-01"])
    old = pd.DataFrame({k: [1.0, 2.0] for k in meta}, index=idx)
    new_series = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2026-10-01", "2026-11-01", "2026-12-01"]))

    monkeypatch.setattr(rb, "load_metadata", lambda: meta)
    monkeypatch.setattr(rb, "load_eur_usd_series", lambda: pd.Series([1.1], index=idx[:1]))
    monkeypatch.setattr(rb, "update_eur_usd_from_ecb", lambda: None)  # niente rete nei test
    monkeypatch.setattr(rb, "assert_fx_fresh", lambda s: None)
    monkeypatch.setattr(rb, "load_price_matrix", lambda name="historical_prices.csv": old.copy())
    saved = {}
    monkeypatch.setattr(rb, "save_price_matrix", lambda df, name: saved.__setitem__(name, df))
    monkeypatch.setattr(rb, "fetch_pricecharting_series",
                        lambda g, s, eur_usd_series=None: {} if s in failing else {"raw": new_series})
    monkeypatch.setattr(rb, "REFRESH_REPORT_PATH", tmp_path / "report.json")
    return saved


def test_report_lists_failed_items_and_run_passes_under_threshold(monkeypatch, tmp_path):
    saved = _setup(monkeypatch, tmp_path, 20, {"s3", "s7"})
    rb.main()  # 10% < 20%: nessun SystemExit
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["attempted"] == 20 and rep["failed"] == 2 and rep["updated"] == 18
    assert rep["failed_item_ids"] == ["it3", "it7"]
    assert rep["early_stop"] is False
    # gli asset falliti mantengono lo storico precedente (non vengono persi)
    assert "it3" in saved["historical_prices.csv"].columns


def test_run_fails_when_stale_fraction_exceeds_threshold(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, 10, {"s0", "s1", "s5"})  # 30%
    with pytest.raises(SystemExit) as e:
        rb.main()
    assert e.value.code == 1


def test_early_stop_counts_all_unprocessed_items_as_stale(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, 40, {f"s{i}" for i in range(40)})
    with pytest.raises(SystemExit):
        rb.main()
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["early_stop"] is True
    assert rep["failed"] == 40 and len(set(rep["failed_item_ids"])) == 40


# --- singole non aggiornate: ultimo prezzo riportato di 1 solo mese ----------------

def test_carry_forward_only_last_row_and_only_one_month():
    idx = pd.to_datetime(["2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01"])
    df = pd.DataFrame({
        "stale": [1.0, None, 3.0, None],      # buco storico interno: NON va toccato
        "two_months": [1.0, 2.0, None, None],  # manca da 2 mesi: NON si inventa
        "was_stale": [1.0, 2.0, 3.0, None],    # gia' non aggiornato la run scorsa
        "fresh": [1.0, 2.0, 3.0, 4.0],
    }, index=idx)
    carried = rb.carry_forward_last_month(df, ["stale", "two_months", "was_stale", "fresh"],
                                          previously_failed=frozenset({"was_stale"}))
    assert carried == ["stale"]
    assert df.at[idx[-1], "stale"] == 3.0
    assert pd.isna(df.at[idx[1], "stale"])
    assert pd.isna(df.at[idx[-1], "two_months"])
    assert pd.isna(df.at[idx[-1], "was_stale"])
    assert df.at[idx[-1], "fresh"] == 4.0


def test_rebuild_carries_failed_single_into_current_month(monkeypatch, tmp_path):
    meta = {"ok": {"game_slug": "g", "item_slug": "ok", "type": "single"},
            "ko": {"game_slug": "g", "item_slug": "ko", "type": "single"}}
    old_idx = pd.to_datetime(["2026-10-01", "2026-11-01"])
    old = pd.DataFrame({"ok": [1.0, 2.0], "ko": [5.0, 6.0]}, index=old_idx)
    fresh = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2026-10-01", "2026-11-01", "2026-12-01"]))
    monkeypatch.setattr(rb, "load_metadata", lambda: meta)
    monkeypatch.setattr(rb, "load_eur_usd_series", lambda: pd.Series([1.1], index=old_idx[:1]))
    monkeypatch.setattr(rb, "update_eur_usd_from_ecb", lambda: None)  # niente rete nei test
    monkeypatch.setattr(rb, "assert_fx_fresh", lambda s: None)
    monkeypatch.setattr(rb, "load_price_matrix", lambda name="historical_prices.csv": old.copy())
    saved = {}
    monkeypatch.setattr(rb, "save_price_matrix", lambda df, name: saved.__setitem__(name, df))
    monkeypatch.setattr(rb, "fetch_pricecharting_series",
                        lambda g, s, eur_usd_series=None: {} if s == "ko" else {"raw": fresh, "graded": fresh})
    monkeypatch.setattr(rb, "REFRESH_REPORT_PATH", tmp_path / "report.json")
    with pytest.raises(SystemExit):  # 1/2 = 50% non aggiornati: oltre soglia, ma il pannello e' scritto
        rb.main()
    g9 = saved["historical_prices_graded_singles_grade9.csv"]
    assert g9.at[pd.Timestamp("2026-12-01"), "ko"] == 6.0
