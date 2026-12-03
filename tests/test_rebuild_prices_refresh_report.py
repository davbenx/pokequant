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
