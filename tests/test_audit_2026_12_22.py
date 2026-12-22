"""Regressioni dell'audit 2026-12-22."""
import pandas as pd
import pytest

from poke_quant.data import fx_rates
from poke_quant.engine.position_sizing import SINGLES_VALIDATED
from poke_quant.engine.backtester import Backtester
from poke_quant.engine.strategies import Signal
from poke_quant.signal_scanner import scan_signals, trailing_momentum
from scripts import generate_monthly_signal as gms


def test_stale_fx_blocks_the_signal():
    s = pd.Series([1.16], index=pd.to_datetime(["2026-08-01"]))
    with pytest.raises(RuntimeError):
        fx_rates.assert_fx_fresh(s, pd.Timestamp("2026-12-02"))
    fx_rates.assert_fx_fresh(s, pd.Timestamp("2026-09-02"))


def test_ecb_update_keeps_history_and_adds_months(tmp_path, monkeypatch):
    (tmp_path / fx_rates.FX_FILENAME).write_text("date,eur_usd\n2026-07-01,1.15\n2026-08-01,1.16\n")
    monkeypatch.setattr(fx_rates, "ensure_cache_dir", lambda: tmp_path)

    class Resp:
        text = "TIME_PERIOD,OBS_VALUE\n2026-08-31,1.1596\n2026-09-01,1.159\n2026-09-30,1.1355\n"
        def raise_for_status(self): pass
    monkeypatch.setattr(fx_rates.requests, "get", lambda *a, **k: Resp())
    out = fx_rates.update_eur_usd_from_ecb()
    assert out.round(4).tolist() == [1.15, 1.1596, 1.1355]
    assert fx_rates.load_eur_usd_series().index.is_unique


def _signals(monkeypatch, finals):
    idx = pd.date_range("2025-01-01", periods=13, freq="MS")
    prices = pd.DataFrame({k: [100.0] * 12 + [v] for k, v in finals.items()}, index=idx)
    meta = {k: {"type": "sealed", "name": k, "msrp": 100.0, "release_date": "2023-01-01", "franchise": "pokemon", "language": "en"} for k in finals}
    monkeypatch.setattr(gms, "load_metadata", lambda: meta)
    monkeypatch.setattr(gms, "load_price_matrix", lambda: prices)
    return {r["item_id"]: r for r in gms.compute_signal_rows()[0]}


def test_exit_only_below_threshold_and_price_cap_near_guide(monkeypatch):
    rows = _signals(monkeypatch, {"su": 120.0, "poco_giu": 90.0, "giu": 80.0})
    assert rows["su"]["signal"] == "BUY/HOLD"
    assert rows["poco_giu"]["signal"] == gms.HOLD_SIGNAL
    assert rows["giu"]["signal"] == "AVOID/SELL"
    assert rows["su"]["max_price_eur"] == pytest.approx(138.0)


def test_missing_slippage_is_not_free():
    class S:
        n = 0
        def generate_signals(self, d, p, m):
            self.n += 1
            a = {1: "BUY", 2: "SELL"}.get(self.n)
            return [Signal(action=a, item_id="x", item_name="x", item_type="sealed", quantity=1, target_price=100.0, reason="")] if a else []
    px = pd.DataFrame({"x": [100.0] * 3}, index=pd.date_range("2025-01-01", periods=3, freq="MS"))
    t = Backtester(S(), px, {"x": {}}, apply_liquidity_slippage=True).run().trades_df.iloc[0]
    assert t["fees_paid"] == pytest.approx(5 + 2 + 0.60)


def test_held_box_outside_universe_gets_exit_signal(monkeypatch):
    import poke_quant.signal_scanner as sc
    monkeypatch.setattr(sc, "load_user_holdings", lambda: [{"item_id": "h", "name": "H", "quantity": 1, "buy_date": "2025-01-01", "buy_price_unit": 100.0}])
    kw = dict(current_prices={"h": 80.0}, box_rows=[], singles_buy_rows=[], singles_avoid_rows=[])
    assert len(scan_signals(momentum={"h": -0.20}, **kw)["holdings_sell_signals"]) == 1
    assert scan_signals(momentum={"h": 0.90}, **kw)["holdings_sell_signals"] == []
    px = pd.DataFrame({"h": [100.0] * 12 + [80.0]}, index=pd.date_range("2025-01-01", periods=13, freq="MS"))
    assert trailing_momentum(px, ["h", "assente"]) == {"h": pytest.approx(-0.20)}


def test_unvalidated_singles_get_no_capital():
    import app
    app.get_box_singles_split.clear()
    assert not SINGLES_VALIDATED
    assert app.get_box_singles_split() == (1.0, 0.0)
