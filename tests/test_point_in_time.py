"""Test per poke_quant/data/point_in_time.py: l'idoneita' alla data t non usa prezzi successivi."""
import pandas as pd

from poke_quant.data.point_in_time import pit_sealed_eligible, sealed_candidate_pool, PointInTimeUniverse

IDX = pd.date_range("2020-01-01", periods=12, freq="MS")
META = {
    "modern": {"type": "sealed", "release_date": "2019-06-01", "franchise": "pokemon", "language": "en"},
    "vintage_ok": {"type": "sealed", "release_date": "2005-01-01", "msrp": 100.0, "franchise": "pokemon", "language": "en"},
    "jump_later": {"type": "sealed", "release_date": "2019-06-01", "franchise": "pokemon", "language": "en"},
    "future_release": {"type": "sealed", "release_date": "2020-10-01", "franchise": "pokemon", "language": "en"},
    "jp": {"type": "sealed", "release_date": "2019-06-01", "franchise": "pokemon", "language": "jp"},
}
PRICES = pd.DataFrame({
    "modern": [100.0] * 12,
    # vintage: 15x MSRP fino al mese 6, poi 40x -> idoneo prima, non dopo
    "vintage_ok": [1500.0] * 6 + [4000.0] * 6,
    # salto enorme al mese 9: affidabile prima, non dopo (il flag full-history lo escluderebbe sempre)
    "jump_later": [100.0] * 9 + [900.0] * 3,
    "future_release": [None] * 9 + [100.0] * 3,
    "jp": [100.0] * 12,
}, index=IDX)


def test_pool_excludes_filtered_languages_only():
    assert set(sealed_candidate_pool(META, PRICES)) == {"modern", "vintage_ok", "jump_later", "future_release"}


def test_eligibility_uses_only_past_prices():
    pool = sealed_candidate_pool(META, PRICES)
    early = pit_sealed_eligible(META, PRICES, IDX[6 - 1], pool)
    late = pit_sealed_eligible(META, PRICES, IDX[-1], pool)
    assert {"modern", "vintage_ok", "jump_later"} <= early and "future_release" not in early
    assert "vintage_ok" not in late and "jump_later" not in late and "modern" in late


class _Spy:
    def __init__(self):
        self.seen = None

    def generate_signals(self, d, portfolio, snap):
        self.seen = set(snap)
        return []


class _Pf:
    positions = {"jump_later": object()}


def test_wrapper_keeps_held_positions_visible():
    spy = _Spy()
    w = PointInTimeUniverse(spy, META, PRICES, sealed_candidate_pool(META, PRICES))
    snap = {k: {"current_price": 1.0} for k in META}
    w.generate_signals(str(IDX[-1].date()), _Pf(), snap)
    assert "jump_later" in spy.seen and "vintage_ok" not in spy.seen and "jp" not in spy.seen
