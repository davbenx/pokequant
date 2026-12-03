import pandas as pd

from poke_quant.validation import psa9_forward_test as ft


def _row(item, price, maxp, psa10=False):
    return {"item_id": item, "name": item, "current_price_eur": price, "max_edge_price_eur": maxp,
            "is_target_psa10": psa10}


def test_eligible_candidates_price_band_and_psa9_only():
    data = {"singles_signals": {"production": {"buy_rows": [
        _row("cheap", 20, 25), _row("ok", 100, 110), _row("pricey", 400, 420), _row("ten", 90, 95, psa10=True)]}}}
    assert [r["item_id"] for r in ft.eligible_candidates(data)] == ["ok"]


def _log(rows):
    return pd.DataFrame([{c: r.get(c) for c in ft.LOG_COLUMNS} for r in rows], columns=ft.LOG_COLUMNS)


def test_buy_rules():
    log = _log([])
    assert ft.check_buy_allowed(log, "a", 120, 110) is not None  # sopra il massimo
    assert ft.check_buy_allowed(log, "a", 100, 110) is None
    log = _log([dict(action="buy", item_id="a", amount_eur=100)])
    assert "gia'" in ft.check_buy_allowed(log, "a", 100, 110)
    full = _log([dict(action="buy", item_id=f"c{i}", amount_eur=50) for i in range(ft.MAX_OPEN_POSITIONS)])
    assert ft.check_buy_allowed(full, "new", 50, 60) is not None


def test_fill_rate_stop():
    rows = [dict(action="attempt", item_id=f"x{i}", amount_eur=200) for i in range(12)]
    rows += [dict(action="buy", item_id=f"b{i}", amount_eur=50) for i in range(3)]
    log = _log(rows)
    assert ft.stop_reason(log) and "NON ESEGUIBILE" in ft.stop_reason(log)
    assert ft.evaluate(log)["verdict"] == "FERMATO"


def test_evaluation_verdicts():
    rows = []
    for i in range(ft.MIN_CLOSED_TRADES):
        rows.append(dict(action="buy", item_id=f"c{i}", amount_eur=100))
        rows.append(dict(action="sell", item_id=f"c{i}", amount_eur=115 + (i % 3)))
    log = _log(rows)
    res = ft.evaluate(log, benchmark_mean_return=0.05)
    assert res["closed_trades"] == ft.MIN_CLOSED_TRADES and res["ci90"][0] > 0
    assert res["verdict"] == "SUPERATO"
    assert ft.evaluate(log, benchmark_mean_return=0.30)["verdict"] == "NON SUPERATO"
    assert ft.evaluate(log.iloc[:4])["verdict"] == "IN CORSO"


def test_append_and_load(tmp_path):
    p = tmp_path / "log.csv"
    ft.append_log(dict(date="2026-12-03", action="buy", item_id="a", amount_eur=100), p)
    ft.append_log(dict(date="2026-12-04", action="sell", item_id="a", amount_eur=90), p)
    ct = ft.closed_trades(ft.load_log(p))
    assert abs(ct.loc["a", "net_return"] + 0.10) < 1e-9
