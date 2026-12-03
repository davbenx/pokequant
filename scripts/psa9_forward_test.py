#!/usr/bin/env python3
"""
scripts/psa9_forward_test.py — Registro del test forward PSA 9 (regole in
poke_quant/validation/psa9_forward_test.py, pre-registrate il 2026-12-03).

Uso mensile:
    python scripts/psa9_forward_test.py candidates
        # carte idonee del mese con prezzo massimo (costo totale incl. spedizione)
    python scripts/psa9_forward_test.py attempt kabutops_9 --ask 140 --notes "Cardmarket, 2 offerte"
        # controllata ma NON comprabile sotto il massimo (va sempre registrata)
    python scripts/psa9_forward_test.py buy kabutops_9 --cost 104.50
        # comprata: costo TOTALE pagato (prezzo + spedizione + fee)
    python scripts/psa9_forward_test.py sell kabutops_9 --net 131.00
        # venduta: NETTO incassato (dopo fee e spedizione)
    python scripts/psa9_forward_test.py report

Il log e' data_cache/psa9_forward_log.csv (solo aggiunte). Committalo dopo
ogni modifica, cosi' la storia git fa da prova delle date.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_quant.validation import psa9_forward_test as ft

CACHE = Path(__file__).resolve().parent.parent / "data_cache" / "precomputed_dashboard_data.json"


def _candidates():
    data = json.loads(CACHE.read_text())
    return {r["item_id"]: r for r in ft.eligible_candidates(data)}, data.get("latest_date_singles")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("candidates")
    a = sub.add_parser("attempt"); a.add_argument("item_id"); a.add_argument("--ask", type=float, required=True)
    b = sub.add_parser("buy"); b.add_argument("item_id"); b.add_argument("--cost", type=float, required=True)
    s = sub.add_parser("sell"); s.add_argument("item_id"); s.add_argument("--net", type=float, required=True)
    for sp in (a, b, s):
        sp.add_argument("--date", default=str(date.today())); sp.add_argument("--notes", default="")
    r = sub.add_parser("report"); r.add_argument("--benchmark", type=float, default=None,
                                                 help="rendimento medio del benchmark ombra, se gia' calcolato")
    args = p.parse_args(argv)
    log = ft.load_log()

    if args.cmd == "candidates":
        cands, asof = _candidates()
        held = set(ft.open_positions(log)["item_id"])
        print(f"Segnali al {asof} - PSA 9 tra {ft.MIN_PRICE_EUR:.0f} e {ft.MAX_PRICE_EUR:.0f} EUR "
              f"({len(held)}/{ft.MAX_OPEN_POSITIONS} posizioni aperte)")
        stop = ft.stop_reason(log)
        if stop:
            print(f"TEST FERMATO: {stop}")
        for k, c in cands.items():
            mark = " (gia' in portafoglio)" if k in held else ""
            print(f"  {k:30s} {c['name']} ({c.get('set_name','')}): dashboard {c['current_price_eur']:.2f} | "
                  f"MASSIMO costo totale {c['max_edge_price_eur']:.2f}{mark}")
        if not cands:
            print("  nessuna carta idonea questo mese")
        return 0

    if args.cmd in ("attempt", "buy"):
        cands, _ = _candidates()
        c = cands.get(args.item_id)
        if c is None:
            print(f"{args.item_id} non e' tra le carte idonee di questo mese (regola 1): non registrato.")
            return 1
        amount = args.ask if args.cmd == "attempt" else args.cost
        if args.cmd == "buy":
            why = ft.check_buy_allowed(log, args.item_id, amount, float(c["max_edge_price_eur"]))
            if why:
                print(f"Acquisto NON conforme: {why}")
                return 1
        ft.append_log(dict(date=args.date, action=args.cmd, item_id=args.item_id, amount_eur=amount,
                           dashboard_price_eur=c["current_price_eur"], max_edge_price_eur=c["max_edge_price_eur"],
                           notes=args.notes))
        print(f"Registrato {args.cmd} {args.item_id} {amount:.2f} EUR")
        return 0

    if args.cmd == "sell":
        if args.item_id not in set(ft.open_positions(log)["item_id"]):
            print(f"{args.item_id} non e' una posizione aperta del test.")
            return 1
        ft.append_log(dict(date=args.date, action="sell", item_id=args.item_id, amount_eur=args.net, notes=args.notes))
        print(f"Registrata vendita {args.item_id} netto {args.net:.2f} EUR")
        return 0

    res = ft.evaluate(log, benchmark_mean_return=args.benchmark)
    print(f"Test forward PSA 9 (pre-registrato {ft.PREREGISTERED_ON})")
    print(f"  posizioni aperte: {len(ft.open_positions(log))} | trade chiusi: {res['closed_trades']}/{ft.MIN_CLOSED_TRADES}")
    print(f"  tasso di riempimento: {res['fill_rate']:.0%} su {res['checks']} controlli" if res["checks"] else
          "  tasso di riempimento: nessun controllo registrato")
    if res["closed_trades"]:
        lo, hi = res["ci90"]
        print(f"  rendimento netto medio per trade: {res['mean_return']*100:+.1f}% [IC90 {lo*100:+.1f}%, {hi*100:+.1f}%]")
    print(f"  ESITO: {res['verdict']}" + (f" - {res['stop']}" if res["stop"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
