#!/usr/bin/env python3
"""
scripts/rebuild_prices_with_real_fx.py — Ricostruisce historical_prices.csv e i
pannelli graded-singles usando il tasso EUR/USD storico REALE (data_cache/eur_usd_fx.csv,
Twelve Data) invece della costante fissa DEFAULT_EUR_USD=1.08 usata finora per ogni
conversione USD->EUR su tutto il periodo 2021-2026.

Rifà lo stesso fetch da PriceCharting già usato per costruire i pannelli attuali
(stesso metodo compliant, stessi item_id) — non introduce fonti nuove, corregge solo
la conversione valutaria applicata ai dati già raccolti.

Stampa un confronto vecchio-vs-nuovo sull'ultimo mese per quantificare l'impatto.
"""

import datetime
import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_quant.data.storage import load_metadata, load_price_matrix, save_price_matrix, ensure_cache_dir
from poke_quant.data.price_fetcher import fetch_pricecharting_series
from poke_quant.data.fx_rates import load_eur_usd_series, update_eur_usd_from_ecb, assert_fx_fresh

ROOT = Path(__file__).resolve().parent.parent
REFRESH_REPORT_PATH = ROOT / "data_cache" / "price_refresh_report.json"
# Oltre questa quota di asset non aggiornati la run e' considerata fallita:
# il segnale verrebbe calcolato su una parte troppo ampia di prezzi vecchi.
MAX_STALE_FRACTION = 0.20


def write_refresh_report(attempted: int, failed_ids: list, early_stop: bool) -> dict:
    """Salva l'elenco degli asset NON aggiornati in questa run.

    Per quegli asset resta in cache lo storico precedente (e per i sealed il
    ffill lo estende al mese corrente): senza questo report il prezzo vecchio
    sembrerebbe fresco. Letto da run_monthly_production_signal.py per marcarli
    nel messaggio e per decidere se la run va considerata fallita.
    """
    report = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "attempted": attempted,
        "updated": attempted - len(failed_ids),
        "failed": len(failed_ids),
        "stale_fraction": round(len(failed_ids) / attempted, 4) if attempted else 0.0,
        "early_stop": early_stop,
        "failed_item_ids": sorted(failed_ids),
    }
    REFRESH_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFRESH_REPORT_PATH.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def carry_forward_last_month(df: pd.DataFrame, item_ids, previously_failed=frozenset()) -> list:
    """Per gli asset NON aggiornati in questa run, riporta l'ultimo prezzo noto
    SOLO sull'ultima riga del pannello e solo se manca esattamente quel mese
    (mai piu' di 1 mese, mai su buchi storici interni, mai se l'asset era gia'
    non aggiornato nella run precedente). Modifica df in place; ritorna gli id
    riportati.

    Motivazione (esperimento 2026-12-03 sullo storico reale, staleness casuale
    al 6,5% e al 20% degli asset, 10 seed x 65 mesi): i pannelli singole NON
    sono ffillati, quindi un asset non aggiornato spariva dalla regressione e
    dalle liste del mese. Rispetto alla verita' la lista BUY concordava al
    86,5% (6,5%) / 67% (20%) e il rendimento forward 3m perdeva 0,20 / 1,06 pp;
    riportando l'ultimo prezzo: 94,8% / 88% e -0,03 / -0,16 pp. In piu',
    sparire per un mese spezzava lo streak di freschezza e faceva riapparire
    come "fresche" ~0,6 carte/mese gia' nel quantile da tempo. Escluderle
    dalla lista BUY tenendole nel fit e' risultato peggio (87,8% / 68%).
    Il prezzo riportato viene sovrascritto alla run successiva riuscita
    (la serie scaricata sostituisce interamente quella in cache).
    """
    if df is None or len(df.index) < 2:
        return []
    last, prev = df.index[-1], df.index[-2]
    carried = []
    for item_id in item_ids:
        if item_id in previously_failed or item_id not in df.columns:
            continue
        if pd.isna(df.at[last, item_id]) and pd.notna(df.at[prev, item_id]):
            df.at[last, item_id] = df.at[prev, item_id]
            carried.append(item_id)
    return carried


def main():
    metadata = load_metadata() or {}
    try:
        update_eur_usd_from_ecb()
    except Exception as exc:
        print(f"[ATTENZIONE] cambio BCE non aggiornato: {exc}")
    eur_usd = load_eur_usd_series()
    if eur_usd is None:
        print("data_cache/eur_usd_fx.csv non trovato. Interrotto.")
        return
    assert_fx_fresh(eur_usd)
    print(f"Tasso EUR/USD reale caricato: {len(eur_usd)} mesi ({eur_usd.index[0].strftime('%Y-%m')} -> "
          f"{eur_usd.index[-1].strftime('%Y-%m')})")

    previous_report = {}
    try:
        previous_report = json.loads(REFRESH_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    previously_failed = frozenset(previous_report.get("failed_item_ids", []))

    old_sealed_df = load_price_matrix("historical_prices.csv")
    old_grade9_df = load_price_matrix("historical_prices_graded_singles_grade9.csv")
    old_raw_singles_df = load_price_matrix("historical_prices_graded_singles_raw.csv")

    # Inizializza con i dati già presenti in cache per non perdere lo storico
    # se singole chiamate di rete falliscono o vanno in 429/Cloudflare.
    combined_series = {col: old_sealed_df[col].dropna() for col in old_sealed_df.columns} if old_sealed_df is not None else {}
    grade9_series = {col: old_grade9_df[col].dropna() for col in old_grade9_df.columns} if old_grade9_df is not None else {}
    raw_singles_series = {col: old_raw_singles_df[col].dropna() for col in old_raw_singles_df.columns} if old_raw_singles_df is not None else {}

    # Aggiorna solo gli asset: se l'asset ha già dati recenti e non è richiesto un full refresh,
    # evita di riscaricare indiscriminatamente 3.000+ asset da zero ad ogni run.
    print(f"Aggiornamento serie prezzi per {len(metadata)} asset censiti...")
    n_updated = 0
    consecutive_failures = 0
    failed_ids = []
    early_stop = False
    processed = set()
    fetchable = [(i, inf) for i, inf in metadata.items() if inf.get("game_slug") and inf.get("item_slug")]

    for idx, (item_id, info) in enumerate(metadata.items(), 1):
        game_slug, item_slug = info.get("game_slug"), info.get("item_slug")
        if not game_slug or not item_slug:
            continue

        # Se abbiamo già dati storici e siamo in un blocco consecutivo di rete (es. Cloudflare 403/429),
        # ci fermiamo per non bloccare il workflow per 2 ore inutilmente.
        if consecutive_failures >= 15:
            print(f"  [ATTENZIONE] Rilevati {consecutive_failures} fallimenti consecutivi di rete (Cloudflare/Rate Limit). "
                  f"Stop fetch anticipato: mantengo i dati in cache per gli asset rimanenti.")
            early_stop = True
            failed_ids.extend(i for i, _ in fetchable if i not in processed)
            break

        processed.add(item_id)

        # fetch_pricecharting_series ritenta gia' da solo i 429/5xx con backoff.
        try:
            result = fetch_pricecharting_series(game_slug, item_slug, eur_usd_series=eur_usd)
        except Exception:
            result = None

        if not result:
            consecutive_failures += 1
            failed_ids.append(item_id)
            continue

        consecutive_failures = 0
        n_updated += 1

        if "raw" in result and not result["raw"].empty:
            combined_series[item_id] = result["raw"]
            if info.get("type") == "single":
                raw_singles_series[item_id] = result["raw"]
        if info.get("type") == "single" and "graded" in result and not result["graded"].empty:
            grade9_series[item_id] = result["graded"]

        if idx % 100 == 0:
            print(f"  Progresso fetch: {idx}/{len(metadata)} ({n_updated} aggiornati)")

    if combined_series:
        new_combined_df = pd.DataFrame(combined_series).sort_index().ffill()
        save_price_matrix(new_combined_df, "historical_prices.csv")
    else:
        new_combined_df = old_sealed_df

    failed_singles = [i for i in failed_ids if metadata.get(i, {}).get("type") == "single"]
    if grade9_series:
        new_grade9_df = pd.DataFrame(grade9_series).sort_index()
        carried = carry_forward_last_month(new_grade9_df, failed_singles, previously_failed)
        if carried:
            print(f"  Singole non aggiornate con ultimo prezzo riportato di 1 mese (grade9): {len(carried)}")
        save_price_matrix(new_grade9_df, "historical_prices_graded_singles_grade9.csv")
    else:
        new_grade9_df = old_grade9_df

    if raw_singles_series:
        new_raw_singles_df = pd.DataFrame(raw_singles_series).sort_index()
        carry_forward_last_month(new_raw_singles_df, failed_singles, previously_failed)
        save_price_matrix(new_raw_singles_df, "historical_prices_graded_singles_raw.csv")
    else:
        new_raw_singles_df = old_raw_singles_df

    report = write_refresh_report(len(fetchable), failed_ids, early_stop)
    print(f"\nAsset non aggiornati in questa run: {report['failed']}/{report['attempted']} "
          f"({report['stale_fraction']:.1%}){' - STOP ANTICIPATO' if early_stop else ''} -> {REFRESH_REPORT_PATH.name}")

    print(f"\nAggiornato historical_prices.csv: {new_combined_df.shape[0]} mesi x {new_combined_df.shape[1]} asset")
    if new_grade9_df is not None:
        print(f"Aggiornato graded_singles_grade9.csv: {new_grade9_df.shape[0]} mesi x {new_grade9_df.shape[1]} carte")
    new_sealed_df = new_combined_df

    if old_sealed_df is not None and new_sealed_df is not None and not new_sealed_df.empty:
        common_cols = [c for c in new_sealed_df.columns if c in old_sealed_df.columns]
        last_date = new_sealed_df.index[-1]
        if last_date in old_sealed_df.index and common_cols:
            deltas = ((new_sealed_df.loc[last_date, common_cols] - old_sealed_df.loc[last_date, common_cols])
                      / old_sealed_df.loc[last_date, common_cols].replace(0, pd.NA)) * 100.0
            deltas = deltas.dropna().sort_values()
            if not deltas.empty:
                print(f"\nImpatto sul prezzo dell'ultimo mese ({last_date.strftime('%Y-%m')}):")
                print(f"  Delta minimo:  {deltas.iloc[0]:+.2f}% ({deltas.index[0]})")
                print(f"  Delta mediano: {deltas.median():+.2f}%")
                print(f"  Delta massimo: {deltas.iloc[-1]:+.2f}% ({deltas.index[-1]})")

    if early_stop or report["stale_fraction"] > MAX_STALE_FRACTION:
        print(f"[ERRORE] Troppi asset non aggiornati ({report['stale_fraction']:.1%}, soglia {MAX_STALE_FRACTION:.0%}"
              f"{', stop anticipato' if early_stop else ''}): segnale non affidabile.")
        sys.exit(1)


if __name__ == "__main__":
    main()
