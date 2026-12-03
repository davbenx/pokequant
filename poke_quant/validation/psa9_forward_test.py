"""
poke_quant/validation/psa9_forward_test.py — Test FORWARD pre-registrato di una
piccola quota in PSA 9 scelte dal modello (ScarcityValueFactorStrategy).

PRE-REGISTRAZIONE (scritta e committata il 2026-12-03 PRIMA di qualsiasi
acquisto; le regole sotto non si cambiano dopo aver visto i risultati - se
servono modifiche, si apre un NUOVO test con nuova data):

Perche' un test forward e non un altro backtest:
  - il backtest con 1-2 slab per acquisto non e' validato (DSR 0,06,
    scripts/strategy_realism_review.py), ma l'edge lordo per carta esiste
    (sopravvive a ingresso t+1/t+2, non dipende dai prezzi stantii);
  - la domanda vera non e' nei dati: si compra davvero sotto il prezzo
    massimo? (unica osservazione finora: Raichu #14, ask +114% sul prezzo
    dashboard) e si rivende a quanto, in quanto tempo?
  - i dati forward sono fuori campione: non entrano nel registro dei trial.

Regole:
  1. Universo: righe BUY di produzione con target PSA 9 (non PSA 10), prezzo
     dashboard tra MIN_PRICE_EUR e MAX_PRICE_EUR. Fascia 40-150 fissata
     prima; la fascia 40-80 (+6,9%) era un risultato post-hoc e NON e' usata.
  2. Quota: al massimo MAX_OPEN_POSITIONS carte aperte, 1 copia per carta,
     al massimo MAX_SLEEVE_PCT del capitale investibile totale.
  3. Ingresso: compra SOLO se il costo totale (prezzo + spedizione + fee)
     e' <= max_edge_price_eur della dashboard nel mese. Ogni carta idonea
     controllata e non comprabile va registrata come "attempt" (serve il
     tasso di riempimento: senza, il test misura solo i casi fortunati).
  4. Uscita: vendita dopo HOLD_MONTHS mesi; prima solo se la carta passa tra
     le uscite/avoid E sono passati almeno MIN_HOLD_MONTHS mesi. Il prezzo
     registrato e' il NETTO incassato (dopo fee piattaforma e spedizione).
  5. Benchmark ombra (calcolato a posteriori dalla storia git di
     data_cache/precomputed_dashboard_data.json, che conserva i segnali di
     ogni mese): stesso numero di mesi di detenzione su TUTTE le PSA 9 della
     stessa fascia di prezzo nel pannello grade9 -> l'edge e' la differenza.
Valutazione (dopo >= MIN_CLOSED_TRADES trade chiusi):
  SUPERATO se rendimento netto medio per trade > 0 con limite inferiore
  dell'intervallo bootstrap 90% > 0 E rendimento medio > benchmark ombra.
Stop anticipato (niente nuovi acquisti):
  - tasso di riempimento < MIN_FILL_RATE dopo almeno MIN_ATTEMPTS_FOR_FILL
    controlli: i prezzi del modello non sono comprabili, il test e' chiuso
    come NON ESEGUIBILE;
  - perdita realizzata cumulata > MAX_REALIZED_LOSS_PCT del capitale
    investito nella quota.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

PREREGISTERED_ON = "2026-12-03"
MIN_PRICE_EUR = 40.0
MAX_PRICE_EUR = 150.0
MAX_OPEN_POSITIONS = 10
MAX_SLEEVE_PCT = 0.10
HOLD_MONTHS = 12
MIN_HOLD_MONTHS = 6
MIN_CLOSED_TRADES = 20
MIN_FILL_RATE = 0.30
MIN_ATTEMPTS_FOR_FILL = 15
MAX_REALIZED_LOSS_PCT = 0.25
BOOTSTRAP_SAMPLES = 10000

LOG_COLUMNS = ["date", "action", "item_id", "amount_eur", "dashboard_price_eur",
               "max_edge_price_eur", "notes"]
# action: "attempt" (idonea, non comprabile <= max), "buy" (amount = costo
# totale pagato), "sell" (amount = netto incassato)


def default_log_path() -> Path:
    from poke_quant.data.storage import ensure_cache_dir
    return Path(ensure_cache_dir()) / "psa9_forward_log.csv"


def eligible_candidates(precomputed: Dict) -> List[Dict]:
    """Regola 1: righe BUY di produzione PSA 9 nella fascia di prezzo."""
    rows = precomputed.get("singles_signals", {}).get("production", {}).get("buy_rows", [])
    out = []
    for r in rows:
        price = r.get("current_price_eur")
        if r.get("is_target_psa10") or price is None:
            continue
        if MIN_PRICE_EUR <= float(price) <= MAX_PRICE_EUR:
            out.append(r)
    return out


def load_log(path: Optional[Path] = None) -> pd.DataFrame:
    path = Path(path) if path else default_log_path()
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(path)


def append_log(row: Dict, path: Optional[Path] = None) -> None:
    path = Path(path) if path else default_log_path()
    df = load_log(path)
    df = pd.concat([df, pd.DataFrame([{c: row.get(c) for c in LOG_COLUMNS}])], ignore_index=True)
    df.to_csv(path, index=False)


def open_positions(log: pd.DataFrame) -> pd.DataFrame:
    buys = log[log["action"] == "buy"]
    sold = set(log.loc[log["action"] == "sell", "item_id"])
    return buys[~buys["item_id"].isin(sold)]


def check_buy_allowed(log: pd.DataFrame, item_id: str, total_cost: float, max_edge: float) -> Optional[str]:
    """None se l'acquisto rispetta le regole, altrimenti il motivo del rifiuto."""
    if total_cost > max_edge:
        return f"costo totale {total_cost:.2f} > massimo {max_edge:.2f} (regola 3): registralo come attempt"
    op = open_positions(log)
    if item_id in set(op["item_id"]):
        return "carta gia' in portafoglio (1 copia per carta)"
    if len(op) >= MAX_OPEN_POSITIONS:
        return f"gia' {MAX_OPEN_POSITIONS} posizioni aperte"
    stop = stop_reason(log)
    if stop:
        return f"test fermato: {stop}"
    return None


def closed_trades(log: pd.DataFrame) -> pd.DataFrame:
    buys = log[log["action"] == "buy"].drop_duplicates("item_id", keep="first").set_index("item_id")
    sells = log[log["action"] == "sell"].drop_duplicates("item_id", keep="first").set_index("item_id")
    common = buys.index.intersection(sells.index)
    if not len(common):
        return pd.DataFrame(columns=["buy_date", "sell_date", "cost", "proceeds", "net_return"])
    out = pd.DataFrame({
        "buy_date": buys.loc[common, "date"], "sell_date": sells.loc[common, "date"],
        "cost": buys.loc[common, "amount_eur"].astype(float),
        "proceeds": sells.loc[common, "amount_eur"].astype(float),
    })
    out["net_return"] = out["proceeds"] / out["cost"] - 1
    return out


def fill_rate(log: pd.DataFrame) -> tuple[float, int]:
    n_buy = int((log["action"] == "buy").sum())
    n_att = int((log["action"] == "attempt").sum())
    total = n_buy + n_att
    return (n_buy / total if total else float("nan")), total


def stop_reason(log: pd.DataFrame) -> Optional[str]:
    fr, total = fill_rate(log)
    if total >= MIN_ATTEMPTS_FOR_FILL and fr < MIN_FILL_RATE:
        return f"tasso di riempimento {fr:.0%} < {MIN_FILL_RATE:.0%} su {total} controlli: NON ESEGUIBILE"
    ct = closed_trades(log)
    invested = float(log.loc[log["action"] == "buy", "amount_eur"].astype(float).sum())
    loss = float((ct["cost"] - ct["proceeds"]).sum()) if len(ct) else 0.0
    if invested > 0 and loss > MAX_REALIZED_LOSS_PCT * invested:
        return f"perdita realizzata {loss:.0f} EUR > {MAX_REALIZED_LOSS_PCT:.0%} del capitale investito"
    return None


def evaluate(log: pd.DataFrame, benchmark_mean_return: Optional[float] = None, seed: int = 0) -> Dict:
    ct = closed_trades(log)
    fr, total = fill_rate(log)
    res = {"closed_trades": len(ct), "fill_rate": fr, "checks": total, "stop": stop_reason(log),
           "mean_return": float("nan"), "ci90": (float("nan"), float("nan")), "verdict": "IN CORSO"}
    if len(ct):
        r = ct["net_return"].to_numpy()
        res["mean_return"] = float(r.mean())
        rng = np.random.default_rng(seed)
        boots = rng.choice(r, size=(BOOTSTRAP_SAMPLES, len(r)), replace=True).mean(axis=1)
        res["ci90"] = (float(np.percentile(boots, 5)), float(np.percentile(boots, 95)))
    if res["stop"]:
        res["verdict"] = "FERMATO"
    elif len(ct) >= MIN_CLOSED_TRADES:
        beats = benchmark_mean_return is None or res["mean_return"] > benchmark_mean_return
        ok = res["mean_return"] > 0 and res["ci90"][0] > 0 and beats
        res["verdict"] = "SUPERATO" if ok else "NON SUPERATO"
        if benchmark_mean_return is None:
            res["verdict"] += " (benchmark ombra da calcolare)"
    return res
