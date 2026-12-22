# PokeQuant — Motore Quantitativo Istituzionale per Investimenti Pokémon TCG

Progetto autonomo e modulare per l'analisi quantitativa, la modellazione dei costi di attrito (commissioni, spedizioni, grading) e il backtesting di strategie di investimento nel mercato delle carte collezionabili e dei prodotti sigillati Pokémon.

Ispirato ai principi quantitativi istituzionali di `ApexConvex`:
- **Prezzi**: guida PriceCharting (vendite eBay USA) convertita in euro. Non sono prezzi Cardmarket.
- **Modellazione Rigorosa dell'Attrito**: commissioni reali (Cardmarket 5%, eBay 12.5%), spese di spedizione tracciata/assicurata, costi e tempi di fermo capitale del grading PSA.
- **Validazione Statistica Anti-Overfitting**: implementazione del Deflated Sharpe Ratio (DSR) e Probability of Backtest Overfitting (PBO / CSCV) di Bailey & López de Prado.
- **Interfaccia Interattiva**: dashboard Streamlit per la visualizzazione delle curve di NAV, drawdown, scanner di arbitraggio PSA e cataloghi live.

---

## Struttura del Progetto

```
/home/davide/Scrivania/PokeQuant/
├── app.py                              # Dashboard web interattiva (Streamlit + Plotly)
├── run_backtest_cli.py                 # Esecutore da terminale per benchmark veloci
├── pytest.ini                          # Configurazione suite di test
├── requirements.txt                    # Dipendenze Python
├── data_cache/                         # Cache locale dati storici (CSV e JSON)
│   ├── historical_prices.csv
│   └── items_metadata.json
├── poke_quant/
│   ├── config.py                       # Fee piattaforme, spedizioni, parametri grading
│   ├── data/
│   │   ├── catalog_fetcher.py          # API PokemonTCG.io (anagrafica, prezzi Cardmarket EUR)
│   │   ├── price_fetcher.py            # Parser serie storiche PriceCharting (prezzi reali)
│   │   └── storage.py                  # Gestore salvataggio/caricamento cache locale
│   ├── engine/
│   │   ├── friction.py                 # Calcolo commissioni, ricavo netto, EV grading
│   │   ├── portfolio.py                # Inventario fisico, cassa, posizioni e NAV
│   │   ├── backtester.py               # Motore di backtesting a eventi discreti
│   │   └── strategies/
│   │       ├── sealed_accumulator.py   # Strategia Booster Box (Out-of-Print cycle)
│   │       ├── chase_dip_buyer.py      # Strategia Singole Hype Cycle
│   │       └── grading_arbitrage.py    # Arbitraggio statistico Raw -> PSA 10
│   └── validation/
│       ├── metrics.py                  # CAGR, Sharpe, MaxDD, Calmar, Sortino, Ulcer
│       └── statistical_validation.py   # Deflated Sharpe Ratio (DSR), PBO via CSCV
└── tests/                              # Suite test automatizzati (pytest)
    ├── test_backtester.py
    ├── test_friction.py
    ├── test_metrics.py
    ├── test_portfolio.py
    └── test_statistical_validation.py
```

---

## Cosa è dimostrato e cosa no (audit 2026-12-22)

Costi realistici (acquisto +5% e vendita -10% sul prezzo guida, fee 5%, 8 € di spedizione), ingresso un mese dopo
il segnale, universo ricostruito mese per mese con i soli prezzi già noti, dicembre 2021 - dicembre 2026.

| Strategia | CAGR | Sharpe corretto (Lo) | Max Drawdown | CAGR fino al 2024 |
| :--- | :---: | :---: | :---: | :---: |
| Box, momentum 12m, uscita a -15% (**in uso**) | +34,9% | 0,79 | -21,8% | +7,7% |
| Box, momentum 12m, uscita a 0% (precedente) | +29,6% | 0,63 | -26,4% | +3,7% |
| Box, compra e tieni (mediana di 200 ordini casuali) | +34,3% | 0,92 | -24,5% | - |

- Il rendimento viene dal possedere box moderni nel rialzo del 2025, non dal momento di ingresso: i box con momentum
  positivo non hanno reso più degli altri (-0,3% a un mese, t -0,3).
- Singole (fattore scarsità): **non validate**, nessun capitale. Il vantaggio nasceva dall'universo scelto coi prezzi di oggi.
- I risultati storici precedenti (Sharpe 1,68-2,94, win rate 100%) sono superati.

Metodo e codice: `audit/`.

---

## Guida all'Uso

### 1. Eseguire la Suite di Test Automatizzati
```bash
./.venv/bin/pytest -v
```

### 2. Eseguire la Suite di 8 Test di Falsificazione
```bash
./.venv/bin/python poke_quant/falsification_suite.py
```

### 3. Eseguire l'Audit Quantitativo da Terminale (CLI)
```bash
./.venv/bin/python run_backtest_cli.py
```

### 4. Avviare la Dashboard Interattiva Streamlit
```bash
./.venv/bin/streamlit run app.py
```
L'interfaccia web si aprirà su `http://localhost:8501`.
