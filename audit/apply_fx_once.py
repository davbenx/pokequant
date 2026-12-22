"""Una tantum: aggiorna il cambio BCE e riconverte set-dic 2026 (px_eur = px_usd / 1,16174 -> cambio vero). La run mensile riscarica comunque tutto.
Dicembre usa il cambio del 3/12, giorno dello scarico dei prezzi."""
import sys,pathlib;sys.path.insert(0,str(pathlib.Path(__file__).parents[1]))
import pandas as pd
from poke_quant.data.fx_rates import update_eur_usd_from_ecb
from poke_quant.data.storage import load_price_matrix,save_price_matrix
fx=update_eur_usd_from_ecb();print(fx.tail(6));use=fx.copy();use['2026-12-01']=1.0827
for f in('historical_prices.csv','historical_prices_graded_singles_grade9.csv','historical_prices_graded_singles_raw.csv'):
    d=load_price_matrix(f)
    for m in('2026-09-01','2026-10-01','2026-11-01','2026-12-01'):d.loc[m]=(d.loc[m]*1.16174/use[m]).round(2)
    save_price_matrix(d,f)
