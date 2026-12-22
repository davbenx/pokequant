"""Corregge set-dic 2026 (eur_usd_fx.csv fermo ad agosto). Chiusure mensili Alpha Vantage; dic = cambio al 1-3/12 (scarico prezzi 3/12)."""
import pandas as pd
OLD=1.16174;NEW={'2026-09-01':1.13280,'2026-10-01':1.11580,'2026-11-01':1.08810,'2026-12-01':1.08810}
def fix(D):
    D=D.copy()
    for d,r in NEW.items():
        if pd.Timestamp(d) in D.index:D.loc[d]=D.loc[d]*OLD/r
    return D
