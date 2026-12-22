"""Diagnóstico temporal 2: descarga en lote frente a valor a valor."""
import json, time, yfinance as yf, pandas as pd
from datetime import datetime, timezone
out = {"run_utc": datetime.now(timezone.utc).isoformat(), "yfinance": yf.__version__, "tests": {}}
def last(df, t):
    try:
        s = (df[t] if isinstance(df.columns, pd.MultiIndex) else df)["Close"]
        return {str(i)[:25]: (None if pd.isna(v) else round(float(v), 3)) for i, v in s.tail(3).items()}
    except Exception as e:
        return f"error {e}"
for name, group in {"mixto_US_EU": ["AAPL", "DG.PA", "SAP.DE", "CNA.L"],
                    "solo_EU": ["DG.PA", "SAP.DE", "CNA.L", "MC.PA"],
                    "solo_PA": ["DG.PA", "MC.PA", "AI.PA"]}.items():
    for threads in (True, False):
        try:
            df = yf.download(group, period="1y", interval="1d", group_by="ticker", auto_adjust=False,
                             actions=True, threads=threads, progress=False)
            out["tests"][f"{name}_threads{threads}"] = {t: last(df, t) for t in group}
        except Exception as e:
            out["tests"][f"{name}_threads{threads}"] = f"error {e}"
        time.sleep(2)
# lote grande como en producción: 200 valores mezclados
try:
    import urllib.request
    data = json.loads(urllib.request.urlopen("https://raw.githubusercontent.com/AntonVazquez/trading-bot-forward-test/main/fondo-pupitre/data/latest.json").read())
    tick = sorted(data["tickers"])[:200]
    df = yf.download(tick, period="1y", interval="1d", group_by="ticker", auto_adjust=False, actions=True,
                     threads=True, progress=False)
    eu = [t for t in tick if "." in t][:6]
    out["tests"]["lote200"] = {"index_tz": str(getattr(df.index, "tz", None)), "last_index": [str(i) for i in df.index[-3:]],
                               "eu": {t: last(df, t) for t in eu}}
except Exception as e:
    out["tests"]["lote200"] = f"error {e}"
try:
    h = yf.Ticker("DG.PA").history(period="1mo", interval="1d", auto_adjust=False, actions=True)
    out["tests"]["history_period1mo"] = {str(i)[:25]: round(float(c), 3) for i, c in h["Close"].tail(3).items()}
except Exception as e:
    out["tests"]["history_period1mo"] = f"error {e}"
open("fondo-pupitre/diag/resultado.json", "w").write(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
