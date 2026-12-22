"""Diagnóstico temporal: ¿tiene Yahoo la sesión europea del 21/12/2026?"""
import json, yfinance as yf, pandas as pd
from datetime import datetime, timezone
out = {"run_utc": datetime.now(timezone.utc).isoformat(), "yfinance": yf.__version__, "tests": {}}
for t in ["DG.PA", "CNA.L", "SAP.DE", "SAN.MC", "DGE.L", "^STOXX50E", "^FCHI", "^GDAXI"]:
    r = {}
    try:
        d = yf.download(t, period="1mo", interval="1d", auto_adjust=False, progress=False)
        r["daily_download_last"] = [str(x.date()) for x in d.index[-4:]]
    except Exception as e:
        r["daily_download_err"] = str(e)
    try:
        h = yf.Ticker(t).history(start="2026-12-17", end="2026-12-23", interval="1d", auto_adjust=False)
        r["daily_history"] = {str(i.date()): round(float(c), 4) for i, c in h["Close"].items()}
    except Exception as e:
        r["daily_history_err"] = str(e)
    try:
        h = yf.Ticker(t).history(start="2026-12-21", end="2026-12-22", interval="1h", auto_adjust=False)
        r["hourly_21"] = {"bars": len(h), "first": str(h.index[0]) if len(h) else None,
                          "open": round(float(h["Open"].iloc[0]), 4) if len(h) else None,
                          "close": round(float(h["Close"].iloc[-1]), 4) if len(h) else None}
    except Exception as e:
        r["hourly_err"] = str(e)
    out["tests"][t] = r
open("fondo-pupitre/diag/resultado.json", "w").write(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
