"""Datos fundamentales para Fondo Pupitre (la mesa de Sawyer).

Se ejecuta una vez por semana en GitHub Actions, el viernes antes del comité.
Para cada valor del universo (data/universe.json) pide a Yahoo Finance su
ficha con yfinance y guarda en data/fundamentales.json:

- valoración: PER actual y futuro, precio/valor contable, EV/EBITDA, PEG;
- caja y deuda: rentabilidad por flujo de caja libre (FCF / capitalización),
  deuda neta / EBITDA, deuda / patrimonio;
- calidad y crecimiento: márgenes operativo y neto, ROE, crecimiento de
  ingresos y beneficios;
- mercado: capitalización en EUR, rentabilidad por dividendo, beta, sector;
- analistas: recomendación media (1 = compra fuerte, 5 = venta), número de
  analistas, precio objetivo medio y potencial frente al último precio;
- próxima fecha de resultados.

Si Yahoo no devuelve un valor, se conserva el dato de la semana anterior
(marcado con su fecha en as_of) para no dejar huecos.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "fundamentales.json"
UNIVERSE = DATA / "universe.json"
LATEST = DATA / "latest.json"


def f(x, nd=4):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, nd)


def norm_ccy(c):
    return "GBP" if c in ("GBp", "GBX") else c


def one(t: str, fx: dict, quote_ccy: str) -> dict | None:
    for attempt in range(3):
        try:
            info = yf.Ticker(t).info or {}
            if not info or len(info) < 5:
                raise ValueError("ficha vacía")
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                print(f"[fund] {t}: {exc}", file=sys.stderr)
                return None
            time.sleep(2 + attempt * 3)
    fin_ccy = norm_ccy(info.get("financialCurrency") or info.get("currency") or quote_ccy)
    px_ccy = norm_ccy(info.get("currency") or quote_ccy)
    mcap = f(info.get("marketCap"), 0)
    fcf = f(info.get("freeCashflow"), 0)
    ebitda = f(info.get("ebitda"), 0)
    debt, cash = f(info.get("totalDebt"), 0), f(info.get("totalCash"), 0)
    same = fin_ccy == px_ccy
    price = f(info.get("currentPrice") or info.get("regularMarketPrice"))
    target = f(info.get("targetMeanPrice"))

    def to_eur(v, ccy):
        if v is None:
            return None
        if ccy == "EUR":
            return v
        rate = fx.get(ccy)
        return v / rate if rate else None

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dates = []
    for k in ("earningsTimestamp", "earningsTimestampStart", "earningsTimestampEnd", "earningsCallTimestampStart"):
        try:
            if info.get(k):
                dates.append(datetime.fromtimestamp(int(info[k]), tz=timezone.utc).strftime("%Y-%m-%d"))
        except (TypeError, ValueError, OSError):
            pass
    future = sorted(d for d in dates if d >= today)
    past = sorted(d for d in dates if d < today)
    nxt = future[0] if future else None
    last = past[-1] if past else None
    financial = (info.get("sector") or "") == "Financial Services"
    out = {
        "sector": info.get("sector"), "industry": info.get("industry"),
        "market_cap_eur": f(to_eur(mcap, px_ccy), 0) if mcap else None,
        "pe": f(info.get("trailingPE"), 2), "pe_fwd": f(info.get("forwardPE"), 2),
        "peg": f(info.get("trailingPegRatio") or info.get("pegRatio"), 2),
        "pb": f(info.get("priceToBook"), 2), "ev_ebitda": f(info.get("enterpriseToEbitda"), 2),
        "fcf_yield": f(fcf / mcap, 4) if (fcf is not None and mcap and same and not financial) else None,
        "net_debt_ebitda": f((debt - cash) / ebitda, 2) if (debt is not None and cash is not None and ebitda and ebitda > 0 and not financial) else None,
        "debt_equity": f(info.get("debtToEquity"), 1),
        "op_margin": f(info.get("operatingMargins")), "net_margin": f(info.get("profitMargins")),
        "roe": f(info.get("returnOnEquity")),
        "rev_growth": f(info.get("revenueGrowth")), "eps_growth": f(info.get("earningsGrowth")),
        "div_yield": f(info.get("dividendYield"), 4), "beta": f(info.get("beta"), 2),
        "analyst_rating": f(info.get("recommendationMean"), 2), "analysts": info.get("numberOfAnalystOpinions"),
        "target_mean": target, "upside": f(target / price - 1, 4) if (target and price) else None,
        "next_earnings": nxt, "last_earnings": last,
    }
    # Yahoo da dividendYield a veces en % (2.5) y a veces en tanto por uno (0.025)
    if out["div_yield"] is not None and out["div_yield"] > 0.3:
        out["div_yield"] = round(out["div_yield"] / 100, 4)
    return out


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    tickers = sorted(json.loads(UNIVERSE.read_text()).keys()) if UNIVERSE.exists() else []
    latest = json.loads(LATEST.read_text()) if LATEST.exists() else {"tickers": {}, "fx": {}}
    fx = {c: rows[-1][1] for c, rows in latest.get("fx", {}).items() if rows}
    prev = json.loads(OUT.read_text()).get("tickers", {}) if OUT.exists() else {}
    tickers = [t for t in tickers if latest["tickers"].get(t, {}).get("market") != "ETF"]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print(f"[fund] {len(tickers)} valores")
    result, ok, fail = {}, 0, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {}
        for i, t in enumerate(tickers):
            futs[pool.submit(one, t, fx, latest["tickers"].get(t, {}).get("currency", "USD"))] = t
            if i % 40 == 39:
                time.sleep(3)
        for fut in as_completed(futs):
            t = futs[fut]
            d = fut.result()
            if d:
                d["as_of"] = today
                result[t] = d
                ok += 1
            elif t in prev:
                result[t] = prev[t]
                fail.append(t)
            else:
                fail.append(t)
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Yahoo Finance via yfinance (ficha .info)",
        "note": ("Ratios en tanto por uno (0.05 = 5 %). fcf_yield = flujo de caja libre / capitalización; "
                 "net_debt_ebitda negativo = caja neta. analyst_rating: 1 compra fuerte … 5 venta. "
                 "upside = precio objetivo medio / último precio − 1. En bancos y aseguradoras (sector Financial Services) no se calculan fcf_yield ni net_debt_ebitda porque no tienen sentido; usa PER, P/VC y ROE. next_earnings vacío = Yahoo aún no ha publicado la fecha. as_of = fecha del dato (si es antigua, Yahoo no respondió esta semana)."),
        "updated": ok, "kept_from_previous": len([t for t in fail if t in result]), "missing": [t for t in fail if t not in result],
        "tickers": result,
    }
    OUT.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    print(f"[fund] actualizados {ok}; conservados de la semana anterior {payload['kept_from_previous']}; sin datos {len(payload['missing'])}")
    return 0 if ok > len(tickers) * 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
