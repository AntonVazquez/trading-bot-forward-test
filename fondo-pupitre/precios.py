"""Precios de cierre para Fondo Pupitre (simulación de cartera con agentes).

Se ejecuta cada noche en GitHub Actions. Descarga con yfinance un año de
datos diarios de un universo de acciones líquidas de EE. UU. y Europa, ETF
y tipos de cambio, y escribe fondo-pupitre/data/latest.json con:

- las últimas 10 sesiones de cada valor (apertura, máximo, mínimo, cierre,
  volumen) en su moneda y en euros;
- métricas para cribar: rentabilidad a 1, 3, 6 y 12 meses, distancia al
  máximo de 52 semanas, si cotiza sobre la media de 50 y 200 sesiones y el
  volumen medio negociado en euros.

El universo se reconstruye desde Wikipedia en cada ejecución; si falla, se
reutiliza el último universe.json guardado.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UNIVERSE_FILE = DATA / "universe.json"
EXTRA_FILE = ROOT / "extra_tickers.txt"
UA = {"User-Agent": "Mozilla/5.0 (fondo-pupitre price bot; github actions)"}

# (url, columnas candidatas, sufijo de Yahoo, mercado)
INDICES = [
    ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", ["Symbol"], "", "US"),
    ("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", ["Symbol", "Ticker symbol"], "", "US"),
    ("https://en.wikipedia.org/wiki/DAX", ["Ticker"], ".DE", "EU"),
    ("https://en.wikipedia.org/wiki/CAC_40", ["Ticker"], ".PA", "EU"),
    ("https://en.wikipedia.org/wiki/IBEX_35", ["Ticker"], ".MC", "EU"),
    ("https://en.wikipedia.org/wiki/EURO_STOXX_50", ["Ticker"], "", "EU"),
    ("https://en.wikipedia.org/wiki/FTSE_100_Index", ["Ticker", "EPIC"], ".L", "EU"),
]

ETFS = {
    "URTH": "iShares MSCI World (benchmark)",
    "SPY": "S&P 500", "QQQ": "Nasdaq 100", "IWM": "Russell 2000",
    "GLD": "Oro", "IAU": "Oro", "SHY": "Bonos EE. UU. 1-3 años", "BIL": "Letras EE. UU.",
    "IEF": "Bonos EE. UU. 7-10 años", "TLT": "Bonos EE. UU. 20+ años",
    "XLK": "Tecnología", "XLF": "Financieras", "XLE": "Energía", "XLV": "Salud",
    "XLI": "Industriales", "XLY": "Consumo discrecional", "XLP": "Consumo básico",
    "XLU": "Utilities", "XLB": "Materiales", "XLRE": "Inmobiliario", "XLC": "Comunicaciones",
    "SMH": "Semiconductores", "ITA": "Defensa y aeroespacial",
}

FX = {"USD": "EURUSD=X", "GBP": "EURGBP=X", "CHF": "EURCHF=X", "DKK": "EURDKK=X", "SEK": "EURSEK=X", "NOK": "EURNOK=X"}

SUFFIX_CCY = {
    "": "USD", ".DE": "EUR", ".PA": "EUR", ".MC": "EUR", ".AS": "EUR", ".MI": "EUR", ".BR": "EUR",
    ".HE": "EUR", ".IR": "EUR", ".LS": "EUR", ".VI": "EUR", ".L": "GBp", ".SW": "CHF",
    ".CO": "DKK", ".ST": "SEK", ".OL": "NOK",
}


def currency_of(ticker: str) -> str:
    if "." in ticker:
        suf = "." + ticker.rsplit(".", 1)[1]
        return SUFFIX_CCY.get(suf, "EUR")
    return "USD"


def clean_symbol(raw: str, suffix: str) -> str | None:
    s = str(raw).strip().upper().replace(" ", "")
    if not s or s == "NAN":
        return None
    if suffix == "":
        if "." in s and s.rsplit(".", 1)[1] in {"DE", "PA", "MC", "AS", "MI", "BR", "HE", "IR", "L", "SW", "CO"}:
            return s
        return s.replace(".", "-")  # BRK.B -> BRK-B
    if s.endswith(suffix):
        return s
    if "." in s:
        return s
    if suffix == ".L":
        s = s.rstrip(".")
    return s + suffix


def scrape_universe() -> dict:
    universe = {}
    for url, cols, suffix, market in INDICES:
        try:
            html = requests.get(url, headers=UA, timeout=30).text
            tables = pd.read_html(StringIO(html))
        except Exception as exc:  # noqa: BLE001
            print(f"[universo] fallo leyendo {url}: {exc}", file=sys.stderr)
            continue
        found = 0
        for t in tables:
            t.columns = [str(c[-1] if isinstance(c, tuple) else c).strip() for c in t.columns]
            col = next((c for c in cols if c in t.columns), None)
            if not col or len(t) < 20:
                continue
            name_col = next((c for c in ("Security", "Company", "Name") if c in t.columns), None)
            for _, row in t.iterrows():
                sym = clean_symbol(row[col], suffix)
                if sym:
                    universe[sym] = {"market": market, "name": str(row[name_col]) if name_col else sym}
                    found += 1
            break
        print(f"[universo] {url.rsplit('/', 1)[1]}: {found} valores")
    return universe


def load_universe() -> dict:
    universe = scrape_universe()
    previous = json.loads(UNIVERSE_FILE.read_text()) if UNIVERSE_FILE.exists() else {}
    if len(universe) < 300 and previous:
        print("[universo] Wikipedia incompleta: uso el universo guardado", file=sys.stderr)
        universe = {**previous, **universe}
    for t, name in ETFS.items():
        universe[t] = {"market": "ETF", "name": name}
    if EXTRA_FILE.exists():
        for line in EXTRA_FILE.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                universe.setdefault(line.upper(), {"market": "EU" if "." in line else "US", "name": line.upper()})
    return universe


def download(tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for i in range(0, len(tickers), 200):
        chunk = tickers[i:i + 200]
        df = yf.download(chunk, period="1y", interval="1d", group_by="ticker", auto_adjust=False, actions=True,
                         threads=True, progress=False)
        for t in chunk:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            except KeyError:
                continue
            sub = sub.dropna(subset=["Close"])
            if len(sub):
                out[t] = sub
        time.sleep(2)
    retry = [t for t in tickers if t not in out]
    if retry and len(retry) < len(tickers):
        time.sleep(10)
        df = yf.download(retry, period="1y", interval="1d", group_by="ticker", auto_adjust=False, actions=True,
                         threads=False, progress=False)
        for t in retry:
            try:
                sub = (df[t] if isinstance(df.columns, pd.MultiIndex) else df).dropna(subset=["Close"])
            except KeyError:
                continue
            if len(sub):
                out[t] = sub
    return out


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    """Índice por fecha de sesión, sin zona horaria, sin duplicados."""
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def _merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    new = new.dropna(subset=["Close"])
    if not len(new):
        return old
    both = pd.concat([_norm(old), _norm(new)])
    return both[~both.index.duplicated(keep="last")].sort_index()


def expected_session(eu: bool) -> pd.Timestamp:
    """Último día laborable cuyo mercado ya ha cerrado (sin contar festivos: si lo era, no habrá datos)."""
    now = datetime.now(timezone.utc)
    close_h, close_m = (17, 0) if eu else (21, 15)
    d = pd.Timestamp(now.date())
    if (now.hour, now.minute) < (close_h, close_m):
        d -= pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d


def drop_partial(prices: dict[str, pd.DataFrame]) -> None:
    """Quita la fila de hoy si su mercado aún no ha cerrado (si el workflow corre en plena sesión).

    Cierres aproximados en UTC, con margen: Europa 17:00 y EE. UU. 21:15 (en verano cierran antes).
    """
    now = datetime.now(timezone.utc)
    today = pd.Timestamp(now.date())
    dropped = 0
    for t, df in prices.items():
        if not len(df) or df.index[-1] != today:
            continue
        eu = "." in t and not t.endswith("=X")
        close_h, close_m = (17, 0) if eu else (21, 15)
        if (now.hour, now.minute) < (close_h, close_m):
            prices[t] = df.iloc[:-1]
            dropped += 1
    if dropped:
        print(f"[datos] {dropped} valores con la sesión de hoy aún abierta: se descarta esa fila")


def from_intraday(prices: dict[str, pd.DataFrame], tickers: list[str]) -> None:
    """Último recurso: si Yahoo aún no ha publicado la vela diaria, la construye con las velas de 1 hora.

    Apertura = primera vela, máximo/mínimo del día, cierre = última vela, volumen sumado. Solo añade
    sesiones posteriores a la última diaria que ya tenía el valor (nunca sustituye una vela diaria).
    """
    built = 0
    for i in range(0, len(tickers), 150):
        chunk = tickers[i:i + 150]
        try:
            df = yf.download(chunk, period="5d", interval="60m", group_by="ticker", auto_adjust=False,
                             threads=True, progress=False)
        except Exception as e:  # noqa: BLE001
            print(f"[intradía] fallo: {e}")
            continue
        for t in chunk:
            try:
                sub = (df[t] if isinstance(df.columns, pd.MultiIndex) else df).dropna(subset=["Close"])
            except KeyError:
                continue
            if not len(sub):
                continue
            idx = pd.to_datetime(sub.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_convert("UTC").tz_localize(None)
            sub = sub.copy()
            sub.index = idx
            daily = sub.groupby(sub.index.normalize()).agg(
                {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            last_daily = prices[t].index[-1]
            daily = daily[daily.index > last_daily]
            if not len(daily):
                continue
            daily["Adj Close"] = daily["Close"]
            daily["Dividends"] = 0.0
            daily["Stock Splits"] = 0.0
            prices[t] = _merge(prices[t], daily)
            built += 1
        time.sleep(2)
    print(f"[intradía] sesiones reconstruidas con velas de 1 hora para {built} valores")


def repair_stale(prices: dict[str, pd.DataFrame], tickers: list[str]) -> None:
    """Vuelve a pedir los valores cuya última sesión va por detrás de la más reciente del fichero.

    A veces Yahoo publica tarde las velas diarias de un mercado (el 21/12/2026, las europeas tardaron
    más de 12 horas en aparecer) y la descarga llega sin esa sesión para parte de los valores. Se reintenta por mercado (mismo sufijo) y, si aún faltan,
    valor a valor. Si un mercado estuvo cerrado ese día (festivo local), simplemente no habrá fila nueva.
    """
    for t in list(prices):
        prices[t] = _norm(prices[t])
    drop_partial(prices)
    have = [t for t in tickers if t in prices and len(prices[t])]
    if not have:
        return
    present = max(prices[t].index[-1] for t in have)

    def target(t: str) -> pd.Timestamp:
        # La sesión que debería estar: la más reciente del fichero o la última ya cerrada de su mercado.
        eu = "." in t and not t.endswith("=X")
        return max(present, expected_session(eu)) if not t.endswith("=X") else present

    tg = {t: target(t) for t in have}
    stale = [t for t in have if prices[t].index[-1] < tg[t]]
    if not stale:
        return
    newest = max(tg[t] for t in stale)
    print(f"[repesca] {len(stale)} valores sin su última sesión (hasta el {newest.date()}); se vuelven a pedir")
    groups: dict[str, list[str]] = {}
    for t in stale:
        groups.setdefault(t.rsplit(".", 1)[1] if "." in t else "US", []).append(t)
    for suffix, group in groups.items():
        for i in range(0, len(group), 100):
            chunk = group[i:i + 100]
            try:
                df = yf.download(chunk, period="1mo", interval="1d", group_by="ticker", auto_adjust=False,
                                 actions=True, threads=False, progress=False)
            except Exception as e:  # noqa: BLE001
                print(f"[repesca] fallo en {suffix}: {e}")
                continue
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                except KeyError:
                    continue
                prices[t] = _merge(prices[t], sub)
            time.sleep(2)
    for t in stale:
        prices[t] = _norm(prices[t])
    drop_partial(prices)  # la repesca puede traer la sesión de hoy a medias y tapar que falta la de ayer
    still = [t for t in stale if prices[t].index[-1] < tg[t]]
    for t in still[:80]:
        try:
            sub = yf.Ticker(t).history(period="1mo", interval="1d", auto_adjust=False, actions=True)
            prices[t] = _merge(prices[t], sub)
        except Exception as e:  # noqa: BLE001
            print(f"[repesca] {t}: {e}")
        time.sleep(0.5)
    for t in stale:
        prices[t] = _norm(prices[t])
    drop_partial(prices)
    still = [t for t in stale if prices[t].index[-1] < tg[t]]
    if still:
        from_intraday(prices, still)
    for t in stale:
        prices[t] = _norm(prices[t])
    drop_partial(prices)
    left = [t for t in stale if prices[t].index[-1] < tg[t]]
    print(f"[repesca] recuperados {len(stale) - len(left)}; siguen sin su última sesión: {len(left)}"
          + (f" (p. ej. {', '.join(left[:8])})" if left else ""))


def r(x, nd=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd)


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    universe = load_universe()
    tickers = sorted(universe)
    print(f"[datos] {len(tickers)} valores en el universo")
    prices = download(tickers + list(FX.values()))
    repair_stale(prices, tickers + list(FX.values()))

    fx = {}
    for ccy, sym in FX.items():
        if sym in prices:
            fx[ccy] = prices[sym]["Close"]

    def to_eur(series: pd.Series, ccy: str) -> pd.Series:
        if ccy == "EUR":
            return series
        if ccy == "GBp":
            series, ccy = series / 100.0, "GBP"
        rate = fx.get(ccy)
        if rate is None:
            return series * float("nan")
        rate = rate.reindex(series.index.union(rate.index)).sort_index().ffill().reindex(series.index)
        return series / rate

    result, missing = {}, []
    for t in tickers:
        df = prices.get(t)
        if df is None or len(df) < 5:
            missing.append(t)
            continue
        ccy = currency_of(t)
        close, opn = df["Close"], df["Open"]
        close_eur, open_eur = to_eur(close, ccy), to_eur(opn, ccy)
        last = close.iloc[-1]

        def ret(n):
            return r(last / close.iloc[-n - 1] - 1) if len(close) > n else None

        vol_eur = (df["Volume"] * close_eur).tail(20).mean()
        tail = df.tail(10)
        rows = [[d.strftime("%Y-%m-%d"), r(row.Open), r(row.High), r(row.Low), r(row.Close), int(row.Volume or 0),
                 r(open_eur.loc[d]), r(close_eur.loc[d])] for d, row in tail.iterrows()]
        # eventos corporativos de los últimos ~30 días (splits y dividendos)
        events = []
        recent = df.tail(22)
        if "Stock Splits" in recent.columns:
            for d, v in recent["Stock Splits"].items():
                if v and not (isinstance(v, float) and math.isnan(v)) and float(v) not in (0.0, 1.0):
                    events.append({"date": d.strftime("%Y-%m-%d"), "type": "split", "ratio": r(v, 6)})
        if "Dividends" in recent.columns:
            div_eur = to_eur(recent["Dividends"].fillna(0.0), ccy)
            for d, v in recent["Dividends"].items():
                if v and not (isinstance(v, float) and math.isnan(v)) and float(v) > 0:
                    events.append({"date": d.strftime("%Y-%m-%d"), "type": "dividend", "amount_local": r(v, 6),
                                   "amount_eur": r(div_eur.loc[d], 6)})
        result[t] = {
            "name": universe[t]["name"], "market": universe[t]["market"], "currency": ccy,
            "rows": rows,
            "events": events,
            "metrics": {
                "ret_1m": ret(21), "ret_3m": ret(63), "ret_6m": ret(126), "ret_12m": ret(len(close) - 1),
                "dist_52w_high": r(last / close.max() - 1),
                "above_sma50": bool(last > close.tail(50).mean()) if len(close) >= 50 else None,
                "above_sma200": bool(last > close.tail(200).mean()) if len(close) >= 200 else None,
                "avg_value_traded_eur_20d": r(vol_eur, 0),
            },
        }

    fx_out = {ccy: [[d.strftime("%Y-%m-%d"), r(v, 6)] for d, v in s.tail(10).items()] for ccy, s in fx.items()}
    last_session = max((v["rows"][-1][0] for v in result.values()), default=None)
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_session": last_session,
        "source": "Yahoo Finance via yfinance",
        "columns": ["date", "open", "high", "low", "close", "volume", "open_eur", "close_eur"],
        "note": "Precios en moneda local (GBp = peniques) y en EUR. fx = unidades de divisa por 1 EUR. Los precios históricos vienen ajustados por splits; events lista splits (ratio: títulos nuevos por cada antiguo) y dividendos (por acción) de las últimas ~22 sesiones.",
        "fx": fx_out,
        "missing": missing,
        "tickers": result,
    }
    (DATA / "latest.json").write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    UNIVERSE_FILE.write_text(json.dumps({t: universe[t] for t in result}, ensure_ascii=False, indent=0))
    print(f"[datos] guardados {len(result)} valores; sin datos: {len(missing)}; última sesión: {last_session}")
    return 0 if len(result) > 100 else 1


if __name__ == "__main__":
    sys.exit(main())
