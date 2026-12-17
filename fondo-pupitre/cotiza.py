"""Consulta rápida de precios de Fondo Pupitre (solo biblioteca estándar).

Uso:
  curl -sL https://raw.githubusercontent.com/AntonVazquez/trading-bot-forward-test/main/fondo-pupitre/data/latest.json -o /tmp/fp.json
  python3 cotiza.py /tmp/fp.json AAPL SAP.DE URTH          # últimas sesiones de cada valor
  python3 cotiza.py /tmp/fp.json --buscar novo              # busca por nombre o ticker
  python3 cotiza.py /tmp/fp.json --criba momentum 20        # los 20 con mejor 3 y 6 meses sobre la media de 200
  python3 cotiza.py /tmp/fp.json --criba caidas 20          # los 20 más alejados de su máximo de 52 semanas
  python3 cotiza.py /tmp/fp.json --eventos AAPL SAP.DE URTH # splits y dividendos recientes de esos valores
"""
import json
import sys


def pct(x):
    return "   —  " if x is None else f"{x * 100:+6.1f}%"


def show(data, t):
    v = data["tickers"].get(t.upper())
    if not v:
        print(f"{t}: sin datos (no está en el universo o Yahoo no lo devolvió)")
        return
    m = v["metrics"]
    print(f"\n{t.upper()} · {v['name']} · {v['currency']} · {v['market']}")
    print("  fecha        apertura     cierre   apert.€   cierre€")
    for d, o, h, lo, c, vol, oe, ce in v["rows"][-5:]:
        print(f"  {d}  {o:>9}  {c:>9}  {oe if oe is not None else '—':>8}  {ce if ce is not None else '—':>8}")
    for e in v.get("events", []):
        if e["type"] == "split":
            print(f"  ** SPLIT el {e['date']}: {e['ratio']} títulos nuevos por cada antiguo")
        else:
            print(f"  ** DIVIDENDO con fecha ex {e['date']}: {e['amount_local']} {v['currency']} por acción ({e['amount_eur']} €)")
    print(f"  1m {pct(m['ret_1m'])}  3m {pct(m['ret_3m'])}  6m {pct(m['ret_6m'])}  12m {pct(m['ret_12m'])}  "
          f"vs máx52s {pct(m['dist_52w_high'])}  >SMA50 {m['above_sma50']}  >SMA200 {m['above_sma200']}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    data = json.load(open(sys.argv[1]))
    print(f"Generado {data['generated_utc']} · última sesión {data['last_session']} · {len(data['tickers'])} valores")
    args = sys.argv[2:]
    if args[0] == "--eventos":
        wanted = {a.upper() for a in args[1:]}
        for t, v in data["tickers"].items():
            if (not wanted or t in wanted) and v.get("events"):
                for e in v["events"]:
                    print(f"  {t:<10} {e['date']} {e['type']}", e.get("ratio") or f"{e.get('amount_eur')} €/acción")
        return
    if args[0] == "--buscar":
        q = " ".join(args[1:]).lower()
        for t, v in data["tickers"].items():
            if q in t.lower() or q in v["name"].lower():
                print(f"  {t:<10} {v['name']} ({v['currency']})")
        return
    if args[0] == "--criba":
        kind, n = args[1], int(args[2]) if len(args) > 2 else 20
        rows = [(t, v) for t, v in data["tickers"].items()
                if v["market"] != "ETF" and (v["metrics"]["avg_value_traded_eur_20d"] or 0) > 20e6]
        if kind == "momentum":
            rows = [x for x in rows if x[1]["metrics"]["above_sma200"] and x[1]["metrics"]["ret_6m"] is not None]
            rows.sort(key=lambda x: -((x[1]["metrics"]["ret_3m"] or 0) + (x[1]["metrics"]["ret_6m"] or 0)))
        else:
            rows = [x for x in rows if x[1]["metrics"]["dist_52w_high"] is not None]
            rows.sort(key=lambda x: x[1]["metrics"]["dist_52w_high"])
        for t, v in rows[:n]:
            m = v["metrics"]
            print(f"  {t:<10} {v['name'][:32]:<32} 3m {pct(m['ret_3m'])} 6m {pct(m['ret_6m'])} máx52s {pct(m['dist_52w_high'])}")
        return
    for t in args:
        show(data, t)


if __name__ == "__main__":
    main()
