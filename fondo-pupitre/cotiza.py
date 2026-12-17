"""Consulta rápida de precios de Fondo Pupitre (solo biblioteca estándar).

Uso:
  curl -sL https://raw.githubusercontent.com/AntonVazquez/trading-bot-forward-test/main/fondo-pupitre/data/latest.json -o /tmp/fp.json
  python3 cotiza.py /tmp/fp.json AAPL SAP.DE URTH          # últimas sesiones de cada valor
  python3 cotiza.py /tmp/fp.json --buscar novo              # busca por nombre o ticker
  python3 cotiza.py /tmp/fp.json --criba momentum 20        # los 20 con mejor 3 y 6 meses sobre la media de 200
  python3 cotiza.py /tmp/fp.json --criba caidas 20          # los 20 más alejados de su máximo de 52 semanas
  python3 cotiza.py /tmp/fp.json --eventos AAPL SAP.DE URTH # splits y dividendos recientes de esos valores
  python3 cotiza.py /tmp/fp.json --criba valor 20           # baratos y sanos (sin financieras): PER futuro < 15, FCF yield 5-30 %, deuda neta/EBITDA < 2,5
  python3 cotiza.py /tmp/fp.json --resultados 7 AAPL SAP.DE # quién presenta resultados en los próximos 7 días
Los fundamentales se leen de fund.json en la misma carpeta que el fichero de precios (o --fund=ruta):
  curl -sL https://raw.githubusercontent.com/AntonVazquez/trading-bot-forward-test/main/fondo-pupitre/data/fundamentales.json -o /tmp/fund.json
"""
import json
import os
import sys
from datetime import date, timedelta


def pct(x):
    return "   —  " if x is None else f"{x * 100:+6.1f}%"


FUND = {}


def load_fund(argv, fp_path):
    path = next((a.split("=", 1)[1] for a in argv if a.startswith("--fund=")), None)
    path = path or os.path.join(os.path.dirname(os.path.abspath(fp_path)), "fund.json")
    if os.path.exists(path):
        d = json.load(open(path))
        FUND.update(d.get("tickers", {}))
        return d.get("generated_utc")
    return None


def x(v, pctv=False, nd=1):
    if v is None:
        return "—"
    return f"{v * 100:.{nd}f} %" if pctv else f"{v:.{nd}f}"


def fund_line(t):
    f = FUND.get(t.upper())
    if not f:
        return "  (sin datos fundamentales)"
    return (f"  PER {x(f['pe'])} · PER futuro {x(f['pe_fwd'])} · EV/EBITDA {x(f['ev_ebitda'])} · FCF yield {x(f['fcf_yield'], True)}"
            f" · deuda neta/EBITDA {x(f['net_debt_ebitda'])}\n  margen op. {x(f['op_margin'], True)} · ROE {x(f['roe'], True)}"
            f" · crec. ingresos {x(f['rev_growth'], True)} · crec. BPA {x(f['eps_growth'], True)} · div. {x(f['div_yield'], True)}"
            f"\n  analistas {x(f['analyst_rating'], nd=2)} ({f.get('analysts') or 0}) · potencial {x(f['upside'], True)}"
            f" · próximos resultados {f.get('next_earnings') or 'sin fecha'} (últimos {f.get('last_earnings') or '—'}) · sector {f.get('sector') or '—'} · dato del {f.get('as_of')}")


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
    if FUND:
        print(fund_line(t))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    data = json.load(open(sys.argv[1]))
    fgen = load_fund(sys.argv, sys.argv[1])
    print(f"Generado {data['generated_utc']} · última sesión {data['last_session']} · {len(data['tickers'])} valores")
    if fgen:
        print(f"Fundamentales generados {fgen}")
    args = [a for a in sys.argv[2:] if not a.startswith("--fund=")]
    if args[0] == "--resultados":
        days = int(args[1]) if len(args) > 1 else 7
        wanted = {a.upper() for a in args[2:]}
        lim = (date.today() + timedelta(days=days)).isoformat()
        for t, f in sorted(FUND.items(), key=lambda kv: kv[1].get("next_earnings") or "9"):
            ne = f.get("next_earnings")
            if ne and date.today().isoformat() <= ne <= lim and (not wanted or t in wanted):
                print(f"  {t:<10} resultados el {ne}")
        return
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
        if kind == "valor":
            def ok(t):
                f = FUND.get(t) or {}
                return (f.get("sector") != "Financial Services" and f.get("pe_fwd") and 0 < f["pe_fwd"] < 15 and 0.05 < (f.get("fcf_yield") or 0) < 0.30
                        and f.get("net_debt_ebitda") is not None and f["net_debt_ebitda"] < 2.5)
            rows = [r for r in rows if ok(r[0])]
            rows.sort(key=lambda r: -(FUND[r[0]]["fcf_yield"] or 0))
            for t, v in rows[:n]:
                f = FUND[t]
                print(f"  {t:<10} {v['name'][:28]:<28} PER fut {x(f['pe_fwd'])} FCF {x(f['fcf_yield'], True)} DN/EBITDA {x(f['net_debt_ebitda'])} potencial {x(f['upside'], True)}")
            return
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
