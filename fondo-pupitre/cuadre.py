"""Cuadre de caja de Fondo Pupitre: la auditoría de Owen.

El libro de operaciones (trades) es la fuente de verdad. A partir de él
recalcula la liquidez y cada posición y las compara con lo guardado en la
base de datos. Revisa además que órdenes y operaciones casen entre sí, que
las cuentas de cada operación sean correctas y que se respeten las normas.

Los splits (side "split", ratio) multiplican los títulos sin cambiar el coste y los
dividendos (side "dividend", totalEur) suman a la caja.

Entrada: los ficheros que exporta db_list con as_file=true (un objeto JSON
por línea con id, data, version y updatedAt), uno por colección.

  python3 cuadre.py --office F --positions F --trades F --orders F [--history F] [--hoy AAAA-MM-DD]

Salida: un resumen legible y, en la última línea, un JSON con el resultado
(empieza por "RESULTADO ") listo para guardar en office/audit.
Código de salida: 0 si cuadra, 1 si hay errores, 2 si solo hay avisos.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date, datetime, timezone

TOL_EUR = 0.05       # tolerancia en euros para caja e importes
TOL_QTY = 0.0001     # tolerancia en títulos
TOL_PCT = 0.005      # 0,5 % para precios medios y valor
FEE = 1.0
MAX_POS = 10
MAX_WEIGHT = 0.20


def load(path: str | None) -> dict:
    out = {}
    if not path:
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "id" in obj and isinstance(obj.get("data"), dict):
                out[str(obj["id"])] = obj["data"]
    return out


def num(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("office", "positions", "trades", "orders", "history"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--hoy", default=date.today().isoformat())
    a = ap.parse_args()

    office = load(a.office)
    state = office.get("state", {})
    positions = load(a.positions)
    trades = load(a.trades)
    orders = load(a.orders)
    history = load(a.history)
    hoy = date.fromisoformat(a.hoy)

    issues: list[dict] = []

    def add(level, code, msg):
        issues.append({"level": level, "code": code, "msg": msg})

    start = num(state.get("startCapital"), 5000.0)

    # 1. Reconstruir caja y posiciones desde el libro, en orden cronológico
    cash = start
    book = defaultdict(lambda: {"qty": 0.0, "cost": 0.0})
    ordered = sorted(trades.items(), key=lambda kv: (str(kv[1].get("date", "")), kv[0]))
    for tid, t in ordered:
        side, tk = t.get("side"), str(t.get("ticker", "")).upper()
        qty, price, fee = num(t.get("qty")), num(t.get("priceEur")), num(t.get("feeEur"), FEE)
        total = num(t.get("totalEur"))
        if side == "split":
            ratio = num(t.get("ratio"))
            if ratio <= 0:
                add("error", "split_invalido", f"{tid}: split sin ratio válido")
            elif book[tk]["qty"] <= TOL_QTY:
                add("aviso", "split_sin_titulos", f"{tid}: split de {tk} sin títulos en cartera")
            else:
                book[tk]["qty"] *= ratio  # el coste total no cambia
            continue
        if side == "dividend":
            held = book[tk]["qty"]
            if held <= TOL_QTY:
                add("error", "dividendo_sin_titulos", f"{tid}: dividendo de {tk} sin títulos en cartera")
            if qty and abs(qty - held) > TOL_QTY:
                add("error", "dividendo_qty", f"{tid}: dividendo calculado sobre {qty} títulos y había {held:.4f}")
            if qty and price and abs(total - qty * price) > TOL_EUR:
                add("error", "importe_dividendo", f"{tid}: totalEur {total:.2f} € y debería ser {qty * price:.2f} € (títulos × dividendo)")
            cash += total
            continue
        if qty <= 0 or price <= 0:
            add("error", "trade_invalido", f"{tid}: cantidad o precio no válidos (qty {qty}, precio {price})")
            continue
        if abs(fee - FEE) > 1e-9:
            add("aviso", "comision", f"{tid}: comisión de {fee} € en vez de {FEE} €")
        b = book[tk]
        if side == "buy":
            expected = qty * price + fee
            if abs(total - expected) > TOL_EUR:
                add("error", "importe_compra", f"{tid}: totalEur {total:.2f} € y debería ser {expected:.2f} € (qty × precio + comisión)")
            cash -= expected
            b["cost"] += qty * price
            b["qty"] += qty
        elif side == "sell":
            if qty - b["qty"] > TOL_QTY:
                add("error", "venta_sin_titulos", f"{tid}: vende {qty} de {tk} pero solo había {b['qty']:.4f}")
            avg = b["cost"] / b["qty"] if b["qty"] > TOL_QTY else 0.0
            expected = qty * price - fee
            if abs(total - expected) > TOL_EUR:
                add("error", "importe_venta", f"{tid}: totalEur {total:.2f} € y debería ser {expected:.2f} € (qty × precio − comisión)")
            pnl_expected = (price - avg) * qty - fee
            if t.get("pnlEur") is None:
                add("aviso", "pnl_vacio", f"{tid}: venta sin pnlEur (debería ser {pnl_expected:.2f} €)")
            elif abs(num(t.get("pnlEur")) - pnl_expected) > TOL_EUR:
                add("error", "pnl", f"{tid}: pnlEur {num(t.get('pnlEur')):.2f} € y debería ser {pnl_expected:.2f} €")
            cash += expected
            sold = min(qty, b["qty"])
            b["cost"] -= avg * sold
            b["qty"] -= sold
        else:
            add("error", "lado", f"{tid}: side '{side}' no es buy ni sell")
        if cash < -TOL_EUR:
            add("error", "caja_negativa", f"tras {tid} la liquidez queda en {cash:.2f} €")

    # 2. Caja guardada frente a la del libro
    state_cash = num(state.get("cash"), start)
    diff_cash = round(state_cash - cash, 2)
    if abs(diff_cash) > TOL_EUR:
        add("error", "caja", f"office/state.cash = {state_cash:.2f} € pero el libro da {cash:.2f} € (diferencia {diff_cash:+.2f} €)")

    # 3. Posiciones guardadas frente a las del libro
    fix_positions = {}
    tickers = set(book) | {str(p.get("ticker", k)).upper() for k, p in positions.items()}
    for tk in sorted(tickers):
        lq = book[tk]["qty"] if tk in book else 0.0
        lavg = book[tk]["cost"] / lq if lq > TOL_QTY else None
        p = positions.get(tk) or next((v for v in positions.values() if str(v.get("ticker", "")).upper() == tk), None)
        sq = num(p.get("qty")) if p else 0.0
        if abs(sq - lq) > TOL_QTY:
            add("error", "posicion_qty", f"{tk}: la posición tiene {sq:.4f} títulos y el libro {lq:.4f}")
            fix_positions[tk] = {"qty": round(max(lq, 0), 4), "avgCostEur": round(lavg, 4) if lavg else None}
        elif lq > TOL_QTY and p:
            savg = num(p.get("avgCostEur"))
            if lavg and abs(savg / lavg - 1) > TOL_PCT:
                add("error", "coste_medio", f"{tk}: coste medio {savg:.4f} € y el libro da {lavg:.4f} €")
                fix_positions[tk] = {"qty": round(lq, 4), "avgCostEur": round(lavg, 4)}
        if lq > TOL_QTY and not p:
            add("error", "posicion_falta", f"{tk}: el libro tiene {lq:.4f} títulos pero no existe positions/{tk}")

    # 4. Órdenes y operaciones deben casar
    for oid, o in orders.items():
        st = o.get("status")
        if st == "filled":
            t = trades.get(oid)
            if not t:
                add("error", "orden_sin_trade", f"la orden {oid} está ejecutada pero no hay trades/{oid}")
            elif o.get("fillPriceEur") is not None and abs(num(o.get("fillPriceEur")) - num(t.get("priceEur"))) > 0.0001 * max(1, num(t.get("priceEur"))):
                add("error", "precio_orden", f"{oid}: fillPriceEur {o.get('fillPriceEur')} distinto del precio del trade {t.get('priceEur')}")
        elif st == "pending":
            try:
                created = datetime.fromisoformat(str(o.get("created", "")).replace("Z", "+00:00")).date()
                if (hoy - created).days > 5:
                    add("aviso", "orden_atascada", f"la orden {oid} lleva {(hoy - created).days} días pendiente")
            except ValueError:
                add("aviso", "orden_fecha", f"la orden {oid} no tiene una fecha created válida")
        elif st not in ("cancelled",):
            add("aviso", "orden_estado", f"la orden {oid} tiene un estado desconocido: {st}")
    for tid, t in trades.items():
        if t.get("side") in ("split", "dividend"):
            continue
        if tid not in orders:
            add("aviso", "trade_sin_orden", f"trades/{tid} no tiene una orden con el mismo id")

    # 5. Normas y frescura de datos
    open_pos = {tk: v for tk, v in positions.items() if num(v.get("qty")) > TOL_QTY}
    if len(open_pos) > MAX_POS:
        add("error", "max_posiciones", f"hay {len(open_pos)} posiciones abiertas (máximo {MAX_POS})")
    value = state_cash + sum(num(v.get("qty")) * num(v.get("lastPriceEur")) for v in open_pos.values())
    for tk, v in open_pos.items():
        w = num(v.get("qty")) * num(v.get("lastPriceEur")) / value if value else 0
        if w > MAX_WEIGHT + 0.05:
            add("aviso", "peso", f"{tk} pesa un {w*100:.1f} % de la cartera (se compró con un máximo del 20 %)")
        if not num(v.get("lastPriceEur")):
            add("error", "sin_precio", f"{tk} no tiene lastPriceEur")
        up = str(v.get("updatedAt", ""))[:10]
        if up:
            try:
                if (hoy - date.fromisoformat(up)).days > 4:
                    add("aviso", "precio_viejo", f"{tk}: el precio no se actualiza desde {up}")
            except ValueError:
                pass
    if trades and not state.get("startDate"):
        add("error", "sin_inicio", "hay operaciones pero office/state.startDate está vacío")
    bench = state.get("benchmark") or {}
    if state.get("startDate") and not num(bench.get("start")):
        add("error", "benchmark", "hay fecha de inicio pero falta benchmark.start")
    if history:
        last_day = max(history)
        h = history[last_day]
        if abs(num(h.get("cash")) - state_cash) > TOL_EUR and last_day >= str(state.get("updatedAt", ""))[:10]:
            add("aviso", "historico_caja", f"history/{last_day} guarda liquidez {num(h.get('cash')):.2f} € y el estado {state_cash:.2f} €")

    errors = [i for i in issues if i["level"] == "error"]
    warns = [i for i in issues if i["level"] != "error"]
    result = {
        "ok": not errors,
        "checkedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ledgerCash": round(cash, 2),
        "stateCash": round(state_cash, 2),
        "diffCash": diff_cash,
        "trades": len(trades),
        "openPositions": len(open_pos),
        "valueEur": round(value, 2),
        "errors": len(errors),
        "warnings": len(warns),
        "issues": issues[:30],
        "fix": {"cash": round(cash, 2), "positions": fix_positions} if errors else None,
    }

    print("CUADRE DE OWEN")
    print(f"  Operaciones en el libro: {len(trades)} · posiciones abiertas: {len(open_pos)}")
    print(f"  Liquidez según el libro: {cash:,.2f} € · guardada: {state_cash:,.2f} € · diferencia {diff_cash:+.2f} €")
    if not issues:
        print("  Todo cuadra.")
    for i in issues:
        print(f"  [{i['level'].upper()}] {i['msg']}")
    print("RESULTADO " + json.dumps(result, ensure_ascii=False))
    return 1 if errors else (2 if warns else 0)


if __name__ == "__main__":
    sys.exit(main())
