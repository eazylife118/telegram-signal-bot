import os
import time
import logging
import threading
import itertools
from datetime import datetime, timezone

import ccxt
import requests
from flask import Flask, jsonify

# MATU - DYNAMIC BITGET SPOT TRIANGULAR SCANNER
# READ-ONLY: NO ORDERS, NO WITHDRAWALS, NO FUND MOVEMENT.

APP_NAME = "MATU"
PORT = int(os.getenv("PORT", "10000"))
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_BOOK_AGE = max(1.0, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_SLIPPAGE = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.5")))
MIN_PROFIT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
FEE_REFRESH = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))
SEND_REPORTS = os.getenv("SEND_CYCLE_REPORTS", "true").lower() == "true"

ASSETS = sorted({x.strip().upper() for x in
                 os.getenv("SCAN_ASSETS", "USDT,BTC,ETH,SOL").split(",") if x.strip()})
DEFAULT_AMOUNTS = {"USDT": 20.0, "BTC": 0.0002, "ETH": 0.01, "SOL": 0.5}
START_AMOUNTS = {
    a: max(0.0, float(os.getenv("START_AMOUNT_" + a,
                               str(DEFAULT_AMOUNTS.get(a, 1.0)))))
    for a in ASSETS
}

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(APP_NAME)
app = Flask(__name__)
http = requests.Session()
lock = threading.RLock()
exchange = None
scanner_thread = None
markets = {}
fees = {}
fee_status = {}
last_fee_refresh = 0.0

state = {
    "app": APP_NAME, "mode": "READ-ONLY", "running": False, "cycle": 0,
    "last_scan_utc": None, "assets": ASSETS, "starting_amounts": START_AMOUNTS,
    "eligible_pair_count": 0, "markets": {}, "routes": [],
    "best_opportunities": [], "missing_triangles": [], "last_error": None
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def notify(message):
    token = os.getenv("BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
    if not token or not chat:
        log.info("Telegram not configured")
        return
    try:
        r = http.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": message}, timeout=15)
        r.raise_for_status()
    except Exception as exc:
        log.warning("Telegram error: %s", exc)


def connect():
    cfg = {"enableRateLimit": True, "timeout": 20000,
           "options": {"defaultType": "spot"}}
    key, secret = os.getenv("BITGET_API_KEY"), os.getenv("BITGET_SECRET")
    password = os.getenv("BITGET_PASSPHRASE") or os.getenv("BITGET_PASSWORD")
    if key and secret and password:
        cfg.update(apiKey=key, secret=secret, password=password)
    else:
        log.warning("Bitget credentials incomplete; fee verification may fail")
    return ccxt.bitget(cfg)


def load_spot_markets():
    global markets
    exchange.load_markets(reload=True)
    markets = {
        symbol: m for symbol, m in exchange.markets.items()
        if m.get("spot") is True and m.get("active") is True
        and m.get("base") in ASSETS and m.get("quote") in ASSETS
        and m.get("base") != m.get("quote")
    }
    log.info("Active eligible Spot pairs found: %d", len(markets))


def pair_lookup():
    return {frozenset((m["base"], m["quote"])): s for s, m in markets.items()}


def discover_routes():
    lookup = pair_lookup()
    routes, missing = [], []
    for triple in itertools.combinations(ASSETS, 3):
        a, b, c = triple
        edges = [(a, b), (b, c), (c, a)]
        absent = [f"{x}-{y}" for x, y in edges
                  if frozenset((x, y)) not in lookup]
        if absent:
            missing.append({"assets": list(triple), "missing_connections": absent})
            continue
        # Six unique directed routes: three starting assets, both directions.
        routes.extend([
            [a, b, c, a], [b, c, a, b], [c, a, b, c],
            [a, c, b, a], [c, b, a, c], [b, a, c, b]
        ])
    return routes, missing


def refresh_fees(force=False):
    global last_fee_refresh
    routes, _ = discover_routes()
    needed = sorted({s for r in routes for s in route_symbols(r)})
    now = time.time()
    all_ok = bool(needed) and all(fee_status.get(s) == "VERIFIED" for s in needed)
    interval = FEE_REFRESH if all_ok else FEE_RETRY
    if not force and now - last_fee_refresh < interval:
        return
    for symbol in needed:
        try:
            result = exchange.fetch_trading_fee(symbol)
            rate = result.get("taker")
            if rate is None or not 0 <= float(rate) < 0.1:
                raise ValueError("Missing or invalid taker fee")
            fees[symbol] = float(rate)
            fee_status[symbol] = "VERIFIED"
        except Exception as exc:
            fees.pop(symbol, None)
            fee_status[symbol] = "UNVERIFIED"
            log.warning("Fee verification failed %s: %s", symbol, exc)
    last_fee_refresh = now


def route_symbols(route):
    lookup = pair_lookup()
    result = []
    for x, y in zip(route, route[1:]):
        symbol = lookup.get(frozenset((x, y)))
        if not symbol:
            return []
        result.append(symbol)
    return result


def age_seconds(timestamp):
    if timestamp is None:
        return None
    try:
        ts = float(timestamp)
        if ts > 10_000_000_000:
            ts /= 1000
        return max(0.0, time.time() - ts)
    except (TypeError, ValueError):
        return None


def get_books(symbols):
    books, info = {}, {}
    # Sequential requests plus CCXT rate limiting to respect Bitget API limits.
    for symbol in symbols:
        try:
            book = exchange.fetch_order_book(symbol, limit=BOOK_LIMIT)
            age = age_seconds(book.get("timestamp"))
            fresh = age is not None and age <= MAX_BOOK_AGE
            valid = bool(book.get("bids")) and bool(book.get("asks"))
            books[symbol] = book
            info[symbol] = {
                "market_status": "ACTIVE_SPOT",
                "best_bid": book["bids"][0][0] if book.get("bids") else None,
                "best_ask": book["asks"][0][0] if book.get("asks") else None,
                "order_book_age_seconds": round(age, 3) if age is not None else None,
                "timestamp_quality": "EXCHANGE_TIMESTAMP_CHECKED" if age is not None else "UNAVAILABLE",
                "order_book_status": "PASS" if fresh and valid else "FAIL",
                "fee_status": fee_status.get(symbol, "UNVERIFIED"),
                "taker_fee": fees.get(symbol)
            }
        except Exception as exc:
            info[symbol] = {"market_status": "ACTIVE_SPOT",
                            "order_book_status": "FAIL", "error": str(exc),
                            "fee_status": fee_status.get(symbol, "UNVERIFIED")}
    return books, info


def check_minimums(symbol, base_qty, quote_value):
    market = markets[symbol]
    # Precision is checked, but simulation uses the unrounded theoretical amount.
    # Any quantity rounded down materially is rejected to avoid overstating fills.
    try:
        rounded = float(exchange.amount_to_precision(symbol, base_qty))
    except Exception as exc:
        raise ValueError(f"Precision check failed for {symbol}: {exc}")
    if rounded <= 0:
        raise ValueError(f"Quantity rounds to zero for {symbol}")
    if rounded < base_qty * (1 - 1e-8):
        raise ValueError(f"Quantity needs rounding for {symbol}; conservative rejection")
    limits = market.get("limits") or {}
    amin = (limits.get("amount") or {}).get("min")
    cmin = (limits.get("cost") or {}).get("min")
    if amin is not None and rounded < float(amin):
        raise ValueError(f"Below minimum amount for {symbol}")
    if cmin is not None and quote_value < float(cmin):
        raise ValueError(f"Below minimum order value for {symbol}")


def convert(amount, source, target, symbol, book):
    m = markets[symbol]
    base, quote = m["base"], m["quote"]
    if source == base and target == quote:
        levels = book.get("bids") or []
        if not levels:
            raise ValueError(f"No bids: {symbol}")
        remaining, output, filled = amount, 0.0, 0.0
        best = float(levels[0][0])
        for price, qty in levels:
            price, qty = float(price), float(qty)
            take = min(remaining, qty)
            output += take * price
            filled += take
            remaining -= take
            if remaining <= max(1e-14, amount * 1e-10):
                break
        if remaining > max(1e-14, amount * 1e-10):
            raise ValueError(f"Insufficient bid depth: {symbol}")
        avg = output / filled
        slip = max(0.0, (best - avg) / best * 100)
        base_qty, quote_value = filled, output
    elif source == quote and target == base:
        levels = book.get("asks") or []
        if not levels:
            raise ValueError(f"No asks: {symbol}")
        remaining, output, spent = amount, 0.0, 0.0
        best = float(levels[0][0])
        for price, qty in levels:
            price, qty = float(price), float(qty)
            take_quote = min(remaining, price * qty)
            output += take_quote / price
            spent += take_quote
            remaining -= take_quote
            if remaining <= max(1e-12, amount * 1e-10):
                break
        if remaining > max(1e-12, amount * 1e-10):
            raise ValueError(f"Insufficient ask depth: {symbol}")
        avg = spent / output
        slip = max(0.0, (avg - best) / best * 100)
        base_qty, quote_value = output, spent
    else:
        raise ValueError(f"Pair mismatch: {symbol}, {source}->{target}")

    if slip > MAX_SLIPPAGE:
        raise ValueError(f"Slippage {slip:.5f}% exceeds limit on {symbol}")
    check_minimums(symbol, base_qty, quote_value)
    fee = fees[symbol]
    return output * (1 - fee), {
        "symbol": symbol, "from": source, "to": target,
        "input": amount, "gross_output": output, "taker_fee": fee,
        "net_output": output * (1 - fee),
        "average_price": avg, "slippage_pct": slip
    }


def evaluate(route, books, info):
    start_asset = route[0]
    initial = START_AMOUNTS.get(start_asset, 0)
    if initial <= 0:
        raise ValueError(f"No starting amount configured for {start_asset}")
    amount, legs = initial, []
    lookup = pair_lookup()
    for source, target in zip(route, route[1:]):
        symbol = lookup.get(frozenset((source, target)))
        if not symbol:
            raise ValueError(f"Missing Spot pair {source}/{target}")
        if fee_status.get(symbol) != "VERIFIED":
            raise ValueError(f"Fee unverified: {symbol}")
        if symbol not in books or info.get(symbol, {}).get("order_book_status") != "PASS":
            raise ValueError(f"Fresh order book unavailable: {symbol}")
        amount, leg = convert(amount, source, target, symbol, books[symbol])
        leg["order_book_age_seconds"] = info[symbol]["order_book_age_seconds"]
        legs.append(leg)
    profit = amount - initial
    pct = profit / initial * 100
    return {
        "route": " -> ".join(route), "starting_asset": start_asset,
        "starting_amount": initial, "final_amount": amount,
        "net_profit": profit, "net_profit_pct": pct,
        "status": "PROFITABLE" if pct >= MIN_PROFIT else "NOT_PROFITABLE",
        "legs": legs
    }


def run_cycle():
    refresh_fees()
    routes, missing = discover_routes()
    symbols = sorted({s for r in routes for s in route_symbols(r)})
    books, info = get_books(symbols)
    results = []
    for route in routes:
        try:
            results.append(evaluate(route, books, info))
        except Exception as exc:
            results.append({"route": " -> ".join(route), "starting_asset": route[0],
                            "status": "REJECTED", "reason": str(exc)})
    winners = sorted([r for r in results if r.get("status") == "PROFITABLE"],
                     key=lambda r: r["net_profit_pct"], reverse=True)
    with lock:
        cycle = state["cycle"] + 1
        state.update({
            "running": True, "cycle": cycle, "last_scan_utc": utc_now(),
            "assets": ASSETS, "starting_amounts": START_AMOUNTS,
            "eligible_pair_count": len(markets), "markets": info,
            "routes": results, "best_opportunities": winners[:5],
            "missing_triangles": missing, "last_error": None
        })
    lines = [
        "MATU - DYNAMIC TRIANGULAR SCAN",
        f"Cycle: #{cycle}",
        f"Assets: {', '.join(ASSETS)}",
        f"Active Spot pairs: {len(markets)}",
        f"Triangles discovered: {len(routes) // 6}",
        f"Directed routes tested: {len(results)}",
        f"Profitable routes: {len(winners)}"
    ]
    lines += [f"Starting amount: {v:g} {k}" for k, v in START_AMOUNTS.items()]
    for r in results:
        if r["status"] == "REJECTED":
            lines.append(f"{r['route']}: REJECTED - {r['reason']}")
        else:
            lines.append(f"{r['route']}: {r['status']} | {r['net_profit_pct']:.5f}% | "
                         f"Final {r['final_amount']:.10g} {r['starting_asset']}")
    if winners:
        b = winners[0]
        lines.append(f"BEST: {b['route']} | {b['net_profit_pct']:.5f}% | "
                     f"{b['net_profit']:.10g} {b['starting_asset']}")
    else:
        lines.append("BEST: No route met the configured net-profit threshold.")
    lines.append("MODE: READ-ONLY - NO ORDERS")
    report = "\n".join(lines)
    log.info(report.replace("\n", " | "))
    if SEND_REPORTS:
        notify(report)


def scanner_loop():
    global exchange
    while True:
        try:
            if exchange is None:
                exchange = connect()
                load_spot_markets()
                refresh_fees(force=True)
            run_cycle()
        except Exception as exc:
            log.exception("Scanner error: %s", exc)
            with lock:
                state["running"] = False
                state["last_error"] = str(exc)
            try:
                if exchange:
                    exchange.close()
            except Exception:
                pass
            exchange = None
            time.sleep(10)
        time.sleep(SCAN_INTERVAL)


def start_scanner_once():
    global scanner_thread
    with lock:
        if scanner_thread is None or not scanner_thread.is_alive():
            scanner_thread = threading.Thread(target=scanner_loop,
                                              name="matu-scanner", daemon=True)
            scanner_thread.start()
            log.info("MATU background scanner started")


@app.route("/")
def home():
    return jsonify({"app": APP_NAME, "mode": "READ-ONLY",
                    "message": "Dynamic Bitget triangular scanner running",
                    "endpoints": ["/ping", "/status", "/markets"]})


@app.route("/ping")
def ping():
    return jsonify({"status": "ok", "time_utc": utc_now()})


@app.route("/status")
def status():
    with lock:
        return jsonify({k: state[k] for k in
                        ("app", "mode", "running", "cycle", "last_scan_utc",
                         "assets", "eligible_pair_count", "last_error")})


@app.route("/markets")
def markets_endpoint():
    with lock:
        return jsonify({
            "app": APP_NAME, "mode": "READ-ONLY", "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"], "assets": state["assets"],
            "starting_amounts": state["starting_amounts"],
            "eligible_pair_count": state["eligible_pair_count"],
            "markets": state["markets"], "routes": state["routes"],
            "missing_triangles": state["missing_triangles"],
            "best_opportunities": state["best_opportunities"],
            "last_error": state["last_error"],
            "note": "Order-book simulation only; no orders are placed."
        })


# Starting here also supports Gunicorn importing app:app.
start_scanner_once()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, threaded=True)
