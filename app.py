import os
import time
import logging
import threading
from datetime import datetime, timezone

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET TRIANGULAR ARBITRAGE TESTER
# STAGE 1: BTC, ETH, SOL
# READ-ONLY: NEVER PLACES ORDERS OR MOVES FUNDS
# ============================================================

APP_NAME = "MATU"
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
FEE_REFRESH_SECONDS = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY_SECONDS = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))
START_AMOUNT_USDT = max(1.0, float(os.getenv("START_AMOUNT_USDT", "20")))
ORDER_BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_DATA_AGE_SECONDS = max(1, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_DEPTH_SLIPPAGE_PCT = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.5")))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
SEND_CYCLE_REPORTS = os.getenv("SEND_CYCLE_REPORTS", "true").lower() == "true"
PORT = int(os.getenv("PORT", "10000"))

# The three test assets plus USDT. Cross-pairs are required for triangles.
ASSETS = {"USDT", "BTC", "ETH", "SOL"}
ROUTES = [
    ["USDT", "BTC", "ETH", "USDT"],
    ["USDT", "BTC", "SOL", "USDT"],
    ["USDT", "ETH", "SOL", "USDT"],
]

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(APP_NAME)

app = Flask(__name__)
state_lock = threading.Lock()
state = {
    "app": APP_NAME,
    "mode": "READ-ONLY",
    "running": False,
    "cycle": 0,
    "last_scan_utc": None,
    "markets": {},
    "routes": [],
    "best_opportunity": None,
    "last_error": None,
}

exchange = None
market_symbols = set()
fees = {}
fee_status = {}
last_fee_refresh = 0.0
telegram_session = requests.Session()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def send_telegram(message):
    token = os.getenv("BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
    if not token or not chat_id:
        log.info("Telegram not configured; report kept in MATU status.")
        return False
    try:
        response = telegram_session.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message},
            timeout=12,
        )
        response.raise_for_status()
        return True
    except Exception as exc:
        log.warning("Telegram send failed: %s", exc)
        return False


def create_exchange():
    config = {
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "spot"},
    }
    key = os.getenv("BITGET_API_KEY")
    secret = os.getenv("BITGET_SECRET")
    password = os.getenv("BITGET_PASSPHRASE") or os.getenv("BITGET_PASSWORD")
    if key and secret and password:
        config.update({"apiKey": key, "secret": secret, "password": password})
        log.info("Bitget credentials detected; account-specific fee lookup enabled.")
    else:
        log.warning(
            "Bitget credentials incomplete. Public market data may work, "
            "but fees will remain UNVERIFIED and routes will not be approved."
        )
    return ccxt.bitget(config)


def load_markets():
    global market_symbols
    exchange.load_markets(reload=True)
    market_symbols = set()
    for symbol, market in exchange.markets.items():
        if (
            market.get("spot") is True
            and market.get("active") is True
            and market.get("base") in ASSETS
            and market.get("quote") in ASSETS
        ):
            market_symbols.add(symbol)
    log.info("Eligible active Spot markets among test assets: %s", len(market_symbols))


def required_symbols_for_routes():
    required = set()
    for route in ROUTES:
        for source, target in zip(route, route[1:]):
            direct = f"{target}/{source}"
            inverse = f"{source}/{target}"
            if direct in market_symbols:
                required.add(direct)
            elif inverse in market_symbols:
                required.add(inverse)
    return sorted(required)


def refresh_fees(force=False):
    global fees, fee_status, last_fee_refresh
    now = time.time()
    interval = FEE_REFRESH_SECONDS if all(
        fee_status.get(s) == "VERIFIED" for s in required_symbols_for_routes()
    ) else FEE_RETRY_SECONDS
    if not force and now - last_fee_refresh < interval:
        return
    symbols = required_symbols_for_routes()
    for symbol in symbols:
        try:
            result = exchange.fetch_trading_fee(symbol)
            taker = result.get("taker")
            if taker is None:
                raise ValueError("Bitget did not return a taker fee")
            taker = float(taker)
            if not 0 <= taker < 0.1:
                raise ValueError(f"Unexpected taker fee value: {taker}")
            fees[symbol] = taker
            fee_status[symbol] = "VERIFIED"
            log.info("Fee verified | %s | taker=%.6f", symbol, taker)
        except Exception as exc:
            fee_status[symbol] = "UNVERIFIED"
            fees.pop(symbol, None)
            log.warning("Fee verification failed | %s | %s", symbol, exc)
    last_fee_refresh = now


def timestamp_age_ms(timestamp):
    if timestamp is None:
        return None
    try:
        ts = float(timestamp)
        if ts > 10_000_000_000:
            ts /= 1000.0
        return max(0.0, time.time() - ts)
    except (TypeError, ValueError):
        return None


def get_book(symbol):
    book = exchange.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    age = timestamp_age_ms(book.get("timestamp"))
    return book, age


def convert_with_book(amount_in, source, target, symbol, book, fee_rate):
    """
    Convert a complete input amount through one order book.
    Fees are conservatively deducted from the received asset on every leg.
    Returns conversion details or raises ValueError.
    """
    market = exchange.market(symbol)
    base, quote = market["base"], market["quote"]

    if source == base and target == quote:
        levels = book.get("bids") or []
        if not levels:
            raise ValueError("No bid levels")
        remaining = amount_in
        gross_out = 0.0
        filled = 0.0
        best_price = float(levels[0][0])
        for price, quantity in levels:
            price, quantity = float(price), float(quantity)
            take = min(remaining, quantity)
            gross_out += take * price
            filled += take
            remaining -= take
            if remaining <= max(1e-12, amount_in * 1e-10):
                break
        if remaining > max(1e-12, amount_in * 1e-10):
            raise ValueError("Insufficient bid depth for full input")
        average_price = gross_out / filled
        slippage_pct = max(0.0, (best_price - average_price) / best_price * 100)
        gross_received = gross_out

    elif source == quote and target == base:
        levels = book.get("asks") or []
        if not levels:
            raise ValueError("No ask levels")
        remaining = amount_in
        gross_received = 0.0
        spent = 0.0
        best_price = float(levels[0][0])
        for price, quantity in levels:
            price, quantity = float(price), float(quantity)
            level_cost = price * quantity
            take_cost = min(remaining, level_cost)
            gross_received += take_cost / price
            spent += take_cost
            remaining -= take_cost
            if remaining <= max(1e-12, amount_in * 1e-10):
                break
        if remaining > max(1e-12, amount_in * 1e-10):
            raise ValueError("Insufficient ask depth for full input")
        average_price = spent / gross_received
        slippage_pct = max(0.0, (average_price - best_price) / best_price * 100)

    else:
        raise ValueError(f"Pair {symbol} cannot convert {source} to {target}")

    if slippage_pct > MAX_DEPTH_SLIPPAGE_PCT:
        raise ValueError(
            f"Slippage {slippage_pct:.4f}% exceeds "
            f"{MAX_DEPTH_SLIPPAGE_PCT:.4f}%"
        )

    net_received = gross_received * (1.0 - fee_rate)
    return {
        "symbol": symbol,
        "from": source,
        "to": target,
        "input": amount_in,
        "gross_output": gross_received,
        "fee_rate": fee_rate,
        "net_output": net_received,
        "average_price": average_price,
        "slippage_pct": slippage_pct,
    }


def symbol_for_conversion(source, target):
    direct = f"{target}/{source}"  # source is quote; buy target base
    inverse = f"{source}/{target}"  # source is base; sell into target quote
    if direct in market_symbols:
        return direct
    if inverse in market_symbols:
        return inverse
    return None


def evaluate_route(route, books):
    amount = START_AMOUNT_USDT
    legs = []
    total_slippage = 0.0
    for source, target in zip(route, route[1:]):
        symbol = symbol_for_conversion(source, target)
        if not symbol:
            raise ValueError(f"Missing active Spot pair for {source} to {target}")
        if fee_status.get(symbol) != "VERIFIED" or symbol not in fees:
            raise ValueError(f"Fee not verified for {symbol}")
        if symbol not in books:
            raise ValueError(f"No live order book for {symbol}")
        book, age = books[symbol]
        if age is None:
            raise ValueError(f"Exchange timestamp unavailable for {symbol}")
        if age > MAX_DATA_AGE_SECONDS:
            raise ValueError(f"Stale order book for {symbol}: {age:.2f}s")
        leg = convert_with_book(amount, source, target, symbol, book, fees[symbol])
        leg["order_book_age_seconds"] = round(age, 3)
        legs.append(leg)
        amount = leg["net_output"]
        total_slippage += leg["slippage_pct"]

    profit = amount - START_AMOUNT_USDT
    profit_pct = profit / START_AMOUNT_USDT * 100
    return {
        "route": " -> ".join(route),
        "start_amount_usdt": START_AMOUNT_USDT,
        "final_amount_usdt": amount,
        "net_profit_usdt": profit,
        "net_profit_pct": profit_pct,
        "legs": legs,
        "status": "PROFITABLE" if profit_pct >= MIN_NET_PROFIT_PCT else "NOT_PROFITABLE",
    }


def scan_once():
    global state
    with state_lock:
        state["cycle"] += 1
        cycle = state["cycle"]
    refresh_fees()
    symbols = required_symbols_for_routes()
    books = {}
    market_results = {}

    for symbol in symbols:
        try:
            book, age = get_book(symbol)
            if age is None:
                timestamp_status = "UNAVAILABLE"
            elif age > MAX_DATA_AGE_SECONDS:
                timestamp_status = "STALE"
            else:
                timestamp_status = "FRESH"
            valid_sides = bool(book.get("bids")) and bool(book.get("asks"))
            market_results[symbol] = {
                "market_status": "ACTIVE_SPOT",
                "best_bid": book["bids"][0][0] if book.get("bids") else None,
                "best_ask": book["asks"][0][0] if book.get("asks") else None,
                "order_book_age_seconds": round(age, 3) if age is not None else None,
                "timestamp_status": timestamp_status,
                "order_book_status": (
                    "PASS" if valid_sides and timestamp_status == "FRESH" else "FAIL"
                ),
                "fee_status": fee_status.get(symbol, "UNVERIFIED"),
                "taker_fee": fees.get(symbol),
            }
            books[symbol] = (book, age)
        except Exception as exc:
            market_results[symbol] = {
                "market_status": "ACTIVE_SPOT",
                "order_book_status": "FAIL",
                "error": str(exc),
                "fee_status": fee_status.get(symbol, "UNVERIFIED"),
            }

    route_results = []
    for route in ROUTES:
        try:
            route_results.append(evaluate_route(route, books))
        except Exception as exc:
            route_results.append({
                "route": " -> ".join(route),
                "status": "REJECTED",
                "reason": str(exc),
            })

    profitable = [
        item for item in route_results
        if item.get("status") == "PROFITABLE"
    ]
    best = max(profitable, key=lambda item: item["net_profit_pct"]) if profitable else None

    snapshot = {
        "app": APP_NAME,
        "mode": "READ-ONLY",
        "cycle": cycle,
        "scan_time_utc": utc_now(),
        "start_amount_usdt": START_AMOUNT_USDT,
        "markets_tested": len(symbols),
        "markets": market_results,
        "routes": route_results,
        "best_opportunity": best,
        "profitable_routes": len(profitable),
        "note": "Simulation only. No orders are placed.",
    }
    with state_lock:
        state.update({
            "running": True,
            "last_scan_utc": snapshot["scan_time_utc"],
            "markets": market_results,
            "routes": route_results,
            "best_opportunity": best,
            "last_error": None,
        })

    lines = [
        "MATU - BITGET TRIANGULAR TEST",
        f"Cycle: #{cycle}",
        f"Markets checked: {len(symbols)}",
        f"Starting amount: {START_AMOUNT_USDT:.2f} USDT",
        f"Profitable routes: {len(profitable)}",
    ]
    for item in route_results:
        if item.get("status") == "REJECTED":
            lines.append(f"{item['route']}: REJECTED - {item['reason']}")
        else:
            lines.append(
                f"{item['route']}: {item['status']} | "
                f"Net: {item['net_profit_pct']:.4f}% | "
                f"Final: {item['final_amount_usdt']:.8f}"
            )
    if best:
        lines.append(
            f"BEST: {best['route']} | "
            f"Profit: {best['net_profit_usdt']:.8f} USDT "
            f"({best['net_profit_pct']:.4f}%)"
        )
    else:
        lines.append("BEST: No route met the net-profit threshold.")
    lines.append("MODE: READ-ONLY - NO TRADES")
    report = "\n".join(lines)
    log.info(report.replace("\n", " | "))
    if SEND_CYCLE_REPORTS:
        send_telegram(report)
    return snapshot


def scanner_loop():
    global exchange
    while True:
        try:
            if exchange is None:
                exchange = create_exchange()
                load_markets()
                refresh_fees(force=True)
            scan_once()
        except Exception as exc:
            log.exception("Scanner cycle failed: %s", exc)
            with state_lock:
                state["last_error"] = str(exc)
                state["running"] = False
            try:
                if exchange:
                    exchange.close()
            except Exception:
                pass
            exchange = None
            time.sleep(10)
        time.sleep(SCAN_INTERVAL)


@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME,
        "message": "Bitget triangular arbitrage tester is running.",
        "mode": "READ-ONLY",
        "endpoints": ["/ping", "/status", "/markets"],
    })


@app.route("/ping")
def ping():
    return jsonify({"status": "ok", "app": APP_NAME, "time_utc": utc_now()})


@app.route("/status")
def status():
    with state_lock:
        return jsonify({
            "app": state["app"],
            "mode": state["mode"],
            "running": state["running"],
            "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"],
            "last_error": state["last_error"],
            "profitable_routes": sum(
                1 for r in state["routes"] if r.get("status") == "PROFITABLE"
            ),
        })


@app.route("/markets")
def markets():
    with state_lock:
        return jsonify({
            "app": state["app"],
            "mode": state["mode"],
            "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"],
            "markets": state["markets"],
            "routes": state["routes"],
            "best_opportunity": state["best_opportunity"],
            "last_error": state["last_error"],
        })


def start_background_scanner():
    thread = threading.Thread(target=scanner_loop, name="matu-scanner", daemon=True)
    thread.start()


if __name__ == "__main__":
    start_background_scanner()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
