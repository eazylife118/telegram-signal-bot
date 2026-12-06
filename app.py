import os
import time
import logging
import threading
from datetime import datetime, timezone
from itertools import combinations, permutations

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET TRIANGULAR ARBITRAGE TESTER
# DYNAMIC STARTING ASSET | USDT-EQUIVALENT STARTING CAPITAL
# STAGE 1: USDT, BTC, ETH, SOL
# READ-ONLY: NEVER PLACES ORDERS OR MOVES FUNDS
# ============================================================

APP_NAME = "MATU"
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
FEE_REFRESH_SECONDS = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY_SECONDS = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))
START_CAPITAL_USDT = max(
    1.0,
    float(os.getenv("START_CAPITAL_USDT", os.getenv("START_AMOUNT_USDT", "20")))
)
ORDER_BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_DATA_AGE_SECONDS = max(1, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_DEPTH_SLIPPAGE_PCT = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.5")))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
SEND_CYCLE_REPORTS = os.getenv("SEND_CYCLE_REPORTS", "true").lower() == "true"
PORT = int(os.getenv("PORT", "10000"))

# Stage 1 only. Expand this list to all eligible coins after this stage is validated.
ASSETS = {"USDT", "BTC", "ETH", "SOL"}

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
    "assets": sorted(ASSETS),
    "routes_discovered": 0,
    "markets": {},
    "routes": [],
    "best_opportunity": None,
    "last_error": None,
}

exchange = None
market_symbols = set()
ROUTES = []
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
        result = response.json()
        if not result.get("ok"):
            log.warning("Telegram API did not confirm message delivery.")
            return False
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


def symbol_for_conversion(source, target):
    """Return the active market symbol used to convert source into target."""
    direct = f"{target}/{source}"  # source is quote; buy target base
    inverse = f"{source}/{target}"  # source is base; sell into target quote
    if direct in market_symbols:
        return direct
    if inverse in market_symbols:
        return inverse
    return None


def discover_routes():
    """Find every complete three-asset triangle and all six directed routes."""
    discovered = []
    for triangle in combinations(sorted(ASSETS), 3):
        a, b, c = triangle
        if not (
            symbol_for_conversion(a, b)
            and symbol_for_conversion(b, c)
            and symbol_for_conversion(c, a)
        ):
            continue
        for order in permutations((a, b, c), 3):
            route = [order[0], order[1], order[2], order[0]]
            discovered.append(route)
    # Keep deterministic order and remove any duplicate route definitions.
    unique = {tuple(route): route for route in discovered}
    return [unique[key] for key in sorted(unique)]


def load_markets():
    global market_symbols, ROUTES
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
    ROUTES = discover_routes()
    log.info("Eligible active Spot markets among stage-one assets: %s", len(market_symbols))
    log.info("Dynamic triangles discovered: %s", len(ROUTES) // 6)
    log.info("Directed routes discovered: %s", len(ROUTES))
    for route in ROUTES:
        log.info("Route discovered: %s", " -> ".join(route))


def required_symbols_for_routes():
    required = set()
    for route in ROUTES:
        for source, target in zip(route, route[1:]):
            symbol = symbol_for_conversion(source, target)
            if symbol:
                required.add(symbol)
    return sorted(required)


def valuation_symbols():
    """Markets used only to size each starting asset at START_CAPITAL_USDT."""
    symbols = set()
    for asset in ASSETS:
        if asset == "USDT":
            continue
        symbol = symbol_for_conversion(asset, "USDT")
        if symbol:
            symbols.add(symbol)
    return sorted(symbols)


def refresh_fees(force=False):
    global fees, fee_status, last_fee_refresh
    now = time.time()
    required = required_symbols_for_routes()
    interval = FEE_REFRESH_SECONDS if required and all(
        fee_status.get(symbol) == "VERIFIED" for symbol in required
    ) else FEE_RETRY_SECONDS
    if not force and now - last_fee_refresh < interval:
        return
    for symbol in required:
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
    Convert the complete input amount through one order book.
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


def starting_amount_for_asset(asset, books):
    """Size the route's starting quantity to approximately START_CAPITAL_USDT.

    The midpoint of a fresh asset/USDT order book is used only as a neutral
    valuation reference. It is not an extra simulated trade and no extra fee
    is charged for this sizing calculation.
    """
    if asset == "USDT":
        return START_CAPITAL_USDT, START_CAPITAL_USDT

    symbol = symbol_for_conversion(asset, "USDT")
    if not symbol:
        raise ValueError(f"No active {asset}/USDT valuation market")
    if symbol not in books:
        raise ValueError(f"No valuation order book for {asset} ({symbol})")

    book, age = books[symbol]
    if age is None:
        raise ValueError(f"Exchange timestamp unavailable for valuation pair {symbol}")
    if age > MAX_DATA_AGE_SECONDS:
        raise ValueError(f"Stale valuation order book for {symbol}: {age:.2f}s")

    market = exchange.market(symbol)
    base, quote = market["base"], market["quote"]
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    if not bids or not asks:
        raise ValueError(f"Empty valuation order book for {symbol}")

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    if best_bid <= 0 or best_ask <= 0 or best_bid > best_ask:
        raise ValueError(f"Invalid valuation prices for {symbol}")
    midpoint = (best_bid + best_ask) / 2.0

    if base == asset and quote == "USDT":
        usdt_per_asset = midpoint
    elif base == "USDT" and quote == asset:
        usdt_per_asset = 1.0 / midpoint
    else:
        raise ValueError(f"{symbol} is not a valid {asset}/USDT valuation pair")

    if usdt_per_asset <= 0:
        raise ValueError(f"Invalid USDT valuation for {asset}")

    return START_CAPITAL_USDT / usdt_per_asset, usdt_per_asset


def evaluate_route(route, books, start_amount, start_value_usdt, start_price_usdt):
    amount = start_amount
    legs = []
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

    profit_asset = amount - start_amount
    profit_pct = profit_asset / start_amount * 100
    profit_usdt_estimate = profit_asset * start_price_usdt
    final_value_usdt_estimate = amount * start_price_usdt
    return {
        "route": " -> ".join(route),
        "starting_asset": route[0],
        "start_amount": start_amount,
        "start_value_usdt": start_value_usdt,
        "start_price_usdt": start_price_usdt,
        "final_amount": amount,
        "final_value_usdt_estimate": final_value_usdt_estimate,
        "net_profit_asset": profit_asset,
        "net_profit_usdt_estimate": profit_usdt_estimate,
        "net_profit_pct": profit_pct,
        "legs": legs,
        "status": "PROFITABLE" if profit_pct >= MIN_NET_PROFIT_PCT else "NOT_PROFITABLE",
    }


def scan_once():
    with state_lock:
        state["cycle"] += 1
        cycle = state["cycle"]

    refresh_fees()
    route_symbols = required_symbols_for_routes()
    all_symbols = sorted(set(route_symbols) | set(valuation_symbols()))
    books = {}
    market_results = {}

    for symbol in all_symbols:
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
                "fee_status": fee_status.get(symbol, "NOT_REQUIRED_FOR_VALUATION"),
                "taker_fee": fees.get(symbol),
            }
            books[symbol] = (book, age)
        except Exception as exc:
            market_results[symbol] = {
                "market_status": "ACTIVE_SPOT",
                "order_book_status": "FAIL",
                "error": str(exc),
                "fee_status": fee_status.get(symbol, "NOT_REQUIRED_FOR_VALUATION"),
            }

    # Calculate each starting asset's quantity from the same USDT capital value.
    starting_amounts = {}
    starting_prices = {}
    starting_errors = {}
    for asset in sorted(ASSETS):
        try:
            amount, usdt_per_asset = starting_amount_for_asset(asset, books)
            starting_amounts[asset] = amount
            starting_prices[asset] = usdt_per_asset
        except Exception as exc:
            starting_errors[asset] = str(exc)

    route_results = []
    for route in ROUTES:
        start_asset = route[0]
        if start_asset not in starting_amounts:
            route_results.append({
                "route": " -> ".join(route),
                "starting_asset": start_asset,
                "status": "REJECTED",
                "reason": starting_errors.get(start_asset, "Starting amount unavailable"),
            })
            continue
        try:
            route_results.append(evaluate_route(
                route,
                books,
                starting_amounts[start_asset],
                START_CAPITAL_USDT,
                starting_prices[start_asset],
            ))
        except Exception as exc:
            route_results.append({
                "route": " -> ".join(route),
                "starting_asset": start_asset,
                "start_amount": starting_amounts[start_asset],
                "start_value_usdt": START_CAPITAL_USDT,
                "status": "REJECTED",
                "reason": str(exc),
            })

    profitable = [item for item in route_results if item.get("status") == "PROFITABLE"]
    best = max(profitable, key=lambda item: item["net_profit_pct"]) if profitable else None

    snapshot = {
        "app": APP_NAME,
        "mode": "READ-ONLY",
        "cycle": cycle,
        "scan_time_utc": utc_now(),
        "starting_capital_usdt_equivalent": START_CAPITAL_USDT,
        "starting_amounts": starting_amounts,
        "starting_amount_errors": starting_errors,
        "assets": sorted(ASSETS),
        "triangles_discovered": len(ROUTES) // 6,
        "directed_routes_tested": len(route_results),
        "markets_tested": len(all_symbols),
        "markets": market_results,
        "routes": route_results,
        "best_opportunity": best,
        "profitable_routes": len(profitable),
        "note": "Simulation only. No orders are placed. Starting quantities are valued using fresh order-book midpoints.",
    }

    with state_lock:
        state.update({
            "running": True,
            "last_scan_utc": snapshot["scan_time_utc"],
            "routes_discovered": len(ROUTES),
            "markets": market_results,
            "routes": route_results,
            "best_opportunity": best,
            "last_error": None,
        })

    lines = [
        "MATU - DYNAMIC BITGET TRIANGULAR SCAN",
        f"Cycle: #{cycle}",
        f"Assets: {', '.join(sorted(ASSETS))}",
        f"Triangles discovered: {len(ROUTES) // 6}",
        f"Directed routes tested: {len(route_results)}",
        f"Starting capital per route: {START_CAPITAL_USDT:.2f} USDT equivalent",
        f"Profitable routes: {len(profitable)}",
        "",
        "STARTING AMOUNTS (LIVE VALUATION):",
    ]
    for asset in sorted(ASSETS):
        if asset in starting_amounts:
            lines.append(
                f"{asset}: {starting_amounts[asset]:.12g} {asset} "
                f"(approximately {START_CAPITAL_USDT:.2f} USDT)"
            )
        else:
            lines.append(f"{asset}: UNAVAILABLE - {starting_errors.get(asset, 'Unknown reason')}")

    lines.append("")
    for item in route_results:
        if item.get("status") == "REJECTED":
            lines.append(f"{item['route']}: REJECTED - {item['reason']}")
        else:
            lines.append(
                f"{item['route']}: {item['status']} | "
                f"Start: {item['start_amount']:.12g} {item['starting_asset']} "
                f"(~{item['start_value_usdt']:.2f} USDT) | "
                f"Net: {item['net_profit_pct']:.4f}% | "
                f"Profit: {item['net_profit_asset']:.12g} {item['starting_asset']}"
            )
    if best:
        lines.append(
            f"BEST: {best['route']} | "
            f"Profit: {best['net_profit_asset']:.12g} {best['starting_asset']} "
            f"(~{best['net_profit_usdt_estimate']:.8f} USDT) "
            f"({best['net_profit_pct']:.4f}%)"
        )
    else:
        lines.append("BEST: No route met the configured net-profit threshold.")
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
        "message": "Bitget dynamic triangular arbitrage tester is running.",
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
            "assets": state["assets"],
            "triangles_discovered": state.get("routes_discovered", 0) // 6,
            "directed_routes_discovered": state.get("routes_discovered", 0),
            "profitable_routes": sum(
                1 for route in state["routes"] if route.get("status") == "PROFITABLE"
            ),
            "last_error": state["last_error"],
        })


@app.route("/markets")
def markets():
    with state_lock:
        return jsonify({
            "app": state["app"],
            "mode": state["mode"],
            "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"],
            "assets": state["assets"],
            "routes_discovered": state.get("routes_discovered", 0),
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
