
import os
import time
import asyncio
import logging
import threading
from collections import defaultdict

import ccxt.pro as ccxtpro
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - TWO EXCHANGE TRIANGULAR ARBITRAGE SCANNER
# BINGX + BITGET ONLY
# LIVE SPOT WEBSOCKETS
# STRICT READ-ONLY - NO ORDERS OR TRANSFERS
# ============================================================

app = Flask(__name__)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("MATU")

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID", "").strip()
    or os.getenv("CHAT_ID", "").strip()
)

MIN_NET_PROFIT_PCT = float(
    os.getenv("MIN_NET_PROFIT_PCT", "1.0")
)

ROUTE_SCAN_INTERVAL = max(
    1, int(os.getenv("ROUTE_SCAN_INTERVAL_SECONDS", "10"))
)

ORDER_BOOK_LIMIT = max(
    5, min(100, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
)

BOOK_MAX_AGE = max(
    5, int(os.getenv("BOOK_MAX_AGE_SECONDS", "20"))
)

MAX_BOOK_SKEW = max(
    1, int(os.getenv("MAX_BOOK_SKEW_SECONDS", "5"))
)

FEE_CACHE_SECONDS = max(
    300, int(os.getenv("FEE_CACHE_SECONDS", "3600"))
)

FEE_RETRY_SECONDS = 300

ALERT_COOLDOWN = max(
    60, int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800"))
)

MAX_ROUTES = max(100, int(os.getenv("MAX_ROUTES", "5000")))

MAX_INFLIGHT = max(
    5, int(os.getenv("MAX_INFLIGHT_PER_EXCHANGE", "50"))
)

ALERT_BATCH_SECONDS = 1.0

# Only two exchanges.
EXCHANGE_CONFIG = {
    "bingx": {
        "key": "BINGX_API_KEY",
        "secret": "BINGX_SECRET",
    },
    "bitget": {
        "key": "BITGET_API_KEY",
        "secret": "BITGET_SECRET",
        "password_names": (
            "BITGET_PASSWORD",
            "BITGET_PASSPHRASE",
        ),
    },
}

# Reduced WebSocket symbol limits to control subscriptions.
WS_LIMITS = {
    "bingx": 44,
    "bitget": 40,
}

# Bitget subscriptions are started gradually.
BITGET_SUBSCRIPTION_DELAY = 0.3

QUOTE_BUDGETS = {
    "USDT": float(os.getenv("BUDGET_USDT", "20")),
    "USDC": float(os.getenv("BUDGET_USDC", "20")),
    "BTC": float(os.getenv("BUDGET_BTC", "0.0002")),
    "ETH": float(os.getenv("BUDGET_ETH", "0.01")),
    "EUR": float(os.getenv("BUDGET_EUR", "20")),
    "USD": float(os.getenv("BUDGET_USD", "20")),
    "NGN": float(os.getenv("BUDGET_NGN", "20000")),
}

EXCHANGES = {}
EXCHANGE_TESTS = {}
PENDING_BEST = {}
PENDING_SINCE = {}
ALERT_TIMES = {}

STATE = {
    "status": "starting",
    "strategy": "triangular_only",
    "automatic_trading": False,
    "exchanges_tested": 2,
    "exchanges_working": 0,
    "exchanges_failed": 0,
    "spot_markets": 0,
    "triangular_routes": 0,
    "websocket_symbols": 0,
    "live_book_updates": 0,
    "verified_opportunities": 0,
    "alerts_sent": 0,
    "fee_errors": 0,
    "websocket_errors": 0,
    "disabled_symbols": 0,
    "route_scan_interval_seconds": ROUTE_SCAN_INTERVAL,
    "last_update": None,
    "last_route_scan": None,
}

STOP_EVENT = threading.Event()
START_LOCK = threading.Lock()
SCANNER_STARTED = False


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        log.warning("Telegram is not configured.")
        return False

    try:
        response = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            json={
                "chat_id": CHAT_ID,
                "text": message,
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        response.raise_for_status()
        return True

    except Exception as exc:
        log.error("Telegram error: %s", str(exc)[:180])
        return False


# ============================================================
# EXCHANGE CONFIGURATION
# ============================================================

def get_exchange_config(exchange_id):
    names = EXCHANGE_CONFIG[exchange_id]

    api_key = os.getenv(names["key"], "").strip()
    secret = os.getenv(names["secret"], "").strip()

    config = {
        "enableRateLimit": True,
        "timeout": 30000,
        "options": {"defaultType": "spot"},
    }

    if not api_key and not secret:
        log.warning(
            "%s using public access; account fees unavailable",
            exchange_id,
        )
        return config

    if not api_key or not secret:
        log.warning(
            "%s incomplete API credentials; using public access",
            exchange_id,
        )
        return config

    config["apiKey"] = api_key
    config["secret"] = secret

    if exchange_id == "bitget":
        password = ""

        for name in names["password_names"]:
            password = os.getenv(name, "").strip()
            if password:
                break

        if not password:
            log.warning(
                "Bitget passphrase missing; using public access"
            )
            return {
                "enableRateLimit": True,
                "timeout": 30000,
                "options": {"defaultType": "spot"},
            }

        config["password"] = password

    log.info(
        "%s authenticated read-only fee access configured",
        exchange_id,
    )

    return config


def has_fee_credentials(exchange_id):
    names = EXCHANGE_CONFIG[exchange_id]

    if not os.getenv(names["key"], "").strip():
        return False

    if not os.getenv(names["secret"], "").strip():
        return False

    if exchange_id == "bitget":
        return any(
            os.getenv(name, "").strip()
            for name in names["password_names"]
        )

    return True


# ============================================================
# TRIANGULAR ROUTE GENERATION
# ============================================================

def route_priority(route):
    preferred = {"USDT", "USDC", "BTC", "ETH", "USD"}

    score = 10 if route["start"] in preferred else 0

    for edge in route["edges"]:
        if edge["source"] in preferred:
            score += 2
        if edge["target"] in preferred:
            score += 2

    return score


def build_triangular_routes(markets):
    graph = defaultdict(list)

    eligible = {
        symbol: market
        for symbol, market in markets.items()
        if market.get("spot") is True
        and market.get("active") is not False
        and market.get("base")
        and market.get("quote")
        and market["base"] != market["quote"]
    }

    for symbol, market in eligible.items():
        base = market["base"]
        quote = market["quote"]

        graph[quote].append({
            "symbol": symbol,
            "source": quote,
            "target": base,
            "side": "buy",
        })

        graph[base].append({
            "symbol": symbol,
            "source": base,
            "target": quote,
            "side": "sell",
        })

    routes = []
    seen = set()

    for start in QUOTE_BUDGETS:
        for first in graph.get(start, []):

            middle = first["target"]

            if middle == start:
                continue

            for second in graph.get(middle, []):

                end = second["target"]

                if end in (start, middle):
                    continue

                for third in graph.get(end, []):

                    if third["target"] != start:
                        continue

                    edges = [first, second, third]

                    symbols = [
                        edge["symbol"] for edge in edges
                    ]

                    if len(set(symbols)) != 3:
                        continue

                    key = (
                        start,
                        tuple(
                            (edge["symbol"], edge["side"])
                            for edge in edges
                        ),
                    )

                    if key in seen:
                        continue

                    seen.add(key)

                    routes.append({
                        "start": start,
                        "budget": QUOTE_BUDGETS[start],
                        "edges": edges,
                    })

    routes.sort(key=route_priority, reverse=True)

    return eligible, routes[:MAX_ROUTES]


def select_routes_for_websocket(routes, exchange_id):
    limit = WS_LIMITS[exchange_id]

    selected = []
    symbols = set()

    for route in routes:
        route_symbols = {
            edge["symbol"] for edge in route["edges"]
        }

        new_symbols = route_symbols - symbols

        if len(symbols) + len(new_symbols) > limit:
            continue

        selected.append(route)
        symbols.update(route_symbols)

    return selected, sorted(symbols)


# ============================================================
# ACTUAL ACCOUNT TAKER FEES
# NO ESTIMATED FEE FALLBACK
# ============================================================

async def get_actual_fee(item, symbol):
    if not item["fee_access"]:
        return None

    now = time.monotonic()

    cached = item["fees"].get(symbol)

    if cached and now < cached["expires"]:
        return cached["taker"]

    if now < item["fee_fail_until"].get(symbol, 0):
        return None

    lock = item["fee_locks"].setdefault(
        symbol, asyncio.Lock()
    )

    async with lock:

        cached = item["fees"].get(symbol)

        if cached and time.monotonic() < cached["expires"]:
            return cached["taker"]

        try:
            result = await item["client"].fetch_trading_fee(
                symbol
            )

            taker = result.get("taker") if result else None

            if taker is None:
                raise RuntimeError(
                    "Account taker fee not returned"
                )

            taker = float(taker)

            if not 0 <= taker < 0.1:
                raise RuntimeError(
                    "Invalid account taker fee"
                )

            item["fees"][symbol] = {
                "taker": taker,
                "expires": (
                    time.monotonic() + FEE_CACHE_SECONDS
                ),
            }

            log.info(
                "%s actual account fee %s: %.5f%%",
                item["id"],
                symbol,
                taker * 100,
            )

            return taker

        except Exception as exc:

            item["fee_fail_until"][symbol] = (
                time.monotonic() + FEE_RETRY_SECONDS
            )

            STATE["fee_errors"] += 1

            log.warning(
                "%s fee unavailable for %s: %s",
                item["id"],
                symbol,
                str(exc)[:150],
            )

            return None


# ============================================================
# ORDER BOOK CALCULATIONS
# ============================================================

def buy_from_book(asks, budget):
    remaining = budget
    acquired = 0.0
    spent = 0.0

    for price, available in asks or []:

        price = float(price)
        available = float(available)

        if price <= 0 or available <= 0:
            continue

        cost = min(remaining, price * available)

        acquired += cost / price
        spent += cost
        remaining -= cost

        if remaining <= max(1e-10, budget * 1e-8):
            break

    if spent <= 0:
        return None

    if remaining > budget * 0.005:
        return None

    return acquired, spent


def sell_into_book(bids, amount):
    remaining = amount
    proceeds = 0.0

    for price, available in bids or []:

        price = float(price)
        available = float(available)

        if price <= 0 or available <= 0:
            continue

        sold = min(remaining, available)

        proceeds += sold * price
        remaining -= sold

        if remaining <= max(1e-10, amount * 1e-8):
            break

    if proceeds <= 0:
        return None

    if remaining > amount * 0.005:
        return None

    return proceeds


def market_minimum_ok(market, amount, cost):
    limits = market.get("limits") or {}

    min_amount = (
        (limits.get("amount") or {}).get("min")
    )

    min_cost = (
        (limits.get("cost") or {}).get("min")
    )

    if min_amount is not None:
        if amount < float(min_amount):
            return False

    if min_cost is not None:
        if cost < float(min_cost):
            return False

    return True


def estimate_gross(route, books):
    amount = route["budget"]

    for edge in route["edges"]:

        entry = books.get(edge["symbol"])

        if not entry:
            return None

        book = entry["book"]

        if edge["side"] == "buy":

            asks = book.get("asks") or []

            if not asks:
                return None

            price = float(asks[0][0])

            if price <= 0:
                return None

            amount /= price

        else:

            bids = book.get("bids") or []

            if not bids:
                return None

            price = float(bids[0][0])

            if price <= 0:
                return None

            amount *= price

    return (amount / route["budget"] - 1) * 100


# ============================================================
# FULL THREE-LEG VERIFICATION
# ============================================================

async def verify_route(item, route):
    now = time.monotonic()

    entries = []

    for edge in route["edges"]:

        entry = item["books"].get(edge["symbol"])

        if not entry:
            return None

        if now - entry["received"] > BOOK_MAX_AGE:
            return None

        entries.append(entry)

    # Avoid combining books that were updated too far apart.
    received_times = [
        entry["received"] for entry in entries
    ]

    if max(received_times) - min(received_times) > MAX_BOOK_SKEW:
        return None

    # Optimistic top-of-book filter.
    gross = estimate_gross(route, item["books"])

    if gross is None or gross < MIN_NET_PROFIT_PCT:
        return None

    symbols = [
        edge["symbol"] for edge in route["edges"]
    ]

    fees = await asyncio.gather(*[
        get_actual_fee(item, symbol)
        for symbol in symbols
    ])

    if any(fee is None for fee in fees):
        return None

    amount = route["budget"]
    fee_details = []

    for edge, fee in zip(route["edges"], fees):

        symbol = edge["symbol"]
        market = item["markets"][symbol]
        book = item["books"][symbol]["book"]

        if edge["side"] == "buy":

            result = buy_from_book(
                book.get("asks"),
                amount,
            )

            if not result:
                return None

            output, spent = result

            if not market_minimum_ok(
                market, output, spent
            ):
                return None

        else:

            output = sell_into_book(
                book.get("bids"),
                amount,
            )

            if output is None:
                return None

            if not market_minimum_ok(
                market, amount, output
            ):
                return None

        # Conservative simulation:
        # Deduct fee from the asset received on each leg.
        output_after_fee = output * (1 - fee)

        if output_after_fee <= 0:
            return None

        amount = output_after_fee

        fee_details.append({
            "symbol": symbol,
            "rate": fee,
        })

    initial = route["budget"]
    net = amount - initial
    net_pct = (net / initial) * 100

    if net <= 0 or net_pct < MIN_NET_PROFIT_PCT:
        return None

    route_text = " -> ".join(
        [route["start"]]
        + [edge["target"] for edge in route["edges"]]
    )

    return {
        "exchange": item["id"],
        "route": route_text,
        "initial": initial,
        "final": amount,
        "net": net,
        "net_pct": net_pct,
        "fees": fee_details,
        "book_skew": max(received_times) - min(received_times),
    }


# ============================================================
# BEST OPPORTUNITY COLLECTION
# ============================================================

async def evaluate_route(item, route, route_key):
    try:
        result = await verify_route(item, route)

        if not result:
            return

        STATE["verified_opportunities"] += 1

        exchange_id = item["id"]

        current = PENDING_BEST.get(exchange_id)

        if (
            current is None
            or result["net_pct"] > current["net_pct"]
        ):
            PENDING_BEST[exchange_id] = result
            PENDING_SINCE[exchange_id] = time.monotonic()

    except Exception as exc:

        log.warning(
            "%s verification error: %s",
            item["id"],
            str(exc)[:150],
        )

    finally:
        item["inflight"].discard(route_key)


async def alert_dispatcher():
    while not STOP_EVENT.is_set():

        await asyncio.sleep(0.25)

        now = time.monotonic()

        for exchange_id in list(PENDING_BEST):

            since = PENDING_SINCE.get(exchange_id, now)

            if now - since < ALERT_BATCH_SECONDS:
                continue

            result = PENDING_BEST.pop(exchange_id, None)
            PENDING_SINCE.pop(exchange_id, None)

            if not result:
                continue

            alert_key = (
                exchange_id,
                result["route"],
            )

            if (
                now - ALERT_TIMES.get(alert_key, 0)
                < ALERT_COOLDOWN
            ):
                continue

            fee_text = "\n".join(
                f"{fee['symbol']}: "
                f"{fee['rate'] * 100:.5f}%"
                for fee in result["fees"]
            )

            message = (
                "MATU | BEST TRIANGULAR OPPORTUNITY\n\n"
                f"EXCHANGE: {exchange_id.upper()}\n"
                f"ROUTE: {result['route']}\n\n"
                f"Starting amount: "
                f"{result['initial']:.8g}\n"
                f"Simulated final amount: "
                f"{result['final']:.8g}\n"
                f"Simulated net result: "
                f"{result['net']:.8g}\n"
                f"Simulated net return: "
                f"{result['net_pct']:.4f}%\n\n"
                "ACTUAL ACCOUNT TAKER RATES:\n"
                f"{fee_text}\n\n"
                f"Book timestamp spread: "
                f"{result['book_skew']:.2f} seconds\n\n"
                "Three live order books checked.\n"
                "Available depth and market minimums checked.\n"
                "No estimated fee fallback.\n\n"
                "IMPORTANT: Fee deduction is simulated in the "
                "asset received on each leg. Exchange-specific "
                "fee currency or third-token discounts may differ. "
                "This is not a guaranteed executable profit.\n\n"
                "READ-ONLY. NO TRADE PLACED."
            )

            sent = await asyncio.to_thread(
                send_telegram,
                message,
            )

            if sent:

                ALERT_TIMES[alert_key] = now
                STATE["alerts_sent"] += 1

                log.info(
                    "%s best triangle alert sent: %.4f%%",
                    exchange_id,
                    result["net_pct"],
                )


# ============================================================
# WEBSOCKET MARKET MONITOR
# ============================================================

async def watch_market(item, symbol):
    exchange = item["client"]

    delay = 1
    unsupported_failures = 0

    while (
        not STOP_EVENT.is_set()
        and symbol not in item["disabled_symbols"]
    ):

        try:
            book = await exchange.watch_order_book(
                symbol,
                ORDER_BOOK_LIMIT,
            )

            if (
                not book
                or not book.get("bids")
                or not book.get("asks")
            ):
                continue

            item["books"][symbol] = {
                "book": book,
                "received": time.monotonic(),
            }

            STATE["live_book_updates"] += 1
            STATE["last_update"] = time.strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            delay = 1
            unsupported_failures = 0

            now = time.monotonic()

            for route in item["routes_by_symbol"].get(
                symbol, []
            ):

                route_key = tuple(
                    (edge["symbol"], edge["side"])
                    for edge in route["edges"]
                )

                if route_key in item["inflight"]:
                    continue

                last_check = item["route_last_eval"].get(
                    route_key, 0
                )

                if (
                    now - last_check
                    < ROUTE_SCAN_INTERVAL
                ):
                    continue

                if len(item["inflight"]) >= MAX_INFLIGHT:
                    break

                item["route_last_eval"][route_key] = now
                item["inflight"].add(route_key)

                STATE["last_route_scan"] = time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                asyncio.create_task(
                    evaluate_route(
                        item,
                        route,
                        route_key,
                    )
                )

        except asyncio.CancelledError:
            raise

        except Exception as exc:

            STATE["websocket_errors"] += 1

            error_text = str(exc).lower()

            unsupported = (
                "does not currently offer subscription service"
                in error_text
                or "bad-request" in error_text
                or "invalid symbol" in error_text
                or "unsupported symbol" in error_text
            )

            if unsupported:

                unsupported_failures += 1

                if unsupported_failures >= 2:

                    item["disabled_symbols"].add(symbol)
                    STATE["disabled_symbols"] += 1

                    log.warning(
                        "%s disabling unsupported symbol %s",
                        item["id"],
                        symbol,
                    )

                    return

            log.warning(
                "%s WebSocket %s: %s",
                item["id"],
                symbol,
                str(exc)[:130],
            )

            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)


# ============================================================
# STAGGERED WEBSOCKET SUBSCRIPTION STARTUP
# ============================================================

async def start_market_watchers(item, symbols):
    exchange_id = item["id"]

    async def start_one(index, symbol):
        if exchange_id == "bitget":
            await asyncio.sleep(
                index * BITGET_SUBSCRIPTION_DELAY
            )

        await watch_market(item, symbol)

    log.info(
        "%s starting %s WebSocket market watchers",
        exchange_id,
        len(symbols),
    )

    await asyncio.gather(*[
        start_one(index, symbol)
        for index, symbol in enumerate(symbols)
    ])


# ============================================================
# EXCHANGE SESSION
# ============================================================

async def exchange_session(exchange_id):
    config = get_exchange_config(exchange_id)

    exchange_class = getattr(
        ccxtpro,
        exchange_id,
    )

    client = exchange_class(config)

    try:

        log.info(
            "%s loading spot markets",
            exchange_id,
        )

        await client.load_markets()

        if not client.has.get("watchOrderBook"):
            raise RuntimeError(
                "Order-book WebSocket unavailable"
            )

        markets, all_routes = build_triangular_routes(
            client.markets
        )

        routes, symbols = select_routes_for_websocket(
            all_routes,
            exchange_id,
        )

        if not routes or not symbols:
            raise RuntimeError(
                "No triangular routes available "
                "within WebSocket subscription limit"
            )

        routes_by_symbol = defaultdict(list)

        for route in routes:
            for edge in route["edges"]:
                routes_by_symbol[edge["symbol"]].append(
                    route
                )

        fee_access = (
            has_fee_credentials(exchange_id)
            and bool(client.has.get("fetchTradingFee"))
        )

        if fee_access:
            log.info(
                "%s actual account fee retrieval enabled",
                exchange_id,
            )
        else:
            log.warning(
                "%s cannot retrieve actual account fees. "
                "Profit alerts will be withheld.",
                exchange_id,
            )

        item = {
            "id": exchange_id,
            "client": client,
            "markets": markets,
            "routes": routes,
            "routes_by_symbol": routes_by_symbol,
            "symbols": symbols,
            "books": {},
            "fees": {},
            "fee_fail_until": {},
            "fee_locks": {},
            "inflight": set(),
            "route_last_eval": {},
            "disabled_symbols": set(),
            "fee_access": fee_access,
        }

        EXCHANGES[exchange_id] = item

        EXCHANGE_TESTS[exchange_id] = {
            "status": "working",
            "spot_markets": len(markets),
            "triangular_routes": len(routes),
            "websocket_symbols": len(symbols),
            "actual_fee_access": fee_access,
        }

        STATE["exchanges_working"] = len(EXCHANGES)

        STATE["exchanges_failed"] = sum(
            1 for value in EXCHANGE_TESTS.values()
            if value.get("status") != "working"
        )

        STATE["spot_markets"] = sum(
            test.get("spot_markets", 0)
            for test in EXCHANGE_TESTS.values()
        )

        STATE["triangular_routes"] = sum(
            test.get("triangular_routes", 0)
            for test in EXCHANGE_TESTS.values()
        )

        STATE["websocket_symbols"] = sum(
            test.get("websocket_symbols", 0)
            for test in EXCHANGE_TESTS.values()
        )

        log.info(
            "%s READY | Markets: %s | Routes: %s | "
            "WebSocket symbols: %s | Fee access: %s",
            exchange_id,
            len(markets),
            len(routes),
            len(symbols),
            fee_access,
        )

        # Bitget subscriptions now start gradually.
        await start_market_watchers(item, symbols)

    finally:

        EXCHANGES.pop(exchange_id, None)

        try:
            await client.close()
        except Exception:
            pass


async def exchange_worker(exchange_id):
    delay = 10

    while not STOP_EVENT.is_set():

        try:

            await exchange_session(exchange_id)
            delay = 10

        except asyncio.CancelledError:
            raise

        except Exception as exc:

            EXCHANGE_TESTS[exchange_id] = {
                "status": "reconnecting",
                "reason": str(exc)[:200],
            }

            STATE["exchanges_working"] = len(EXCHANGES)

            STATE["exchanges_failed"] = sum(
                1 for value in EXCHANGE_TESTS.values()
                if value.get("status") != "working"
            )

            log.error(
                "%s session failed: %s",
                exchange_id,
                str(exc)[:180],
            )

            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


# ============================================================
# MAIN SCANNER
# ============================================================

async def scanner_main():
    STATE["status"] = "connecting"

    workers = [
        asyncio.create_task(
            exchange_worker(exchange_id)
        )
        for exchange_id in EXCHANGE_CONFIG
    ]

    dispatcher = asyncio.create_task(
        alert_dispatcher()
    )

    STATE["status"] = "running"

    try:
        await asyncio.gather(
            dispatcher,
            *workers,
        )

    finally:

        for task in workers + [dispatcher]:
            task.cancel()


def scanner_thread():
    try:

        asyncio.run(scanner_main())

    except Exception:

        STATE["status"] = "scanner_error"
        log.exception("MATU scanner stopped")


def start_scanner_once():
    global SCANNER_STARTED

    with START_LOCK:

        if SCANNER_STARTED:
            return

        SCANNER_STARTED = True

        thread = threading.Thread(
            target=scanner_thread,
            daemon=True,
            name="MATU-scanner",
        )

        thread.start()

        log.info("MATU two-exchange scanner started")


# ============================================================
# FLASK STATUS
# ============================================================

@app.before_request
def ensure_scanner_started():
    start_scanner_once()


@app.route("/")
def home():
    return jsonify({
        "name": "MATU",
        **STATE,
        "mode": "read_only",
        "automatic_trading": False,
        "strategy": "triangular_arbitrage_only",
        "exchanges": list(EXCHANGE_CONFIG.keys()),
        "fee_policy": (
            "actual_account_taker_fee_only"
        ),
        "market_data": "spot_websocket_order_books",
        "exchange_api_tests": EXCHANGE_TESTS,
    })


@app.route("/ping")
def ping():
    return "OK", 200


@app.route("/exchanges")
def exchanges_status():
    return jsonify({
        "working_count": len(EXCHANGES),
        "tests": EXCHANGE_TESTS,
    })


# ============================================================
# LOCAL START
# Render: use one Gunicorn worker.
# ============================================================

if __name__ == "__main__":

    start_scanner_once()

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "10000")),
        use_reloader=False,
        threaded=True,
    )
