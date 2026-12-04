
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
# MATU - TRIANGULAR ARBITRAGE ONLY
# Five independent exchange WebSocket scanners
# STRICT READ-ONLY: NO ORDERS, NO WITHDRAWALS, NO TRANSFERS
# ============================================================

app = Flask(__name__)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s"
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

ORDER_BOOK_LIMIT = max(
    5, min(100, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
)

BOOK_MAX_AGE_SECONDS = max(
    5, int(os.getenv("BOOK_MAX_AGE_SECONDS", "20"))
)

FEE_CACHE_SECONDS = max(
    300, int(os.getenv("FEE_CACHE_SECONDS", "3600"))
)

FEE_RETRY_SECONDS = 300

ALERT_COOLDOWN = max(
    60, int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800"))
)

ALERT_BATCH_SECONDS = 1.0

# Starting amounts used for simulation.
QUOTE_BUDGETS = {
    "USDT": float(os.getenv("BUDGET_USDT", "20")),
    "USDC": float(os.getenv("BUDGET_USDC", "20")),
    "BTC": float(os.getenv("BUDGET_BTC", "0.0002")),
    "ETH": float(os.getenv("BUDGET_ETH", "0.01")),
    "EUR": float(os.getenv("BUDGET_EUR", "20")),
    "USD": float(os.getenv("BUDGET_USD", "20")),
    "NGN": float(os.getenv("BUDGET_NGN", "20000")),
}

EXCHANGE_CONFIG = {
    "bingx": {
        "key": "BINGX_API_KEY",
        "secret": "BINGX_SECRET",
    },
    "gate": {
        "key": "GATEIO_API_KEY",
        "secret": "GATEIO_SECRET",
    },
    "htx": {
        "key": "HTX_API_KEY",
        "secret": "HTX_SECRET",
    },
    "bitget": {
        "key": "BITGET_API_KEY",
        "secret": "BITGET_SECRET",
        "password": "BITGET_PASSPHRASE",
    },
    "mexc": {
        "key": "MEXC_API_KEY",
        "secret": "MEXC_SECRET",
    },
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
    "exchanges_tested": 5,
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
    "last_update": None,
}

STOP_EVENT = threading.Event()


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        log.info("Telegram not configured")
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
# API CONFIGURATION
# ============================================================

def get_exchange_config(exchange_id):
    names = EXCHANGE_CONFIG[exchange_id]

    api_key = os.getenv(names["key"], "").strip()
    secret = os.getenv(names["secret"], "").strip()

    if not api_key or not secret:
        raise RuntimeError(
            f"{exchange_id}: API key or secret missing"
        )

    config = {
        "apiKey": api_key,
        "secret": secret,
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {
            "defaultType": "spot",
        },
    }

    if exchange_id == "bitget":
        password = os.getenv(
            names["password"], ""
        ).strip()

        if not password:
            raise RuntimeError(
                "Bitget API passphrase missing"
            )

        config["password"] = password

    return config


# ============================================================
# TRIANGULAR ROUTE GENERATION
# ============================================================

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

        # Spend quote to buy base.
        graph[quote].append({
            "symbol": symbol,
            "source": quote,
            "target": base,
            "side": "buy",
        })

        # Sell base to receive quote.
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
                            (e["symbol"], e["side"])
                            for e in edges
                        )
                    )

                    if key in seen:
                        continue

                    seen.add(key)

                    routes.append({
                        "start": start,
                        "budget": QUOTE_BUDGETS[start],
                        "edges": edges,
                    })

    return eligible, routes


# ============================================================
# ACTUAL ACCOUNT TRADING FEES
# NO ESTIMATED FEE FALLBACK
# ============================================================

async def get_actual_fee(item, symbol):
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
            exchange = item["client"]

            # Authenticated account-specific fee endpoint.
            result = await exchange.fetch_trading_fee(symbol)

            taker = result.get("taker")

            if taker is None:
                raise RuntimeError(
                    "Actual taker fee not returned"
                )

            taker = float(taker)

            if not 0 <= taker < 0.1:
                raise RuntimeError(
                    "Invalid taker fee returned"
                )

            item["fees"][symbol] = {
                "taker": taker,
                "expires": time.monotonic() + FEE_CACHE_SECONDS,
            }

            log.info(
                "%s actual fee loaded: %s = %.5f%%",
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
                str(exc)[:160],
            )

            return None


# ============================================================
# ORDER BOOK SIMULATION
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

    min_amount = (limits.get("amount") or {}).get("min")
    min_cost = (limits.get("cost") or {}).get("min")

    if min_amount is not None and amount < float(min_amount):
        return False

    if min_cost is not None and cost < float(min_cost):
        return False

    return True


# ============================================================
# QUICK GROSS PROFIT FILTER
# ============================================================

def estimate_gross(route, books):
    amount = route["budget"]

    for edge in route["edges"]:
        entry = books.get(edge["symbol"])

        if not entry:
            return None

        book = entry["book"]

        if edge["side"] == "buy":
            if not book.get("asks"):
                return None

            price = float(book["asks"][0][0])

            if price <= 0:
                return None

            amount /= price

        else:
            if not book.get("bids"):
                return None

            price = float(book["bids"][0][0])

            if price <= 0:
                return None

            amount *= price

    return (amount / route["budget"] - 1) * 100


# ============================================================
# FULL THREE-LEG VERIFICATION
# ============================================================

async def verify_route(item, route):
    now = time.monotonic()

    # Every leg must have a recent live WebSocket book.
    for edge in route["edges"]:
        entry = item["books"].get(edge["symbol"])

        if not entry:
            return None

        if now - entry["received"] > BOOK_MAX_AGE_SECONDS:
            return None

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

    # If even one actual fee is unavailable, reject.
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
                book.get("asks"), amount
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
                book.get("bids"), amount
            )

            if output is None:
                return None

            if not market_minimum_ok(
                market, amount, output
            ):
                return None

        # Apply the actual taker rate to this conversion.
        # Fee currency treatment is exchange-dependent.
        amount = output * (1 - fee)

        fee_details.append({
            "symbol": symbol,
            "rate": fee,
        })

        if amount <= 0:
            return None

    initial = route["budget"]
    net = amount - initial
    net_pct = net / initial * 100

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
    }


# ============================================================
# BEST RESULT COLLECTION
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
            "%s route verification error: %s",
            item["id"],
            str(exc)[:160],
        )

    finally:
        item["inflight"].discard(route_key)


async def alert_dispatcher():
    while not STOP_EVENT.is_set():
        await asyncio.sleep(0.25)

        now = time.monotonic()

        for exchange_id in list(PENDING_BEST.keys()):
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

            if now - ALERT_TIMES.get(alert_key, 0) < ALERT_COOLDOWN:
                continue

            fee_text = "\n".join(
                f"{f['symbol']}: {f['rate'] * 100:.5f}%"
                for f in result["fees"]
            )

            message = (
                "MATU | BEST TRIANGULAR OPPORTUNITY\n\n"
                f"EXCHANGE: {exchange_id.upper()}\n"
                f"ROUTE: {result['route']}\n\n"
                f"Starting amount: {result['initial']:.8g}\n"
                f"Final amount: {result['final']:.8g}\n"
                f"NET RESULT: {result['net']:.8g}\n"
                f"NET RETURN: {result['net_pct']:.4f}%\n\n"
                "ACTUAL ACCOUNT TAKER RATES RETRIEVED:\n"
                f"{fee_text}\n\n"
                "All three live order books checked.\n"
                "Market minimums and available depth checked.\n"
                "No estimated-fee fallback was used.\n\n"
                "Fee currency treatment can differ by exchange; "
                "the calculation deducts each rate from the "
                "received asset.\n"
                "READ-ONLY. NO TRADE PLACED."
            )

            sent = await asyncio.to_thread(
                send_telegram, message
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
# LIVE WEBSOCKET MARKET MONITOR
# ============================================================

async def watch_market(item, symbol):
    exchange = item["client"]
    delay = 1

    while not STOP_EVENT.is_set():
        try:
            book = await exchange.watch_order_book(
                symbol, ORDER_BOOK_LIMIT
            )

            if not book:
                continue

            if not book.get("bids") or not book.get("asks"):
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

            # Recalculate only routes containing this market.
            for route in item["routes_by_symbol"].get(symbol, []):
                route_key = tuple(
                    (edge["symbol"], edge["side"])
                    for edge in route["edges"]
                )

                if route_key in item["inflight"]:
                    continue

                item["inflight"].add(route_key)

                asyncio.create_task(
                    evaluate_route(
                        item, route, route_key
                    )
                )

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            STATE["websocket_errors"] += 1

            log.warning(
                "%s WebSocket %s: %s",
                item["id"],
                symbol,
                str(exc)[:140],
            )

            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)


# ============================================================
# ONE INDEPENDENT EXCHANGE SESSION
# ============================================================

async def exchange_session(exchange_id):
    config = get_exchange_config(exchange_id)

    exchange_class = getattr(ccxtpro, exchange_id)
    client = exchange_class(config)

    try:
        log.info("%s loading spot markets", exchange_id)

        await client.load_markets()

        if not client.has.get("watchOrderBook"):
            raise RuntimeError(
                "WebSocket order book unsupported"
            )

        if not client.has.get("fetchTradingFee"):
            raise RuntimeError(
                "Authenticated trading fee endpoint unsupported"
            )

        markets, routes = build_triangular_routes(
            client.markets
        )

        if not routes:
            raise RuntimeError(
                "No eligible triangular routes"
            )

        routes_by_symbol = defaultdict(list)

        for route in routes:
            for edge in route["edges"]:
                routes_by_symbol[edge["symbol"]].append(route)

        symbols = list(routes_by_symbol.keys())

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
        }

        EXCHANGES[exchange_id] = item

        EXCHANGE_TESTS[exchange_id] = {
            "status": "working",
            "spot_markets": len(markets),
            "triangular_routes": len(routes),
            "websocket_symbols": len(symbols),
            "actual_fee_method": "fetchTradingFee",
        }

        STATE["exchanges_working"] = len(EXCHANGES)
        STATE["spot_markets"] += len(markets)
        STATE["triangular_routes"] += len(routes)
        STATE["websocket_symbols"] += len(symbols)

        log.info(
            "%s READY | Markets: %s | Routes: %s | "
            "WebSocket symbols: %s",
            exchange_id,
            len(markets),
            len(routes),
            len(symbols),
        )

        await asyncio.gather(*[
            watch_market(item, symbol)
            for symbol in symbols
        ])

    finally:
        EXCHANGES.pop(exchange_id, None)

        try:
            await client.close()
        except Exception:
            pass


async def exchange_worker(exchange_id):
    while not STOP_EVENT.is_set():
        try:
            await exchange_session(exchange_id)

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            EXCHANGE_TESTS[exchange_id] = {
                "status": "reconnecting",
                "reason": str(exc)[:200],
            }

            log.error(
                "%s session failed: %s",
                exchange_id,
                str(exc)[:200],
            )

            await asyncio.sleep(10)


# ============================================================
# MAIN ASYNC SCANNER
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

    await asyncio.gather(
        dispatcher,
        *workers,
    )


def scanner_thread():
    try:
        asyncio.run(scanner_main())

    except Exception:
        STATE["status"] = "scanner_error"
        log.exception("MATU scanner stopped")


# ============================================================
# FLASK STATUS
# ============================================================

@app.route("/")
def home():
    return jsonify({
        "name": "MATU",
        **STATE,
        "mode": "read_only",
        "automatic_trading": False,
        "strategy": "triangular_arbitrage_only",
        "exchanges": list(EXCHANGE_CONFIG.keys()),
        "fee_policy": "authenticated_actual_taker_fee_only",
        "market_data": "independent_websocket_order_books",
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
# START
# ============================================================

if __name__ == "__main__":
    worker = threading.Thread(
        target=scanner_thread,
        daemon=True,
    )
    worker.start()

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "10000")),
        use_reloader=False,
        threaded=True,
    )
