
import os
import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - TWO STRATEGY READ-ONLY ARBITRAGE SCANNER
# 1. INTER-EXCHANGE
# 2. TRIANGULAR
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

# Default scan interval is now 60 seconds.
SCAN_INTERVAL = max(60, int(os.getenv("SCAN_INTERVAL_SECONDS", "60")))

MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "1.0"))
DEFAULT_TAKER_FEE = float(os.getenv("ESTIMATED_TAKER_FEE", "0.002"))

ORDER_BOOK_LIMIT = max(5, min(100, int(os.getenv("ORDER_BOOK_LIMIT", "20"))))
MAX_WORKERS = max(2, min(8, int(os.getenv("MAX_WORKERS", "6"))))
MAX_CANDIDATES = max(5, int(os.getenv("MAX_CANDIDATES", "30")))
TRIANGLE_VERIFY_LIMIT = max(
    5, int(os.getenv("TRIANGLE_VERIFY_LIMIT", "30"))
)
ALERT_COOLDOWN = max(60, int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800")))

QUOTE_BUDGETS = {
    "USDT": float(os.getenv("BUDGET_USDT", "20")),
    "USDC": float(os.getenv("BUDGET_USDC", "20")),
    "NGN": float(os.getenv("BUDGET_NGN", "20000")),
    "BTC": float(os.getenv("BUDGET_BTC", "0.0002")),
    "ETH": float(os.getenv("BUDGET_ETH", "0.01")),
    "EUR": float(os.getenv("BUDGET_EUR", "20")),
    "USD": float(os.getenv("BUDGET_USD", "20")),
}

EXCHANGE_IDS = [
    "digifinex",
    "cex",
    "bingx",
    "bitrue",
    "htx",
    "latoken",
    "bitget",
    "mexc",
    "poloniex",
    "phemex",
    "gate",
    "weex",
]

EXCHANGES = {}
EXCHANGE_TESTS = {}
ALERT_TIMES = {}

SCAN_LOCK = threading.Lock()
STOP_EVENT = threading.Event()

STATE = {
    "status": "starting",
    "last_scan": None,
    "exchanges_tested": 0,
    "exchanges_working": 0,
    "exchanges_failed": 0,
    "spot_markets": 0,
    "ticker_rows": 0,
    "inter_exchange_candidates": 0,
    "triangular_candidates": 0,
    "inter_exchange_verified": 0,
    "triangular_verified": 0,
    "inter_exchange_alerts": 0,
    "triangular_alerts": 0,
    "errors": 0,
}


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        log.info("Telegram not configured:\n%s", message)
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
        STATE["errors"] += 1
        log.error("Telegram error: %s", str(exc)[:200])
        return False


def fee_rate(exchange_id, symbol):
    """Use published CCXT market taker fee or configured fallback."""
    try:
        market = EXCHANGES[exchange_id]["markets"][symbol]
        fee = market.get("taker")

        if fee is not None:
            fee = float(fee)
            if 0 <= fee < 0.1:
                return fee

    except Exception:
        pass

    return DEFAULT_TAKER_FEE


# ============================================================
# EXCHANGE INITIALIZATION
# ============================================================

def create_and_test_exchange(exchange_id):
    try:
        exchange_class = getattr(ccxt, exchange_id)

        client = exchange_class({
            "enableRateLimit": True,
            "timeout": 20000,
            "options": {"defaultType": "spot"},
        })

        client.load_markets()

        markets = {
            symbol: market
            for symbol, market in client.markets.items()
            if market.get("spot") is True
            and market.get("active") is not False
            and market.get("base")
            and market.get("quote")
            and market.get("base") != market.get("quote")
        }

        if not markets:
            raise RuntimeError("No eligible spot markets")

        if client.has.get("fetchTickers") is not True:
            raise RuntimeError("Bulk ticker endpoint unavailable")

        if client.has.get("fetchOrderBook") is not True:
            raise RuntimeError("Order book endpoint unavailable")

        tickers = client.fetch_tickers()
        usable = []

        for symbol, ticker in tickers.items():
            if symbol not in markets:
                continue

            try:
                bid = float(ticker.get("bid") or 0)
                ask = float(ticker.get("ask") or 0)
            except (TypeError, ValueError):
                continue

            if bid > 0 and ask >= bid:
                usable.append(symbol)

        if not usable:
            raise RuntimeError("No usable spot bid/ask")

        probe = usable[0]
        book = client.fetch_order_book(probe, 5)

        if not book or not book.get("bids") or not book.get("asks"):
            raise RuntimeError("Order book test failed")

        return exchange_id, {
            "client": client,
            "markets": markets,
            "test_symbol": probe,
            "ticker_count": len(usable),
        }, None

    except Exception as exc:
        return exchange_id, None, str(exc)[:240]


def initialize_exchanges():
    EXCHANGES.clear()
    EXCHANGE_TESTS.clear()

    STATE["status"] = "testing_exchange_apis"
    STATE["exchanges_tested"] = len(EXCHANGE_IDS)

    log.info("Testing %s selected exchanges", len(EXCHANGE_IDS))

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [
            pool.submit(create_and_test_exchange, eid)
            for eid in EXCHANGE_IDS
        ]

        for future in as_completed(futures):
            eid, result, error = future.result()

            if result:
                EXCHANGES[eid] = result

                EXCHANGE_TESTS[eid] = {
                    "status": "working",
                    "test_market": result["test_symbol"],
                    "usable_tickers": result["ticker_count"],
                    "active_spot_markets": len(result["markets"]),
                }

                log.info(
                    "%s API OK: %s markets, %s tickers",
                    eid,
                    len(result["markets"]),
                    result["ticker_count"],
                )

            else:
                EXCHANGE_TESTS[eid] = {
                    "status": "failed",
                    "reason": error,
                }
                log.warning("%s skipped: %s", eid, error)

    STATE["exchanges_working"] = len(EXCHANGES)
    STATE["exchanges_failed"] = len(EXCHANGE_IDS) - len(EXCHANGES)
    STATE["spot_markets"] = sum(
        len(x["markets"]) for x in EXCHANGES.values()
    )

    send_telegram(
        "MATU INITIALIZATION COMPLETE\n\n"
        f"Selected exchanges: {len(EXCHANGE_IDS)}\n"
        f"Working: {STATE['exchanges_working']}\n"
        f"Failed: {STATE['exchanges_failed']}\n"
        f"Eligible spot markets: {STATE['spot_markets']}\n\n"
        "ACTIVE STRATEGIES:\n"
        "1. INTER-EXCHANGE\n"
        "2. TRIANGULAR\n\n"
        "SCAN INTERVAL: 60 SECONDS\n"
        "READ-ONLY MODE."
    )


# ============================================================
# TICKER COLLECTION
# ============================================================

def fetch_tickers(exchange_id, item):
    try:
        tickers = item["client"].fetch_tickers()
        rows = []

        for symbol, ticker in tickers.items():
            market = item["markets"].get(symbol)
            if not market:
                continue

            try:
                bid = float(ticker.get("bid") or 0)
                ask = float(ticker.get("ask") or 0)
            except (TypeError, ValueError):
                continue

            if bid <= 0 or ask < bid:
                continue

            timestamp = ticker.get("timestamp")

            if timestamp:
                age = int(time.time() * 1000) - int(timestamp)
                if age < -60000 or age > 120000:
                    continue

            rows.append({
                "exchange": exchange_id,
                "symbol": symbol,
                "base": market["base"],
                "quote": market["quote"],
                "base_id": market.get("baseId"),
                "quote_id": market.get("quoteId"),
                "bid": bid,
                "ask": ask,
                "timestamp": timestamp,
            })

        return rows

    except Exception as exc:
        STATE["errors"] += 1
        log.warning("%s ticker error: %s", exchange_id, str(exc)[:160])
        return []


def collect_tickers():
    rows = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [
            pool.submit(fetch_tickers, eid, item)
            for eid, item in EXCHANGES.items()
        ]

        for future in as_completed(futures):
            rows.extend(future.result())

    STATE["ticker_rows"] = len(rows)
    return rows


# ============================================================
# ORDER BOOK SIMULATION
# ============================================================

def buy_from_book(asks, budget):
    """Spend quote currency against asks and return acquired base."""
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

    if spent <= 0 or remaining > budget * 0.01:
        return None

    return acquired, spent


def sell_into_book(bids, amount):
    """Sell base currency against bids and return quote proceeds."""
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

    if proceeds <= 0 or remaining > amount * 0.01:
        return None

    return proceeds


def check_market_minimum(exchange_id, symbol, cost, amount):
    try:
        market = EXCHANGES[exchange_id]["markets"][symbol]
        limits = market.get("limits") or {}

        min_cost = (limits.get("cost") or {}).get("min")
        min_amount = (limits.get("amount") or {}).get("min")

        if min_cost is not None and cost < float(min_cost):
            return False

        if min_amount is not None and amount < float(min_amount):
            return False

        return True

    except Exception:
        return False


# ============================================================
# STRATEGY 1: INTER-EXCHANGE ARBITRAGE
# ============================================================

def find_inter_exchange_candidates(rows):
    grouped = defaultdict(list)

    for row in rows:
        grouped[(row["base"], row["quote"])].append(row)

    candidates = []

    for (base, quote), markets in grouped.items():
        if quote not in QUOTE_BUDGETS or len(markets) < 2:
            continue

        for buy in markets:
            for sell in markets:
                if buy["exchange"] == sell["exchange"]:
                    continue

                if (
                    buy["base_id"] and sell["base_id"]
                    and buy["base_id"].lower() != sell["base_id"].lower()
                ):
                    continue

                if (
                    buy["quote_id"] and sell["quote_id"]
                    and buy["quote_id"].lower() != sell["quote_id"].lower()
                ):
                    continue

                gross = (sell["bid"] / buy["ask"] - 1) * 100

                if gross <= 0:
                    continue

                buy_fee = fee_rate(buy["exchange"], buy["symbol"])
                sell_fee = fee_rate(sell["exchange"], sell["symbol"])

                net_est = (
                    sell["bid"] * (1 - sell_fee)
                    / (buy["ask"] * (1 + buy_fee)) - 1
                ) * 100

                candidates.append({
                    "symbol": f"{base}/{quote}",
                    "quote": quote,
                    "buy": buy,
                    "sell": sell,
                    "net_est_pct": net_est,
                })

    candidates.sort(
        key=lambda x: x["net_est_pct"],
        reverse=True
    )

    STATE["inter_exchange_candidates"] = len(candidates)
    return candidates[:MAX_CANDIDATES]


def verify_inter_exchange(candidate):
    buy = candidate["buy"]
    sell = candidate["sell"]

    budget = QUOTE_BUDGETS[candidate["quote"]]

    buy_client = EXCHANGES[buy["exchange"]]["client"]
    sell_client = EXCHANGES[sell["exchange"]]["client"]

    # IMPORTANT FIX:
    # Each exchange must use its OWN market symbol.
    buy_symbol = buy["symbol"]
    sell_symbol = sell["symbol"]

    try:
        buy_book = buy_client.fetch_order_book(
            buy_symbol, ORDER_BOOK_LIMIT
        )

        # Previously this incorrectly used buy_symbol.
        # It now correctly uses sell_symbol.
        sell_book = sell_client.fetch_order_book(
            sell_symbol, ORDER_BOOK_LIMIT
        )

        bought = buy_from_book(buy_book.get("asks"), budget)

        if not bought:
            return None

        base_amount, cost = bought

        if not check_market_minimum(
            buy["exchange"], buy_symbol, cost, base_amount
        ):
            return None

        proceeds = sell_into_book(
            sell_book.get("bids"), base_amount
        )

        if proceeds is None:
            return None

        if not check_market_minimum(
            sell["exchange"], sell_symbol, proceeds, base_amount
        ):
            return None

        # Use the correct market's fee on each exchange.
        buy_fee = fee_rate(buy["exchange"], buy_symbol)
        sell_fee = fee_rate(sell["exchange"], sell_symbol)

        fee_cost = cost * buy_fee
        fee_sell = proceeds * sell_fee

        net = proceeds - fee_sell - cost - fee_cost
        net_pct = net / cost * 100 if cost else -999

        if net <= 0:
            return None

        return {
            "symbol": candidate["symbol"],
            "quote": candidate["quote"],
            "buy_exchange": buy["exchange"],
            "sell_exchange": sell["exchange"],
            "buy_cost": cost,
            "sell_proceeds": proceeds,
            "fees": fee_cost + fee_sell,
            "net": net,
            "net_pct": net_pct,
            "base_amount": base_amount,
        }

    except Exception as exc:
        STATE["errors"] += 1
        log.warning(
            "Inter verification failed | %s | BUY %s | SELL %s | %s",
            candidate["symbol"],
            buy["exchange"],
            sell["exchange"],
            str(exc)[:180],
        )
        return None


# ============================================================
# STRATEGY 2: TRIANGULAR ARBITRAGE
# ============================================================

def find_triangular_candidates(rows):
    by_exchange = defaultdict(list)

    for row in rows:
        by_exchange[row["exchange"]].append(row)

    candidates = []

    for exchange_id, markets in by_exchange.items():
        graph = defaultdict(list)

        for row in markets:
            graph[row["quote"]].append({
                "row": row,
                "source": row["quote"],
                "target": row["base"],
                "rate": 1 / row["ask"],
                "direction": "buy",
            })

            graph[row["base"]].append({
                "row": row,
                "source": row["base"],
                "target": row["quote"],
                "rate": row["bid"],
                "direction": "sell",
            })

        for start in QUOTE_BUDGETS:
            for first in graph.get(start, []):
                middle = first["target"]

                if middle == start:
                    continue

                for second in graph.get(middle, []):
                    end = second["target"]

                    if end == start or end == middle:
                        continue

                    if second["row"]["symbol"] == first["row"]["symbol"]:
                        continue

                    for third in graph.get(end, []):
                        if third["target"] != start:
                            continue

                        if third["row"]["symbol"] in (
                            first["row"]["symbol"],
                            second["row"]["symbol"]
                        ):
                            continue

                        budget = QUOTE_BUDGETS[start]
                        estimated = budget

                        for edge in (first, second, third):
                            fee = fee_rate(
                                exchange_id, edge["row"]["symbol"]
                            )
                            estimated *= edge["rate"] * (1 - fee)

                        net_est = (estimated / budget - 1) * 100

                        if net_est <= 0:
                            continue

                        candidates.append({
                            "exchange": exchange_id,
                            "start": start,
                            "budget": budget,
                            "edges": [first, second, third],
                            "net_est_pct": net_est,
                        })

    unique = {}

    for candidate in candidates:
        key = (
            candidate["exchange"],
            candidate["start"],
            tuple(
                (
                    edge["row"]["symbol"],
                    edge["direction"]
                )
                for edge in candidate["edges"]
            ),
        )

        previous = unique.get(key)

        if previous is None or candidate["net_est_pct"] > previous["net_est_pct"]:
            unique[key] = candidate

    candidates = list(unique.values())

    candidates.sort(
        key=lambda x: x["net_est_pct"],
        reverse=True
    )

    STATE["triangular_candidates"] = len(candidates)

    return candidates[:TRIANGLE_VERIFY_LIMIT]


def convert_through_book(exchange_id, edge, amount):
    """Simulate one conversion using actual order-book depth."""
    row = edge["row"]
    client = EXCHANGES[exchange_id]["client"]

    symbol = row["symbol"]
    book = client.fetch_order_book(symbol, ORDER_BOOK_LIMIT)

    if edge["direction"] == "buy":
        result = buy_from_book(book.get("asks"), amount)

        if not result:
            return None

        output, spent = result

        if not check_market_minimum(
            exchange_id, symbol, spent, output
        ):
            return None

    else:
        output = sell_into_book(book.get("bids"), amount)

        if output is None:
            return None

        if not check_market_minimum(
            exchange_id, symbol, output, amount
        ):
            return None

    fee = fee_rate(exchange_id, symbol)
    output_after_fee = output * (1 - fee)

    return output_after_fee


def verify_triangular(candidate):
    exchange_id = candidate["exchange"]
    amount = candidate["budget"]

    try:
        for edge in candidate["edges"]:
            amount = convert_through_book(
                exchange_id, edge, amount
            )

            if amount is None or amount <= 0:
                return None

        initial = candidate["budget"]
        net = amount - initial
        net_pct = net / initial * 100

        if net <= 0:
            return None

        route = " -> ".join(
            [candidate["start"]]
            + [edge["target"] for edge in candidate["edges"]]
        )

        return {
            "exchange": exchange_id,
            "start": candidate["start"],
            "route": route,
            "initial": initial,
            "final": amount,
            "net": net,
            "net_pct": net_pct,
        }

    except Exception as exc:
        STATE["errors"] += 1
        log.warning(
            "Triangle verification failed | %s | %s",
            exchange_id,
            str(exc)[:180],
        )
        return None


# ============================================================
# BEST OPPORTUNITY NOTIFICATIONS
# ============================================================

def alert_best_inter_exchange(result):
    key = (
        "INTER",
        result["symbol"],
        result["buy_exchange"],
        result["sell_exchange"],
    )

    now = time.time()

    if now - ALERT_TIMES.get(key, 0) < ALERT_COOLDOWN:
        return

    message = (
        "MATU | BEST INTER-EXCHANGE OPPORTUNITY\n\n"
        f"Pair: {result['symbol']}\n"
        f"BUY EXCHANGE: {result['buy_exchange']}\n"
        f"SELL EXCHANGE: {result['sell_exchange']}\n\n"
        f"Buy cost: {result['buy_cost']:.8g} {result['quote']}\n"
        f"Sell proceeds: {result['sell_proceeds']:.8g} {result['quote']}\n"
        f"Estimated fees: {result['fees']:.8g} {result['quote']}\n"
        f"Estimated NET: {result['net']:.8g} {result['quote']}\n"
        f"Estimated NET RETURN: {result['net_pct']:.3f}%\n\n"
        "BEST VERIFIED INTER-EXCHANGE RESULT THIS SCAN.\n"
        "Order-book depth checked on both exchanges.\n"
        "Fees use published market rates where available;\n"
        "otherwise the configured fallback estimate is used.\n"
        "Withdrawal fees and transfer delays are excluded.\n"
        "Funds must generally be pre-positioned on both exchanges.\n\n"
        "READ-ONLY ALERT. NO TRADE PLACED."
    )

    if send_telegram(message):
        ALERT_TIMES[key] = now
        STATE["inter_exchange_alerts"] += 1


def alert_best_triangular(result):
    key = (
        "TRIANGULAR",
        result["exchange"],
        result["route"],
    )

    now = time.time()

    if now - ALERT_TIMES.get(key, 0) < ALERT_COOLDOWN:
        return

    message = (
        "MATU | BEST TRIANGULAR OPPORTUNITY\n\n"
        f"EXCHANGE: {result['exchange']}\n"
        f"ROUTE: {result['route']}\n\n"
        f"Starting amount: {result['initial']:.8g} {result['start']}\n"
        f"Final amount: {result['final']:.8g} {result['start']}\n"
        f"Estimated NET: {result['net']:.8g} {result['start']}\n"
        f"Estimated NET RETURN: {result['net_pct']:.3f}%\n\n"
        "BEST VERIFIED TRIANGULAR RESULT THIS SCAN.\n"
        "All three order books checked.\n"
        "Trading fees deducted from each conversion.\n"
        "Published market fees used where available;\n"
        "otherwise the configured fallback estimate is used.\n\n"
        "READ-ONLY ALERT. NO TRADE PLACED."
    )

    if send_telegram(message):
        ALERT_TIMES[key] = now
        STATE["triangular_alerts"] += 1


# ============================================================
# MAIN SCAN
# ============================================================

def scan_inter_exchange(rows):
    candidates = find_inter_exchange_candidates(rows)
    verified = []

    for candidate in candidates:
        if candidate["net_est_pct"] < MIN_NET_PROFIT_PCT:
            break

        result = verify_inter_exchange(candidate)

        if result and result["net_pct"] >= MIN_NET_PROFIT_PCT:
            verified.append(result)

    verified.sort(
        key=lambda x: x["net_pct"],
        reverse=True
    )

    STATE["inter_exchange_verified"] = len(verified)

    if verified:
        alert_best_inter_exchange(verified[0])

    return verified


def scan_triangular(rows):
    candidates = find_triangular_candidates(rows)
    verified = []

    for candidate in candidates:
        if candidate["net_est_pct"] < MIN_NET_PROFIT_PCT:
            break

        result = verify_triangular(candidate)

        if result and result["net_pct"] >= MIN_NET_PROFIT_PCT:
            verified.append(result)

    verified.sort(
        key=lambda x: x["net_pct"],
        reverse=True
    )

    STATE["triangular_verified"] = len(verified)

    if verified:
        alert_best_triangular(verified[0])

    return verified


def scan_once():
    if not SCAN_LOCK.acquire(blocking=False):
        return

    try:
        STATE["inter_exchange_verified"] = 0
        STATE["triangular_verified"] = 0

        rows = collect_tickers()

        if not rows:
            log.warning("No usable ticker data.")
            STATE["last_scan"] = time.strftime("%Y-%m-%d %H:%M:%S")
            return

        inter_results = scan_inter_exchange(rows)
        triangle_results = scan_triangular(rows)

        STATE["last_scan"] = time.strftime("%Y-%m-%d %H:%M:%S")
        STATE["status"] = "running"

        log.info(
            "SCAN COMPLETE | Tickers: %s | "
            "Inter candidates: %s | Inter verified: %s | "
            "Triangle candidates: %s | Triangle verified: %s",
            len(rows),
            STATE["inter_exchange_candidates"],
            len(inter_results),
            STATE["triangular_candidates"],
            len(triangle_results),
        )

        if not inter_results and not triangle_results:
            log.info("No qualifying verified opportunities this scan.")

    except Exception:
        STATE["errors"] += 1
        log.exception("Scan cycle failed")

    finally:
        SCAN_LOCK.release()


# ============================================================
# BACKGROUND WORKER
# ============================================================

def scanner_loop():
    initialize_exchanges()

    if not EXCHANGES:
        STATE["status"] = "no_working_exchanges"
        send_telegram(
            "MATU WARNING: No selected exchange passed initialization."
        )
        return

    STATE["status"] = "running"

    while not STOP_EVENT.is_set():
        started = time.time()

        scan_once()

        elapsed = time.time() - started
        STOP_EVENT.wait(max(5, SCAN_INTERVAL - elapsed))


# ============================================================
# FLASK STATUS
# ============================================================

@app.route("/")
def home():
    return jsonify({
        "name": "MATU Arbitrage Scanner",
        **STATE,
        "mode": "public_read_only",
        "automatic_trading": False,
        "strategies": [
            "inter_exchange",
            "triangular",
        ],
        "scan_interval_seconds": SCAN_INTERVAL,
        "notification_policy": {
            "best_inter_exchange_per_scan": 1,
            "best_triangular_per_scan": 1,
            "minimum_net_profit_pct": MIN_NET_PROFIT_PCT,
        },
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
        "working_exchanges": list(EXCHANGES.keys()),
    })


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    worker = threading.Thread(
        target=scanner_loop,
        daemon=True
    )
    worker.start()

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "10000")),
        use_reloader=False,
        threaded=True,
    )
