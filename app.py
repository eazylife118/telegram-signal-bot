
import os
import time
import math
import asyncio
import logging
import threading
import requests

import ccxt.async_support as ccxt
from flask import Flask, jsonify


# =========================================================
# MATU - BITGET SPOT VERIFICATION TEST
# READ-ONLY: PRICE + ORDER BOOK + LIQUIDITY + FEES
# =========================================================

APP_NAME = "MATU"

TEST_SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT"
]

SCAN_INTERVAL = max(
    5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5"))
)

FEE_REFRESH_SECONDS = max(
    300, int(os.getenv("FEE_REFRESH_SECONDS", "3600"))
)

FEE_RETRY_SECONDS = max(
    60, int(os.getenv("FEE_RETRY_SECONDS", "300"))
)

ORDER_BOOK_LIMIT = 20

DEPTH_TEST_USDT = max(
    1.0, float(os.getenv("DEPTH_TEST_USDT", "100"))
)

MAX_DEPTH_SLIPPAGE_PCT = max(
    0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.5"))
)

MAX_DATA_AGE_SECONDS = max(
    5, int(os.getenv("MAX_DATA_AGE_SECONDS", "30"))
)

API_TIMEOUT = 20000

BOT_TOKEN = os.getenv("BOT_TOKEN", "")

TELEGRAM_CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID")
    or os.getenv("CHAT_ID")
    or ""
)

BITGET_API_KEY = os.getenv("BITGET_API_KEY", "")
BITGET_SECRET = os.getenv("BITGET_SECRET", "")

BITGET_PASSPHRASE = (
    os.getenv("BITGET_PASSPHRASE")
    or os.getenv("BITGET_PASSWORD")
    or ""
)


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(APP_NAME)


# =========================================================
# FLASK
# =========================================================

app = Flask(__name__)

status_lock = threading.Lock()

status = {
    "application": APP_NAME,
    "exchange": "Bitget",
    "mode": "READ-ONLY",
    "scanner": "STARTING",
    "test_symbols": TEST_SYMBOLS,
    "scan_count": 0,
    "markets_passed": 0,
    "markets_failed": 0,
    "last_scan": None,
    "last_fee_scan": None,
    "last_error": None
}

market_data = {}


def update_status(**kwargs):
    with status_lock:
        status.update(kwargs)


def get_status():
    with status_lock:
        return dict(status)


def get_market_data():
    with status_lock:
        return {
            symbol: dict(data)
            for symbol, data in market_data.items()
        }


@app.route("/")
def home():
    return jsonify({
        "application": APP_NAME,
        "message": "MATU Bitget verification scanner running",
        "status": get_status()
    })


@app.route("/ping")
def ping():
    return jsonify({
        "status": "OK",
        "application": APP_NAME
    })


@app.route("/status")
def scanner_status():
    return jsonify(get_status())


@app.route("/markets")
def all_markets():
    data = get_market_data()

    return jsonify({
        "total_test_markets": len(data),
        "markets": data
    })


# =========================================================
# TELEGRAM
# =========================================================

def send_telegram_sync(message):

    if not BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.warning("Telegram is not configured")
        return False

    url = (
        f"https://api.telegram.org/bot"
        f"{BOT_TOKEN}/sendMessage"
    )

    try:
        response = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message
            },
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        if not result.get("ok"):
            logger.error("Telegram rejected message")
            return False

        return True

    except Exception as error:
        logger.error("Telegram error: %s", error)
        return False


async def telegram_worker(queue):

    logger.info("Telegram notification worker started")

    while True:
        message = await queue.get()

        try:
            await asyncio.to_thread(
                send_telegram_sync,
                message
            )

        except Exception as error:
            logger.error(
                "Telegram worker error: %s",
                error
            )

        finally:
            queue.task_done()


def queue_message(queue, message):

    try:
        queue.put_nowait(message)

    except asyncio.QueueFull:
        logger.error("Telegram queue full")


# =========================================================
# BITGET CONNECTION
# =========================================================

def create_exchange():

    config = {
        "enableRateLimit": True,
        "timeout": API_TIMEOUT,
        "options": {
            "defaultType": "spot"
        }
    }

    if BITGET_API_KEY:
        config["apiKey"] = BITGET_API_KEY

    if BITGET_SECRET:
        config["secret"] = BITGET_SECRET

    if BITGET_PASSPHRASE:
        config["password"] = BITGET_PASSPHRASE

    return ccxt.bitget(config)


# =========================================================
# HELPERS
# =========================================================

def utc_now():
    return time.strftime(
        "%Y-%m-%d %H:%M:%S UTC",
        time.gmtime()
    )


def valid_number(value):

    try:
        number = float(value)

        return (
            math.isfinite(number)
            and number > 0
        )

    except (TypeError, ValueError):
        return False


def exchange_timestamp_age(timestamp):

    if timestamp is None:
        return None

    try:
        timestamp = float(timestamp)

        if timestamp > 100000000000:
            timestamp /= 1000

        age = time.time() - timestamp

        if age < -5:
            return None

        return max(0, age)

    except (TypeError, ValueError):
        return None


def market_information(exchange, symbol):

    market = exchange.markets.get(symbol)

    if not market:
        return {
            "tradable": False,
            "reason": "MARKET_NOT_FOUND",
            "market_status": "NOT_FOUND"
        }

    if market.get("spot") is not True:
        return {
            "tradable": False,
            "reason": "NOT_CONFIRMED_SPOT",
            "market_status": "REJECTED"
        }

    if market.get("active") is not True:
        return {
            "tradable": False,
            "reason": "MARKET_NOT_CONFIRMED_ACTIVE",
            "market_status": "INACTIVE_OR_UNKNOWN"
        }

    info = market.get("info") or {}

    exchange_status = info.get("status")

    return {
        "tradable": True,
        "reason": None,
        "market_status": "ACTIVE_SPOT",
        "exchange_status": exchange_status
    }


# =========================================================
# ORDER BOOK DEPTH CALCULATION
# =========================================================

def calculate_depth(levels, side, best_price):

    total_quote = 0.0
    valid_levels = 0

    if side == "bid":
        minimum_price = (
            best_price *
            (1 - MAX_DEPTH_SLIPPAGE_PCT / 100)
        )

        for level in levels:

            if len(level) < 2:
                continue

            price, amount = level[0], level[1]

            if not valid_number(price):
                continue

            if not valid_number(amount):
                continue

            price = float(price)
            amount = float(amount)

            if price < minimum_price:
                continue

            total_quote += price * amount
            valid_levels += 1

    else:
        maximum_price = (
            best_price *
            (1 + MAX_DEPTH_SLIPPAGE_PCT / 100)
        )

        for level in levels:

            if len(level) < 2:
                continue

            price, amount = level[0], level[1]

            if not valid_number(price):
                continue

            if not valid_number(amount):
                continue

            price = float(price)
            amount = float(amount)

            if price > maximum_price:
                continue

            total_quote += price * amount
            valid_levels += 1

    return {
        "quote_depth": round(total_quote, 8),
        "levels_counted": valid_levels
    }


# =========================================================
# FEE STORAGE
# =========================================================

fee_cache = {}


# =========================================================
# INDIVIDUAL MARKET VERIFICATION
# =========================================================

async def verify_market(exchange, symbol):

    received_at = time.time()

    result = {
        "symbol": symbol,
        "scan_time": utc_now(),
        "market_status": "UNKNOWN",
        "tradable": False,
        "price_status": "NOT_CHECKED",
        "order_book_status": "NOT_CHECKED",
        "liquidity_status": "NOT_CHECKED",
        "verification_status": "FAIL"
    }

    market_check = market_information(
        exchange,
        symbol
    )

    result.update(market_check)

    if not market_check["tradable"]:

        result["price_status"] = "SKIPPED"
        result["order_book_status"] = "SKIPPED"
        result["liquidity_status"] = "SKIPPED"
        result["verification_reason"] = (
            market_check["reason"]
        )

        return result

    # Fetch ticker and order book concurrently.
    ticker_result, book_result = await asyncio.gather(
        exchange.fetch_ticker(symbol),
        exchange.fetch_order_book(
            symbol,
            limit=ORDER_BOOK_LIMIT
        ),
        return_exceptions=True
    )

    result["request_received_at"] = utc_now()

    # -----------------------------------------------------
    # PRICE CHECK
    # -----------------------------------------------------

    if isinstance(ticker_result, Exception):

        result["price_status"] = "FAILED"
        result["price_error"] = str(ticker_result)[:300]

    else:

        bid = ticker_result.get("bid")
        ask = ticker_result.get("ask")

        if valid_number(bid) and valid_number(ask):

            bid = float(bid)
            ask = float(ask)

            if bid <= ask:

                result["bid"] = bid
                result["ask"] = ask

                result["spread_pct"] = round(
                    ((ask - bid) / ask) * 100,
                    8
                )

                result["price_status"] = "PASS"

                ticker_age = exchange_timestamp_age(
                    ticker_result.get("timestamp")
                )

                result["ticker_exchange_timestamp"] = (
                    ticker_result.get("datetime")
                )

                result["ticker_age_seconds"] = ticker_age

                if ticker_age is None:
                    result["ticker_timestamp_quality"] = (
                        "EXCHANGE_TIMESTAMP_UNAVAILABLE"
                    )
                elif ticker_age > MAX_DATA_AGE_SECONDS:
                    result["price_status"] = "STALE"
                else:
                    result["ticker_timestamp_quality"] = (
                        "EXCHANGE_TIMESTAMP_CHECKED"
                    )

            else:

                result["price_status"] = "INVALID"
                result["price_error"] = "Bid exceeds ask"

        else:

            result["price_status"] = "INVALID"
            result["price_error"] = (
                "Missing or invalid bid/ask"
            )

    # -----------------------------------------------------
    # ORDER BOOK CHECK
    # -----------------------------------------------------

    if isinstance(book_result, Exception):

        result["order_book_status"] = "FAILED"
        result["order_book_error"] = str(book_result)[:300]

    else:

        bids = book_result.get("bids") or []
        asks = book_result.get("asks") or []

        result["bid_levels_returned"] = len(bids)
        result["ask_levels_returned"] = len(asks)

        if not bids or not asks:

            result["order_book_status"] = "EMPTY"

        elif (
            not valid_number(bids[0][0])
            or not valid_number(asks[0][0])
        ):

            result["order_book_status"] = "INVALID"

        else:

            best_bid = float(bids[0][0])
            best_ask = float(asks[0][0])

            bid_depth = calculate_depth(
                bids,
                "bid",
                best_bid
            )

            ask_depth = calculate_depth(
                asks,
                "ask",
                best_ask
            )

            result["best_order_book_bid"] = best_bid
            result["best_order_book_ask"] = best_ask

            result["bid_depth_usdt"] = (
                bid_depth["quote_depth"]
            )

            result["ask_depth_usdt"] = (
                ask_depth["quote_depth"]
            )

            result["bid_depth_levels"] = (
                bid_depth["levels_counted"]
            )

            result["ask_depth_levels"] = (
                ask_depth["levels_counted"]
            )

            result["order_book_status"] = "PASS"

            book_age = exchange_timestamp_age(
                book_result.get("timestamp")
            )

            result["order_book_exchange_timestamp"] = (
                book_result.get("datetime")
            )

            result["order_book_age_seconds"] = book_age

            if book_age is None:
                result["order_book_timestamp_quality"] = (
                    "EXCHANGE_TIMESTAMP_UNAVAILABLE"
                )
            elif book_age > MAX_DATA_AGE_SECONDS:
                result["order_book_status"] = "STALE"
            else:
                result["order_book_timestamp_quality"] = (
                    "EXCHANGE_TIMESTAMP_CHECKED"
                )

            enough_bid_depth = (
                bid_depth["quote_depth"] >= DEPTH_TEST_USDT
            )

            enough_ask_depth = (
                ask_depth["quote_depth"] >= DEPTH_TEST_USDT
            )

            if enough_bid_depth and enough_ask_depth:
                result["liquidity_status"] = "PASS"
            else:
                result["liquidity_status"] = "INSUFFICIENT"

    # -----------------------------------------------------
    # FEE CHECK
    # -----------------------------------------------------

    fee = fee_cache.get(symbol, {})

    result["maker_fee"] = fee.get("maker")
    result["taker_fee"] = fee.get("taker")
    result["fee_status"] = fee.get(
        "status",
        "UNVERIFIED"
    )

    result["fee_updated"] = fee.get("updated")

    # -----------------------------------------------------
    # OVERALL RESULT
    # -----------------------------------------------------

    checks_passed = (
        result["tradable"]
        and result["price_status"] == "PASS"
        and result["order_book_status"] == "PASS"
        and result["liquidity_status"] == "PASS"
        and result["fee_status"] == "VERIFIED"
    )

    if checks_passed:

        result["verification_status"] = "PASS"

        result["verification_reason"] = (
            "Tradable market, valid prices, sufficient "
            "order-book depth and verified fees"
        )

    else:

        result["verification_status"] = "FAIL"

        failed_checks = []

        if not result["tradable"]:
            failed_checks.append("MARKET")

        if result["price_status"] != "PASS":
            failed_checks.append("PRICE")

        if result["order_book_status"] != "PASS":
            failed_checks.append("ORDER_BOOK")

        if result["liquidity_status"] != "PASS":
            failed_checks.append("LIQUIDITY")

        if result["fee_status"] != "VERIFIED":
            failed_checks.append("FEE")

        result["verification_reason"] = ", ".join(
            failed_checks
        )

    result["request_duration_seconds"] = round(
        time.time() - received_at,
        3
    )

    return result


# =========================================================
# PRICE AND LIQUIDITY SCANNER
# =========================================================

async def price_scanner(exchange, queue):

    scan_number = 0

    logger.info(
        "MATU VERIFICATION SCANNER STARTED | "
        "Interval: %s seconds | "
        "Markets: %s",
        SCAN_INTERVAL,
        TEST_SYMBOLS
    )

    next_scan = asyncio.get_running_loop().time()

    while True:

        scan_number += 1

        try:

            results = await asyncio.gather(
                *[
                    verify_market(exchange, symbol)
                    for symbol in TEST_SYMBOLS
                ],
                return_exceptions=True
            )

            successful = 0
            failed = 0
            updated = {}

            for symbol, result in zip(
                TEST_SYMBOLS,
                results
            ):

                if isinstance(result, Exception):

                    logger.error(
                        "%s verification error: %s",
                        symbol,
                        result
                    )

                    updated[symbol] = {
                        "symbol": symbol,
                        "verification_status": "FAIL",
                        "verification_reason": str(result)[:300],
                        "scan_time": utc_now()
                    }

                    failed += 1
                    continue

                updated[symbol] = result

                if result.get("verification_status") == "PASS":
                    successful += 1
                else:
                    failed += 1

                logger.info(
                    "%s | Market: %s | Price: %s | "
                    "Order Book: %s | Liquidity: %s | "
                    "Fees: %s | Overall: %s | "
                    "Bid depth: %s USDT | "
                    "Ask depth: %s USDT",
                    symbol,
                    result.get("market_status"),
                    result.get("price_status"),
                    result.get("order_book_status"),
                    result.get("liquidity_status"),
                    result.get("fee_status"),
                    result.get("verification_status"),
                    result.get("bid_depth_usdt"),
                    result.get("ask_depth_usdt")
                )

            with status_lock:

                market_data.clear()
                market_data.update(updated)

            timestamp = utc_now()

            update_status(
                scanner="RUNNING",
                scan_count=scan_number,
                markets_passed=successful,
                markets_failed=failed,
                last_scan=timestamp,
                last_error=None
            )

            # -------------------------------------------------
            # TELEGRAM SUMMARY
            # -------------------------------------------------

            lines = []

            for symbol in TEST_SYMBOLS:

                item = updated.get(symbol, {})

                lines.append(
                    f"{symbol}\n"
                    f"Market: {item.get('market_status', 'UNKNOWN')}\n"
                    f"Price: {item.get('price_status', 'UNKNOWN')}\n"
                    f"Order Book: {item.get('order_book_status', 'UNKNOWN')}\n"
                    f"Liquidity: {item.get('liquidity_status', 'UNKNOWN')}\n"
                    f"Bid Depth: {item.get('bid_depth_usdt', 'N/A')} USDT\n"
                    f"Ask Depth: {item.get('ask_depth_usdt', 'N/A')} USDT\n"
                    f"Fee: {item.get('fee_status', 'UNVERIFIED')}\n"
                    f"Result: {item.get('verification_status', 'FAIL')}"
                )

            message = (
                "MATU - BITGET VERIFICATION TEST\n\n"
                f"Cycle: #{scan_number}\n"
                f"Markets Tested: {len(TEST_SYMBOLS)}\n"
                f"Passed: {successful}\n"
                f"Failed: {failed}\n"
                f"Test Depth: {DEPTH_TEST_USDT} USDT\n"
                f"Maximum Depth Price Range: "
                f"{MAX_DEPTH_SLIPPAGE_PCT}%\n"
                f"Scan Time: {timestamp}\n\n"
                + "\n\n".join(lines)
                + "\n\nMODE: READ-ONLY"
            )

            queue_message(queue, message)

        except Exception as error:

            logger.exception(
                "Verification cycle failed"
            )

            update_status(
                scanner="RUNNING - RETRYING",
                last_error=str(error)
            )

            queue_message(
                queue,
                (
                    "MATU VERIFICATION ERROR\n\n"
                    f"Cycle: #{scan_number}\n"
                    f"Error: {str(error)[:500]}\n"
                    "MATU will retry.\n"
                    "MODE: READ-ONLY"
                )
            )

        # Start-to-start scan interval.
        next_scan += SCAN_INTERVAL

        now = asyncio.get_running_loop().time()

        delay = next_scan - now

        if delay > 0:
            await asyncio.sleep(delay)
        else:
            next_scan = now


# =========================================================
# ACTUAL FEE RETRIEVAL
# =========================================================

async def retrieve_one_fee(exchange, symbol):

    try:

        result = await exchange.fetch_trading_fee(symbol)

        maker = result.get("maker")
        taker = result.get("taker")

        if maker is None or taker is None:
            raise ValueError(
                "Maker/taker fee missing from response"
            )

        maker = float(maker)
        taker = float(taker)

        if (
            not math.isfinite(maker)
            or not math.isfinite(taker)
            or maker < 0
            or taker < 0
        ):
            raise ValueError("Invalid fee values")

        fee_cache[symbol] = {
            "maker": maker,
            "taker": taker,
            "status": "VERIFIED",
            "updated": utc_now()
        }

        logger.info(
            "%s | Maker: %s | Taker: %s | Fee: VERIFIED",
            symbol,
            maker,
            taker
        )

        return True

    except Exception as error:

        previous = fee_cache.get(symbol)

        if previous and previous.get("maker") is not None:

            previous["status"] = "STALE"

        else:

            fee_cache[symbol] = {
                "maker": None,
                "taker": None,
                "status": "UNVERIFIED",
                "updated": None
            }

        logger.warning(
            "%s fee retrieval failed: %s",
            symbol,
            error
        )

        return False


async def refresh_fees(exchange):

    successful = 0
    failed = 0

    logger.info(
        "Starting fee verification for test markets"
    )

    for symbol in TEST_SYMBOLS:

        result = await retrieve_one_fee(
            exchange,
            symbol
        )

        if result:
            successful += 1
        else:
            failed += 1

    timestamp = utc_now()

    update_status(
        last_fee_scan=timestamp
    )

    logger.info(
        "FEE VERIFICATION FINISHED | "
        "Verified: %s | Failed: %s",
        successful,
        failed
    )

    return successful, failed


async def fee_scanner(exchange):

    logger.info("MATU fee scanner started")

    while True:

        successful, failed = await refresh_fees(
            exchange
        )

        if failed:
            await asyncio.sleep(FEE_RETRY_SECONDS)
        else:
            await asyncio.sleep(FEE_REFRESH_SECONDS)


# =========================================================
# MATU ENGINE
# =========================================================

async def run_matu():

    exchange = create_exchange()

    queue = asyncio.Queue(maxsize=100)

    telegram_task = asyncio.create_task(
        telegram_worker(queue)
    )

    try:

        logger.info("MATU ENGINE STARTING")
        logger.info("Loading Bitget Spot markets")

        await exchange.load_markets()

        logger.info(
            "Bitget markets loaded: %s",
            len(exchange.markets)
        )

        for symbol in TEST_SYMBOLS:

            market = exchange.markets.get(symbol)

            if not market:

                logger.error(
                    "%s does not exist in Bitget market list",
                    symbol
                )

                continue

            logger.info(
                "%s | Spot: %s | Active: %s",
                symbol,
                market.get("spot"),
                market.get("active")
            )

        update_status(
            scanner="RUNNING",
            last_error=None
        )

        # Retrieve fees once before the first price cycle.
        await refresh_fees(exchange)

        await asyncio.gather(
            price_scanner(
                exchange,
                queue
            ),
            fee_scanner(exchange)
        )

    finally:

        telegram_task.cancel()

        try:
            await telegram_task
        except asyncio.CancelledError:
            pass

        await exchange.close()


# =========================================================
# BACKGROUND RESTART PROTECTION
# =========================================================

def scanner_worker():

    logger.info("MATU background scanner started")

    while True:

        try:
            asyncio.run(run_matu())

        except Exception as error:

            logger.exception(
                "MATU ENGINE STOPPED - RESTARTING"
            )

            update_status(
                scanner="RESTARTING",
                last_error=str(error)
            )

            time.sleep(5)


# =========================================================
# START SCANNER ONCE
# =========================================================

scanner_started = False
scanner_start_lock = threading.Lock()


def start_scanner():

    global scanner_started

    with scanner_start_lock:

        if scanner_started:
            return

        scanner_started = True

        thread = threading.Thread(
            target=scanner_worker,
            name="MATU-Scanner",
            daemon=True
        )

        thread.start()

        logger.info("MATU scanner thread launched")


start_scanner()


# =========================================================
# LOCAL RUN
# =========================================================

if __name__ == "__main__":

    port = int(os.getenv("PORT", "10000"))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        use_reloader=False
    )
