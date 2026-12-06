
import os
import time
import asyncio
import logging
import threading
import requests

import ccxt.async_support as ccxt
from flask import Flask, jsonify


# =========================================================
# MATU - ALL BITGET SPOT MARKETS
# READ-ONLY PRICE AND ACTUAL FEE SCANNER
# =========================================================

APP_NAME = "MATU"

SCAN_INTERVAL = max(
    5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5"))
)

FEE_REFRESH_SECONDS = max(
    300, int(os.getenv("FEE_REFRESH_SECONDS", "3600"))
)

FEE_RETRY_SECONDS = max(
    60, int(os.getenv("FEE_RETRY_SECONDS", "300"))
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
    "total_spot_markets": 0,
    "markets_with_prices": 0,
    "markets_with_verified_fees": 0,
    "markets_with_unverified_fees": 0,
    "scan_count": 0,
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
        "message": "MATU all-market scanner running",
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
        "total_markets": len(data),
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
        logger.error(
            "Telegram queue full; summary skipped"
        )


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
# MARKET STORAGE
# =========================================================

fee_cache = {}

fee_lock = asyncio.Lock()


def eligible_spot_symbols(exchange):

    symbols = []

    for symbol, market in exchange.markets.items():

        if not market.get("spot"):
            continue

        if market.get("active") is False:
            continue

        if not market.get("base") or not market.get("quote"):
            continue

        symbols.append(symbol)

    return sorted(set(symbols))


# =========================================================
# PRICE SCANNER - ALL SPOT MARKETS
# =========================================================

async def price_scanner(exchange, symbols, queue):

    scan_number = 0

    logger.info(
        "ALL-MARKET PRICE SCANNER STARTED | "
        "Interval: %s seconds",
        SCAN_INTERVAL
    )

    next_scan = asyncio.get_running_loop().time()

    while True:

        scan_number += 1

        try:

            # One bulk ticker request for all available markets.
            tickers = await exchange.fetch_tickers()

            successful = 0
            missing = 0

            timestamp = time.strftime(
                "%Y-%m-%d %H:%M:%S UTC",
                time.gmtime()
            )

            updated = {}

            for symbol in symbols:

                ticker = tickers.get(symbol)

                if not ticker:
                    missing += 1
                    continue

                bid = ticker.get("bid")
                ask = ticker.get("ask")

                if bid is None or ask is None:
                    missing += 1
                    continue

                try:
                    bid = float(bid)
                    ask = float(ask)

                    if bid <= 0 or ask <= 0:
                        missing += 1
                        continue

                except (TypeError, ValueError):
                    missing += 1
                    continue

                # Conventional bid/ask spread.
                spread_pct = (
                    (ask - bid) / ask
                ) * 100

                fee = fee_cache.get(symbol, {})

                updated[symbol] = {
                    "symbol": symbol,
                    "bid": bid,
                    "ask": ask,
                    "spread_pct": spread_pct,
                    "maker_fee": fee.get("maker"),
                    "taker_fee": fee.get("taker"),
                    "fee_status": fee.get(
                        "status", "UNVERIFIED"
                    ),
                    "last_price_update": timestamp
                }

                successful += 1

            with status_lock:

                market_data.clear()
                market_data.update(updated)

            verified_fees = sum(
                1 for item in fee_cache.values()
                if item.get("status") == "VERIFIED"
            )

            unverified_fees = max(
                0,
                len(symbols) - verified_fees
            )

            update_status(
                scanner="RUNNING",
                total_spot_markets=len(symbols),
                markets_with_prices=successful,
                markets_with_verified_fees=verified_fees,
                markets_with_unverified_fees=unverified_fees,
                scan_count=scan_number,
                last_scan=timestamp,
                last_error=None
            )

            logger.info(
                "MARKET SCAN #%s | "
                "Prices: %s | Missing: %s | "
                "Verified fees: %s | Total markets: %s",
                scan_number,
                successful,
                missing,
                verified_fees,
                len(symbols)
            )

            # Log individual market results.
            for symbol, item in updated.items():

                logger.info(
                    "%s | Bid: %s | Ask: %s | "
                    "Spread: %.6f%% | "
                    "Maker: %s | Taker: %s | Fee: %s",
                    symbol,
                    item["bid"],
                    item["ask"],
                    item["spread_pct"],
                    item["maker_fee"],
                    item["taker_fee"],
                    item["fee_status"]
                )

            # Send one summary per completed market cycle.
            message = (
                "MATU - ALL SPOT MARKET SCAN\n\n"
                f"Cycle: #{scan_number}\n"
                f"Total Spot Markets: {len(symbols)}\n"
                f"Prices Retrieved: {successful}\n"
                f"Prices Missing: {missing}\n"
                f"Fees Verified: {verified_fees}\n"
                f"Fees Not Verified: {unverified_fees}\n"
                f"Scan Time: {timestamp}\n\n"
                "Individual pair results are available "
                "in MATU logs and /markets.\n\n"
                "Mode: READ-ONLY"
            )

            queue_message(queue, message)

        except Exception as error:

            logger.exception(
                "All-market price scan failed"
            )

            update_status(
                scanner="RUNNING - RETRYING",
                last_error=str(error)
            )

            queue_message(
                queue,
                (
                    "MATU MARKET SCAN ERROR\n\n"
                    f"Cycle: #{scan_number}\n"
                    f"Error: {str(error)[:700]}\n"
                    "MATU will retry.\n"
                    "Mode: READ-ONLY"
                )
            )

        # Target a five-second start-to-start interval.
        next_scan += SCAN_INTERVAL

        now = asyncio.get_running_loop().time()

        delay = next_scan - now

        if delay > 0:
            await asyncio.sleep(delay)
        else:
            next_scan = now


# =========================================================
# ACTUAL FEE SCANNER - ALL SPOT MARKETS
# =========================================================

async def retrieve_one_fee(exchange, symbol):

    try:

        result = await exchange.fetch_trading_fee(symbol)

        maker = result.get("maker")
        taker = result.get("taker")

        if maker is None or taker is None:
            raise ValueError(
                "Incomplete maker/taker fee response"
            )

        maker = float(maker)
        taker = float(taker)

        if maker < 0 or taker < 0:
            raise ValueError("Invalid negative fee")

        async with fee_lock:

            fee_cache[symbol] = {
                "maker": maker,
                "taker": taker,
                "status": "VERIFIED",
                "updated": time.strftime(
                    "%Y-%m-%d %H:%M:%S UTC",
                    time.gmtime()
                )
            }

        return True

    except Exception:

        # Preserve an older verified result, but mark it stale.
        async with fee_lock:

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

        return False


async def fee_scanner(exchange, symbols):

    logger.info(
        "ALL-MARKET FEE SCANNER STARTED"
    )

    while True:

        started = time.monotonic()

        successful = 0
        failed = 0

        logger.info(
            "Starting actual fee retrieval for %s Spot markets",
            len(symbols)
        )

        # Prefer the exchange's bulk fee endpoint if CCXT
        # advertises support for it.
        bulk_completed = False

        if exchange.has.get("fetchTradingFees"):

            try:

                results = await exchange.fetch_trading_fees()

                if isinstance(results, dict):

                    for symbol in symbols:

                        result = results.get(symbol)

                        if not result:
                            failed += 1
                            continue

                        maker = result.get("maker")
                        taker = result.get("taker")

                        if maker is None or taker is None:
                            failed += 1
                            continue

                        try:

                            maker = float(maker)
                            taker = float(taker)

                            if maker < 0 or taker < 0:
                                failed += 1
                                continue

                            fee_cache[symbol] = {
                                "maker": maker,
                                "taker": taker,
                                "status": "VERIFIED",
                                "updated": time.strftime(
                                    "%Y-%m-%d %H:%M:%S UTC",
                                    time.gmtime()
                                )
                            }

                            successful += 1

                        except (TypeError, ValueError):
                            failed += 1

                    bulk_completed = True

            except Exception as error:

                logger.warning(
                    "Bulk fee retrieval unavailable: %s. "
                    "Trying individual markets.",
                    error
                )

        # Fallback: retrieve actual fees individually.
        if not bulk_completed:

            successful = 0
            failed = 0

            for index, symbol in enumerate(symbols, start=1):

                result = await retrieve_one_fee(
                    exchange,
                    symbol
                )

                if result:
                    successful += 1
                else:
                    failed += 1

                if index % 50 == 0:

                    logger.info(
                        "Fee retrieval progress: %s/%s | "
                        "Verified: %s | Failed: %s",
                        index,
                        len(symbols),
                        successful,
                        failed
                    )

        verified_total = sum(
            1 for item in fee_cache.values()
            if item.get("status") == "VERIFIED"
        )

        elapsed = time.monotonic() - started

        timestamp = time.strftime(
            "%Y-%m-%d %H:%M:%S UTC",
            time.gmtime()
        )

        update_status(
            markets_with_verified_fees=verified_total,
            markets_with_unverified_fees=max(
                0,
                len(symbols) - verified_total
            ),
            last_fee_scan=timestamp
        )

        logger.info(
            "FEE SCAN FINISHED | "
            "Verified: %s | Failed: %s | "
            "Elapsed: %.1f seconds",
            successful,
            failed,
            elapsed
        )

        # Retry sooner if fee retrieval was incomplete.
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

        symbols = eligible_spot_symbols(exchange)

        if not symbols:
            raise RuntimeError(
                "No eligible Bitget Spot markets found"
            )

        logger.info(
            "Eligible Spot markets loaded: %s",
            len(symbols)
        )

        update_status(
            scanner="RUNNING",
            total_spot_markets=len(symbols),
            last_error=None
        )

        await asyncio.gather(
            price_scanner(
                exchange,
                symbols,
                queue
            ),
            fee_scanner(
                exchange,
                symbols
            )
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

        logger.info(
            "MATU scanner thread launched"
        )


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
