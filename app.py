
import os
import time
import asyncio
import logging
import threading
import requests

import ccxt.async_support as ccxt
from flask import Flask, jsonify


# =========================================================
# MATU - BITGET BTC/USDT CONTINUOUS SCANNER
# READ-ONLY TEST VERSION
# =========================================================

APP_NAME = "MATU"

SYMBOL = "BTC/USDT"

SCAN_INTERVAL_SECONDS = max(
    5,
    int(os.getenv("SCAN_INTERVAL_SECONDS", "5"))
)

FEE_REFRESH_SECONDS = max(
    30,
    int(os.getenv("FEE_REFRESH_SECONDS", "300"))
)

FEE_RETRY_SECONDS = max(
    30,
    int(os.getenv("FEE_RETRY_SECONDS", "60"))
)

ORDER_BOOK_LIMIT = 20

BITGET_API_KEY = os.getenv("BITGET_API_KEY", "")
BITGET_SECRET = os.getenv("BITGET_SECRET", "")
BITGET_PASSPHRASE = (
    os.getenv("BITGET_PASSPHRASE")
    or os.getenv("BITGET_PASSWORD")
    or ""
)

BOT_TOKEN = os.getenv("BOT_TOKEN", "")

TELEGRAM_CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID")
    or os.getenv("CHAT_ID")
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
    "symbol": SYMBOL,
    "mode": "READ-ONLY",
    "scanner": "STARTING",
    "scan_count": 0,
    "last_scan": None,
    "bid": None,
    "ask": None,
    "spread_pct": None,
    "fee_status": "NOT CHECKED",
    "taker_fee": None,
    "maker_fee": None,
    "last_fee_update": None,
    "last_error": None
}


def update_status(**kwargs):
    with status_lock:
        status.update(kwargs)


def get_status():
    with status_lock:
        return dict(status)


@app.route("/")
def home():
    return jsonify({
        "application": APP_NAME,
        "message": "MATU Bitget scanner is running",
        "mode": "READ-ONLY",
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


# =========================================================
# TELEGRAM
# =========================================================

def send_telegram_sync(message):
    if not BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.warning("Telegram is not configured")
        return False

    url = (
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    )

    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message
    }

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        if not result.get("ok"):
            logger.error("Telegram rejected message: %s", result)
            return False

        return True

    except Exception as error:
        logger.error("Telegram delivery failed: %s", error)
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


def queue_telegram_message(queue, message):
    try:
        queue.put_nowait(message)

    except asyncio.QueueFull:
        logger.error(
            "Telegram notification queue is full"
        )


# =========================================================
# EXCHANGE CONFIGURATION
# =========================================================

def create_exchange():

    config = {
        "enableRateLimit": True,
        "timeout": 15000,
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
# FEE MANAGEMENT
# =========================================================

fee_data = {
    "status": "NOT CHECKED",
    "maker": None,
    "taker": None,
    "last_update": None,
    "next_attempt": 0
}


async def refresh_actual_fees(exchange):

    now = time.monotonic()

    if now < fee_data["next_attempt"]:
        return

    if not (
        BITGET_API_KEY
        and BITGET_SECRET
        and BITGET_PASSPHRASE
    ):
        fee_data["status"] = "UNVERIFIED"

        fee_data["next_attempt"] = (
            now + FEE_RETRY_SECONDS
        )

        update_status(
            fee_status="UNVERIFIED",
            last_error="Bitget API credentials are incomplete"
        )

        logger.warning(
            "Actual fee retrieval unavailable: "
            "Bitget API credentials are incomplete"
        )

        return

    logger.info(
        "Retrieving actual Bitget trading fees for %s",
        SYMBOL
    )

    try:
        result = await exchange.fetch_trading_fee(SYMBOL)

        maker = result.get("maker")
        taker = result.get("taker")

        if maker is None or taker is None:
            raise ValueError(
                "Bitget returned incomplete fee information"
            )

        maker = float(maker)
        taker = float(taker)

        if maker < 0 or taker < 0:
            raise ValueError(
                "Invalid negative fee returned by exchange"
            )

        fee_data["maker"] = maker
        fee_data["taker"] = taker
        fee_data["status"] = "VERIFIED"
        fee_data["last_update"] = time.strftime(
            "%Y-%m-%d %H:%M:%S UTC",
            time.gmtime()
        )

        fee_data["next_attempt"] = (
            now + FEE_REFRESH_SECONDS
        )

        update_status(
            fee_status="VERIFIED",
            maker_fee=maker,
            taker_fee=taker,
            last_fee_update=fee_data["last_update"],
            last_error=None
        )

        logger.info(
            "ACTUAL BITGET FEES | Maker: %.6f%% | Taker: %.6f%%",
            maker * 100,
            taker * 100
        )

    except Exception as error:

        logger.exception(
            "Actual Bitget fee retrieval failed"
        )

        # Preserve previously verified fees.
        if fee_data["last_update"] is not None:
            fee_data["status"] = "STALE"
            displayed_status = "STALE"
        else:
            fee_data["status"] = "UNVERIFIED"
            displayed_status = "UNVERIFIED"

        fee_data["next_attempt"] = (
            now + FEE_RETRY_SECONDS
        )

        update_status(
            fee_status=displayed_status,
            last_error=str(error)
        )


# =========================================================
# PRICE SCANNER
# =========================================================

async def scan_btc_usdt(exchange, queue, scan_number):

    try:
        order_book = await exchange.fetch_order_book(
            SYMBOL,
            limit=ORDER_BOOK_LIMIT
        )

        bids = order_book.get("bids") or []
        asks = order_book.get("asks") or []

        if not bids or not asks:
            raise ValueError(
                "Order book returned no bid or ask prices"
            )

        bid = float(bids[0][0])
        ask = float(asks[0][0])

        if bid <= 0 or ask <= 0:
            raise ValueError(
                "Invalid BTC/USDT order book prices"
            )

        spread_pct = (
            (bid - ask) / ask
        ) * 100

        timestamp = time.strftime(
            "%Y-%m-%d %H:%M:%S UTC",
            time.gmtime()
        )

        update_status(
            scanner="RUNNING",
            scan_count=scan_number,
            last_scan=timestamp,
            bid=bid,
            ask=ask,
            spread_pct=spread_pct,
            last_error=None
        )

        logger.info(
            "BTC/USDT SCAN #%s | Bid: %.2f | Ask: %.2f | Spread: %.6f%%",
            scan_number,
            bid,
            ask,
            spread_pct
        )

        # Refresh actual fees when due.
        await refresh_actual_fees(exchange)

        current_fee = fee_data["taker"]

        if current_fee is not None:
            fee_text = (
                f"{current_fee * 100:.6f}%"
            )
        else:
            fee_text = "UNAVAILABLE"

        # This is a cost estimate, not a confirmed profit.
        if current_fee is not None:
            round_trip_cost = (
                ((ask - bid) / ask) * 100
                + (2 * current_fee * 100)
            )

            cost_text = (
                f"{round_trip_cost:.6f}%"
            )
        else:
            cost_text = "UNVERIFIED"

        message = (
            "MATU - BITGET SCAN UPDATE\n\n"
            f"Cycle: #{scan_number}\n"
            "Exchange: Bitget Spot\n"
            f"Pair: {SYMBOL}\n\n"
            f"Best Bid: ${bid:,.2f}\n"
            f"Best Ask: ${ask:,.2f}\n"
            f"Bid/Ask Spread: {spread_pct:.6f}%\n\n"
            f"Actual Taker Fee: {fee_text}\n"
            f"Fee Status: {fee_data['status']}\n"
            f"Estimated Round-Trip Cost: {cost_text}\n\n"
            f"Scan Time: {timestamp}\n"
            "Mode: READ-ONLY"
        )

        queue_telegram_message(queue, message)

        return True

    except Exception as error:

        logger.exception(
            "BTC/USDT scan #%s failed",
            scan_number
        )

        update_status(
            scanner="RUNNING - RETRYING",
            scan_count=scan_number,
            last_error=str(error)
        )

        message = (
            "MATU - SCAN ERROR\n\n"
            f"Cycle: #{scan_number}\n"
            "Exchange: Bitget Spot\n"
            f"Pair: {SYMBOL}\n"
            f"Error: {str(error)[:700]}\n\n"
            "MATU will continue trying.\n"
            "Mode: READ-ONLY"
        )

        queue_telegram_message(queue, message)

        return False


# =========================================================
# CONTINUOUS SCANNER ENGINE
# =========================================================

async def run_matu():

    exchange = create_exchange()

    queue = asyncio.Queue(maxsize=100)

    telegram_task = asyncio.create_task(
        telegram_worker(queue)
    )

    scan_number = 0

    try:

        logger.info("MATU ENGINE STARTING")
        logger.info("Loading Bitget spot markets")

        await exchange.load_markets()

        if SYMBOL not in exchange.markets:
            raise ValueError(
                f"{SYMBOL} is not available in Bitget markets"
            )

        logger.info(
            "BTC/USDT market loaded successfully"
        )

        logger.info(
            "PRICE SCANNER STARTED | Interval: %s seconds",
            SCAN_INTERVAL_SECONDS
        )

        update_status(
            scanner="RUNNING",
            last_error=None
        )

        next_scan = asyncio.get_running_loop().time()

        while True:

            scan_number += 1

            await scan_btc_usdt(
                exchange,
                queue,
                scan_number
            )

            # Schedule the next cycle without overlapping scans.
            next_scan += SCAN_INTERVAL_SECONDS

            now = asyncio.get_running_loop().time()

            delay = next_scan - now

            if delay > 0:
                await asyncio.sleep(delay)
            else:
                # If a request took longer than the interval,
                # start another scan immediately.
                next_scan = now

    finally:

        logger.warning(
            "Closing Bitget exchange connection"
        )

        telegram_task.cancel()

        try:
            await telegram_task
        except asyncio.CancelledError:
            pass

        await exchange.close()


# =========================================================
# BACKGROUND WORKER WITH RESTART PROTECTION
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
# START BACKGROUND SCANNER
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
            "MATU background thread launched"
        )


# Start for both direct Python and Gunicorn deployments.
start_scanner()


# =========================================================
# LOCAL RUN
# =========================================================

if __name__ == "__main__":

    port = int(
        os.getenv("PORT", "10000")
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        use_reloader=False
    )
