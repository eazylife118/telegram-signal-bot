
import os
import time
import asyncio
import logging
import threading
from datetime import datetime, timezone

import requests
import ccxt.async_support as ccxt
from flask import Flask, jsonify

# ============================================================
# MATU - CONTINUOUS BITGET BTC/USDT SCANNER
# Independent price and fee workers
# READ-ONLY - NO ORDERS - NO WITHDRAWALS
# ============================================================

app = Flask(__name__)

# ---------------- CONFIGURATION ----------------

SYMBOL = "BTC/USDT"

TRADE_SIZE_USDT = float(
    os.getenv("TRADE_SIZE_USDT", "20")
)

SCAN_INTERVAL = max(
    2, int(os.getenv("SCAN_INTERVAL_SECONDS", "5"))
)

FEE_REFRESH_INTERVAL = max(
    60, int(os.getenv("FEE_REFRESH_SECONDS", "900"))
)

FEE_RETRY_INTERVAL = 60

ORDER_BOOK_LIMIT = 20

MIN_NET_PROFIT_USDT = float(
    os.getenv("MIN_NET_PROFIT_USDT", "0.01")
)

ALERT_COOLDOWN = 1800

BITGET_API_KEY = os.getenv("BITGET_API_KEY", "")
BITGET_SECRET = os.getenv("BITGET_SECRET", "")
BITGET_PASSPHRASE = os.getenv(
    "BITGET_PASSPHRASE",
    os.getenv("BITGET_PASSWORD", "")
)

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
CHAT_ID = os.getenv(
    "TELEGRAM_CHAT_ID",
    os.getenv("CHAT_ID", "")
)

# ---------------- LOGGING ----------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("MATU")

# ---------------- SHARED STATE ----------------

state_lock = threading.Lock()

status = {
    "bot": "STARTING",
    "exchange": "BITGET",
    "symbol": SYMBOL,
    "scan_count": 0,
    "bid": None,
    "ask": None,
    "spread_pct": None,
    "maker_fee": None,
    "taker_fee": None,
    "fee_status": "NOT VERIFIED",
    "fee_last_updated": None,
    "last_scan": None,
    "last_error": None,
    "simulated_profit": None
}

# ---------------- STATUS HELPERS ----------------

def update_status(**kwargs):
    with state_lock:
        status.update(kwargs)


def get_status():
    with state_lock:
        return dict(status)


# ---------------- TELEGRAM ----------------

def telegram_send(message):
    if not BOT_TOKEN or not CHAT_ID:
        return False

    try:
        response = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            json={
                "chat_id": CHAT_ID,
                "text": message
            },
            timeout=10
        )

        response.raise_for_status()
        return True

    except Exception as error:
        log.error("Telegram error: %s", error)
        return False


async def notify(message):
    # Prevent synchronous Telegram requests blocking market scanning.
    await asyncio.to_thread(telegram_send, message)


# ---------------- ORDER BOOK CALCULATIONS ----------------

def simulate_buy(asks, usdt_amount):

    remaining = usdt_amount
    total_btc = 0.0
    total_spent = 0.0

    for price, amount in asks:

        if price <= 0 or amount <= 0:
            continue

        spend = min(remaining, price * amount)

        total_btc += spend / price
        total_spent += spend
        remaining -= spend

        if remaining <= 1e-8:
            break

    if remaining > 1e-8 or total_btc <= 0:
        return None

    return {
        "btc": total_btc,
        "spent": total_spent,
        "average": total_spent / total_btc
    }


def simulate_sell(bids, btc_amount):

    remaining = btc_amount
    total_usdt = 0.0

    for price, amount in bids:

        if price <= 0 or amount <= 0:
            continue

        filled = min(remaining, amount)

        total_usdt += filled * price
        remaining -= filled

        if remaining <= 1e-12:
            break

    if remaining > 1e-8:
        return None

    return total_usdt


def calculate_result(book, taker_fee):

    buy = simulate_buy(
        book["asks"],
        TRADE_SIZE_USDT
    )

    if buy is None:
        return None

    btc_after_fee = buy["btc"] * (1 - taker_fee)

    sell_gross = simulate_sell(
        book["bids"],
        btc_after_fee
    )

    if sell_gross is None:
        return None

    final_usdt = sell_gross * (1 - taker_fee)

    profit = final_usdt - TRADE_SIZE_USDT

    return {
        "buy_average": buy["average"],
        "btc_bought": buy["btc"],
        "sell_gross": sell_gross,
        "final_usdt": final_usdt,
        "profit": profit,
        "roi_pct": profit / TRADE_SIZE_USDT * 100
    }


# ============================================================
# PRICE SCANNER - RUNS INDEPENDENTLY
# ============================================================

async def price_scanner(exchange):

    scan_count = 0
    last_alert_time = 0

    log.info(
        "PRICE SCANNER STARTED | Interval: %s seconds",
        SCAN_INTERVAL
    )

    while True:

        cycle_start = time.monotonic()

        try:

            # Fetch live order book
            book = await exchange.fetch_order_book(
                SYMBOL,
                limit=ORDER_BOOK_LIMIT
            )

            bids = book.get("bids", [])
            asks = book.get("asks", [])

            if not bids or not asks:
                raise RuntimeError("Empty order book")

            bid = float(bids[0][0])
            ask = float(asks[0][0])

            if bid <= 0 or ask <= 0 or bid > ask:
                raise RuntimeError("Invalid order book prices")

            spread = ask - bid
            spread_pct = spread / ask * 100

            scan_count += 1

            current = get_status()

            # Use fees only when independently verified
            result = None

            if (
                current["fee_status"] == "VERIFIED"
                and current["taker_fee"] is not None
            ):

                result = calculate_result(
                    book,
                    float(current["taker_fee"])
                )

            profit = result["profit"] if result else None

            update_status(
                bot="RUNNING",
                scan_count=scan_count,
                bid=bid,
                ask=ask,
                spread_pct=spread_pct,
                last_scan=datetime.now(
                    timezone.utc
                ).isoformat(),
                simulated_profit=profit,
                last_error=None
            )

            # Log EVERY successful scan
            if result is not None:

                log.info(
                    "SCAN #%s | BTC/USDT | "
                    "Bid: %.2f | Ask: %.2f | "
                    "Spread: %.6f%% | "
                    "Net: $%.6f | ROI: %.5f%%",
                    scan_count,
                    bid,
                    ask,
                    spread_pct,
                    result["profit"],
                    result["roi_pct"]
                )

                # Telegram alert with cooldown
                if (
                    result["profit"] >= MIN_NET_PROFIT_USDT
                    and time.monotonic() - last_alert_time
                    >= ALERT_COOLDOWN
                ):

                    await notify(
                        "MATU POSITIVE SIMULATION\n"
                        "Bitget BTC/USDT\n"
                        f"Bid: ${bid:.2f}\n"
                        f"Ask: ${ask:.2f}\n"
                        f"Net simulated result: "
                        f"${result['profit']:.4f}\n"
                        f"ROI: {result['roi_pct']:.4f}%\n"
                        "READ-ONLY. Not an execution guarantee."
                    )

                    last_alert_time = time.monotonic()

            else:

                log.info(
                    "SCAN #%s | BTC/USDT | "
                    "Bid: %.2f | Ask: %.2f | "
                    "Spread: %.6f%% | "
                    "Fees: UNVERIFIED or insufficient depth",
                    scan_count,
                    bid,
                    ask,
                    spread_pct
                )

        except asyncio.CancelledError:
            raise

        except Exception as error:

            log.exception(
                "PRICE SCAN FAILED | Cycle: %s",
                scan_count + 1
            )

            update_status(
                last_error=str(error)
            )

        elapsed = time.monotonic() - cycle_start

        await asyncio.sleep(
            max(0.1, SCAN_INTERVAL - elapsed)
        )


# ============================================================
# FEE SCANNER - RUNS INDEPENDENTLY
# ============================================================

async def fee_scanner(exchange):

    if not all([
        BITGET_API_KEY,
        BITGET_SECRET,
        BITGET_PASSPHRASE
    ]):

        log.warning(
            "Fee scanner: credentials missing. "
            "Price scanner will continue."
        )

        update_status(
            fee_status="UNVERIFIED"
        )

        return

    last_notification = None

    log.info("INDEPENDENT FEE SCANNER STARTED")

    while True:

        try:

            log.info(
                "Retrieving authenticated Bitget fees"
            )

            fee_data = await exchange.fetch_trading_fee(
                SYMBOL
            )

            maker = fee_data.get("maker")
            taker = fee_data.get("taker")

            if maker is None or taker is None:
                raise ValueError("Fee data incomplete")

            maker = float(maker)
            taker = float(taker)

            if not (
                0 <= maker < 1
                and 0 <= taker < 1
            ):
                raise ValueError("Invalid fee values")

            update_status(
                maker_fee=maker,
                taker_fee=taker,
                fee_status="VERIFIED",
                fee_last_updated=datetime.now(
                    timezone.utc
                ).isoformat()
            )

            log.info(
                "ACTUAL FEES VERIFIED | "
                "Maker: %.6f%% | Taker: %.6f%%",
                maker * 100,
                taker * 100
            )

            if last_notification != "VERIFIED":

                await notify(
                    "MATU FEE VERIFICATION\n"
                    "Exchange: Bitget\n"
                    f"Pair: {SYMBOL}\n"
                    f"Maker: {maker * 100:.6f}%\n"
                    f"Taker: {taker * 100:.6f}%\n"
                    "Source: Authenticated account fee API."
                )

                last_notification = "VERIFIED"

            # Normal fee refresh interval
            await asyncio.sleep(FEE_REFRESH_INTERVAL)

        except asyncio.CancelledError:
            raise

        except Exception as error:

            log.exception(
                "FEE RETRIEVAL FAILED"
            )

            # Do not use stale or estimated fees for profit claims
            update_status(
                maker_fee=None,
                taker_fee=None,
                fee_status="UNVERIFIED",
                simulated_profit=None,
                last_error=str(error)
            )

            if last_notification != "UNVERIFIED":

                await notify(
                    "MATU FEE WARNING\n"
                    "Actual fees unavailable.\n"
                    "Price scanning continues.\n"
                    "Profit calculations paused."
                )

                last_notification = "UNVERIFIED"

            # Retry independently without stopping price scanning
            await asyncio.sleep(FEE_RETRY_INTERVAL)


# ============================================================
# MAIN ASYNC ENGINE
# ============================================================

async def run_matu():

    exchange = ccxt.bitget({

        "apiKey": BITGET_API_KEY,
        "secret": BITGET_SECRET,
        "password": BITGET_PASSPHRASE,

        "enableRateLimit": True,
        "timeout": 15000,

        "options": {
            "defaultType": "spot"
        }
    })

    tasks = []

    try:

        log.info("MATU ENGINE STARTING")
        log.info("Loading Bitget spot markets")

        await exchange.load_markets()

        if SYMBOL not in exchange.markets:
            raise RuntimeError(
                f"{SYMBOL} not available on Bitget spot"
            )

        log.info(
            "BTC/USDT market loaded successfully"
        )

        update_status(
            bot="RUNNING",
            last_error=None
        )

        await notify(
            "MATU STARTED\n"
            "Exchange: Bitget\n"
            "Market: BTC/USDT\n"
            "Mode: READ-ONLY\n"
            "Continuous price scanning enabled."
        )

        # Independent tasks share one rate-limited exchange
        tasks = [
            asyncio.create_task(
                price_scanner(exchange),
                name="MATU-PRICE-SCANNER"
            ),
            asyncio.create_task(
                fee_scanner(exchange),
                name="MATU-FEE-SCANNER"
            )
        ]

        await asyncio.gather(*tasks)

    finally:

        for task in tasks:
            if not task.done():
                task.cancel()

        if tasks:
            await asyncio.gather(
                *tasks,
                return_exceptions=True
            )

        await exchange.close()

        log.warning("MATU exchange connection closed")


# ============================================================
# AUTOMATIC ENGINE RECOVERY
# ============================================================

def scanner_worker():

    while True:

        try:

            log.info("MATU background scanner started")

            asyncio.run(run_matu())

            log.warning(
                "MATU engine exited unexpectedly"
            )

        except Exception as error:

            log.exception(
                "MATU ENGINE CRASHED: %s",
                error
            )

        update_status(
            bot="RECONNECTING"
        )

        log.warning(
            "MATU restarting in 10 seconds"
        )

        time.sleep(10)


# ============================================================
# FLASK HEALTH ENDPOINTS
# ============================================================

@app.route("/")
def home():

    return jsonify({
        "name": "MATU",
        "status": get_status(),
        "mode": "READ_ONLY"
    })


@app.route("/ping")
def ping():

    return jsonify({
        "status": "OK",
        "bot": "MATU"
    })


@app.route("/status")
def status_endpoint():

    return jsonify(get_status())


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    worker = threading.Thread(
        target=scanner_worker,
        name="MATU-BACKGROUND",
        daemon=True
    )

    worker.start()

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "10000")),
        threaded=True,
        use_reloader=False
    )
