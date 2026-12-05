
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
# MATU - BITGET BTC/USDT LIVE PRICE & ACTUAL FEE SCANNER
# READ-ONLY: NEVER PLACES ORDERS OR MOVES FUNDS
# ============================================================

app = Flask(__name__)

# ---------------- CONFIGURATION ----------------

SYMBOL = "BTC/USDT"

TRADE_SIZE_USDT = float(os.getenv("TRADE_SIZE_USDT", "20"))
SCAN_INTERVAL_SECONDS = max(
    5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5"))
)

FEE_REFRESH_SECONDS = max(
    60, int(os.getenv("FEE_REFRESH_SECONDS", "900"))
)

ORDER_BOOK_LIMIT = 20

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

MIN_NET_PROFIT_USDT = float(
    os.getenv("MIN_NET_PROFIT_USDT", "0.01")
)

# ---------------- LOGGING ----------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("MATU")

# ---------------- SHARED STATUS ----------------

status_lock = threading.Lock()

status = {
    "bot": "STARTING",
    "exchange": "BITGET",
    "symbol": SYMBOL,
    "bid": None,
    "ask": None,
    "spread_pct": None,
    "maker_fee": None,
    "taker_fee": None,
    "fee_status": "NOT VERIFIED",
    "simulated_profit": None,
    "last_scan": None,
    "last_error": None,
    "scan_count": 0
}


def update_status(**kwargs):
    with status_lock:
        status.update(kwargs)


def get_status():
    with status_lock:
        return dict(status)


# ---------------- TELEGRAM ----------------

def telegram_send(message):
    if not BOT_TOKEN or not CHAT_ID:
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    try:
        response = requests.post(
            url,
            json={
                "chat_id": CHAT_ID,
                "text": message
            },
            timeout=10
        )

        response.raise_for_status()
        return True

    except Exception as exc:
        log.error("Telegram delivery failed: %s", exc)
        return False


# ---------------- ORDER BOOK CALCULATIONS ----------------

def simulate_buy_with_usdt(asks, target_usdt):
    """
    Simulate buying BTC using a fixed USDT budget.
    Walks through multiple ask levels.
    """

    remaining = target_usdt
    total_btc = 0.0
    total_spent = 0.0

    for price, amount in asks:

        if price <= 0 or amount <= 0:
            continue

        available_usdt = price * amount
        spend = min(remaining, available_usdt)

        btc = spend / price

        total_btc += btc
        total_spent += spend
        remaining -= spend

        if remaining <= 1e-10:
            break

    if remaining > 1e-8 or total_btc <= 0:
        return None

    return {
        "btc": total_btc,
        "spent": total_spent,
        "average_price": total_spent / total_btc
    }


def simulate_sell_btc(bids, btc_amount):
    """
    Simulate selling BTC through multiple bid levels.
    """

    remaining = btc_amount
    total_usdt = 0.0

    for price, amount in bids:

        if price <= 0 or amount <= 0:
            continue

        btc_to_sell = min(remaining, amount)

        total_usdt += btc_to_sell * price
        remaining -= btc_to_sell

        if remaining <= 1e-12:
            break

    if remaining > 1e-8:
        return None

    return total_usdt


def calculate_round_trip(book, taker_fee):
    """
    Calculates a hypothetical buy-then-sell result.
    Uses actual retrieved taker fee only.

    This is NOT a triangular arbitrage calculation.
    No real orders are placed.
    """

    buy = simulate_buy_with_usdt(
        book["asks"],
        TRADE_SIZE_USDT
    )

    if not buy:
        return None

    # Deduct buy trading fee in BTC
    btc_after_fee = buy["btc"] * (1.0 - taker_fee)

    if btc_after_fee <= 0:
        return None

    sell_gross = simulate_sell_btc(
        book["bids"],
        btc_after_fee
    )

    if sell_gross is None:
        return None

    # Deduct sell trading fee in USDT
    final_usdt = sell_gross * (1.0 - taker_fee)

    profit = final_usdt - TRADE_SIZE_USDT

    return {
        "buy_average": buy["average_price"],
        "btc_bought": buy["btc"],
        "btc_after_fee": btc_after_fee,
        "sell_gross": sell_gross,
        "final_usdt": final_usdt,
        "profit": profit,
        "roi_pct": (profit / TRADE_SIZE_USDT) * 100
    }


# ---------------- BITGET SCANNER ----------------

async def run_matu():

    exchange = ccxt.bitget({
        "apiKey": BITGET_API_KEY,
        "secret": BITGET_SECRET,
        "password": BITGET_PASSPHRASE,
        "enableRateLimit": True,
        "options": {
            "defaultType": "spot"
        },
        "timeout": 15000
    })

    actual_maker_fee = None
    actual_taker_fee = None

    last_fee_attempt = 0
    last_fee_notification = None

    try:

        log.info("MATU scanner starting")
        log.info("Loading Bitget spot markets")

        await exchange.load_markets()

        if SYMBOL not in exchange.markets:
            raise RuntimeError(
                f"{SYMBOL} is not available on Bitget spot"
            )

        log.info("BTC/USDT market loaded successfully")

        credentials_available = all([
            BITGET_API_KEY,
            BITGET_SECRET,
            BITGET_PASSPHRASE
        ])

        if not credentials_available:
            log.warning(
                "Bitget API credentials incomplete. "
                "Public price scanning will continue, "
                "but actual fees cannot be verified."
            )

        update_status(
            bot="RUNNING",
            last_error=None
        )

        telegram_send(
            "MATU STARTED\n"
            "Exchange: Bitget\n"
            "Market: BTC/USDT\n"
            "Mode: READ-ONLY\n"
            "Live price scanning enabled."
        )

        while True:

            cycle_start = time.monotonic()

            try:

                # 1. Retrieve live order book
                book = await exchange.fetch_order_book(
                    SYMBOL,
                    limit=ORDER_BOOK_LIMIT
                )

                bids = book.get("bids", [])
                asks = book.get("asks", [])

                if not bids or not asks:
                    raise RuntimeError(
                        "Empty BTC/USDT order book"
                    )

                best_bid = float(bids[0][0])
                best_ask = float(asks[0][0])

                if best_bid <= 0 or best_ask <= 0:
                    raise RuntimeError("Invalid market prices")

                if best_bid > best_ask:
                    raise RuntimeError(
                        "Inconsistent order book detected"
                    )

                spread = best_ask - best_bid
                spread_pct = (spread / best_ask) * 100

                # 2. Refresh actual account fees independently
                now = time.monotonic()

                if (
                    credentials_available
                    and now - last_fee_attempt >= FEE_REFRESH_SECONDS
                ):

                    last_fee_attempt = now

                    try:

                        log.info(
                            "Retrieving actual Bitget BTC/USDT fees"
                        )

                        fee_data = await exchange.fetch_trading_fee(
                            SYMBOL
                        )

                        maker = fee_data.get("maker")
                        taker = fee_data.get("taker")

                        if maker is None or taker is None:
                            raise ValueError(
                                "Bitget did not return both fee rates"
                            )

                        maker = float(maker)
                        taker = float(taker)

                        if not (
                            0 <= maker < 1 and
                            0 <= taker < 1
                        ):
                            raise ValueError(
                                "Invalid fee values returned"
                            )

                        actual_maker_fee = maker
                        actual_taker_fee = taker

                        log.info(
                            "ACTUAL FEES VERIFIED | "
                            "Maker: %.6f%% | Taker: %.6f%%",
                            maker * 100,
                            taker * 100
                        )

                        update_status(
                            maker_fee=maker,
                            taker_fee=taker,
                            fee_status="VERIFIED",
                            last_error=None
                        )

                        if last_fee_notification != "VERIFIED":

                            telegram_send(
                                "MATU FEE VERIFICATION\n"
                                "Exchange: Bitget\n"
                                f"Pair: {SYMBOL}\n"
                                f"Maker: {maker * 100:.6f}%\n"
                                f"Taker: {taker * 100:.6f}%\n"
                                "Source: Authenticated account fee API."
                            )

                            last_fee_notification = "VERIFIED"

                    except Exception as fee_error:

                        actual_maker_fee = None
                        actual_taker_fee = None

                        log.error(
                            "Actual fee retrieval failed: %s",
                            fee_error
                        )

                        update_status(
                            maker_fee=None,
                            taker_fee=None,
                            fee_status="UNVERIFIED",
                            simulated_profit=None,
                            last_error=str(fee_error)
                        )

                        if last_fee_notification != "UNVERIFIED":

                            telegram_send(
                                "MATU FEE WARNING\n"
                                "Actual Bitget fees could not be verified.\n"
                                "Price scanning continues.\n"
                                "Profit calculations disabled."
                            )

                            last_fee_notification = "UNVERIFIED"

                # 3. Calculate only when actual fees are verified
                result = None

                if actual_taker_fee is not None:

                    result = calculate_round_trip(
                        book,
                        actual_taker_fee
                    )

                    if result:

                        log.info(
                            "BTC/USDT | Bid: %.2f | Ask: %.2f | "
                            "Spread: %.5f%% | "
                            "Round-trip result: $%.6f | "
                            "ROI: %.5f%%",
                            best_bid,
                            best_ask,
                            spread_pct,
                            result["profit"],
                            result["roi_pct"]
                        )

                        # Alert only on positive verified results
                        if result["profit"] >= MIN_NET_PROFIT_USDT:

                            telegram_send(
                                "MATU POSITIVE SIMULATION\n"
                                "Bitget BTC/USDT\n"
                                f"Buy average: ${result['buy_average']:.2f}\n"
                                f"Bid: ${best_bid:.2f}\n"
                                f"Ask: ${best_ask:.2f}\n"
                                f"After-fee result: "
                                f"${result['profit']:.4f}\n"
                                f"ROI: {result['roi_pct']:.4f}%\n"
                                "READ-ONLY simulation, not an "
                                "executable arbitrage guarantee."
                            )

                    else:
                        log.warning(
                            "Insufficient order-book depth "
                            "for the selected trade size"
                        )

                else:

                    log.info(
                        "BTC/USDT | Bid: %.2f | Ask: %.2f | "
                        "Spread: %.5f%% | "
                        "Actual fee: UNVERIFIED",
                        best_bid,
                        best_ask,
                        spread_pct
                    )

                # 4. Update dashboard status
                update_status(
                    bot="RUNNING",
                    bid=best_bid,
                    ask=best_ask,
                    spread_pct=spread_pct,
                    simulated_profit=(
                        result["profit"] if result else None
                    ),
                    last_scan=datetime.now(
                        timezone.utc
                    ).isoformat(),
                    scan_count=get_status()["scan_count"] + 1,
                    last_error=None
                )

            except Exception as scan_error:

                log.error(
                    "Market scanning error: %s",
                    scan_error
                )

                update_status(
                    last_error=str(scan_error)
                )

            # Maintain interval without overlapping scan cycles
            elapsed = time.monotonic() - cycle_start

            await asyncio.sleep(
                max(0.1, SCAN_INTERVAL_SECONDS - elapsed)
            )

    finally:

        log.info("Closing Bitget connection")
        await exchange.close()


# ---------------- FLASK HEALTH ENDPOINTS ----------------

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
def health_status():
    return jsonify(get_status())


# ---------------- BACKGROUND WORKER ----------------

def scanner_worker():

    while True:

        try:
            asyncio.run(run_matu())

        except Exception as error:

            log.exception(
                "MATU scanner stopped unexpectedly: %s",
                error
            )

            update_status(
                bot="RECONNECTING",
                last_error=str(error)
            )

            telegram_send(
                "MATU WARNING\n"
                "Scanner encountered a major error.\n"
                "Automatic restart in 10 seconds."
            )

            time.sleep(10)


if __name__ == "__main__":

    worker = threading.Thread(
        target=scanner_worker,
        daemon=True,
        name="MATU-Scanner"
    )

    worker.start()

    log.info("MATU background scanner started")

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "10000")),
        threaded=True,
        use_reloader=False
    )
