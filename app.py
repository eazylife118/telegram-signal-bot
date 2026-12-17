
import os
import time
import json
import hmac
import base64
import hashlib
import logging
import requests

from decimal import Decimal, InvalidOperation
from urllib.parse import urlencode, quote

# ============================================================
# MATU - BITGET P2P MARKET MONITOR
# READ ONLY - NEVER PLACES OR RELEASES ORDERS
# ============================================================

APP_NAME = "MATU P2P MONITOR"

BASE_URL = "https://api.bitget.com"
AD_LIST_ENDPOINT = "/api/v3/p2p/ad-list"

SCAN_INTERVAL = 5
REQUEST_TIMEOUT = 15

TOKEN = "USDT"
FIAT = "NGN"

PAGE_NUMBER = 1
PAGE_LIMIT = 10

# Merchant quality filters
MIN_COMPLETED_ORDERS = 500
MIN_COMPLETION_RATE = Decimal("0.95")

# Amount used to filter advertisements.
# Set to 0 to retrieve ads without amount filtering.
TRADE_AMOUNT = os.getenv("TRADE_AMOUNT", "0")

# Telegram heartbeat
HEARTBEAT_SECONDS = 900

# Credentials
API_KEY = os.getenv("BITGET_API_KEY", "").strip()
API_SECRET = os.getenv("BITGET_API_SECRET", "").strip()
API_PASSPHRASE = os.getenv("BITGET_API_PASSPHRASE", "").strip()

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger(APP_NAME)

session = requests.Session()

last_snapshot = None
last_heartbeat = 0
last_error = None


# ============================================================
# VALIDATION
# ============================================================

def validate_config():

    missing = []

    for name, value in {
        "BITGET_API_KEY": API_KEY,
        "BITGET_API_SECRET": API_SECRET,
        "BITGET_API_PASSPHRASE": API_PASSPHRASE,
        "BOT_TOKEN": BOT_TOKEN,
        "TELEGRAM_CHAT_ID": CHAT_ID,
    }.items():

        if not value:
            missing.append(name)

    if missing:
        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
        )


# ============================================================
# BITGET AUTHENTICATION
# ============================================================

def generate_signature(timestamp, method, request_path):

    message = (
        str(timestamp)
        + method.upper()
        + request_path
    )

    digest = hmac.new(
        API_SECRET.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256
    ).digest()

    return base64.b64encode(digest).decode()


def bitget_get(endpoint, params):

    timestamp = str(int(time.time() * 1000))

    # Sort parameters consistently for URL and signature.
    query_string = urlencode(
        sorted(params.items()),
        quote_via=quote,
        safe=""
    )

    request_path = endpoint + "?" + query_string

    signature = generate_signature(
        timestamp,
        "GET",
        request_path
    )

    headers = {
        "ACCESS-KEY": API_KEY,
        "ACCESS-SIGN": signature,
        "ACCESS-TIMESTAMP": timestamp,
        "ACCESS-PASSPHRASE": API_PASSPHRASE,
        "Content-Type": "application/json",
        "locale": "en-US",
    }

    response = session.get(
        BASE_URL + request_path,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    if str(result.get("code")) != "00000":
        raise RuntimeError(
            "Bitget API error: "
            + str(result.get("code"))
            + " - "
            + str(result.get("msg"))
        )

    return result


# ============================================================
# TELEGRAM
# ============================================================

def telegram_send(message):

    url = (
        "https://api.telegram.org/bot"
        + BOT_TOKEN
        + "/sendMessage"
    )

    response = session.post(
        url,
        json={
            "chat_id": CHAT_ID,
            "text": message,
            "disable_web_page_preview": True
        },
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError(
            "Telegram error: " + str(result)
        )


# ============================================================
# DATA CONVERSION
# ============================================================

def decimal_value(value):

    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return Decimal("0")


def completion_rate(value):

    rate = decimal_value(value)

    # Some APIs display completion rate as 0.99,
    # others may display it as 99.
    if rate > 1:
        rate = rate / Decimal("100")

    return rate


def format_money(value):

    return f"{decimal_value(value):,.2f}"


def clean_text(value):

    return str(value or "").replace("<", "").replace(">", "")


# ============================================================
# FETCH BITGET P2P ADVERTISEMENTS
# ============================================================

def fetch_ads(side):

    params = {
        "token": TOKEN,
        "fiat": FIAT,
        "side": side,
        "pageNum": str(PAGE_NUMBER),
        "limit": str(PAGE_LIMIT),
    }

    if decimal_value(TRADE_AMOUNT) > 0:
        params["amount"] = TRADE_AMOUNT

    result = bitget_get(
        AD_LIST_ENDPOINT,
        params
    )

    data = result.get("data", [])

    if not isinstance(data, list):
        raise RuntimeError(
            "Unexpected Bitget advertisement response"
        )

    return data


# ============================================================
# MERCHANT FILTER
# ============================================================

def qualify_merchants(ads):

    qualified = []

    for ad in ads:

        orders = int(
            decimal_value(
                ad.get("completedOrderNum", 0)
            )
        )

        rate = completion_rate(
            ad.get("completedRate", 0)
        )

        if orders < MIN_COMPLETED_ORDERS:
            continue

        if rate < MIN_COMPLETION_RATE:
            continue

        ad["_orders"] = orders
        ad["_rate"] = rate

        qualified.append(ad)

    return qualified


# ============================================================
# FORMAT ADVERTISEMENT
# ============================================================

def format_ad(ad):

    name = clean_text(
        ad.get("merchantName", "Unknown merchant")
    )

    price = format_money(ad.get("price", 0))

    minimum = format_money(
        ad.get("minAmount", 0)
    )

    maximum = format_money(
        ad.get("maxAmount", 0)
    )

    quantity = decimal_value(
        ad.get("quantity", 0)
    )

    rate = ad["_rate"] * Decimal("100")

    methods = ad.get("payMethods", [])

    payment_names = []

    if isinstance(methods, list):

        for method in methods:

            if isinstance(method, dict):

                payment_names.append(
                    clean_text(
                        method.get("payMethodName", "Unknown")
                    )
                )

    payment_text = (
        ", ".join(payment_names)
        if payment_names
        else "Not supplied"
    )

    side = str(ad.get("side", "")).upper()

    return (
        f"\n{'BUY' if side == 'BUY' else 'SELL'} ADVERTISEMENT\n"
        f"Merchant: {name}\n"
        f"Price: NGN {price} / USDT\n"
        f"Completed orders: {ad['_orders']:,}\n"
        f"Completion rate: {rate:.2f}%\n"
        f"Available USDT: {quantity:,.4f}\n"
        f"Minimum: NGN {minimum}\n"
        f"Maximum: NGN {maximum}\n"
        f"Payment: {payment_text}\n"
        f"Advertisement ID: {clean_text(ad.get('advId'))}\n"
    )


# ============================================================
# SNAPSHOT
# ============================================================

def make_snapshot():

    buy_ads = fetch_ads("buy")
    sell_ads = fetch_ads("sell")

    qualified_buy = qualify_merchants(buy_ads)
    qualified_sell = qualify_merchants(sell_ads)

    # Best prices are displayed separately.
    # These are merchant ad sides, not an automatic
    # confirmation of a profitable round trip.

    qualified_buy.sort(
        key=lambda x: decimal_value(x.get("price", 0)),
        reverse=True
    )

    qualified_sell.sort(
        key=lambda x: decimal_value(x.get("price", 0))
    )

    return {
        "buy": qualified_buy,
        "sell": qualified_sell,
        "raw_buy": len(buy_ads),
        "raw_sell": len(sell_ads),
    }


# ============================================================
# TELEGRAM REPORT
# ============================================================

def build_report(snapshot, changed=True):

    buy_ads = snapshot["buy"]
    sell_ads = snapshot["sell"]

    lines = [
        "MATU BITGET P2P MONITOR",
        "========================",
        "Market: USDT / NGN",
        "Status: LIVE API DATA",
        f"Scan interval: {SCAN_INTERVAL} seconds",
        "",
        "MERCHANT FILTERS",
        f"Minimum orders: {MIN_COMPLETED_ORDERS}",
        f"Minimum completion: "
        f"{MIN_COMPLETION_RATE * 100}%",
        "",
        "MARKET COUNTS",
        f"Raw buy ads: {snapshot['raw_buy']}",
        f"Raw sell ads: {snapshot['raw_sell']}",
        f"Qualified buy ads: {len(buy_ads)}",
        f"Qualified sell ads: {len(sell_ads)}",
        "",
    ]

    lines.append("TOP BUY ADVERTISEMENTS")

    if buy_ads:

        for ad in buy_ads[:5]:
            lines.append(format_ad(ad))

    else:
        lines.append("No advertisements passed the filters.")

    lines.extend([
        "",
        "TOP SELL ADVERTISEMENTS"
    ])

    if sell_ads:

        for ad in sell_ads[:5]:
            lines.append(format_ad(ad))

    else:
        lines.append("No advertisements passed the filters.")

    lines.extend([
        "",
        "NOTE:",
        "These are advertised prices, not guaranteed",
        "executable prices or confirmed profit.",
        "Merchant verification must be checked separately.",
        "No trades have been executed.",
    ])

    return "\n".join(lines)


# ============================================================
# CHANGE DETECTION
# ============================================================

def snapshot_signature(snapshot):

    def encode(ads):

        return [
            (
                str(ad.get("advId")),
                str(ad.get("price")),
                str(ad.get("quantity")),
                str(ad.get("minAmount")),
                str(ad.get("maxAmount")),
                str(ad.get("completedOrderNum")),
                str(ad.get("completedRate"))
            )
            for ad in ads
        ]

    return (
        tuple(encode(snapshot["buy"])),
        tuple(encode(snapshot["sell"])),
        snapshot["raw_buy"],
        snapshot["raw_sell"]
    )


# ============================================================
# MAIN LOOP
# ============================================================

def run_monitor():

    global last_snapshot
    global last_heartbeat
    global last_error

    validate_config()

    telegram_send(
        "MATU P2P MONITOR STARTED\n\n"
        "Exchange: Bitget\n"
        "Market: USDT/NGN\n"
        "Mode: READ ONLY\n"
        "Interval: 5 seconds\n\n"
        "Waiting for first API scan..."
    )

    log.info("MATU P2P monitor started")

    while True:

        cycle_start = time.monotonic()

        try:

            snapshot = make_snapshot()

            signature = snapshot_signature(snapshot)

            changed = (
                signature != last_snapshot
            )

            now = time.time()

            heartbeat_due = (
                now - last_heartbeat
                >= HEARTBEAT_SECONDS
            )

            if changed or heartbeat_due:

                report = build_report(snapshot)

                telegram_send(report)

                last_snapshot = signature
                last_heartbeat = now

                log.info(
                    "Market updated: %s buy ads, %s sell ads",
                    snapshot["raw_buy"],
                    snapshot["raw_sell"]
                )

            last_error = None

        except requests.exceptions.HTTPError as exc:

            message = (
                f"Bitget HTTP error: {exc}"
            )

            log.exception(message)

            if message != last_error:

                try:
                    telegram_send(
                        "MATU P2P API ERROR\n\n"
                        + message
                    )
                except Exception:
                    log.exception("Telegram error alert failed")

            last_error = message

        except Exception as exc:

            message = (
                type(exc).__name__ + ": " + str(exc)
            )

            log.exception("Scan failed")

            if message != last_error:

                try:
                    telegram_send(
                        "MATU P2P SCAN FAILED\n\n"
                        + message
                    )
                except Exception:
                    log.exception("Telegram error alert failed")

            last_error = message

        elapsed = time.monotonic() - cycle_start

        time.sleep(
            max(1, SCAN_INTERVAL - elapsed)
        )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    try:
        run_monitor()

    except KeyboardInterrupt:

        log.info("MATU P2P monitor stopped")

    except Exception:

        log.exception("Fatal startup error")
        raise
