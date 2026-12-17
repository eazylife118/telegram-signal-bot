import os
import time
import hmac
import base64
import hashlib
import logging
import threading
import copy
import json
import requests

from decimal import Decimal, InvalidOperation
from urllib.parse import urlencode, quote
from datetime import datetime, timezone
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET P2P MARKET MONITOR
# READ ONLY - NEVER PLACES OR RELEASES ORDERS
# ============================================================

APP_NAME = "MATU P2P MONITOR"

BASE_URL = "https://api.bitget.com"
AD_LIST_ENDPOINT = "/api/v3/p2p/ad-list"

PORT = int(os.getenv("PORT", "10000"))

SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL", "5")))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "15"))

TOKEN = os.getenv("TOKEN", "USDT").upper()
FIAT = os.getenv("FIAT", "NGN").upper()

PAGE_NUMBER = int(os.getenv("PAGE_NUMBER", "1"))
PAGE_LIMIT = min(20, max(1, int(os.getenv("PAGE_LIMIT", "10"))))

# Merchant quality filters
MIN_COMPLETED_ORDERS = int(
    os.getenv("MIN_COMPLETED_ORDERS", "500")
)

MIN_COMPLETION_RATE = Decimal(
    os.getenv("MIN_COMPLETION_RATE", "0.95")
)

# Require a recognizable positive verification field.
# Unknown verification status is NOT treated as verified.
REQUIRE_VERIFIED_MERCHANT = (
    os.getenv("REQUIRE_VERIFIED_MERCHANT", "true").lower()
    in ("1", "true", "yes")
)

# Require available USDT and valid advertised order limits.
REQUIRE_AVAILABLE_QUANTITY = True

TRADE_AMOUNT = os.getenv("TRADE_AMOUNT", "0")

HEARTBEAT_SECONDS = int(
    os.getenv("HEARTBEAT_SECONDS", "900")
)

# ============================================================
# CREDENTIALS
# ============================================================

API_KEY = os.getenv("BITGET_API_KEY", "").strip()
API_SECRET = os.getenv("BITGET_API_SECRET", "").strip()
API_PASSPHRASE = os.getenv("BITGET_API_PASSPHRASE", "").strip()

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()

CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID", "")
    or os.getenv("CHAT_ID", "")
).strip()

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger(APP_NAME)

session = requests.Session()

# ============================================================
# FLASK APPLICATION
# IMPORTANT: GUNICORN EXPECTS app:app
# ============================================================

app = Flask(__name__)

# ============================================================
# SHARED STATE
# ============================================================

state_lock = threading.RLock()
scanner_start_lock = threading.Lock()

scanner_thread = None

last_snapshot = None
last_snapshot_signature = None

last_scan_time = None
last_successful_scan = None
last_heartbeat = 0

last_error = None
scanner_status = "starting"

scan_count = 0
last_raw_buy_count = 0
last_raw_sell_count = 0
last_qualified_buy_count = 0
last_qualified_sell_count = 0


# ============================================================
# GENERAL HELPERS
# ============================================================

def now_utc():
    return datetime.now(timezone.utc).isoformat()


def decimal_value(value, default="0"):

    if value is None or value == "":
        return Decimal(default)

    try:
        return Decimal(str(value).replace(",", "").strip())

    except (InvalidOperation, TypeError, ValueError):
        return Decimal(default)


def safe_int(value, default=0):

    try:
        return int(decimal_value(value))

    except Exception:
        return default


def format_money(value):
    return f"{decimal_value(value):,.2f}"


def clean_text(value):

    if value is None:
        return ""

    text = str(value)

    return (
        text.replace("<", "")
        .replace(">", "")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def truthy(value):

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float, Decimal)):
        return value > 0

    if value is None:
        return False

    return str(value).strip().lower() in {
        "true",
        "yes",
        "1",
        "verified",
        "certified",
        "gold",
        "merchant",
        "online"
    }


def first_value(data, keys, default=None):

    if not isinstance(data, dict):
        return default

    for key in keys:

        value = data.get(key)

        if value is not None and value != "":
            return value

    return default


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_config():

    missing = []

    required = {
        "BITGET_API_KEY": API_KEY,
        "BITGET_API_SECRET": API_SECRET,
        "BITGET_API_PASSPHRASE": API_PASSPHRASE,
        "BOT_TOKEN": BOT_TOKEN,
        "TELEGRAM_CHAT_ID or CHAT_ID": CHAT_ID,
    }

    for name, value in required.items():

        if not value:
            missing.append(name)

    if missing:

        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
        )

    if MIN_COMPLETION_RATE < 0 or MIN_COMPLETION_RATE > 1:
        raise RuntimeError(
            "MIN_COMPLETION_RATE must be between 0 and 1"
        )

    if PAGE_LIMIT < 1 or PAGE_LIMIT > 20:
        raise RuntimeError(
            "PAGE_LIMIT must be between 1 and 20"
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

    return base64.b64encode(digest).decode("utf-8")


def bitget_get(endpoint, params):

    timestamp = str(int(time.time() * 1000))

    query_string = urlencode(
        sorted(params.items()),
        quote_via=quote,
        safe=""
    )

    request_path = endpoint

    if query_string:
        request_path += "?" + query_string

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

    try:
        result = response.json()

    except ValueError:
        raise RuntimeError(
            "Bitget returned a response that was not valid JSON"
        )

    if not isinstance(result, dict):
        raise RuntimeError(
            "Unexpected Bitget response format"
        )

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

    try:
        result = response.json()

    except ValueError:
        raise RuntimeError(
            "Telegram returned invalid JSON"
        )

    if not result.get("ok"):
        raise RuntimeError(
            "Telegram error: " + str(result)
        )


def telegram_send_long(message):

    # Telegram message limit is 4096 characters.
    # Keep each message comfortably below that limit.

    max_length = 3800

    if len(message) <= max_length:
        telegram_send(message)
        return

    chunks = []
    remaining = message

    while len(remaining) > max_length:

        split_at = remaining.rfind(
            "\n",
            0,
            max_length
        )

        if split_at < 500:
            split_at = max_length

        chunks.append(remaining[:split_at])

        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)

    total = len(chunks)

    for index, chunk in enumerate(chunks, start=1):

        telegram_send(
            f"MATU REPORT PART {index}/{total}\n\n"
            + chunk
        )


# ============================================================
# RESPONSE EXTRACTION
# ============================================================

def extract_ad_list(result):

    data = result.get("data")

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        possible_keys = (
            "list",
            "records",
            "ads",
            "adList",
            "ad_list",
            "rows",
            "items"
        )

        for key in possible_keys:

            value = data.get(key)

            if isinstance(value, list):
                return value

    raise RuntimeError(
        "Unrecognized Bitget ad-list response structure. "
        "The response's data structure must be checked against "
        "the current UTA P2P API documentation."
    )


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

    ads = extract_ad_list(result)

    if not all(isinstance(ad, dict) for ad in ads):
        raise RuntimeError(
            "Bitget advertisement list contains unexpected records"
        )

    return ads


# ============================================================
# MERCHANT FIELD EXTRACTION
# ============================================================

def merchant_order_count(ad):

    return safe_int(
        first_value(
            ad,
            [
                "completedOrderNum",
                "completedOrders",
                "completedOrderCount",
                "totalTrades",
                "orderCount"
            ],
            0
        )
    )


def merchant_completion_rate(ad):

    value = first_value(
        ad,
        [
            "completedRate",
            "completionRate",
            "completeRate",
            "totalCompletionRate",
            "completionRate30d",
            "completeRate30d"
        ],
        0
    )

    rate = decimal_value(value)

    if rate > 1:
        rate /= Decimal("100")

    return rate


def merchant_verification_status(ad):

    # Check common direct and nested merchant fields.
    keys = [
        "isVerified",
        "verified",
        "merchantVerified",
        "isMerchant",
        "isCertified",
        "certified",
        "merchantLevel",
        "merchantType",
        "verificationStatus"
    ]

    for key in keys:

        if key in ad:

            value = ad.get(key)

            if isinstance(value, (dict, list)):
                continue

            return truthy(value)

    nested_keys = [
        "merchant",
        "merchantInfo",
        "userInfo",
        "advertiser",
        "publisher"
    ]

    for nested_key in nested_keys:

        nested = ad.get(nested_key)

        if isinstance(nested, dict):

            for key in keys:

                if key in nested:

                    value = nested.get(key)

                    if isinstance(value, (dict, list)):
                        continue

                    return truthy(value)

    # Unknown is deliberately not treated as verified.
    return None


def merchant_name(ad):

    value = first_value(
        ad,
        [
            "merchantName",
            "nickName",
            "nickname",
            "userName",
            "username",
            "advertiserName"
        ],
        None
    )

    if value:
        return clean_text(value)

    for key in (
        "merchant",
        "merchantInfo",
        "userInfo",
        "advertiser",
        "publisher"
    ):

        nested = ad.get(key)

        if isinstance(nested, dict):

            value = first_value(
                nested,
                [
                    "merchantName",
                    "nickName",
                    "nickname",
                    "userName",
                    "username",
                    "name"
                ],
                None
            )

            if value:
                return clean_text(value)

    return "Unknown merchant"


# ============================================================
# ADVERTISEMENT FILTERS
# ============================================================

def qualify_merchants(ads):

    qualified = []

    for original_ad in ads:

        ad = copy.deepcopy(original_ad)

        orders = merchant_order_count(ad)
        rate = merchant_completion_rate(ad)
        verified = merchant_verification_status(ad)

        if orders < MIN_COMPLETED_ORDERS:
            continue

        if rate < MIN_COMPLETION_RATE:
            continue

        if REQUIRE_VERIFIED_MERCHANT and verified is not True:
            continue

        quantity = decimal_value(
            first_value(
                ad,
                [
                    "quantity",
                    "availableQuantity",
                    "availableAmount",
                    "available",
                    "remainAmount",
                    "surplus"
                ],
                0
            )
        )

        minimum = decimal_value(
            first_value(
                ad,
                [
                    "minAmount",
                    "minTradeAmount",
                    "minLimit",
                    "minOrderAmount"
                ],
                0
            )
        )

        maximum = decimal_value(
            first_value(
                ad,
                [
                    "maxAmount",
                    "maxTradeAmount",
                    "maxLimit",
                    "maxOrderAmount"
                ],
                0
            )
        )

        if REQUIRE_AVAILABLE_QUANTITY and quantity <= 0:
            continue

        # Do not show records with unusable or missing limits.
        if minimum <= 0 or maximum <= 0:
            continue

        if maximum < minimum:
            continue

        ad["_orders"] = orders
        ad["_rate"] = rate
        ad["_verified"] = verified
        ad["_quantity"] = quantity
        ad["_minimum"] = minimum
        ad["_maximum"] = maximum

        qualified.append(ad)

    return qualified


# ============================================================
# PAYMENT METHODS
# ============================================================

def get_payment_methods(ad):

    methods = first_value(
        ad,
        [
            "payMethods",
            "paymentMethods",
            "paymentMethodList",
            "payMethodList"
        ],
        []
    )

    if not isinstance(methods, list):
        return []

    names = []

    for method in methods:

        if isinstance(method, str):
            names.append(clean_text(method))
            continue

        if not isinstance(method, dict):
            continue

        name = first_value(
            method,
            [
                "payMethodName",
                "paymentMethod",
                "paymentName",
                "name",
                "methodName"
            ],
            None
        )

        if name:
            names.append(clean_text(name))

    return names


# ============================================================
# FORMAT ADVERTISEMENT
# ============================================================

def format_ad(ad, side):

    name = merchant_name(ad)

    price = decimal_value(
        first_value(ad, ["price"], 0)
    )

    quantity = ad["_quantity"]
    minimum = ad["_minimum"]
    maximum = ad["_maximum"]

    rate = ad["_rate"] * Decimal("100")

    methods = get_payment_methods(ad)

    payment_text = (
        ", ".join(methods)
        if methods
        else "Not supplied"
    )

    verification_text = (
        "Verified field confirmed"
        if ad["_verified"] is True
        else "Verification not confirmed"
    )

    advertisement_id = clean_text(
        first_value(
            ad,
            ["advId", "advertisementId", "adId", "id"],
            "Not supplied"
        )
    )

    return (
        f"\n{side.upper()} ADVERTISEMENT\n"
        f"Merchant: {name}\n"
        f"Price: NGN {price:,.2f} / USDT\n"
        f"Completed orders: {ad['_orders']:,}\n"
        f"Completion rate: {rate:.2f}%\n"
        f"Verification: {verification_text}\n"
        f"Available USDT: {quantity:,.4f}\n"
        f"Minimum: NGN {minimum:,.2f}\n"
        f"Maximum: NGN {maximum:,.2f}\n"
        f"Payment: {payment_text}\n"
        f"Advertisement ID: {advertisement_id}\n"
    )


# ============================================================
# SNAPSHOT
# ============================================================

def make_snapshot():

    buy_ads = fetch_ads("buy")
    sell_ads = fetch_ads("sell")

    qualified_buy = qualify_merchants(buy_ads)
    qualified_sell = qualify_merchants(sell_ads)

    # Sort by price.
    # Buy ads: highest first.
    # Sell ads: lowest first.

    qualified_buy.sort(
        key=lambda ad: decimal_value(ad.get("price", 0)),
        reverse=True
    )

    qualified_sell.sort(
        key=lambda ad: decimal_value(ad.get("price", 0))
    )

    return {
        "buy": qualified_buy,
        "sell": qualified_sell,
        "raw_buy": len(buy_ads),
        "raw_sell": len(sell_ads),
        "scan_time": now_utc()
    }


# ============================================================
# SNAPSHOT SIGNATURE
# ============================================================

def snapshot_signature(snapshot):

    def encode(ads):

        result = []

        for ad in ads:

            result.append((
                str(first_value(ad, ["advId", "adId", "id"], "")),
                str(ad.get("price", "")),
                str(ad.get("_quantity", "")),
                str(ad.get("_minimum", "")),
                str(ad.get("_maximum", "")),
                str(ad.get("_orders", "")),
                str(ad.get("_rate", "")),
                str(ad.get("_verified", ""))
            ))

        return tuple(result)

    return (
        encode(snapshot["buy"]),
        encode(snapshot["sell"]),
        snapshot["raw_buy"],
        snapshot["raw_sell"]
    )


# ============================================================
# TELEGRAM REPORT
# ============================================================

def build_report(snapshot):

    buy_ads = snapshot["buy"]
    sell_ads = snapshot["sell"]

    lines = [
        "MATU BITGET P2P MONITOR",
        "========================",
        f"Market: {TOKEN}/{FIAT}",
        "Status: LIVE API RESPONSE",
        f"Scan time: {snapshot['scan_time']}",
        f"Scan interval: {SCAN_INTERVAL} seconds",
        "",
        "MERCHANT FILTERS",
        f"Minimum completed orders: {MIN_COMPLETED_ORDERS}",
        f"Minimum completion rate: "
        f"{MIN_COMPLETION_RATE * 100}%",
        f"Require verified merchant: "
        f"{REQUIRE_VERIFIED_MERCHANT}",
        "",
        "MARKET COUNTS",
        f"Raw buy ads: {snapshot['raw_buy']}",
        f"Raw sell ads: {snapshot['raw_sell']}",
        f"Qualified buy ads: {len(buy_ads)}",
        f"Qualified sell ads: {len(sell_ads)}",
        "",
        "TOP BUY ADVERTISEMENTS"
    ]

    if buy_ads:

        for ad in buy_ads[:5]:
            lines.append(format_ad(ad, "BUY"))

    else:
        lines.append(
            "No buy advertisements passed all filters."
        )

    lines.extend([
        "",
        "TOP SELL ADVERTISEMENTS"
    ])

    if sell_ads:

        for ad in sell_ads[:5]:
            lines.append(format_ad(ad, "SELL"))

    else:
        lines.append(
            "No sell advertisements passed all filters."
        )

    lines.extend([
        "",
        "IMPORTANT",
        "These are advertised prices, not guaranteed",
        "executable prices or confirmed profit.",
        "Merchant verification is only accepted when",
        "the API response provides a recognized positive field.",
        "No trades have been executed.",
        "MATU IS READ ONLY."
    ])

    return "\n".join(lines)


# ============================================================
# SAFE JSON CONVERSION
# ============================================================

def public_ad(ad, side):

    return {
        "side": side,
        "merchant": merchant_name(ad),
        "price": str(
            decimal_value(ad.get("price", 0))
        ),
        "completed_orders": ad.get("_orders", 0),
        "completion_rate_percent": str(
            ad.get("_rate", Decimal("0")) * 100
        ),
        "verified": ad.get("_verified"),
        "available_quantity": str(
            ad.get("_quantity", Decimal("0"))
        ),
        "minimum_order": str(
            ad.get("_minimum", Decimal("0"))
        ),
        "maximum_order": str(
            ad.get("_maximum", Decimal("0"))
        ),
        "payment_methods": get_payment_methods(ad),
        "advertisement_id": clean_text(
            first_value(
                ad,
                ["advId", "advertisementId", "adId", "id"],
                ""
            )
        )
    }


def public_snapshot(snapshot):

    if not snapshot:
        return None

    return {
        "market": f"{TOKEN}/{FIAT}",
        "scan_time": snapshot.get("scan_time"),
        "raw_buy": snapshot.get("raw_buy", 0),
        "raw_sell": snapshot.get("raw_sell", 0),
        "qualified_buy": [
            public_ad(ad, "buy")
            for ad in snapshot.get("buy", [])
        ],
        "qualified_sell": [
            public_ad(ad, "sell")
            for ad in snapshot.get("sell", [])
        ]
    }


# ============================================================
# SHARED STATE UPDATE
# ============================================================

def update_scan_state(snapshot):

    global last_snapshot
    global last_scan_time
    global last_successful_scan
    global scan_count
    global last_raw_buy_count
    global last_raw_sell_count
    global last_qualified_buy_count
    global last_qualified_sell_count
    global last_error
    global scanner_status

    with state_lock:

        last_snapshot = copy.deepcopy(snapshot)

        last_scan_time = now_utc()
        last_successful_scan = last_scan_time

        scan_count += 1

        last_raw_buy_count = snapshot["raw_buy"]
        last_raw_sell_count = snapshot["raw_sell"]

        last_qualified_buy_count = len(snapshot["buy"])
        last_qualified_sell_count = len(snapshot["sell"])

        last_error = None
        scanner_status = "running"


# ============================================================
# ERROR REPORTING
# ============================================================

def report_error(message):

    global last_error
    global scanner_status

    with state_lock:

        is_new_error = message != last_error

        last_error = message
        scanner_status = "error"

    log.error(message)

    if is_new_error:

        try:

            telegram_send_long(
                "MATU P2P MONITOR ERROR\n\n"
                + message
            )

        except Exception:

            log.exception(
                "Telegram error notification failed"
            )


# ============================================================
# MAIN MONITOR LOOP
# ============================================================

def run_monitor():

    global last_snapshot_signature
    global last_heartbeat
    global scanner_status

    validate_config()

    telegram_send(
        "MATU P2P MONITOR STARTED\n\n"
        f"Exchange: Bitget\n"
        f"Market: {TOKEN}/{FIAT}\n"
        "Mode: READ ONLY\n"
        f"Scan interval: {SCAN_INTERVAL} seconds\n"
        f"Minimum orders: {MIN_COMPLETED_ORDERS}\n"
        f"Minimum completion: "
        f"{MIN_COMPLETION_RATE * 100}%\n"
        f"Verified merchants required: "
        f"{REQUIRE_VERIFIED_MERCHANT}\n\n"
        "Waiting for first API scan..."
    )

    log.info("MATU P2P monitor started")

    while True:

        cycle_start = time.monotonic()

        try:

            snapshot = make_snapshot()

            signature = snapshot_signature(snapshot)

            with state_lock:
                previous_signature = last_snapshot_signature
                previous_heartbeat = last_heartbeat

            changed = signature != previous_signature

            now = time.time()

            heartbeat_due = (
                now - previous_heartbeat
                >= HEARTBEAT_SECONDS
            )

            # Save every successful scan, even if
            # the market has not changed.

            update_scan_state(snapshot)

            if changed or heartbeat_due:

                report = build_report(snapshot)

                telegram_send_long(report)

                with state_lock:

                    last_snapshot_signature = signature
                    last_heartbeat = now

                log.info(
                    "Market scan successful: "
                    "%s raw buy ads, %s raw sell ads, "
                    "%s qualified buy ads, %s qualified sell ads",
                    snapshot["raw_buy"],
                    snapshot["raw_sell"],
                    len(snapshot["buy"]),
                    len(snapshot["sell"])
                )

        except requests.exceptions.HTTPError as exc:

            report_error(
                f"Bitget HTTP error: {exc}"
            )

        except requests.exceptions.RequestException as exc:

            report_error(
                f"Network error: {type(exc).__name__}: {exc}"
            )

        except Exception as exc:

            report_error(
                f"{type(exc).__name__}: {exc}"
            )

        elapsed = time.monotonic() - cycle_start

        sleep_time = max(
            0.5,
            SCAN_INTERVAL - elapsed
        )

        time.sleep(sleep_time)


# ============================================================
# BACKGROUND SCANNER
# ============================================================

def scanner_worker():

    global scanner_status

    try:

        run_monitor()

    except Exception as exc:

        report_error(
            "Scanner startup failed: "
            + type(exc).__name__
            + ": "
            + str(exc)
        )


def start_scanner():

    global scanner_thread
    global scanner_status

    with scanner_start_lock:

        if (
            scanner_thread is not None
            and scanner_thread.is_alive()
        ):
            return

        with state_lock:
            scanner_status = "starting"

        scanner_thread = threading.Thread(
            target=scanner_worker,
            name="MATU-P2P-Scanner",
            daemon=True
        )

        scanner_thread.start()

        log.info("Background scanner thread started")


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "app": APP_NAME,
        "status": "running",
        "mode": "READ ONLY",
        "market": f"{TOKEN}/{FIAT}",
        "scan_interval_seconds": SCAN_INTERVAL,
        "scanner_status": scanner_status,
        "message": "MATU P2P monitor web service is online."
    }), 200


@app.route("/ping", methods=["GET"])
def ping():

    return jsonify({
        "status": "alive",
        "time": now_utc()
    }), 200


@app.route("/status", methods=["GET"])
def status():

    with state_lock:

        thread_alive = (
            scanner_thread is not None
            and scanner_thread.is_alive()
        )

        return jsonify({
            "app": APP_NAME,
            "web_status": "running",
            "scanner_status": scanner_status,
            "scanner_thread_alive": thread_alive,
            "mode": "READ ONLY",
            "market": f"{TOKEN}/{FIAT}",
            "scan_interval_seconds": SCAN_INTERVAL,
            "scan_count": scan_count,
            "last_scan": last_scan_time,
            "last_successful_scan": last_successful_scan,
            "last_error": last_error,
            "raw_buy_ads": last_raw_buy_count,
            "raw_sell_ads": last_raw_sell_count,
            "qualified_buy_ads": last_qualified_buy_count,
            "qualified_sell_ads": last_qualified_sell_count
        }), 200


@app.route("/markets", methods=["GET"])
def markets():

    with state_lock:
        snapshot = copy.deepcopy(last_snapshot)

    if snapshot is None:

        return jsonify({
            "status": "waiting",
            "message": "No successful market scan yet.",
            "scanner_status": scanner_status,
            "last_error": last_error
        }), 503

    return jsonify({
        "status": "success",
        "data": public_snapshot(snapshot)
    }), 200


@app.route("/health", methods=["GET"])
def health():

    with state_lock:

        thread_alive = (
            scanner_thread is not None
            and scanner_thread.is_alive()
        )

        ready = (
            thread_alive
            and last_successful_scan is not None
        )

    return jsonify({
        "web": "alive",
        "scanner_thread_alive": thread_alive,
        "first_successful_scan_completed": (
            last_successful_scan is not None
        ),
        "ready": ready,
        "time": now_utc()
    }), 200


# ============================================================
# START BACKGROUND SCANNER
# Gunicorn imports this module as app:app.
# One Gunicorn worker is required for this in-process scanner.
# ============================================================

start_scanner()


# ============================================================
# LOCAL DEVELOPMENT START
# Render/Docker uses Gunicorn instead.
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False
    )
