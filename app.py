
import os
import time
import hmac
import base64
import hashlib
import logging
import threading
import copy
import requests

from decimal import Decimal, InvalidOperation
from urllib.parse import urlencode, quote
from datetime import datetime, timezone, timedelta
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET CLASSIC P2P MONITOR
# READ ONLY - NO TRADES, RELEASES OR TRANSFERS
# ============================================================

APP_NAME = "MATU CLASSIC P2P MONITOR"

BASE_URL = "https://api.bitget.com"

MERCHANT_ENDPOINT = "/api/v2/p2p/merchantList"
ADVERTISEMENT_ENDPOINT = "/api/v2/p2p/advList"

PORT = int(os.getenv("PORT", "10000"))
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL", "5")))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "15"))

TOKEN = os.getenv("TOKEN", "USDT").upper()
FIAT = os.getenv("FIAT", "NGN").upper()

PAGE_LIMIT = min(20, max(1, int(os.getenv("PAGE_LIMIT", "20"))))

MIN_COMPLETED_ORDERS = int(
    os.getenv("MIN_COMPLETED_ORDERS", "500")
)

MIN_COMPLETION_RATE = Decimal(
    os.getenv("MIN_COMPLETION_RATE", "0.95")
)

REQUIRE_VERIFIED_MERCHANT = (
    os.getenv("REQUIRE_VERIFIED_MERCHANT", "true").lower()
    in ("1", "true", "yes")
)

# Merchant statistics refresh interval.
MERCHANT_CACHE_SECONDS = int(
    os.getenv("MERCHANT_CACHE_SECONDS", "300")
)

HEARTBEAT_SECONDS = int(
    os.getenv("HEARTBEAT_SECONDS", "900")
)

# Classic API requires a startTime for advertisement queries.
# Search the previous 90 days, the documented maximum interval.
AD_LOOKBACK_DAYS = 90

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
# LOGGING / HTTP / FLASK
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger(APP_NAME)

session = requests.Session()
app = Flask(__name__)

# ============================================================
# SHARED STATE
# ============================================================

state_lock = threading.RLock()
scanner_start_lock = threading.Lock()

scanner_thread = None

last_snapshot = None
last_signature = None

last_scan_time = None
last_successful_scan = None
last_heartbeat = 0
last_error = None

scanner_status = "starting"
scan_count = 0

merchant_cache = {}
merchant_cache_time = 0

raw_buy_count = 0
raw_sell_count = 0
qualified_buy_count = 0
qualified_sell_count = 0
unmatched_merchant_count = 0


# ============================================================
# HELPERS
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


def clean_text(value):

    if value is None:
        return ""

    return (
        str(value)
        .replace("<", "")
        .replace(">", "")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def first_value(data, keys, default=None):

    if not isinstance(data, dict):
        return default

    for key in keys:

        value = data.get(key)

        if value is not None and value != "":
            return value

    return default


def normalized_rate(value):

    rate = decimal_value(value)

    if rate > 1:
        rate /= Decimal("100")

    return rate


def normalize_name(value):

    return " ".join(
        clean_text(value).strip().lower().split()
    )


# ============================================================
# CONFIGURATION
# ============================================================

def validate_config():

    missing = []

    required = {
        "BITGET_API_KEY": API_KEY,
        "BITGET_API_SECRET": API_SECRET,
        "BITGET_API_PASSPHRASE": API_PASSPHRASE,
        "BOT_TOKEN": BOT_TOKEN,
        "TELEGRAM_CHAT_ID or CHAT_ID": CHAT_ID
    }

    for name, value in required.items():

        if not value:
            missing.append(name)

    if missing:

        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
        )

    if not Decimal("0") <= MIN_COMPLETION_RATE <= Decimal("1"):

        raise RuntimeError(
            "MIN_COMPLETION_RATE must be between 0 and 1"
        )


# ============================================================
# BITGET CLASSIC SIGNATURE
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


def bitget_get(endpoint, params=None):

    params = params or {}

    query_string = urlencode(
        sorted(params.items()),
        quote_via=quote,
        safe=""
    )

    request_path = endpoint

    if query_string:
        request_path += "?" + query_string

    timestamp = str(int(time.time() * 1000))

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
        "locale": "en-US"
    }

    response = session.get(
        BASE_URL + request_path,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    if not response.ok:

        raise RuntimeError(
            f"Bitget HTTP {response.status_code}: "
            f"{response.text[:2000]}"
        )

    try:
        result = response.json()

    except ValueError:

        raise RuntimeError(
            "Bitget returned invalid JSON: "
            + response.text[:2000]
        )

    if not isinstance(result, dict):

        raise RuntimeError(
            "Unexpected Bitget response: "
            + str(result)[:1500]
        )

    if str(result.get("code")) != "00000":

        raise RuntimeError(
            "Bitget API error "
            + str(result.get("code"))
            + ": "
            + str(result.get("msg"))
            + " | "
            + str(result)[:1500]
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


def telegram_send_long(message):

    limit = 3800

    if len(message) <= limit:
        telegram_send(message)
        return

    chunks = []
    remaining = message

    while len(remaining) > limit:

        split_at = remaining.rfind(
            "\n", 0, limit
        )

        if split_at < 500:
            split_at = limit

        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)

    for index, chunk in enumerate(chunks, start=1):

        telegram_send(
            f"MATU REPORT PART {index}/{len(chunks)}\n\n"
            + chunk
        )


# ============================================================
# CLASSIC MERCHANT LIST
# ============================================================

def fetch_merchant_list():

    params = {
        "online": "yes",
        "limit": "100"
    }

    result = bitget_get(
        MERCHANT_ENDPOINT,
        params
    )

    data = result.get("data")

    if not isinstance(data, dict):

        raise RuntimeError(
            "Unexpected Classic merchant-list response: "
            + str(result)[:1500]
        )

    merchants = data.get("merchantList", [])

    if not isinstance(merchants, list):

        raise RuntimeError(
            "Classic merchantList is not a list"
        )

    return merchants


def refresh_merchant_cache(force=False):

    global merchant_cache
    global merchant_cache_time

    now = time.time()

    with state_lock:
        cache_age = now - merchant_cache_time
        cache_exists = bool(merchant_cache)

    if (
        not force
        and cache_exists
        and cache_age < MERCHANT_CACHE_SECONDS
    ):
        return

    merchants = fetch_merchant_list()

    new_cache = {}

    for merchant in merchants:

        if not isinstance(merchant, dict):
            continue

        name = first_value(
            merchant,
            ["nickName", "merchantName", "username"],
            None
        )

        if not name:
            continue

        key = normalize_name(name)

        new_cache[key] = {
            "name": clean_text(name),
            "online": str(
                merchant.get("isOnline", "")
            ).lower() == "yes",
            "total_trades": safe_int(
                merchant.get("totalTrades", 0)
            ),
            "completion_rate": normalized_rate(
                merchant.get("totalCompletionRate", 0)
            ),
            "completion_rate_30d": normalized_rate(
                merchant.get("completionRate30d", 0)
            ),
            "trades_30d": safe_int(
                merchant.get("trades30d", 0)
            )
        }

    with state_lock:
        merchant_cache = new_cache
        merchant_cache_time = now

    log.info(
        "Classic merchant cache refreshed: %s merchants",
        len(new_cache)
    )


# ============================================================
# CLASSIC ADVERTISEMENT LIST
# ============================================================

def fetch_ads(side):

    end_time = int(time.time() * 1000)

    start_time = int(
        (
            datetime.now(timezone.utc)
            - timedelta(days=AD_LOOKBACK_DAYS)
        ).timestamp() * 1000
    )

    params = {
        "startTime": str(start_time),
        "endTime": str(end_time),
        "status": "online",
        "side": side,
        "coin": TOKEN,
        "fiat": FIAT,
        "limit": str(PAGE_LIMIT),
        "language": "en-US",
        "orderBy": "price",
        "sourceType": "competitior"
    }

    result = bitget_get(
        ADVERTISEMENT_ENDPOINT,
        params
    )

    data = result.get("data")

    if not isinstance(data, dict):

        raise RuntimeError(
            "Unexpected Classic advertisement response: "
            + str(result)[:1500]
        )

    ads = data.get("advList", [])

    if not isinstance(ads, list):

        raise RuntimeError(
            "Classic advList is not a list"
        )

    return ads


# ============================================================
# ADVERTISEMENT MERCHANT IDENTIFICATION
# ============================================================

def get_ad_merchant_name(ad):

    name = first_value(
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

    if name:
        return clean_text(name)

    for key in (
        "merchant",
        "merchantInfo",
        "userInfo",
        "advertiser",
        "publisher"
    ):

        nested = ad.get(key)

        if isinstance(nested, dict):

            name = first_value(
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

            if name:
                return clean_text(name)

    return None


def get_certification(ad):

    certifications = ad.get(
        "merchantCertifiedList"
    )

    if isinstance(certifications, list):
        return len(certifications) > 0

    return None


def enrich_ad(ad, merchant_map):

    name = get_ad_merchant_name(ad)

    merchant = None

    if name:
        merchant = merchant_map.get(
            normalize_name(name)
        )

    certification = get_certification(ad)

    enriched = copy.deepcopy(ad)

    enriched["_merchant_name"] = (
        name or "Merchant identity unavailable"
    )

    enriched["_merchant_matched"] = merchant is not None

    enriched["_verified"] = certification

    if merchant:

        enriched["_orders"] = merchant["total_trades"]

        enriched["_rate"] = merchant["completion_rate"]

        enriched["_rate_30d"] = merchant["completion_rate_30d"]

        enriched["_online"] = merchant["online"]

    else:

        enriched["_orders"] = None
        enriched["_rate"] = None
        enriched["_rate_30d"] = None
        enriched["_online"] = None

    return enriched


# ============================================================
# FILTERS
# ============================================================

def qualify_ads(ads, merchant_map):

    qualified = []

    unmatched = 0

    for original_ad in ads:

        if not isinstance(original_ad, dict):
            continue

        if str(original_ad.get("status", "")).lower() != "online":
            continue

        if str(original_ad.get("hide", "no")).lower() == "yes":
            continue

        ad = enrich_ad(original_ad, merchant_map)

        if not ad["_merchant_matched"]:
            unmatched += 1
            continue

        if ad["_orders"] < MIN_COMPLETED_ORDERS:
            continue

        if ad["_rate"] < MIN_COMPLETION_RATE:
            continue

        if REQUIRE_VERIFIED_MERCHANT and ad["_verified"] is not True:
            continue

        available = decimal_value(
            ad.get("advSize", 0)
        ) - decimal_value(
            ad.get("size", 0)
        )

        minimum = decimal_value(
            ad.get("minTradeAmount", 0)
        )

        maximum = decimal_value(
            ad.get("maxTradeAmount", 0)
        )

        if available <= 0:
            continue

        if minimum <= 0 or maximum <= 0:
            continue

        if maximum < minimum:
            continue

        ad["_available"] = available
        ad["_minimum"] = minimum
        ad["_maximum"] = maximum

        qualified.append(ad)

    return qualified, unmatched


# ============================================================
# PAYMENT METHODS
# ============================================================

def payment_methods(ad):

    methods = ad.get("paymentMethodList", [])

    if not isinstance(methods, list):
        return []

    result = []

    for method in methods:

        if isinstance(method, dict):

            name = method.get("paymentMethod")

            if name:
                result.append(clean_text(name))

    return result


# ============================================================
# FORMAT ADVERTISEMENT
# ============================================================

def format_ad(ad, side):

    price = decimal_value(ad.get("price", 0))

    rate = ad["_rate"] * 100

    methods = payment_methods(ad)

    payment_text = (
        ", ".join(methods)
        if methods
        else "Not supplied"
    )

    verified_text = (
        "Certification present"
        if ad["_verified"] is True
        else "Certification not confirmed"
    )

    return (
        f"\n{side.upper()} ADVERTISEMENT\n"
        f"Merchant: {ad['_merchant_name']}\n"
        f"Price: NGN {price:,.2f} / USDT\n"
        f"Completed orders: {ad['_orders']:,}\n"
        f"Total completion rate: {rate:.2f}%\n"
        f"30-day completion: {ad['_rate_30d'] * 100:.2f}%\n"
        f"Merchant certification: {verified_text}\n"
        f"Available USDT: {ad['_available']:,.4f}\n"
        f"Minimum: NGN {ad['_minimum']:,.2f}\n"
        f"Maximum: NGN {ad['_maximum']:,.2f}\n"
        f"Payment: {payment_text}\n"
        f"Advertisement ID: {clean_text(ad.get('advId'))}\n"
        f"Advertisement number: {clean_text(ad.get('advNo'))}\n"
    )


# ============================================================
# SNAPSHOT
# ============================================================

def make_snapshot():

    refresh_merchant_cache()

    with state_lock:
        merchant_map = copy.deepcopy(merchant_cache)

    buy_ads = fetch_ads("buy")
    sell_ads = fetch_ads("sell")

    qualified_buy, unmatched_buy = qualify_ads(
        buy_ads,
        merchant_map
    )

    qualified_sell, unmatched_sell = qualify_ads(
        sell_ads,
        merchant_map
    )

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
        "unmatched": unmatched_buy + unmatched_sell,
        "scan_time": now_utc()
    }


# ============================================================
# SNAPSHOT SIGNATURE
# ============================================================

def snapshot_signature(snapshot):

    def encode(ads):

        return tuple(
            (
                str(ad.get("advId", "")),
                str(ad.get("price", "")),
                str(ad.get("_available", "")),
                str(ad.get("_orders", "")),
                str(ad.get("_rate", "")),
                str(ad.get("_verified", ""))
            )
            for ad in ads
        )

    return (
        encode(snapshot["buy"]),
        encode(snapshot["sell"]),
        snapshot["raw_buy"],
        snapshot["raw_sell"],
        snapshot["unmatched"]
    )


# ============================================================
# TELEGRAM REPORT
# ============================================================

def build_report(snapshot):

    lines = [
        "MATU BITGET CLASSIC P2P MONITOR",
        "================================",
        f"Market: {TOKEN}/{FIAT}",
        "Account mode: CLASSIC",
        "Mode: READ ONLY",
        f"Scan time: {snapshot['scan_time']}",
        f"Scan interval: {SCAN_INTERVAL} seconds",
        "",
        "MERCHANT FILTERS",
        f"Minimum completed orders: {MIN_COMPLETED_ORDERS}",
        f"Minimum total completion: {MIN_COMPLETION_RATE * 100}%",
        f"Certification required: {REQUIRE_VERIFIED_MERCHANT}",
        "",
        "MARKET COUNTS",
        f"Raw buy advertisements: {snapshot['raw_buy']}",
        f"Raw sell advertisements: {snapshot['raw_sell']}",
        f"Qualified buy advertisements: {len(snapshot['buy'])}",
        f"Qualified sell advertisements: {len(snapshot['sell'])}",
        f"Unmatched merchant records: {snapshot['unmatched']}",
        "",
        "TOP BUY ADVERTISEMENTS"
    ]

    if snapshot["buy"]:

        for ad in snapshot["buy"][:5]:
            lines.append(format_ad(ad, "BUY"))

    else:
        lines.append("No buy advertisements passed all filters.")

    lines.extend([
        "",
        "TOP SELL ADVERTISEMENTS"
    ])

    if snapshot["sell"]:

        for ad in snapshot["sell"][:5]:
            lines.append(format_ad(ad, "SELL"))

    else:
        lines.append("No sell advertisements passed all filters.")

    lines.extend([
        "",
        "IMPORTANT",
        "Merchant statistics are matched by displayed merchant name.",
        "Unmatched advertisements are excluded from qualified results.",
        "Certification is based on the advertisement certification list.",
        "This does not independently prove KYC or guarantee safety.",
        "Advertised prices are not guaranteed executable prices.",
        "No trades, payments, releases or transfers are performed."
    ])

    return "\n".join(lines)


# ============================================================
# PUBLIC JSON
# ============================================================

def public_ad(ad, side):

    return {
        "side": side,
        "merchant": ad["_merchant_name"],
        "merchant_matched": ad["_merchant_matched"],
        "price": str(decimal_value(ad.get("price", 0))),
        "completed_orders": ad["_orders"],
        "completion_rate_percent": (
            str(ad["_rate"] * 100)
            if ad["_rate"] is not None else None
        ),
        "completion_rate_30d_percent": (
            str(ad["_rate_30d"] * 100)
            if ad["_rate_30d"] is not None else None
        ),
        "certification_present": ad["_verified"],
        "available_quantity": str(ad["_available"]),
        "minimum_order": str(ad["_minimum"]),
        "maximum_order": str(ad["_maximum"]),
        "payment_methods": payment_methods(ad),
        "advertisement_id": clean_text(ad.get("advId")),
        "advertisement_number": clean_text(ad.get("advNo"))
    }


def public_snapshot(snapshot):

    return {
        "market": f"{TOKEN}/{FIAT}",
        "account_mode": "CLASSIC",
        "scan_time": snapshot["scan_time"],
        "raw_buy": snapshot["raw_buy"],
        "raw_sell": snapshot["raw_sell"],
        "unmatched_merchants": snapshot["unmatched"],
        "qualified_buy": [
            public_ad(ad, "buy")
            for ad in snapshot["buy"]
        ],
        "qualified_sell": [
            public_ad(ad, "sell")
            for ad in snapshot["sell"]
        ]
    }


# ============================================================
# STATE UPDATE
# ============================================================

def update_state(snapshot):

    global last_snapshot
    global last_scan_time
    global last_successful_scan
    global scan_count
    global raw_buy_count
    global raw_sell_count
    global qualified_buy_count
    global qualified_sell_count
    global unmatched_merchant_count
    global last_error
    global scanner_status

    with state_lock:

        last_snapshot = copy.deepcopy(snapshot)

        last_scan_time = now_utc()
        last_successful_scan = last_scan_time

        scan_count += 1

        raw_buy_count = snapshot["raw_buy"]
        raw_sell_count = snapshot["raw_sell"]

        qualified_buy_count = len(snapshot["buy"])
        qualified_sell_count = len(snapshot["sell"])

        unmatched_merchant_count = snapshot["unmatched"]

        last_error = None
        scanner_status = "running"


# ============================================================
# ERROR REPORTING
# ============================================================

def report_error(message):

    global last_error
    global scanner_status

    with state_lock:

        new_error = message != last_error

        last_error = message
        scanner_status = "error"

    log.error(message)

    if new_error:

        try:
            telegram_send_long(
                "MATU CLASSIC P2P MONITOR ERROR\n\n"
                + message
            )

        except Exception:
            log.exception("Telegram error notification failed")


# ============================================================
# MONITOR LOOP
# ============================================================

def run_monitor():

    global last_signature
    global last_heartbeat

    validate_config()

    telegram_send(
        "MATU CLASSIC P2P MONITOR STARTED\n\n"
        "Exchange: Bitget\n"
        f"Market: {TOKEN}/{FIAT}\n"
        "Account mode: CLASSIC\n"
        "Mode: READ ONLY\n"
        f"Scan interval: {SCAN_INTERVAL} seconds\n"
        f"Minimum orders: {MIN_COMPLETED_ORDERS}\n"
        f"Minimum completion: {MIN_COMPLETION_RATE * 100}%\n"
        f"Certification required: {REQUIRE_VERIFIED_MERCHANT}\n\n"
        "Waiting for first Classic API scan..."
    )

    log.info("MATU Classic P2P monitor started")

    while True:

        cycle_start = time.monotonic()

        try:

            snapshot = make_snapshot()
            signature = snapshot_signature(snapshot)

            with state_lock:
                previous_signature = last_signature
                previous_heartbeat = last_heartbeat

            changed = signature != previous_signature

            heartbeat_due = (
                time.time() - previous_heartbeat
                >= HEARTBEAT_SECONDS
            )

            update_state(snapshot)

            if changed or heartbeat_due:

                telegram_send_long(
                    build_report(snapshot)
                )

                with state_lock:
                    last_signature = signature
                    last_heartbeat = time.time()

                log.info(
                    "Successful Classic scan: "
                    "%s buy ads, %s sell ads, "
                    "%s qualified buy, %s qualified sell",
                    snapshot["raw_buy"],
                    snapshot["raw_sell"],
                    len(snapshot["buy"]),
                    len(snapshot["sell"])
                )

        except Exception as exc:

            report_error(
                f"{type(exc).__name__}: {exc}"
            )

        elapsed = time.monotonic() - cycle_start

        time.sleep(
            max(0.5, SCAN_INTERVAL - elapsed)
        )


# ============================================================
# BACKGROUND THREAD
# ============================================================

def scanner_worker():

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

        if scanner_thread is not None and scanner_thread.is_alive():
            return

        with state_lock:
            scanner_status = "starting"

        scanner_thread = threading.Thread(
            target=scanner_worker,
            name="MATU-Classic-P2P-Scanner",
            daemon=True
        )

        scanner_thread.start()

        log.info("Classic P2P scanner thread started")


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "app": APP_NAME,
        "status": "running",
        "account_mode": "CLASSIC",
        "mode": "READ ONLY",
        "market": f"{TOKEN}/{FIAT}",
        "scan_interval": SCAN_INTERVAL,
        "scanner_status": scanner_status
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

        alive = (
            scanner_thread is not None
            and scanner_thread.is_alive()
        )

        return jsonify({
            "app": APP_NAME,
            "web_status": "running",
            "account_mode": "CLASSIC",
            "scanner_status": scanner_status,
            "scanner_thread_alive": alive,
            "mode": "READ ONLY",
            "market": f"{TOKEN}/{FIAT}",
            "scan_interval_seconds": SCAN_INTERVAL,
            "scan_count": scan_count,
            "last_scan": last_scan_time,
            "last_successful_scan": last_successful_scan,
            "last_error": last_error,
            "raw_buy_ads": raw_buy_count,
            "raw_sell_ads": raw_sell_count,
            "qualified_buy_ads": qualified_buy_count,
            "qualified_sell_ads": qualified_sell_count,
            "unmatched_merchants": unmatched_merchant_count,
            "cached_merchants": len(merchant_cache)
        }), 200


@app.route("/markets", methods=["GET"])
def markets():

    with state_lock:

        snapshot = copy.deepcopy(last_snapshot)
        error = last_error

    if snapshot is None:

        return jsonify({
            "status": "waiting",
            "message": "No successful market scan yet.",
            "last_error": error
        }), 503

    return jsonify({
        "status": "success",
        "data": public_snapshot(snapshot)
    }), 200


@app.route("/health", methods=["GET"])
def health():

    with state_lock:

        alive = (
            scanner_thread is not None
            and scanner_thread.is_alive()
        )

        ready = (
            alive
            and last_successful_scan is not None
        )

        return jsonify({
            "web": "alive",
            "scanner_thread_alive": alive,
            "first_successful_scan_completed": (
                last_successful_scan is not None
            ),
            "ready": ready,
            "time": now_utc()
        }), 200


# ============================================================
# START SCANNER
# GUNICORN MUST USE ONE WORKER
# ============================================================

start_scanner()


# ============================================================
# LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False
    )
