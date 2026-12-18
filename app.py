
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
# READ ONLY: NO BUYING, SELLING, PAYMENTS OR RELEASES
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

# Bitget's live response previously rejected a range above 7 days.
# Six days leaves a margin below that observed limit.
AD_LOOKBACK_DAYS = 6

# Fast-release threshold, in minutes.
MAX_AVERAGE_RELEASE_MINUTES = Decimal(
    os.getenv("MAX_AVERAGE_RELEASE_MINUTES", "5")
)

# Merchant list refreshes every 5 minutes, not every scan.
MERCHANT_CACHE_SECONDS = int(
    os.getenv("MERCHANT_CACHE_SECONDS", "300")
)

# Number of merchant-list pages to collect per refresh.
MERCHANT_MAX_PAGES = max(
    1, min(20, int(os.getenv("MERCHANT_MAX_PAGES", "10")))
)

# Only show advertisements with certification entries.
REQUIRE_AD_CERTIFICATION = (
    os.getenv("REQUIRE_AD_CERTIFICATION", "true").lower()
    in ("1", "true", "yes")
)

# Telegram sends a report after every successful scan.
SEND_EVERY_SCAN = True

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
# LOGGING / APP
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

scanner_status = "starting"
last_error = None

last_scan_time = None
last_successful_scan = None
last_snapshot = None

scan_count = 0

merchant_cache = []
merchant_cache_time = 0

raw_buy_count = 0
raw_sell_count = 0
certified_buy_count = 0
certified_sell_count = 0
fast_release_merchant_count = 0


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


def clean_text(value):
    if value is None:
        return ""

    return (
        str(value)
        .replace("<", "")
        .replace(">", "")
        .replace("\n", " ")
        .replace("\r", " ")
    ).strip()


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

    if MAX_AVERAGE_RELEASE_MINUTES <= 0:
        raise RuntimeError(
            "MAX_AVERAGE_RELEASE_MINUTES must be greater than zero"
        )


# ============================================================
# BITGET CLASSIC AUTHENTICATION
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
            f"{response.text[:1500]}"
        )

    try:
        result = response.json()
    except ValueError:
        raise RuntimeError(
            "Bitget returned invalid JSON: "
            + response.text[:1500]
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
    # Telegram message limit is 4096 characters.
    limit = 3800

    if len(message) <= limit:
        telegram_send(message)
        return

    chunks = []
    remaining = message

    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit)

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

def fetch_merchant_page(id_less_than=None):
    params = {
        "online": "yes",
        "limit": "100"
    }

    if id_less_than:
        params["idLessThan"] = str(id_less_than)

    result = bitget_get(
        MERCHANT_ENDPOINT,
        params
    )

    data = result.get("data")

    if not isinstance(data, dict):
        raise RuntimeError(
            "Unexpected merchant-list response: "
            + str(result)[:1500]
        )

    merchants = data.get("merchantList", [])

    if not isinstance(merchants, list):
        raise RuntimeError(
            "Bitget merchantList is not a list"
        )

    next_cursor = data.get("minMerchantId")

    return merchants, next_cursor


def fetch_all_online_merchants():
    collected = []
    cursor = None
    seen_cursors = set()

    for _ in range(MERCHANT_MAX_PAGES):
        merchants, next_cursor = fetch_merchant_page(cursor)

        if not merchants:
            break

        collected.extend(merchants)

        if not next_cursor:
            break

        next_cursor = str(next_cursor)

        if next_cursor in seen_cursors:
            break

        seen_cursors.add(next_cursor)
        cursor = next_cursor

        if len(merchants) < 100:
            break

    return collected


def normalize_merchant(merchant):
    name = clean_text(
        first_value(
            merchant,
            ["nickName"],
            "Unknown merchant"
        )
    )

    release_minutes = decimal_value(
        merchant.get("avgReleaseTime", 0)
    )

    completion_rate = normalized_rate(
        merchant.get("totalCompletionRate", 0)
    )

    return {
        "name": name,
        "online": str(
            merchant.get("isOnline", "")
        ).lower() == "yes",
        "average_release_minutes": release_minutes,
        "average_payment_minutes": decimal_value(
            merchant.get("avgPaymentTime", 0)
        ),
        "total_trades": safe_int(
            merchant.get("totalTrades", 0)
        ),
        "completion_rate": completion_rate,
        "trades_30d": safe_int(
            merchant.get("trades30d", 0)
        ),
        "completion_rate_30d": normalized_rate(
            merchant.get("completionRate30d", 0)
        )
    }


def refresh_merchant_cache(force=False):
    global merchant_cache
    global merchant_cache_time

    now = time.time()

    with state_lock:
        age = now - merchant_cache_time
        exists = bool(merchant_cache)

    if (
        not force
        and exists
        and age < MERCHANT_CACHE_SECONDS
    ):
        return

    raw_merchants = fetch_all_online_merchants()

    normalized = []

    for merchant in raw_merchants:
        if not isinstance(merchant, dict):
            continue

        item = normalize_merchant(merchant)

        if item["name"] == "Unknown merchant":
            continue

        normalized.append(item)

    # Fast-release merchants only.
    fast_merchants = [
        merchant
        for merchant in normalized
        if (
            merchant["online"]
            and merchant["average_release_minutes"] > 0
            and merchant["average_release_minutes"]
            <= MAX_AVERAGE_RELEASE_MINUTES
        )
    ]

    fast_merchants.sort(
        key=lambda item: item["average_release_minutes"]
    )

    with state_lock:
        merchant_cache = fast_merchants
        merchant_cache_time = now

    log.info(
        "Merchant cache refreshed: %s online merchants checked; "
        "%s fast-release merchants found",
        len(normalized),
        len(fast_merchants)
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
            "Unexpected advertisement response: "
            + str(result)[:1500]
        )

    ads = data.get("advList", [])

    if not isinstance(ads, list):
        raise RuntimeError(
            "Bitget advList is not a list"
        )

    return ads


# ============================================================
# ADVERTISEMENT CERTIFICATION
# ============================================================

def has_certification_entry(ad):
    certifications = ad.get("merchantCertifiedList")

    return (
        isinstance(certifications, list)
        and len(certifications) > 0
    )


def get_available_quantity(ad):
    total = decimal_value(ad.get("advSize", 0))
    filled = decimal_value(ad.get("size", 0))

    return max(Decimal("0"), total - filled)


def normalize_ad(ad, side):
    available = get_available_quantity(ad)

    minimum = decimal_value(
        ad.get("minTradeAmount", 0)
    )

    maximum = decimal_value(
        ad.get("maxTradeAmount", 0)
    )

    certification = has_certification_entry(ad)

    return {
        "side": side,
        "advertisement_id": clean_text(ad.get("advId")),
        "advertisement_number": clean_text(ad.get("advNo")),
        "price": decimal_value(ad.get("price", 0)),
        "available_usdt": available,
        "minimum_order_ngn": minimum,
        "maximum_order_ngn": maximum,
        "pay_duration": clean_text(ad.get("payDuration")),
        "certification_present": certification,
        "certification_count": (
            len(ad.get("merchantCertifiedList", []))
            if isinstance(ad.get("merchantCertifiedList"), list)
            else 0
        ),
        "payment_methods": [
            clean_text(method.get("paymentMethod"))
            for method in ad.get("paymentMethodList", [])
            if isinstance(method, dict)
            and method.get("paymentMethod")
        ],
        # Classic advList does not document a merchant name
        # or merchant ID in this response.
        "merchant_name": None
    }


def qualify_ads(raw_ads, side):
    normalized = []

    for ad in raw_ads:
        if not isinstance(ad, dict):
            continue

        if str(ad.get("status", "online")).lower() != "online":
            continue

        if str(ad.get("hide", "no")).lower() == "yes":
            continue

        item = normalize_ad(ad, side)

        if item["price"] <= 0:
            continue

        if item["available_usdt"] <= 0:
            continue

        if item["minimum_order_ngn"] <= 0:
            continue

        if item["maximum_order_ngn"] < item["minimum_order_ngn"]:
            continue

        if (
            REQUIRE_AD_CERTIFICATION
            and not item["certification_present"]
        ):
            continue

        normalized.append(item)

    if side == "buy":
        normalized.sort(
            key=lambda item: item["price"],
            reverse=True
        )
    else:
        normalized.sort(
            key=lambda item: item["price"]
        )

    return normalized


# ============================================================
# SNAPSHOT
# ============================================================

def make_snapshot():
    refresh_merchant_cache()

    with state_lock:
        fast_merchants = copy.deepcopy(merchant_cache)

    raw_buy = fetch_ads("buy")
    raw_sell = fetch_ads("sell")

    qualified_buy = qualify_ads(raw_buy, "buy")
    qualified_sell = qualify_ads(raw_sell, "sell")

    return {
        "market": f"{TOKEN}/{FIAT}",
        "account_mode": "CLASSIC",
        "scan_time": now_utc(),
        "raw_buy": len(raw_buy),
        "raw_sell": len(raw_sell),
        "buy": qualified_buy,
        "sell": qualified_sell,
        "fast_release_merchants": fast_merchants,
        "fast_release_count": len(fast_merchants)
    }


# ============================================================
# TELEGRAM REPORT FORMATTING
# ============================================================

def format_advertisement(ad):
    methods = (
        ", ".join(ad["payment_methods"])
        if ad["payment_methods"]
        else "Not supplied"
    )

    return (
        f"\n{ad['side'].upper()} ADVERTISEMENT\n"
        f"Merchant name: Not supplied by Classic ad endpoint\n"
        f"Price: NGN {ad['price']:,.2f} / USDT\n"
        f"Available USDT: {ad['available_usdt']:,.4f}\n"
        f"Minimum order: NGN {ad['minimum_order_ngn']:,.2f}\n"
        f"Maximum order: NGN {ad['maximum_order_ngn']:,.2f}\n"
        f"Payment time allowed: {ad['pay_duration'] or 'Not supplied'}\n"
        f"Certification entries: {ad['certification_count']}\n"
        f"Payment methods: {methods}\n"
        f"Advertisement ID: {ad['advertisement_id']}\n"
        f"Advertisement number: {ad['advertisement_number']}\n"
    )


def format_fast_merchant(merchant):
    release = merchant["average_release_minutes"]
    completion = merchant["completion_rate"] * 100
    completion_30d = merchant["completion_rate_30d"] * 100

    return (
        f"\nMerchant: {merchant['name']}\n"
        f"Average release: {release:.2f} minutes\n"
        f"Completed trades: {merchant['total_trades']:,}\n"
        f"Completion rate: {completion:.2f}%\n"
        f"30-day trades: {merchant['trades_30d']:,}\n"
        f"30-day completion: {completion_30d:.2f}%\n"
    )


def build_report(snapshot):
    buy_ads = snapshot["buy"]
    sell_ads = snapshot["sell"]
    fast_merchants = snapshot["fast_release_merchants"]

    lines = [
        "MATU BITGET CLASSIC P2P MONITOR",
        "================================",
        f"Market: {TOKEN}/{FIAT}",
        "Account mode: CLASSIC",
        "Mode: READ ONLY",
        f"Scan time: {snapshot['scan_time']}",
        f"Scan interval: {SCAN_INTERVAL} seconds",
        "",
        "ADVERTISEMENT FILTER",
        f"Certification entry required: {REQUIRE_AD_CERTIFICATION}",
        "",
        "MARKET COUNTS",
        f"Raw buy advertisements: {snapshot['raw_buy']}",
        f"Raw sell advertisements: {snapshot['raw_sell']}",
        f"Qualified certified buy advertisements: {len(buy_ads)}",
        f"Qualified certified sell advertisements: {len(sell_ads)}",
        "",
        "TOP CERTIFIED BUY ADVERTISEMENTS"
    ]

    if buy_ads:
        for ad in buy_ads[:5]:
            lines.append(format_advertisement(ad))
    else:
        lines.append("No buy advertisements passed the certification filter.")

    lines.extend([
        "",
        "TOP CERTIFIED SELL ADVERTISEMENTS"
    ])

    if sell_ads:
        for ad in sell_ads[:5]:
            lines.append(format_advertisement(ad))
    else:
        lines.append("No sell advertisements passed the certification filter.")

    lines.extend([
        "",
        "ONLINE FAST-RELEASE MERCHANTS",
        f"Release threshold: {MAX_AVERAGE_RELEASE_MINUTES} minutes or less",
        f"Merchants found: {len(fast_merchants)}",
        "These names are a separate merchant list, not matched to ads."
    ])

    if fast_merchants:
        for merchant in fast_merchants[:10]:
            lines.append(format_fast_merchant(merchant))
    else:
        lines.append(
            "No online merchants with a recorded average release "
            "time within the threshold were found."
        )

    lines.extend([
        "",
        "IMPORTANT NOTES",
        "Classic ad records do not provide a documented merchant ID/name "
        "for matching these ads to the separate merchant list.",
        "Certification entries are shown as returned by Bitget; "
        "they are not an independent guarantee of safety.",
        "Average release time is historical merchant data, not a promise "
        "that the next order will be released within that time.",
        "No trades, payments, releases, transfers or withdrawals occur."
    ])

    return "\n".join(lines)


# ============================================================
# PUBLIC JSON SNAPSHOT
# ============================================================

def serialize_ad(ad):
    return {
        "side": ad["side"],
        "merchant_name": ad["merchant_name"],
        "price_ngn_per_usdt": str(ad["price"]),
        "available_usdt": str(ad["available_usdt"]),
        "minimum_order_ngn": str(ad["minimum_order_ngn"]),
        "maximum_order_ngn": str(ad["maximum_order_ngn"]),
        "payment_time_allowed": ad["pay_duration"],
        "certification_present": ad["certification_present"],
        "certification_count": ad["certification_count"],
        "payment_methods": ad["payment_methods"],
        "advertisement_id": ad["advertisement_id"],
        "advertisement_number": ad["advertisement_number"]
    }


def serialize_merchant(merchant):
    return {
        "name": merchant["name"],
        "online": merchant["online"],
        "average_release_minutes": str(
            merchant["average_release_minutes"]
        ),
        "average_payment_minutes": str(
            merchant["average_payment_minutes"]
        ),
        "total_trades": merchant["total_trades"],
        "completion_rate_percent": str(
            merchant["completion_rate"] * 100
        ),
        "trades_30d": merchant["trades_30d"],
        "completion_rate_30d_percent": str(
            merchant["completion_rate_30d"] * 100
        )
    }


def public_snapshot(snapshot):
    return {
        "market": snapshot["market"],
        "account_mode": snapshot["account_mode"],
        "mode": "READ ONLY",
        "scan_time": snapshot["scan_time"],
        "raw_buy": snapshot["raw_buy"],
        "raw_sell": snapshot["raw_sell"],
        "qualified_certified_buy": [
            serialize_ad(ad) for ad in snapshot["buy"]
        ],
        "qualified_certified_sell": [
            serialize_ad(ad) for ad in snapshot["sell"]
        ],
        "fast_release_merchants": [
            serialize_merchant(merchant)
            for merchant in snapshot["fast_release_merchants"]
        ]
    }


# ============================================================
# STATE
# ============================================================

def update_state(snapshot):
    global last_snapshot
    global last_scan_time
    global last_successful_scan
    global scan_count
    global raw_buy_count
    global raw_sell_count
    global certified_buy_count
    global certified_sell_count
    global fast_release_merchant_count
    global last_error
    global scanner_status

    with state_lock:
        last_snapshot = copy.deepcopy(snapshot)

        last_scan_time = now_utc()
        last_successful_scan = last_scan_time

        scan_count += 1

        raw_buy_count = snapshot["raw_buy"]
        raw_sell_count = snapshot["raw_sell"]

        certified_buy_count = len(snapshot["buy"])
        certified_sell_count = len(snapshot["sell"])

        fast_release_merchant_count = (
            snapshot["fast_release_count"]
        )

        last_error = None
        scanner_status = "running"


# ============================================================
# ERROR HANDLING
# ============================================================

def report_error(message):
    global last_error
    global scanner_status

    with state_lock:
        is_new_error = message != last_error
        last_error = message
        scanner_status = "error"

    log.exception(message)

    # Avoid sending the same error to Telegram every five seconds.
    if is_new_error:
        try:
            telegram_send_long(
                "MATU CLASSIC P2P MONITOR ERROR\n\n"
                + message
            )
        except Exception:
            log.exception("Telegram error notification failed")


# ============================================================
# MAIN SCANNER
# ============================================================

def run_monitor():
    validate_config()

    telegram_send(
        "MATU CLASSIC P2P MONITOR STARTED\n\n"
        "Exchange: Bitget\n"
        f"Market: {TOKEN}/{FIAT}\n"
        "Account mode: CLASSIC\n"
        "Mode: READ ONLY\n"
        f"Scan interval: {SCAN_INTERVAL} seconds\n"
        f"Fast release threshold: "
        f"{MAX_AVERAGE_RELEASE_MINUTES} minutes\n"
        f"Certification entry required: "
        f"{REQUIRE_AD_CERTIFICATION}\n\n"
        "Scanning advertisements every five seconds."
    )

    log.info("MATU Classic P2P monitor started")

    while True:
        cycle_start = time.monotonic()

        try:
            snapshot = make_snapshot()

            update_state(snapshot)

            # Send a fresh report after every successful scan.
            if SEND_EVERY_SCAN:
                telegram_send_long(
                    build_report(snapshot)
                )

            log.info(
                "Scan %s successful: raw buy=%s, raw sell=%s, "
                "certified buy=%s, certified sell=%s, "
                "fast-release merchants=%s",
                scan_count,
                snapshot["raw_buy"],
                snapshot["raw_sell"],
                len(snapshot["buy"]),
                len(snapshot["sell"]),
                snapshot["fast_release_count"]
            )

        except Exception as exc:
            report_error(
                f"{type(exc).__name__}: {exc}"
            )

        elapsed = time.monotonic() - cycle_start

        # Do not wait five extra seconds after a slow scan.
        # Start the next scan as soon as possible if a cycle
        # takes five seconds or longer.
        time.sleep(
            max(0, SCAN_INTERVAL - elapsed)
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
        if (
            scanner_thread is not None
            and scanner_thread.is_alive()
        ):
            return

        with state_lock:
            scanner_status = "starting"

        scanner_thread = threading.Thread(
            target=scanner_worker,
            name="MATU-Classic-P2P-Scanner",
            daemon=True
        )

        scanner_thread.start()

        log.info("MATU scanner thread started")


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/", methods=["GET"])
def home():
    with state_lock:
        current_status = scanner_status

    return jsonify({
        "app": APP_NAME,
        "status": "running",
        "account_mode": "CLASSIC",
        "mode": "READ ONLY",
        "market": f"{TOKEN}/{FIAT}",
        "scan_interval_seconds": SCAN_INTERVAL,
        "scanner_status": current_status
    }), 200


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({
        "status": "alive",
        "time": now_utc()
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
            "mode": "READ ONLY",
            "scanner_status": scanner_status,
            "scanner_thread_alive": alive,
            "market": f"{TOKEN}/{FIAT}",
            "scan_interval_seconds": SCAN_INTERVAL,
            "scan_count": scan_count,
            "last_scan": last_scan_time,
            "last_successful_scan": last_successful_scan,
            "last_error": last_error,
            "raw_buy_ads": raw_buy_count,
            "raw_sell_ads": raw_sell_count,
            "certified_buy_ads": certified_buy_count,
            "certified_sell_ads": certified_sell_count,
            "fast_release_merchants": fast_release_merchant_count,
            "cached_fast_release_merchants": len(merchant_cache)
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


# ============================================================
# START SCANNER
# Use ONE Gunicorn worker in Docker.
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
