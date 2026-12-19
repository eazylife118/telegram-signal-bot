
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
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ============================================================
# MATU - BITGET CLASSIC P2P LIVE MONITOR
# STRICTLY READ ONLY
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
AD_MAX_PAGES = max(1, min(20, int(os.getenv("AD_MAX_PAGES", "10"))))
AD_LOOKBACK_DAYS = 90

# Include both own and competitor advertisements.
SOURCE_TYPE = "ownerAndCompetitior"

MAX_AVERAGE_RELEASE_MINUTES = Decimal(
    os.getenv("MAX_AVERAGE_RELEASE_MINUTES", "5")
)

MERCHANT_CACHE_SECONDS = max(
    30, int(os.getenv("MERCHANT_CACHE_SECONDS", "300"))
)

MERCHANT_MAX_PAGES = max(
    1, min(20, int(os.getenv("MERCHANT_MAX_PAGES", "10")))
)

# Do not hide adverts simply because they have no certification entry.
REQUIRE_AD_CERTIFICATION = (
    os.getenv("REQUIRE_AD_CERTIFICATION", "false").lower()
    in ("1", "true", "yes")
)

TELEGRAM_REPORT_INTERVAL = max(
    5, int(os.getenv("TELEGRAM_REPORT_INTERVAL", "60"))
)

ONLY_SEND_ON_CHANGE = (
    os.getenv("ONLY_SEND_ON_CHANGE", "false").lower()
    in ("1", "true", "yes")
)

# Maximum advertisements displayed in each report.
DISPLAY_LIMIT = max(1, min(20, int(os.getenv("DISPLAY_LIMIT", "10"))))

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
# LOGGING AND HTTP
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger(APP_NAME)


def build_http_session():

    http = requests.Session()

    retries = Retry(
        total=2,
        connect=2,
        read=2,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        respect_retry_after_header=True
    )

    adapter = HTTPAdapter(
        max_retries=retries,
        pool_connections=10,
        pool_maxsize=10
    )

    http.mount("https://", adapter)
    http.mount("http://", adapter)

    return http


session = build_http_session()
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

last_telegram_sent_mono = 0.0
last_report_signature = None

scan_count = 0

merchant_cache = []
merchant_cache_time = 0.0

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
        return Decimal(
            str(value).replace(",", "").strip()
        )

    except (InvalidOperation, TypeError, ValueError):
        return Decimal(default)


def optional_decimal(value):

    if value is None or value == "":
        return None

    try:
        result = Decimal(
            str(value).replace(",", "").strip()
        )

        if not result.is_finite():
            return None

        return result

    except (InvalidOperation, TypeError, ValueError):
        return None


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

    required = {
        "BITGET_API_KEY": API_KEY,
        "BITGET_API_SECRET": API_SECRET,
        "BITGET_API_PASSPHRASE": API_PASSPHRASE,
        "BOT_TOKEN": BOT_TOKEN,
        "TELEGRAM_CHAT_ID or CHAT_ID": CHAT_ID
    }

    missing = [
        name for name, value in required.items()
        if not value
    ]

    if missing:

        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
        )

    if MAX_AVERAGE_RELEASE_MINUTES <= 0:
        raise RuntimeError(
            "MAX_AVERAGE_RELEASE_MINUTES must be positive"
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

    timestamp = str(
        int(time.time() * 1000)
    )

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

    response.raise_for_status()

    try:
        result = response.json()

    except ValueError:
        raise RuntimeError(
            "Bitget returned invalid JSON: "
            + response.text[:1000]
        )

    if not isinstance(result, dict):
        raise RuntimeError(
            "Unexpected Bitget response: "
            + str(result)[:1000]
        )

    if str(result.get("code")) != "00000":

        raise RuntimeError(
            f"Bitget API error {result.get('code')}: "
            f"{result.get('msg')} | "
            f"{str(result)[:1000]}"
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

    if response.status_code == 429:

        data = response.json()

        retry_after = safe_int(
            data.get("parameters", {}).get("retry_after"),
            10
        )

        raise RuntimeError(
            f"Telegram rate limit. Retry after {retry_after}s"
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

        chunks.append(
            remaining[:split_at]
        )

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
            "Invalid merchant-list response"
        )

    merchants = data.get("merchantList", [])

    if not isinstance(merchants, list):
        raise RuntimeError(
            "merchantList is not a list"
        )

    return merchants, data.get("minMerchantId")


def fetch_all_online_merchants():

    collected = []
    cursor = None
    seen = set()

    for _ in range(MERCHANT_MAX_PAGES):

        merchants, next_cursor = fetch_merchant_page(cursor)

        if not merchants:
            break

        collected.extend(merchants)

        if not next_cursor:
            break

        next_cursor = str(next_cursor)

        if next_cursor in seen:
            break

        seen.add(next_cursor)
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

    release = decimal_value(
        merchant.get("avgReleaseTime")
    )

    return {
        "name": name,
        "online": (
            str(merchant.get("isOnline", "")).lower()
            == "yes"
        ),
        "average_release_minutes": release,
        "average_payment_minutes": decimal_value(
            merchant.get("avgPaymentTime")
        ),
        "total_trades": safe_int(
            merchant.get("totalTrades")
        ),
        "completion_rate": normalized_rate(
            merchant.get("totalCompletionRate")
        ),
        "trades_30d": safe_int(
            merchant.get("trades30d")
        ),
        "completion_rate_30d": normalized_rate(
            merchant.get("completionRate30d")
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

    raw = fetch_all_online_merchants()

    normalized = []

    for merchant in raw:

        if not isinstance(merchant, dict):
            continue

        item = normalize_merchant(merchant)

        if item["name"] == "Unknown merchant":
            continue

        normalized.append(item)

    fast = [
        item for item in normalized
        if (
            item["online"]
            and Decimal("0")
            < item["average_release_minutes"]
            <= MAX_AVERAGE_RELEASE_MINUTES
        )
    ]

    fast.sort(
        key=lambda item: item["average_release_minutes"]
    )

    with state_lock:

        merchant_cache = fast
        merchant_cache_time = now

    log.info(
        "Merchant cache refreshed: checked=%s fast=%s",
        len(normalized),
        len(fast)
    )

# ============================================================
# CLASSIC ADVERTISEMENT LIST
# ============================================================


def fetch_ads_page(side, id_less_than=None):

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
        "sourceType": SOURCE_TYPE
    }

    if id_less_than:
        params["idLessThan"] = str(id_less_than)

    result = bitget_get(
        ADVERTISEMENT_ENDPOINT,
        params
    )

    data = result.get("data")

    if not isinstance(data, dict):
        raise RuntimeError(
            "Invalid advertisement response: "
            + str(result)[:1000]
        )

    ads = data.get("advList", [])

    if not isinstance(ads, list):
        raise RuntimeError(
            "Bitget advList is not a list"
        )

    return ads, data.get("minAdvId")


def fetch_ads(side):

    collected = []
    cursor = None
    seen = set()
    seen_ads = set()

    for _ in range(AD_MAX_PAGES):

        ads, next_cursor = fetch_ads_page(
            side,
            cursor
        )

        if not ads:
            break

        for ad in ads:

            if not isinstance(ad, dict):
                continue

            ad_id = str(ad.get("advId", ""))

            if ad_id and ad_id in seen_ads:
                continue

            if ad_id:
                seen_ads.add(ad_id)

            collected.append(ad)

        if not next_cursor:
            break

        next_cursor = str(next_cursor)

        if next_cursor in seen:
            break

        seen.add(next_cursor)
        cursor = next_cursor

        if len(ads) < PAGE_LIMIT:
            break

    return collected

# ============================================================
# ADVERTISEMENT NORMALIZATION
# ============================================================


def has_certification_entry(ad):

    certifications = ad.get("merchantCertifiedList")

    return (
        isinstance(certifications, list)
        and len(certifications) > 0
    )


def get_available_quantity(ad):

    total = optional_decimal(
        ad.get("advSize")
    )

    filled = optional_decimal(
        ad.get("size")
    )

    # Do not invent a quantity when fields are missing.
    if total is None or filled is None:
        return None

    if total < 0 or filled < 0:
        return None

    return max(
        Decimal("0"),
        total - filled
    )


def normalize_ad(ad, advertiser_side):

    available = get_available_quantity(ad)

    price = optional_decimal(
        ad.get("price")
    )

    minimum = optional_decimal(
        ad.get("minTradeAmount")
    )

    maximum = optional_decimal(
        ad.get("maxTradeAmount")
    )

    certifications = ad.get("merchantCertifiedList")

    cert_count = (
        len(certifications)
        if isinstance(certifications, list)
        else 0
    )

    # Translate the advertiser's direction into
    # the action displayed to the user in Bitget.
    if advertiser_side == "sell":
        user_action = "BUY USDT"
    else:
        user_action = "SELL USDT"

    return {
        "advertiser_side": advertiser_side,
        "user_action": user_action,
        "advertisement_id": clean_text(
            ad.get("advId")
        ),
        "advertisement_number": clean_text(
            ad.get("advNo")
        ),
        "price": price,
        "available_usdt": available,
        "minimum_order_ngn": minimum,
        "maximum_order_ngn": maximum,
        "pay_duration": clean_text(
            ad.get("payDuration")
        ),
        "certification_present": cert_count > 0,
        "certification_count": cert_count,
        "merchant_name": clean_text(
            first_value(
                ad,
                ["merchantName", "nickName"],
                ""
            )
        ) or None,
        "merchant_id": clean_text(
            ad.get("merchantId")
        ) or None,
        "payment_methods": [
            clean_text(item.get("paymentMethod"))
            for item in ad.get("paymentMethodList", [])
            if (
                isinstance(item, dict)
                and item.get("paymentMethod")
            )
        ],
        "last_updated": clean_text(
            ad.get("utime")
        ),
        "created_at": clean_text(
            ad.get("ctime")
        ),
        "status": clean_text(
            ad.get("status")
        )
    }


def qualify_ads(raw_ads, advertiser_side):

    normalized = []

    for ad in raw_ads:

        if not isinstance(ad, dict):
            continue

        if str(ad.get("status", "")).lower() != "online":
            continue

        if str(ad.get("hide", "no")).lower() == "yes":
            continue

        item = normalize_ad(
            ad,
            advertiser_side
        )

        if item["price"] is None or item["price"] <= 0:
            continue

        if (
            item["minimum_order_ngn"] is not None
            and item["maximum_order_ngn"] is not None
            and item["maximum_order_ngn"]
            < item["minimum_order_ngn"]
        ):
            continue

        if (
            REQUIRE_AD_CERTIFICATION
            and not item["certification_present"]
        ):
            continue

        # Keep a valid price even if Bitget did not return
        # quantity information. Mark quantity as unavailable.
        if (
            item["available_usdt"] is not None
            and item["available_usdt"] <= 0
        ):
            continue

        normalized.append(item)

    # Buy USDT: cheapest advertiser selling USDT first.
    # Sell USDT: highest advertiser buying USDT first.
    if advertiser_side == "sell":

        normalized.sort(
            key=lambda item: item["price"]
        )

    else:

        normalized.sort(
            key=lambda item: item["price"],
            reverse=True
        )

    return normalized

# ============================================================
# SNAPSHOT
# ============================================================


def make_snapshot():

    refresh_merchant_cache()

    with state_lock:
        fast_merchants = copy.deepcopy(
            merchant_cache
        )

    # API side is the advertiser's action:
    # advertiser sell = user buys USDT
    # advertiser buy = user sells USDT

    raw_advertiser_buy = fetch_ads("buy")
    raw_advertiser_sell = fetch_ads("sell")

    user_sell = qualify_ads(
        raw_advertiser_buy,
        "buy"
    )

    user_buy = qualify_ads(
        raw_advertiser_sell,
        "sell"
    )

    return {
        "market": f"{TOKEN}/{FIAT}",
        "account_mode": "CLASSIC",
        "mode": "READ ONLY",
        "scan_time": now_utc(),
        "source_type": SOURCE_TYPE,
        "raw_buy": len(raw_advertiser_buy),
        "raw_sell": len(raw_advertiser_sell),
        "buy": user_buy,
        "sell": user_sell,
        "fast_release_merchants": fast_merchants,
        "fast_release_count": len(fast_merchants)
    }

# ============================================================
# REPORT SIGNATURE
# ============================================================


def snapshot_signature(snapshot):

    def make_signature(ads):

        return [
            (
                ad["advertisement_id"],
                str(ad["price"]),
                str(ad["available_usdt"])
            )
            for ad in ads[:DISPLAY_LIMIT]
        ]

    return (
        make_signature(snapshot["buy"]),
        make_signature(snapshot["sell"])
    )

# ============================================================
# TELEGRAM FORMATTING
# ============================================================


def show_decimal(value, places=2):

    if value is None:
        return "Not supplied"

    return f"{value:,.{places}f}"


def format_advertisement(ad):

    methods = (
        ", ".join(ad["payment_methods"])
        if ad["payment_methods"]
        else "Not supplied"
    )

    quantity = show_decimal(
        ad["available_usdt"],
        4
    )

    name = (
        ad["merchant_name"]
        or "Not supplied by Classic endpoint"
    )

    return (
        f"\n{ad['user_action']}\n"
        f"Merchant: {name}\n"
        f"Price: {FIAT} {show_decimal(ad['price'])} / {TOKEN}\n"
        f"Available {TOKEN}: {quantity}\n"
        f"Minimum order: {FIAT} "
        f"{show_decimal(ad['minimum_order_ngn'])}\n"
        f"Maximum order: {FIAT} "
        f"{show_decimal(ad['maximum_order_ngn'])}\n"
        f"Payment time: {ad['pay_duration'] or 'Not supplied'}\n"
        f"Certification entries: {ad['certification_count']}\n"
        f"Payment methods: {methods}\n"
        f"Advert ID: {ad['advertisement_id']}\n"
        f"Advert number: {ad['advertisement_number']}\n"
    )


def format_fast_merchant(merchant):

    return (
        f"\nMerchant: {merchant['name']}\n"
        f"Average release: "
        f"{merchant['average_release_minutes']:.2f} minutes\n"
        f"Completed trades: "
        f"{merchant['total_trades']:,}\n"
        f"Completion rate: "
        f"{merchant['completion_rate'] * 100:.2f}%\n"
        f"30-day trades: "
        f"{merchant['trades_30d']:,}\n"
        f"30-day completion: "
        f"{merchant['completion_rate_30d'] * 100:.2f}%\n"
    )


def build_report(snapshot):

    buy_ads = snapshot["buy"]
    sell_ads = snapshot["sell"]
    merchants = snapshot["fast_release_merchants"]

    lines = [
        "MATU BITGET CLASSIC P2P MONITOR",
        "================================",
        f"Market: {TOKEN}/{FIAT}",
        "Account mode: CLASSIC",
        "Mode: READ ONLY",
        f"Scan time: {snapshot['scan_time']}",
        f"Scan interval: {SCAN_INTERVAL} seconds",
        f"Advertisement source: {SOURCE_TYPE}",
        "",
        "MARKET COUNTS",
        f"Raw advertiser buy ads: {snapshot['raw_buy']}",
        f"Raw advertiser sell ads: {snapshot['raw_sell']}",
        f"User BUY USDT adverts: {len(buy_ads)}",
        f"User SELL USDT adverts: {len(sell_ads)}",
        "",
        "BUY USDT - MERCHANTS SELLING USDT"
    ]

    if buy_ads:

        for ad in buy_ads[:DISPLAY_LIMIT]:
            lines.append(
                format_advertisement(ad)
            )

    else:
        lines.append("No matching live advertisements returned.")

    lines.extend([
        "",
        "SELL USDT - MERCHANTS BUYING USDT"
    ])

    if sell_ads:

        for ad in sell_ads[:DISPLAY_LIMIT]:
            lines.append(
                format_advertisement(ad)
            )

    else:
        lines.append("No matching live advertisements returned.")

    lines.extend([
        "",
        "ONLINE FAST-RELEASE MERCHANTS",
        f"Release threshold: "
        f"{MAX_AVERAGE_RELEASE_MINUTES} minutes",
        f"Merchants found: {len(merchants)}",
        "These are separate merchant records and are not "
        "matched to advertisements."
    ])

    if merchants:

        for merchant in merchants[:10]:
            lines.append(
                format_fast_merchant(merchant)
            )

    else:
        lines.append("No qualifying merchants found.")

    lines.extend([
        "",
        "DATA NOTES",
        "Prices are read directly from Bitget advList.",
        "BUY USDT means the advertiser is selling USDT.",
        "SELL USDT means the advertiser is buying USDT.",
        "Available quantity is advSize minus size when both "
        "fields are supplied.",
        "Missing quantities are reported as Not supplied.",
        "Classic merchant names are not guaranteed in adList.",
        "Merchant statistics are separate historical records.",
        "No buying, selling, payments, releases or transfers occur."
    ])

    return "\n".join(lines)

# ============================================================
# JSON SERIALIZATION
# ============================================================


def serialize_ad(ad):

    return {
        "user_action": ad["user_action"],
        "advertiser_side": ad["advertiser_side"],
        "merchant_name": ad["merchant_name"],
        "merchant_id": ad["merchant_id"],
        f"price_{FIAT.lower()}_per_{TOKEN.lower()}": (
            str(ad["price"])
            if ad["price"] is not None
            else None
        ),
        f"available_{TOKEN.lower()}": (
            str(ad["available_usdt"])
            if ad["available_usdt"] is not None
            else None
        ),
        f"minimum_order_{FIAT.lower()}": (
            str(ad["minimum_order_ngn"])
            if ad["minimum_order_ngn"] is not None
            else None
        ),
        f"maximum_order_{FIAT.lower()}": (
            str(ad["maximum_order_ngn"])
            if ad["maximum_order_ngn"] is not None
            else None
        ),
        "payment_time_allowed": ad["pay_duration"],
        "certification_present": ad["certification_present"],
        "certification_count": ad["certification_count"],
        "payment_methods": ad["payment_methods"],
        "advertisement_id": ad["advertisement_id"],
        "advertisement_number": ad["advertisement_number"],
        "last_updated": ad["last_updated"],
        "status": ad["status"]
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
        "mode": snapshot["mode"],
        "scan_time": snapshot["scan_time"],
        "source_type": snapshot["source_type"],
        "raw_advertiser_buy": snapshot["raw_buy"],
        "raw_advertiser_sell": snapshot["raw_sell"],
        "buy_usdt": [
            serialize_ad(ad)
            for ad in snapshot["buy"]
        ],
        "sell_usdt": [
            serialize_ad(ad)
            for ad in snapshot["sell"]
        ],
        "fast_release_merchants": [
            serialize_merchant(item)
            for item in snapshot["fast_release_merchants"]
        ]
    }

# ============================================================
# STATE MANAGEMENT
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

        last_scan_time = snapshot["scan_time"]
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


def report_error(message):

    global last_error
    global scanner_status
    global last_scan_time

    with state_lock:

        is_new_error = message != last_error

        last_error = message
        last_scan_time = now_utc()
        scanner_status = "error"

    log.error(
        "Scanner error: %s",
        message
    )

    if is_new_error:

        try:

            telegram_send_long(
                "MATU CLASSIC P2P MONITOR ERROR\n\n"
                + message
            )

        except Exception as exc:

            log.error(
                "Telegram error notification failed: %s",
                exc
            )

# ============================================================
# TELEGRAM REPORT CONTROL
# ============================================================


def should_send_telegram(snapshot):

    global last_telegram_sent_mono
    global last_report_signature

    now_mono = time.monotonic()

    if (
        now_mono - last_telegram_sent_mono
        < TELEGRAM_REPORT_INTERVAL
    ):
        return False

    signature = snapshot_signature(snapshot)

    if (
        ONLY_SEND_ON_CHANGE
        and signature == last_report_signature
    ):
        return False

    last_telegram_sent_mono = now_mono
    last_report_signature = signature

    return True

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
        f"Telegram interval: {TELEGRAM_REPORT_INTERVAL} seconds\n"
        "Live advertisement prices enabled.\n"
        "No trading or payment actions are enabled."
    )

    log.info(
        "MATU Classic P2P monitor started"
    )

    while True:

        cycle_start = time.monotonic()

        try:

            snapshot = make_snapshot()

            update_state(snapshot)

            if should_send_telegram(snapshot):

                telegram_send_long(
                    build_report(snapshot)
                )

            log.info(
                "Scan %s successful | "
                "Buy USDT ads=%s | Sell USDT ads=%s | "
                "Fast merchants=%s",
                scan_count,
                len(snapshot["buy"]),
                len(snapshot["sell"]),
                snapshot["fast_release_count"]
            )

        except Exception as exc:

            report_error(
                f"{type(exc).__name__}: {exc}"
            )

        elapsed = time.monotonic() - cycle_start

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
            f"{type(exc).__name__}: {exc}"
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
        "telegram_report_interval_seconds": TELEGRAM_REPORT_INTERVAL,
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
            and scanner_status == "running"
        )

    return jsonify({
        "web": "alive",
        "scanner_thread_alive": alive,
        "first_successful_scan_completed": (
            last_successful_scan is not None
        ),
        "ready": ready,
        "time": now_utc()
    }), 200 if ready else 503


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
            "telegram_report_interval_seconds": TELEGRAM_REPORT_INTERVAL,
            "scan_count": scan_count,
            "last_scan": last_scan_time,
            "last_successful_scan": last_successful_scan,
            "last_error": last_error,
            "raw_advertiser_buy": raw_buy_count,
            "raw_advertiser_sell": raw_sell_count,
            "user_buy_usdt_ads": certified_buy_count,
            "user_sell_usdt_ads": certified_sell_count,
            "fast_release_merchants": fast_release_merchant_count,
            "cached_fast_release_merchants": len(merchant_cache)
        }), 200


@app.route("/snapshot", methods=["GET"])
def snapshot_route():

    with state_lock:

        if last_snapshot is None:

            return jsonify({
                "status": "waiting",
                "message": "No successful scan completed yet.",
                "last_error": last_error
            }), 503

        data = public_snapshot(last_snapshot)

    return jsonify({
        "status": "success",
        "data": data
    }), 200


@app.route("/markets", methods=["GET"])
def markets():

    return snapshot_route()

# ============================================================
# STARTUP
# IMPORTANT: USE ONE GUNICORN WORKER
# ============================================================


start_scanner()


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False,
        threaded=True
    )
