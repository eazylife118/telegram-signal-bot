
import os
import time
import hmac
import base64
import hashlib
import requests

from decimal import Decimal
from urllib.parse import urlencode, quote
from datetime import datetime, timezone, timedelta

# ==========================================
# MATU BITGET CLASSIC P2P LIVE PRICE MONITOR
# READ ONLY - NO TRADING
# ==========================================

BASE_URL = "https://api.bitget.com"
ENDPOINT = "/api/v2/p2p/advList"

TOKEN = "USDT"
FIAT = "NGN"

SCAN_INTERVAL = 5
REQUEST_TIMEOUT = 15
PAGE_LIMIT = 20

API_KEY = os.getenv("BITGET_API_KEY", "").strip()
API_SECRET = os.getenv("BITGET_API_SECRET", "").strip()
API_PASSPHRASE = os.getenv("BITGET_API_PASSPHRASE", "").strip()

session = requests.Session()


def sign_request(timestamp, method, path):

    message = timestamp + method + path

    digest = hmac.new(
        API_SECRET.encode(),
        message.encode(),
        hashlib.sha256
    ).digest()

    return base64.b64encode(digest).decode()


def bitget_get(params):

    query = urlencode(
        sorted(params.items()),
        quote_via=quote,
        safe=""
    )

    path = ENDPOINT + "?" + query

    timestamp = str(int(time.time() * 1000))

    headers = {
        "ACCESS-KEY": API_KEY,
        "ACCESS-SIGN": sign_request(
            timestamp, "GET", path
        ),
        "ACCESS-TIMESTAMP": timestamp,
        "ACCESS-PASSPHRASE": API_PASSPHRASE,
        "Content-Type": "application/json",
        "locale": "en-US"
    }

    response = session.get(
        BASE_URL + path,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    if str(result.get("code")) != "00000":
        raise RuntimeError(
            f"Bitget error: {result}"
        )

    return result.get("data", {})


def fetch_live_ads(side):

    now = int(time.time() * 1000)

    start = int(
        (
            datetime.now(timezone.utc)
            - timedelta(days=90)
        ).timestamp() * 1000
    )

    params = {
        "startTime": str(start),
        "endTime": str(now),
        "status": "online",
        "side": side,
        "coin": TOKEN,
        "fiat": FIAT,
        "limit": str(PAGE_LIMIT),
        "language": "en-US",
        "orderBy": "price",
        "sourceType": "competitior"
    }

    data = bitget_get(params)

    ads = data.get("advList", [])

    if not isinstance(ads, list):
        raise RuntimeError("Invalid advertisement response")

    live = []

    for ad in ads:

        if not isinstance(ad, dict):
            continue

        if ad.get("status") != "online":
            continue

        if str(ad.get("hide", "no")).lower() == "yes":
            continue

        price = Decimal(str(ad.get("price", "0")))

        if price <= 0:
            continue

        live.append({
            "side": side,
            "price": price,
            "adv_id": ad.get("advId"),
            "adv_no": ad.get("advNo"),
            "minimum": ad.get("minTradeAmount"),
            "maximum": ad.get("maxTradeAmount"),
            "updated": ad.get("utime"),
            "payment_methods": [
                item.get("paymentMethod")
                for item in ad.get("paymentMethodList", [])
                if isinstance(item, dict)
            ]
        })

    return live


def display_ads(title, ads):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    if not ads:
        print("No live advertisements returned by Bitget.")
        return

    for index, ad in enumerate(ads, 1):

        print(f"\n{index}. PRICE: NGN {ad['price']:,.2f}")
        print(f"Advertisement ID: {ad['adv_id']}")
        print(f"Advertisement number: {ad['adv_no']}")
        print(f"Minimum order: NGN {ad['minimum']}")
        print(f"Maximum order: NGN {ad['maximum']}")
        print(f"Last update: {ad['updated']}")
        print(
            "Payment methods: "
            + ", ".join(ad["payment_methods"])
        )


def scan():

    buy_ads = fetch_live_ads("buy")
    sell_ads = fetch_live_ads("sell")

    # Best prices first.
    buy_ads.sort(
        key=lambda x: x["price"],
        reverse=True
    )

    sell_ads.sort(
        key=lambda x: x["price"]
    )

    print("\n\nMATU BITGET P2P LIVE PRICE MONITOR")
    print("Market: USDT/NGN")
    print("Account: CLASSIC")
    print("Mode: READ ONLY")
    print("Source: Bitget P2P advertisement API")
    print(
        "Time:",
        datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    )

    display_ads(
        "TOP BUY ADVERTISEMENTS",
        buy_ads
    )

    display_ads(
        "TOP SELL ADVERTISEMENTS",
        sell_ads
    )

    print("\n" + "=" * 65)
    print("LIVE SCAN COMPLETED")
    print(f"Buy advertisements: {len(buy_ads)}")
    print(f"Sell advertisements: {len(sell_ads)}")
    print("=" * 65)


def main():

    if not all([
        API_KEY,
        API_SECRET,
        API_PASSPHRASE
    ]):
        raise RuntimeError(
            "Missing Bitget API credentials."
        )

    print("MATU LIVE PRICE SCANNER STARTED")
    print("Scanning Bitget P2P every 5 seconds.")

    while True:

        started = time.monotonic()

        try:
            scan()

        except Exception as error:
            print("\nBITGET LIVE DATA ERROR")
            print(str(error))
            print("No estimated prices will be displayed.")

        elapsed = time.monotonic() - started

        time.sleep(
            max(0, SCAN_INTERVAL - elapsed)
        )


if __name__ == "__main__":
    main()
