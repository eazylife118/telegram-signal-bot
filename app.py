
import os
import time
import hmac
import base64
import hashlib
import logging
import threading
from datetime import datetime, timezone
from urllib.parse import urlencode

import requests
import ccxt
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET ONLY
# STAGE 1: BTC/USDT LIVE MARKET DATA
# STAGE 2: ACTUAL MAKER AND TAKER FEES
# READ ONLY - NO ORDER EXECUTION
# ============================================================

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("MATU")

# ---------------- CONFIGURATION ----------------

SYMBOL = "BTC/USDT"
BITGET_SYMBOL = "BTCUSDT"

SCAN_INTERVAL = 5
FEE_REFRESH_INTERVAL = 600
ORDER_BOOK_LIMIT = 20

API_KEY = os.getenv("BITGET_API_KEY", "").strip()
SECRET_KEY = os.getenv("BITGET_SECRET_KEY", "").strip()
PASSPHRASE = os.getenv("BITGET_PASSPHRASE", "").strip()

BASE_URL = "https://api.bitget.com"
FEE_ENDPOINT = "/api/v3/account/fee-rate"

# ---------------- SHARED DATA ----------------

data_lock = threading.Lock()

state = {
    "exchange": "Bitget",
    "mode": "READ_ONLY",
    "symbol": SYMBOL,
    "status": "STARTING",
    "last_update": None,
    "market": {},
    "order_book": {},
    "actual_fees": {
        "status": "NOT_FETCHED",
        "maker_rate": None,
        "taker_rate": None,
        "maker_percent": None,
        "taker_percent": None,
        "last_updated": None,
        "error": None
    },
    "errors": []
}

exchange = ccxt.bitget({
    "enableRateLimit": True,
    "timeout": 15000,
    "options": {
        "defaultType": "spot"
    }
})

session = requests.Session()

# ---------------- HELPERS ----------------

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def update_state(section, values):
    with data_lock:
        state[section].update(values)


# ---------------- STAGE 1 ----------------

def initialize_market():
    log.info("Loading Bitget spot markets...")

    markets = exchange.load_markets()

    if SYMBOL not in markets:
        raise RuntimeError(
            "BTC/USDT spot market not found on Bitget"
        )

    market = markets[SYMBOL]

    if not market.get("spot"):
        raise RuntimeError("BTC/USDT is not a spot market")

    if not market.get("active", True):
        raise RuntimeError("BTC/USDT market is not active")

    log.info("BTC/USDT spot market confirmed")


def fetch_market_data():

    ticker = exchange.fetch_ticker(SYMBOL)

    orderbook = exchange.fetch_order_book(
        SYMBOL,
        limit=ORDER_BOOK_LIMIT
    )

    bids = orderbook.get("bids", [])
    asks = orderbook.get("asks", [])

    if not bids or not asks:
        raise RuntimeError("Incomplete order book")

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])

    if best_bid <= 0 or best_ask <= 0:
        raise RuntimeError("Invalid bid or ask price")

    bid_liquidity = sum(
        float(price) * float(amount)
        for price, amount in bids
    )

    ask_liquidity = sum(
        float(price) * float(amount)
        for price, amount in asks
    )

    spread = best_ask - best_bid

    spread_percent = (
        spread / best_ask * 100
        if best_ask else None
    )

    market_data = {
        "last_price": ticker.get("last"),
        "bid": best_bid,
        "ask": best_ask,
        "high_24h": ticker.get("high"),
        "low_24h": ticker.get("low"),
        "volume_24h": ticker.get("baseVolume"),
        "quote_volume_24h": ticker.get("quoteVolume"),
        "spread": spread,
        "spread_percent": spread_percent,
        "timestamp": utc_now()
    }

    orderbook_data = {
        "bids": bids,
        "asks": asks,
        "bid_liquidity_usdt": bid_liquidity,
        "ask_liquidity_usdt": ask_liquidity,
        "levels_requested": ORDER_BOOK_LIMIT,
        "levels_received_bids": len(bids),
        "levels_received_asks": len(asks),
        "timestamp": utc_now()
    }

    with data_lock:
        state["market"] = market_data
        state["order_book"] = orderbook_data
        state["last_update"] = utc_now()
        state["status"] = "RUNNING"

    log.info(
        "BTC/USDT | Bid: %s | Ask: %s | Spread: %.6f%%",
        best_bid,
        best_ask,
        spread_percent
    )


# ---------------- STAGE 2 ----------------

def get_actual_bitget_fees():

    if not all([API_KEY, SECRET_KEY, PASSPHRASE]):
        raise RuntimeError(
            "Missing Bitget API credentials"
        )

    timestamp = str(int(time.time() * 1000))

    params = {
        "category": "SPOT",
        "symbol": BITGET_SYMBOL
    }

    query_string = urlencode(sorted(params.items()))

    request_path = FEE_ENDPOINT + "?" + query_string

    message = (
        timestamp
        + "GET"
        + request_path
    )

    signature = base64.b64encode(
        hmac.new(
            SECRET_KEY.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256
        ).digest()
    ).decode("utf-8")

    headers = {
        "ACCESS-KEY": API_KEY,
        "ACCESS-SIGN": signature,
        "ACCESS-PASSPHRASE": PASSPHRASE,
        "ACCESS-TIMESTAMP": timestamp,
        "locale": "en-US",
        "Content-Type": "application/json"
    }

    response = session.get(
        BASE_URL + request_path,
        headers=headers,
        timeout=15
    )

    response.raise_for_status()

    result = response.json()

    if result.get("code") != "00000":
        raise RuntimeError(
            "Bitget fee API error: "
            + str(result.get("msg"))
        )

    fee_data = result.get("data")

    if not isinstance(fee_data, dict):
        raise RuntimeError(
            "Unexpected Bitget fee response"
        )

    maker = float(fee_data["makerFeeRate"])
    taker = float(fee_data["takerFeeRate"])

    if maker < 0 or taker < 0:
        raise RuntimeError("Invalid fee rate returned")

    if maker > 1 or taker > 1:
        raise RuntimeError("Invalid fee rate units")

    update_state("actual_fees", {
        "status": "CONFIRMED",
        "maker_rate": maker,
        "taker_rate": taker,
        "maker_percent": maker * 100,
        "taker_percent": taker * 100,
        "last_updated": utc_now(),
        "error": None
    })

    log.info(
        "ACTUAL BITGET FEES | Maker: %.6f%% | Taker: %.6f%%",
        maker * 100,
        taker * 100
    )


# ---------------- BACKGROUND SCANNER ----------------

def scanner():

    log.info("MATU Bitget scanner started")

    try:
        initialize_market()

    except Exception as error:
        log.exception("Market initialization failed")

        with data_lock:
            state["status"] = "INITIALIZATION_FAILED"
            state["errors"].append(str(error))

        return

    last_fee_attempt = 0

    while True:

        try:
            fetch_market_data()

        except Exception as error:
            log.error("Market scan error: %s", error)

            with data_lock:
                state["errors"].append(str(error))
                state["status"] = "MARKET_DATA_ERROR"

        now = time.time()

        if now - last_fee_attempt >= FEE_REFRESH_INTERVAL:

            last_fee_attempt = now

            try:
                get_actual_bitget_fees()

            except Exception as error:
                log.error("Actual fee retrieval failed: %s", error)

                update_state("actual_fees", {
                    "status": "UNAVAILABLE",
                    "error": str(error)
                })

        time.sleep(SCAN_INTERVAL)


# ---------------- FLASK ROUTES ----------------

@app.route("/")
def home():
    return jsonify({
        "bot": "MATU",
        "exchange": "Bitget",
        "symbol": SYMBOL,
        "stages": [
            "Live spot market data",
            "Actual trading fee retrieval"
        ],
        "mode": "READ_ONLY",
        "status": "ACTIVE"
    })


@app.route("/ping")
def ping():
    return jsonify({
        "status": "OK",
        "bot": "MATU"
    })


@app.route("/status")
def status():
    with data_lock:
        return jsonify(state)


@app.route("/fees")
def fees():
    with data_lock:
        return jsonify(state["actual_fees"])


@app.route("/market")
def market():
    with data_lock:
        return jsonify({
            "symbol": SYMBOL,
            "market": state["market"],
            "order_book": state["order_book"]
        })


# ---------------- STARTUP ----------------

scanner_thread = threading.Thread(
    target=scanner,
    daemon=True,
    name="MATU-Bitget-Scanner"
)

scanner_thread.start()


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 10000)),
        threaded=True
    )
