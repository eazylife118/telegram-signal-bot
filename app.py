import os
import time
import json
import hmac
import base64
import hashlib
import logging
import threading
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from urllib.parse import urlencode
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional

import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET SPOT TRIANGULAR ARBITRAGE SCANNER
# READ ONLY: no order placement, transfers, withdrawals or fund movement.
# ============================================================

APP_NAME = "MATU"
BASE_URL = "https://api.bitget.com"
ASSETS = ["BTC", "ETH", "SOL", "USDT"]
EXPECTED_PAIRS = ["BTCUSDT", "ETHBTC", "ETHUSDT", "SOLBTC", "SOLUSDT"]
START_CAPITAL_USDT = Decimal(os.getenv("START_CAPITAL_USDT", "20"))
SCAN_INTERVAL_SECONDS = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
BOOK_LIMIT = min(1000, max(5, int(os.getenv("BOOK_LIMIT", "100"))))
MAX_BOOK_AGE_MS = int(os.getenv("MAX_BOOK_AGE_MS", "1500"))
FEE_REFRESH_SECONDS = max(60, int(os.getenv("FEE_REFRESH_SECONDS", "300")))
MIN_NET_PROFIT_PCT = Decimal(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800"))
HTTP_TIMEOUT = (5, 12)

API_KEY = os.getenv("BITGET_API_KEY", "").strip()
API_SECRET = os.getenv("BITGET_API_SECRET", "").strip()
API_PASSPHRASE = os.getenv("BITGET_API_PASSPHRASE", "").strip()
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", os.getenv("CHAT_ID", "")).strip()

D = Decimal
ZERO = D("0")
ONE = D("1")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(APP_NAME)

app = Flask(__name__)
session = requests.Session()
session.headers.update({"User-Agent": "MATU-read-only-scanner/1.0"})
stop_event = threading.Event()
scanner_thread = None
state_lock = threading.Lock()

fees: Dict[str, dict] = {}
instruments: Dict[str, dict] = {}
last_alert_at: Dict[str, float] = {}
latest_report = {
    "status": "starting",
    "cycle": 0,
    "last_scan_utc": None,
    "active_pairs": [],
    "routes_tested": 0,
    "profitable_routes": 0,
    "best_opportunity": None,
    "errors": []
}
cycle_number = 0


class MATUError(Exception):
    pass


def dec(value, field="number") -> Decimal:
    try:
        result = D(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise MATUError(f"Invalid {field}: {value!r}")
    if not result.is_finite():
        raise MATUError(f"Non-finite {field}: {value!r}")
    return result


def floor_step(value: Decimal, decimals: int) -> Decimal:
    quantum = D("1").scaleb(-int(decimals))
    return value.quantize(quantum, rounding=ROUND_DOWN)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _signature(timestamp: str, method: str, path: str, query_string: str = "", body: str = "") -> str:
    # Bitget UTA signature: timestamp + method + requestPath + ?query + body
    payload = timestamp + method.upper() + path
    if query_string:
        payload += "?" + query_string
    payload += body
    digest = hmac.new(API_SECRET.encode(), payload.encode(), hashlib.sha256).digest()
    return base64.b64encode(digest).decode()


def api_get(path: str, params: Optional[dict] = None, private: bool = False):
    params = params or {}
    # Encode once; the exact same query string is signed and sent.
    query_string = urlencode(sorted((str(k), str(v)) for k, v in params.items()))
    url = BASE_URL + path + (("?" + query_string) if query_string else "")
    headers = {}
    if private:
        if not (API_KEY and API_SECRET and API_PASSPHRASE):
            raise MATUError("Private read-only API credentials are not configured.")
        timestamp = str(int(time.time() * 1000))
        headers = {
            "ACCESS-KEY": API_KEY,
            "ACCESS-SIGN": _signature(timestamp, "GET", path, query_string),
            "ACCESS-PASSPHRASE": API_PASSPHRASE,
            "ACCESS-TIMESTAMP": timestamp,
            "locale": "en-US",
            "Content-Type": "application/json"
        }
    response = session.get(url, headers=headers, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or str(payload.get("code")) != "00000":
        raise MATUError(f"Bitget API error on {path}: {payload}")
    return payload.get("data")


def load_instruments():
    data = api_get("/api/v3/market/instruments", {"category": "SPOT"})
    if not isinstance(data, list):
        raise MATUError("Bitget instruments response was not a list.")
    loaded = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol", "")).upper()
        if symbol not in EXPECTED_PAIRS:
            continue
        if str(row.get("category", "SPOT")).upper() != "SPOT":
            continue
        if str(row.get("status", "")).lower() != "online":
            log.warning("%s excluded: status=%s", symbol, row.get("status"))
            continue
        base = str(row.get("baseCoin", "")).upper()
        quote = str(row.get("quoteCoin", "")).upper()
        if not base or not quote or base + quote != symbol:
            log.warning("%s excluded: invalid base/quote metadata", symbol)
            continue
        # Spot instruments expose minOrderAmount in quote coin. The
        # quantity/price precision values are used for conservative rounding.
        loaded[symbol] = {
            "symbol": symbol,
            "base": base,
            "quote": quote,
            "price_precision": int(row.get("pricePrecision", 8)),
            "quantity_precision": int(row.get("quantityPrecision", 8)),
            "quote_precision": int(row.get("quotePrecision", 8)),
            "min_order_amount": dec(row.get("minOrderAmount", "0"), "minOrderAmount"),
            "status": str(row.get("status", ""))
        }
    missing = sorted(set(EXPECTED_PAIRS) - set(loaded))
    if missing:
        log.warning("Expected pairs not active/available: %s", ", ".join(missing))
    if not loaded:
        raise MATUError("No configured Spot instruments were verified.")
    return loaded


def refresh_fees():
    # Account-specific fee rates. Never substitute a public/default fee.
    data = api_get("/api/v3/account/all-fee-rate", {"category": "SPOT"}, private=True)
    if not isinstance(data, list):
        raise MATUError("Account fee endpoint did not return a list.")
    now = time.time()
    fresh = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol", "")).upper()
        if symbol not in instruments:
            continue
        maker = dec(row.get("makerFeeRate"), f"{symbol} maker fee")
        taker = dec(row.get("takerFeeRate"), f"{symbol} taker fee")
        # Negative/rebate and implausibly high rates are rejected for this
        # conservative taker-only simulator; do not silently normalize.
        if maker < ZERO or taker < ZERO or maker >= D("0.05") or taker >= D("0.05"):
            raise MATUError(f"Rejected suspicious account fee rate for {symbol}: maker={maker}, taker={taker}")
        fresh[symbol] = {"maker": maker, "taker": taker, "verified_at": now}
    missing = sorted(set(instruments) - set(fresh))
    if missing:
        raise MATUError("Account-specific taker fee missing for: " + ", ".join(missing))
    return fresh


def get_orderbook(symbol: str):
    data = api_get("/api/v3/market/orderbook", {
        "category": "SPOT", "symbol": symbol, "limit": str(BOOK_LIMIT)
    })
    if not isinstance(data, dict):
        raise MATUError(f"{symbol}: malformed order book response")
    ts = int(data.get("ts", "0"))
    age = int(time.time() * 1000) - ts
    if ts <= 0 or age < -1000 or age > MAX_BOOK_AGE_MS:
        raise MATUError(f"{symbol}: stale/future order book (age {age} ms)")
    asks_raw, bids_raw = data.get("a"), data.get("b")
    if not isinstance(asks_raw, list) or not isinstance(bids_raw, list) or not asks_raw or not bids_raw:
        raise MATUError(f"{symbol}: empty/malformed bids or asks")
    asks, bids = [], []
    for target, source in ((asks, asks_raw), (bids, bids_raw)):
        for level in source:
            if not isinstance(level, (list, tuple)) or len(level) < 2:
                raise MATUError(f"{symbol}: malformed order book level")
            price, qty = dec(level[0], "book price"), dec(level[1], "book quantity")
            if price <= ZERO or qty <= ZERO:
                raise MATUError(f"{symbol}: non-positive book price/quantity")
            target.append((price, qty))
    if asks != sorted(asks, key=lambda x: x[0]):
        raise MATUError(f"{symbol}: asks are not ascending")
    if bids != sorted(bids, key=lambda x: x[0], reverse=True):
        raise MATUError(f"{symbol}: bids are not descending")
    if bids[0][0] >= asks[0][0]:
        raise MATUError(f"{symbol}: crossed/locked order book")
    return {"asks": asks, "bids": bids, "ts": ts, "age_ms": age}


def simulate_conversion(from_asset: str, to_asset: str, amount_in: Decimal,
                        book: dict, instrument: dict, taker_fee: Decimal):
    """Simulate a taker conversion across visible book depth.
    Fee is conservatively charged in the received asset.
    """
    base, quote = instrument["base"], instrument["quote"]
    qty_precision = instrument["quantity_precision"]
    quote_precision = instrument["quote_precision"]
    min_quote = instrument["min_order_amount"]

    if from_asset == quote and to_asset == base:
        # Spend quote to buy base, walking asks.
        remaining_quote = amount_in
        gross_base = ZERO
        spent_quote = ZERO
        for price, available_base in book["asks"]:
            level_quote = price * available_base
            take_quote = min(remaining_quote, level_quote)
            if take_quote <= ZERO:
                continue
            take_base = take_quote / price
            gross_base += take_base
            spent_quote += take_quote
            remaining_quote -= take_quote
            if remaining_quote <= D("1e-18"):
                break
        if remaining_quote > max(D("1e-12"), amount_in * D("1e-10")):
            raise MATUError(f"{instrument['symbol']}: insufficient ask depth for {amount_in} {quote}")
        executed_base = floor_step(gross_base, qty_precision)
        if executed_base <= ZERO:
            raise MATUError(f"{instrument['symbol']}: quantity rounds to zero")
        if spent_quote < min_quote:
            raise MATUError(f"{instrument['symbol']}: trade value below minimum {min_quote} {quote}")
        fee = executed_base * taker_fee
        received = max(ZERO, executed_base - fee)
        # VWAP and slippage vs best ask.
        vwap = spent_quote / gross_base if gross_base else ZERO
        best = book["asks"][0][0]
        slippage_pct = ((vwap / best) - ONE) * D("100")
        rounding_loss = gross_base - executed_base
        return {
            "from": from_asset, "to": to_asset, "symbol": instrument["symbol"],
            "side": "buy", "input": amount_in, "gross_received": gross_base,
            "fee": fee, "fee_asset": to_asset, "output": received,
            "vwap": vwap, "slippage_pct": slippage_pct,
            "rounding_loss": rounding_loss, "book_age_ms": book["age_ms"],
            "quote_value": spent_quote
        }

    if from_asset == base and to_asset == quote:
        # Sell base into bids.
        sell_qty = floor_step(amount_in, qty_precision)
        if sell_qty <= ZERO:
            raise MATUError(f"{instrument['symbol']}: sell quantity rounds to zero")
        remaining = sell_qty
        gross_quote = ZERO
        sold_base = ZERO
        for price, available_base in book["bids"]:
            take_base = min(remaining, available_base)
            if take_base <= ZERO:
                continue
            gross_quote += take_base * price
            sold_base += take_base
            remaining -= take_base
            if remaining <= D("1e-18"):
                break
        if remaining > max(D("1e-12"), sell_qty * D("1e-10")):
            raise MATUError(f"{instrument['symbol']}: insufficient bid depth for {sell_qty} {base}")
        if gross_quote < min_quote:
            raise MATUError(f"{instrument['symbol']}: trade value below minimum {min_quote} {quote}")
        fee = gross_quote * taker_fee
        received = max(ZERO, gross_quote - fee)
        vwap = gross_quote / sold_base if sold_base else ZERO
        best = book["bids"][0][0]
        slippage_pct = ((best / vwap) - ONE) * D("100") if vwap else ZERO
        rounding_loss = amount_in - sell_qty
        return {
            "from": from_asset, "to": to_asset, "symbol": instrument["symbol"],
            "side": "sell", "input": amount_in, "gross_received": gross_quote,
            "fee": fee, "fee_asset": to_asset, "output": received,
            "vwap": vwap, "slippage_pct": slippage_pct,
            "rounding_loss": rounding_loss, "book_age_ms": book["age_ms"],
            "quote_value": gross_quote
        }

    raise MATUError(f"No valid conversion direction {from_asset}->{to_asset} on {instrument['symbol']}")


def build_routes():
    # Directed 3-cycles from the configured five verified pair graph.
    graph = {asset: set() for asset in ASSETS}
    pair_for = {}
    for symbol, inst in instruments.items():
        a, b = inst["base"], inst["quote"]
        graph[a].add(b)
        graph[b].add(a)
        pair_for[frozenset((a, b))] = symbol
    routes = set()
    for a in ASSETS:
        for b in graph.get(a, set()):
            for c in graph.get(b, set()):
                if c == a or c == b or a not in graph.get(c, set()):
                    continue
                route = (a, b, c, a)
                # Keep directed route distinct; set removes duplicates.
                routes.add(route)
    return sorted(routes)


def approximate_usdt_value(asset: str, books: dict) -> Decimal:
    if asset == "USDT":
        return ONE
    # Use direct pair to USDT if present, with conservative executable side.
    direct = asset + "USDT"
    reverse = "USDT" + asset
    if direct in books:
        return books[direct]["bids"][0][0]
    if reverse in books:
        return ONE / books[reverse]["asks"][0][0]
    raise MATUError(f"No direct USDT valuation available for {asset}")


def route_start_amount(asset: str, books: dict) -> Decimal:
    return START_CAPITAL_USDT / approximate_usdt_value(asset, books)


def evaluate_route(route: Tuple[str, str, str, str], books: dict):
    start_asset = route[0]
    amount = route_start_amount(start_asset, books)
    starting_amount = amount
    legs = []
    for i in range(3):
        src, dst = route[i], route[i + 1]
        symbol = src + dst if src + dst in instruments else dst + src
        if symbol not in instruments or symbol not in books:
            raise MATUError(f"Missing verified market for {src}->{dst}")
        inst = instruments[symbol]
        fee_row = fees.get(symbol)
        if not fee_row:
            raise MATUError(f"No verified account fee for {symbol}")
        result = simulate_conversion(src, dst, amount, books[symbol], inst, fee_row["taker"])
        legs.append(result)
        amount = result["output"]
    profit = amount - starting_amount
    profit_pct = (profit / starting_amount) * D("100") if starting_amount else ZERO
    profit_usdt = profit * approximate_usdt_value(start_asset, books)
    return {
        "route": " -> ".join(route),
        "start_asset": start_asset,
        "start_amount": starting_amount,
        "final_amount": amount,
        "profit_asset": profit,
        "profit_pct": profit_pct,
        "profit_usdt": profit_usdt,
        "legs": legs,
        "total_slippage_pct": sum((x["slippage_pct"] for x in legs), ZERO),
        "total_rounding_loss": sum((x["rounding_loss"] for x in legs), ZERO)
    }


def telegram_send(message: str):
    if not (BOT_TOKEN and CHAT_ID):
        return False
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    response = session.post(url, json={
        "chat_id": CHAT_ID, "text": message, "disable_web_page_preview": True
    }, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise MATUError(f"Telegram API rejected message: {data}")
    return True


def format_opportunity(item: dict) -> str:
    lines = [
        "MATU - BITGET SPOT TRIANGULAR OPPORTUNITY",
        f"UTC: {utc_now()}",
        f"Route: {item['route']}",
        f"Starting capital: {item['start_amount']:.10f} {item['start_asset']} (~{START_CAPITAL_USDT} USDT)",
        f"Estimated final: {item['final_amount']:.10f} {item['start_asset']}",
        f"Estimated net profit: {item['profit_asset']:.10f} {item['start_asset']}",
        f"Estimated return: {item['profit_pct']:.5f}%",
        f"Estimated profit value: {item['profit_usdt']:.8f} USDT",
        f"Total book slippage: {item['total_slippage_pct']:.5f}%",
        f"Rounding loss (sum of leg units): {item['total_rounding_loss']}",
        "READ-ONLY SIMULATION - NO ORDERS OR FUND MOVEMENT"
    ]
    for n, leg in enumerate(item["legs"], 1):
        lines.append(
            f"Leg {n}: {leg['from']}->{leg['to']} | {leg['symbol']} | "
            f"{leg['side']} | fee={leg['fee']:.12g} {leg['fee_asset']} "
            f"(rate={fees[leg['symbol']]['taker']}) | output={leg['output']:.12g} "
            f"| VWAP={leg['vwap']:.12g} | slip={leg['slippage_pct']:.5f}% "
            f"| bookAge={leg['book_age_ms']}ms"
        )
    return "\n".join(lines)


def scan_once():
    global cycle_number, fees, instruments, latest_report
    cycle_number += 1
    errors = []
    instruments = load_instruments()

    # Require every configured active pair to have its own account fee.
    now = time.time()
    if not fees or any(now - row["verified_at"] > FEE_REFRESH_SECONDS for row in fees.values()) or set(fees) != set(instruments):
        fees = refresh_fees()

    books = {}
    for symbol in instruments:
        books[symbol] = get_orderbook(symbol)

    routes = build_routes()
    results = []
    for route in routes:
        try:
            results.append(evaluate_route(route, books))
        except Exception as exc:
            errors.append(f"{' -> '.join(route)}: {exc}")

    results.sort(key=lambda x: x["profit_pct"], reverse=True)
    profitable = [x for x in results if x["profit_pct"] >= MIN_NET_PROFIT_PCT]
    best = profitable[0] if profitable else None

    report = {
        "status": "running",
        "cycle": cycle_number,
        "last_scan_utc": utc_now(),
        "active_pairs": sorted(instruments.keys()),
        "verified_fee_pairs": sorted(fees.keys()),
        "verified_fee_count": len(fees),
        "triangles_discovered": len(routes) // 6 if routes else 0,
        "directed_routes_tested": len(routes),
        "routes_tested": len(results),
        "profitable_routes": len(profitable),
        "best_opportunity": None,
        "errors": errors[:20],
        "read_only": True
    }
    if best:
        report["best_opportunity"] = {
            "route": best["route"],
            "profit_pct": str(best["profit_pct"]),
            "profit_usdt": str(best["profit_usdt"]),
            "start_amount": str(best["start_amount"]),
            "final_amount": str(best["final_amount"])
        }
        key = best["route"]
        last = last_alert_at.get(key, 0)
        if time.time() - last >= ALERT_COOLDOWN_SECONDS:
            try:
                telegram_send(format_opportunity(best))
                last_alert_at[key] = time.time()
                log.info("Best opportunity alert sent: %s | %.5f%%", key, best["profit_pct"])
            except Exception as exc:
                log.exception("Telegram alert failed: %s", exc)
                report["errors"].append(f"Telegram: {exc}")
    with state_lock:
        latest_report = report

    log.info(
        "Cycle %s | pairs=%s | routes=%s | profitable=%s | best=%s",
        cycle_number, len(instruments), len(routes), len(profitable),
        (f"{best['route']} {best['profit_pct']:.5f}%" if best else "none")
    )
    return report


def scanner_loop():
    global latest_report
    log.info("MATU Bitget Spot triangular scanner starting.")
    log.info("Assets=%s | capital=%s USDT equivalent | interval=%ss", ASSETS, START_CAPITAL_USDT, SCAN_INTERVAL_SECONDS)
    log.info("Read-only mode: no order placement or fund movement.")
    while not stop_event.is_set():
        started = time.time()
        try:
            scan_once()
        except Exception as exc:
            log.exception("Scanner cycle failed: %s", exc)
            with state_lock:
                latest_report = {
                    **latest_report,
                    "status": "error",
                    "last_scan_utc": utc_now(),
                    "errors": [str(exc)]
                }
        elapsed = time.time() - started
        stop_event.wait(max(0, SCAN_INTERVAL_SECONDS - elapsed))


@app.get("/")
def home():
    with state_lock:
        snapshot = dict(latest_report)
    return jsonify({
        "app": APP_NAME,
        "message": "MATU Bitget Spot triangular scanner is running",
        "mode": "READ_ONLY - no orders or fund movement",
        "scan_interval_seconds": SCAN_INTERVAL_SECONDS,
        "report": snapshot
    })


@app.get("/ping")
def ping():
    return jsonify({"ok": True, "app": APP_NAME, "utc": utc_now()})


@app.get("/health")
def health():
    with state_lock:
        status = latest_report.get("status", "starting")
    return jsonify({"ok": status in ("running", "starting"), "status": status, "utc": utc_now()})


def start_scanner():
    global scanner_thread
    if scanner_thread and scanner_thread.is_alive():
        return
    scanner_thread = threading.Thread(target=scanner_loop, name="matu-scanner", daemon=True)
    scanner_thread.start()


# Start on module import as well as direct execution, so Render/Gunicorn
# deployments that import "app:app" also start the background scanner.
start_scanner()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
