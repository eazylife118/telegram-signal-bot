import os
import time
import math
import logging
import threading
import base64
import hashlib
import hmac
from urllib.parse import urlencode
from datetime import datetime, timezone
from itertools import combinations, permutations

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET SPOT TRIANGULAR ARBITRAGE VALIDATION ENGINE
# Initial validation universe: USDT, BTC, ETH, SOL
# READ-ONLY: no create_order, cancel_order, transfer or withdrawal calls.
# ============================================================

APP_NAME = "MATU"
ASSETS = {"USDT", "BTC", "ETH", "SOL"}
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
START_CAPITAL_USDT = max(1.0, float(os.getenv("START_CAPITAL_USDT", "20")))
ORDER_BOOK_LIMIT = max(10, min(100, int(os.getenv("ORDER_BOOK_LIMIT", "20"))))
MAX_DATA_AGE_SECONDS = max(1.0, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_DEPTH_SLIPPAGE_PCT = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.5")))
MAX_ROUNDING_LOSS_PCT = max(0.001, float(os.getenv("MAX_ROUNDING_LOSS_PCT", "0.05")))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
FEE_REFRESH_SECONDS = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY_SECONDS = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))
ALERT_COOLDOWN_SECONDS = max(60, int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800")))
PORT = int(os.getenv("PORT", "10000"))
BITGET_API_BASE = "https://api.bitget.com"
BITGET_FEE_RATE_PATH = "/api/v3/account/fee-rate"
# User confirmed BGB fee deduction is disabled. MATU models normal spot fees only.
BGB_FEE_DEDUCTION_ENABLED = False

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(APP_NAME)
app = Flask(__name__)
state_lock = threading.RLock()
scan_lock = threading.Lock()
stop_event = threading.Event()
scanner_thread = None

state = {
    "app": APP_NAME,
    "mode": "READ-ONLY",
    "running": False,
    "cycle": 0,
    "last_scan_utc": None,
    "assets": sorted(ASSETS),
    "markets": {},
    "routes": [],
    "fee_status": {},
    "triangles_discovered": 0,
    "directed_routes_discovered": 0,
    "best_opportunity": None,
    "last_error": None,
    "last_alert_utc": None,
}

exchange = None
market_symbols = set()
ROUTES = []
fees = {}
fee_status = {}
last_fee_refresh = 0.0
last_alert_at = 0.0
last_alert_fingerprint = None
telegram_session = requests.Session()

# Market graph built from Bitget's loaded active Spot markets.
# Pair lookup is direction-independent: a Spot market BASE/QUOTE can be
# used to sell BASE for QUOTE or buy BASE using QUOTE.
PAIR_TO_SYMBOL = {}


def load_markets():
    """Load Bitget Spot markets and construct only real three-pair triangles."""
    global market_symbols, ROUTES, PAIR_TO_SYMBOL

    loaded = exchange.load_markets(reload=True)
    pair_map = {}
    eligible = set()

    for symbol, market in loaded.items():
        if not market or market.get("active") is False:
            continue
        if market.get("spot") is not True:
            continue
        base, quote = market.get("base"), market.get("quote")
        if not base or not quote or base == quote:
            continue
        if base not in ASSETS or quote not in ASSETS:
            continue
        pair_map[(base, quote)] = symbol
        eligible.add(symbol)

    PAIR_TO_SYMBOL = pair_map
    market_symbols = eligible

    routes = set()
    for a, b, c in combinations(sorted(ASSETS), 3):
        pairs = ((a, b), (a, c), (b, c))
        if all(pair in pair_map or (pair[1], pair[0]) in pair_map for pair in pairs):
            for route in permutations((a, b, c)):
                routes.add(tuple(route) + (route[0],))

    ROUTES = sorted(routes)
    if not ROUTES:
        raise RuntimeError(
            "No complete triangular routes found in the selected Spot asset universe; "
            f"eligible markets={sorted(eligible)}"
        )

    log.info(
        "Spot markets loaded | eligible=%d | triangles=%d | directed_routes=%d | markets=%s",
        len(market_symbols), len(ROUTES) // 6, len(ROUTES), sorted(market_symbols),
    )
    with state_lock:
        state["markets"] = {s: {"status": "LOADED"} for s in sorted(market_symbols)}
        state["triangles_discovered"] = len(ROUTES) // 6
        state["directed_routes_discovered"] = len(ROUTES)


def symbol_for_conversion(source, target):
    """Return the real listed Spot symbol supporting either conversion direction."""
    return PAIR_TO_SYMBOL.get((source, target)) or PAIR_TO_SYMBOL.get((target, source))


def required_route_symbols():
    """Unique Spot symbols required by every leg of every discovered route."""
    symbols = set()
    for route in ROUTES:
        for source, target in zip(route, route[1:]):
            symbol = symbol_for_conversion(source, target)
            if symbol:
                symbols.add(symbol)
    return sorted(symbols)


def valuation_symbols():
    """Direct asset/USDT markets used only to value starting capital."""
    return sorted({
        symbol for asset in ASSETS if asset != "USDT"
        for symbol in [symbol_for_conversion(asset, "USDT")] if symbol
    })


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def log_error(message):
    with state_lock:
        state["last_error"] = str(message)


def send_telegram(message):
    token = os.getenv("BOT_TOKEN", "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not token or not chat_id:
        log.info("Telegram not configured; alert not sent.")
        return False
    try:
        response = telegram_session.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message, "disable_web_page_preview": True},
            timeout=12,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError("Telegram did not confirm delivery")
        return True
    except Exception as exc:
        log.warning("Telegram send failed: %s", exc)
        return False


def bitget_credentials():
    key = os.getenv("BITGET_API_KEY", "").strip()
    secret = os.getenv("BITGET_SECRET", "").strip()
    passphrase = (os.getenv("BITGET_PASSPHRASE") or os.getenv("BITGET_PASSWORD") or "").strip()
    return key, secret, passphrase


def create_exchange():
    key, secret, passphrase = bitget_credentials()
    config = {
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "spot"},
    }
    if key and secret and passphrase:
        config.update({"apiKey": key, "secret": secret, "password": passphrase})
        log.info("Bitget read-only credentials found; account-specific Spot fee lookup enabled.")
    else:
        log.warning("Bitget API credentials missing/incomplete. Account fees remain UNVERIFIED; routes will be rejected.")
    return ccxt.bitget(config)


def bitget_account_taker_fee(symbol):
    """Fetch the account-specific Bitget UTA Spot taker fee using a signed READ request."""
    key, secret, passphrase = bitget_credentials()
    if not (key and secret and passphrase):
        raise ValueError("Missing BITGET_API_KEY, BITGET_SECRET or BITGET_PASSPHRASE")
    if BGB_FEE_DEDUCTION_ENABLED:
        raise ValueError("BGB fee deduction must remain disabled for this normal-fee model")

    market = exchange.market(symbol)
    market_id = market.get("id")
    if not market_id:
        raise ValueError(f"Bitget market ID unavailable for {symbol}")

    query = urlencode([("category", "SPOT"), ("symbol", market_id)])
    request_path = f"{BITGET_FEE_RATE_PATH}?{query}"
    timestamp = str(int(time.time() * 1000))
    prehash = timestamp + "GET" + request_path
    digest = hmac.new(secret.encode("utf-8"), prehash.encode("utf-8"), hashlib.sha256).digest()
    signature = base64.b64encode(digest).decode("utf-8")
    headers = {
        "ACCESS-KEY": key,
        "ACCESS-SIGN": signature,
        "ACCESS-PASSPHRASE": passphrase,
        "ACCESS-TIMESTAMP": timestamp,
        "Content-Type": "application/json",
        "locale": "en-US",
    }
    response = requests.get(
        BITGET_API_BASE + request_path,
        headers=headers,
        timeout=12,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or str(payload.get("code")) != "00000":
        raise ValueError(f"Bitget account fee endpoint rejected request: {payload}")

    data = payload.get("data")
    if isinstance(data, list):
        candidates = data
    elif isinstance(data, dict):
        candidates = [data]
    else:
        candidates = []
    fee_row = next(
        (row for row in candidates if str(row.get("symbol", market_id)).upper() == str(market_id).upper()),
        candidates[0] if len(candidates) == 1 else None,
    )
    if not isinstance(fee_row, dict) or fee_row.get("takerFeeRate") is None:
        raise ValueError(f"Bitget did not return takerFeeRate for {market_id}: {payload}")
    rate = float(fee_row["takerFeeRate"])
    if not math.isfinite(rate) or rate < 0 or rate >= 0.1:
        raise ValueError(f"Invalid account taker fee returned for {symbol}: {rate}")
    return rate


def refresh_fees(force=False):
    """Use only account-specific Bitget Spot taker fees; never substitute a default estimate."""
    global last_fee_refresh
    now = time.time()
    required = required_route_symbols()
    all_verified = bool(required) and all(fee_status.get(s) == "VERIFIED" for s in required)
    interval = FEE_REFRESH_SECONDS if all_verified else FEE_RETRY_SECONDS
    if not force and now - last_fee_refresh < interval:
        return

    for symbol in required:
        try:
            rate = bitget_account_taker_fee(symbol)
            fees[symbol] = rate
            fee_status[symbol] = "VERIFIED"
            log.info("ACCOUNT FEE VERIFIED | %s | normal Spot taker %.6f%% | BGB deduction disabled", symbol, rate * 100)
        except Exception as exc:
            fees.pop(symbol, None)
            fee_status[symbol] = "UNVERIFIED"
            log.warning("ACCOUNT FEE UNVERIFIED | %s | %s", symbol, exc)
    last_fee_refresh = now


def order_book_age_seconds(book):
    ts = book.get("timestamp")
    if ts is None:
        return None
    try:
        value = float(ts)
        if value > 10_000_000_000:
            value /= 1000.0
        return max(0.0, time.time() - value)
    except (TypeError, ValueError):
        return None


def get_book(symbol):
    book = exchange.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    age = order_book_age_seconds(book)
    if age is None:
        raise ValueError("Exchange order-book timestamp unavailable; freshness cannot be proven")
    if age > MAX_DATA_AGE_SECONDS:
        raise ValueError(f"Stale order book: {age:.3f}s")
    bids, asks = book.get("bids") or [], book.get("asks") or []
    if not bids or not asks:
        raise ValueError("Order book missing bids or asks")
    bid, ask = float(bids[0][0]), float(asks[0][0])
    if bid <= 0 or ask <= 0 or bid > ask:
        raise ValueError("Invalid/crossed order book")
    return book, age


def floor_amount(symbol, amount):
    """Use CCXT market precision and reject material rounding loss."""
    market = exchange.market(symbol)
    precision = (market.get("precision") or {}).get("amount")
    if precision is None:
        raise ValueError(f"Amount precision unavailable for {symbol}")
    # TRUNCATE is essential: rounding up could spend/sell more than the input.
    rounded_text = exchange.decimal_to_precision(
        str(amount), ccxt.TRUNCATE, precision, exchange.precisionMode
    )
    rounded = float(rounded_text)
    if rounded <= 0:
        raise ValueError("Amount rounds to zero at exchange precision")
    loss_pct = max(0.0, (amount - rounded) / amount * 100.0) if amount else 0.0
    if loss_pct > MAX_ROUNDING_LOSS_PCT:
        raise ValueError(f"Precision rounding loss {loss_pct:.5f}% exceeds limit")
    return rounded, loss_pct


def check_market_limits(symbol, amount, cost):
    """Enforce every minimum/maximum Bitget actually supplies in CCXT metadata.

    Some markets legitimately omit an optional limit. An omitted field is not
    treated as zero and does not invalidate unrelated supplied limits.
    """
    market = exchange.market(symbol)
    limits = market.get("limits") or {}
    amount_limits = limits.get("amount") or {}
    cost_limits = limits.get("cost") or {}

    if not math.isfinite(amount) or not math.isfinite(cost) or amount <= 0 or cost <= 0:
        raise ValueError(f"Invalid order amount/cost for {symbol}")

    min_amount = amount_limits.get("min")
    max_amount = amount_limits.get("max")
    min_cost = cost_limits.get("min")
    max_cost = cost_limits.get("max")

    if min_amount is not None and amount < float(min_amount):
        raise ValueError(f"Amount {amount:g} below minimum {min_amount}")
    if max_amount is not None and amount > float(max_amount):
        raise ValueError(f"Amount {amount:g} above maximum {max_amount}")
    if min_cost is not None and cost < float(min_cost):
        raise ValueError(f"Cost {cost:g} below minimum {min_cost}")
    if max_cost is not None and cost > float(max_cost):
        raise ValueError(f"Cost {cost:g} above maximum {max_cost}")


def consume_levels(levels, requested_base_qty, side):
    """Consume order-book levels for a base-asset quantity."""
    remaining = requested_base_qty
    quote_total = 0.0
    base_filled = 0.0
    if not levels:
        raise ValueError(f"No {side} levels")
    best = float(levels[0][0])
    for raw_price, raw_qty in levels:
        price, qty = float(raw_price), float(raw_qty)
        if price <= 0 or qty <= 0:
            continue
        take = min(remaining, qty)
        quote_total += take * price
        base_filled += take
        remaining -= take
        if remaining <= max(1e-14, requested_base_qty * 1e-12):
            break
    if remaining > max(1e-14, requested_base_qty * 1e-12):
        raise ValueError("Insufficient order-book depth for full rounded quantity")
    average = quote_total / base_filled
    if side == "bids":
        slip = max(0.0, (best - average) / best * 100.0)
    else:
        slip = max(0.0, (average - best) / best * 100.0)
    if slip > MAX_DEPTH_SLIPPAGE_PCT:
        raise ValueError(f"Depth slippage {slip:.5f}% exceeds limit {MAX_DEPTH_SLIPPAGE_PCT:.5f}%")
    return quote_total, average, slip


def convert_with_book(amount_in, source, target, symbol, book, fee_rate):
    market = exchange.market(symbol)
    base, quote = market["base"], market["quote"]

    if source == base and target == quote:
        rounded_qty, rounding_loss = floor_amount(symbol, amount_in)
        quote_gross, average, slip = consume_levels(book.get("bids") or [], rounded_qty, "bids")
        check_market_limits(symbol, rounded_qty, quote_gross)
        gross_received = quote_gross
        amount_used = rounded_qty
        residual_pct = max(0.0, (amount_in - amount_used) / amount_in * 100.0)

    elif source == quote and target == base:
        asks = book.get("asks") or []
        if not asks:
            raise ValueError("No ask levels")
        # Estimate affordable base quantity, round down, then re-simulate exact base quantity.
        remaining_quote = amount_in
        affordable_base = 0.0
        for raw_price, raw_qty in asks:
            price, qty = float(raw_price), float(raw_qty)
            if price <= 0 or qty <= 0:
                continue
            take_cost = min(remaining_quote, price * qty)
            affordable_base += take_cost / price
            remaining_quote -= take_cost
            if remaining_quote <= max(1e-12, amount_in * 1e-12):
                break
        if remaining_quote > max(1e-12, amount_in * 1e-12):
            raise ValueError("Insufficient ask depth for input quote amount")
        rounded_qty, rounding_loss = floor_amount(symbol, affordable_base)
        quote_spent, average, slip = consume_levels(asks, rounded_qty, "asks")
        check_market_limits(symbol, rounded_qty, quote_spent)
        residual_quote = max(0.0, amount_in - quote_spent)
        residual_pct = residual_quote / amount_in * 100.0
        if residual_pct > MAX_ROUNDING_LOSS_PCT:
            raise ValueError(f"Unspent quote after precision rounding {residual_pct:.5f}% exceeds limit")
        gross_received = rounded_qty
        amount_used = quote_spent
    else:
        raise ValueError(f"Market {symbol} cannot convert {source} to {target}")

    net_received = gross_received * (1.0 - fee_rate)
    if net_received <= 0 or not math.isfinite(net_received):
        raise ValueError("Invalid net received amount")
    return {
        "symbol": symbol,
        "from": source,
        "to": target,
        "input_amount": amount_in,
        "amount_used": amount_used,
        "gross_output": gross_received,
        "taker_fee_rate": fee_rate,
        "fee_amount": gross_received * fee_rate,
        "net_output": net_received,
        "average_execution_price": average,
        "depth_slippage_pct": slip,
        "precision_rounding_loss_pct": rounding_loss,
        "unspent_input_pct": residual_pct,
    }


def starting_amount_for_asset(asset, books):
    if asset == "USDT":
        return START_CAPITAL_USDT, 1.0
    symbol = symbol_for_conversion(asset, "USDT")
    if not symbol or symbol not in books:
        raise ValueError(f"No fresh {asset}/USDT valuation book")
    book, _age = books[symbol]
    market = exchange.market(symbol)
    bids, asks = book.get("bids") or [], book.get("asks") or []
    bid, ask = float(bids[0][0]), float(asks[0][0])
    midpoint = (bid + ask) / 2.0
    if market["base"] == asset and market["quote"] == "USDT":
        usdt_per_asset = midpoint
    elif market["base"] == "USDT" and market["quote"] == asset:
        usdt_per_asset = 1.0 / midpoint
    else:
        raise ValueError(f"Unexpected valuation market orientation: {symbol}")
    if usdt_per_asset <= 0:
        raise ValueError(f"Invalid {asset}/USDT valuation")
    return START_CAPITAL_USDT / usdt_per_asset, usdt_per_asset


def evaluate_route(route, books, start_amount, start_price_usdt):
    amount = start_amount
    legs = []
    for source, target in zip(route, route[1:]):
        symbol = symbol_for_conversion(source, target)
        if not symbol:
            raise ValueError(f"Missing active Spot pair for {source}->{target}")
        if fee_status.get(symbol) != "VERIFIED" or symbol not in fees:
            raise ValueError(f"Taker fee UNVERIFIED for {symbol}")
        if symbol not in books:
            raise ValueError(f"No fresh order book for {symbol}")
        book, age = books[symbol]
        leg = convert_with_book(amount, source, target, symbol, book, fees[symbol])
        leg["order_book_age_seconds"] = round(age, 4)
        legs.append(leg)
        amount = leg["net_output"]

    profit_asset = amount - start_amount
    profit_pct = profit_asset / start_amount * 100.0
    return {
        "route": " -> ".join(route),
        "starting_asset": route[0],
        "start_amount": start_amount,
        "start_value_usdt_equivalent": START_CAPITAL_USDT,
        "final_amount": amount,
        "net_profit_asset": profit_asset,
        "net_profit_usdt_estimate": profit_asset * start_price_usdt,
        "net_profit_pct": profit_pct,
        "legs": legs,
        "status": "PROFITABLE" if profit_pct >= MIN_NET_PROFIT_PCT else "NOT_PROFITABLE",
    }


def make_alert(best, cycle):
    lines = [
        "MATU - VERIFIED TRIANGULAR OPPORTUNITY",
        f"Cycle: #{cycle}",
        f"Route: {best['route']}",
        f"Starting amount: {best['start_amount']:.12g} {best['starting_asset']}",
        f"Final amount: {best['final_amount']:.12g} {best['starting_asset']}",
        f"Net profit: {best['net_profit_asset']:.12g} {best['starting_asset']}",
        f"Net return after three normal taker fees: {best['net_profit_pct']:.5f}%",
        "Fee model: account-specific Bitget Spot taker fees; BGB deduction disabled.",
        f"Approx. profit valuation: {best['net_profit_usdt_estimate']:.8f} USDT (midpoint estimate)",
        "",
    ]
    for index, leg in enumerate(best["legs"], 1):
        lines.append(
            f"LEG {index}: {leg['from']}->{leg['to']} | {leg['symbol']} | "
            f"fee={leg['taker_fee_rate'] * 100:.5f}% | "
            f"book_age={leg['order_book_age_seconds']:.3f}s | "
            f"slippage={leg['depth_slippage_pct']:.5f}% | PASS"
        )
    lines += ["", "READ-ONLY SIMULATION. NO ORDER WAS PLACED."]
    return "\n".join(lines)


def maybe_alert(best, cycle):
    global last_alert_at, last_alert_fingerprint
    if not best:
        return
    fingerprint = best["route"]
    now = time.time()
    if now - last_alert_at < ALERT_COOLDOWN_SECONDS:
        return
    # One best opportunity maximum per scan. Update cooldown only after Telegram confirms delivery.
    if send_telegram(make_alert(best, cycle)):
        last_alert_at = now
        last_alert_fingerprint = fingerprint
        with state_lock:
            state["last_alert_utc"] = utc_now()


def scan_once():
    if not scan_lock.acquire(blocking=False):
        log.warning("Previous scan still running; overlapping scan skipped.")
        return None
    try:
        with state_lock:
            state["cycle"] += 1
            cycle = state["cycle"]
        refresh_fees()
        symbols = sorted(set(required_route_symbols()) | set(valuation_symbols()))
        books, market_report = {}, {}
        for symbol in symbols:
            try:
                book, age = get_book(symbol)
                books[symbol] = (book, age)
                market_report[symbol] = {
                    "status": "PASS",
                    "best_bid": book["bids"][0][0],
                    "best_ask": book["asks"][0][0],
                    "order_book_age_seconds": round(age, 4),
                    "fee_status": fee_status.get(symbol, "NOT_REQUIRED"),
                    "taker_fee": fees.get(symbol),
                }
            except Exception as exc:
                market_report[symbol] = {
                    "status": "REJECTED",
                    "reason": str(exc),
                    "fee_status": fee_status.get(symbol, "NOT_REQUIRED"),
                    "taker_fee": fees.get(symbol),
                }

        starts, start_prices, start_errors = {}, {}, {}
        for asset in sorted(ASSETS):
            try:
                starts[asset], start_prices[asset] = starting_amount_for_asset(asset, books)
            except Exception as exc:
                start_errors[asset] = str(exc)

        results = []
        for route in ROUTES:
            start_asset = route[0]
            if start_asset not in starts:
                results.append({"route": " -> ".join(route), "starting_asset": start_asset,
                                "status": "REJECTED", "reason": start_errors.get(start_asset, "Starting amount unavailable")})
                continue
            try:
                results.append(evaluate_route(route, books, starts[start_asset], start_prices[start_asset]))
            except Exception as exc:
                results.append({"route": " -> ".join(route), "starting_asset": start_asset,
                                "start_amount": starts[start_asset], "status": "REJECTED", "reason": str(exc)})

        profitable = [r for r in results if r.get("status") == "PROFITABLE"]
        best = max(profitable, key=lambda x: x["net_profit_pct"]) if profitable else None
        snapshot = {
            "app": APP_NAME,
            "mode": "READ-ONLY",
            "cycle": cycle,
            "scan_time_utc": utc_now(),
            "assets": sorted(ASSETS),
            "starting_capital_usdt_equivalent_per_route": START_CAPITAL_USDT,
            "triangles_discovered": len(ROUTES) // 6,
            "directed_routes_tested": len(results),
            "markets_tested": len(symbols),
            "markets": market_report,
            "starting_amounts": starts,
            "starting_amount_errors": start_errors,
            "routes": results,
            "profitable_routes": len(profitable),
            "best_opportunity": best,
            "note": "Read-only order-book simulation. USDT-equivalent profit for non-USDT starts is a midpoint valuation estimate.",
        }
        with state_lock:
            state.update({
                "running": True,
                "last_scan_utc": snapshot["scan_time_utc"],
                "markets": market_report,
                "routes": results,
                "triangles_discovered": len(ROUTES) // 6,
                "directed_routes_discovered": len(ROUTES),
                "best_opportunity": best,
                "fee_status": {symbol: fee_status.get(symbol, "UNVERIFIED") for symbol in required_route_symbols()},
                "last_error": None,
            })
        log.info(
            "Cycle %d | markets=%d | triangles=%d | routes=%d | profitable=%d | best=%s",
            cycle, len(symbols), len(ROUTES) // 6, len(results), len(profitable),
            best["route"] if best else "NONE",
        )
        # No per-cycle Telegram reports. Only one best qualifying opportunity is alerted.
        maybe_alert(best, cycle)
        return snapshot
    except Exception as exc:
        log.exception("Scan cycle failed: %s", exc)
        log_error(exc)
        return None
    finally:
        scan_lock.release()


def scanner_loop():
    global exchange
    log.info("MATU scanner thread starting | assets=%s | interval=%ss", sorted(ASSETS), SCAN_INTERVAL)
    while not stop_event.is_set():
        cycle_started = time.monotonic()
        try:
            if exchange is None:
                exchange = create_exchange()
                load_markets()
                refresh_fees(force=True)
                verified_fee_count = sum(1 for s in required_route_symbols() if fee_status.get(s) == "VERIFIED")
                startup_message = (
                    "MATU BITGET SPOT TRIANGULAR SCANNER STARTED\n"
                    f"Assets: {', '.join(sorted(ASSETS))}\n"
                    f"Spot markets: {len(market_symbols)}\n"
                    f"Triangles: {len(ROUTES) // 6} | Directed routes: {len(ROUTES)}\n"
                    f"Account taker fees verified: {verified_fee_count}/{len(required_route_symbols())}\n"
                    "Fee model: normal Spot fees; BGB deduction disabled.\n"
                    f"Scan interval: {SCAN_INTERVAL}s | Capital: {START_CAPITAL_USDT:g} USDT equivalent\n"
                    "READ-ONLY: no orders or fund movement."
                )
                if send_telegram(startup_message):
                    log.info("Telegram startup test delivered successfully.")
                else:
                    log.warning("Telegram startup test was not delivered; check BOT_TOKEN, TELEGRAM_CHAT_ID/CHAT_ID and bot access.")
            scan_once()
        except Exception as exc:
            log.exception("Scanner initialization/loop error: %s", exc)
            log_error(exc)
            with state_lock:
                state["running"] = False
            try:
                if exchange is not None:
                    exchange.close()
            except Exception:
                pass
            exchange = None
            stop_event.wait(5)
        elapsed = time.monotonic() - cycle_started
        stop_event.wait(max(0.0, SCAN_INTERVAL - elapsed))


@app.route("/")
def home():
    return jsonify({"app": APP_NAME, "message": "MATU four-asset triangular scanner", "mode": "READ-ONLY",
                    "endpoints": ["/ping", "/status", "/markets"]})


@app.route("/ping")
def ping():
    return jsonify({"status": "ok", "app": APP_NAME, "time_utc": utc_now()})


@app.route("/status")
def status():
    with state_lock:
        return jsonify({k: state[k] for k in ["app", "mode", "running", "cycle", "last_scan_utc", "assets",
                                               "triangles_discovered", "directed_routes_discovered",
                                               "best_opportunity", "fee_status", "last_error", "last_alert_utc"]})


@app.route("/markets")
def markets():
    with state_lock:
        return jsonify({k: state[k] for k in ["app", "mode", "cycle", "last_scan_utc", "assets", "markets",
                                               "routes", "best_opportunity", "fee_status", "last_error"]})


def start_background_scanner():
    global scanner_thread
    if scanner_thread and scanner_thread.is_alive():
        return
    scanner_thread = threading.Thread(target=scanner_loop, name="matu-scanner", daemon=True)
    scanner_thread.start()


# Start on module import as well as direct execution so Render/Gunicorn runs the scanner.
# Set WEB_CONCURRENCY=1 on Render to avoid multiple scanner copies.
if os.getenv("MATU_DISABLE_BACKGROUND", "false").lower() != "true":
    start_background_scanner()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, threaded=True)
