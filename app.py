
import os
import time
import logging
import threading
from datetime import datetime, timezone
from collections import defaultdict

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET SPOT TRIANGULAR ARBITRAGE
# PROFITABLE TELEGRAM SIGNALS ONLY
#
# READ-ONLY: NEVER places orders or moves funds.
# Starting asset: USDT
# Three-leg order-book simulation
# Account-specific taker fees required
# ============================================================

APP_NAME = "MATU"
PORT = int(os.getenv("PORT", "10000"))

SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
START_CAPITAL = max(1.0, float(os.getenv("START_CAPITAL_USDT", "25")))

MIN_PROFIT_PCT = max(
    0.0, float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
)

ORDER_BOOK_LIMIT = max(10, min(100, int(os.getenv("ORDER_BOOK_LIMIT", "20"))))
MAX_DATA_AGE = max(1.0, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_SLIPPAGE_PCT = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.50")))

MAX_CANDIDATES = max(5, int(os.getenv("CANDIDATE_ROUTES_PER_CYCLE", "20")))
ALERT_COOLDOWN = max(60, int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800")))

FEE_REFRESH = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger(APP_NAME)
app = Flask(__name__)

session = requests.Session()
telegram_session = requests.Session()

lock = threading.RLock()
start_lock = threading.Lock()

exchange = None
scanner_thread = None

markets = {}
pair_map = {}
triangles = []

fee_cache = {}
fee_attempts = {}
last_alert = {}

state = {
    "app": APP_NAME,
    "mode": "READ-ONLY",
    "running": False,
    "cycle": 0,
    "last_scan_utc": None,
    "eligible_markets": 0,
    "triangles": 0,
    "routes_screened": 0,
    "routes_checked": 0,
    "profitable_routes": 0,
    "best_opportunity": None,
    "telegram_last_delivery": None,
    "last_error": None,
}


# ============================================================
# HELPERS
# ============================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def env_first(*names):
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def telegram_send(message):
    token = env_first("BOT_TOKEN")
    chat_id = env_first("TELEGRAM_CHAT_ID", "CHAT_ID")

    if not token or not chat_id:
        log.warning("Telegram credentials missing.")
        return False

    try:
        response = telegram_session.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={
                "chat_id": chat_id,
                "text": message,
                "disable_web_page_preview": True,
            },
            timeout=15,
        )

        response.raise_for_status()
        result = response.json()

        if not result.get("ok"):
            log.error("Telegram rejected message: %s", result)
            return False

        with lock:
            state["telegram_last_delivery"] = utc_now()

        return True

    except Exception as exc:
        log.error("Telegram error: %s", exc)
        return False


def create_exchange():
    key = env_first("BITGET_API_KEY")
    secret = env_first("BITGET_API_SECRET", "BITGET_SECRET")
    password = env_first(
        "BITGET_API_PASSPHRASE",
        "BITGET_PASSPHRASE",
        "BITGET_PASSWORD",
    )

    config = {
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "spot"},
    }

    if key and secret and password:
        config.update({
            "apiKey": key,
            "secret": secret,
            "password": password,
        })
        log.info("Bitget API credentials detected.")
    else:
        log.warning("Account-specific fee verification unavailable.")

    return ccxt.bitget(config)


# ============================================================
# MARKET DISCOVERY
# ============================================================

def load_markets():
    global markets, pair_map, triangles

    exchange.load_markets(reload=True)

    new_markets = {}
    new_pairs = {}

    for symbol, market in exchange.markets.items():

        if market.get("spot") is not True:
            continue

        if market.get("active") is not True:
            continue

        base = market.get("base")
        quote = market.get("quote")

        if not base or not quote or base == quote:
            continue

        new_markets[symbol] = market
        new_pairs[(base, quote)] = symbol

    adjacency = defaultdict(set)

    for base, quote in new_pairs:
        adjacency[base].add(quote)
        adjacency[quote].add(base)

    found = set()

    # Only triangles that can start and finish in USDT.
    for first in sorted(adjacency.get("USDT", set())):

        for second in sorted(adjacency.get(first, set())):

            if second in ("USDT", first):
                continue

            if second not in adjacency.get("USDT", set()):
                continue

            found.add(tuple(sorted((first, second))))

    new_triangles = []

    for first, second in sorted(found):

        if not (
            ("USDT", first) in new_pairs or
            (first, "USDT") in new_pairs
        ):
            continue

        if not (
            (first, second) in new_pairs or
            (second, first) in new_pairs
        ):
            continue

        if not (
            ("USDT", second) in new_pairs or
            (second, "USDT") in new_pairs
        ):
            continue

        new_triangles.append(("USDT", first, second, "USDT"))
        new_triangles.append(("USDT", second, first, "USDT"))

    markets = new_markets
    pair_map = new_pairs
    triangles = new_triangles

    with lock:
        state["eligible_markets"] = len(markets)
        state["triangles"] = len(triangles)

    log.info("Eligible active Spot markets: %d", len(markets))
    log.info("Directed USDT triangular routes: %d", len(triangles))


def get_symbol(asset_a, asset_b):
    if (asset_a, asset_b) in pair_map:
        return pair_map[(asset_a, asset_b)]

    if (asset_b, asset_a) in pair_map:
        return pair_map[(asset_b, asset_a)]

    return None


# ============================================================
# ACCOUNT TAKER FEE VERIFICATION
# ============================================================

def get_taker_fee(symbol):
    now = time.time()

    cached = fee_cache.get(symbol)

    if cached and now - cached["time"] < FEE_REFRESH:
        return cached["fee"]

    previous_attempt = fee_attempts.get(symbol, 0)

    if now - previous_attempt < FEE_RETRY:
        return None

    fee_attempts[symbol] = now

    if not exchange.apiKey or not exchange.secret or not exchange.password:
        return None

    try:
        result = exchange.fetch_trading_fee(symbol)

        fee = result.get("taker")

        if fee is None:
            log.warning("No verified taker fee for %s", symbol)
            return None

        fee = float(fee)

        if not 0 <= fee < 0.05:
            log.warning("Invalid taker fee for %s", symbol)
            return None

        fee_cache[symbol] = {
            "fee": fee,
            "time": now,
        }

        return fee

    except Exception as exc:
        log.warning("Fee lookup failed for %s: %s", symbol, exc)
        return None


# ============================================================
# TICKER SCREENING
# ============================================================

def conversion_rate(asset_a, asset_b, tickers):

    symbol = get_symbol(asset_a, asset_b)

    if not symbol:
        return None

    ticker = tickers.get(symbol)

    if not ticker:
        return None

    bid = ticker.get("bid")
    ask = ticker.get("ask")

    if not bid or not ask or bid <= 0 or ask <= 0:
        return None

    market = markets[symbol]

    if market["base"] == asset_a:
        return float(bid)

    return 1.0 / float(ask)


def screen_route(route, tickers):

    amount = START_CAPITAL

    for index in range(3):

        rate = conversion_rate(
            route[index],
            route[index + 1],
            tickers,
        )

        if rate is None:
            return None

        amount *= rate

    if amount <= 0:
        return None

    return ((amount / START_CAPITAL) - 1.0) * 100.0


# ============================================================
# ORDER BOOK VALIDATION
# ============================================================

def get_order_book(symbol):

    book = exchange.fetch_order_book(
        symbol,
        limit=ORDER_BOOK_LIMIT,
    )

    timestamp = book.get("timestamp")

    if timestamp:
        age = (time.time() * 1000 - timestamp) / 1000

        if age > MAX_DATA_AGE or age < -2:
            raise RuntimeError("Stale order book: " + symbol)

    bids = book.get("bids") or []
    asks = book.get("asks") or []

    if not bids or not asks:
        raise RuntimeError("Empty order book: " + symbol)

    if bids[0][0] <= 0 or asks[0][0] <= 0:
        raise RuntimeError("Invalid order book price.")

    if bids[0][0] >= asks[0][0]:
        raise RuntimeError("Crossed order book.")

    return bids, asks


# ============================================================
# DEPTH SIMULATION
# ============================================================

def simulate_conversion(
    asset_in,
    asset_out,
    amount,
    symbol,
    fee,
    bids,
    asks,
):

    market = markets[symbol]

    base = market["base"]
    quote = market["quote"]

    consumed = 0.0
    received = 0.0

    if asset_in == base and asset_out == quote:

        # SELL BASE INTO QUOTE USING BIDS

        remaining = amount

        for price, quantity in bids:

            if remaining <= 1e-12:
                break

            used = min(remaining, float(quantity))

            consumed += used
            received += used * float(price)

            remaining -= used

        if remaining > max(1e-10, amount * 0.000001):
            raise RuntimeError("Insufficient bid liquidity.")

        average_price = received / consumed

        best_price = float(bids[0][0])

        slippage = max(
            0.0,
            (best_price - average_price) / best_price * 100,
        )

    elif asset_in == quote and asset_out == base:

        # BUY BASE USING QUOTE AND ASKS

        remaining = amount

        for price, quantity in asks:

            if remaining <= 1e-12:
                break

            price = float(price)
            available = float(quantity)

            affordable = remaining / price
            used = min(available, affordable)

            cost = used * price

            consumed += cost
            received += used

            remaining -= cost

        if remaining > max(1e-8, amount * 0.000001):
            raise RuntimeError("Insufficient ask liquidity.")

        average_price = consumed / received

        best_price = float(asks[0][0])

        slippage = max(
            0.0,
            (average_price - best_price) / best_price * 100,
        )

    else:
        raise RuntimeError("Invalid market conversion.")

    if slippage > MAX_SLIPPAGE_PCT:
        raise RuntimeError("Depth slippage exceeds limit.")

    if market.get("limits", {}).get("amount", {}).get("min"):
        minimum = float(market["limits"]["amount"]["min"])

        executed_amount = (
            consumed if asset_in == base else received
        )

        if executed_amount + 1e-12 < minimum:
            raise RuntimeError("Minimum order amount not met.")

    if market.get("limits", {}).get("cost", {}).get("min"):
        minimum_cost = float(market["limits"]["cost"]["min"])

        quote_value = (
            consumed if asset_in == quote else received
        )

        if quote_value + 1e-12 < minimum_cost:
            raise RuntimeError("Minimum order cost not met.")

    # Conservative fee treatment:
    # deduct the fee from the received asset on every leg.
    net_received = received * (1.0 - fee)

    if net_received <= 0:
        raise RuntimeError("Invalid net conversion.")

    return {
        "output": net_received,
        "fee": fee,
        "slippage": slippage,
        "symbol": symbol,
        "gross_output": received,
    }


# ============================================================
# FULL THREE-LEG PROFIT VERIFICATION
# ============================================================

def verify_route(route):

    symbols = [
        get_symbol(route[0], route[1]),
        get_symbol(route[1], route[2]),
        get_symbol(route[2], route[3]),
    ]

    if not all(symbols):
        raise RuntimeError("Missing trading market.")

    fees = []

    for symbol in symbols:
        fee = get_taker_fee(symbol)

        if fee is None:
            raise RuntimeError(
                "Unverified account taker fee: " + symbol
            )

        fees.append(fee)

    amount = START_CAPITAL
    details = []
    total_slippage = 0.0

    for index, symbol in enumerate(symbols):

        asset_in = route[index]
        asset_out = route[index + 1]

        bids, asks = get_order_book(symbol)

        result = simulate_conversion(
            asset_in,
            asset_out,
            amount,
            symbol,
            fees[index],
            bids,
            asks,
        )

        before = amount
        amount = result["output"]

        total_slippage += result["slippage"]

        details.append({
            "from": asset_in,
            "to": asset_out,
            "symbol": symbol,
            "input": before,
            "output": amount,
            "fee_pct": fees[index] * 100,
            "slippage_pct": result["slippage"],
        })

    profit = amount - START_CAPITAL
    profit_pct = profit / START_CAPITAL * 100

    if profit <= 0:
        raise RuntimeError("Net profit is not positive.")

    if profit_pct < MIN_PROFIT_PCT:
        raise RuntimeError("Net profit below threshold.")

    return {
        "route": route,
        "starting_capital": START_CAPITAL,
        "final_balance": amount,
        "net_profit": profit,
        "net_profit_pct": profit_pct,
        "legs": details,
        "total_slippage_pct": total_slippage,
    }


# ============================================================
# PROFITABLE SIGNAL ONLY
# ============================================================

def send_profitable_signal(result):

    route = result["route"]
    route_name = " -> ".join(route)

    now = time.time()
    previous = last_alert.get(route_name, 0)

    if now - previous < ALERT_COOLDOWN:
        return False

    lines = [
        "🟢 MATU PROFITABLE SIGNAL",
        "",
        "Exchange: Bitget Spot",
        "Mode: READ-ONLY",
        "Strategy: Triangular Arbitrage",
        "",
        "ROUTE:",
        route_name,
        "",
        f"Starting capital: {result['starting_capital']:.8f} USDT",
        f"Expected final balance: {result['final_balance']:.8f} USDT",
        f"NET PROFIT: +{result['net_profit']:.8f} USDT",
        f"NET PROFIT: +{result['net_profit_pct']:.4f}%",
        "",
        "THREE VERIFIED LEGS:",
    ]

    for index, leg in enumerate(result["legs"], 1):

        lines.extend([
            "",
            f"LEG {index}: {leg['from']} -> {leg['to']}",
            f"Market: {leg['symbol']}",
            f"Input: {leg['input']:.10f}",
            f"Output: {leg['output']:.10f}",
            f"Taker fee: {leg['fee_pct']:.4f}%",
            f"Depth slippage: {leg['slippage_pct']:.4f}%",
        ])

    lines.extend([
        "",
        f"Total depth slippage: {result['total_slippage_pct']:.4f}%",
        "",
        "Profit calculated after all three taker fees.",
        "Order-book depth verified.",
        "No orders placed.",
        "READ-ONLY SIGNAL ONLY.",
        "",
        f"UTC: {utc_now()}",
    ])

    if telegram_send("\n".join(lines)):
        last_alert[route_name] = now
        log.info(
            "PROFITABLE SIGNAL SENT: %s | +%.6f USDT | +%.4f%%",
            route_name,
            result["net_profit"],
            result["net_profit_pct"],
        )
        return True

    return False


# ============================================================
# SCANNER
# ============================================================

def scanner_cycle():

    tickers = exchange.fetch_tickers()

    candidates = []

    for route in triangles:

        estimate = screen_route(route, tickers)

        if estimate is None:
            continue

        # Screen using gross ticker prices only.
        # Actual signals require complete order-book verification.
        if estimate <= 0:
            continue

        candidates.append((estimate, route))

    candidates.sort(key=lambda item: item[0], reverse=True)

    checked = 0
    profitable = []
    best = None

    for estimate, route in candidates[:MAX_CANDIDATES]:

        checked += 1

        try:
            result = verify_route(route)

            if result["net_profit"] <= 0:
                continue

            profitable.append(result)

            if best is None or result["net_profit_pct"] > best["net_profit_pct"]:
                best = result

            send_profitable_signal(result)

        except Exception as exc:
            log.debug(
                "Route rejected %s: %s",
                " -> ".join(route),
                exc,
            )

    with lock:
        state["routes_screened"] = len(candidates)
        state["routes_checked"] = checked
        state["profitable_routes"] = len(profitable)
        state["best_opportunity"] = best
        state["last_scan_utc"] = utc_now()

    return checked, len(profitable)


def scanner_loop():

    global scanner_thread

    with lock:
        state["running"] = True

    log.info("MATU scanner started in READ-ONLY mode.")

    try:
        load_markets()

        while True:

            started = time.time()

            try:
                checked, profitable = scanner_cycle()

                with lock:
                    state["cycle"] += 1
                    state["last_error"] = None

                log.info(
                    "Cycle %d | Checked: %d | Profitable: %d",
                    state["cycle"],
                    checked,
                    profitable,
                )

            except Exception as exc:

                log.exception("Scanner cycle error.")

                with lock:
                    state["last_error"] = str(exc)

            elapsed = time.time() - started
            time.sleep(max(0.5, SCAN_INTERVAL - elapsed))

    except Exception as exc:

        log.exception("Scanner initialization failed.")

        with lock:
            state["last_error"] = str(exc)
            state["running"] = False


# ============================================================
# FLASK STATUS
# ============================================================

@app.route("/")
def home():

    with lock:
        snapshot = dict(state)

    return jsonify({
        **snapshot,
        "message": "MATU is running. Profitable signals only.",
    })


@app.route("/ping")
def ping():
    return jsonify({
        "status": "ok",
        "app": APP_NAME,
        "mode": "READ-ONLY",
        "time": utc_now(),
    })


@app.route("/health")
def health():

    with lock:
        running = state["running"]
        cycle = state["cycle"]
        error = state["last_error"]

    return jsonify({
        "healthy": running and error is None,
        "running": running,
        "cycle": cycle,
        "error": error,
    }), 200 if running and error is None else 503


# ============================================================
# STARTUP
# ============================================================

def start_scanner():

    global exchange, scanner_thread

    with start_lock:

        if scanner_thread and scanner_thread.is_alive():
            return

        exchange = create_exchange()

        scanner_thread = threading.Thread(
            target=scanner_loop,
            daemon=True,
            name="MATU-Scanner",
        )

        scanner_thread.start()


if __name__ == "__main__":

    start_scanner()

    app.run(
        host="0.0.0.0",
        port=PORT,
        threaded=True,
        use_reloader=False,
    )
