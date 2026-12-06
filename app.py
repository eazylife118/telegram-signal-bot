import os
import time
import logging
import threading
import itertools
from datetime import datetime, timezone

import ccxt
import requests
from flask import Flask, jsonify


# ============================================================
# MATU - BITGET SPOT TRIANGULAR ARBITRAGE
# READ-ONLY SCANNER - NEVER PLACES ORDERS
# ============================================================

APP_NAME = "MATU"

SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL", "5")))
START_CAPITAL_USDT = float(os.getenv("START_CAPITAL_USDT", "20"))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))

ORDER_BOOK_LIMIT = int(os.getenv("ORDER_BOOK_LIMIT", "20"))
MAX_DATA_AGE_SECONDS = float(os.getenv("MAX_DATA_AGE_SECONDS", "10"))
MAX_DEPTH_SLIPPAGE_PCT = float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.50"))
CANDIDATE_ROUTES_PER_CYCLE = int(
    os.getenv("CANDIDATE_ROUTES_PER_CYCLE", "20")
)
FEE_REFRESH_SECONDS = int(os.getenv("FEE_REFRESH_SECONDS", "3600"))
REQUEST_TIMEOUT_MS = int(os.getenv("REQUEST_TIMEOUT_MS", "10000"))

PORT = int(os.getenv("PORT", "10000"))

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or ""
).strip()

BITGET_API_KEY = os.getenv("BITGET_API_KEY", "").strip()
BITGET_SECRET = os.getenv("BITGET_SECRET", "").strip()
BITGET_PASSWORD = (
    os.getenv("BITGET_PASSPHRASE")
    or os.getenv("BITGET_PASSWORD")
    or ""
).strip()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s UTC | %(levelname)s | %(message)s",
)

app = Flask(__name__)

exchange = None
markets = {}
market_by_pair = {}
all_routes = []
market_assets = set()
triangular_assets = set()

fee_cache = {}
fee_cache_time = {}

latest_status = {}
cycle_number = 0

scanner_lock = threading.Lock()
scanner_started = False


# ============================================================
# EXCHANGE SETUP
# ============================================================

def create_exchange():
    config = {
        "enableRateLimit": True,
        "timeout": REQUEST_TIMEOUT_MS,
        "options": {
            "defaultType": "spot",
        },
    }

    if BITGET_API_KEY and BITGET_SECRET and BITGET_PASSWORD:
        config.update({
            "apiKey": BITGET_API_KEY,
            "secret": BITGET_SECRET,
            "password": BITGET_PASSWORD,
        })

    return ccxt.bitget(config)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def safe_float(value, default=None):
    try:
        result = float(value)
        if result != result or result in (float("inf"), float("-inf")):
            return default
        return result
    except (TypeError, ValueError):
        return default


def telegram_send(message):
    if not BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    try:
        response = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message,
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        response.raise_for_status()
        return True
    except Exception as exc:
        logging.warning("Telegram send failed: %s", exc)
        return False


def telegram_send_long(message):
    # Telegram message limit is approximately 4096 characters.
    limit = 3800
    chunks = []

    while len(message) > limit:
        split_at = message.rfind("\n", 0, limit)
        if split_at < 500:
            split_at = limit
        chunks.append(message[:split_at])
        message = message[split_at:].lstrip()

    if message:
        chunks.append(message)

    for index, chunk in enumerate(chunks, start=1):
        if len(chunks) > 1:
            chunk = f"MATU REPORT PART {index}/{len(chunks)}\n{chunk}"
        telegram_send(chunk)
        time.sleep(0.4)


# ============================================================
# MARKET DISCOVERY
# ============================================================

def load_all_spot_markets():
    global markets, market_by_pair, all_routes
    global market_assets, triangular_assets

    logging.info("Loading Bitget Spot markets...")

    loaded = exchange.load_markets(reload=True)

    active = {}
    pair_map = {}
    assets = set()

    for symbol, market in loaded.items():
        if not market.get("spot"):
            continue

        if market.get("active") is False:
            continue

        base = market.get("base")
        quote = market.get("quote")

        if not base or not quote or base == quote:
            continue

        if not market.get("symbol"):
            continue

        active[symbol] = market
        pair_map[(base, quote)] = symbol
        assets.add(base)
        assets.add(quote)

    markets = active
    market_by_pair = pair_map
    market_assets = assets

    # Build complete three-pair triangles that include USDT.
    neighbours = {}

    for base, quote in pair_map:
        neighbours.setdefault(base, set()).add(quote)
        neighbours.setdefault(quote, set()).add(base)

    routes = set()
    triangle_assets = set()

    for asset_a in neighbours.get("USDT", set()):
        for asset_b in neighbours.get(asset_a, set()):
            if asset_b == "USDT" or asset_b == asset_a:
                continue

            if "USDT" not in neighbours.get(asset_b, set()):
                continue

            triangle_assets.update(("USDT", asset_a, asset_b))

            routes.add(("USDT", asset_a, asset_b, "USDT"))
            routes.add(("USDT", asset_b, asset_a, "USDT"))

    all_routes = sorted(routes)
    triangular_assets = triangle_assets

    logging.info(
        "Markets loaded=%s | Market assets=%s | Triangular assets=%s | "
        "USDT triangular routes=%s",
        len(markets),
        len(market_assets),
        len(triangular_assets),
        len(all_routes),
    )

    return len(markets)


def get_symbol_for_leg(source, target):
    direct = market_by_pair.get((source, target))
    if direct:
        return direct, "sell"

    inverse = market_by_pair.get((target, source))
    if inverse:
        return inverse, "buy"

    return None, None


# ============================================================
# TICKER SCREENING
# ============================================================

def ticker_conversion(source, target, tickers):
    symbol, side = get_symbol_for_leg(source, target)

    if not symbol:
        return None

    ticker = tickers.get(symbol)
    if not ticker:
        return None

    bid = safe_float(ticker.get("bid"))
    ask = safe_float(ticker.get("ask"))

    if side == "sell":
        if bid is None or bid <= 0:
            return None
        return bid

    if ask is None or ask <= 0:
        return None

    return 1.0 / ask


def screen_route(route, tickers):
    amount = START_CAPITAL_USDT

    for index in range(3):
        source = route[index]
        target = route[index + 1]

        rate = ticker_conversion(source, target, tickers)
        if rate is None:
            return None

        amount *= rate

    profit_pct = ((amount / START_CAPITAL_USDT) - 1.0) * 100.0

    return {
        "route": route,
        "ticker_estimate_pct": profit_pct,
        "ticker_estimate_final": amount,
    }


# ============================================================
# FEE VERIFICATION
# ============================================================

def get_verified_fee(symbol):
    now = time.time()

    cached = fee_cache.get(symbol)
    cached_at = fee_cache_time.get(symbol, 0)

    if cached is not None and now - cached_at < FEE_REFRESH_SECONDS:
        return cached

    if not (
        BITGET_API_KEY
        and BITGET_SECRET
        and BITGET_PASSWORD
    ):
        return None

    try:
        fee_data = exchange.fetch_trading_fee(symbol)

        taker = safe_float(fee_data.get("taker"))

        if taker is None or taker < 0:
            return None

        fee_cache[symbol] = taker
        fee_cache_time[symbol] = now

        return taker

    except Exception as exc:
        logging.warning("Fee verification failed for %s: %s", symbol, exc)
        return None


# ============================================================
# ORDER BOOK VALIDATION
# ============================================================

def check_book_freshness(order_book):
    timestamp = order_book.get("timestamp")

    if timestamp is None:
        return False, None

    age = max(0.0, time.time() - (timestamp / 1000.0))

    if age > MAX_DATA_AGE_SECONDS:
        return False, age

    return True, age


def get_order_book(symbol):
    book = exchange.fetch_order_book(
        symbol,
        limit=ORDER_BOOK_LIMIT,
    )

    fresh, age = check_book_freshness(book)

    if not fresh:
        raise ValueError(
            f"Order book stale or timestamp unavailable: {symbol}, age={age}"
        )

    bids = book.get("bids") or []
    asks = book.get("asks") or []

    if not bids or not asks:
        raise ValueError(f"Empty order book: {symbol}")

    return book, age


def amount_to_precision(symbol, amount):
    result = safe_float(exchange.amount_to_precision(symbol, amount))

    if result is None or result <= 0:
        return 0.0

    return result


def market_minimums(symbol):
    market = markets[symbol]
    limits = market.get("limits") or {}

    amount_min = safe_float(
        (limits.get("amount") or {}).get("min"), 0.0
    ) or 0.0

    cost_min = safe_float(
        (limits.get("cost") or {}).get("min"), 0.0
    ) or 0.0

    return amount_min, cost_min


def consume_asks_for_budget(asks, budget):
    remaining = budget
    quantity = 0.0
    quote_cost = 0.0

    for price, available in asks:
        price = safe_float(price)
        available = safe_float(available)

        if not price or not available or price <= 0 or available <= 0:
            continue

        affordable = remaining / price
        take = min(available, affordable)

        if take <= 0:
            continue

        cost = take * price
        quantity += take
        quote_cost += cost
        remaining -= cost

        if remaining <= 1e-12:
            break

    return quantity, quote_cost


def consume_asks_for_quantity(asks, quantity):
    remaining = quantity
    cost = 0.0
    filled = 0.0

    for price, available in asks:
        price = safe_float(price)
        available = safe_float(available)

        if not price or not available or price <= 0 or available <= 0:
            continue

        take = min(remaining, available)

        cost += take * price
        filled += take
        remaining -= take

        if remaining <= 1e-12:
            break

    return filled, cost, remaining


def consume_bids_for_quantity(bids, quantity):
    remaining = quantity
    proceeds = 0.0
    filled = 0.0

    for price, available in bids:
        price = safe_float(price)
        available = safe_float(available)

        if not price or not available or price <= 0 or available <= 0:
            continue

        take = min(remaining, available)

        proceeds += take * price
        filled += take
        remaining -= take

        if remaining <= 1e-12:
            break

    return filled, proceeds, remaining


# ============================================================
# LEG SIMULATION
# ============================================================

def simulate_leg(source, target, amount_in):
    symbol, side = get_symbol_for_leg(source, target)

    if not symbol:
        raise ValueError(f"No market for {source} -> {target}")

    fee_rate = get_verified_fee(symbol)

    if fee_rate is None:
        raise ValueError(f"Unverified trading fee: {symbol}")

    book, book_age = get_order_book(symbol)

    bids = book["bids"]
    asks = book["asks"]

    amount_min, cost_min = market_minimums(symbol)

    if side == "buy":
        # Source is quote; target is base.
        raw_quantity, _ = consume_asks_for_budget(asks, amount_in)

        quantity = amount_to_precision(symbol, raw_quantity)

        if quantity <= 0:
            raise ValueError(f"Buy quantity rounds to zero: {symbol}")

        filled, quote_spent, unfilled = consume_asks_for_quantity(
            asks, quantity
        )

        if unfilled > max(1e-10, quantity * 1e-8):
            raise ValueError(f"Insufficient ask depth: {symbol}")

        if filled < amount_min:
            raise ValueError(f"Below minimum amount: {symbol}")

        if quote_spent < cost_min:
            raise ValueError(f"Below minimum trade value: {symbol}")

        if quote_spent > amount_in + 1e-8:
            raise ValueError(f"Buy spend exceeds available balance: {symbol}")

        # Correct accounting:
        # Only quote_spent is debited. The unused quote remains in source.
        input_used = quote_spent
        gross_output = filled
        fee_amount = gross_output * fee_rate
        output_received = gross_output - fee_amount

        best_price = safe_float(asks[0][0])
        average_price = quote_spent / filled

    else:
        # Source is base; target is quote.
        quantity = amount_to_precision(symbol, amount_in)

        if quantity <= 0:
            raise ValueError(f"Sell quantity rounds to zero: {symbol}")

        if quantity > amount_in + 1e-10:
            raise ValueError(f"Sell quantity exceeds available balance: {symbol}")

        filled, quote_received, unfilled = consume_bids_for_quantity(
            bids, quantity
        )

        if unfilled > max(1e-10, quantity * 1e-8):
            raise ValueError(f"Insufficient bid depth: {symbol}")

        if filled < amount_min:
            raise ValueError(f"Below minimum amount: {symbol}")

        if quote_received < cost_min:
            raise ValueError(f"Below minimum trade value: {symbol}")

        # Only the rounded order quantity is debited.
        # Any amount-rounding remainder stays in the source asset.
        input_used = filled
        gross_output = quote_received
        fee_amount = gross_output * fee_rate
        output_received = gross_output - fee_amount

        best_price = safe_float(bids[0][0])
        average_price = quote_received / filled

    if output_received <= 0:
        raise ValueError(f"Output after fee is zero: {symbol}")

    slippage_pct = 0.0

    if best_price and average_price:
        if side == "buy":
            slippage_pct = (
                (average_price / best_price) - 1.0
            ) * 100.0
        else:
            slippage_pct = (
                (best_price / average_price) - 1.0
            ) * 100.0

    if slippage_pct > MAX_DEPTH_SLIPPAGE_PCT:
        raise ValueError(
            f"Depth slippage too high: {symbol} ({slippage_pct:.4f}%)"
        )

    return {
        "symbol": symbol,
        "side": side,
        "source": source,
        "target": target,
        "input_available": amount_in,
        "input_used": input_used,
        "output_gross": gross_output,
        "fee_rate": fee_rate,
        "fee_amount": fee_amount,
        "output_received": output_received,
        "average_price": average_price,
        "slippage_pct": slippage_pct,
        "book_age_seconds": book_age,
    }


# ============================================================
# PORTFOLIO VALUATION
# ============================================================

def asset_value_in_usdt(asset, amount, tickers):
    if asset == "USDT":
        return amount

    direct_symbol = market_by_pair.get((asset, "USDT"))

    if direct_symbol:
        ticker = tickers.get(direct_symbol)
        bid = safe_float((ticker or {}).get("bid"))

        if bid and bid > 0:
            return amount * bid

    inverse_symbol = market_by_pair.get(("USDT", asset))

    if inverse_symbol:
        ticker = tickers.get(inverse_symbol)
        ask = safe_float((ticker or {}).get("ask"))

        if ask and ask > 0:
            return amount / ask

    return None


def portfolio_value_usdt(balances, tickers):
    total = 0.0
    unvalued = []

    for asset, amount in balances.items():
        if amount <= 0:
            continue

        value = asset_value_in_usdt(asset, amount, tickers)

        if value is None:
            unvalued.append(asset)
        else:
            total += value

    if unvalued:
        raise ValueError(
            "Cannot value residual assets in USDT: "
            + ", ".join(sorted(set(unvalued)))
        )

    return total


# ============================================================
# COMPLETE ROUTE VALIDATION
# ============================================================

def evaluate_route(route, tickers):
    balances = {"USDT": START_CAPITAL_USDT}
    legs = []

    for index in range(3):
        source = route[index]
        target = route[index + 1]

        available = balances.get(source, 0.0)

        if available <= 0:
            raise ValueError(f"No {source} balance for leg {index + 1}")

        leg = simulate_leg(source, target, available)

        # Correct balance ledger:
        # debit only what the order actually consumed;
        # credit only what was received after fees.
        balances[source] = max(
            0.0,
            available - leg["input_used"],
        )

        balances[target] = (
            balances.get(target, 0.0) + leg["output_received"]
        )

        legs.append(leg)

    # The third leg must return the proceeds to USDT.
    if route[-1] != "USDT":
        raise ValueError("Route does not finish in USDT")

    final_value = portfolio_value_usdt(balances, tickers)

    pnl = final_value - START_CAPITAL_USDT
    profit_pct = (pnl / START_CAPITAL_USDT) * 100.0

    # Independent ledger reconciliation:
    # the sum of all asset balances must be non-negative and finite.
    for asset, amount in balances.items():
        if amount < -1e-10 or not (amount == amount):
            raise ValueError(f"Invalid balance ledger for {asset}")

    return {
        "route": route,
        "legs": legs,
        "balances": balances,
        "final_value_usdt": final_value,
        "pnl_usdt": pnl,
        "net_profit_pct": profit_pct,
        "fully_validated": True,
    }


# ============================================================
# SCAN CYCLE
# ============================================================

def scan_once():
    global cycle_number, latest_status

    cycle_number += 1
    started = time.time()

    report = {
        "cycle": cycle_number,
        "time_utc": utc_now(),
        "mode": "READ-ONLY - NO ORDERS OR FUND MOVEMENT",
        "scan_interval_seconds": SCAN_INTERVAL,
        "active_spot_markets": len(markets),
        "market_assets": len(market_assets),
        "triangular_assets": len(triangular_assets),
        "triangles_discovered": len(all_routes) // 2,
        "directed_routes_discovered": len(all_routes),
        "routes_ticker_screened": 0,
        "routes_selected_for_validation": 0,
        "routes_fully_validated": 0,
        "profitable_routes": 0,
        "best_opportunity": None,
        "errors": [],
    }

    try:
        tickers = exchange.fetch_tickers()

        screened = []

        # Screen every discovered directed USDT triangle.
        for route in all_routes:
            result = screen_route(route, tickers)

            if result is not None:
                screened.append(result)

        report["routes_ticker_screened"] = len(screened)

        # Do not discard every route simply because its preliminary
        # ticker estimate is below the profit threshold.
        # Rank all screenable routes and deeply validate the best shortlist.
        screened.sort(
            key=lambda item: item["ticker_estimate_pct"],
            reverse=True,
        )

        candidates = screened[:CANDIDATE_ROUTES_PER_CYCLE]

        report["routes_selected_for_validation"] = len(candidates)

        validated = []

        for candidate in candidates:
            try:
                result = evaluate_route(candidate["route"], tickers)
                result["ticker_estimate_pct"] = (
                    candidate["ticker_estimate_pct"]
                )
                validated.append(result)

                report["routes_fully_validated"] += 1

            except Exception as exc:
                report["errors"].append(
                    f"{' -> '.join(candidate['route'])}: {str(exc)}"
                )

        profitable = [
            item for item in validated
            if item["net_profit_pct"] >= MIN_NET_PROFIT_PCT
        ]

        profitable.sort(
            key=lambda item: item["net_profit_pct"],
            reverse=True,
        )

        report["profitable_routes"] = len(profitable)

        if profitable:
            report["best_opportunity"] = profitable[0]

        report["validated_results"] = validated[:10]

    except Exception as exc:
        report["errors"].append(str(exc))
        logging.exception("Scan cycle failed")

    report["scan_duration_seconds"] = round(
        time.time() - started, 3
    )

    latest_status = report

    logging.info(
        "Cycle %s | discovered=%s | ticker-screened=%s | "
        "selected=%s | validated=%s | profitable=%s | duration=%.2fs",
        cycle_number,
        report["directed_routes_discovered"],
        report["routes_ticker_screened"],
        report["routes_selected_for_validation"],
        report["routes_fully_validated"],
        report["profitable_routes"],
        report["scan_duration_seconds"],
    )

    send_cycle_report(report)

    return report


# ============================================================
# REPORTING
# ============================================================

def format_opportunity(item):
    route_text = " -> ".join(item["route"])

    lines = [
        "VERIFIED TRIANGULAR OPPORTUNITY",
        f"Route: {route_text}",
        f"Starting capital: {START_CAPITAL_USDT:.8f} USDT",
        f"Final portfolio value: {item['final_value_usdt']:.8f} USDT",
        f"Net P/L: {item['pnl_usdt']:.8f} USDT",
        f"Net profit: {item['net_profit_pct']:.5f}%",
        "",
        "THREE VALIDATED LEGS:",
    ]

    for number, leg in enumerate(item["legs"], start=1):
        lines.extend([
            f"{number}. {leg['source']} -> {leg['target']}",
            f"   Market: {leg['symbol']}",
            f"   Side: {leg['side'].upper()}",
            f"   Fee: {leg['fee_rate'] * 100:.5f}%",
            f"   Book age: {leg['book_age_seconds']:.3f}s",
            f"   Depth slippage: {leg['slippage_pct']:.5f}%",
        ])

    lines.extend([
        "",
        "All three legs passed order-book, fee, precision and "
        "minimum-trade checks.",
        "READ-ONLY: MATU DID NOT PLACE ORDERS.",
    ])

    return "\n".join(lines)


def send_cycle_report(report):
    lines = [
        "MATU - BITGET SPOT TRIANGULAR SCANNER",
        f"Cycle: #{report['cycle']}",
        f"Time UTC: {report['time_utc']}",
        f"Mode: {report['mode']}",
        f"Scan interval: {report['scan_interval_seconds']} seconds",
        f"Starting capital: {START_CAPITAL_USDT:.8f} USDT",
        "",
        f"Active Spot markets: {report['active_spot_markets']}",
        f"Assets in market graph: {report['market_assets']}",
        f"Assets in complete triangles: {report['triangular_assets']}",
        f"Triangles discovered: {report['triangles_discovered']}",
        f"Directed routes discovered: {report['directed_routes_discovered']}",
        f"Routes ticker-screened: {report['routes_ticker_screened']}",
        f"Selected for deep validation: {report['routes_selected_for_validation']}",
        f"Fully validated: {report['routes_fully_validated']}",
        f"Profitable after validation: {report['profitable_routes']}",
        f"Minimum net profit threshold: {MIN_NET_PROFIT_PCT:.4f}%",
        f"Scan duration: {report['scan_duration_seconds']} seconds",
    ]

    best = report.get("best_opportunity")

    if best:
        lines.extend(["", format_opportunity(best)])
    else:
        lines.extend([
            "",
            "No route passed all validation checks at the required "
            "net-profit threshold in this cycle.",
        ])

    if report["errors"]:
        lines.extend([
            "",
            f"Validation errors: {len(report['errors'])}",
        ])

        for error in report["errors"][:8]:
            lines.append(f"- {error[:250]}")

    lines.extend([
        "",
        "IMPORTANT:",
        "Ticker estimates are preliminary only.",
        "Only fully validated routes can be called profitable.",
        "Residual asset valuation uses ticker prices and is an estimate.",
        "MATU IS READ-ONLY. NO ORDERS WERE PLACED.",
    ])

    telegram_send_long("\n".join(lines))

    # Send a separate detailed alert for the best verified opportunity.
    if best:
        telegram_send_long(format_opportunity(best))


# ============================================================
# CONTINUOUS SCANNER
# ============================================================

def scanner_loop():
    logging.info("MATU scanner thread started")

    while True:
        cycle_started = time.time()

        try:
            scan_once()
        except Exception:
            logging.exception("Unexpected scanner loop error")

        elapsed = time.time() - cycle_started
        time.sleep(max(0.1, SCAN_INTERVAL - elapsed))


def start_scanner_once():
    global scanner_started

    with scanner_lock:
        if scanner_started:
            return

        scanner_started = True

        thread = threading.Thread(
            target=scanner_loop,
            daemon=True,
            name="MATU-Scanner",
        )
        thread.start()


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME,
        "status": "running",
        "strategy": "Bitget Spot triangular arbitrage only",
        "mode": "READ-ONLY",
        "scan_interval_seconds": SCAN_INTERVAL,
        "starting_capital_usdt": START_CAPITAL_USDT,
        "message": "MATU does not place orders or move funds.",
    })


@app.route("/ping")
def ping():
    return jsonify({
        "status": "ok",
        "time_utc": utc_now(),
    })


@app.route("/status")
def status():
    return jsonify({
        "app": APP_NAME,
        "scanner_started": scanner_started,
        "scan_interval_seconds": SCAN_INTERVAL,
        "starting_capital_usdt": START_CAPITAL_USDT,
        "active_spot_markets": len(markets),
        "market_assets": len(market_assets),
        "triangular_assets": len(triangular_assets),
        "directed_routes": len(all_routes),
        "latest_cycle": latest_status,
        "mode": "READ-ONLY",
    })


@app.route("/markets")
def markets_endpoint():
    return jsonify({
        "exchange": "Bitget",
        "market_type": "Spot",
        "active_spot_markets": len(markets),
        "symbols": sorted(markets.keys()),
        "market_assets": sorted(market_assets),
        "triangular_assets": sorted(triangular_assets),
        "directed_usdt_routes": [
            " -> ".join(route) for route in all_routes
        ],
    })


# ============================================================
# STARTUP
# ============================================================

def initialize():
    global exchange

    exchange = create_exchange()

    load_all_spot_markets()

    if not all_routes:
        raise RuntimeError(
            "No complete USDT triangular Spot routes were discovered."
        )

    start_scanner_once()


if __name__ == "__main__":
    initialize()

    app.run(
        host="0.0.0.0",
        port=PORT,
        threaded=True,
        use_reloader=False,
    )
else:
    # Render/Gunicorn imports app.py. Initialize once in its worker.
    initialize()
