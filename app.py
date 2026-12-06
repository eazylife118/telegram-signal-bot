import os
import time
import logging
import threading
from datetime import datetime, timezone
from itertools import combinations, permutations

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET TRIANGULAR ARBITRAGE VALIDATION SCANNER
# STAGE 1: USDT, BTC, ETH, SOL
# READ-ONLY: NEVER PLACES ORDERS OR MOVES FUNDS
# ============================================================

APP_NAME = "MATU"
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
FEE_REFRESH_SECONDS = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY_SECONDS = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))
SYMBOL_RULES_REFRESH_SECONDS = max(300, int(os.getenv("SYMBOL_RULES_REFRESH_SECONDS", "3600")))
SYMBOL_RULES_RETRY_SECONDS = max(60, int(os.getenv("SYMBOL_RULES_RETRY_SECONDS", "300")))
START_CAPITAL_USDT = max(
    1.0,
    float(os.getenv("START_CAPITAL_USDT", os.getenv("START_AMOUNT_USDT", "20")))
)
ORDER_BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_DATA_AGE_SECONDS = max(1, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_DEPTH_SLIPPAGE_PCT = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.5")))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
SEND_CYCLE_REPORTS = os.getenv("SEND_CYCLE_REPORTS", "true").lower() == "true"
PORT = int(os.getenv("PORT", "10000"))

# Stage 1 only. Expand after this stage has been validated.
ASSETS = {"USDT", "BTC", "ETH", "SOL"}

# Telegram messages are kept below Telegram's 4096-character message limit.
TELEGRAM_CHUNK_SIZE = 3800
EPSILON = 1e-12

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(APP_NAME)

app = Flask(__name__)
state_lock = threading.Lock()
state = {
    "app": APP_NAME,
    "mode": "READ-ONLY",
    "running": False,
    "cycle": 0,
    "last_scan_utc": None,
    "assets": sorted(ASSETS),
    "routes_discovered": 0,
    "markets": {},
    "routes": [],
    "best_opportunity": None,
    "last_error": None,
    "telegram_last_delivery": None,
    "symbol_rules_loaded": False,
    "symbol_rules_count": 0,
    "symbol_rules_last_error": None,
}

exchange = None
market_symbols = set()
ROUTES = []
fees = {}
fee_status = {}
last_fee_refresh = 0.0
symbol_rules = {}
last_symbol_rules_refresh = 0.0
symbol_rules_last_error = None
telegram_session = requests.Session()
public_session = requests.Session()
BITGET_SPOT_SYMBOLS_URL = "https://api.bitget.com/api/v2/spot/public/symbols"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def send_telegram(message):
    token = os.getenv("BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
    if not token or not chat_id:
        log.warning("Telegram not configured: set BOT_TOKEN and TELEGRAM_CHAT_ID (or CHAT_ID).")
        return False
    try:
        response = telegram_session.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message, "disable_web_page_preview": True},
            timeout=15,
        )
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            log.warning("Telegram API did not confirm message delivery: %s", result)
            return False
        return True
    except Exception as exc:
        log.warning("Telegram send failed: %s", exc)
        return False


def send_telegram_report(lines):
    """Send a complete report in ordered chunks to avoid Telegram's size limit."""
    chunks = []
    current = ""
    for line in lines:
        candidate = line if not current else current + "\n" + line
        if len(candidate) > TELEGRAM_CHUNK_SIZE and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)

    success = True
    total = len(chunks)
    for index, chunk in enumerate(chunks, 1):
        prefix = f"MATU REPORT PART {index}/{total}\n" if total > 1 else ""
        if not send_telegram(prefix + chunk):
            success = False
        if index < total:
            time.sleep(0.25)
    return success


def create_exchange():
    config = {
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "spot"},
    }
    key = os.getenv("BITGET_API_KEY")
    secret = os.getenv("BITGET_SECRET")
    password = os.getenv("BITGET_PASSPHRASE") or os.getenv("BITGET_PASSWORD")
    if key and secret and password:
        config.update({"apiKey": key, "secret": secret, "password": password})
        log.info("Bitget credentials detected; account-specific fee lookup enabled.")
    else:
        log.warning(
            "Bitget credentials incomplete. Public market data may work, "
            "but account-specific fees will remain UNVERIFIED."
        )
    return ccxt.bitget(config)


def symbol_for_conversion(source, target):
    """Return active market symbol used to convert source into target."""
    direct = f"{target}/{source}"  # source is quote; buy target base
    inverse = f"{source}/{target}"  # source is base; sell into target quote
    if direct in market_symbols:
        return direct
    if inverse in market_symbols:
        return inverse
    return None


def discover_routes():
    """Find every complete three-asset triangle and all six directed routes."""
    discovered = []
    for triangle in combinations(sorted(ASSETS), 3):
        a, b, c = triangle
        if not (
            symbol_for_conversion(a, b)
            and symbol_for_conversion(b, c)
            and symbol_for_conversion(c, a)
        ):
            continue
        for order in permutations((a, b, c), 3):
            discovered.append([order[0], order[1], order[2], order[0]])
    unique = {tuple(route): route for route in discovered}
    return [unique[key] for key in sorted(unique)]


def load_markets():
    global market_symbols, ROUTES
    exchange.load_markets(reload=True)
    refresh_symbol_rules(force=True)
    market_symbols = set()
    for symbol, market in exchange.markets.items():
        market_id = str(market.get("id") or symbol.replace("/", "")).upper()
        official_status = (symbol_rules.get(market_id) or {}).get("status")
        official_status_ok = official_status in (None, "", "online", "normal", "1")
        if (
            market.get("spot") is True
            and market.get("active") is True
            and official_status_ok
            and market.get("base") in ASSETS
            and market.get("quote") in ASSETS
        ):
            market_symbols.add(symbol)
    ROUTES = discover_routes()
    log.info("Eligible active Spot markets among stage-one assets: %s", len(market_symbols))
    log.info("Dynamic triangles discovered: %s", len(ROUTES) // 6)
    log.info("Directed routes discovered: %s", len(ROUTES))
    for route in ROUTES:
        log.info("Route discovered: %s", " -> ".join(route))


def required_symbols_for_routes():
    required = set()
    for route in ROUTES:
        for source, target in zip(route, route[1:]):
            symbol = symbol_for_conversion(source, target)
            if symbol:
                required.add(symbol)
    return sorted(required)


def valuation_symbols():
    """Markets used only to value each starting asset at START_CAPITAL_USDT."""
    symbols = set()
    for asset in ASSETS:
        if asset == "USDT":
            continue
        symbol = symbol_for_conversion(asset, "USDT")
        if symbol:
            symbols.add(symbol)
    return sorted(symbols)


def refresh_fees(force=False):
    global fees, fee_status, last_fee_refresh
    now = time.time()
    required = required_symbols_for_routes()
    interval = (
        FEE_REFRESH_SECONDS
        if required and all(fee_status.get(s) == "VERIFIED" for s in required)
        else FEE_RETRY_SECONDS
    )
    if not force and now - last_fee_refresh < interval:
        return
    for symbol in required:
        try:
            result = exchange.fetch_trading_fee(symbol)
            taker = result.get("taker")
            if taker is None:
                raise ValueError("Bitget did not return a taker fee")
            taker = float(taker)
            if not 0 <= taker < 0.1:
                raise ValueError(f"Unexpected taker fee value: {taker}")
            fees[symbol] = taker
            fee_status[symbol] = "VERIFIED"
            log.info("Fee verified | %s | taker=%.6f", symbol, taker)
        except Exception as exc:
            fee_status[symbol] = "UNVERIFIED"
            fees.pop(symbol, None)
            log.warning("Fee verification failed | %s | %s", symbol, exc)
    last_fee_refresh = now


def refresh_symbol_rules(force=False):
    """Fetch Bitget's official Spot symbol rules, including minTradeUSDT.

    Bitget documents minTradeAmount as obsolete and directs users to
    minTradeUSDT for the current Spot minimum order value.
    """
    global symbol_rules, last_symbol_rules_refresh, symbol_rules_last_error
    now = time.time()
    interval = (
        SYMBOL_RULES_RETRY_SECONDS
        if not symbol_rules or symbol_rules_last_error
        else SYMBOL_RULES_REFRESH_SECONDS
    )
    if not force and now - last_symbol_rules_refresh < interval:
        return bool(symbol_rules)

    try:
        response = public_session.get(BITGET_SPOT_SYMBOLS_URL, timeout=15)
        response.raise_for_status()
        payload = response.json()
        if str(payload.get("code")) != "00000":
            raise ValueError(
                f"Bitget symbol-rules API returned code={payload.get('code')}: "
                f"{payload.get('msg', 'unknown error')}"
            )
        rows = payload.get("data") or []
        parsed = {}
        for row in rows:
            symbol_id = str(row.get("symbol") or "").upper()
            if not symbol_id:
                continue
            raw_min_usdt = row.get("minTradeUSDT")
            try:
                min_trade_usdt = float(raw_min_usdt) if raw_min_usdt not in (None, "") else None
                if min_trade_usdt is not None and min_trade_usdt <= 0:
                    min_trade_usdt = None
            except (TypeError, ValueError):
                min_trade_usdt = None
            parsed[symbol_id] = {
                "min_trade_usdt": min_trade_usdt,
                "min_trade_amount_legacy": row.get("minTradeAmount"),
                "quantity_precision": row.get("quantityPrecision"),
                "price_precision": row.get("pricePrecision"),
                "status": str(row.get("status") or "").lower(),
                "base_coin": row.get("baseCoin"),
                "quote_coin": row.get("quoteCoin"),
            }
        if not parsed:
            raise ValueError("Bitget symbol-rules API returned no usable Spot symbols")
        symbol_rules = parsed
        last_symbol_rules_refresh = now
        symbol_rules_last_error = None
        log.info("Loaded official Bitget Spot symbol rules: %s symbols", len(symbol_rules))
        return True
    except Exception as exc:
        symbol_rules_last_error = str(exc)
        last_symbol_rules_refresh = now
        log.warning("Bitget Spot symbol-rules refresh failed: %s", exc)
        return bool(symbol_rules)


def timestamp_age_ms(timestamp):
    if timestamp is None:
        return None
    try:
        ts = float(timestamp)
        if ts > 10_000_000_000:
            ts /= 1000.0
        return max(0.0, time.time() - ts)
    except (TypeError, ValueError):
        return None


def get_book(symbol):
    book = exchange.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    return book, timestamp_age_ms(book.get("timestamp"))


def market_constraints(symbol):
    """Combine CCXT precision/quantity limits with Bitget's official Spot rules."""
    market = exchange.market(symbol)
    limits = market.get("limits") or {}
    amount_limits = limits.get("amount") or {}
    market_id = str(market.get("id") or symbol.replace("/", "")).upper()
    rules = symbol_rules.get(market_id, {})
    exchange_status = rules.get("status") or None
    status_allows_trading = exchange_status in (None, "", "online", "normal", "1")
    active_spot = (
        market.get("spot") is True
        and market.get("active") is True
        and status_allows_trading
    )
    min_amount = amount_limits.get("min")
    min_trade_usdt = rules.get("min_trade_usdt")
    return {
        "market": market,
        "min_amount": min_amount,
        "min_trade_usdt": min_trade_usdt,
        "legacy_min_trade_amount": rules.get("min_trade_amount_legacy"),
        "quantity_precision": rules.get("quantity_precision"),
        "exchange_symbol_status": exchange_status or "NOT_RETURNED",
        "symbol_rules_available": bool(rules),
        "active_spot": active_spot,
    }


def quote_value_in_usdt(quote_asset, quote_amount, books):
    """Value a quote-currency notional in USDT for Bitget's minTradeUSDT check."""
    if quote_amount <= 0:
        return 0.0
    if quote_asset == "USDT":
        return quote_amount

    valuation_symbol = symbol_for_conversion(quote_asset, "USDT")
    if not valuation_symbol or valuation_symbol not in books:
        raise ValueError(f"No USDT valuation book for quote asset {quote_asset}")
    book, age = books[valuation_symbol]
    if age is None or age > MAX_DATA_AGE_SECONDS:
        raise ValueError(f"Stale or timestamp-unavailable quote valuation book {valuation_symbol}")

    valuation_market = exchange.market(valuation_symbol)
    base, quote = valuation_market["base"], valuation_market["quote"]
    bids = book.get("bids") or []
    if not bids:
        raise ValueError(f"No bids in quote valuation book {valuation_symbol}")
    best_bid = float(bids[0][0])
    if best_bid <= 0:
        raise ValueError(f"Invalid best bid in quote valuation book {valuation_symbol}")

    if base == quote_asset and quote == "USDT":
        return quote_amount * best_bid
    if base == "USDT" and quote == quote_asset:
        return quote_amount / best_bid
    raise ValueError(f"{valuation_symbol} cannot value {quote_asset} in USDT")


def format_order_amount(symbol, amount):
    """Use CCXT's exchange-specific amount precision formatter."""
    if amount <= 0:
        raise ValueError("Order amount is not positive")
    formatted_text = exchange.amount_to_precision(symbol, amount)
    formatted = float(formatted_text)
    if formatted <= 0:
        raise ValueError("Amount becomes zero at Bitget amount precision")
    # Precision formatting must never increase the amount beyond available funds.
    if formatted > amount * (1.0 + 1e-12):
        raise ValueError("Precision-formatted amount exceeds available amount")
    return formatted, formatted_text


def check_minimums(symbol, order_amount, quote_notional, books):
    info = market_constraints(symbol)
    if not info["active_spot"]:
        raise ValueError(f"{symbol} is not an active Spot market")

    min_amount = info["min_amount"]
    market = info["market"]
    min_trade_usdt = info["min_trade_usdt"]
    quote_value_usdt = quote_value_in_usdt(market["quote"], quote_notional, books)

    if min_amount is not None and order_amount + EPSILON < float(min_amount):
        raise ValueError(
            f"Below minimum quantity: {order_amount:.12g} < {float(min_amount):.12g}"
        )
    if min_trade_usdt is not None and quote_value_usdt + EPSILON < min_trade_usdt:
        raise ValueError(
            f"Below Bitget minimum order value: {quote_value_usdt:.8g} USDT "
            f"< {min_trade_usdt:.8g} USDT"
        )

    # Bitget marks minTradeAmount as obsolete for Spot and directs users to
    # minTradeUSDT. If CCXT provides an explicit amount minimum, it is checked;
    # otherwise quantity precision plus the current USDT notional minimum apply.
    quantity_status = "PASS" if min_amount is not None else "NOT_PUBLISHED"
    value_status = "PASS" if min_trade_usdt is not None else "NOT_PROVIDED"
    return {
        "minimum_quantity_status": quantity_status,
        "minimum_quantity": min_amount,
        "minimum_order_value_status": value_status,
        "minimum_order_value_usdt": min_trade_usdt,
        "actual_order_value_usdt": quote_value_usdt,
        "quantity_precision_status": "PASS",
        "exchange_minimums_fully_confirmed": min_trade_usdt is not None,
        "exchange_symbol_status": info["exchange_symbol_status"],
    }


def consume_bids(base_amount, bids):
    remaining = base_amount
    quote_received = 0.0
    filled_base = 0.0
    for price, quantity in bids:
        price, quantity = float(price), float(quantity)
        if price <= 0 or quantity <= 0:
            continue
        take = min(remaining, quantity)
        quote_received += take * price
        filled_base += take
        remaining -= take
        if remaining <= max(EPSILON, base_amount * 1e-10):
            break
    if remaining > max(EPSILON, base_amount * 1e-10):
        raise ValueError("Insufficient bid depth for precision-adjusted full quantity")
    return quote_received, filled_base


def consume_asks_for_base(base_amount, asks):
    remaining = base_amount
    quote_spent = 0.0
    filled_base = 0.0
    for price, quantity in asks:
        price, quantity = float(price), float(quantity)
        if price <= 0 or quantity <= 0:
            continue
        take = min(remaining, quantity)
        quote_spent += take * price
        filled_base += take
        remaining -= take
        if remaining <= max(EPSILON, base_amount * 1e-10):
            break
    if remaining > max(EPSILON, base_amount * 1e-10):
        raise ValueError("Insufficient ask depth for precision-adjusted full quantity")
    return quote_spent, filled_base


def convert_with_book(amount_in, source, target, symbol, book, fee_rate, books):
    """
    Simulate a precision-adjusted Spot market order using the live book.
    Fees are conservatively deducted from the received asset. Bitget account
    fee-token/discount settings can alter the actual fee currency; this scanner
    does not assume a BGB discount or claim to read account fee-deduction mode.
    """
    info = market_constraints(symbol)
    market = info["market"]
    base, quote = market["base"], market["quote"]
    if not info["active_spot"]:
        raise ValueError(f"{symbol} is not an active Spot market")

    if source == base and target == quote:
        # Selling: order amount is the base quantity being sold.
        order_amount, precision_text = format_order_amount(symbol, amount_in)
        bids = book.get("bids") or []
        if not bids:
            raise ValueError("No bid levels")
        gross_received, filled = consume_bids(order_amount, bids)
        if filled <= 0:
            raise ValueError("No base quantity filled")
        average_price = gross_received / filled
        best_price = float(bids[0][0])
        slippage_pct = max(0.0, (best_price - average_price) / best_price * 100.0)
        quote_notional = gross_received
        rounding_remainder = max(0.0, amount_in - order_amount)

    elif source == quote and target == base:
        # Buying: derive affordable base quantity, round it down to Bitget
        # precision, then recalculate the exact quote cost for that quantity.
        asks = book.get("asks") or []
        if not asks:
            raise ValueError("No ask levels")

        remaining_quote = amount_in
        estimated_base = 0.0
        for price, quantity in asks:
            price, quantity = float(price), float(quantity)
            if price <= 0 or quantity <= 0:
                continue
            level_cost = price * quantity
            take_cost = min(remaining_quote, level_cost)
            estimated_base += take_cost / price
            remaining_quote -= take_cost
            if remaining_quote <= max(EPSILON, amount_in * 1e-10):
                break
        if remaining_quote > max(EPSILON, amount_in * 1e-10):
            raise ValueError("Insufficient ask depth for full quote input")

        order_amount, precision_text = format_order_amount(symbol, estimated_base)
        quote_notional, filled = consume_asks_for_base(order_amount, asks)
        if quote_notional > amount_in * (1.0 + 1e-10):
            raise ValueError("Precision-adjusted buy exceeds available quote balance")
        if filled <= 0:
            raise ValueError("No base quantity filled")
        average_price = quote_notional / filled
        best_price = float(asks[0][0])
        slippage_pct = max(0.0, (average_price - best_price) / best_price * 100.0)
        gross_received = filled
        rounding_remainder = max(0.0, amount_in - quote_notional)

    else:
        raise ValueError(f"Pair {symbol} cannot convert {source} to {target}")

    if slippage_pct > MAX_DEPTH_SLIPPAGE_PCT:
        raise ValueError(
            f"Slippage {slippage_pct:.4f}% exceeds "
            f"{MAX_DEPTH_SLIPPAGE_PCT:.4f}%"
        )

    minimums = check_minimums(symbol, order_amount, quote_notional, books)
    net_received = gross_received * (1.0 - fee_rate)

    return {
        "symbol": symbol,
        "from": source,
        "to": target,
        "input": amount_in,
        "order_amount": order_amount,
        "precision_formatted_amount": precision_text,
        "gross_output": gross_received,
        "fee_rate": fee_rate,
        "fee_assumption": "deducted_from_received_asset",
        "estimated_fee_amount": gross_received * fee_rate,
        "net_output": net_received,
        "quote_notional": quote_notional,
        "rounding_or_unspent_remainder": rounding_remainder,
        "average_price": average_price,
        "slippage_pct": slippage_pct,
        **minimums,
        "leg_validation": "PASS",
    }


def starting_amount_for_asset(asset, books):
    """Value each starting asset at the same USDT-equivalent capital."""
    if asset == "USDT":
        return START_CAPITAL_USDT, 1.0

    symbol = symbol_for_conversion(asset, "USDT")
    if not symbol:
        raise ValueError(f"No active {asset}/USDT valuation market")
    if symbol not in books:
        raise ValueError(f"No valuation order book for {asset} ({symbol})")

    book, age = books[symbol]
    if age is None:
        raise ValueError(f"Exchange timestamp unavailable for valuation pair {symbol}")
    if age > MAX_DATA_AGE_SECONDS:
        raise ValueError(f"Stale valuation order book for {symbol}: {age:.2f}s")

    market = exchange.market(symbol)
    base, quote = market["base"], market["quote"]
    bids, asks = book.get("bids") or [], book.get("asks") or []
    if not bids or not asks:
        raise ValueError(f"Empty valuation order book for {symbol}")

    best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
    if best_bid <= 0 or best_ask <= 0 or best_bid > best_ask:
        raise ValueError(f"Invalid valuation prices for {symbol}")
    midpoint = (best_bid + best_ask) / 2.0

    if base == asset and quote == "USDT":
        usdt_per_asset = midpoint
    elif base == "USDT" and quote == asset:
        usdt_per_asset = 1.0 / midpoint
    else:
        raise ValueError(f"{symbol} is not a valid {asset}/USDT valuation pair")
    if usdt_per_asset <= 0:
        raise ValueError(f"Invalid USDT valuation for {asset}")
    return START_CAPITAL_USDT / usdt_per_asset, usdt_per_asset


def conservative_asset_value_usdt(asset, amount, books):
    """
    Conservative top-of-book mark-to-market in USDT.
    This is an estimate, not a guarantee that a small balance can be liquidated.
    """
    if amount <= EPSILON:
        return 0.0
    if asset == "USDT":
        return amount

    symbol = symbol_for_conversion(asset, "USDT")
    if not symbol or symbol not in books:
        raise ValueError(f"No USDT valuation market/book for leftover {asset}")

    book, age = books[symbol]
    if age is None or age > MAX_DATA_AGE_SECONDS:
        raise ValueError(f"Stale or timestamp-unavailable valuation book for {asset}")

    market = exchange.market(symbol)
    base, quote = market["base"], market["quote"]
    bids, asks = book.get("bids") or [], book.get("asks") or []
    fee_rate = fees.get(symbol)
    if fee_rate is None or fee_status.get(symbol) != "VERIFIED":
        raise ValueError(f"Fee is not verified for leftover valuation market {symbol}")

    if base == asset and quote == "USDT":
        if not bids:
            raise ValueError(f"No bids for leftover valuation market {symbol}")
        return amount * float(bids[0][0]) * (1.0 - fee_rate)

    if base == "USDT" and quote == asset:
        if not bids:
            raise ValueError(f"No bids for leftover valuation market {symbol}")
        return (amount / float(bids[0][0])) * (1.0 - fee_rate)

    raise ValueError(f"{symbol} cannot value {asset} in USDT")


def evaluate_route(route, books, start_amount, start_value_usdt, start_price_usdt):
    amount_to_next_leg = start_amount
    balances = {route[0]: start_amount}
    legs = []

    for leg_number, (source, target) in enumerate(zip(route, route[1:]), 1):
        symbol = symbol_for_conversion(source, target)
        if not symbol:
            raise ValueError(f"Missing active Spot pair for {source} to {target}")
        if fee_status.get(symbol) != "VERIFIED" or symbol not in fees:
            raise ValueError(f"Fee not verified for {symbol}")
        if symbol not in books:
            raise ValueError(f"No live order book for {symbol}")

        book, age = books[symbol]
        if age is None:
            raise ValueError(f"Exchange timestamp unavailable for {symbol}")
        if age > MAX_DATA_AGE_SECONDS:
            raise ValueError(f"Stale order book for {symbol}: {age:.2f}s")

        leg = convert_with_book(amount_to_next_leg, source, target, symbol, book, fees[symbol], books)
        leg["leg_number"] = leg_number
        leg["order_book_age_seconds"] = round(age, 3)
        leg["order_book_freshness_status"] = "PASS"
        leg["fee_verification_status"] = "PASS"

        market = exchange.market(symbol)
        source_spent = (
            leg["order_amount"] if source == market["base"]
            else leg["quote_notional"]
        )
        balances[source] = max(0.0, balances.get(source, 0.0) - source_spent)
        balances[target] = balances.get(target, 0.0) + leg["net_output"]

        leg["source_amount_spent"] = source_spent
        leg["source_balance_remaining"] = balances[source]
        legs.append(leg)
        amount_to_next_leg = leg["net_output"]

    balance_values = {}
    total_final_value_usdt = 0.0
    for asset, balance in balances.items():
        if balance <= EPSILON:
            continue
        value = conservative_asset_value_usdt(asset, balance, books)
        balance_values[asset] = {"amount": balance, "value_usdt": value}
        total_final_value_usdt += value

    net_profit_usdt = total_final_value_usdt - start_value_usdt
    profit_pct = net_profit_usdt / start_value_usdt * 100.0 if start_value_usdt > 0 else -100.0

    all_leg_checks_pass = len(legs) == 3 and all(
        leg["leg_validation"] == "PASS"
        and leg["fee_verification_status"] == "PASS"
        and leg["order_book_freshness_status"] == "PASS"
        for leg in legs
    )
    all_minimums_confirmed = all(
        leg["exchange_minimums_fully_confirmed"] for leg in legs
    )
    fully_validated = all_leg_checks_pass and all_minimums_confirmed

    if not all_leg_checks_pass:
        status = "VALIDATION_FAILED"
    elif not all_minimums_confirmed:
        status = "VALIDATION_INCOMPLETE"
    elif profit_pct >= MIN_NET_PROFIT_PCT:
        status = "PROFITABLE"
    else:
        status = "NOT_PROFITABLE"

    return {
        "route": " -> ".join(route),
        "starting_asset": route[0],
        "start_amount": start_amount,
        "start_value_usdt": start_value_usdt,
        "start_price_usdt": start_price_usdt,
        "final_amount": amount_to_next_leg,
        "final_balances": balances,
        "final_balance_valuations": balance_values,
        "final_portfolio_value_usdt": total_final_value_usdt,
        "net_profit_usdt_estimate": net_profit_usdt,
        "net_profit_pct": profit_pct,
        "legs": legs,
        "all_three_legs_validated": all_leg_checks_pass,
        "all_exchange_minimums_confirmed": all_minimums_confirmed,
        "fully_validated": fully_validated,
        "status": status,
    }


def build_report(snapshot):
    cycle = snapshot["cycle"]
    lines = [
        "MATU - BITGET TRIANGULAR ARBITRAGE VALIDATION",
        f"Cycle: #{cycle}",
        f"Time UTC: {snapshot['scan_time_utc']}",
        f"Mode: READ-ONLY - NO ORDERS OR FUND MOVEMENT",
        f"Scan interval: {SCAN_INTERVAL}s",
        f"Assets: {', '.join(snapshot['assets'])}",
        f"Active Spot markets: {snapshot['eligible_spot_markets']}",
        f"Triangles discovered: {snapshot['triangles_discovered']}",
        f"Directed routes tested: {snapshot['directed_routes_tested']}",
        f"Starting capital per route: {START_CAPITAL_USDT:.4f} USDT equivalent",
        f"Profitable routes above threshold ({MIN_NET_PROFIT_PCT:.4f}%): {snapshot['profitable_routes']}",
        f"Routes fully validated (all checks + exchange minimums supplied): {snapshot['fully_validated_routes']}",
        f"Routes with unavailable exchange minimum data: {snapshot['incomplete_validation_routes']}",
        "",
        "STARTING AMOUNTS (MIDPOINT VALUATION):",
    ]
    for asset in sorted(ASSETS):
        if asset in snapshot["starting_amounts"]:
            lines.append(
                f"{asset}: {snapshot['starting_amounts'][asset]:.12g} "
                f"(~{START_CAPITAL_USDT:.4f} USDT)"
            )
        else:
            lines.append(
                f"{asset}: UNAVAILABLE - "
                f"{snapshot['starting_amount_errors'].get(asset, 'unknown')}"
            )

    lines.extend(["", "PAIR CHECKS:"])
    for symbol, result in sorted(snapshot["markets"].items()):
        lines.append(
            f"{symbol} | market={result.get('market_status')} "
            f"| book={result.get('order_book_status', 'FAIL')} "
            f"| age={result.get('order_book_age_seconds', 'N/A')}s "
            f"| fee={result.get('fee_status')} "
            f"| taker={result.get('taker_fee', 'N/A')} "
            f"| minTradeUSDT={result.get('min_trade_usdt', 'N/A')} "
            f"| exchangeStatus={result.get('exchange_symbol_status', 'N/A')}"
        )
        if result.get("error"):
            lines.append(f"  ERROR: {result['error']}")

    lines.extend(["", "ROUTE AND THREE-LEG VALIDATION DETAILS:"])
    for item in snapshot["routes"]:
        lines.append("")
        if item.get("status") == "REJECTED":
            lines.append(f"{item['route']} | REJECTED")
            lines.append(f"Reason: {item.get('reason', 'Unknown')}")
            continue

        lines.append(
            f"{item['route']} | {item['status']} "
            f"| Portfolio net={item['net_profit_pct']:.5f}% "
            f"| P/L={item['net_profit_usdt_estimate']:.8f} USDT "
            f"| final portfolio={item['final_portfolio_value_usdt']:.8f} USDT"
        )
        for leg in item["legs"]:
            lines.append(
                f"  LEG {leg['leg_number']}: {leg['from']}->{leg['to']} "
                f"| {leg['symbol']} | fee={leg['fee_rate'] * 100:.4f}% "
                f"| qty={leg['precision_formatted_amount']} "
                f"| minQty={leg['minimum_quantity_status']} "
                f"| precision={leg['quantity_precision_status']} "
                f"| minValue={leg['minimum_order_value_status']} "
                f"| minOrderUSDT={leg.get('minimum_order_value_usdt', 'N/A')} "
                f"| actualValueUSDT={leg.get('actual_order_value_usdt', 'N/A'):.6g} "
                f"| bookAge={leg['order_book_age_seconds']:.2f}s "
                f"| slip={leg['slippage_pct']:.4f}% "
                f"| leg={leg['leg_validation']}"
            )
            lines.append(
                f"    quoteValue={leg['quote_notional']:.12g} "
                f"| estFee={leg['estimated_fee_amount']:.12g} {leg['to']} "
                f"| netReceived={leg['net_output']:.12g} {leg['to']} "
                f"| remainder={leg['rounding_or_unspent_remainder']:.12g}"
            )
        lines.append("  FINAL PORTFOLIO BALANCES (LEFTOVERS INCLUDED):")
        for asset, balance_info in item.get("final_balance_valuations", {}).items():
            lines.append(
                f"    {asset}: {balance_info['amount']:.12g} "
                f"(~{balance_info['value_usdt']:.8f} USDT)"
            )

    best = snapshot["best_opportunity"]
    lines.extend(["", "BEST OPPORTUNITY:"])
    if best:
        lines.append(
            f"{best['route']} | {best['net_profit_pct']:.5f}% "
            f"| ~{best['net_profit_usdt_estimate']:.8f} USDT estimated portfolio net profit"
        )
    else:
        lines.append("NO QUALIFIED OPPORTUNITY - no route cleared the net-profit threshold.")

    lines.extend([
        "",
        "IMPORTANT EXECUTION NOTES:",
        "â¢ All three legs are simulations using fetched order books; MATU places no orders.",
        "â¢ Fees are conservatively deducted from each leg's received asset; account fee currency is not verified.",
        "â¢ Profit includes leftover balances valued at conservative top-of-book USDT prices.",
        "â¢ Leftover valuation is mark-to-market only; tiny balances may not be independently liquidatable.",
        "â¢ Actual fee currency can depend on Bitget account fee-token/discount settings.",
        "â¢ Current Bitget Spot minTradeUSDT rules are fetched from the official public symbol endpoint; legacy minTradeAmount is obsolete.",
        "â¢ If Bitget does not publish an amount minimum for a Spot pair, quantity precision is enforced and the USDT notional minimum is checked.",
        "â¢ A read-only scan cannot guarantee a future fill or preserve prices after the scan.",
    ])
    return lines


def scan_once():
    with state_lock:
        state["cycle"] += 1
        cycle = state["cycle"]

    refresh_fees()
    refresh_symbol_rules()
    route_symbols = required_symbols_for_routes()
    all_symbols = sorted(set(route_symbols) | set(valuation_symbols()))
    books = {}
    market_results = {}

    for symbol in all_symbols:
        try:
            book, age = get_book(symbol)
            if age is None:
                timestamp_status = "UNAVAILABLE"
            elif age > MAX_DATA_AGE_SECONDS:
                timestamp_status = "STALE"
            else:
                timestamp_status = "FRESH"
            valid_sides = bool(book.get("bids")) and bool(book.get("asks"))
            market = exchange.market(symbol)
            active_spot = market_constraints(symbol)["active_spot"]
            market_results[symbol] = {
                "market_status": "ACTIVE_SPOT" if active_spot else "INACTIVE_OR_NOT_SPOT",
                "best_bid": book["bids"][0][0] if book.get("bids") else None,
                "best_ask": book["asks"][0][0] if book.get("asks") else None,
                "order_book_age_seconds": round(age, 3) if age is not None else None,
                "timestamp_status": timestamp_status,
                "order_book_status": (
                    "PASS"
                    if active_spot and valid_sides and timestamp_status == "FRESH"
                    else "FAIL"
                ),
                "fee_status": fee_status.get(symbol, "NOT_REQUIRED_FOR_VALUATION"),
                "taker_fee": fees.get(symbol),
                "min_trade_usdt": market_constraints(symbol).get("min_trade_usdt"),
                "exchange_symbol_status": market_constraints(symbol).get("exchange_symbol_status"),
            }
            books[symbol] = (book, age)
        except Exception as exc:
            market_results[symbol] = {
                "market_status": "UNKNOWN",
                "order_book_status": "FAIL",
                "error": str(exc),
                "fee_status": fee_status.get(symbol, "NOT_REQUIRED_FOR_VALUATION"),
            }

    starting_amounts = {}
    starting_prices = {}
    starting_errors = {}
    for asset in sorted(ASSETS):
        try:
            amount, usdt_per_asset = starting_amount_for_asset(asset, books)
            starting_amounts[asset] = amount
            starting_prices[asset] = usdt_per_asset
        except Exception as exc:
            starting_errors[asset] = str(exc)

    route_results = []
    for route in ROUTES:
        start_asset = route[0]
        if start_asset not in starting_amounts:
            route_results.append({
                "route": " -> ".join(route),
                "starting_asset": start_asset,
                "status": "REJECTED",
                "reason": starting_errors.get(start_asset, "Starting amount unavailable"),
            })
            continue
        try:
            route_results.append(evaluate_route(
                route,
                books,
                starting_amounts[start_asset],
                START_CAPITAL_USDT,
                starting_prices[start_asset],
            ))
        except Exception as exc:
            route_results.append({
                "route": " -> ".join(route),
                "starting_asset": start_asset,
                "start_amount": starting_amounts[start_asset],
                "start_value_usdt": START_CAPITAL_USDT,
                "status": "REJECTED",
                "reason": str(exc),
            })

    profitable = [
        item for item in route_results
        if item.get("status") == "PROFITABLE"
        and item.get("fully_validated") is True
    ]
    fully_validated = [
        item for item in route_results
        if item.get("fully_validated") is True
    ]
    incomplete_validation = [
        item for item in route_results
        if item.get("status") == "VALIDATION_INCOMPLETE"
    ]
    best = max(profitable, key=lambda item: item["net_profit_pct"]) if profitable else None

    snapshot = {
        "app": APP_NAME,
        "mode": "READ-ONLY",
        "cycle": cycle,
        "scan_time_utc": utc_now(),
        "starting_capital_usdt_equivalent": START_CAPITAL_USDT,
        "starting_amounts": starting_amounts,
        "starting_amount_errors": starting_errors,
        "assets": sorted(ASSETS),
        "eligible_spot_markets": len(market_symbols),
        "triangles_discovered": len(ROUTES) // 6,
        "directed_routes_tested": len(route_results),
        "markets_tested": len(all_symbols),
        "markets": market_results,
        "routes": route_results,
        "best_opportunity": best,
        "profitable_routes": len(profitable),
        "fully_validated_routes": len(fully_validated),
        "incomplete_validation_routes": len(incomplete_validation),
        "note": (
            "Read-only simulation. Precision-adjusted order quantities are used in "
            "the book calculation. Fees are deducted from received assets as a "
            "conservative assumption; actual account fee currency may differ."
        ),
    }

    with state_lock:
        state.update({
            "running": True,
            "last_scan_utc": snapshot["scan_time_utc"],
            "routes_discovered": len(ROUTES),
            "markets": market_results,
            "routes": route_results,
            "best_opportunity": best,
            "last_error": None,
            "symbol_rules_loaded": bool(symbol_rules),
            "symbol_rules_count": len(symbol_rules),
            "symbol_rules_last_error": symbol_rules_last_error,
        })

    report_lines = build_report(snapshot)
    report_text = "\n".join(report_lines)
    log.info(
        "Completed cycle #%s | routes=%s | fully_validated=%s | incomplete_validation=%s | profitable=%s",
        cycle, len(route_results), len(fully_validated), len(incomplete_validation), len(profitable)
    )
    if SEND_CYCLE_REPORTS:
        delivered = send_telegram_report(report_lines)
        with state_lock:
            state["telegram_last_delivery"] = {
                "cycle": cycle,
                "success": delivered,
                "time_utc": utc_now(),
            }
    return snapshot


def scanner_loop():
    global exchange
    while True:
        try:
            if exchange is None:
                exchange = create_exchange()
                load_markets()
                refresh_fees(force=True)
            scan_once()
        except Exception as exc:
            log.exception("Scanner cycle failed: %s", exc)
            error_lines = [
                "MATU - SCANNER ERROR",
                f"Time UTC: {utc_now()}",
                f"Error: {str(exc)[:2500]}",
                "Mode: READ-ONLY - NO TRADES",
                "MATU will attempt to reconnect and continue.",
            ]
            if SEND_CYCLE_REPORTS:
                send_telegram_report(error_lines)
            with state_lock:
                state["last_error"] = str(exc)
                state["running"] = False
            try:
                if exchange:
                    exchange.close()
            except Exception:
                pass
            exchange = None
            time.sleep(10)
        time.sleep(SCAN_INTERVAL)


@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME,
        "message": "Bitget triangular arbitrage validation scanner is running.",
        "mode": "READ-ONLY",
        "endpoints": ["/ping", "/status", "/markets"],
    })


@app.route("/ping")
def ping():
    return jsonify({"status": "ok", "app": APP_NAME, "time_utc": utc_now()})


@app.route("/status")
def status():
    with state_lock:
        return jsonify({
            "app": state["app"],
            "mode": state["mode"],
            "running": state["running"],
            "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"],
            "assets": state["assets"],
            "triangles_discovered": state.get("routes_discovered", 0) // 6,
            "directed_routes_discovered": state.get("routes_discovered", 0),
            "profitable_routes": sum(
                1 for route in state["routes"]
                if route.get("status") == "PROFITABLE" and route.get("fully_validated") is True
            ),
            "last_error": state["last_error"],
            "telegram_last_delivery": state.get("telegram_last_delivery"),
            "symbol_rules_loaded": bool(symbol_rules),
            "symbol_rules_count": len(symbol_rules),
            "symbol_rules_last_error": symbol_rules_last_error,
        })


@app.route("/markets")
def markets():
    with state_lock:
        return jsonify({
            "app": state["app"],
            "mode": state["mode"],
            "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"],
            "assets": state["assets"],
            "routes_discovered": state.get("routes_discovered", 0),
            "markets": state["markets"],
            "routes": state["routes"],
            "best_opportunity": state["best_opportunity"],
            "last_error": state["last_error"],
            "telegram_last_delivery": state.get("telegram_last_delivery"),
            "symbol_rules_loaded": bool(symbol_rules),
            "symbol_rules_count": len(symbol_rules),
            "symbol_rules_last_error": symbol_rules_last_error,
        })


def start_background_scanner():
    thread = threading.Thread(target=scanner_loop, name="matu-scanner", daemon=True)
    thread.start()


if __name__ == "__main__":
    start_background_scanner()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
