import os
import time
import logging
import threading
from datetime import datetime, timezone
from itertools import permutations
from collections import defaultdict

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - ALL ELIGIBLE BITGET SPOT TRIANGULAR ARBITRAGE SCANNER
# READ-ONLY: no order placement, transfers, or withdrawals.
#
# All active Spot markets -> complete triangles -> six directions.
# Ticker screening -> bounded fee lookups -> deep order-book checks.
# Three-leg simulation includes taker fees and leftover balances.
# ============================================================

APP_NAME = "MATU"
PORT = int(os.getenv("PORT", "10000"))
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
START_CAPITAL_USDT = max(1.0, float(os.getenv("START_CAPITAL_USDT", "20")))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
ORDER_BOOK_LIMIT = max(10, min(100, int(os.getenv("ORDER_BOOK_LIMIT", "20"))))
MAX_DATA_AGE_SECONDS = max(1.0, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_DEPTH_SLIPPAGE_PCT = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.50")))
CANDIDATE_ROUTES_PER_CYCLE = max(10, int(os.getenv("CANDIDATE_ROUTES_PER_CYCLE", "20")))
FEE_LOOKUPS_PER_CYCLE = max(1, int(os.getenv("FEE_LOOKUPS_PER_CYCLE", "20")))
FEE_REFRESH_SECONDS = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY_SECONDS = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))
SYMBOL_RULES_REFRESH_SECONDS = max(300, int(os.getenv("SYMBOL_RULES_REFRESH_SECONDS", "3600")))
SYMBOL_RULES_RETRY_SECONDS = max(60, int(os.getenv("SYMBOL_RULES_RETRY_SECONDS", "300")))
ALERT_COOLDOWN_SECONDS = max(60, int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800")))
SEND_CYCLE_REPORTS = os.getenv("SEND_CYCLE_REPORTS", "false").lower() == "true"
TELEGRAM_CHUNK_SIZE = 3800
EPSILON = 1e-12

BITGET_SPOT_SYMBOLS_URL = "https://api.bitget.com/api/v2/spot/public/symbols"
BITGET_SPOT_TICKERS_URL = "https://api.bitget.com/api/v2/spot/market/tickers"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(APP_NAME)
app = Flask(__name__)

state_lock = threading.RLock()
scanner_start_lock = threading.Lock()
state = {
    "app": APP_NAME, "mode": "READ-ONLY", "running": False, "cycle": 0,
    "last_scan_utc": None, "assets": 0, "eligible_spot_markets": 0,
    "triangles_discovered": 0, "directed_routes_discovered": 0,
    "routes_screened": 0, "routes_deep_checked": 0,
    "fully_validated_routes": 0, "profitable_routes": 0,
    "best_opportunity": None, "last_error": None,
    "telegram_last_delivery": None, "fee_cache_verified": 0,
    "symbol_rules_count": 0,
}
exchange = None
scanner_thread = None
public_session = requests.Session()
telegram_session = requests.Session()

market_symbols = set()
market_by_pair = {}
market_by_id = {}
assets = set()
routes = []
fee_cache = {}
fee_last_attempt = {}
symbol_rules = {}
symbol_rules_last_refresh = 0.0
symbol_rules_last_error = None
fee_cursor = 0
last_alert_time = 0.0
last_alert_key = None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def env_first(*names):
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def send_telegram(message):
    token = env_first("BOT_TOKEN")
    chat_id = env_first("TELEGRAM_CHAT_ID", "CHAT_ID")
    if not token or not chat_id:
        log.warning("Telegram not configured; alert not sent.")
        return False
    try:
        response = telegram_session.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message, "disable_web_page_preview": True},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            log.warning("Telegram API rejected message: %s", payload)
        return bool(payload.get("ok"))
    except Exception as exc:
        log.warning("Telegram delivery failed: %s", exc)
        return False


def send_report(lines):
    chunks, current = [], ""
    for line in lines:
        candidate = line if not current else current + "\n" + line
        if len(candidate) > TELEGRAM_CHUNK_SIZE and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    ok = True
    for index, chunk in enumerate(chunks, 1):
        prefix = f"MATU REPORT PART {index}/{len(chunks)}\n" if len(chunks) > 1 else ""
        ok = send_telegram(prefix + chunk) and ok
        if index < len(chunks):
            time.sleep(0.25)
    return ok


def create_exchange():
    cfg = {
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "spot"},
    }
    key = env_first("BITGET_API_KEY")
    secret = env_first("BITGET_API_SECRET", "BITGET_SECRET")
    password = env_first("BITGET_API_PASSPHRASE", "BITGET_PASSPHRASE", "BITGET_PASSWORD")
    if key and secret and password:
        cfg.update({"apiKey": key, "secret": secret, "password": password})
        log.info("Bitget credentials detected; private read-only fee lookup enabled.")
    else:
        log.warning(
            "Bitget credentials incomplete. Public market scanning can run, "
            "but no route can qualify without verified account taker fees."
        )
    return ccxt.bitget(cfg)


def refresh_symbol_rules(force=False):
    global symbol_rules, symbol_rules_last_refresh, symbol_rules_last_error
    now = time.time()
    interval = SYMBOL_RULES_RETRY_SECONDS if not symbol_rules or symbol_rules_last_error else SYMBOL_RULES_REFRESH_SECONDS
    if not force and now - symbol_rules_last_refresh < interval:
        return bool(symbol_rules)
    try:
        response = public_session.get(BITGET_SPOT_SYMBOLS_URL, timeout=15)
        response.raise_for_status()
        payload = response.json()
        if str(payload.get("code")) != "00000":
            raise RuntimeError(f"Bitget symbols API: {payload.get('code')} {payload.get('msg')}")
        parsed = {}
        for row in payload.get("data") or []:
            sid = str(row.get("symbol") or "").upper()
            if not sid:
                continue
            status = str(row.get("status") or "").lower()
            try:
                min_usdt = float(row.get("minTradeUSDT"))
                if min_usdt <= 0:
                    min_usdt = None
            except (TypeError, ValueError):
                min_usdt = None
            try:
                max_market_usdt = float(row.get("maxMarketOrderValue"))
                if max_market_usdt <= 0:
                    max_market_usdt = None
            except (TypeError, ValueError):
                max_market_usdt = None
            parsed[sid] = {
                "min_trade_usdt": min_usdt,
                "max_market_order_usdt": max_market_usdt,
                "status": status,
                "base": str(row.get("baseCoin") or "").upper(),
                "quote": str(row.get("quoteCoin") or "").upper(),
            }
        if not parsed:
            raise RuntimeError("No usable symbol rules returned by Bitget.")
        symbol_rules = parsed
        symbol_rules_last_error = None
        symbol_rules_last_refresh = now
        log.info("Loaded %d official Bitget Spot symbol rules.", len(parsed))
        return True
    except Exception as exc:
        symbol_rules_last_error = str(exc)
        symbol_rules_last_refresh = now
        log.warning("Symbol rules refresh failed: %s", exc)
        return bool(symbol_rules)


def load_all_spot_markets():
    global market_symbols, market_by_pair, market_by_id, assets, routes
    exchange.load_markets(reload=True)
    if not refresh_symbol_rules(force=True):
        raise RuntimeError("Cannot load official Bitget Spot trading rules.")
    market_symbols, market_by_pair, market_by_id, assets = set(), {}, {}, set()

    for symbol, market in exchange.markets.items():
        if market.get("spot") is not True or market.get("active") is not True:
            continue
        base, quote = market.get("base"), market.get("quote")
        if not base or not quote or base == quote:
            continue
        sid = str(market.get("id") or symbol.replace("/", "")).upper()
        rule = symbol_rules.get(sid)
        # Require an official rule row; do not silently accept an unknown symbol.
        if not rule or rule.get("status") != "online":
            continue
        if rule.get("base") and rule["base"] != base.upper():
            continue
        if rule.get("quote") and rule["quote"] != quote.upper():
            continue
        market_symbols.add(symbol)
        market_by_pair[(base, quote)] = symbol
        market_by_id[sid] = symbol
        assets.add(base)
        assets.add(quote)

    adjacency = defaultdict(set)
    for base, quote in market_by_pair:
        adjacency[base].add(quote)
        adjacency[quote].add(base)

    found = set()
    for a in sorted(adjacency):
        for b in sorted(x for x in adjacency[a] if x > a):
            for c in adjacency[a].intersection(adjacency[b]):
                if c <= b:
                    continue
                for order in permutations((a, b, c), 3):
                    found.add((order[0], order[1], order[2], order[0]))
    routes = sorted(found)
    log.info(
        "MARKET DISCOVERY | assets=%d | active Spot pairs=%d | triangles=%d | directed routes=%d",
        len(assets), len(market_symbols), len(routes) // 6, len(routes),
    )


def pair_symbol(source, target):
    direct = market_by_pair.get((source, target))
    if direct:
        return direct, "sell"
    inverse = market_by_pair.get((target, source))
    if inverse:
        return inverse, "buy"
    return None, None


def required_symbols(route):
    found = set()
    for source, target in zip(route, route[1:]):
        symbol, _ = pair_symbol(source, target)
        if symbol:
            found.add(symbol)
    return found


def refresh_candidate_fees(symbols):
    global fee_cursor
    now = time.time()
    ordered = sorted(symbols)
    if not ordered:
        return
    stale = [
        symbol for symbol in ordered
        if symbol not in fee_cache or now - fee_last_attempt.get(symbol, 0) >= (
            FEE_REFRESH_SECONDS if fee_cache.get(symbol, {}).get("status") == "VERIFIED"
            else FEE_RETRY_SECONDS
        )
    ]
    if not stale:
        return
    offset = fee_cursor % len(stale)
    rotated = stale[offset:] + stale[:offset]
    selected = rotated[:FEE_LOOKUPS_PER_CYCLE]
    fee_cursor = (offset + len(selected)) % max(1, len(stale))

    for symbol in selected:
        fee_last_attempt[symbol] = now
        try:
            result = exchange.fetch_trading_fee(symbol)
            taker = result.get("taker") if isinstance(result, dict) else None
            if taker is None:
                raise ValueError("Account-specific taker fee missing from exchange response.")
            taker = float(taker)
            if not (0.0 <= taker < 0.05):
                raise ValueError(f"Unexpected taker fee value: {taker}")
            fee_cache[symbol] = {
                "rate": taker, "status": "VERIFIED", "updated": now,
                "source": "Bitget account-specific CCXT fee endpoint",
            }
            log.info("Account taker fee verified: %s = %.6f%%", symbol, taker * 100)
        except Exception as exc:
            fee_cache[symbol] = {
                "rate": None, "status": "UNVERIFIED", "error": str(exc), "updated": now,
            }
            log.warning("Fee not verified for %s: %s", symbol, exc)


def fetch_all_tickers():
    try:
        raw = exchange.fetch_tickers()
        result = {}
        for symbol, ticker in raw.items():
            if symbol not in market_symbols:
                continue
            try:
                bid = float(ticker.get("bid") or 0)
                ask = float(ticker.get("ask") or 0)
            except (TypeError, ValueError):
                continue
            if bid > 0 and ask > 0:
                result[symbol] = {
                    "bid": bid, "ask": ask,
                    "timestamp": ticker.get("timestamp"),
                }
        if result:
            return result
        raise RuntimeError("CCXT returned no usable two-sided Spot tickers.")
    except Exception as exc:
        log.warning("CCXT all-tickers failed; using Bitget public ticker endpoint: %s", exc)
        response = public_session.get(BITGET_SPOT_TICKERS_URL, timeout=15)
        response.raise_for_status()
        payload = response.json()
        if str(payload.get("code")) != "00000":
            raise RuntimeError(f"Bitget tickers API: {payload.get('code')} {payload.get('msg')}")
        result = {}
        for row in payload.get("data") or []:
            sid = str(row.get("symbol") or "").upper()
            symbol = market_by_id.get(sid)
            if not symbol:
                continue
            try:
                bid = float(row.get("buyOne") or 0)
                ask = float(row.get("sellOne") or 0)
            except (TypeError, ValueError):
                continue
            if bid > 0 and ask > 0:
                result[symbol] = {
                    "bid": bid, "ask": ask,
                    "timestamp": int(row["ts"]) if row.get("ts") else None,
                }
        if not result:
            raise RuntimeError("Bitget public ticker fallback returned no usable tickers.")
        return result


def ticker_edge_price(source, target, tickers):
    symbol, side = pair_symbol(source, target)
    if not symbol:
        return None
    ticker = tickers.get(symbol) or {}
    price = ticker.get("bid") if side == "sell" else ticker.get("ask")
    try:
        price = float(price)
    except (TypeError, ValueError):
        return None
    return price if price > 0 else None


def screen_route(route, tickers):
    amount = 1.0
    for source, target in zip(route, route[1:]):
        price = ticker_edge_price(source, target, tickers)
        if price is None:
            return None
        symbol, side = pair_symbol(source, target)
        amount = amount * price if side == "sell" else amount / price
    return (amount - 1.0) * 100.0


def get_book(symbol):
    book = exchange.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    timestamp = book.get("timestamp")
    if timestamp is None:
        return book, None
    timestamp = float(timestamp)
    timestamp_seconds = timestamp / 1000.0 if timestamp > 10_000_000_000 else timestamp
    return book, max(0.0, time.time() - timestamp_seconds)


def format_amount(symbol, amount):
    if amount <= 0:
        raise ValueError("Non-positive order quantity.")
    text = exchange.amount_to_precision(symbol, amount)
    rounded = float(text)
    if rounded <= 0 or rounded > amount + max(EPSILON, amount * 1e-12):
        raise ValueError("Rounded order quantity is invalid or exceeds available balance.")
    return rounded, text


def sell_depth(amount, bids):
    remaining, proceeds = amount, 0.0
    for price, quantity in bids:
        price, quantity = float(price), float(quantity)
        if price <= 0 or quantity <= 0:
            continue
        take = min(remaining, quantity)
        proceeds += take * price
        remaining -= take
        if remaining <= max(EPSILON, amount * 1e-10):
            break
    if remaining > max(EPSILON, amount * 1e-10):
        raise ValueError("Insufficient bid depth for full sell quantity.")
    return proceeds


def buy_depth(base_amount, asks):
    remaining, cost = base_amount, 0.0
    for price, quantity in asks:
        price, quantity = float(price), float(quantity)
        if price <= 0 or quantity <= 0:
            continue
        take = min(remaining, quantity)
        cost += take * price
        remaining -= take
        if remaining <= max(EPSILON, base_amount * 1e-10):
            break
    if remaining > max(EPSILON, base_amount * 1e-10):
        raise ValueError("Insufficient ask depth for full buy quantity.")
    return cost


def asset_usdt_price(asset, tickers, seen=None):
    """Conservative ticker mark: sell base at bid; buy base at ask when traversing inverse."""
    if asset == "USDT":
        return 1.0
    seen = set() if seen is None else set(seen)
    if asset in seen:
        return None
    seen.add(asset)
    neighbors = []
    for (base, quote), symbol in market_by_pair.items():
        ticker = tickers.get(symbol) or {}
        if base == asset and ticker.get("bid"):
            neighbors.append((quote, float(ticker["bid"])))
        elif quote == asset and ticker.get("ask"):
            neighbors.append((base, 1.0 / float(ticker["ask"])))
    neighbors.sort(key=lambda item: (item[0] != "USDT", item[0]))
    for next_asset, rate in neighbors:
        if next_asset == "USDT":
            return rate
        tail = asset_usdt_price(next_asset, tickers, seen)
        if tail is not None and tail > 0:
            return rate * tail
    return None


def simulate_leg(amount_in, source, target, books, tickers):
    symbol, side = pair_symbol(source, target)
    if not symbol:
        raise ValueError(f"No active Spot market for {source}->{target}.")
    fee = fee_cache.get(symbol, {})
    if fee.get("status") != "VERIFIED" or fee.get("rate") is None:
        raise ValueError(f"Account taker fee not verified for {symbol}.")
    if symbol not in books:
        raise ValueError(f"Order book unavailable for {symbol}.")
    book, age = books[symbol]
    if age is None or age > MAX_DATA_AGE_SECONDS:
        raise ValueError(f"Order book timestamp missing/stale for {symbol}.")
    bids, asks = book.get("bids") or [], book.get("asks") or []
    if not bids or not asks:
        raise ValueError(f"Empty order book for {symbol}.")

    market = exchange.market(symbol)
    rules = symbol_rules.get(str(market.get("id") or "").upper(), {})
    minimum_usdt = rules.get("min_trade_usdt")
    if minimum_usdt is None:
        raise ValueError(f"Official minTradeUSDT unavailable for {symbol}.")
    max_market_usdt = rules.get("max_market_order_usdt")

    if side == "sell":
        order_qty, qty_text = format_amount(symbol, amount_in)
        amount_limits = market.get("limits", {}).get("amount", {})
        min_qty = amount_limits.get("min")
        max_qty = amount_limits.get("max")
        if min_qty is not None and order_qty + EPSILON < float(min_qty):
            raise ValueError(f"Sell quantity below CCXT minimum for {symbol}.")
        if max_qty is not None and order_qty - EPSILON > float(max_qty):
            raise ValueError(f"Sell quantity exceeds CCXT maximum for {symbol}.")
        if rules.get("max_order_qty") and order_qty > rules["max_order_qty"]:
            raise ValueError(f"Sell quantity exceeds Bitget maximum for {symbol}.")
        gross_quote = sell_depth(order_qty, bids)
        notional_quote = gross_quote
        average_price = gross_quote / order_qty
        gross_received = gross_quote
        spent_source = order_qty
        best_price = float(bids[0][0])
        slippage = max(0.0, (best_price - average_price) / best_price * 100.0)
    else:
        # Estimate the base quantity affordable at ask depth, then round down.
        remaining_quote, estimated_base = amount_in, 0.0
        for price, quantity in asks:
            price, quantity = float(price), float(quantity)
            if price <= 0 or quantity <= 0:
                continue
            take_quote = min(remaining_quote, price * quantity)
            estimated_base += take_quote / price
            remaining_quote -= take_quote
            if remaining_quote <= max(EPSILON, amount_in * 1e-10):
                break
        if remaining_quote > max(EPSILON, amount_in * 1e-10):
            raise ValueError(f"Insufficient ask depth for {symbol}.")
        order_qty, qty_text = format_amount(symbol, estimated_base)
        amount_limits = market.get("limits", {}).get("amount", {})
        min_qty = amount_limits.get("min")
        max_qty = amount_limits.get("max")
        if min_qty is not None and order_qty + EPSILON < float(min_qty):
            raise ValueError(f"Buy quantity below CCXT minimum for {symbol}.")
        if max_qty is not None and order_qty - EPSILON > float(max_qty):
            raise ValueError(f"Buy quantity exceeds CCXT maximum for {symbol}.")
        if rules.get("max_order_qty") and order_qty > rules["max_order_qty"]:
            raise ValueError(f"Buy quantity exceeds Bitget maximum for {symbol}.")
        quote_spent = buy_depth(order_qty, asks)
        if quote_spent > amount_in + max(EPSILON, amount_in * 1e-10):
            raise ValueError(f"Buy would exceed available quote balance for {symbol}.")
        notional_quote = quote_spent
        average_price = quote_spent / order_qty
        gross_received = order_qty
        spent_source = quote_spent
        best_price = float(asks[0][0])
        slippage = max(0.0, (average_price - best_price) / best_price * 100.0)

    if slippage > MAX_DEPTH_SLIPPAGE_PCT:
        raise ValueError(f"Depth slippage {slippage:.5f}% exceeds limit {MAX_DEPTH_SLIPPAGE_PCT:.5f}%.")
    quote_price_usdt = asset_usdt_price(market["quote"], tickers)
    if quote_price_usdt is None or quote_price_usdt <= 0:
        raise ValueError(f"Cannot value quote asset {market['quote']} in USDT.")
    value_usdt = notional_quote * quote_price_usdt
    if value_usdt + EPSILON < minimum_usdt:
        raise ValueError(f"Order below Bitget minTradeUSDT: {value_usdt:.8f} < {minimum_usdt}.")
    if max_market_usdt is not None and value_usdt - EPSILON > max_market_usdt:
        raise ValueError(f"Order exceeds Bitget maxMarketOrderValue: {value_usdt:.8f} > {max_market_usdt}.")

    fee_rate = float(fee["rate"])
    # Conservative simulation assumption: taker fee is deducted from received asset.
    fee_amount = gross_received * fee_rate
    net_received = gross_received - fee_amount
    if net_received <= 0:
        raise ValueError(f"Fee leaves no positive output for {symbol}.")
    remainder = max(0.0, amount_in - spent_source)

    return {
        "symbol": symbol, "from": source, "to": target, "side": side,
        "fee_rate": fee_rate, "fee_status": "VERIFIED",
        "qty": qty_text, "order_qty": order_qty,
        "notional_quote": notional_quote, "actual_value_usdt": value_usdt,
        "min_order_usdt": minimum_usdt, "max_market_order_usdt": max_market_usdt,
        "slippage_pct": slippage, "book_age": age,
        "gross_received": gross_received, "fee_amount": fee_amount,
        "net_received": net_received, "spent_source": spent_source,
        "remainder": remainder, "leg_status": "PASS",
        "fee_currency_assumption": target,
    }


def evaluate_route(route, books, tickers):
    start_asset = route[0]
    start_price_usdt = asset_usdt_price(start_asset, tickers)
    if start_price_usdt is None or start_price_usdt <= 0:
        raise ValueError(f"No conservative USDT valuation for starting asset {start_asset}.")
    # The route starts with an asset already held worth START_CAPITAL_USDT at ticker mark.
    # No fictitious purchase is added to the three-leg route.
    start_amount = START_CAPITAL_USDT / start_price_usdt
    balances = {start_asset: start_amount}
    amount = start_amount
    legs = []

    for number, (source, target) in enumerate(zip(route, route[1:]), 1):
        leg = simulate_leg(amount, source, target, books, tickers)
        leg["leg_number"] = number
        # Subtract the entire input, then restore unspent precision/depth remainder.
        # This avoids counting the same buy-side remainder twice.
        balances[source] = balances.get(source, 0.0) - amount + leg["remainder"]
        if balances[source] < -max(EPSILON, start_amount * 1e-10):
            raise ValueError(f"Internal balance underflow on {source}.")
        balances[source] = max(0.0, balances[source])
        balances[target] = balances.get(target, 0.0) + leg["net_received"]
        legs.append(leg)
        amount = leg["net_received"]

    final_balances = {}
    total_liquidation_value = 0.0
    for asset, balance in balances.items():
        if balance <= EPSILON:
            continue
        price = asset_usdt_price(asset, tickers)
        if price is None or price <= 0:
            raise ValueError(f"Cannot value residual {asset} in USDT.")
        value = balance * price
        final_balances[asset] = {
            "amount": balance, "value_usdt": value,
            "valuation_price_usdt": price,
        }
        total_liquidation_value += value

    pnl = total_liquidation_value - START_CAPITAL_USDT
    pct = pnl / START_CAPITAL_USDT * 100.0
    fully_validated = (
        len(legs) == 3
        and all(leg["leg_status"] == "PASS" and leg["fee_status"] == "VERIFIED" for leg in legs)
    )
    status = (
        "PROFITABLE" if fully_validated and pct >= MIN_NET_PROFIT_PCT
        else "NOT_PROFITABLE" if fully_validated
        else "VALIDATION_FAILED"
    )
    return {
        "route": " -> ".join(route), "status": status,
        "fully_validated": fully_validated,
        "net_profit_pct": pct, "net_profit_usdt": pnl,
        "final_portfolio_usdt": total_liquidation_value,
        "starting_capital_usdt": START_CAPITAL_USDT,
        "start_amount": start_amount, "starting_asset": start_asset,
        "starting_asset_mark_usdt": start_price_usdt,
        "legs": legs, "final_balances": final_balances,
        "valuation_method": "ticker liquidation-side mark; residual dust may not be fully liquidatable",
    }


def alert_best_opportunity(best, cycle):
    global last_alert_time, last_alert_key
    if not best or best.get("status") != "PROFITABLE":
        return
    now = time.time()
    key = best["route"]
    if key == last_alert_key and now - last_alert_time < ALERT_COOLDOWN_SECONDS:
        return
    if now - last_alert_time < ALERT_COOLDOWN_SECONDS:
        return
    message = (
        "MATU - VERIFIED BITGET SPOT TRIANGULAR OPPORTUNITY\n"
        f"Cycle: #{cycle}\n"
        f"Route: {best['route']}\n"
        f"Estimated net: {best['net_profit_pct']:.5f}%\n"
        f"Estimated P/L: {best['net_profit_usdt']:.8f} USDT\n"
        f"Final portfolio: {best['final_portfolio_usdt']:.8f} USDT\n"
        f"Starting capital: {START_CAPITAL_USDT:.4f} USDT equivalent\n"
        "All three pair fees verified; order-book simulation passed.\n"
        "READ-ONLY SIMULATION - NO ORDERS PLACED.\n"
        "Fee currency is assumed to be the received asset; actual fills may differ."
    )
    if send_telegram(message):
        last_alert_time = now
        last_alert_key = key


def scan_once():
    with state_lock:
        state["cycle"] += 1
        cycle = state["cycle"]

    tickers = fetch_all_tickers()
    if not tickers:
        raise RuntimeError("No valid Bitget Spot ticker snapshot.")
    screened = []
    for route in routes:
        estimate = screen_route(route, tickers)
        if estimate is not None:
            screened.append((estimate, route))
    screened.sort(key=lambda item: item[0], reverse=True)
    candidates = screened[:CANDIDATE_ROUTES_PER_CYCLE]

    candidate_symbols = set()
    for _, route in candidates:
        candidate_symbols.update(required_symbols(route))
    refresh_candidate_fees(candidate_symbols)

    valuation_symbols = set()
    for _, route in candidates:
        for asset in route[:-1]:
            symbol, _ = pair_symbol(asset, "USDT")
            if symbol:
                valuation_symbols.add(symbol)
    deep_symbols = sorted(candidate_symbols | valuation_symbols)

    books, pair_status = {}, {}
    for symbol in deep_symbols:
        try:
            book, age = get_book(symbol)
            fresh = age is not None and age <= MAX_DATA_AGE_SECONDS
            good = bool(book.get("bids")) and bool(book.get("asks")) and fresh
            books[symbol] = (book, age)
            market_id = str(exchange.market(symbol).get("id") or "").upper()
            rule = symbol_rules.get(market_id, {})
            pair_status[symbol] = {
                "order_book_status": "PASS" if good else "FAIL",
                "book_age_seconds": age,
                "fee_status": fee_cache.get(symbol, {}).get("status", "NOT_CHECKED"),
                "taker_fee": fee_cache.get(symbol, {}).get("rate"),
                "min_trade_usdt": rule.get("min_trade_usdt"),
                "error": None if good else "Empty or stale order book/timestamp",
            }
        except Exception as exc:
            pair_status[symbol] = {
                "order_book_status": "FAIL",
                "fee_status": fee_cache.get(symbol, {}).get("status", "NOT_CHECKED"),
                "error": str(exc),
            }

    results = []
    for estimate, route in candidates:
        try:
            needed = required_symbols(route)
            missing_fee = [s for s in needed if fee_cache.get(s, {}).get("status") != "VERIFIED"]
            missing_book = [s for s in needed if s not in books]
            if missing_fee:
                raise ValueError("Fee not verified: " + ", ".join(sorted(missing_fee)))
            if missing_book:
                raise ValueError("Order book unavailable: " + ", ".join(sorted(missing_book)))
            result = evaluate_route(route, books, tickers)
            result["ticker_screen_estimate_pct"] = estimate
            results.append(result)
        except Exception as exc:
            results.append({
                "route": " -> ".join(route), "status": "REJECTED",
                "fully_validated": False,
                "ticker_screen_estimate_pct": estimate,
                "reason": str(exc),
            })

    fully = [item for item in results if item.get("fully_validated")]
    profitable = [item for item in results if item.get("status") == "PROFITABLE"]
    best = max(fully, key=lambda item: item["net_profit_pct"]) if fully else None

    snapshot = {
        "cycle": cycle, "time_utc": utc_now(),
        "assets": len(assets), "eligible_markets": len(market_symbols),
        "triangles": len(routes) // 6, "directed_routes": len(routes),
        "routes_screened": len(screened), "deep_candidates": len(candidates),
        "deep_symbols": len(deep_symbols), "routes_deep_checked": len(results),
        "fully_validated": len(fully), "profitable": len(profitable),
        "best": best,
        "results": sorted(results, key=lambda item: item.get("net_profit_pct", -999), reverse=True),
        "pair_status": pair_status,
        "fees_verified": sum(1 for item in fee_cache.values() if item.get("status") == "VERIFIED"),
        "fee_symbols_cached": len(fee_cache),
    }

    with state_lock:
        state.update({
            "running": True, "last_scan_utc": snapshot["time_utc"],
            "assets": len(assets), "eligible_spot_markets": len(market_symbols),
            "triangles_discovered": len(routes) // 6,
            "directed_routes_discovered": len(routes),
            "routes_screened": len(screened), "routes_deep_checked": len(results),
            "fully_validated_routes": len(fully), "profitable_routes": len(profitable),
            "best_opportunity": best, "last_error": None,
            "fee_cache_verified": snapshot["fees_verified"],
            "symbol_rules_count": len(symbol_rules),
        })

    log.info(
        "Cycle %d complete | assets=%d pairs=%d triangles=%d routes=%d screened=%d deep=%d valid=%d profitable=%d fee_verified=%d",
        cycle, len(assets), len(market_symbols), len(routes) // 6, len(routes),
        len(screened), len(results), len(fully), len(profitable), snapshot["fees_verified"],
    )

    if best and best.get("status") == "PROFITABLE":
        alert_best_opportunity(best, cycle)

    if SEND_CYCLE_REPORTS:
        lines = [
            "MATU - ALL ELIGIBLE BITGET SPOT TRIANGULAR SCAN",
            f"Cycle: #{cycle}", f"Time UTC: {snapshot['time_utc']}",
            "Mode: READ-ONLY - NO ORDERS OR FUND MOVEMENT",
            f"Active Spot pairs: {len(market_symbols)}",
            f"Assets: {len(assets)} | Triangles: {len(routes)//6} | Directed routes: {len(routes)}",
            f"Screened: {len(screened)} | Deep checked: {len(results)}",
            f"Fully validated: {len(fully)} | Profitable: {len(profitable)}",
            f"Verified fee symbols cached: {snapshot['fees_verified']}",
            f"Starting capital per route: {START_CAPITAL_USDT:.4f} USDT equivalent",
            "",
            "PAIR CHECKS:",
        ]
        for symbol, info in sorted(pair_status.items()):
            lines.append(
                f"{symbol} | book={info.get('order_book_status')} | age={info.get('book_age_seconds')} "
                f"| fee={info.get('fee_status')} | taker={info.get('taker_fee')} "
                f"| minTradeUSDT={info.get('min_trade_usdt')} | error={info.get('error') or '-'}"
            )
        lines.extend(["", "DEEP-CHECKED ROUTES:"])
        for item in snapshot["results"]:
            if item.get("status") == "REJECTED":
                lines.append(
                    f"{item['route']} | REJECTED | screen={item.get('ticker_screen_estimate_pct', 0):.5f}% "
                    f"| reason={item.get('reason', 'unknown')[:220]}"
                )
                continue
            lines.append(
                f"{item['route']} | {item['status']} | net={item['net_profit_pct']:.5f}% "
                f"| P/L={item['net_profit_usdt']:.8f} USDT | final={item['final_portfolio_usdt']:.8f} USDT"
            )
            for leg in item["legs"]:
                lines.append(
                    f" LEG {leg['leg_number']}: {leg['from']}->{leg['to']} {leg['symbol']} "
                    f"| {leg['side']} | fee={leg['fee_rate']*100:.4f}% "
                    f"| qty={leg['qty']} | actualValueUSDT={leg['actual_value_usdt']:.6g} "
                    f"| bookAge={leg['book_age']:.2f}s | slip={leg['slippage_pct']:.4f}%"
                )
            lines.append(" FINAL BALANCES (ticker liquidation-side mark):")
            for asset, value in item["final_balances"].items():
                lines.append(
                    f"  {asset}: {value['amount']:.12g} (~{value['value_usdt']:.8f} USDT)"
                )
        lines.extend([
            "", "BEST FULLY VALIDATED ROUTE:",
            (
                f"{best['route']} | {best['net_profit_pct']:.5f}% | "
                f"estimated P/L={best['net_profit_usdt']:.8f} USDT"
                if best else "NONE - no fully validated route this cycle."
            ),
            "", "NOTES:",
            "- All eligible active Bitget Spot markets are loaded; every complete three-asset triangle is discovered.",
            "- Every directed route is ticker-screened; only top candidates receive depth checks each cycle.",
            "- All three pair taker fees must be account-verified; no assumed fee is accepted.",
            "- Fees are modelled as deducted from the received asset. Actual fee coin/discount requires fill confirmation.",
            "- Residuals are valued at ticker liquidation-side marks; this is not a guaranteed executable liquidation.",
            "- Read-only simulation only. No orders, transfers, withdrawals, or fund movement.",
        ])
        delivered = send_report(lines)
        with state_lock:
            state["telegram_last_delivery"] = {
                "cycle": cycle, "success": delivered, "time_utc": utc_now(),
            }
    return snapshot


def scanner_loop():
    global exchange
    while True:
        started = time.time()
        try:
            if exchange is None:
                exchange = create_exchange()
                load_all_spot_markets()
            refresh_symbol_rules()
            scan_once()
        except Exception as exc:
            log.exception("Scanner cycle failed: %s", exc)
            with state_lock:
                state["last_error"] = str(exc)
                state["running"] = False
            try:
                if exchange is not None:
                    exchange.close()
            except Exception:
                pass
            exchange = None
            if SEND_CYCLE_REPORTS:
                send_report([
                    "MATU - SCANNER ERROR", f"Time UTC: {utc_now()}",
                    f"Error: {str(exc)[:1500]}",
                    "Mode: READ-ONLY. MATU will retry automatically.",
                ])
            time.sleep(10)
        elapsed = time.time() - started
        time.sleep(max(0.0, SCAN_INTERVAL - elapsed))


def start_background_scanner():
    global scanner_thread
    with scanner_start_lock:
        if scanner_thread is not None and scanner_thread.is_alive():
            return
        scanner_thread = threading.Thread(
            target=scanner_loop, name="matu-bitget-spot-scanner", daemon=True,
        )
        scanner_thread.start()
        log.info("MATU background scanner thread started.")


@app.before_request
def ensure_scanner_started():
    # Also works when the Flask app is served by a single Gunicorn worker.
    start_background_scanner()


@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME,
        "message": "All eligible Bitget Spot triangular scanner.",
        "mode": "READ-ONLY",
        "endpoints": ["/ping", "/status", "/markets"],
    })


@app.route("/ping")
def ping():
    return jsonify({"status": "ok", "app": APP_NAME, "time_utc": utc_now()})


@app.route("/status")
def status():
    with state_lock:
        return jsonify(dict(state))


@app.route("/markets")
def markets():
    with state_lock:
        return jsonify({
            "app": APP_NAME, "mode": state["mode"], "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"],
            "assets": sorted(assets),
            "eligible_spot_markets": len(market_symbols),
            "triangles_discovered": len(routes) // 6,
            "directed_routes_discovered": len(routes),
            "routes_screened": state["routes_screened"],
            "routes_deep_checked": state["routes_deep_checked"],
            "fully_validated_routes": state["fully_validated_routes"],
            "profitable_routes": state["profitable_routes"],
            "best_opportunity": state["best_opportunity"],
            "fee_cache_verified": state["fee_cache_verified"],
            "symbol_rules_count": state["symbol_rules_count"],
            "last_error": state["last_error"],
            "telegram_last_delivery": state["telegram_last_delivery"],
        })


if __name__ == "__main__":
    start_background_scanner()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
