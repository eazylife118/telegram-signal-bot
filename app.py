import os
import time
import math
import logging
import threading
from datetime import datetime, timezone
from itertools import combinations, permutations
from collections import defaultdict, deque

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - ALL ELIGIBLE BITGET SPOT TRIANGULAR ARBITRAGE SCANNER
# READ-ONLY: NEVER PLACES ORDERS OR MOVES FUNDS
#
# Architecture:
# 1. Load every active Bitget Spot market.
# 2. Discover every complete three-asset triangle.
# 3. Screen all directed routes using the all-market ticker snapshot.
# 4. Fetch order books only for the strongest candidate routes.
# 5. Verify fees for candidate symbols in a rotating, bounded queue.
# 6. Fully simulate three legs, precision, minimums, depth and leftovers.
#
# A route is NOT qualified unless all 3 fees are verified and all checks pass.
# ============================================================

APP_NAME = "MATU"
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
START_CAPITAL_USDT = max(1.0, float(os.getenv("START_CAPITAL_USDT", "20")))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "0.10"))
ORDER_BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_DATA_AGE_SECONDS = max(1.0, float(os.getenv("MAX_DATA_AGE_SECONDS", "10")))
MAX_DEPTH_SLIPPAGE_PCT = max(0.01, float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.50")))
CANDIDATE_ROUTES_PER_CYCLE = max(10, int(os.getenv("CANDIDATE_ROUTES_PER_CYCLE", "20")))
FEE_LOOKUPS_PER_CYCLE = max(3, int(os.getenv("FEE_LOOKUPS_PER_CYCLE", "20")))
FEE_REFRESH_SECONDS = max(300, int(os.getenv("FEE_REFRESH_SECONDS", "3600")))
FEE_RETRY_SECONDS = max(60, int(os.getenv("FEE_RETRY_SECONDS", "300")))
SYMBOL_RULES_REFRESH_SECONDS = max(300, int(os.getenv("SYMBOL_RULES_REFRESH_SECONDS", "3600")))
SYMBOL_RULES_RETRY_SECONDS = max(60, int(os.getenv("SYMBOL_RULES_RETRY_SECONDS", "300")))
TELEGRAM_CHUNK_SIZE = 3800
EPSILON = 1e-12
PORT = int(os.getenv("PORT", "10000"))
SEND_CYCLE_REPORTS = os.getenv("SEND_CYCLE_REPORTS", "true").lower() == "true"
BITGET_SPOT_SYMBOLS_URL = "https://api.bitget.com/api/v2/spot/public/symbols"
BITGET_SPOT_TICKERS_URL = "https://api.bitget.com/api/v2/spot/market/tickers"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(APP_NAME)
app = Flask(__name__)
lock = threading.Lock()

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
public_session = requests.Session()
telegram_session = requests.Session()
market_symbols = set()
market_by_pair = {}
assets = set()
routes = []
fee_cache = {}
fee_last_attempt = {}
symbol_rules = {}
symbol_rules_last_refresh = 0.0
symbol_rules_last_error = None
fee_cursor = 0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def send_telegram(message):
    token = os.getenv("BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
    if not token or not chat_id:
        log.warning("Telegram not configured: BOT_TOKEN and TELEGRAM_CHAT_ID/CHAT_ID are required.")
        return False
    try:
        r = telegram_session.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message, "disable_web_page_preview": True},
            timeout=15,
        )
        r.raise_for_status()
        return bool(r.json().get("ok"))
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
    for i, chunk in enumerate(chunks, 1):
        prefix = f"MATU REPORT PART {i}/{len(chunks)}\n" if len(chunks) > 1 else ""
        ok = send_telegram(prefix + chunk) and ok
        if i < len(chunks):
            time.sleep(0.25)
    return ok


def create_exchange():
    cfg = {"enableRateLimit": True, "timeout": 20000, "options": {"defaultType": "spot"}}
    key, secret = os.getenv("BITGET_API_KEY"), os.getenv("BITGET_SECRET")
    password = os.getenv("BITGET_PASSPHRASE") or os.getenv("BITGET_PASSWORD")
    if key and secret and password:
        cfg.update({"apiKey": key, "secret": secret, "password": password})
        log.info("Bitget credentials detected; account-specific fee lookup will be attempted.")
    else:
        log.warning("No complete Bitget credentials: public scan works, but fees cannot be marked verified.")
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
            try:
                minimum = float(row.get("minTradeUSDT")) if row.get("minTradeUSDT") not in (None, "") else None
                if minimum is not None and minimum <= 0:
                    minimum = None
            except (TypeError, ValueError):
                minimum = None
            parsed[sid] = {
                "min_trade_usdt": minimum,
                "status": str(row.get("status") or "").lower(),
                "base": row.get("baseCoin"),
                "quote": row.get("quoteCoin"),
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
    global market_symbols, market_by_pair, assets, routes
    exchange.load_markets(reload=True)
    refresh_symbol_rules(force=True)
    market_symbols, market_by_pair, assets = set(), {}, set()
    for symbol, market in exchange.markets.items():
        if market.get("spot") is not True or market.get("active") is not True:
            continue
        base, quote = market.get("base"), market.get("quote")
        if not base or not quote or base == quote:
            continue
        sid = str(market.get("id") or symbol.replace("/", "")).upper()
        rule = symbol_rules.get(sid, {})
        status = rule.get("status")
        if status not in (None, "", "online", "normal", "1"):
            continue
        market_symbols.add(symbol)
        market_by_pair[(base, quote)] = symbol
        assets.add(base)
        assets.add(quote)

    # Build every 3-asset complete triangle; each triangle has six directed routes.
    adjacency = defaultdict(set)
    for base, quote in market_by_pair:
        adjacency[base].add(quote)
        adjacency[quote].add(base)

    # Enumerate triangles through neighbor intersections rather than testing
    # every 3-asset combination. This avoids O(number_of_assets^3) scanning.
    found = set()
    for a in sorted(adjacency):
        for b in sorted(x for x in adjacency[a] if x > a):
            common = adjacency[a].intersection(adjacency[b])
            for c in common:
                if c <= b:
                    continue
                triangle = (a, b, c)
                for order in permutations(triangle, 3):
                    found.add((order[0], order[1], order[2], order[0]))
    routes = sorted(found)
    log.info(
        "ALL-MARKET DISCOVERY | assets=%d | active Spot pairs=%d | triangles=%d | directed routes=%d",
        len(assets), len(market_symbols), len(routes) // 6, len(routes)
    )


def pair_symbol(source, target):
    # source is base: sell source for target (base/quote)
    direct = market_by_pair.get((source, target))
    if direct:
        return direct, "sell"
    # source is quote: buy target with source (target/source)
    inverse = market_by_pair.get((target, source))
    if inverse:
        return inverse, "buy"
    return None, None


def required_symbols(route):
    result = set()
    for source, target in zip(route, route[1:]):
        symbol, _ = pair_symbol(source, target)
        if symbol:
            result.add(symbol)
    return result


def refresh_candidate_fees(symbols):
    """Bound private fee lookups to avoid thousands of requests in one cycle."""
    global fee_cursor
    now = time.time()
    ordered = sorted(symbols)
    if not ordered:
        return
    # Refresh stale candidate fees first; rotate so all candidate pairs get a turn.
    stale = [
        s for s in ordered
        if s not in fee_cache or now - fee_last_attempt.get(s, 0) >=
        (FEE_REFRESH_SECONDS if fee_cache.get(s, {}).get("status") == "VERIFIED" else FEE_RETRY_SECONDS)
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
            taker = result.get("taker")
            if taker is None:
                raise ValueError("Taker fee missing")
            taker = float(taker)
            if not 0 <= taker < 0.1:
                raise ValueError(f"Unexpected taker fee: {taker}")
            fee_cache[symbol] = {"rate": taker, "status": "VERIFIED", "updated": now}
            log.info("Fee verified: %s taker=%.6f", symbol, taker)
        except Exception as exc:
            fee_cache[symbol] = {"rate": None, "status": "UNVERIFIED", "error": str(exc), "updated": now}
            log.warning("Fee not verified for %s: %s", symbol, exc)


def fetch_all_tickers():
    # CCXT Bitget fetch_tickers maps to the public all-symbol ticker endpoint.
    try:
        return exchange.fetch_tickers()
    except Exception as exc:
        log.warning("CCXT all-tickers failed; trying Bitget public tickers endpoint: %s", exc)
        response = public_session.get(BITGET_SPOT_TICKERS_URL, timeout=15)
        response.raise_for_status()
        payload = response.json()
        if str(payload.get("code")) != "00000":
            raise RuntimeError(f"Bitget tickers API: {payload.get('code')} {payload.get('msg')}")
        result = {}
        for row in payload.get("data") or []:
            sid = str(row.get("symbol") or "").upper()
            market = next((m for s, m in exchange.markets.items()
                           if str(m.get("id") or "").upper() == sid), None)
            if not market:
                continue
            symbol = market["symbol"]
            result[symbol] = {
                "bid": float(row.get("buyOne") or 0),
                "ask": float(row.get("sellOne") or 0),
                "timestamp": int(row.get("ts")) if row.get("ts") else None,
            }
        return result


def ticker_edge_price(source, target, tickers):
    symbol, side = pair_symbol(source, target)
    if not symbol:
        return None
    ticker = tickers.get(symbol) or {}
    if side == "sell":
        price = ticker.get("bid")
    else:
        price = ticker.get("ask")
    try:
        price = float(price)
    except (TypeError, ValueError):
        return None
    return price if price > 0 else None


def screen_route(route, tickers):
    """Fast top-of-book screen. It is only a ranking estimate, never qualification."""
    amount = 1.0
    for source, target in zip(route, route[1:]):
        price = ticker_edge_price(source, target, tickers)
        if price is None:
            return None
        symbol, side = pair_symbol(source, target)
        market = exchange.market(symbol)
        if side == "sell":
            amount *= price
        else:
            amount /= price
    return (amount - 1.0) * 100.0


def get_book(symbol):
    book = exchange.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    ts = book.get("timestamp")
    if ts is None:
        return book, None
    ts = float(ts) / (1000.0 if float(ts) > 10_000_000_000 else 1.0)
    return book, max(0.0, time.time() - ts)


def format_amount(symbol, amount):
    if amount <= 0:
        raise ValueError("Non-positive order amount")
    text = exchange.amount_to_precision(symbol, amount)
    value = float(text)
    if value <= 0 or value > amount * (1 + 1e-12):
        raise ValueError("Precision amount invalid or exceeds available balance")
    return value, text


def sell_depth(amount, bids):
    left, quote = amount, 0.0
    for p, q in bids:
        p, q = float(p), float(q)
        if p <= 0 or q <= 0:
            continue
        take = min(left, q)
        quote += take * p
        left -= take
        if left <= max(EPSILON, amount * 1e-10):
            break
    if left > max(EPSILON, amount * 1e-10):
        raise ValueError("Insufficient bid depth")
    return quote


def buy_depth(base_amount, asks):
    left, cost = base_amount, 0.0
    for p, q in asks:
        p, q = float(p), float(q)
        if p <= 0 or q <= 0:
            continue
        take = min(left, q)
        cost += take * p
        left -= take
        if left <= max(EPSILON, base_amount * 1e-10):
            break
    if left > max(EPSILON, base_amount * 1e-10):
        raise ValueError("Insufficient ask depth")
    return cost


def asset_usdt_price(asset, tickers, seen=None):
    """Find a ticker conversion path from any asset to USDT for valuation."""
    if asset == "USDT":
        return 1.0
    seen = set() if seen is None else set(seen)
    if asset in seen:
        return None
    seen.add(asset)
    # Prefer direct USDT market, then traverse liquid quote assets.
    neighbors = []
    for (base, quote), symbol in market_by_pair.items():
        if base == asset:
            t = tickers.get(symbol) or {}
            bid = t.get("bid")
            if bid:
                neighbors.append((quote, float(bid)))
        elif quote == asset:
            t = tickers.get(symbol) or {}
            ask = t.get("ask")
            if ask:
                neighbors.append((base, 1.0 / float(ask)))
    neighbors.sort(key=lambda x: (x[0] != "USDT", x[0]))
    for nxt, rate in neighbors:
        if nxt == "USDT":
            return rate
        tail = asset_usdt_price(nxt, tickers, seen)
        if tail:
            return rate * tail
    return None


def simulate_leg(amount_in, source, target, books, tickers):
    symbol, side = pair_symbol(source, target)
    if not symbol:
        raise ValueError(f"No active Spot pair for {source}/{target}")
    fee = fee_cache.get(symbol, {})
    if fee.get("status") != "VERIFIED" or fee.get("rate") is None:
        raise ValueError(f"Fee not verified for {symbol}")
    book, age = books[symbol]
    if age is None or age > MAX_DATA_AGE_SECONDS:
        raise ValueError(f"Book timestamp unavailable/stale for {symbol}")
    bids, asks = book.get("bids") or [], book.get("asks") or []
    if not bids or not asks:
        raise ValueError(f"Empty order book for {symbol}")
    market = exchange.market(symbol)
    rules = symbol_rules.get(str(market.get("id") or "").upper(), {})
    minimum_usdt = rules.get("min_trade_usdt")
    if minimum_usdt is None:
        raise ValueError(f"Bitget minTradeUSDT unavailable for {symbol}")

    if side == "sell":
        order_qty, qty_text = format_amount(symbol, amount_in)
        if market.get("limits", {}).get("amount", {}).get("min") is not None:
            min_qty = float(market["limits"]["amount"]["min"])
            if order_qty + EPSILON < min_qty:
                raise ValueError(f"Below minimum quantity for {symbol}")
        quote_out = sell_depth(order_qty, bids)
        notional = quote_out
        avg = quote_out / order_qty
        gross_received = quote_out
        spent = order_qty
        best = float(bids[0][0])
        slip = max(0.0, (best - avg) / best * 100.0)
    else:
        # Buy as much base as input quote permits, then round down and recalc depth.
        left_quote, estimated_base = amount_in, 0.0
        for p, q in asks:
            p, q = float(p), float(q)
            if p <= 0 or q <= 0:
                continue
            take_cost = min(left_quote, p * q)
            estimated_base += take_cost / p
            left_quote -= take_cost
            if left_quote <= max(EPSILON, amount_in * 1e-10):
                break
        if left_quote > max(EPSILON, amount_in * 1e-10):
            raise ValueError(f"Insufficient ask depth for {symbol}")
        order_qty, qty_text = format_amount(symbol, estimated_base)
        quote_spent = buy_depth(order_qty, asks)
        if quote_spent > amount_in * (1 + 1e-10):
            raise ValueError(f"Buy exceeds available quote on {symbol}")
        notional = quote_spent
        avg = quote_spent / order_qty
        gross_received = order_qty
        spent = quote_spent
        best = float(asks[0][0])
        slip = max(0.0, (avg - best) / best * 100.0)
    if slip > MAX_DEPTH_SLIPPAGE_PCT:
        raise ValueError(f"Depth slippage too high: {slip:.4f}%")
    # Convert notional into USDT for Bitget's published minimum.
    if market["quote"] == "USDT":
        value_usdt = notional
    else:
        qprice = asset_usdt_price(market["quote"], tickers)
        if not qprice:
            raise ValueError(f"No ticker valuation path for {market['quote']}")
        value_usdt = notional * qprice
    if value_usdt + EPSILON < minimum_usdt:
        raise ValueError(f"Below minTradeUSDT: {value_usdt:.6g} < {minimum_usdt}")
    net = gross_received * (1.0 - fee["rate"])
    return {
        "symbol": symbol, "from": source, "to": target, "side": side,
        "fee_rate": fee["rate"], "fee_status": "VERIFIED",
        "qty": qty_text, "notional": notional, "actual_value_usdt": value_usdt,
        "min_order_usdt": minimum_usdt, "slippage_pct": slip,
        "book_age": age, "gross_received": gross_received,
        "fee_amount": gross_received * fee["rate"], "net_received": net,
        "remainder": max(0.0, amount_in - spent) if side == "buy" else max(0.0, amount_in - spent),
        "leg_status": "PASS",
    }


def evaluate_route(route, books, tickers):
    start_asset = route[0]
    price = asset_usdt_price(start_asset, tickers)
    if not price or price <= 0:
        raise ValueError(f"No USDT valuation path for starting asset {start_asset}")
    start_amount = START_CAPITAL_USDT / price
    balances = {start_asset: start_amount}
    amount = start_amount
    legs = []
    for n, (source, target) in enumerate(zip(route, route[1:]), 1):
        leg = simulate_leg(amount, source, target, books, tickers)
        leg["leg_number"] = n
        market = exchange.market(leg["symbol"])
        spent_asset = source
        balances[spent_asset] = max(0.0, balances.get(spent_asset, 0.0) - (float(leg["qty"]) if leg["side"] == "sell" else leg["notional"]))
        balances[target] = balances.get(target, 0.0) + leg["net_received"]
        # IMPORTANT: the unspent remainder is ALREADY left in balances because
        # we subtract only the amount actually spent above. Adding leg["remainder"]
        # again would double-count precision/quote dust and fabricate portfolio value.
        legs.append(leg)
        amount = leg["net_received"]

    values = {}
    total = 0.0
    for asset, balance in balances.items():
        if balance <= EPSILON:
            continue
        p = asset_usdt_price(asset, tickers)
        if not p:
            raise ValueError(f"Cannot value residual {asset} in USDT")
        value = balance * p
        values[asset] = {"amount": balance, "value_usdt": value}
        total += value
    pnl = total - START_CAPITAL_USDT
    pct = pnl / START_CAPITAL_USDT * 100.0
    fully_validated = len(legs) == 3 and all(x["leg_status"] == "PASS" and x["fee_status"] == "VERIFIED" for x in legs)
    status = "PROFITABLE" if fully_validated and pct >= MIN_NET_PROFIT_PCT else ("NOT_PROFITABLE" if fully_validated else "VALIDATION_FAILED")
    return {
        "route": " -> ".join(route), "status": status, "fully_validated": fully_validated,
        "net_profit_pct": pct, "net_profit_usdt": pnl, "final_portfolio_usdt": total,
        "cycle_final_asset": start_asset, "cycle_final_amount": amount,
        "start_amount": start_amount, "starting_asset": start_asset,
        "legs": legs, "final_balances": values,
    }


def scan_once():
    with lock:
        state["cycle"] += 1
        cycle = state["cycle"]

    tickers = fetch_all_tickers()
    # Retain only symbols with a valid two-sided ticker.
    tickers = {
        s: t for s, t in tickers.items()
        if s in market_symbols and t.get("bid") and t.get("ask")
        and float(t["bid"]) > 0 and float(t["ask"]) > 0
    }

    # Screen all routes cheaply, using ticker top-of-book only.
    screened = []
    for route in routes:
        estimate = screen_route(route, tickers)
        if estimate is not None:
            screened.append((estimate, route))
    screened.sort(key=lambda x: x[0], reverse=True)
    candidates = screened[:CANDIDATE_ROUTES_PER_CYCLE]

    candidate_symbols = set()
    for _, route in candidates:
        candidate_symbols.update(required_symbols(route))

    refresh_candidate_fees(candidate_symbols)

    # Deep books are fetched only for candidate pairs plus valuation pairs used
    # by candidate assets. This bounds load on Bitget's public order-book API.
    valuation_symbols = set()
    for _, route in candidates:
        for asset in route[:-1]:
            sym, _ = pair_symbol(asset, "USDT")
            if sym:
                valuation_symbols.add(sym)
    deep_symbols = sorted(candidate_symbols | valuation_symbols)
    books, pair_status = {}, {}
    for symbol in deep_symbols:
        try:
            book, age = get_book(symbol)
            fresh = age is not None and age <= MAX_DATA_AGE_SECONDS
            good = bool(book.get("bids")) and bool(book.get("asks")) and fresh
            books[symbol] = (book, age)
            pair_status[symbol] = {
                "order_book_status": "PASS" if good else "FAIL",
                "book_age_seconds": age,
                "fee_status": fee_cache.get(symbol, {}).get("status", "NOT_CHECKED"),
                "taker_fee": fee_cache.get(symbol, {}).get("rate"),
                "min_trade_usdt": symbol_rules.get(str(exchange.market(symbol).get("id") or "").upper(), {}).get("min_trade_usdt"),
            }
        except Exception as exc:
            pair_status[symbol] = {"order_book_status": "FAIL", "error": str(exc)}

    # Candidate route results. Only fee-verified routes can pass.
    results = []
    for estimate, route in candidates:
        try:
            needed = required_symbols(route)
            missing_fee = [s for s in needed if fee_cache.get(s, {}).get("status") != "VERIFIED"]
            missing_book = [s for s in needed if s not in books]
            if missing_fee:
                raise ValueError("Fee not verified for: " + ", ".join(sorted(missing_fee)))
            if missing_book:
                raise ValueError("Order book unavailable for: " + ", ".join(sorted(missing_book)))
            result = evaluate_route(route, books, tickers)
            result["ticker_screen_estimate_pct"] = estimate
            results.append(result)
        except Exception as exc:
            results.append({
                "route": " -> ".join(route), "status": "REJECTED",
                "fully_validated": False, "ticker_screen_estimate_pct": estimate,
                "reason": str(exc),
            })

    fully = [x for x in results if x.get("fully_validated")]
    profitable = [x for x in results if x.get("status") == "PROFITABLE"]
    best = max(fully, key=lambda x: x["net_profit_pct"]) if fully else None

    snapshot = {
        "cycle": cycle, "time_utc": utc_now(), "assets": len(assets),
        "eligible_markets": len(market_symbols), "triangles": len(routes) // 6,
        "directed_routes": len(routes), "routes_screened": len(screened),
        "deep_candidates": len(candidates), "deep_symbols": len(deep_symbols),
        "routes_deep_checked": len(results), "fully_validated": len(fully),
        "profitable": len(profitable), "best": best,
        "results": sorted(results, key=lambda x: x.get("net_profit_pct", -999), reverse=True),
        "pair_status": pair_status,
        "fees_verified": sum(1 for x in fee_cache.values() if x.get("status") == "VERIFIED"),
        "fee_symbols_cached": len(fee_cache),
    }
    with lock:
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

    lines = [
        "MATU - ALL ELIGIBLE BITGET SPOT TRIANGULAR SCAN",
        f"Cycle: #{cycle}", f"Time UTC: {snapshot['time_utc']}",
        "Mode: READ-ONLY - NO ORDERS OR FUND MOVEMENT",
        f"Scan interval target: {SCAN_INTERVAL}s",
        f"Eligible assets: {len(assets)}",
        f"Active Spot pairs: {len(market_symbols)}",
        f"Complete triangles discovered: {len(routes)//6}",
        f"Directed routes discovered: {len(routes)}",
        f"Routes ticker-screened this cycle: {len(screened)}",
        f"Top candidates selected for deep checks: {len(candidates)}",
        f"Order books fetched: {len(deep_symbols)}",
        f"Routes deep-checked: {len(results)}",
        f"Fully validated candidate routes: {len(fully)}",
        f"Profitable routes above {MIN_NET_PROFIT_PCT:.4f}%: {len(profitable)}",
        f"Fee cache verified symbols: {snapshot['fees_verified']}",
        f"Fee lookups budget per cycle: {FEE_LOOKUPS_PER_CYCLE}",
        f"Starting capital per route: {START_CAPITAL_USDT:.4f} USDT equivalent",
        "",
        "PAIR CHECKS (DEEP-CHECKED SYMBOLS):",
    ]
    for symbol, info in sorted(pair_status.items()):
        lines.append(
            f"{symbol} | book={info.get('order_book_status')} "
            f"| age={info.get('book_age_seconds')} "
            f"| fee={info.get('fee_status')} | taker={info.get('taker_fee')} "
            f"| minTradeUSDT={info.get('min_trade_usdt')} "
            f"| error={info.get('error', '-')}"
        )
    lines.extend(["", "DEEPLY CHECKED ROUTES (BEST TICKER SCREEN FIRST):"])
    for item in snapshot["results"]:
        if item.get("status") == "REJECTED":
            lines.append(
                f"{item['route']} | REJECTED | screen={item.get('ticker_screen_estimate_pct', 0):.5f}% "
                f"| reason={item.get('reason', 'unknown')[:240]}"
            )
            continue
        lines.append(
            f"{item['route']} | {item['status']} "
            f"| net={item['net_profit_pct']:.5f}% "
            f"| P/L={item['net_profit_usdt']:.8f} USDT "
            f"| final={item['final_portfolio_usdt']:.8f} USDT "
            f"| tickerScreen={item['ticker_screen_estimate_pct']:.5f}%"
        )
        for leg in item["legs"]:
            lines.append(
                f"  LEG {leg['leg_number']}: {leg['from']}->{leg['to']} "
                f"| {leg['symbol']} | fee={leg['fee_rate']*100:.4f}% "
                f"| qty={leg['qty']} | minOrderUSDT={leg['min_order_usdt']} "
                f"| actualValueUSDT={leg['actual_value_usdt']:.6g} "
                f"| bookAge={leg['book_age']:.2f}s "
                f"| slip={leg['slippage_pct']:.4f}% | leg={leg['leg_status']}"
            )
        lines.append(
            f"  FINAL CYCLE ASSET: {item['cycle_final_amount']:.12g} {item['cycle_final_asset']} "
            f"(starting amount: {item['start_amount']:.12g} {item['starting_asset']})"
        )
        lines.append("  FINAL PORTFOLIO BALANCES (TICKER MARK-TO-MARKET; NO DUST DOUBLE-COUNTING):")
        for asset, val in item["final_balances"].items():
            lines.append(f"    {asset}: {val['amount']:.12g} (~{val['value_usdt']:.8f} USDT)")
    lines.extend(["", "BEST FULLY VALIDATED CANDIDATE:"])
    if best:
        lines.append(
            f"{best['route']} | {best['net_profit_pct']:.5f}% "
            f"| estimated P/L={best['net_profit_usdt']:.8f} USDT"
        )
    else:
        lines.append("NONE - no candidate route completed all checks with verified fees.")
    lines.extend([
        "", "IMPORTANT NOTES:",
        "- All eligible active Bitget Spot markets are loaded and all complete three-asset triangles are discovered.",
        "- Every directed route is ticker-screened; only the strongest candidates receive order-book depth checks each cycle.",
        "- Fee lookups are deliberately rate-limited and rotated. A route is never called qualified without verified fees on all 3 pairs.",
        "- Bitget minTradeUSDT, CCXT quantity minimums and precision are checked for deep-verified legs.",
        "- Fees are estimated as deducted from the received asset; actual account fee currency/discounts require live fill/account confirmation.",
        "- Unspent precision/quote remainders stay in their asset balances exactly once; they are never added twice.",
        "- Residual balances are valued using ticker conversion paths; mark-to-market does not guarantee dust can be liquidated.",
        "- Final cycle-asset amount is shown separately from total portfolio valuation.",
        "- This is a read-only simulation. It does not place orders, guarantee fills, or move funds.",
        "- The five-second interval is a target; a full scan can take longer if API responses or rate limits require it.",
    ])
    if SEND_CYCLE_REPORTS:
        delivered = send_report(lines)
        with lock:
            state["telegram_last_delivery"] = {"cycle": cycle, "success": delivered, "time_utc": utc_now()}
    log.info(
        "Cycle %d done | assets=%d pairs=%d triangles=%d routes=%d screened=%d deep=%d valid=%d profitable=%d",
        cycle, len(assets), len(market_symbols), len(routes)//6, len(routes),
        len(screened), len(results), len(fully), len(profitable)
    )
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
            with lock:
                state["last_error"] = str(exc)
                state["running"] = False
            try:
                if exchange:
                    exchange.close()
            except Exception:
                pass
            exchange = None
            if SEND_CYCLE_REPORTS:
                send_report([
                    "MATU - SCANNER ERROR", f"Time UTC: {utc_now()}",
                    f"Error: {str(exc)[:2000]}",
                    "Mode: READ-ONLY. MATU will attempt to reconnect.",
                ])
            time.sleep(10)
        elapsed = time.time() - started
        time.sleep(max(0.0, SCAN_INTERVAL - elapsed))


@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME, "message": "All eligible Bitget Spot triangular scanner running.",
        "mode": "READ-ONLY", "endpoints": ["/ping", "/status", "/markets"],
    })


@app.route("/ping")
def ping():
    return jsonify({"status": "ok", "app": APP_NAME, "time_utc": utc_now()})


@app.route("/status")
def status():
    with lock:
        return jsonify(dict(state))


@app.route("/markets")
def markets():
    with lock:
        return jsonify({
            "app": APP_NAME, "mode": state["mode"], "cycle": state["cycle"],
            "last_scan_utc": state["last_scan_utc"], "assets": sorted(assets),
            "eligible_spot_markets": len(market_symbols),
            "triangles_discovered": len(routes)//6,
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


def start_background_scanner():
    threading.Thread(target=scanner_loop, name="matu-all-spot-scanner", daemon=True).start()


if __name__ == "__main__":
    start_background_scanner()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
