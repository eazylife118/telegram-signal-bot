import os
import time
import math
import json
import logging
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET SPOT MOMENTUM SCANNER
# PAPER MODE ONLY. This program NEVER places orders, transfers,
# or withdraws funds. It uses public market data and optional
# read-only fee lookup only.
#
# FEATURES
# - Scans all eligible active Bitget Spot markets (all quote assets)
# - Scans continuously every 5 seconds, even with open positions
# - Separate position manager checks positions independently
# - Maximum 2 simultaneous paper positions, 10 USDT target each
# - 20 USDT virtual account with balance, free funds, unrealized P/L,
#   realized P/L, equity and percentage return
# - Strong 1m entry momentum (3% to 10%) with 2m, 20s, pullback,
#   spread, order-book and depth confirmation
# - 3-minute minimum for NORMAL exits; stop-loss/emergency exits override
# - Fixed 0.30 USDT NET stop-loss per position, checked every manager cycle
# - At +3% NET, arm a profit floor and tight reversal protection; let winners run
# - Normal momentum exit requires 3 consecutive confirmed weak scan cycles
# - Dynamic estimated hold is display-only; hard maximum 30 minutes
# - TP/SL/protection calculations use net estimated P/L after fees
# - Strict full-depth liquidation simulation; partial fills are never treated
#   as if the entire position had been closed
# - Full trade timestamps, holding duration, max favorable/adverse move
# - JSON state persistence; use a Render persistent disk for deploy survival
# - Flask: /, /ping, /status, /account, /positions, /markets,
#   /rankings, /history
# ============================================================

APP_NAME = "MATU"
PAPER_MODE = True

SCAN_INTERVAL_SECONDS = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
POSITION_CHECK_SECONDS = max(2, int(os.getenv("POSITION_CHECK_SECONDS", "3")))

PAPER_CAPITAL_USDT = float(os.getenv("PAPER_CAPITAL_USDT", "20"))
# MATU-prefixed names deliberately avoid inheriting obsolete 5-USDT settings
# from older Render environment variables.
POSITION_BUDGET_USDT = float(os.getenv("MATU_POSITION_BUDGET_USDT", "10"))
MAX_OPEN_POSITIONS = max(1, int(os.getenv("MATU_MAX_OPEN_POSITIONS", "2")))

MAX_CANDIDATES_PER_CYCLE = max(5, int(os.getenv("MAX_CANDIDATES_PER_CYCLE", "40")))
ORDER_BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.30"))
MIN_24H_QUOTE_VOLUME_USDT = float(os.getenv("MIN_24H_QUOTE_VOLUME_USDT", "0"))
MAX_DATA_AGE_SECONDS = float(os.getenv("MAX_DATA_AGE_SECONDS", "20"))
MAX_DEPTH_SLIPPAGE_PCT = float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.50"))

# Entry filters: user wants genuine strong one-minute momentum, not slow
# 1m/2m-only signals. Above 5% is allowed up to a 10% one-minute safety cap.
MIN_MOMENTUM_SCORE = float(os.getenv("MIN_MOMENTUM_SCORE", "62"))
MIN_1M_MOMENTUM_PCT = float(os.getenv("MATU_MIN_1M_MOMENTUM_PCT", "3.00"))
MAX_1M_RISE_PCT = float(os.getenv("MATU_MAX_1M_RISE_PCT", "10.00"))
MAX_2M_RISE_PCT = float(os.getenv("MATU_MAX_2M_RISE_PCT", "12.00"))
MIN_20S_MOMENTUM_PCT = float(os.getenv("MATU_MIN_20S_MOMENTUM_PCT", "0.10"))
MAX_PULLBACK_FROM_1M_HIGH_PCT = float(os.getenv("MATU_MAX_PULLBACK_FROM_1M_HIGH_PCT", "0.35"))
MIN_ORDERBOOK_IMBALANCE = float(os.getenv("MIN_ORDERBOOK_IMBALANCE", "1.05"))

# Risk/exit settings. P/L values are NET estimates after both-side trading fees.
TAKE_PROFIT_NET_PCT = float(os.getenv("MATU_TAKE_PROFIT_NET_PCT", "3.00"))
STOP_LOSS_NET_USDT = float(os.getenv("MATU_STOP_LOSS_NET_USDT", "0.30"))
# Once +3% net is reached, keep the trade open while it rises. After the
# 3-minute normal hold, exit on a 0.20 percentage-point pullback from peak
# or if net P/L falls back to the +3% floor. Stop-loss is never delayed.
PROFIT_REVERSAL_GIVEBACK_PCT = float(os.getenv("MATU_PROFIT_REVERSAL_GIVEBACK_PCT", "0.20"))
CATASTROPHIC_LOSS_NET_PCT = float(os.getenv("CATASTROPHIC_LOSS_NET_PCT", "5.00"))

MIN_NORMAL_HOLD_SECONDS = max(180, int(os.getenv("MATU_MIN_NORMAL_HOLD_SECONDS", "180")))
MOMENTUM_CONFIRMATION_CYCLES = max(2, int(os.getenv("MOMENTUM_CONFIRMATION_CYCLES", "3")))
MOMENTUM_SCORE_DROP = float(os.getenv("MOMENTUM_SCORE_DROP", "12"))
MOMENTUM_WEAK_1M_PCT = float(os.getenv("MOMENTUM_WEAK_1M_PCT", "-0.10"))
MOMENTUM_WEAK_2M_PCT = float(os.getenv("MOMENTUM_WEAK_2M_PCT", "-0.05"))
SEVERE_REVERSAL_1M_PCT = float(os.getenv("SEVERE_REVERSAL_1M_PCT", "-1.20"))
SEVERE_REVERSAL_2M_PCT = float(os.getenv("SEVERE_REVERSAL_2M_PCT", "-1.00"))
MAX_HOLDING_MINUTES = max(10, int(os.getenv("MAX_HOLDING_MINUTES", "30")))

ENTRY_COOLDOWN_SECONDS = int(os.getenv("ENTRY_COOLDOWN_SECONDS", "180"))
FEE_CACHE_SECONDS = int(os.getenv("FEE_CACHE_SECONDS", "3600"))
TELEGRAM_COOLDOWN_SECONDS = int(os.getenv("TELEGRAM_COOLDOWN_SECONDS", "5"))
HISTORY_LIMIT = max(100, int(os.getenv("HISTORY_LIMIT", "500")))
PAPER_STATE_FILE = os.getenv("MATU_STATE_FILE", "matu_paper_state.json").strip()

BITGET_API_KEY = os.getenv("BITGET_API_KEY", "").strip()
BITGET_SECRET = os.getenv("BITGET_SECRET", "").strip()
BITGET_PASSPHRASE = os.getenv("BITGET_PASSPHRASE", os.getenv("BITGET_PASSWORD", "")).strip()
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", os.getenv("CHAT_ID", "")).strip()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("MATU")
app = Flask(__name__)

state_lock = threading.RLock()
worker_lock = threading.Lock()

markets = {}
symbol_history = defaultdict(lambda: deque(maxlen=240))
fee_cache = {}
last_entry_time = {}
positions = {}
closed_trades = deque(maxlen=HISTORY_LIMIT)
latest_ranked = []
last_scan_time = None
last_scan_error = None
scan_count = 0
telegram_last_sent = {}
paper_realized_pnl = 0.0
workers_started = False
scanner_exchange = None
manager_exchange = None
last_account_report_time = 0.0


def now_ts():
    return time.time()


def utc_text(ts=None):
    return datetime.fromtimestamp(ts or now_ts(), timezone.utc).isoformat()


def safe_float(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def valid_num(value):
    return value is not None and math.isfinite(value) and value > 0


def make_exchange():
    config = {
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "spot"},
    }
    # Optional credentials are used only for read-only account fee lookup.
    # No create_order / cancel_order / transfer / withdrawal calls exist.
    if BITGET_API_KEY and BITGET_SECRET and BITGET_PASSPHRASE:
        config.update({
            "apiKey": BITGET_API_KEY,
            "secret": BITGET_SECRET,
            "password": BITGET_PASSPHRASE,
        })
    return ccxt.bitget(config)


def telegram(message, key="general"):
    if not BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    current = now_ts()
    if current - telegram_last_sent.get(key, 0) < TELEGRAM_COOLDOWN_SECONDS:
        return
    telegram_last_sent[key] = current
    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message},
            timeout=8,
        ).raise_for_status()
    except Exception as exc:
        log.warning("Telegram send failed: %s", exc)


def load_spot_markets(ex):
    ex.load_markets(reload=True)
    selected = {}
    for symbol, market in ex.markets.items():
        if not market or market.get("active") is False:
            continue
        if market.get("spot") is not True:
            continue
        if market.get("contract") or market.get("swap") or market.get("future"):
            continue
        if not market.get("base") or not market.get("quote") or market.get("id") is None:
            continue
        selected[symbol] = market
    if not selected:
        raise RuntimeError("Bitget returned no eligible active Spot markets")
    return selected


def persist_state():
    """Atomic local persistence. On Render, mount a persistent disk for deploy survival."""
    path = PAPER_STATE_FILE
    if not path:
        return
    try:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with state_lock:
            payload = {
                "version": 1,
                "starting_capital_usdt": PAPER_CAPITAL_USDT,
                "realized_pnl_usdt": paper_realized_pnl,
                "positions": positions,
                "closed_trades": list(closed_trades),
                "last_entry_time": last_entry_time,
                "saved_at": utc_text(),
            }
        temp_path = path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
        os.replace(temp_path, path)
    except Exception as exc:
        log.warning("Paper state save failed (%s): %s", path, exc)


def restore_state():
    global paper_realized_pnl
    if not PAPER_STATE_FILE or not os.path.isfile(PAPER_STATE_FILE):
        return
    try:
        with open(PAPER_STATE_FILE, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if abs(float(payload.get("starting_capital_usdt", PAPER_CAPITAL_USDT)) - PAPER_CAPITAL_USDT) > 1e-8:
            log.warning("Saved paper account starting capital differs from configured capital; retaining saved P/L.")
        with state_lock:
            paper_realized_pnl = safe_float(payload.get("realized_pnl_usdt"), 0.0) or 0.0
            for item in payload.get("positions", {}).values():
                if item.get("symbol") in markets:
                    item.setdefault("stop_loss_limit_usdt", STOP_LOSS_NET_USDT)
                    item.setdefault("last_net_pnl_usdt", 0.0)
                    item.setdefault("profit_protection_armed", False)
                    item.setdefault("momentum_weak_cycles", 0)
                    item.setdefault("severe_reversal_cycles", 0)
                    item.setdefault("stop_loss_confirm_cycles", 0)
                    if safe_float(item.get("highest_net_pct"), -999.0) >= TAKE_PROFIT_NET_PCT:
                        item["profit_protection_armed"] = True
                    positions[item["symbol"]] = item
            for item in payload.get("closed_trades", [])[:HISTORY_LIMIT]:
                closed_trades.append(item)
            last_entry_time.update(payload.get("last_entry_time", {}))
        log.info(
            "Restored paper state: realized P/L=%+.5f USDT | open positions=%s | closed trades=%s",
            paper_realized_pnl, len(positions), len(closed_trades)
        )
    except Exception as exc:
        log.exception("Could not restore paper state: %s", exc)


def get_fee_rate(ex, symbol):
    """Use account fee when available, otherwise published market taker fee; never invent."""
    current = now_ts()
    cached = fee_cache.get(symbol)
    if cached and current - cached["time"] < FEE_CACHE_SECONDS:
        return cached["rate"], cached["source"]

    rate = None
    source = None
    if BITGET_API_KEY and BITGET_SECRET and BITGET_PASSPHRASE:
        try:
            result = ex.fetch_trading_fee(symbol)
            rate = safe_float((result or {}).get("taker"))
            if rate is not None and 0 <= rate < 0.05:
                source = "Bitget account fee"
        except Exception as exc:
            log.debug("Account fee lookup failed for %s: %s", symbol, exc)

    if rate is None:
        rate = safe_float(markets.get(symbol, {}).get("taker"))
        if rate is not None and 0 <= rate < 0.05:
            source = "Bitget published market taker fee"

    if rate is None:
        return None, "unverified - entry blocked"

    fee_cache[symbol] = {"rate": rate, "source": source, "time": current}
    return rate, source


def get_quote_usdt_rate(ex, quote, tickers, purpose="mark"):
    """Direct conversion only; use executable sides for entry cost vs exit value."""
    if quote == "USDT":
        return 1.0, "USDT"
    direct = f"{quote}/USDT"
    inverse = f"USDT/{quote}"
    if direct in markets:
        ticker = tickers.get(direct) or {}
        if purpose == "entry":
            value = safe_float(ticker.get("ask"))
        elif purpose == "exit":
            value = safe_float(ticker.get("bid"))
        else:
            value = safe_float(ticker.get("last"))
            if not valid_num(value):
                bid, ask = safe_float(ticker.get("bid")), safe_float(ticker.get("ask"))
                value = (bid + ask) / 2.0 if valid_num(bid) and valid_num(ask) else None
        if valid_num(value):
            return value, direct
    if inverse in markets:
        ticker = tickers.get(inverse) or {}
        if purpose == "entry":
            value = safe_float(ticker.get("bid"))
        elif purpose == "exit":
            value = safe_float(ticker.get("ask"))
        else:
            value = safe_float(ticker.get("last"))
            if not valid_num(value):
                bid, ask = safe_float(ticker.get("bid")), safe_float(ticker.get("ask"))
                value = (bid + ask) / 2.0 if valid_num(bid) and valid_num(ask) else None
        if valid_num(value):
            return 1.0 / value, inverse
    return None, "no direct USDT valuation market/side"


def price_at(history, seconds):
    cutoff = now_ts() - seconds
    eligible = [item for item in history if item[0] <= cutoff]
    return eligible[-1][1] if eligible else None


def pct_change(current, previous):
    if not valid_num(current) or not valid_num(previous):
        return None
    return (current / previous - 1.0) * 100.0


def spread_pct(bid, ask):
    if not valid_num(bid) or not valid_num(ask) or ask < bid:
        return None
    mid = (ask + bid) / 2.0
    return ((ask - bid) / mid) * 100.0 if mid else None


def calculate_momentum(symbol, ticker, quote_rate):
    """1m/2m metrics for entries and open-position monitoring."""
    last = safe_float(ticker.get("last"))
    bid = safe_float(ticker.get("bid"))
    ask = safe_float(ticker.get("ask"))
    if not all(valid_num(v) for v in (last, bid, ask)) or ask < bid:
        return None
    hist = symbol_history[symbol]
    r1 = pct_change(last, price_at(hist, 60))
    r2 = pct_change(last, price_at(hist, 120))
    r20 = pct_change(last, price_at(hist, 20))
    if r1 is None or r2 is None or r20 is None:
        return None
    cutoff_1m = now_ts() - 60.0
    recent_prices = [price for ts, price in hist if ts >= cutoff_1m]
    recent_high = max([last] + recent_prices)
    pullback_from_1m_high = pct_change(last, recent_high)
    if pullback_from_1m_high is None:
        return None
    spread = spread_pct(bid, ask)
    if spread is None:
        return None
    quote_volume = safe_float(ticker.get("quoteVolume"), 0.0) or 0.0
    volume_usdt = quote_volume * quote_rate
    acceleration = r1 - (r2 / 2.0)
    raw = (r1 * 10.0) + (r2 * 6.0) + (acceleration * 5.0)
    liquidity_bonus = max(0.0, min(10.0, math.log10(max(volume_usdt, 1.0)) - 4.0))
    score = max(0.0, min(100.0, raw + liquidity_bonus - spread * 18.0 + 45.0))
    return {
        "symbol": symbol, "last": last, "bid": bid, "ask": ask,
        "spread_pct": spread, "quote_volume_usdt": volume_usdt,
        "return_1m_pct": r1, "return_2m_pct": r2,
        "return_20s_pct": r20,
        "pullback_from_1m_high_pct": pullback_from_1m_high,
        "recent_1m_high": recent_high,
        "acceleration": acceleration, "score": score, "quote_rate": quote_rate,
    }


def entry_eligible(metrics):
    if not metrics:
        return False, "insufficient 1m/2m history"
    if metrics["spread_pct"] > MAX_SPREAD_PCT:
        return False, "spread too wide"
    if MIN_24H_QUOTE_VOLUME_USDT > 0 and metrics["quote_volume_usdt"] < MIN_24H_QUOTE_VOLUME_USDT:
        return False, "24h volume below configured floor"
    r1, r2 = metrics["return_1m_pct"], metrics["return_2m_pct"]
    r20 = metrics.get("return_20s_pct", -999.0)
    pullback = metrics.get("pullback_from_1m_high_pct", -999.0)
    if r1 < MIN_1M_MOMENTUM_PCT:
        return False, "1m momentum below strong-entry threshold"
    if r1 > MAX_1M_RISE_PCT or r2 > MAX_2M_RISE_PCT:
        return False, "one-minute/two-minute move exceeds safety extension cap"
    if r2 <= 0:
        return False, "2m trend is not positive confirmation"
    if r20 < MIN_20S_MOMENTUM_PCT:
        return False, "last 20s momentum is not continuing upward"
    if pullback < -MAX_PULLBACK_FROM_1M_HIGH_PCT:
        return False, "price has pulled back too far from its 1m high"
    if metrics["score"] < MIN_MOMENTUM_SCORE:
        return False, "momentum score below threshold"
    return True, "eligible"


def estimate_holding_minutes(score, r1, r2):
    """Display-only estimate, not a promise or automatic early-exit timer."""
    strength = max(0.0, min(1.0, (score - MIN_MOMENTUM_SCORE) / 25.0))
    consistency = 1.0 if min(r1, r2) > 0 else 0.0
    estimate = 10.0 + strength * 8.0 + consistency * 2.0
    return int(max(10, min(20, round(estimate))))


def book_imbalance(orderbook):
    bids = (orderbook or {}).get("bids") or []
    asks = (orderbook or {}).get("asks") or []
    bid_value = sum((safe_float(p, 0.0) or 0.0) * (safe_float(a, 0.0) or 0.0) for p, a in bids[:10])
    ask_value = sum((safe_float(p, 0.0) or 0.0) * (safe_float(a, 0.0) or 0.0) for p, a in asks[:10])
    if ask_value <= 0:
        return None
    return bid_value / ask_value


def consume_asks(orderbook, quote_budget):
    remaining, base_received, quote_spent = quote_budget, 0.0, 0.0
    for price, amount in ((orderbook or {}).get("asks") or []):
        price, amount = safe_float(price), safe_float(amount)
        if not valid_num(price) or not valid_num(amount):
            continue
        spend = min(remaining, price * amount)
        if spend <= 0:
            continue
        base_received += spend / price
        quote_spent += spend
        remaining -= spend
        if remaining <= max(1e-12, quote_budget * 1e-9):
            break
    if remaining > max(1e-12, quote_budget * 1e-8) or base_received <= 0:
        return None
    return base_received, quote_spent, quote_spent / base_received


def consume_bids(orderbook, base_amount):
    remaining, quote_received, base_sold = base_amount, 0.0, 0.0
    for price, amount in ((orderbook or {}).get("bids") or []):
        price, amount = safe_float(price), safe_float(amount)
        if not valid_num(price) or not valid_num(amount):
            continue
        take = min(remaining, amount)
        if take <= 0:
            continue
        quote_received += take * price
        base_sold += take
        remaining -= take
        if remaining <= max(1e-12, base_amount * 1e-9):
            break
    if remaining > max(1e-12, base_amount * 1e-8) or base_sold <= 0:
        return None
    return quote_received, base_sold, quote_received / base_sold


def market_minimum_cost(market, quote_rate):
    limits = market.get("limits") or {}
    cost_min = safe_float(((limits.get("cost") or {}).get("min")))
    info = market.get("info") or {}
    # Bitget's minTradeUSDT is denominated in USDT. Convert it into
    # the market's quote units before comparing with quote-cost fill size.
    min_usdt = safe_float(info.get("minTradeUSDT"))
    if min_usdt is not None and min_usdt > 0 and valid_num(quote_rate):
        min_quote = min_usdt / quote_rate
        cost_min = max(cost_min or 0.0, min_quote)
    # These metadata values are treated as quote-currency notional floors.
    for key in ("minOrderValue", "minNotional"):
        value = safe_float(info.get(key))
        if value is not None and value > 0:
            cost_min = max(cost_min or 0.0, value)
    return cost_min


def check_order_minimum(market, amount, cost, quote_rate):
    limits = market.get("limits") or {}
    amount_min = safe_float(((limits.get("amount") or {}).get("min")))
    cost_min = market_minimum_cost(market, quote_rate)
    if amount_min is not None and amount < amount_min:
        return False, f"amount {amount:g} below minimum {amount_min:g}"
    if cost_min is not None and cost < cost_min:
        return False, f"quote cost {cost:g} below minimum {cost_min:g}"
    return True, "ok"


def simulate_entry(ex, candidate, tickers):
    symbol = candidate["symbol"]
    market = markets[symbol]
    fee_rate, fee_source = get_fee_rate(ex, symbol)
    if fee_rate is None:
        return None, "verified fee unavailable"

    quote_rate, conversion_source = get_quote_usdt_rate(ex, market["quote"], tickers, purpose="entry")
    if not valid_num(quote_rate):
        return None, "quote asset has no direct USDT valuation"
    quote_budget = POSITION_BUDGET_USDT / quote_rate

    try:
        book = ex.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    except Exception as exc:
        return None, f"order book error: {exc}"

    imbalance = book_imbalance(book)
    if imbalance is None or imbalance < MIN_ORDERBOOK_IMBALANCE:
        return None, f"insufficient bid-side order-book support ({imbalance})"

    fill = consume_asks(book, quote_budget)
    if not fill:
        return None, "insufficient ask depth for target allocation"
    gross_base, quote_spent, avg_price = fill
    net_base = gross_base * (1.0 - fee_rate)
    if not valid_num(net_base):
        return None, "entry fee leaves no base quantity"

    try:
        precise_amount = float(ex.amount_to_precision(symbol, net_base))
    except Exception:
        precise_amount = net_base
    if not valid_num(precise_amount):
        return None, "amount precision rounded to zero"

    ok, reason = check_order_minimum(market, precise_amount, quote_spent, quote_rate)
    if not ok:
        return None, f"exchange minimum: {reason}"

    asks = book.get("asks") or []
    bids = book.get("bids") or []
    best_ask = safe_float(asks[0][0]) if asks else None
    best_bid = safe_float(bids[0][0]) if bids else None
    if not valid_num(best_ask) or not valid_num(best_bid):
        return None, "incomplete order book"
    slippage = pct_change(avg_price, best_ask)
    if slippage is None or slippage > MAX_DEPTH_SLIPPAGE_PCT:
        return None, "entry depth slippage too high"

    entry_cost_usdt = quote_spent * quote_rate
    if entry_cost_usdt > POSITION_BUDGET_USDT * 1.02:
        return None, "entry exceeds configured allocation"

    opened = now_ts()
    return {
        "symbol": symbol, "base": market["base"], "quote": market["quote"],
        "qty": precise_amount, "entry_avg_price": avg_price,
        "entry_quote_spent": quote_spent, "entry_cost_usdt": entry_cost_usdt,
        "entry_fee_rate": fee_rate, "exit_fee_rate": fee_rate,
        "fee_source": fee_source, "quote_conversion_source": conversion_source,
        "opened_at": opened, "opened_at_utc": utc_text(opened),
        "best_score_at_entry": candidate["score"],
        "estimated_holding_minutes": estimate_holding_minutes(
            candidate["score"], candidate["return_1m_pct"],
            candidate["return_2m_pct"]),
        "highest_net_pct": -999.0, "lowest_net_pct": 999.0,
        "last_net_pct": 0.0, "last_net_pnl_usdt": 0.0,
        "last_liquidation_usdt": 0.0,
        "stop_loss_limit_usdt": STOP_LOSS_NET_USDT,
        "profit_protection_armed": False,
        "last_momentum_score": candidate["score"],
        "latest_momentum": {
            "score": candidate["score"],
            "return_1m_pct": candidate["return_1m_pct"],
            "return_2m_pct": candidate["return_2m_pct"],
            "return_20s_pct": candidate.get("return_20s_pct"),
            "pullback_from_1m_high_pct": candidate.get("pullback_from_1m_high_pct"),
        },
        "momentum_weak_cycles": 0, "status": "OPEN_PAPER",
        "book_imbalance_at_entry": imbalance,
        "entry_slippage_pct": slippage,
        "entry_spread_pct": candidate.get("spread_pct"),
    }, "ok"


def mark_position(ex, position, tickers):
    symbol = position["symbol"]
    try:
        book = ex.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    except Exception as exc:
        return None, f"order book error: {exc}"

    fill = consume_bids(book, position["qty"])
    if not fill:
        return None, "insufficient bid depth to liquidate full position"
    gross_quote, sold_base, avg_bid = fill
    bids = (book or {}).get("bids") or []
    best_bid = safe_float(bids[0][0]) if bids else None
    exit_slippage_pct = pct_change(avg_bid, best_bid) if valid_num(best_bid) else None
    quote_rate, conversion_source = get_quote_usdt_rate(ex, position["quote"], tickers or {}, purpose="exit")
    if not valid_num(quote_rate):
        return None, "quote conversion unavailable"

    exit_fee_rate = safe_float(position.get("exit_fee_rate"), position["entry_fee_rate"])
    net_quote = gross_quote * (1.0 - exit_fee_rate)
    liquidation_usdt = net_quote * quote_rate
    pnl_usdt = liquidation_usdt - position["entry_cost_usdt"]
    pnl_pct = (pnl_usdt / position["entry_cost_usdt"]) * 100.0
    return {
        "gross_quote": gross_quote, "net_quote": net_quote, "avg_bid": avg_bid,
        "liquidation_usdt": liquidation_usdt, "pnl_usdt": pnl_usdt,
        "pnl_pct": pnl_pct, "quote_conversion_source": conversion_source,
        "best_bid": best_bid, "exit_slippage_pct": exit_slippage_pct,
    }, "ok"


def account_snapshot(extra_unrealized=0.0):
    with state_lock:
        realized = paper_realized_pnl
        allocated = sum(p.get("entry_cost_usdt", 0.0) for p in positions.values())
        unrealized = extra_unrealized
        balance = PAPER_CAPITAL_USDT + realized
        free = max(0.0, balance - allocated)
        equity = balance + unrealized
        total_pnl = equity - PAPER_CAPITAL_USDT
        return {
            "starting_balance_usdt": PAPER_CAPITAL_USDT,
            "current_balance_usdt": balance,
            "available_usdt": free,
            "allocated_to_open_positions_usdt": allocated,
            "realized_pnl_usdt": realized,
            "unrealized_pnl_usdt": unrealized,
            "total_equity_usdt": equity,
            "total_pnl_usdt": total_pnl,
            "return_pct": (total_pnl / PAPER_CAPITAL_USDT * 100.0) if PAPER_CAPITAL_USDT else 0.0,
            "open_positions": len(positions),
        }


def close_position(symbol, mark, reason):
    global paper_realized_pnl
    with state_lock:
        position = positions.pop(symbol, None)
        if not position:
            return
        pnl = mark["pnl_usdt"]
        paper_realized_pnl += pnl
        closed_at = now_ts()
        holding_seconds = max(0.0, closed_at - position["opened_at"])
        record = {
            "symbol": symbol,
            "opened_at_utc": position.get("opened_at_utc"),
            "closed_at_utc": utc_text(closed_at),
            "holding_seconds": holding_seconds,
            "holding_minutes": holding_seconds / 60.0,
            "reason": reason,
            "entry_price": position["entry_avg_price"],
            "exit_average_price": mark["avg_bid"],
            "entry_spread_pct": position.get("entry_spread_pct"),
            "entry_slippage_pct": position.get("entry_slippage_pct"),
            "exit_best_bid": mark.get("best_bid"),
            "exit_slippage_pct": mark.get("exit_slippage_pct"),
            "entry_cost_usdt": position["entry_cost_usdt"],
            "exit_value_usdt": mark["liquidation_usdt"],
            "pnl_usdt": pnl, "pnl_pct": mark["pnl_pct"],
            "highest_unrealized_pct": position.get("highest_net_pct", 0.0),
            "lowest_unrealized_pct": position.get("lowest_net_pct", 0.0),
            "entry_score": position.get("best_score_at_entry"),
            "last_momentum": position.get("latest_momentum"),
            "entry_fee_rate": position.get("entry_fee_rate"),
            "exit_fee_rate": position.get("exit_fee_rate"),
        }
        closed_trades.appendleft(record)
        last_entry_time[symbol] = closed_at
        remaining_unrealized = sum(
            safe_float(item.get("last_net_pnl_usdt"), 0.0) or 0.0
            for item in positions.values()
        )
        snapshot = account_snapshot(remaining_unrealized)
    persist_state()

    message = (
        f"MATU PAPER EXIT\n{symbol}\nReason: {reason}\n"
        f"Holding time: {holding_seconds/60.0:.2f} min\n"
        f"Net P/L: {pnl:+.5f} USDT ({mark['pnl_pct']:+.3f}%)\n"
        f"Best/Worst open P/L: {record['highest_unrealized_pct']:+.3f}% / "
        f"{record['lowest_unrealized_pct']:+.3f}%\n"
        f"Exit average: {mark['avg_bid']:.10g}\n"
        f"Exit book slippage: {safe_float(mark.get('exit_slippage_pct'), 0.0) or 0.0:+.3f}%\n"
        f"Liquidation value: {mark['liquidation_usdt']:.5f} USDT\n"
        f"Realized account P/L: {snapshot['realized_pnl_usdt']:+.5f} USDT\n"
        f"Paper balance: {snapshot['current_balance_usdt']:.5f} USDT\n"
        f"Account equity: {snapshot['total_equity_usdt']:.5f} USDT "
        f"({snapshot['return_pct']:+.3f}%)\n"
        f"Paper mode only - no real order placed."
    )
    log.info(message.replace("\n", " | "))
    telegram(message, key=f"exit-{symbol}-{int(closed_at)}")


def update_position_momentum(symbol, metrics):
    """Update open-position momentum and count consecutive weak/reversal scans."""
    if not metrics:
        return
    with state_lock:
        position = positions.get(symbol)
        if not position:
            return
        position["last_momentum_score"] = metrics["score"]
        position["latest_momentum"] = {
            "score": metrics["score"],
            "return_1m_pct": metrics["return_1m_pct"],
            "return_2m_pct": metrics["return_2m_pct"],
            "return_20s_pct": metrics.get("return_20s_pct"),
            "pullback_from_1m_high_pct": metrics.get("pullback_from_1m_high_pct"),
        }
        weak = (
            metrics["score"] <= position["best_score_at_entry"] - MOMENTUM_SCORE_DROP
            and metrics["return_1m_pct"] <= MOMENTUM_WEAK_1M_PCT
            and metrics["return_2m_pct"] <= MOMENTUM_WEAK_2M_PCT
        )
        position["momentum_weak_cycles"] = (
            position.get("momentum_weak_cycles", 0) + 1 if weak else 0
        )
        severe = (
            metrics["return_1m_pct"] <= SEVERE_REVERSAL_1M_PCT
            and metrics["return_2m_pct"] <= SEVERE_REVERSAL_2M_PCT
        )
        position["severe_reversal_cycles"] = (
            position.get("severe_reversal_cycles", 0) + 1 if severe else 0
        )


def position_manager_loop():
    while True:
        try:
            with state_lock:
                snapshot = [(symbol, dict(position)) for symbol, position in positions.items()]
            if snapshot:
                # Only fetch quote-conversion tickers actually needed by open
                # non-USDT positions; do not download every market again here.
                tickers = {}
                for _, open_position in snapshot:
                    quote = open_position.get("quote")
                    if not quote or quote == "USDT":
                        continue
                    conversion_symbol = f"{quote}/USDT"
                    if conversion_symbol not in markets:
                        conversion_symbol = f"USDT/{quote}"
                    if conversion_symbol in markets and conversion_symbol not in tickers:
                        try:
                            tickers[conversion_symbol] = manager_exchange.fetch_ticker(conversion_symbol)
                        except Exception as exc:
                            log.warning("Position quote conversion refresh failed for %s: %s", conversion_symbol, exc)
                total_unrealized = 0.0
                for symbol, position in snapshot:
                    mark, error = mark_position(manager_exchange, position, tickers)
                    if not mark:
                        log.warning("Position monitor %s: %s", symbol, error)
                        continue

                    with state_lock:
                        current = positions.get(symbol)
                        if not current:
                            continue
                        current["last_net_pct"] = mark["pnl_pct"]
                        current["last_net_pnl_usdt"] = mark["pnl_usdt"]
                        current["last_liquidation_usdt"] = mark["liquidation_usdt"]
                        current["highest_net_pct"] = max(current.get("highest_net_pct", -999.0), mark["pnl_pct"])
                        current["lowest_net_pct"] = min(current.get("lowest_net_pct", 999.0), mark["pnl_pct"])
                        current["last_checked_at"] = utc_text()
                        age_seconds = now_ts() - current["opened_at"]
                        age_minutes = age_seconds / 60.0
                        highest = current["highest_net_pct"]
                        weak_cycles = current.get("momentum_weak_cycles", 0)
                        severe_cycles = current.get("severe_reversal_cycles", 0)
                        if mark["pnl_pct"] >= TAKE_PROFIT_NET_PCT:
                            current["profit_protection_armed"] = True
                        profit_armed = bool(current.get("profit_protection_armed"))
                    total_unrealized += mark["pnl_usdt"]

                    reason = None
                    # Absolute NET stop-loss: no 3-minute delay and no confirmation delay.
                    stop_limit = safe_float(position.get("stop_loss_limit_usdt"), STOP_LOSS_NET_USDT)
                    if mark["pnl_usdt"] <= -abs(stop_limit):
                        reason = "net stop-loss reached (-%.2f USDT)" % abs(stop_limit)
                    # Catastrophic protection remains immediate for exceptional gaps.
                    elif mark["pnl_pct"] <= -CATASTROPHIC_LOSS_NET_PCT:
                        reason = "catastrophic net loss protection"
                    # A confirmed severe 1m/2m reversal can also force an emergency exit.
                    elif severe_cycles >= 2 and mark["pnl_pct"] <= -1.50:
                        reason = "emergency confirmed severe momentum reversal"
                    # All normal exits respect the full 3-minute minimum.
                    elif age_seconds >= MIN_NORMAL_HOLD_SECONDS:
                        if profit_armed:
                            pullback_from_peak = highest - mark["pnl_pct"]
                            if (
                                mark["pnl_pct"] <= TAKE_PROFIT_NET_PCT
                                or pullback_from_peak >= PROFIT_REVERSAL_GIVEBACK_PCT
                            ):
                                reason = "profit protection: first confirmed reversal after +%.2f%%" % TAKE_PROFIT_NET_PCT
                        elif weak_cycles >= MOMENTUM_CONFIRMATION_CYCLES:
                            reason = "confirmed momentum deterioration"
                    if reason is None and age_minutes >= MAX_HOLDING_MINUTES:
                        reason = "maximum holding time reached"

                    if reason:
                        close_position(symbol, mark, reason)

                # Keep a current equity snapshot in logs at a modest frequency.
                with state_lock:
                    still_open = bool(positions)
                if still_open:
                    log.debug("Paper account snapshot: %s", account_snapshot(total_unrealized))
                persist_state()

        except Exception:
            log.exception("Position manager loop error")
        time.sleep(POSITION_CHECK_SECONDS)


def scanner_loop():
    global latest_ranked, last_scan_time, last_scan_error, scan_count
    while True:
        cycle_start = now_ts()
        try:
            tickers = scanner_exchange.fetch_tickers()
            candidates = []
            valid_history = 0

            for symbol, market in list(markets.items()):
                ticker = tickers.get(symbol)
                if not ticker:
                    continue
                last = safe_float(ticker.get("last"))
                if not valid_num(last):
                    continue

                timestamp = safe_float(ticker.get("timestamp"))
                if timestamp:
                    data_age = max(0.0, now_ts() - timestamp / 1000.0)
                    if data_age > MAX_DATA_AGE_SECONDS:
                        continue

                with state_lock:
                    symbol_history[symbol].append((now_ts(), last))

                quote_rate, _ = get_quote_usdt_rate(scanner_exchange, market["quote"], tickers)
                if not valid_num(quote_rate):
                    continue
                metrics = calculate_momentum(symbol, ticker, quote_rate)
                if metrics:
                    valid_history += 1
                    update_position_momentum(symbol, metrics)
                    eligible, reason = entry_eligible(metrics)
                    if eligible:
                        candidates.append(metrics)

            candidates.sort(key=lambda item: item["score"], reverse=True)
            ranked = candidates[:MAX_CANDIDATES_PER_CYCLE]
            with state_lock:
                latest_ranked = ranked[:20]
                last_scan_time = utc_text()
                last_scan_error = None
                scan_count += 1

            # Candidate scanning and ranking continue independently of open positions.
            for candidate in ranked:
                with state_lock:
                    if candidate["symbol"] in positions:
                        continue
                    if len(positions) >= MAX_OPEN_POSITIONS:
                        break
                    if now_ts() - last_entry_time.get(candidate["symbol"], 0) < ENTRY_COOLDOWN_SECONDS:
                        continue
                    balance = PAPER_CAPITAL_USDT + paper_realized_pnl
                    allocated = sum(p.get("entry_cost_usdt", 0.0) for p in positions.values())
                    available = max(0.0, balance - allocated)
                    if available < POSITION_BUDGET_USDT:
                        break

                position, reason = simulate_entry(scanner_exchange, candidate, tickers)
                if not position:
                    log.debug("Candidate rejected %s: %s", candidate["symbol"], reason)
                    continue

                with state_lock:
                    if candidate["symbol"] in positions or len(positions) >= MAX_OPEN_POSITIONS:
                        continue
                    balance = PAPER_CAPITAL_USDT + paper_realized_pnl
                    allocated = sum(p.get("entry_cost_usdt", 0.0) for p in positions.values())
                    available = max(0.0, balance - allocated)
                    if available < position["entry_cost_usdt"]:
                        continue
                    positions[candidate["symbol"]] = position
                persist_state()

                account = account_snapshot()
                message = (
                    f"MATU PAPER ENTRY\n{candidate['symbol']}\n"
                    f"Allocation: {position['entry_cost_usdt']:.5f} USDT\n"
                    f"Entry average: {position['entry_avg_price']:.10g}\n"
                    f"Momentum score: {candidate['score']:.1f}/100\n"
                    f"1m/2m/20s: {candidate['return_1m_pct']:+.3f}% / "
                    f"{candidate['return_2m_pct']:+.3f}% / "
                    f"{candidate.get('return_20s_pct', 0.0):+.3f}%\n"
                    f"Pullback from 1m high: {candidate.get('pullback_from_1m_high_pct', 0.0):+.3f}%\n"
                    f"Order-book bid/ask support: {position['book_imbalance_at_entry']:.2f}\n"
                    f"Estimated holding window: {position['estimated_holding_minutes']} min "
                    f"(display estimate; max {MAX_HOLDING_MINUTES} min)\n"
                    f"Minimum normal hold: {MIN_NORMAL_HOLD_SECONDS/60:.1f} min\n"
                    f"Net stop-loss: {STOP_LOSS_NET_USDT:.2f} USDT\n"
                    f"Profit protection arms: +{TAKE_PROFIT_NET_PCT:.2f}% net; exits on reversal\n"
                    f"Entry fee: {position['entry_fee_rate']*100:.4f}% ({position['fee_source']})\n"
                    f"Paper balance: {account['current_balance_usdt']:.5f} USDT\n"
                    f"Available: {account['available_usdt']:.5f} USDT\n"
                    f"Realized P/L: {account['realized_pnl_usdt']:+.5f} USDT\n"
                    f"Paper mode only - no real order placed."
                )
                log.info(message.replace("\n", " | "))
                telegram(message, key=f"entry-{candidate['symbol']}")

            duration = now_ts() - cycle_start
            with state_lock:
                open_count = len(positions)
                allocated = sum(p.get("entry_cost_usdt", 0.0) for p in positions.values())
                balance = PAPER_CAPITAL_USDT + paper_realized_pnl
            log.info(
                "Scan #%s | markets=%s | metrics_ready=%s | qualified=%s | "
                "open_positions=%s | allocated=%.4f | balance=%.4f | duration=%.2fs",
                scan_count, len(markets), valid_history, len(candidates),
                open_count, allocated, balance, duration
            )

        except Exception as exc:
            last_scan_error = str(exc)
            log.exception("Scanner loop error")
        elapsed = now_ts() - cycle_start
        time.sleep(max(0.1, SCAN_INTERVAL_SECONDS - elapsed))


def initialize():
    global markets, scanner_exchange, manager_exchange
    scanner_exchange = make_exchange()
    manager_exchange = make_exchange()
    markets = load_spot_markets(scanner_exchange)
    manager_exchange.load_markets()
    restore_state()
    log.info("MATU initialized: %s active eligible Bitget Spot pairs", len(markets))
    log.info(
        "PAPER MODE | scan=%ss | max positions=%s | target=$%.2f each | "
        "starting capital=$%.2f | all quote assets",
        SCAN_INTERVAL_SECONDS, MAX_OPEN_POSITIONS, POSITION_BUDGET_USDT, PAPER_CAPITAL_USDT
    )
    log.info(
        "ENTRY: score>=%.1f | 1m>=%.2f%% | 2m positive | 20s>=%.2f%% | "
        "1m-high pullback<=%.2f%% | order-book ratio>=%.2f | max 1m=%.2f%%",
        MIN_MOMENTUM_SCORE, MIN_1M_MOMENTUM_PCT, MIN_20S_MOMENTUM_PCT,
        MAX_PULLBACK_FROM_1M_HIGH_PCT, MIN_ORDERBOOK_IMBALANCE, MAX_1M_RISE_PCT
    )
    log.info(
        "EXIT: normal min hold=%ss | fixed NET SL=%.2f USDT immediate | "
        "profit protection=+%.2f%% net, reversal giveback=%.2f points | "
        "catastrophic guard=-%.2f%% | momentum confirmations=%s | hard max=%sm",
        MIN_NORMAL_HOLD_SECONDS, STOP_LOSS_NET_USDT, TAKE_PROFIT_NET_PCT,
        PROFIT_REVERSAL_GIVEBACK_PCT, CATASTROPHIC_LOSS_NET_PCT,
        MOMENTUM_CONFIRMATION_CYCLES, MAX_HOLDING_MINUTES
    )
    log.info("No order placement, transfer or withdrawal methods are called.")


def start_workers():
    global workers_started
    with worker_lock:
        if workers_started:
            return
        initialize()
        threading.Thread(target=scanner_loop, name="MATU-scanner", daemon=True).start()
        threading.Thread(target=position_manager_loop, name="MATU-position-manager", daemon=True).start()
        workers_started = True
        telegram(
            f"MATU started in PAPER MODE.\nMarkets loaded: {len(markets)}\n"
            f"Starting virtual balance: ${PAPER_CAPITAL_USDT:.2f}\n"
            f"Scan interval: {SCAN_INTERVAL_SECONDS}s\n"
            f"Maximum positions: {MAX_OPEN_POSITIONS}\n"
            f"Target allocation: ${POSITION_BUDGET_USDT:.2f} each\n"
            f"Net stop-loss: ${STOP_LOSS_NET_USDT:.2f} each\n"
            f"Profit protection: +{TAKE_PROFIT_NET_PCT:.2f}% net, exit on reversal\n"
            f"Minimum normal hold: {MIN_NORMAL_HOLD_SECONDS/60:.1f} minutes\n"
            "No real orders will be placed.",
            key="startup"
        )


@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME, "status": "running" if workers_started else "starting",
        "mode": "PAPER_ONLY",
        "message": "All eligible active Bitget Spot markets are scanned continuously.",
    })


@app.route("/ping")
def ping():
    return jsonify({"ok": True, "app": APP_NAME, "time": utc_text()})


@app.route("/account")
def account_route():
    with state_lock:
        open_positions = list(positions.items())
    unrealized = 0.0
    for symbol, position in open_positions:
        unrealized += safe_float(position.get("last_net_pnl_usdt"), 0.0) or 0.0
    snapshot = account_snapshot(unrealized)
    snapshot["mode"] = "PAPER_ONLY"
    snapshot["state_file"] = PAPER_STATE_FILE
    return jsonify(snapshot)


@app.route("/status")
def status():
    with state_lock:
        open_list = list(positions.values())
        allocated = sum(p.get("entry_cost_usdt", 0.0) for p in open_list)
        unrealized = sum(safe_float(p.get("last_net_pnl_usdt"), 0.0) or 0.0 for p in open_list)
        account = account_snapshot(unrealized)
        return jsonify({
            "app": APP_NAME, "mode": "PAPER_ONLY",
            "workers_started": workers_started, "markets_loaded": len(markets),
            "scan_count": scan_count, "last_scan_time": last_scan_time,
            "last_scan_error": last_scan_error,
            "scan_interval_seconds": SCAN_INTERVAL_SECONDS,
            "position_check_seconds": POSITION_CHECK_SECONDS,
            "max_open_positions": MAX_OPEN_POSITIONS,
            "position_budget_usdt": POSITION_BUDGET_USDT,
            "stop_loss_net_usdt": STOP_LOSS_NET_USDT,
            "profit_protection_activation_net_pct": TAKE_PROFIT_NET_PCT,
            "profit_reversal_giveback_pct_points": PROFIT_REVERSAL_GIVEBACK_PCT,
            "minimum_normal_hold_seconds": MIN_NORMAL_HOLD_SECONDS,
            "minimum_1m_momentum_pct": MIN_1M_MOMENTUM_PCT,
            "account": account,
            "open_positions": open_list,
            "qualified_candidates": len(latest_ranked),
        })


@app.route("/positions")
def positions_route():
    with state_lock:
        return jsonify({"mode": "PAPER_ONLY", "positions": list(positions.values())})


@app.route("/markets")
def markets_route():
    return jsonify({"count": len(markets), "symbols": list(markets.keys())})


@app.route("/rankings")
def rankings_route():
    with state_lock:
        return jsonify({"ranked_candidates": latest_ranked})


@app.route("/history")
def history_route():
    with state_lock:
        return jsonify({"closed_trades": list(closed_trades)})


try:
    start_workers()
except Exception:
    log.exception("MATU startup failed; web endpoints remain available")
    last_scan_error = "Startup failed. Check Render logs."


if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
