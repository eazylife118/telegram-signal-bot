import os
import time
import math
import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone

import ccxt
import requests
from flask import Flask, jsonify

# =============================================================================
# MATU - BITGET SPOT MOMENTUM / PULLBACK PAPER TRADER
# PAPER ONLY: this application NEVER places, cancels, or manages real orders.
# It does not transfer or withdraw funds.
#
# Strategy outline:
#   * Refresh the full eligible Bitget Spot ticker universe every 5 seconds.
#   * Build short-term momentum from observed live ticker prices (20s / 60s).
#   * Use 15m and 1h candles as context, not as a requirement to wait an hour.
#   * Require a controlled pullback followed by renewed buying pressure.
#   * Confirm spread, order book imbalance, liquidity, and fee coverage.
#   * Simulate entries/exits only. Recheck open-position risk every second.
#
# IMPORTANT:
#   * No strategy guarantees profit.
#   * Fee verification is fail-closed. If authenticated Bitget fee data cannot
#     be retrieved for a symbol, that symbol is not eligible for an entry.
#   * For actual account-specific fee retrieval, set API credentials below.
# =============================================================================

APP_NAME = "MATU"
PORT = int(os.getenv("PORT", "10000"))

PAPER_START_BALANCE = float(os.getenv("PAPER_START_BALANCE", "25.00"))
POSITION_SIZE = float(os.getenv("POSITION_SIZE", "5.00"))
MAX_POSITIONS = int(os.getenv("MAX_POSITIONS", "4"))
SCAN_INTERVAL = float(os.getenv("SCAN_INTERVAL", "5"))
RISK_CHECK_INTERVAL = float(os.getenv("RISK_CHECK_INTERVAL", "1"))
MAX_HOLD_SECONDS = float(os.getenv("MAX_HOLD_SECONDS", "3600"))
HARD_STOP_NET_PCT = float(os.getenv("HARD_STOP_NET_PCT", "3.0"))

# Strategy thresholds. Tune only after reviewing a meaningful paper sample.
MIN_QUOTE_VOLUME_USDT = float(os.getenv("MIN_QUOTE_VOLUME_USDT", "250000"))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.25"))
MIN_BOOK_RATIO = float(os.getenv("MIN_BOOK_RATIO", "1.08"))
MAX_ENTRY_1M_PCT = float(os.getenv("MAX_ENTRY_1M_PCT", "1.80"))
MIN_MOMENTUM_20S_PCT = float(os.getenv("MIN_MOMENTUM_20S_PCT", "0.03"))
MAX_MOMENTUM_20S_PCT = float(os.getenv("MAX_MOMENTUM_20S_PCT", "0.65"))
MIN_MOMENTUM_1M_PCT = float(os.getenv("MIN_MOMENTUM_1M_PCT", "0.08"))
MAX_PULLBACK_FROM_LOCAL_HIGH_PCT = float(
    os.getenv("MAX_PULLBACK_FROM_LOCAL_HIGH_PCT", "0.90")
)
MIN_PULLBACK_FROM_LOCAL_HIGH_PCT = float(
    os.getenv("MIN_PULLBACK_FROM_LOCAL_HIGH_PCT", "0.08")
)
MIN_NET_EXPECTANCY_PCT = float(os.getenv("MIN_NET_EXPECTANCY_PCT", "0.15"))
MIN_15M_CHANGE_PCT = float(os.getenv("MIN_15M_CHANGE_PCT", "-1.50"))
MIN_1H_CHANGE_PCT = float(os.getenv("MIN_1H_CHANGE_PCT", "-3.00"))
MAX_15M_CHANGE_PCT = float(os.getenv("MAX_15M_CHANGE_PCT", "8.00"))
MAX_1H_CHANGE_PCT = float(os.getenv("MAX_1H_CHANGE_PCT", "15.00"))
MAX_DAILY_LOSS_USDT = float(os.getenv("MAX_DAILY_LOSS_USDT", "1.00"))
MAX_CONSECUTIVE_LOSSES = int(os.getenv("MAX_CONSECUTIVE_LOSSES", "5"))
DAILY_PAUSE_SECONDS = 24 * 60 * 60

# Profit management: start protecting once net profit reaches this level.
PROTECT_START_NET_PCT = float(os.getenv("PROTECT_START_NET_PCT", "0.60"))
INITIAL_GIVEBACK_PCT = float(os.getenv("INITIAL_GIVEBACK_PCT", "0.35"))
LOCK_STEP_NET_PCT = float(os.getenv("LOCK_STEP_NET_PCT", "0.50"))
LOCKED_GIVEBACK_PCT = float(os.getenv("LOCKED_GIVEBACK_PCT", "0.30"))
MOMENTUM_EXIT_CONFIRMATIONS = int(os.getenv("MOMENTUM_EXIT_CONFIRMATIONS", "3"))
LOSER_RECOVERY_GRACE_SECONDS = float(os.getenv("LOSER_RECOVERY_GRACE_SECONDS", "45"))

FEE_REFRESH_SECONDS = int(os.getenv("FEE_REFRESH_SECONDS", "3600"))
FEE_RETRY_SECONDS = int(os.getenv("FEE_RETRY_SECONDS", "300"))
ORDERBOOK_DEPTH = int(os.getenv("ORDERBOOK_DEPTH", "20"))
MAX_MARKETS_FOR_CANDLE_CONTEXT = int(os.getenv("MAX_MARKETS_FOR_CANDLE_CONTEXT", "35"))
CANDLE_CACHE_SECONDS = int(os.getenv("CANDLE_CACHE_SECONDS", "60"))
TELEGRAM_COOLDOWN_SECONDS = int(os.getenv("TELEGRAM_COOLDOWN_SECONDS", "30"))

API_KEY = os.getenv("BITGET_API_KEY", "")
API_SECRET = os.getenv("BITGET_API_SECRET", "")
API_PASSWORD = os.getenv("BITGET_API_PASSWORD", "")
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", os.getenv("CHAT_ID", ""))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("MATU")

app = Flask(__name__)
exchange = ccxt.bitget({
    "apiKey": API_KEY,
    "secret": API_SECRET,
    "password": API_PASSWORD,
    "enableRateLimit": True,
    "timeout": 15000,
    "options": {"defaultType": "spot"},
})
exchange.options["defaultType"] = "spot"

lock = threading.RLock()
state = {
    "started_at": time.time(),
    "last_scan": None,
    "last_scan_duration": None,
    "scan_count": 0,
    "market_count": 0,
    "eligible_count": 0,
    "ticker_count": 0,
    "candidate_count": 0,
    "fee_verified_count": 0,
    "open_positions": {},
    "closed_trades": deque(maxlen=500),
    "price_history": {},
    "fee_cache": {},
    "candle_cache": {},
    "market_meta": {},
    "realized_pnl": 0.0,
    "daily_realized_pnl": 0.0,
    "daily_date": datetime.now(timezone.utc).date().isoformat(),
    "consecutive_losses": 0,
    "paused_until": 0.0,
    "last_error": None,
    "last_candidates": [],
    "telegram_last": {},
    "paper_balance": PAPER_START_BALANCE,
    "reserved_capital": 0.0,
    "risk_checks": 0,
}
stop_event = threading.Event()


def now_ts():
    return time.time()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def pct_change(new, old):
    if not old:
        return 0.0
    return (new / old - 1.0) * 100.0


def telegram(message, key=None, force=False):
    if not BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    now = now_ts()
    key = key or message[:80]
    with lock:
        last = state["telegram_last"].get(key, 0)
        if not force and now - last < TELEGRAM_COOLDOWN_SECONDS:
            return False
        state["telegram_last"][key] = now
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message,
                  "disable_web_page_preview": True},
            timeout=10,
        )
        response.raise_for_status()
        return True
    except Exception as exc:
        log.warning("Telegram send failed: %s", exc)
        return False


def reset_daily_if_needed():
    today = datetime.now(timezone.utc).date().isoformat()
    with lock:
        if state["daily_date"] != today:
            state["daily_date"] = today
            state["daily_realized_pnl"] = 0.0
            state["consecutive_losses"] = 0
            state["paused_until"] = 0.0


def is_paused():
    reset_daily_if_needed()
    with lock:
        if now_ts() < state["paused_until"]:
            return True, "cooldown pause"
        if state["daily_realized_pnl"] <= -abs(MAX_DAILY_LOSS_USDT):
            return True, "daily loss limit reached"
        if state["consecutive_losses"] >= MAX_CONSECUTIVE_LOSSES:
            return True, "consecutive-loss limit reached"
    return False, ""


def load_markets():
    markets = exchange.load_markets()
    meta = {}
    for symbol, market in markets.items():
        if not market.get("spot") or market.get("active") is False:
            continue
        if not market.get("base") or not market.get("quote"):
            continue
        if market.get("quote") not in ("USDT", "USDC", "BTC", "ETH"):
            continue
        meta[symbol] = market
    with lock:
        state["market_meta"] = meta
        state["market_count"] = len(markets)
        state["eligible_count"] = len(meta)
    log.info("Loaded %s eligible active Bitget Spot markets", len(meta))
    return meta


def refresh_tickers():
    # One bulk request for the entire market universe, not one request per pair.
    tickers = exchange.fetch_tickers()
    with lock:
        state["ticker_count"] = len(tickers)
    return tickers


def update_price_history(tickers):
    now = now_ts()
    with lock:
        for symbol, ticker in tickers.items():
            last = safe_float(ticker.get("last"))
            if last is None or last <= 0:
                continue
            hist = state["price_history"].setdefault(symbol, deque(maxlen=180))
            hist.append((now, last))


def historical_price(symbol, seconds):
    with lock:
        hist = list(state["price_history"].get(symbol, []))
    if not hist:
        return None
    cutoff = now_ts() - seconds
    for timestamp, price in hist:
        if timestamp >= cutoff:
            return price
    return hist[0][1]


def get_fee_rate(symbol):
    now = now_ts()
    with lock:
        cached = state["fee_cache"].get(symbol)
        if cached and now - cached["time"] < FEE_REFRESH_SECONDS:
            return cached["taker"], True
        if cached and now - cached["time"] < FEE_RETRY_SECONDS:
            return None, False

    if not (API_KEY and API_SECRET and API_PASSWORD):
        with lock:
            state["fee_cache"][symbol] = {"time": now, "taker": None}
        return None, False

    try:
        fee = None
        if exchange.has.get("fetchTradingFee"):
            fee = exchange.fetch_trading_fee(symbol)
        elif exchange.has.get("fetchTradingFees"):
            fees = exchange.fetch_trading_fees()
            fee = fees.get(symbol)
        if not fee:
            raise RuntimeError("Bitget did not return a fee record")
        taker = safe_float(fee.get("taker"))
        if taker is None or taker < 0 or taker > 0.02:
            raise RuntimeError("Taker fee missing or outside safety bounds")
        with lock:
            state["fee_cache"][symbol] = {"time": now, "taker": taker}
        return taker, True
    except Exception as exc:
        log.debug("Fee not verified for %s: %s", symbol, exc)
        with lock:
            state["fee_cache"][symbol] = {"time": now, "taker": None}
        return None, False


def fetch_cached_ohlcv(symbol, timeframe, limit=80):
    key = (symbol, timeframe)
    now = now_ts()
    with lock:
        cached = state["candle_cache"].get(key)
        if cached and now - cached["time"] < CANDLE_CACHE_SECONDS:
            return cached["rows"]
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not rows or len(rows) < 10:
        raise RuntimeError(f"Insufficient {timeframe} candles")
    with lock:
        state["candle_cache"][key] = {"time": now, "rows": rows}
    return rows


def candle_context(symbol):
    rows15 = fetch_cached_ohlcv(symbol, "15m", 30)
    rows1h = fetch_cached_ohlcv(symbol, "1h", 24)
    # Use completed candles only; the last row may still be forming.
    c15 = rows15[-2] if len(rows15) >= 2 else rows15[-1]
    c1h = rows1h[-2] if len(rows1h) >= 2 else rows1h[-1]
    close15 = safe_float(c15[4], 0)
    open15 = safe_float(c15[1], 0)
    close1h = safe_float(c1h[4], 0)
    open1h = safe_float(c1h[1], 0)
    change15 = pct_change(close15, open15)
    change1h = pct_change(close1h, open1h)
    # Context permits early entries; it does not require all candles green.
    valid = (
        change15 >= MIN_15M_CHANGE_PCT
        and change1h >= MIN_1H_CHANGE_PCT
        and change15 <= MAX_15M_CHANGE_PCT
        and change1h <= MAX_1H_CHANGE_PCT
    )
    return valid, change15, change1h


def book_confirmation(symbol):
    book = exchange.fetch_order_book(symbol, limit=ORDERBOOK_DEPTH)
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    if not bids or not asks:
        return False, None, None, None
    bid = safe_float(bids[0][0])
    ask = safe_float(asks[0][0])
    if not bid or not ask or ask <= bid:
        return False, None, None, None
    mid = (bid + ask) / 2
    spread = (ask - bid) / mid * 100
    bid_quote = sum(safe_float(p, 0) * safe_float(q, 0) for p, q, *_ in bids[:10])
    ask_quote = sum(safe_float(p, 0) * safe_float(q, 0) for p, q, *_ in asks[:10])
    ratio = bid_quote / ask_quote if ask_quote > 0 else 0
    return spread <= MAX_SPREAD_PCT and ratio >= MIN_BOOK_RATIO, spread, ratio, mid


def estimate_round_trip_net_pct(gross_pct, taker_fee):
    # Entry and exit fee are charged on notional. Conservative approximation.
    return gross_pct - (2.0 * taker_fee * 100.0)


def candidate_score(m20, m60, pullback, change15, change1h, book_ratio):
    score = 0.0
    score += min(max(m20, 0) * 18, 18)
    score += min(max(m60, 0) * 12, 18)
    score += max(0, 14 - abs(pullback - 0.30) * 18)
    score += min(max(change15, 0) * 1.5, 12)
    score += min(max(change1h, 0) * 0.7, 8)
    score += min(max(book_ratio - 1.0, 0) * 20, 15)
    return round(min(score, 100), 2)


def build_candidate(symbol, ticker, market):
    last = safe_float(ticker.get("last"))
    bid = safe_float(ticker.get("bid"))
    ask = safe_float(ticker.get("ask"))
    quote_volume = safe_float(ticker.get("quoteVolume"), 0)
    if not last or last <= 0 or not bid or not ask or quote_volume < MIN_QUOTE_VOLUME_USDT:
        return None

    old20 = historical_price(symbol, 20)
    old60 = historical_price(symbol, 60)
    if old20 is None or old60 is None:
        return None
    m20 = pct_change(last, old20)
    m60 = pct_change(last, old60)
    if not (MIN_MOMENTUM_20S_PCT <= m20 <= MAX_MOMENTUM_20S_PCT):
        return None
    if m60 < MIN_MOMENTUM_1M_PCT:
        return None

    with lock:
        hist = list(state["price_history"].get(symbol, []))
    recent = [price for ts, price in hist if ts >= now_ts() - 60]
    if len(recent) < 4:
        return None
    local_high = max(recent)
    pullback = max(0.0, pct_change(local_high, last))
    if not (MIN_PULLBACK_FROM_LOCAL_HIGH_PCT <= pullback <= MAX_PULLBACK_FROM_LOCAL_HIGH_PCT):
        return None
    # Do not buy if the current one-minute candle has already made an excessive move.
    one_minute_pct = m60
    if one_minute_pct > MAX_ENTRY_1M_PCT:
        return None

    fee, fee_verified = get_fee_rate(symbol)
    if not fee_verified:
        return None

    context_ok, change15, change1h = candle_context(symbol)
    if not context_ok:
        return None

    book_ok, spread, ratio, mid = book_confirmation(symbol)
    if not book_ok:
        return None

    # A renewed uptick is required after the pullback.
    if last <= recent[-2]:
        return None

    # A modest expected move must cover verified round-trip fees plus a margin.
    required_gross = (2 * fee * 100.0) + MIN_NET_EXPECTANCY_PCT
    if m60 < required_gross * 0.20:
        return None

    score = candidate_score(m20, m60, pullback, change15, change1h, ratio)
    if score < 48:
        return None

    return {
        "symbol": symbol, "price": last, "score": score,
        "m20": round(m20, 4), "m60": round(m60, 4),
        "pullback": round(pullback, 4),
        "change15m": round(change15, 4),
        "change1h": round(change1h, 4),
        "spread": round(spread, 4), "book_ratio": round(ratio, 3),
        "fee": fee, "quote_volume": quote_volume, "time": now_ts(),
    }


def entry_allowed(candidate):
    paused, reason = is_paused()
    if paused:
        return False, reason
    with lock:
        positions = state["open_positions"]
        if len(positions) >= MAX_POSITIONS:
            return False, "maximum positions reached"
        if candidate["symbol"] in positions:
            return False, "already holding symbol"
        free = PAPER_START_BALANCE - sum(p["cost"] for p in positions.values())
        if free < POSITION_SIZE:
            return False, "insufficient paper balance"
    return True, ""


def open_paper_position(candidate):
    allowed, reason = entry_allowed(candidate)
    if not allowed:
        return False
    symbol = candidate["symbol"]
    entry_price = candidate["price"]
    fee = candidate["fee"]
    quantity = POSITION_SIZE / entry_price
    entry_fee = POSITION_SIZE * fee
    position = {
        "symbol": symbol, "entry_price": entry_price, "quantity": quantity,
        "cost": POSITION_SIZE, "entry_fee": entry_fee, "fee": fee,
        "opened_at": now_ts(), "opened_iso": utc_now(),
        "best_net_pct": -999.0, "worst_net_pct": 999.0,
        "peak_net_pct": -999.0, "locked_net_pct": None,
        "weak_momentum_checks": 0, "last_net_pct": 0.0,
        "last_price": entry_price, "last_reason": "",
        "candidate": candidate,
    }
    with lock:
        if len(state["open_positions"]) >= MAX_POSITIONS or symbol in state["open_positions"]:
            return False
        state["open_positions"][symbol] = position
        state["reserved_capital"] += POSITION_SIZE
    msg = (
        f"MATU PAPER ENTRY\n{symbol}\n"
        f"Allocation: {POSITION_SIZE:.2f} USDT\n"
        f"Entry: {entry_price:.10g}\n"
        f"Score: {candidate['score']:.1f}\n"
        f"20s / 60s momentum: {candidate['m20']:+.3f}% / {candidate['m60']:+.3f}%\n"
        f"Pullback: {candidate['pullback']:.3f}%\n"
        f"15m / 1h context: {candidate['change15m']:+.2f}% / {candidate['change1h']:+.2f}%\n"
        f"Spread / book ratio: {candidate['spread']:.3f}% / {candidate['book_ratio']:.2f}\n"
        f"Verified taker fee: {fee*100:.4f}%\n"
        f"Paper only - no real order placed."
    )
    log.info("PAPER ENTRY %s score=%.1f price=%s", symbol, candidate["score"], entry_price)
    telegram(msg, key=f"entry-{symbol}", force=True)
    return True


def position_net(position, mark_price):
    gross_value = position["quantity"] * mark_price
    exit_fee = gross_value * position["fee"]
    net_value = gross_value - exit_fee
    pnl = net_value - position["cost"] - position["entry_fee"]
    pct = pnl / position["cost"] * 100.0
    return pnl, pct, gross_value


def momentum_still_healthy(symbol):
    p20 = historical_price(symbol, 20)
    p60 = historical_price(symbol, 60)
    with lock:
        hist = list(state["price_history"].get(symbol, []))
    if len(hist) < 3 or p20 is None or p60 is None:
        return None
    last = hist[-1][1]
    m20 = pct_change(last, p20)
    m60 = pct_change(last, p60)
    return m20 > -0.08 and m60 > -0.20


def close_paper_position(symbol, mark_price, reason):
    with lock:
        position = state["open_positions"].get(symbol)
    if not position:
        return
    pnl, pct, gross_value = position_net(position, mark_price)
    holding = max(0.0, now_ts() - position["opened_at"])
    record = {
        "symbol": symbol, "entry_price": position["entry_price"],
        "exit_price": mark_price, "pnl": pnl, "pnl_pct": pct,
        "holding_seconds": holding, "reason": reason, "closed_at": utc_now(),
    }
    with lock:
        state["open_positions"].pop(symbol, None)
        state["reserved_capital"] = max(0.0, state["reserved_capital"] - position["cost"])
        state["paper_balance"] += pnl
        state["realized_pnl"] += pnl
        state["daily_realized_pnl"] += pnl
        state["closed_trades"].appendleft(record)
        if pnl < 0:
            state["consecutive_losses"] += 1
        else:
            state["consecutive_losses"] = 0
        if state["daily_realized_pnl"] <= -abs(MAX_DAILY_LOSS_USDT):
            state["paused_until"] = now_ts() + DAILY_PAUSE_SECONDS
    msg = (
        f"MATU PAPER EXIT\n{symbol}\n"
        f"Reason: {reason}\n"
        f"Holding time: {holding/60:.2f} min\n"
        f"Net P/L: {pnl:+.5f} USDT ({pct:+.3f}%)\n"
        f"Exit price: {mark_price:.10g}\n"
        f"Paper balance: {state['paper_balance']:.5f} USDT\n"
        f"Realized account P/L: {state['realized_pnl']:+.5f} USDT\n"
        f"Paper only - no real order placed."
    )
    log.info("PAPER EXIT %s pnl=%+.5f (%+.3f%%) reason=%s", symbol, pnl, pct, reason)
    telegram(msg, key=f"exit-{symbol}", force=True)


def manage_positions(tickers):
    with lock:
        positions = list(state["open_positions"].items())
    for symbol, position in positions:
        ticker = tickers.get(symbol) or {}
        mark = safe_float(ticker.get("last"))
        if not mark or mark <= 0:
            continue
        pnl, net_pct, _ = position_net(position, mark)
        holding = now_ts() - position["opened_at"]
        with lock:
            live = state["open_positions"].get(symbol)
            if not live:
                continue
            live["last_price"] = mark
            live["last_net_pct"] = net_pct
            live["best_net_pct"] = max(live["best_net_pct"], net_pct)
            live["worst_net_pct"] = min(live["worst_net_pct"], net_pct)
            live["peak_net_pct"] = max(live["peak_net_pct"], net_pct)

        # Absolute hard stop has priority over every other exit rule.
        if net_pct <= -abs(HARD_STOP_NET_PCT):
            close_paper_position(symbol, mark, f"hard net stop-loss reached ({net_pct:.3f}%)")
            continue
        if holding >= MAX_HOLD_SECONDS:
            close_paper_position(symbol, mark, "maximum holding time reached (60 minutes)")
            continue

        # Dynamic profit lock: only activates after a meaningful net gain.
        peak = position["peak_net_pct"]
        if peak >= PROTECT_START_NET_PCT:
            lock_level = max(0.0, peak - INITIAL_GIVEBACK_PCT)
            if peak >= PROTECT_START_NET_PCT + LOCK_STEP_NET_PCT:
                lock_level = max(lock_level, peak - LOCKED_GIVEBACK_PCT)
            with lock:
                live = state["open_positions"].get(symbol)
                if live:
                    live["locked_net_pct"] = lock_level
            if net_pct <= lock_level:
                close_paper_position(symbol, mark, f"dynamic profit protection (locked threshold {lock_level:.3f}%)")
                continue

        # Losing-position handling: give a brief recovery window, but do not
        # override the hard stop. Repeated weak momentum confirms deterioration.
        if net_pct < 0:
            healthy = momentum_still_healthy(symbol)
            with lock:
                live = state["open_positions"].get(symbol)
                if not live:
                    continue
                if healthy is False:
                    live["weak_momentum_checks"] += 1
                elif healthy is True:
                    live["weak_momentum_checks"] = max(0, live["weak_momentum_checks"] - 1)
                weak_checks = live["weak_momentum_checks"]
            if holding >= LOSER_RECOVERY_GRACE_SECONDS and weak_checks >= MOMENTUM_EXIT_CONFIRMATIONS:
                close_paper_position(symbol, mark, "repeated momentum deterioration confirmed")
                continue
        else:
            with lock:
                live = state["open_positions"].get(symbol)
                if live:
                    live["weak_momentum_checks"] = 0

    with lock:
        state["risk_checks"] += 1


def scan_once():
    started = now_ts()
    if not state["market_meta"]:
        load_markets()
    tickers = refresh_tickers()
    update_price_history(tickers)
    manage_positions(tickers)

    # Candidate pre-filter from bulk tickers avoids deep-checking thousands of
    # markets individually. Candle and order-book checks are limited to the
    # strongest liquid symbols per scan to respect exchange rate limits.
    with lock:
        markets = dict(state["market_meta"])
    pre = []
    for symbol, market in markets.items():
        ticker = tickers.get(symbol)
        if not ticker:
            continue
        qv = safe_float(ticker.get("quoteVolume"), 0)
        last = safe_float(ticker.get("last"))
        if qv < MIN_QUOTE_VOLUME_USDT or not last:
            continue
        old20 = historical_price(symbol, 20)
        old60 = historical_price(symbol, 60)
        if old20 is None or old60 is None:
            continue
        m20 = pct_change(last, old20)
        m60 = pct_change(last, old60)
        if MIN_MOMENTUM_20S_PCT <= m20 <= MAX_MOMENTUM_20S_PCT and m60 >= MIN_MOMENTUM_1M_PCT:
            pre.append((qv, symbol, ticker, market))
    pre.sort(key=lambda x: x[0], reverse=True)
    pre = pre[:MAX_MARKETS_FOR_CANDLE_CONTEXT]

    candidates = []
    for _, symbol, ticker, market in pre:
        try:
            candidate = build_candidate(symbol, ticker, market)
            if candidate:
                candidates.append(candidate)
        except ccxt.RateLimitExceeded:
            log.warning("Rate limit reached during candidate validation; ending deep scan")
            break
        except Exception as exc:
            log.debug("Candidate check skipped %s: %s", symbol, exc)

    candidates.sort(key=lambda x: x["score"], reverse=True)
    opened = 0
    for candidate in candidates:
        if open_paper_position(candidate):
            opened += 1
        with lock:
            if len(state["open_positions"]) >= MAX_POSITIONS:
                break

    duration = now_ts() - started
    with lock:
        state["last_scan"] = utc_now()
        state["last_scan_duration"] = round(duration, 3)
        state["scan_count"] += 1
        state["candidate_count"] = len(candidates)
        state["fee_verified_count"] = sum(
            1 for value in state["fee_cache"].values() if value.get("taker") is not None
        )
        state["last_candidates"] = candidates[:10]
        open_count = len(state["open_positions"])
    log.info(
        "SCAN #%s | tickers=%s | eligible=%s | deep_checked=%s | candidates=%s | "
        "opened=%s | positions=%s/%s | fee_verified=%s | duration=%.2fs",
        state["scan_count"], len(tickers), len(markets), len(pre), len(candidates),
        opened, open_count, MAX_POSITIONS, state["fee_verified_count"], duration,
    )


def scan_loop():
    while not stop_event.is_set():
        started = now_ts()
        try:
            scan_once()
            with lock:
                state["last_error"] = None
        except Exception as exc:
            with lock:
                state["last_error"] = str(exc)
            log.exception("Scan failed: %s", exc)
        elapsed = now_ts() - started
        stop_event.wait(max(0.1, SCAN_INTERVAL - elapsed))


def risk_loop():
    while not stop_event.is_set():
        try:
            # Risk checks use a bulk ticker refresh each second so open positions
            # are not dependent on the slower candidate-selection pass.
            if state["open_positions"]:
                tickers = refresh_tickers()
                update_price_history(tickers)
                manage_positions(tickers)
        except Exception as exc:
            log.warning("Risk-check refresh failed: %s", exc)
        stop_event.wait(RISK_CHECK_INTERVAL)


def serializable_status():
    with lock:
        positions = []
        unrealized = 0.0
        for symbol, p in state["open_positions"].items():
            mark = p.get("last_price", p["entry_price"])
            pnl, pct, _ = position_net(p, mark)
            unrealized += pnl
            positions.append({
                "symbol": symbol, "entry_price": p["entry_price"],
                "mark_price": mark, "net_pnl_usdt": round(pnl, 6),
                "net_pnl_pct": round(pct, 4),
                "best_net_pct": round(p["best_net_pct"], 4),
                "worst_net_pct": round(p["worst_net_pct"], 4),
                "locked_net_pct": p["locked_net_pct"],
                "holding_minutes": round((now_ts()-p["opened_at"])/60, 2),
                "allocation_usdt": p["cost"],
            })
        return {
            "app": APP_NAME, "mode": "PAPER_ONLY",
            "real_orders_enabled": False,
            "started_at": datetime.fromtimestamp(state["started_at"], timezone.utc).isoformat(),
            "last_scan": state["last_scan"], "last_scan_duration_seconds": state["last_scan_duration"],
            "scan_count": state["scan_count"], "market_count": state["market_count"],
            "eligible_active_spot_markets": state["eligible_count"],
            "last_ticker_count": state["ticker_count"],
            "last_deep_checked": min(state["eligible_count"], MAX_MARKETS_FOR_CANDLE_CONTEXT),
            "last_candidate_count": state["candidate_count"],
            "verified_fee_symbols_cached": state["fee_verified_count"],
            "paper_balance_usdt": round(state["paper_balance"], 6),
            "starting_paper_balance_usdt": PAPER_START_BALANCE,
            "reserved_capital_usdt": round(state["reserved_capital"], 6),
            "free_capital_usdt": round(PAPER_START_BALANCE-state["reserved_capital"], 6),
            "realized_pnl_usdt": round(state["realized_pnl"], 6),
            "daily_realized_pnl_usdt": round(state["daily_realized_pnl"], 6),
            "unrealized_pnl_usdt": round(unrealized, 6),
            "open_positions": positions, "closed_trade_count": len(state["closed_trades"]),
            "consecutive_losses": state["consecutive_losses"],
            "paused": now_ts() < state["paused_until"],
            "last_error": state["last_error"], "risk_checks": state["risk_checks"],
            "settings": {
                "scan_interval_seconds": SCAN_INTERVAL,
                "risk_check_interval_seconds": RISK_CHECK_INTERVAL,
                "position_size_usdt": POSITION_SIZE, "max_positions": MAX_POSITIONS,
                "hard_net_stop_pct": HARD_STOP_NET_PCT,
                "max_hold_minutes": MAX_HOLD_SECONDS/60,
                "profit_protection_start_pct": PROTECT_START_NET_PCT,
                "verified_fee_required": True,
                "paper_only": True,
            },
        }


@app.get("/")
def home():
    return jsonify({"app": APP_NAME, "status": "running", "mode": "PAPER_ONLY",
                    "message": "MATU Bitget Spot paper momentum scanner"})


@app.get("/ping")
def ping():
    return jsonify({"ok": True, "time": utc_now()})


@app.get("/status")
def status():
    return jsonify(serializable_status())


@app.get("/markets")
def markets():
    with lock:
        names = list(state["market_meta"].keys())
    return jsonify({"count": len(names), "markets": names})


@app.get("/trades")
def trades():
    with lock:
        return jsonify({"trades": list(state["closed_trades"])})


@app.get("/candidates")
def candidates():
    with lock:
        return jsonify({"candidates": state["last_candidates"]})


def startup():
    log.info("=" * 72)
    log.info("MATU STARTING - PAPER MODE ONLY - NO REAL ORDERS OR FUND MOVEMENT")
    log.info(
        "Balance=%.2f | position=%.2f | max_positions=%s | reserve=%.2f | "
        "scan=%.1fs | risk_check=%.1fs",
        PAPER_START_BALANCE, POSITION_SIZE, MAX_POSITIONS,
        PAPER_START_BALANCE - POSITION_SIZE * MAX_POSITIONS,
        SCAN_INTERVAL, RISK_CHECK_INTERVAL,
    )
    log.info(
        "15m/1h context | hard stop=-%.2f%% net | max hold=%.0f min | "
        "dynamic profit protection starts=+%.2f%% net",
        HARD_STOP_NET_PCT, MAX_HOLD_SECONDS/60, PROTECT_START_NET_PCT,
    )
    if not (API_KEY and API_SECRET and API_PASSWORD):
        log.warning(
            "Bitget API credentials are missing. Authenticated account fee "
            "verification is unavailable; entries will remain disabled."
        )
    else:
        log.info("Authenticated Bitget fee verification enabled; no fallback fee is used.")
    if not (BOT_TOKEN and TELEGRAM_CHAT_ID):
        log.info("Telegram alerts are not configured.")
    load_markets()
    threading.Thread(target=scan_loop, name="matu-scan", daemon=True).start()
    threading.Thread(target=risk_loop, name="matu-risk", daemon=True).start()


if __name__ == "__main__":
    startup()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
