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
# - Maximum 4 simultaneous paper positions, $5 target each
# - $25 virtual account: up to $20 allocated and $5 kept in reserve
# - Account reports balance, free funds, unrealized P/L, realized P/L and equity
# - Scans every 5 seconds using live ticker/order-book data
# - 15m is the minimum entry timeframe; 1h supplies broader trend context
# - Developing 15m candles can qualify before candle close; signals are labelled provisional
# - 1m/2m readings remain available for position-exit monitoring only
# - Fast preliminary screening narrows the universe before rate-limited OHLCV checks
# - No compulsory minimum holding time: exits follow live price/momentum conditions.
# - Every new net-profit high is recorded; tiny giveback adapts to growth health.
# - Weak/reversing losers exit after repeated multi-factor confirmation; hard stop overrides.
# - Position health includes 20s/60s/1m momentum, order-book depth, trade flow,
#   spread, slippage, 15m/1h structure, support and relative 15m volume.
# - Maximum holding time is a safety cap, never a minimum wait.
# - TP, SL and trailing protection calculated net of fees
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
POSITION_CHECK_SECONDS = 5  # Open positions are evaluated on a fixed 5-second cadence.

PAPER_CAPITAL_USDT = float(os.getenv("PAPER_CAPITAL_USDT", "25"))
POSITION_BUDGET_USDT = float(os.getenv("POSITION_BUDGET_USDT", "5"))
MAX_OPEN_POSITIONS = min(4, max(1, int(os.getenv("MAX_OPEN_POSITIONS", "4"))))

MAX_CANDIDATES_PER_CYCLE = max(5, int(os.getenv("MAX_CANDIDATES_PER_CYCLE", "40")))
ORDER_BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.30"))
MIN_24H_QUOTE_VOLUME_USDT = float(os.getenv("MIN_24H_QUOTE_VOLUME_USDT", "0"))
MAX_DATA_AGE_SECONDS = float(os.getenv("MAX_DATA_AGE_SECONDS", "20"))
MAX_DEPTH_SLIPPAGE_PCT = float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.50"))

# LIVE PRE-SCREEN FILTERS
# Live ticker data is screened every 5 seconds. Only the strongest early
# candidates are then checked against 15m and 1h candle context.
MIN_20S_MOMENTUM_PCT = float(os.getenv("MATU_MIN_20S_MOMENTUM_PCT", "0.10"))
MIN_60S_CONTEXT_PCT = float(os.getenv("MATU_MIN_60S_CONTEXT_PCT", "-0.15"))
MAX_20S_RISE_PCT = float(os.getenv("MATU_MAX_20S_RISE_PCT", "0.80"))
MAX_60S_RISE_PCT = float(os.getenv("MATU_MAX_60S_RISE_PCT", "1.50"))
MIN_ACCELERATION_PCT = float(os.getenv("MATU_MIN_ACCELERATION_PCT", "0.08"))
MAX_PULLBACK_FROM_60S_HIGH_PCT = float(os.getenv("MATU_MAX_PULLBACK_60S_PCT", "0.35"))
MIN_ORDERBOOK_IMBALANCE = float(os.getenv("MIN_ORDERBOOK_IMBALANCE", "1.05"))
MAX_TIMEFRAME_CHECKS_PER_CYCLE = max(1, int(os.getenv("MATU_MAX_TIMEFRAME_CHECKS_PER_CYCLE", "2")))
TIMEFRAME_15M_CACHE_SECONDS = max(30, int(os.getenv("MATU_15M_CACHE_SECONDS", "60")))
TIMEFRAME_1H_CACHE_SECONDS = max(60, int(os.getenv("MATU_1H_CACHE_SECONDS", "300")))

# Risk/exit settings. P/L values are NET estimates after both-side fees.
# Dynamic net exit policy. All P/L thresholds include estimated entry and exit fees.
# The hard stop is an unconditional safety exit; ordinary loss exits require
# confirmed deterioration so a single noisy 5-second tick does not force a close.
HARD_STOP_NET_PCT = float(os.getenv("HARD_STOP_NET_PCT", "-3.00"))
# Record every new net-profit high, including changes as small as 0.0001 USDT.
# A tiny controlled pullback is tolerated so one noisy tick does not close a runner.
PROFIT_LOCK_BASE_GIVEBACK_USDT = max(0.0001, float(os.getenv("PROFIT_LOCK_BASE_GIVEBACK_USDT", "0.0005")))
PROFIT_LOCK_STRONG_GIVEBACK_USDT = max(PROFIT_LOCK_BASE_GIVEBACK_USDT, float(os.getenv("PROFIT_LOCK_STRONG_GIVEBACK_USDT", "0.0015")))
PROFIT_LOCK_WEAK_GIVEBACK_USDT = max(0.0001, min(PROFIT_LOCK_BASE_GIVEBACK_USDT, float(os.getenv("PROFIT_LOCK_WEAK_GIVEBACK_USDT", "0.0002"))))
PROFIT_LOCK_ACTIVATION_USDT = max(0.0, float(os.getenv("PROFIT_LOCK_ACTIVATION_USDT", "0.0001")))
MOMENTUM_CONFIRMATION_CYCLES = max(2, int(os.getenv("MOMENTUM_CONFIRMATION_CYCLES", "3")))
MOMENTUM_SCORE_DROP = float(os.getenv("MOMENTUM_SCORE_DROP", "12"))
MOMENTUM_WEAK_20S_PCT = float(os.getenv("MOMENTUM_WEAK_20S_PCT", "0.00"))
MOMENTUM_WEAK_60S_PCT = float(os.getenv("MOMENTUM_WEAK_60S_PCT", "-0.05"))
SEVERE_REVERSAL_20S_PCT = float(os.getenv("SEVERE_REVERSAL_20S_PCT", "-0.50"))
SEVERE_REVERSAL_60S_PCT = float(os.getenv("SEVERE_REVERSAL_60S_PCT", "-0.80"))
WEAK_BID_IMBALANCE = float(os.getenv("WEAK_BID_IMBALANCE", "0.90"))
SEVERE_BID_IMBALANCE = float(os.getenv("SEVERE_BID_IMBALANCE", "0.65"))
MAX_POSITION_DATA_AGE_SECONDS = max(5.0, float(os.getenv("MAX_POSITION_DATA_AGE_SECONDS", "20")))
MAX_HOLDING_MINUTES = max(1, int(os.getenv("MAX_HOLDING_MINUTES", "60")))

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
timeframe_cache = {}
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


def get_quote_usdt_rate(ex, quote, tickers):
    """Conservative direct-market mark only; no guessed cross conversions."""
    if quote == "USDT":
        return 1.0, "USDT"
    direct = f"{quote}/USDT"
    inverse = f"USDT/{quote}"
    if direct in markets:
        ticker = tickers.get(direct) or {}
        value = safe_float(ticker.get("ask")) or safe_float(ticker.get("last")) or safe_float(ticker.get("bid"))
        if valid_num(value):
            return value, direct
    if inverse in markets:
        ticker = tickers.get(inverse) or {}
        value = safe_float(ticker.get("bid")) or safe_float(ticker.get("last")) or safe_float(ticker.get("ask"))
        if valid_num(value):
            return 1.0 / value, inverse
    return None, "no direct USDT valuation market"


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
    """Calculate early 20s/60s entry signals plus 1m/2m exit context."""
    last = safe_float(ticker.get("last"))
    bid = safe_float(ticker.get("bid"))
    ask = safe_float(ticker.get("ask"))
    if not all(valid_num(v) for v in (last, bid, ask)) or ask < bid:
        return None

    hist = symbol_history[symbol]
    p20 = price_at(hist, 20)
    p40 = price_at(hist, 40)
    p60 = price_at(hist, 60)
    p1m = price_at(hist, 60)
    p2m = price_at(hist, 120)
    if not all(valid_num(v) for v in (p20, p40, p60, p1m)):
        return None

    r20 = pct_change(last, p20)
    r40 = pct_change(p20, p60)
    r60 = pct_change(last, p60)
    r1 = pct_change(last, p1m)
    r2 = pct_change(last, p2m) if valid_num(p2m) else r1
    if None in (r20, r40, r60, r1, r2):
        return None

    cutoff_60s = now_ts() - 60.0
    recent_prices = [price for ts, price in hist if ts >= cutoff_60s]
    recent_high = max([last] + recent_prices)
    pullback = pct_change(last, recent_high)
    if pullback is None:
        return None

    spread = spread_pct(bid, ask)
    if spread is None:
        return None
    quote_volume = safe_float(ticker.get("quoteVolume"), 0.0) or 0.0
    volume_usdt = quote_volume * quote_rate

    # Compare the latest 20s impulse against the average 20s pace
    # across the preceding 40s. Positive acceleration means movement is starting.
    acceleration = r20 - (r40 / 2.0)
    liquidity_bonus = max(0.0, min(10.0, math.log10(max(volume_usdt, 1.0)) - 4.0))
    score = max(0.0, min(100.0, 50.0 + r20 * 22.0 + acceleration * 18.0
                         + liquidity_bonus - spread * 18.0))
    return {
        "symbol": symbol, "last": last, "bid": bid, "ask": ask,
        "spread_pct": spread, "quote_volume_usdt": volume_usdt,
        "return_20s_pct": r20, "return_40s_pct": r40,
        "return_60s_pct": r60, "acceleration_pct": acceleration,
        "pullback_from_60s_high_pct": pullback,
        "return_1m_pct": r1, "return_2m_pct": r2,
        "acceleration": r1 - (r2 / 2.0),
        "score": score, "quote_rate": quote_rate,
    }


def ema(values, period):
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1.0)
    value = sum(values[:period]) / period
    for item in values[period:]:
        value = alpha * item + (1.0 - alpha) * value
    return value


def rsi_wilder(values, period=14):
    if len(values) < period + 1:
        return None
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss <= 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def fetch_timeframe_context(ex, symbol, live_price):
    """Use 15m as minimum entry structure and 1h as trend context.

    The latest 15m candle is intentionally treated as developing: live price
    can qualify before its close. Closed candles establish the EMA/RSI baseline.
    """
    now = now_ts()
    cached = timeframe_cache.get(symbol, {})
    cached_15 = cached.get("15m")
    cached_1h = cached.get("1h")
    need_15 = not cached_15 or now - cached_15.get("time", 0) >= TIMEFRAME_15M_CACHE_SECONDS
    need_1h = not cached_1h or now - cached_1h.get("time", 0) >= TIMEFRAME_1H_CACHE_SECONDS

    try:
        if need_15:
            rows = ex.fetch_ohlcv(symbol, timeframe="15m", limit=65)
            closes = [safe_float(row[4]) for row in (rows or []) if len(row) >= 6]
            closes = [v for v in closes if valid_num(v)]
            volumes = [safe_float(row[5], 0.0) or 0.0 for row in (rows or []) if len(row) >= 6]
            if len(closes) < 52:
                raise ValueError("not enough 15m candle history")
            # Last candle is usually still forming. Use completed closes for EMA,
            # and append live price to calculate a provisional RSI reading.
            completed = closes[:-1]
            e20 = ema(completed, 20)
            e50 = ema(completed, 50)
            previous_rsi = rsi_wilder(completed, 14)
            live_series = completed + [live_price]
            live_rsi = rsi_wilder(live_series, 14)
            cached_15 = {
                "time": now, "ema20": e20, "ema50": e50,
                "previous_rsi": previous_rsi,
                "completed_closes": completed,
                "completed_volumes": volumes[:-1] if len(volumes) >= len(closes) else [],
                "last_closed": completed[-1],
            }
            timeframe_cache.setdefault(symbol, {})["15m"] = cached_15

        if need_1h:
            rows = ex.fetch_ohlcv(symbol, timeframe="1h", limit=65)
            closes = [safe_float(row[4]) for row in (rows or []) if len(row) >= 6]
            closes = [v for v in closes if valid_num(v)]
            if len(closes) < 52:
                raise ValueError("not enough 1h candle history")
            completed = closes[:-1]
            e20 = ema(completed, 20)
            e50 = ema(completed, 50)
            # EMA20 direction over three completed hourly observations.
            e20_prior = ema(completed[:-3], 20) if len(completed) > 53 else None
            rising = bool(e20 is not None and e20_prior is not None and e20 > e20_prior)
            cached_1h = {
                "time": now, "ema20": e20, "ema50": e50,
                "ema20_rising": rising, "last_closed": completed[-1],
            }
            timeframe_cache.setdefault(symbol, {})["1h"] = cached_1h

        c15 = cached_15 or {}
        c1h = cached_1h or {}
        e15_20, e15_50 = c15.get("ema20"), c15.get("ema50")
        rsi_prev = c15.get("previous_rsi")
        # Recalculate provisional 15m RSI with the latest live price on every
        # scan, even while the OHLCV baseline remains cached to reduce API load.
        completed_15m = c15.get("completed_closes") or []
        rsi_now = rsi_wilder(completed_15m + [live_price], 14) if completed_15m else None
        e1h_20, e1h_50 = c1h.get("ema20"), c1h.get("ema50")
        if not all(valid_num(v) for v in (e15_20, e15_50, rsi_now, rsi_prev, e1h_20, e1h_50)):
            return None, "15m/1h indicator history incomplete"

        fifteen_ok = live_price > e15_20 and (rsi_now >= 45.0 and rsi_now > rsi_prev)
        hourly_ok = live_price > e1h_50 and (e1h_20 >= e1h_50 or c1h.get("ema20_rising", False))
        context = {
            "15m_ema20": e15_20, "15m_ema50": e15_50,
            "15m_rsi_live": rsi_now, "15m_rsi_previous": rsi_prev,
            "1h_ema20": e1h_20, "1h_ema50": e1h_50,
            "1h_ema20_rising": bool(c1h.get("ema20_rising", False)),
            "15m_signal": "PROVISIONAL - developing candle" if fifteen_ok else "NOT CONFIRMED",
            "15m_candle_mode": "developing; not yet closed",
            "1h_trend": "BULLISH/IMPROVING" if hourly_ok else "NOT CONFIRMED",
        }
        if not fifteen_ok:
            return context, "15m setup not improving yet"
        if not hourly_ok:
            return context, "1h trend filter not bullish or improving"
        return context, "15m developing setup + 1h trend passed"
    except Exception as exc:
        # Do not silently pass a candidate when required candle data is unavailable.
        timeframe_cache.setdefault(symbol, {})["error_time"] = now
        timeframe_cache[symbol]["error"] = str(exc)
        return None, f"timeframe data unavailable: {exc}"


def entry_eligible(metrics):
    if not metrics:
        return False, "waiting for live price history and early impulse"
    if metrics["spread_pct"] > MAX_SPREAD_PCT:
        return False, "spread too wide"
    if MIN_24H_QUOTE_VOLUME_USDT > 0 and metrics["quote_volume_usdt"] < MIN_24H_QUOTE_VOLUME_USDT:
        return False, "24h volume below configured floor"

    r20 = metrics["return_20s_pct"]
    r60 = metrics["return_60s_pct"]
    acceleration = metrics["acceleration_pct"]
    pullback = metrics["pullback_from_60s_high_pct"]

    if r20 < MIN_20S_MOMENTUM_PCT:
        return False, "early 20-second buying impulse not yet present"
    if r20 > MAX_20S_RISE_PCT:
        return False, "20-second move already extended"
    if r60 < MIN_60S_CONTEXT_PCT:
        return False, "60-second context too weak"
    if r60 > MAX_60S_RISE_PCT:
        return False, "60-second move already extended; avoid chasing"
    if acceleration < MIN_ACCELERATION_PCT:
        return False, "latest 20-second move is not accelerating"
    if pullback < -MAX_PULLBACK_FROM_60S_HIGH_PCT:
        return False, "price pulled back too far from its 60-second high"
    return True, "early momentum eligible"

def estimate_holding_minutes(score, r1, r2):
    """Display-only estimate, not a promise or automatic early-exit timer."""
    strength = max(0.0, min(1.0, (score - 55.0) / 35.0))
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

    quote_rate, conversion_source = get_quote_usdt_rate(ex, market["quote"], tickers)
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
        "highest_net_pnl_usdt": -999.0, "protected_profit_floor_usdt": 0.0,
        "last_net_pct": 0.0, "last_net_pnl_usdt": 0.0,
        "last_liquidation_usdt": 0.0,
        "last_momentum_score": candidate["score"],
        "latest_momentum": {
            "score": candidate["score"],
            "return_20s_pct": candidate["return_20s_pct"],
            "return_60s_pct": candidate["return_60s_pct"],
            "acceleration_pct": candidate["acceleration_pct"],
            "return_1m_pct": candidate["return_1m_pct"],
            "return_2m_pct": candidate["return_2m_pct"],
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
    book_ts = safe_float((book or {}).get("timestamp"))
    book_age = max(0.0, now_ts() - book_ts / 1000.0) if book_ts else None
    if book_age is not None and book_age > MAX_POSITION_DATA_AGE_SECONDS:
        return None, f"order book is stale ({book_age:.1f}s)"

    fill = consume_bids(book, position["qty"])
    if not fill:
        return None, "insufficient bid depth to liquidate full position"
    gross_quote, sold_base, avg_bid = fill
    bids = (book or {}).get("bids") or []
    asks = (book or {}).get("asks") or []
    best_bid = safe_float(bids[0][0]) if bids else None
    best_ask = safe_float(asks[0][0]) if asks else None
    exit_slippage_pct = pct_change(avg_bid, best_bid) if valid_num(best_bid) else None
    live_spread_pct = spread_pct(best_bid, best_ask) if valid_num(best_bid) and valid_num(best_ask) else None
    live_imbalance = book_imbalance(book)
    ticker = (tickers or {}).get(symbol) or {}
    ticker_ts = safe_float(ticker.get("timestamp"))
    ticker_age = max(0.0, now_ts() - ticker_ts / 1000.0) if ticker_ts else None
    quote_rate, conversion_source = get_quote_usdt_rate(ex, position["quote"], tickers or {})
    if not valid_num(quote_rate):
        return None, "quote conversion unavailable"
    conversion_age = None
    if conversion_source != "USDT":
        conversion_ticker = (tickers or {}).get(conversion_source) or {}
        conversion_ts = safe_float(conversion_ticker.get("timestamp"))
        conversion_age = max(0.0, now_ts() - conversion_ts / 1000.0) if conversion_ts else None
        if conversion_age is None or conversion_age > MAX_POSITION_DATA_AGE_SECONDS:
            return None, "quote-to-USDT conversion ticker missing timestamp or stale"

    exit_fee_rate = safe_float(position.get("exit_fee_rate"), position["entry_fee_rate"])
    net_quote = gross_quote * (1.0 - exit_fee_rate)
    liquidation_usdt = net_quote * quote_rate
    pnl_usdt = liquidation_usdt - position["entry_cost_usdt"]
    pnl_pct = (pnl_usdt / position["entry_cost_usdt"]) * 100.0
    return {
        "gross_quote": gross_quote, "net_quote": net_quote, "avg_bid": avg_bid,
        "liquidation_usdt": liquidation_usdt, "pnl_usdt": pnl_usdt,
        "pnl_pct": pnl_pct, "quote_conversion_source": conversion_source,
        "best_bid": best_bid, "best_ask": best_ask,
        "spread_pct": live_spread_pct, "book_imbalance": live_imbalance,
        "exit_slippage_pct": exit_slippage_pct,
        "ticker_age_seconds": ticker_age,
        "quote_conversion_age_seconds": conversion_age,
        "quote_volume": safe_float(ticker.get("quoteVolume")),
        "book_timestamp": (book or {}).get("timestamp"),
        "book_age_seconds": book_age,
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
            "highest_unrealized_pnl_usdt": position.get("highest_net_pnl_usdt", 0.0),
            "protected_profit_floor_usdt": position.get("protected_profit_floor_usdt", 0.0),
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


def fetch_position_trade_flow(ex, symbol, quote_rate):
    """Best-effort recent taker buy/sell flow; missing tape data is neutral, not bearish."""
    if not valid_num(quote_rate):
        return {"available": False, "reason": "quote conversion unavailable"}
    try:
        trades = ex.fetch_trades(symbol, limit=100)
    except Exception as exc:
        log.debug("Recent trade-flow lookup unavailable for %s: %s", symbol, exc)
        return {"available": False, "reason": "trade feed unavailable"}

    cutoff_ms = int((now_ts() - 60.0) * 1000)
    buy_quote = 0.0
    sell_quote = 0.0
    newest_ms = None
    count = 0
    for trade in trades or []:
        ts = safe_float(trade.get("timestamp"))
        side = str(trade.get("side") or "").lower()
        price = safe_float(trade.get("price"))
        amount = safe_float(trade.get("amount"))
        if ts is None or ts < cutoff_ms or side not in ("buy", "sell") or not valid_num(price) or not valid_num(amount):
            continue
        quote_value_usdt = price * amount * quote_rate
        if side == "buy":
            buy_quote += quote_value_usdt
        else:
            sell_quote += quote_value_usdt
        newest_ms = max(newest_ms or ts, ts)
        count += 1

    total = buy_quote + sell_quote
    age = max(0.0, now_ts() - newest_ms / 1000.0) if newest_ms else None
    if count == 0 or total <= 0:
        return {"available": False, "reason": "no timestamped aggressor trades in last 60s", "trade_count": 0}
    ratio = buy_quote / sell_quote if sell_quote > 0 else (10.0 if buy_quote > 0 else None)
    return {
        "available": ratio is not None and age is not None and age <= MAX_POSITION_DATA_AGE_SECONDS,
        "buy_quote_usdt": buy_quote, "sell_quote_usdt": sell_quote,
        "total_quote_usdt": total, "buy_sell_ratio": ratio,
        "trade_count": count, "newest_trade_age_seconds": age,
    }


def cached_position_structure(symbol, live_price):
    """Read cached 15m/1h structure without making a blocking candle request."""
    cached = timeframe_cache.get(symbol, {})
    c15 = cached.get("15m") or {}
    c1h = cached.get("1h") or {}
    now = now_ts()
    age15 = now - safe_float(c15.get("time"), 0.0)
    age1h = now - safe_float(c1h.get("time"), 0.0)
    closes15 = c15.get("completed_closes") or []
    rsi_live = rsi_wilder(closes15 + [live_price], 14) if closes15 else None
    e15 = safe_float(c15.get("ema20"))
    e1h20 = safe_float(c1h.get("ema20"))
    e1h50 = safe_float(c1h.get("ema50"))
    rsi_prev = safe_float(c15.get("previous_rsi"))
    volumes15 = c15.get("completed_volumes") or []
    volume_ratio = None
    if len(volumes15) >= 21:
        baseline = sum(volumes15[-21:-1]) / 20.0
        if baseline > 0:
            volume_ratio = volumes15[-1] / baseline
    history = list(symbol_history[symbol])
    # Exclude the just-appended current price so a fresh low can actually
    # register as a support break instead of making support automatically intact.
    prior_history = history[:-1] if history else []
    recent = [price for ts, price in prior_history if ts >= now - 60.0]
    support = min(recent) if recent else None
    support_intact = (live_price >= support) if valid_num(support) else None
    fresh15 = bool(c15 and age15 <= max(180.0, TIMEFRAME_15M_CACHE_SECONDS * 3))
    fresh1h = bool(c1h and age1h <= max(900.0, TIMEFRAME_1H_CACHE_SECONDS * 3))
    fifteen_ok = bool(fresh15 and valid_num(e15) and live_price > e15 and
                       valid_num(rsi_live) and valid_num(rsi_prev) and rsi_live >= 45.0 and rsi_live >= rsi_prev)
    hourly_ok = bool(fresh1h and valid_num(e1h20) and valid_num(e1h50) and
                     live_price > e1h50 and (e1h20 >= e1h50 or c1h.get("ema20_rising", False)))
    return {
        "15m_fresh": fresh15, "1h_fresh": fresh1h,
        "15m_ema20": e15, "15m_rsi_live": rsi_live,
        "15m_rsi_previous": rsi_prev, "15m_ok": fifteen_ok,
        "1h_ema20": e1h20, "1h_ema50": e1h50, "1h_ok": hourly_ok,
        "15m_age_seconds": age15 if c15 else None,
        "1h_age_seconds": age1h if c1h else None,
        "15m_volume_ratio": volume_ratio,
        "support_price_60s": support,
        "support_intact": support_intact,
    }


def update_position_momentum(symbol, metrics, health):
    """Count repeated multi-factor recovery/deterioration, not isolated red ticks."""
    if not metrics or not health:
        return
    now = now_ts()
    r20 = safe_float(metrics.get("return_20s_pct"))
    r60 = safe_float(metrics.get("return_60s_pct"))
    acceleration = safe_float(metrics.get("acceleration_pct"))
    score = safe_float(metrics.get("score"))
    imbalance = safe_float(health.get("book_imbalance"))
    spread = safe_float(health.get("spread_pct"))
    pullback = safe_float(metrics.get("pullback_from_60s_high_pct"))
    flow_ratio = safe_float(health.get("trade_flow_buy_sell_ratio"))
    flow_size = safe_float(health.get("trade_flow_total_usdt"), 0.0) or 0.0
    flow_meaningful = bool(health.get("trade_flow_available") and flow_size >= 0.10)
    if None in (r20, r60, acceleration, score):
        return

    with state_lock:
        position = positions.get(symbol)
        if not position:
            return
        entry_score = safe_float(position.get("best_score_at_entry"), score) or score

        recovery_votes = sum((
            r20 > 0.03,
            r60 >= 0.00,
            acceleration > 0.00,
            imbalance is not None and imbalance >= 1.05,
            health.get("15m_ok") is True,
            health.get("1h_ok") is True,
            health.get("support_intact") is True,
            (safe_float(health.get("15m_volume_ratio")) or 0.0) >= 1.0 and r20 > 0,
            flow_meaningful and flow_ratio is not None and flow_ratio >= 1.20,
        ))
        adverse_votes = sum((
            r20 <= MOMENTUM_WEAK_20S_PCT,
            r60 <= MOMENTUM_WEAK_60S_PCT,
            acceleration < 0.0,
            score <= entry_score - MOMENTUM_SCORE_DROP,
            imbalance is not None and imbalance < WEAK_BID_IMBALANCE,
            health.get("15m_fresh") and not health.get("15m_ok"),
            pullback is not None and pullback <= -0.35,
            spread is not None and spread > MAX_SPREAD_PCT,
            health.get("support_intact") is False,
            (safe_float(health.get("15m_volume_ratio")) or 0.0) >= 1.2 and r20 < 0,
            safe_float(metrics.get("return_1m_pct"), 0.0) <= -0.10,
            flow_meaningful and flow_ratio is not None and flow_ratio <= 0.80,
        ))
        severe = bool(
            r20 <= SEVERE_REVERSAL_20S_PCT and
            r60 <= SEVERE_REVERSAL_60S_PCT and acceleration < 0 and
            (imbalance is not None and imbalance < SEVERE_BID_IMBALANCE) and
            (flow_ratio is None or flow_ratio < 0.60)
        )
        recovery = recovery_votes >= 3 and adverse_votes <= 2
        adverse = adverse_votes >= 4 and recovery_votes <= 1

        position["last_momentum_score"] = score
        position["last_momentum_at"] = now
        position["latest_momentum"] = {
            "score": score, "return_20s_pct": r20, "return_60s_pct": r60,
            "acceleration_pct": acceleration,
            "return_1m_pct": metrics.get("return_1m_pct"),
            "return_2m_pct": metrics.get("return_2m_pct"),
            "pullback_from_60s_high_pct": pullback,
            "recovery_votes": recovery_votes, "adverse_votes": adverse_votes,
            "recovery_signal": bool(recovery), "adverse_signal": bool(adverse),
            "severe_reversal": bool(severe),
        }
        position["latest_health"] = dict(health)
        if recovery:
            position["momentum_recovery_cycles"] = position.get("momentum_recovery_cycles", 0) + 1
            position["momentum_weak_cycles"] = 0
            position["severe_reversal_cycles"] = 0
        elif adverse:
            position["momentum_weak_cycles"] = position.get("momentum_weak_cycles", 0) + 1
            position["momentum_recovery_cycles"] = 0
            position["severe_reversal_cycles"] = (
                position.get("severe_reversal_cycles", 0) + 1 if severe else 0
            )
        else:
            # Mixed evidence is inconclusive; do not force an ordinary loss exit.
            position["momentum_weak_cycles"] = 0
            position["momentum_recovery_cycles"] = 0
            position["severe_reversal_cycles"] = 0


def profit_giveback_allowance_usdt(health):
    """Small USDT giveback; widen slightly only when several growth signals agree."""
    if (not health or health.get("ticker_age_seconds") is None or
            health.get("ticker_age_seconds") > MAX_POSITION_DATA_AGE_SECONDS or
            health.get("book_imbalance") is None or health.get("spread_pct") is None):
        return PROFIT_LOCK_WEAK_GIVEBACK_USDT
    strong_votes = sum((
        health.get("momentum_20s_positive") is True,
        health.get("momentum_60s_positive") is True,
        health.get("acceleration_positive") is True,
        (safe_float(health.get("book_imbalance")) or 0.0) >= 1.05,
        health.get("15m_ok") is True,
        health.get("1h_ok") is True,
        health.get("support_intact") is True,
        (safe_float(health.get("15m_volume_ratio")) or 0.0) >= 1.0,
        health.get("trade_flow_available") is True and (safe_float(health.get("trade_flow_buy_sell_ratio")) or 0.0) >= 1.20,
    ))
    weak_votes = sum((
        health.get("momentum_20s_positive") is False,
        health.get("momentum_60s_positive") is False,
        health.get("acceleration_positive") is False,
        (safe_float(health.get("book_imbalance")) or 1.0) < WEAK_BID_IMBALANCE,
        health.get("15m_fresh") is True and health.get("15m_ok") is False,
        (safe_float(health.get("spread_pct")) or 0.0) > MAX_SPREAD_PCT,
        health.get("support_intact") is False,
        health.get("trade_flow_available") is True and (safe_float(health.get("trade_flow_buy_sell_ratio")) or 10.0) <= 0.80,
    ))
    if weak_votes >= 3:
        return PROFIT_LOCK_WEAK_GIVEBACK_USDT
    if strong_votes >= 4:
        return PROFIT_LOCK_STRONG_GIVEBACK_USDT
    return PROFIT_LOCK_BASE_GIVEBACK_USDT


def position_manager_loop():
    """Reassess each open paper position every five seconds using fresh market evidence."""
    while True:
        cycle_start = now_ts()
        try:
            with state_lock:
                snapshot = [(symbol, dict(position)) for symbol, position in positions.items()]
            if snapshot:
                try:
                    tickers = manager_exchange.fetch_tickers()
                except Exception as exc:
                    log.warning("Position ticker refresh failed: %s", exc)
                    tickers = {}

                for symbol, position in snapshot:
                    ticker = (tickers or {}).get(symbol) or {}
                    last = safe_float(ticker.get("last"))
                    ticker_ts = safe_float(ticker.get("timestamp"))
                    ticker_age = max(0.0, now_ts() - ticker_ts / 1000.0) if ticker_ts else None
                    if not valid_num(last):
                        log.warning("Position monitor %s: missing live ticker; retaining safety checks for next cycle", symbol)
                        continue

                    # Maintain a position-specific rolling price history. Avoid duplicate
                    # samples when scanner and manager receive nearly simultaneous ticks.
                    with state_lock:
                        hist = symbol_history[symbol]
                        if not hist or now_ts() - hist[-1][0] >= 2.0:
                            hist.append((now_ts(), last))

                    mark, error = mark_position(manager_exchange, position, tickers)
                    if not mark:
                        log.warning("Position monitor %s: %s", symbol, error)
                        continue

                    # Recheck the current verified taker fee when its cache expires.
                    # If a fresh fee lookup is unavailable, retain the last verified rate;
                    # never substitute a made-up fee.
                    old_exit_fee = safe_float(position.get("exit_fee_rate"), position.get("entry_fee_rate"))
                    fresh_fee, fresh_fee_source = get_fee_rate(manager_exchange, symbol)
                    if fresh_fee is not None:
                        position["exit_fee_rate"] = fresh_fee
                        position["exit_fee_source"] = fresh_fee_source
                        with state_lock:
                            if symbol in positions:
                                positions[symbol]["exit_fee_rate"] = fresh_fee
                                positions[symbol]["exit_fee_source"] = fresh_fee_source
                        if old_exit_fee is None or abs(fresh_fee - old_exit_fee) > 1e-12:
                            mark, error = mark_position(manager_exchange, position, tickers)
                            if not mark:
                                log.warning("Position re-mark %s after fee refresh failed: %s", symbol, error)
                                continue

                    quote_rate, _ = get_quote_usdt_rate(manager_exchange, position["quote"], tickers)
                    metrics = calculate_momentum(symbol, ticker, quote_rate) if valid_num(quote_rate) else None
                    trade_flow = fetch_position_trade_flow(manager_exchange, symbol, quote_rate)
                    structure = cached_position_structure(symbol, last)
                    health = {
                        **structure,
                        "book_imbalance": mark.get("book_imbalance"),
                        "spread_pct": mark.get("spread_pct"),
                        "exit_slippage_pct": mark.get("exit_slippage_pct"),
                        "ticker_age_seconds": ticker_age,
                        "quote_volume": mark.get("quote_volume"),
                        "trade_flow_available": trade_flow.get("available", False),
                        "trade_flow_buy_sell_ratio": trade_flow.get("buy_sell_ratio"),
                        "trade_flow_buy_usdt": trade_flow.get("buy_quote_usdt"),
                        "trade_flow_sell_usdt": trade_flow.get("sell_quote_usdt"),
                        "trade_flow_total_usdt": trade_flow.get("total_quote_usdt"),
                        "trade_flow_age_seconds": trade_flow.get("newest_trade_age_seconds"),
                        "trade_flow_count": trade_flow.get("trade_count", 0),
                        "momentum_20s_positive": (metrics.get("return_20s_pct", 0) > 0) if metrics else None,
                        "momentum_60s_positive": (metrics.get("return_60s_pct", 0) >= 0) if metrics else None,
                        "acceleration_positive": (metrics.get("acceleration_pct", 0) > 0) if metrics else None,
                    }
                    if metrics and ticker_age is not None and ticker_age <= MAX_POSITION_DATA_AGE_SECONDS:
                        update_position_momentum(symbol, metrics, health)
                    elif ticker_age is None:
                        log.warning("Position monitor %s: ticker timestamp unavailable; no new momentum confirmation this cycle", symbol)
                    elif ticker_age > MAX_POSITION_DATA_AGE_SECONDS:
                        log.warning("Position monitor %s: ticker stale (%.1fs); no momentum decision this cycle", symbol, ticker_age)

                    with state_lock:
                        current = positions.get(symbol)
                        if not current:
                            continue
                        current["last_net_pct"] = mark["pnl_pct"]
                        current["last_net_pnl_usdt"] = mark["pnl_usdt"]
                        current["last_liquidation_usdt"] = mark["liquidation_usdt"]
                        current["highest_net_pct"] = max(safe_float(current.get("highest_net_pct"), -999.0), mark["pnl_pct"])
                        current["lowest_net_pct"] = min(safe_float(current.get("lowest_net_pct"), 999.0), mark["pnl_pct"])
                        # Exact USDT high-water mark: every new increase is recorded,
                        # including +0.0001 USDT changes. No percentage threshold is used.
                        previous_peak_usdt = safe_float(current.get("highest_net_pnl_usdt"), -999.0)
                        if mark["pnl_usdt"] > previous_peak_usdt:
                            current["highest_net_pnl_usdt"] = mark["pnl_usdt"]
                            current["highest_profit_updated_at"] = utc_text()
                        peak_usdt = safe_float(current.get("highest_net_pnl_usdt"), mark["pnl_usdt"])
                        current["last_checked_at"] = utc_text()
                        current["last_health_check"] = health
                        current["last_fee_source"] = current.get("exit_fee_source", current.get("fee_source"))
                        age_seconds = max(0.0, now_ts() - current["opened_at"])
                        weak_cycles = current.get("momentum_weak_cycles", 0)
                        severe_cycles = current.get("severe_reversal_cycles", 0)
                        momentum_at = safe_float(current.get("last_momentum_at"), 0.0)
                        momentum_age = now_ts() - momentum_at if momentum_at else float("inf")
                        momentum_fresh = 0 <= momentum_age <= MAX_POSITION_DATA_AGE_SECONDS

                    reason = None
                    # 1) Emergency loss limit overrides all recovery/growth logic.
                    if mark["pnl_pct"] <= HARD_STOP_NET_PCT:
                        reason = f"hard net stop-loss reached ({HARD_STOP_NET_PCT:.2f}% net)"

                    # 2) Continuous profit locking. Every new high is saved; the exit
                    # allowance is tiny and adapts to independently confirmed strength.
                    elif peak_usdt >= PROFIT_LOCK_ACTIVATION_USDT:
                        giveback_usdt = min(
                            profit_giveback_allowance_usdt(health),
                            max(0.00001, peak_usdt * 0.20)
                        )
                        protected_floor = max(0.0, peak_usdt - giveback_usdt)
                        with state_lock:
                            if symbol in positions:
                                positions[symbol]["protected_profit_floor_usdt"] = protected_floor
                                positions[symbol]["profit_giveback_allowance_usdt"] = giveback_usdt
                        if mark["pnl_usdt"] <= protected_floor and protected_floor > 0:
                            reason = (
                                f"continuous net-profit protection: peak +{peak_usdt:.5f} USDT, "
                                f"protected floor +{protected_floor:.5f} USDT, "
                                f"allowed giveback {giveback_usdt:.5f} USDT"
                            )

                    # 3) Losing positions: repeated multi-factor evidence is the engine.
                    # Recovery votes reset deterioration counters; mixed evidence waits.
                    if reason is None and mark["pnl_usdt"] < 0:
                        if momentum_fresh and severe_cycles >= 2:
                            reason = "repeated severe reversal: momentum and bid support confirm downside"
                        elif momentum_fresh and weak_cycles >= MOMENTUM_CONFIRMATION_CYCLES:
                            reason = "repeated multi-factor deterioration: recovery setup invalidated"
                        elif not momentum_fresh:
                            log.warning("Position monitor %s: fresh momentum unavailable; holding decision deferred, hard stop remains active", symbol)

                    # 4) Maximum duration is a safety cap, never a minimum holding time.
                    if reason is None and age_seconds >= MAX_HOLDING_MINUTES * 60:
                        reason = f"maximum safety holding time reached ({MAX_HOLDING_MINUTES} min)"

                    if reason:
                        close_position(symbol, mark, reason)
                    else:
                        log.info(
                            "POSITION CHECK | %s | net=%+.5f USDT (%+.3f%%) | peak=%+.5f USDT | "
                            "lock-floor=%+.5f | 20s/60s=%s/%s | bid/ask=%.3f | spread=%s | "
                            "1m/2m=%s/%s | flow=%s | support=%s | weak/recovery=%s/%s | ticker_age=%s",
                            symbol, mark["pnl_usdt"], mark["pnl_pct"], peak_usdt,
                            safe_float(current.get("protected_profit_floor_usdt"), 0.0) or 0.0,
                            f"{metrics['return_20s_pct']:+.3f}%" if metrics else "n/a",
                            f"{metrics['return_60s_pct']:+.3f}%" if metrics else "n/a",
                            safe_float(mark.get("book_imbalance"), 0.0) or 0.0,
                            f"{mark['spread_pct']:.3f}%" if mark.get("spread_pct") is not None else "n/a",
                            f"{metrics['return_1m_pct']:+.3f}%" if metrics else "n/a",
                            f"{metrics['return_2m_pct']:+.3f}%" if metrics else "n/a",
                            f"{trade_flow['buy_sell_ratio']:.2f}" if trade_flow.get("available") and trade_flow.get("buy_sell_ratio") is not None else "n/a",
                            "intact" if health.get("support_intact") is True else ("broken" if health.get("support_intact") is False else "unknown"),
                            weak_cycles, current.get("momentum_recovery_cycles", 0),
                            f"{ticker_age:.1f}s" if ticker_age is not None else "unknown"
                        )

                persist_state()

        except Exception:
            log.exception("Position manager loop error")
        elapsed = now_ts() - cycle_start
        time.sleep(max(0.1, POSITION_CHECK_SECONDS - elapsed))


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
                    eligible, reason = entry_eligible(metrics)
                    if eligible:
                        candidates.append(metrics)

            candidates.sort(key=lambda item: item["score"], reverse=True)
            preliminary = candidates[:MAX_CANDIDATES_PER_CYCLE]
            ranked = []
            checked = 0
            for candidate in preliminary:
                if checked >= MAX_TIMEFRAME_CHECKS_PER_CYCLE:
                    break
                context, context_reason = fetch_timeframe_context(
                    scanner_exchange, candidate["symbol"], candidate["last"]
                )
                checked += 1
                if context and context_reason == "15m developing setup + 1h trend passed":
                    candidate.update(context)
                    candidate["timeframe_status"] = "15m PROVISIONAL / 1h CONFIRMED"
                    ranked.append(candidate)
                else:
                    log.debug("Timeframe filter rejected %s: %s", candidate["symbol"], context_reason)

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
                    f"Entry timeframe: 15m developing candle (provisional)\n"
                    f"1h trend: {candidate['1h_trend']}\n"
                    f"15m RSI: {candidate['15m_rsi_live']:.1f} (previous {candidate['15m_rsi_previous']:.1f})\n"
                    f"15m EMA20/EMA50: {candidate['15m_ema20']:.10g} / {candidate['15m_ema50']:.10g}\n"
                    f"1h EMA20/EMA50: {candidate['1h_ema20']:.10g} / {candidate['1h_ema50']:.10g}\n"
                    f"Live 20s / 60s trigger: {candidate['return_20s_pct']:+.3f}% / "
                    f"{candidate['return_60s_pct']:+.3f}%\n"
                    f"Acceleration vs prior 40s: {candidate['acceleration_pct']:+.3f}%\n"
                    f"Pullback from 60s high: {candidate['pullback_from_60s_high_pct']:+.3f}%\n"
                    f"1m/2m context (exit monitor): {candidate['return_1m_pct']:+.3f}% / "
                    f"{candidate['return_2m_pct']:+.3f}%\n"
                    f"Order-book bid/ask support: {position['book_imbalance_at_entry']:.2f}\n"
                    f"Estimated holding window: {position['estimated_holding_minutes']} min "
                    f"(display estimate; max {MAX_HOLDING_MINUTES} min)\n"
                    f"Exit policy: no minimum hold; momentum-based exits + hard stop\n"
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
        "ENTRY: 15m developing-candle setup + 1h bullish/improving trend; "
        "live pre-screen every %ss; max timeframe checks/cycle=%s; "
        "20s impulse>=%.2f%%; acceleration>=%.2f%%; 60s context>=%.2f%%; book>=%.2f",
        SCAN_INTERVAL_SECONDS, MAX_TIMEFRAME_CHECKS_PER_CYCLE,
        MIN_20S_MOMENTUM_PCT, MIN_ACCELERATION_PCT, MIN_60S_CONTEXT_PCT,
        MIN_ORDERBOOK_IMBALANCE
    )
    log.info(
        "EXIT: 5s full position checks | hard stop=%.2f%% | multi-factor loss exit after %s checks | "
        "continuous profit lock activation=%.5f USDT | giveback base/strong/weak=%.5f/%.5f/%.5f USDT | max safety hold=%sm",
        HARD_STOP_NET_PCT, MOMENTUM_CONFIRMATION_CYCLES,
        PROFIT_LOCK_ACTIVATION_USDT, PROFIT_LOCK_BASE_GIVEBACK_USDT,
        PROFIT_LOCK_STRONG_GIVEBACK_USDT, PROFIT_LOCK_WEAK_GIVEBACK_USDT,
        MAX_HOLDING_MINUTES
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
            "Position checks: every 5 seconds. Continuous net-profit locking enabled.\n"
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
            "entry_momentum_windows_seconds": [20, 60],
            "minimum_entry_timeframe": "15m",
            "minimum_holding_time_seconds": 0,
            "hard_stop_net_pct": HARD_STOP_NET_PCT,
            "profit_lock_activation_usdt": PROFIT_LOCK_ACTIVATION_USDT,
            "profit_lock_base_giveback_usdt": PROFIT_LOCK_BASE_GIVEBACK_USDT,
            "profit_lock_strong_giveback_usdt": PROFIT_LOCK_STRONG_GIVEBACK_USDT,
            "profit_lock_weak_giveback_usdt": PROFIT_LOCK_WEAK_GIVEBACK_USDT,
            "momentum_confirmation_cycles": MOMENTUM_CONFIRMATION_CYCLES,
            "loss_exit_engine": "multi-factor repeated momentum, bid/ask pressure, spread, pullback and cached 15m/1h structure",
            "maximum_holding_minutes_safety_cap": MAX_HOLDING_MINUTES,
            "trend_confirmation_timeframe": "1h",
            "entry_candle_mode": "developing_15m_provisional",
            "timeframe_checks_per_cycle": MAX_TIMEFRAME_CHECKS_PER_CYCLE,
            "minimum_20s_momentum_pct": MIN_20S_MOMENTUM_PCT,
            "minimum_acceleration_pct": MIN_ACCELERATION_PCT,
            "minimum_60s_context_pct": MIN_60S_CONTEXT_PCT,
            "maximum_20s_rise_pct": MAX_20S_RISE_PCT,
            "maximum_60s_rise_pct": MAX_60S_RISE_PCT,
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
