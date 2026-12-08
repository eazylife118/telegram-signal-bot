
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
# MATU - BITGET SPOT MOMENTUM + CANDLE-ACTION SCANNER
# PAPER MODE ONLY.
#
# NEVER places real orders, transfers, or withdraws funds.
#
# EXISTING FEATURES RETAINED:
# - All eligible active Bitget Spot markets, all quote assets
# - Continuous 5-second market scanning
# - Independent 3-second position monitoring
# - Maximum 2 simultaneous paper positions, $5 target each
# - $20 virtual account, balance, free funds, P/L and equity
# - 1m/2m momentum confirmation and order-book pressure
# - Avoids chasing sharp short-term price spikes
# - 2-minute minimum hold for normal momentum exits
# - Profit protection: first downward P/L check after activation
# - No fixed take-profit or trailing take-profit
# - Ordinary stop-loss: 1% net, armed after 60 seconds,
#   requiring 2 consecutive confirmations
# - Catastrophic stop-loss: 3% net, immediate
# - Momentum exit: 3 consecutive weak scanner cycles
# - Dynamic estimated holding window 10-20 minutes
# - Maximum holding time 30 minutes
# - Full-depth liquidation simulation
# - Fees, slippage and quote-to-USDT conversion
# - JSON state persistence
# - Telegram notifications
# - Flask endpoints retained
#
# NEW CANDLE FEATURES:
# - 1m candles fetched and completed candles only are analysed
# - 5m, 10m, 15m and 20m candles aggregated from 1m data
# - Bullish candle-action confirmation for entry selection
# - Recent reaction/support low calculated from completed candles
# - Structural stop placed below support with an ATR/price buffer
# - Reject entries if structural stop is too far from entry
# - Monitor completed red candles after entry
# - 2 strong red candles plus lower-low confirmation, or
#   3 consecutive red candles, can trigger an exit
# - Structural price stop is monitored independently
#
# No real order placement exists in this program.
# ============================================================

APP_NAME = "MATU"
PAPER_MODE = True

SCAN_INTERVAL_SECONDS = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
POSITION_CHECK_SECONDS = max(2, int(os.getenv("POSITION_CHECK_SECONDS", "3")))

PAPER_CAPITAL_USDT = float(os.getenv("PAPER_CAPITAL_USDT", "20"))
POSITION_BUDGET_USDT = float(os.getenv("POSITION_BUDGET_USDT", "5"))
MAX_OPEN_POSITIONS = max(1, int(os.getenv("MAX_OPEN_POSITIONS", "2")))

MAX_CANDIDATES_PER_CYCLE = max(5, int(os.getenv("MAX_CANDIDATES_PER_CYCLE", "40")))
ORDER_BOOK_LIMIT = max(10, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.30"))
MIN_24H_QUOTE_VOLUME_USDT = float(os.getenv("MIN_24H_QUOTE_VOLUME_USDT", "0"))
MAX_DATA_AGE_SECONDS = float(os.getenv("MAX_DATA_AGE_SECONDS", "20"))
MAX_DEPTH_SLIPPAGE_PCT = float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.50"))

# Existing momentum entry filters.
MIN_MOMENTUM_SCORE = float(os.getenv("MIN_MOMENTUM_SCORE", "62"))
MAX_1M_RISE_PCT = float(os.getenv("MAX_1M_RISE_PCT", "2.00"))
MAX_2M_RISE_PCT = float(os.getenv("MAX_2M_RISE_PCT", "3.50"))
MIN_ORDERBOOK_IMBALANCE = float(os.getenv("MIN_ORDERBOOK_IMBALANCE", "1.05"))
MIN_1M_VS_2M_RATIO = float(os.getenv("MIN_1M_VS_2M_RATIO", "0.20"))

# Candle analysis settings.
CANDLE_TIMEFRAMES_MINUTES = (1, 5, 10, 15, 20)
CANDLE_FETCH_LIMIT = max(45, int(os.getenv("CANDLE_FETCH_LIMIT", "65")))
CANDLE_CACHE_SECONDS = max(10, int(os.getenv("CANDLE_CACHE_SECONDS", "20")))
CANDLE_ENTRY_CHECK_LIMIT = max(5, int(os.getenv("CANDLE_ENTRY_CHECK_LIMIT", "20")))
CANDLE_MIN_BULLISH_TIMEFRAMES = max(
    1, min(4, int(os.getenv("CANDLE_MIN_BULLISH_TIMEFRAMES", "2")))
)

# A solid bullish candle must have a meaningful body and close
# reasonably near the top of its full high-low range.
CANDLE_MIN_BODY_RATIO = float(os.getenv("CANDLE_MIN_BODY_RATIO", "0.45"))
CANDLE_MIN_CLOSE_POSITION = float(os.getenv("CANDLE_MIN_CLOSE_POSITION", "0.65"))

# Structural stop-loss:
# support is based on recent completed 1-minute candle lows.
# Stop is placed below support by the greater of the minimum
# percentage buffer or the ATR-based buffer, capped by the maximum.
CANDLE_SUPPORT_LOOKBACK = max(3, int(os.getenv("CANDLE_SUPPORT_LOOKBACK", "5")))
CANDLE_ATR_LOOKBACK = max(5, int(os.getenv("CANDLE_ATR_LOOKBACK", "14")))
CANDLE_STOP_MIN_BUFFER_PCT = float(os.getenv("CANDLE_STOP_MIN_BUFFER_PCT", "0.10"))
CANDLE_STOP_ATR_MULTIPLIER = float(os.getenv("CANDLE_STOP_ATR_MULTIPLIER", "0.20"))
CANDLE_STOP_MAX_BUFFER_PCT = float(os.getenv("CANDLE_STOP_MAX_BUFFER_PCT", "0.35"))
CANDLE_MAX_STOP_DISTANCE_PCT = float(os.getenv("CANDLE_MAX_STOP_DISTANCE_PCT", "1.25"))

# Completed red candle exit confirmation.
CANDLE_RED_EXIT_COUNT = max(2, min(5, int(os.getenv("CANDLE_RED_EXIT_COUNT", "3"))))
CANDLE_RED_BODY_RATIO = float(os.getenv("CANDLE_RED_BODY_RATIO", "0.45"))

# NET risk settings retained.
STOP_LOSS_NET_PCT = float(os.getenv("STOP_LOSS_NET_PCT", "1.00"))
CATASTROPHIC_LOSS_NET_PCT = float(os.getenv("CATASTROPHIC_LOSS_NET_PCT", "3.00"))

STOP_LOSS_ARM_SECONDS = max(0, int(os.getenv("STOP_LOSS_ARM_SECONDS", "60")))
STOP_LOSS_CONFIRMATION_CHECKS = max(
    1, int(os.getenv("STOP_LOSS_CONFIRMATION_CHECKS", "2"))
)

PROFIT_REVERSAL_EPSILON_USDT = max(
    0.0, float(os.getenv("PROFIT_REVERSAL_EPSILON_USDT", "0.000001"))
)

MIN_NORMAL_HOLD_SECONDS = max(120, int(os.getenv("MIN_NORMAL_HOLD_SECONDS", "120")))
MOMENTUM_CONFIRMATION_CYCLES = max(
    2, int(os.getenv("MOMENTUM_CONFIRMATION_CYCLES", "3"))
)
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
BITGET_PASSPHRASE = os.getenv(
    "BITGET_PASSPHRASE", os.getenv("BITGET_PASSWORD", "")
).strip()

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv(
    "TELEGRAM_CHAT_ID", os.getenv("CHAT_ID", "")
).strip()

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
candle_cache = {}
candle_cache_lock = threading.RLock()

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

    # Optional credentials are used only for fee lookup.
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
    """Atomic local persistence. Use a Render persistent disk for deploy survival."""
    path = PAPER_STATE_FILE
    if not path:
        return

    try:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)

        with state_lock:
            payload = {
                "version": 3,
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

        saved_capital = float(
            payload.get("starting_capital_usdt", PAPER_CAPITAL_USDT)
        )

        if abs(saved_capital - PAPER_CAPITAL_USDT) > 1e-8:
            log.warning(
                "Saved paper account starting capital differs from configured "
                "capital; retaining saved P/L."
            )

        with state_lock:
            paper_realized_pnl = (
                safe_float(payload.get("realized_pnl_usdt"), 0.0) or 0.0
            )

            for item in payload.get("positions", {}).values():
                if item.get("symbol") in markets:
                    item.setdefault("profit_protection_armed", False)
                    item.setdefault("last_net_pnl_usdt", None)
                    item.setdefault("stop_loss_confirm_cycles", 0)
                    item.setdefault("momentum_weak_cycles", 0)
                    item.setdefault("severe_reversal_cycles", 0)

                    # Older saved positions have no structural candle stop.
                    item.setdefault("candle_stop_price", None)
                    item.setdefault("candle_support_price", None)
                    item.setdefault("candle_red_count", 0)
                    item.setdefault("candle_last_checked_at", 0)
                    item.setdefault("candle_stop_distance_pct", None)

                    positions[item["symbol"]] = item

            for item in payload.get("closed_trades", [])[:HISTORY_LIMIT]:
                closed_trades.append(item)

            last_entry_time.update(payload.get("last_entry_time", {}))

        log.info(
            "Restored paper state: realized P/L=%+.5f USDT | "
            "open positions=%s | closed trades=%s",
            paper_realized_pnl, len(positions), len(closed_trades)
        )

    except Exception as exc:
        log.exception("Could not restore paper state: %s", exc)


def get_fee_rate(ex, symbol):
    """Use account fee when available, otherwise published market taker fee."""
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

    fee_cache[symbol] = {
        "rate": rate,
        "source": source,
        "time": current,
    }

    return rate, source


def get_quote_usdt_rate(ex, quote, tickers):
    """Conservative direct-market mark only; no guessed cross conversions."""
    if quote == "USDT":
        return 1.0, "USDT"

    direct = f"{quote}/USDT"
    inverse = f"USDT/{quote}"

    if direct in markets:
        ticker = tickers.get(direct) or {}
        value = (
            safe_float(ticker.get("ask"))
            or safe_float(ticker.get("last"))
            or safe_float(ticker.get("bid"))
        )

        if valid_num(value):
            return value, direct

    if inverse in markets:
        ticker = tickers.get(inverse) or {}
        value = (
            safe_float(ticker.get("bid"))
            or safe_float(ticker.get("last"))
            or safe_float(ticker.get("ask"))
        )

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
    """Existing 1m/2m momentum metrics."""
    last = safe_float(ticker.get("last"))
    bid = safe_float(ticker.get("bid"))
    ask = safe_float(ticker.get("ask"))

    if not all(valid_num(v) for v in (last, bid, ask)) or ask < bid:
        return None

    hist = symbol_history[symbol]
    r1 = pct_change(last, price_at(hist, 60))
    r2 = pct_change(last, price_at(hist, 120))

    if r1 is None or r2 is None:
        return None

    spread = spread_pct(bid, ask)
    if spread is None:
        return None

    quote_volume = safe_float(ticker.get("quoteVolume"), 0.0) or 0.0
    volume_usdt = quote_volume * quote_rate

    acceleration = r1 - (r2 / 2.0)
    raw = (r1 * 10.0) + (r2 * 6.0) + (acceleration * 5.0)

    liquidity_bonus = max(
        0.0,
        min(10.0, math.log10(max(volume_usdt, 1.0)) - 4.0)
    )

    score = max(
        0.0,
        min(100.0, raw + liquidity_bonus - spread * 18.0 + 45.0)
    )

    return {
        "symbol": symbol,
        "last": last,
        "bid": bid,
        "ask": ask,
        "spread_pct": spread,
        "quote_volume_usdt": volume_usdt,
        "return_1m_pct": r1,
        "return_2m_pct": r2,
        "acceleration": acceleration,
        "score": score,
        "quote_rate": quote_rate,
    }


def entry_eligible(metrics):
    if not metrics:
        return False, "insufficient 1m/2m history"

    if metrics["spread_pct"] > MAX_SPREAD_PCT:
        return False, "spread too wide"

    if (
        MIN_24H_QUOTE_VOLUME_USDT > 0
        and metrics["quote_volume_usdt"] < MIN_24H_QUOTE_VOLUME_USDT
    ):
        return False, "24h volume below configured floor"

    r1 = metrics["return_1m_pct"]
    r2 = metrics["return_2m_pct"]

    if r1 <= 0 or r2 <= 0:
        return False, "1m and 2m momentum must both be positive"

    if r1 > MAX_1M_RISE_PCT or r2 > MAX_2M_RISE_PCT:
        return False, "short-term move already too extended"

    if r1 < r2 * MIN_1M_VS_2M_RATIO:
        return False, "1m momentum is not confirming the 2m trend"

    if metrics["score"] < MIN_MOMENTUM_SCORE:
        return False, "momentum score below threshold"

    return True, "eligible"


def estimate_holding_minutes(score, r1, r2):
    """Display-only estimate, not a promise or automatic early-exit timer."""
    strength = max(
        0.0,
        min(1.0, (score - MIN_MOMENTUM_SCORE) / 25.0)
    )

    consistency = 1.0 if min(r1, r2) > 0 else 0.0
    estimate = 10.0 + strength * 8.0 + consistency * 2.0

    return int(max(10, min(20, round(estimate))))


# ============================================================
# CANDLE ANALYSIS
# ============================================================

def aggregate_ohlcv(candles, minutes):
    """
    Aggregate 1-minute OHLCV rows into larger intervals.
    Each row: [timestamp_ms, open, high, low, close, volume].
    Only complete aggregate intervals are returned.
    """
    if not candles:
        return []

    interval_ms = minutes * 60 * 1000
    groups = {}

    for row in candles:
        if len(row) < 6:
            continue

        timestamp = safe_float(row[0])
        o = safe_float(row[1])
        h = safe_float(row[2])
        low = safe_float(row[3])
        close = safe_float(row[4])
        volume = safe_float(row[5], 0.0)

        if timestamp is None or not all(
            valid_num(x) for x in (o, h, low, close)
        ):
            continue

        bucket = int(timestamp // interval_ms) * interval_ms
        groups.setdefault(bucket, []).append(
            [timestamp, o, h, low, close, volume or 0.0]
        )

    result = []
    now_ms = int(now_ts() * 1000)

    for bucket in sorted(groups):
        rows = sorted(groups[bucket], key=lambda x: x[0])

        # Do not use a candle whose timeframe has not fully elapsed.
        if bucket + interval_ms > now_ms:
            continue

        # Require the expected number of minute bars for a complete group.
        if len(rows) < minutes:
            continue

        result.append([
            bucket,
            rows[0][1],
            max(x[2] for x in rows),
            min(x[3] for x in rows),
            rows[-1][4],
            sum(x[5] for x in rows),
        ])

    return result


def candle_is_solid_bullish(candle):
    o = candle[1]
    h = candle[2]
    low = candle[3]
    close = candle[4]

    full_range = h - low
    body = close - o

    if full_range <= 0 or body <= 0:
        return False

    body_ratio = body / full_range
    close_position = (close - low) / full_range

    return (
        body_ratio >= CANDLE_MIN_BODY_RATIO
        and close_position >= CANDLE_MIN_CLOSE_POSITION
    )


def candle_is_strong_red(candle):
    o = candle[1]
    h = candle[2]
    low = candle[3]
    close = candle[4]

    full_range = h - low
    body = o - close

    if full_range <= 0 or body <= 0:
        return False

    return (body / full_range) >= CANDLE_RED_BODY_RATIO


def calculate_atr(candles, lookback):
    if len(candles) < 2:
        return None

    ranges = []

    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = candles[index - 1][4]

        true_range = max(
            current[2] - current[3],
            abs(current[2] - previous_close),
            abs(current[3] - previous_close),
        )

        if true_range > 0:
            ranges.append(true_range)

    if not ranges:
        return None

    selected = ranges[-lookback:]
    return sum(selected) / len(selected)


def get_candle_data(ex, symbol):
    """
    Fetch and cache 1m OHLCV. Larger timeframes are aggregated locally.
    This keeps the scanner independent of 10m/20m exchange timeframe support.
    """
    current = now_ts()

    with candle_cache_lock:
        cached = candle_cache.get(symbol)

        if cached and current - cached["time"] < CANDLE_CACHE_SECONDS:
            return cached["data"], "cached"

    try:
        raw = ex.fetch_ohlcv(
            symbol,
            timeframe="1m",
            limit=CANDLE_FETCH_LIMIT
        )
    except Exception as exc:
        return None, f"OHLCV fetch error: {exc}"

    if not raw or len(raw) < 25:
        return None, "not enough 1m candle history"

    # Drop the currently forming 1m candle.
    now_ms = int(now_ts() * 1000)
    completed_1m = [
        row for row in raw
        if safe_float(row[0]) is not None
        and int(row[0]) + 60_000 <= now_ms
    ]

    if len(completed_1m) < 20:
        return None, "not enough completed 1m candles"

    data = {"1m": completed_1m}

    for minutes in (5, 10, 15, 20):
        data[f"{minutes}m"] = aggregate_ohlcv(
            completed_1m, minutes
        )

    with candle_cache_lock:
        candle_cache[symbol] = {
            "time": current,
            "data": data,
        }

    return data, "fresh"


def analyse_candles(ex, symbol):
    """
    Candle entry confirmation and structural support calculation.
    Returns None if the candle setup is not sufficiently bullish.
    """
    data, source = get_candle_data(ex, symbol)

    if not data:
        return None, source

    one = data["1m"]

    if len(one) < max(CANDLE_SUPPORT_LOOKBACK + 1, 5):
        return None, "insufficient completed 1m candles"

    last = one[-1]
    previous = one[-2]

    recent_two = one[-2:]
    solid_bullish_count = sum(
        1 for candle in recent_two
        if candle_is_solid_bullish(candle)
    )

    # Require at least one solid bullish candle in the latest two,
    # with the latest completed candle not closing below the prior close.
    if solid_bullish_count < 1:
        return None, "no solid bullish 1m candle in latest two"

    if last[4] <= previous[4]:
        return None, "latest 1m candle did not confirm upward price action"

    bullish_timeframes = 0
    timeframe_details = {}

    for label in ("5m", "10m", "15m", "20m"):
        rows = data[label]

        if len(rows) < 2:
            timeframe_details[label] = "insufficient"
            continue

        bullish = rows[-1][4] > rows[-2][4]

        if bullish:
            bullish_timeframes += 1

        timeframe_details[label] = bullish

    if bullish_timeframes < CANDLE_MIN_BULLISH_TIMEFRAMES:
        return None, (
            f"higher-timeframe candle confirmation weak "
            f"({bullish_timeframes}/4)"
        )

    support_rows = one[-CANDLE_SUPPORT_LOOKBACK:]
    support = min(row[3] for row in support_rows)

    atr = calculate_atr(one, CANDLE_ATR_LOOKBACK)

    if not valid_num(support):
        return None, "support level unavailable"

    reference_price = last[4]

    if not valid_num(reference_price):
        return None, "invalid candle reference price"

    minimum_buffer = reference_price * (
        CANDLE_STOP_MIN_BUFFER_PCT / 100.0
    )

    atr_buffer = (
        atr * CANDLE_STOP_ATR_MULTIPLIER
        if valid_num(atr) else 0.0
    )

    maximum_buffer = reference_price * (
        CANDLE_STOP_MAX_BUFFER_PCT / 100.0
    )

    buffer = min(
        maximum_buffer,
        max(minimum_buffer, atr_buffer)
    )

    stop_price = support - buffer

    if not valid_num(stop_price) or stop_price >= reference_price:
        return None, "invalid structural stop below support"

    candle_score = (
        solid_bullish_count * 10.0
        + bullish_timeframes * 5.0
        + max(0.0, min(10.0, (last[4] - last[1]) / reference_price * 1000.0))
    )

    red_count = 0
    for candle in reversed(one):
        if candle[4] < candle[1]:
            red_count += 1
        else:
            break

    return {
        "support_price": support,
        "stop_price": stop_price,
        "buffer_price": buffer,
        "atr": atr,
        "bullish_timeframes": bullish_timeframes,
        "timeframe_details": timeframe_details,
        "solid_bullish_1m_count": solid_bullish_count,
        "candle_score": candle_score,
        "latest_1m_close": last[4],
        "latest_1m_low": last[3],
        "latest_1m_open": last[1],
        "latest_1m_high": last[2],
        "latest_1m_timestamp": last[0],
        "recent_red_count": red_count,
        "candle_source": source,
    }, "ok"


def candle_exit_signal(ex, symbol):
    """
    Exit signal from completed 1m candles only:
    - 3 consecutive red candles; OR
    - 2 strong red candles where the latest close breaks the
      previous completed candle's low.
    """
    data, source = get_candle_data(ex, symbol)

    if not data:
        return None, source

    one = data["1m"]

    if len(one) < 4:
        return None, "not enough candles for exit check"

    recent = one[-CANDLE_RED_EXIT_COUNT:]
    red_count = 0

    for candle in reversed(one):
        if candle[4] < candle[1]:
            red_count += 1
        else:
            break

    if red_count >= CANDLE_RED_EXIT_COUNT:
        return {
            "exit": True,
            "reason": f"{red_count} consecutive completed red 1m candles",
            "red_count": red_count,
            "latest_close": one[-1][4],
        }, "ok"

    last = one[-1]
    previous = one[-2]

    two_strong_red = (
        candle_is_strong_red(previous)
        and candle_is_strong_red(last)
        and last[4] < previous[3]
    )

    if two_strong_red:
        return {
            "exit": True,
            "reason": "two strong red 1m candles with lower-low break",
            "red_count": max(2, red_count),
            "latest_close": last[4],
        }, "ok"

    return {
        "exit": False,
        "reason": "no confirmed bearish candle exit",
        "red_count": red_count,
        "latest_close": last[4],
    }, "ok"


# ============================================================
# ORDER BOOK AND FILL SIMULATION
# ============================================================

def book_imbalance(orderbook):
    bids = (orderbook or {}).get("bids") or []
    asks = (orderbook or {}).get("asks") or []

    bid_value = sum(
        (safe_float(p, 0.0) or 0.0) * (safe_float(a, 0.0) or 0.0)
        for p, a in bids[:10]
    )

    ask_value = sum(
        (safe_float(p, 0.0) or 0.0) * (safe_float(a, 0.0) or 0.0)
        for p, a in asks[:10]
    )

    if ask_value <= 0:
        return None

    return bid_value / ask_value


def consume_asks(orderbook, quote_budget):
    remaining = quote_budget
    base_received = 0.0
    quote_spent = 0.0

    for price, amount in ((orderbook or {}).get("asks") or []):
        price = safe_float(price)
        amount = safe_float(amount)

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

    if (
        remaining > max(1e-12, quote_budget * 1e-8)
        or base_received <= 0
    ):
        return None

    return base_received, quote_spent, quote_spent / base_received


def consume_bids(orderbook, base_amount):
    remaining = base_amount
    quote_received = 0.0
    base_sold = 0.0

    for price, amount in ((orderbook or {}).get("bids") or []):
        price = safe_float(price)
        amount = safe_float(amount)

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

    if (
        remaining > max(1e-12, base_amount * 1e-8)
        or base_sold <= 0
    ):
        return None

    return quote_received, base_sold, quote_received / base_sold


def market_minimum_cost(market, quote_rate):
    limits = market.get("limits") or {}
    cost_min = safe_float(((limits.get("cost") or {}).get("min")))

    info = market.get("info") or {}
    min_usdt = safe_float(info.get("minTradeUSDT"))

    if min_usdt is not None and min_usdt > 0 and valid_num(quote_rate):
        min_quote = min_usdt / quote_rate
        cost_min = max(cost_min or 0.0, min_quote)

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

    quote_rate, conversion_source = get_quote_usdt_rate(
        ex, market["quote"], tickers
    )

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

    ok, reason = check_order_minimum(
        market, precise_amount, quote_spent, quote_rate
    )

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

    # Structural stop is calculated from completed candle lows.
    candle_data, candle_reason = analyse_candles(ex, symbol)

    if not candle_data:
        return None, f"candle confirmation failed: {candle_reason}"

    # The stop must be below the actual simulated average entry price.
    support = candle_data["support_price"]
    buffer = candle_data["buffer_price"]
    candle_stop = support - buffer

    if not valid_num(candle_stop) or candle_stop >= avg_price:
        return None, "structural stop is not below entry price"

    stop_distance_pct = (
        (avg_price - candle_stop) / avg_price
    ) * 100.0

    if stop_distance_pct > CANDLE_MAX_STOP_DISTANCE_PCT:
        return None, (
            f"structural stop too wide ({stop_distance_pct:.3f}% > "
            f"{CANDLE_MAX_STOP_DISTANCE_PCT:.3f}%)"
        )

    opened = now_ts()

    return {
        "symbol": symbol,
        "base": market["base"],
        "quote": market["quote"],
        "qty": precise_amount,
        "entry_avg_price": avg_price,
        "entry_quote_spent": quote_spent,
        "entry_cost_usdt": entry_cost_usdt,
        "entry_fee_rate": fee_rate,
        "exit_fee_rate": fee_rate,
        "fee_source": fee_source,
        "quote_conversion_source": conversion_source,
        "opened_at": opened,
        "opened_at_utc": utc_text(opened),
        "best_score_at_entry": candidate["score"],
        "estimated_holding_minutes": estimate_holding_minutes(
            candidate["score"],
            candidate["return_1m_pct"],
            candidate["return_2m_pct"],
        ),
        "highest_net_pct": -999.0,
        "lowest_net_pct": 999.0,
        "last_net_pct": 0.0,
        "last_net_pnl_usdt": None,
        "last_liquidation_usdt": 0.0,
        "profit_protection_armed": False,
        "profit_protection_armed_at": None,
        "last_momentum_score": candidate["score"],
        "latest_momentum": {
            "score": candidate["score"],
            "return_1m_pct": candidate["return_1m_pct"],
            "return_2m_pct": candidate["return_2m_pct"],
        },
        "momentum_weak_cycles": 0,
        "severe_reversal_cycles": 0,
        "stop_loss_confirm_cycles": 0,
        "candle_stop_price": candle_stop,
        "candle_support_price": support,
        "candle_stop_buffer": buffer,
        "candle_stop_distance_pct": stop_distance_pct,
        "candle_bullish_timeframes": candle_data["bullish_timeframes"],
        "candle_solid_bullish_1m_count": (
            candle_data["solid_bullish_1m_count"]
        ),
        "candle_score": candle_data["candle_score"],
        "candle_red_count": 0,
        "candle_last_checked_at": 0,
        "candle_latest_close": candle_data["latest_1m_close"],
        "status": "OPEN_PAPER",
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

    exit_slippage_pct = (
        pct_change(avg_bid, best_bid) if valid_num(best_bid) else None
    )

    quote_rate, conversion_source = get_quote_usdt_rate(
        ex, position["quote"], tickers or {}
    )

    if not valid_num(quote_rate):
        return None, "quote conversion unavailable"

    exit_fee_rate = safe_float(
        position.get("exit_fee_rate"),
        position["entry_fee_rate"]
    )

    net_quote = gross_quote * (1.0 - exit_fee_rate)
    liquidation_usdt = net_quote * quote_rate
    pnl_usdt = liquidation_usdt - position["entry_cost_usdt"]
    pnl_pct = (pnl_usdt / position["entry_cost_usdt"]) * 100.0

    return {
        "gross_quote": gross_quote,
        "net_quote": net_quote,
        "avg_bid": avg_bid,
        "liquidation_usdt": liquidation_usdt,
        "pnl_usdt": pnl_usdt,
        "pnl_pct": pnl_pct,
        "quote_conversion_source": conversion_source,
        "best_bid": best_bid,
        "exit_slippage_pct": exit_slippage_pct,
    }, "ok"


# ============================================================
# ACCOUNTING AND POSITION CLOSING
# ============================================================

def account_snapshot(extra_unrealized=0.0):
    with state_lock:
        realized = paper_realized_pnl

        allocated = sum(
            p.get("entry_cost_usdt", 0.0)
            for p in positions.values()
        )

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
            "return_pct": (
                total_pnl / PAPER_CAPITAL_USDT * 100.0
                if PAPER_CAPITAL_USDT else 0.0
            ),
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
            "pnl_usdt": pnl,
            "pnl_pct": mark["pnl_pct"],
            "highest_unrealized_pct": position.get("highest_net_pct", 0.0),
            "lowest_unrealized_pct": position.get("lowest_net_pct", 0.0),
            "entry_score": position.get("best_score_at_entry"),
            "last_momentum": position.get("latest_momentum"),
            "entry_fee_rate": position.get("entry_fee_rate"),
            "exit_fee_rate": position.get("exit_fee_rate"),
            "profit_protection_was_armed": position.get(
                "profit_protection_armed", False
            ),
            "candle_support_price": position.get("candle_support_price"),
            "candle_stop_price": position.get("candle_stop_price"),
            "candle_stop_distance_pct": position.get(
                "candle_stop_distance_pct"
            ),
            "candle_bullish_timeframes": position.get(
                "candle_bullish_timeframes"
            ),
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
        f"MATU PAPER EXIT\n{symbol}\n"
        f"Reason: {reason}\n"
        f"Holding time: {holding_seconds/60.0:.2f} min\n"
        f"Net P/L: {pnl:+.5f} USDT ({mark['pnl_pct']:+.3f}%)\n"
        f"Best/Worst open P/L: "
        f"{record['highest_unrealized_pct']:+.3f}% / "
        f"{record['lowest_unrealized_pct']:+.3f}%\n"
        f"Exit average: {mark['avg_bid']:.10g}\n"
        f"Exit book slippage: "
        f"{safe_float(mark.get('exit_slippage_pct'), 0.0) or 0.0:+.3f}%\n"
        f"Liquidation value: {mark['liquidation_usdt']:.5f} USDT\n"
        f"Structural support: "
        f"{safe_float(position.get('candle_support_price'), 0.0) or 0.0:.10g}\n"
        f"Structural stop: "
        f"{safe_float(position.get('candle_stop_price'), 0.0) or 0.0:.10g}\n"
        f"Realized account P/L: "
        f"{snapshot['realized_pnl_usdt']:+.5f} USDT\n"
        f"Paper balance: {snapshot['current_balance_usdt']:.5f} USDT\n"
        f"Account equity: {snapshot['total_equity_usdt']:.5f} USDT "
        f"({snapshot['return_pct']:+.3f}%)\n"
        f"Paper mode only - no real order placed."
    )

    log.info(message.replace("\n", " | "))
    telegram(message, key=f"exit-{symbol}-{int(closed_at)}")


# ============================================================
# OPEN-POSITION MOMENTUM AND CANDLE UPDATES
# ============================================================

def update_position_momentum(symbol, metrics):
    """Existing open-position momentum and weak-cycle tracking."""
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
        }

        weak = (
            metrics["score"]
            <= position["best_score_at_entry"] - MOMENTUM_SCORE_DROP
            and metrics["return_1m_pct"] <= MOMENTUM_WEAK_1M_PCT
            and metrics["return_2m_pct"] <= MOMENTUM_WEAK_2M_PCT
        )

        position["momentum_weak_cycles"] = (
            position.get("momentum_weak_cycles", 0) + 1
            if weak else 0
        )

        severe = (
            metrics["return_1m_pct"] <= SEVERE_REVERSAL_1M_PCT
            and metrics["return_2m_pct"] <= SEVERE_REVERSAL_2M_PCT
        )

        position["severe_reversal_cycles"] = (
            position.get("severe_reversal_cycles", 0) + 1
            if severe else 0
        )


def position_manager_loop():
    while True:
        try:
            with state_lock:
                snapshot = [
                    (symbol, dict(position))
                    for symbol, position in positions.items()
                ]

            if snapshot:
                try:
                    tickers = manager_exchange.fetch_tickers()
                except Exception as exc:
                    log.warning("Position ticker refresh failed: %s", exc)
                    tickers = {}

                total_unrealized = 0.0

                for symbol, position in snapshot:
                    mark, error = mark_position(
                        manager_exchange, position, tickers
                    )

                    if not mark:
                        log.warning("Position monitor %s: %s", symbol, error)
                        continue

                    age_seconds = now_ts() - position["opened_at"]

                    # Candle exit checks are cached and run at most once
                    # per configured candle cache interval.
                    candle_signal = None
                    last_candle_check = safe_float(
                        position.get("candle_last_checked_at"), 0.0
                    ) or 0.0

                    if now_ts() - last_candle_check >= CANDLE_CACHE_SECONDS:
                        candle_signal, candle_error = candle_exit_signal(
                            manager_exchange, symbol
                        )

                        if candle_signal:
                            with state_lock:
                                current = positions.get(symbol)
                                if current:
                                    current["candle_last_checked_at"] = now_ts()
                                    current["candle_red_count"] = (
                                        candle_signal.get("red_count", 0)
                                    )
                                    current["candle_latest_close"] = (
                                        candle_signal.get("latest_close")
                                    )
                        elif candle_error != "cached":
                            log.debug(
                                "Candle exit check %s: %s",
                                symbol, candle_error
                            )

                    with state_lock:
                        current = positions.get(symbol)

                        if not current:
                            continue

                        previous_net_pnl = safe_float(
                            current.get("last_net_pnl_usdt")
                        )

                        protection_was_armed = bool(
                            current.get("profit_protection_armed", False)
                        )

                        profit_reversal = (
                            protection_was_armed
                            and previous_net_pnl is not None
                            and mark["pnl_usdt"]
                            < previous_net_pnl - PROFIT_REVERSAL_EPSILON_USDT
                        )

                        if (
                            not protection_was_armed
                            and mark["pnl_usdt"] > 0.0
                        ):
                            current["profit_protection_armed"] = True
                            current["profit_protection_armed_at"] = utc_text()

                            log.info(
                                "PROFIT PROTECTION ARMED | %s | "
                                "net P/L=+%.6f USDT (+%.4f%%)",
                                symbol,
                                mark["pnl_usdt"],
                                mark["pnl_pct"],
                            )

                        current["last_net_pct"] = mark["pnl_pct"]
                        current["last_net_pnl_usdt"] = mark["pnl_usdt"]
                        current["last_liquidation_usdt"] = mark["liquidation_usdt"]

                        current["highest_net_pct"] = max(
                            current.get("highest_net_pct", -999.0),
                            mark["pnl_pct"],
                        )

                        current["lowest_net_pct"] = min(
                            current.get("lowest_net_pct", 999.0),
                            mark["pnl_pct"],
                        )

                        current["last_checked_at"] = utc_text()

                        age_minutes = age_seconds / 60.0
                        highest = current["highest_net_pct"]
                        weak_cycles = current.get("momentum_weak_cycles", 0)
                        severe_cycles = current.get("severe_reversal_cycles", 0)

                        if (
                            age_seconds >= STOP_LOSS_ARM_SECONDS
                            and mark["pnl_pct"] <= -STOP_LOSS_NET_PCT
                        ):
                            current["stop_loss_confirm_cycles"] = (
                                current.get("stop_loss_confirm_cycles", 0) + 1
                            )
                        else:
                            current["stop_loss_confirm_cycles"] = 0

                        stop_loss_cycles = current.get(
                            "stop_loss_confirm_cycles", 0
                        )

                        structural_stop = safe_float(
                            current.get("candle_stop_price")
                        )

                    total_unrealized += mark["pnl_usdt"]

                    reason = None

                    # Priority 1: immediate catastrophic net loss.
                    if mark["pnl_pct"] <= -CATASTROPHIC_LOSS_NET_PCT:
                        reason = "catastrophic net loss protection"

                    # Priority 2: structural stop below recent support.
                    elif (
                        valid_num(structural_stop)
                        and valid_num(mark.get("best_bid"))
                        and mark["best_bid"] <= structural_stop
                    ):
                        reason = "candle structural support stop broken"

                    # Priority 3: confirmed completed red-candle deterioration.
                    elif candle_signal and candle_signal.get("exit"):
                        reason = (
                            "confirmed bearish candle action: "
                            + candle_signal.get("reason", "red candle breakdown")
                        )

                    # Priority 4: first net-profit reversal after arming.
                    elif profit_reversal:
                        reason = "first net-profit reversal protection"

                    # Priority 5: original ordinary net stop-loss.
                    elif (
                        age_seconds >= STOP_LOSS_ARM_SECONDS
                        and stop_loss_cycles >= STOP_LOSS_CONFIRMATION_CHECKS
                    ):
                        reason = "confirmed net stop-loss reached"

                    # Priority 6: original severe adverse momentum reversal.
                    elif (
                        age_seconds >= STOP_LOSS_ARM_SECONDS
                        and severe_cycles >= 2
                        and mark["pnl_pct"] <= -1.50
                    ):
                        reason = "confirmed severe momentum reversal"

                    # Priority 7: original normal momentum deterioration.
                    elif (
                        age_seconds >= MIN_NORMAL_HOLD_SECONDS
                        and weak_cycles >= MOMENTUM_CONFIRMATION_CYCLES
                    ):
                        reason = "confirmed momentum deterioration"

                    # Priority 8: original maximum holding-time safety cap.
                    elif age_minutes >= MAX_HOLDING_MINUTES:
                        reason = "maximum holding time reached"

                    if reason:
                        close_position(symbol, mark, reason)

                with state_lock:
                    still_open = bool(positions)

                if still_open:
                    log.debug(
                        "Paper account snapshot: %s",
                        account_snapshot(total_unrealized),
                    )

                persist_state()

        except Exception:
            log.exception("Position manager loop error")

        time.sleep(POSITION_CHECK_SECONDS)


# ============================================================
# CONTINUOUS SCANNER
# ============================================================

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
                    data_age = max(
                        0.0,
                        now_ts() - timestamp / 1000.0
                    )

                    if data_age > MAX_DATA_AGE_SECONDS:
                        continue

                with state_lock:
                    symbol_history[symbol].append((now_ts(), last))

                quote_rate, _ = get_quote_usdt_rate(
                    scanner_exchange, market["quote"], tickers
                )

                if not valid_num(quote_rate):
                    continue

                metrics = calculate_momentum(
                    symbol, ticker, quote_rate
                )

                if metrics:
                    valid_history += 1
                    update_position_momentum(symbol, metrics)

                    eligible, reason = entry_eligible(metrics)

                    if eligible:
                        candidates.append(metrics)

            # First rank by the existing momentum score.
            candidates.sort(
                key=lambda item: item["score"],
                reverse=True
            )

            preliminary = candidates[:MAX_CANDIDATES_PER_CYCLE]

            # Candle analysis is applied to the strongest preliminary
            # candidates only, keeping API load controlled.
            candle_qualified = []

            for candidate in preliminary[:CANDLE_ENTRY_CHECK_LIMIT]:
                candle_data, candle_reason = analyse_candles(
                    scanner_exchange, candidate["symbol"]
                )

                if not candle_data:
                    log.debug(
                        "Candle candidate rejected %s: %s",
                        candidate["symbol"],
                        candle_reason,
                    )
                    continue

                candidate = dict(candidate)
                candidate["candle_score"] = candle_data["candle_score"]
                candidate["candle_bullish_timeframes"] = (
                    candle_data["bullish_timeframes"]
                )
                candidate["candle_support_price"] = (
                    candle_data["support_price"]
                )
                candidate["candle_stop_price"] = (
                    candle_data["stop_price"]
                )
                candidate["candle_solid_bullish_1m_count"] = (
                    candle_data["solid_bullish_1m_count"]
                )

                # Combined ranking: momentum remains the main factor.
                # Candle score adds confirmation rather than replacing it.
                candidate["combined_score"] = (
                    candidate["score"]
                    + min(10.0, candle_data["candle_score"] * 0.10)
                )

                candle_qualified.append(candidate)

            candle_qualified.sort(
                key=lambda item: item["combined_score"],
                reverse=True
            )

            ranked = candle_qualified[:MAX_CANDIDATES_PER_CYCLE]

            with state_lock:
                latest_ranked = ranked[:20]
                last_scan_time = utc_text()
                last_scan_error = None
                scan_count += 1

            # Scanning continues independently of open positions.
            for candidate in ranked:
                with state_lock:
                    if candidate["symbol"] in positions:
                        continue

                    if len(positions) >= MAX_OPEN_POSITIONS:
                        break

                    if (
                        now_ts()
                        - last_entry_time.get(candidate["symbol"], 0)
                        < ENTRY_COOLDOWN_SECONDS
                    ):
                        continue

                    balance = PAPER_CAPITAL_USDT + paper_realized_pnl

                    allocated = sum(
                        p.get("entry_cost_usdt", 0.0)
                        for p in positions.values()
                    )

                    available = max(0.0, balance - allocated)

                    if available < POSITION_BUDGET_USDT:
                        break

                position, reason = simulate_entry(
                    scanner_exchange, candidate, tickers
                )

                if not position:
                    log.debug(
                        "Candidate rejected %s: %s",
                        candidate["symbol"],
                        reason,
                    )
                    continue

                with state_lock:
                    if (
                        candidate["symbol"] in positions
                        or len(positions) >= MAX_OPEN_POSITIONS
                    ):
                        continue

                    balance = PAPER_CAPITAL_USDT + paper_realized_pnl

                    allocated = sum(
                        p.get("entry_cost_usdt", 0.0)
                        for p in positions.values()
                    )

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
                    f"Combined momentum/candle score: "
                    f"{candidate.get('combined_score', candidate['score']):.1f}\n"
                    f"1m/2m: {candidate['return_1m_pct']:+.3f}% / "
                    f"{candidate['return_2m_pct']:+.3f}%\n"
                    f"Order-book bid/ask support: "
                    f"{position['book_imbalance_at_entry']:.2f}\n"
                    f"Candle confirmation: "
                    f"{position['candle_bullish_timeframes']}/4 "
                    f"higher timeframes bullish\n"
                    f"Solid bullish 1m candles: "
                    f"{position['candle_solid_bullish_1m_count']}/2\n"
                    f"Reaction/support level: "
                    f"{position['candle_support_price']:.10g}\n"
                    f"Structural stop below support: "
                    f"{position['candle_stop_price']:.10g}\n"
                    f"Structural stop distance: "
                    f"{position['candle_stop_distance_pct']:.3f}%\n"
                    f"Red candle exit: 3 consecutive red candles, "
                    f"or 2 strong red candles with lower-low break\n"
                    f"Estimated holding window: "
                    f"{position['estimated_holding_minutes']} min "
                    f"(display estimate; max {MAX_HOLDING_MINUTES} min)\n"
                    f"Normal-exit minimum hold: "
                    f"{MIN_NORMAL_HOLD_SECONDS/60:.1f} min "
                    f"(profit reversal can exit earlier)\n"
                    f"Profit protection: arms after positive net liquidation P/L; "
                    f"exits on first downward check\n"
                    f"Ordinary net stop-loss: {STOP_LOSS_NET_PCT:.2f}% "
                    f"(armed after {STOP_LOSS_ARM_SECONDS}s; "
                    f"{STOP_LOSS_CONFIRMATION_CHECKS} confirmations)\n"
                    f"Catastrophic net stop: {CATASTROPHIC_LOSS_NET_PCT:.2f}% "
                    f"(immediate)\n"
                    f"Entry fee: {position['entry_fee_rate']*100:.4f}% "
                    f"({position['fee_source']})\n"
                    f"Paper balance: {account['current_balance_usdt']:.5f} USDT\n"
                    f"Available: {account['available_usdt']:.5f} USDT\n"
                    f"Realized P/L: {account['realized_pnl_usdt']:+.5f} USDT\n"
                    f"Paper mode only - no real order placed."
                )

                log.info(message.replace("\n", " | "))
                telegram(
                    message,
                    key=f"entry-{candidate['symbol']}"
                )

            duration = now_ts() - cycle_start

            with state_lock:
                open_count = len(positions)

                allocated = sum(
                    p.get("entry_cost_usdt", 0.0)
                    for p in positions.values()
                )

                balance = PAPER_CAPITAL_USDT + paper_realized_pnl

            log.info(
                "Scan #%s | markets=%s | metrics_ready=%s | "
                "momentum_qualified=%s | candle_qualified=%s | "
                "open_positions=%s | allocated=%.4f | balance=%.4f | "
                "duration=%.2fs",
                scan_count,
                len(markets),
                valid_history,
                len(candidates),
                len(ranked),
                open_count,
                allocated,
                balance,
                duration,
            )

        except Exception as exc:
            last_scan_error = str(exc)
            log.exception("Scanner loop error")

        elapsed = now_ts() - cycle_start
        time.sleep(max(0.1, SCAN_INTERVAL_SECONDS - elapsed))


# ============================================================
# STARTUP AND WEB ENDPOINTS
# ============================================================

def initialize():
    global markets, scanner_exchange, manager_exchange

    scanner_exchange = make_exchange()
    manager_exchange = make_exchange()

    markets = load_spot_markets(scanner_exchange)
    manager_exchange.load_markets()

    restore_state()

    log.info(
        "MATU initialized: %s active eligible Bitget Spot pairs",
        len(markets)
    )

    log.info(
        "PAPER MODE | scan=%ss | position checks=%ss | max positions=%s | "
        "target=$%.2f each | starting capital=$%.2f | all quote assets",
        SCAN_INTERVAL_SECONDS,
        POSITION_CHECK_SECONDS,
        MAX_OPEN_POSITIONS,
        POSITION_BUDGET_USDT,
        PAPER_CAPITAL_USDT,
    )

    log.info(
        "ENTRY: score>=%.1f | 1m/2m positive | order-book ratio>=%.2f | "
        "max 1m rise=%.2f%% | max 2m rise=%.2f%%",
        MIN_MOMENTUM_SCORE,
        MIN_ORDERBOOK_IMBALANCE,
        MAX_1M_RISE_PCT,
        MAX_2M_RISE_PCT,
    )

    log.info(
        "CANDLES: 1m completed candles | aggregated 5m/10m/15m/20m | "
        "minimum bullish higher timeframes=%s/4 | "
        "support lookback=%s | maximum structural stop distance=%.2f%%",
        CANDLE_MIN_BULLISH_TIMEFRAMES,
        CANDLE_SUPPORT_LOOKBACK,
        CANDLE_MAX_STOP_DISTANCE_PCT,
    )

    log.info(
        "CANDLE STOP: below reaction/support low | min buffer=%.3f%% | "
        "ATR multiplier=%.2f | max buffer=%.3f%%",
        CANDLE_STOP_MIN_BUFFER_PCT,
        CANDLE_STOP_ATR_MULTIPLIER,
        CANDLE_STOP_MAX_BUFFER_PCT,
    )

    log.info(
        "CANDLE EXIT: %s consecutive red candles OR 2 strong red candles "
        "with lower-low break",
        CANDLE_RED_EXIT_COUNT,
    )

    log.info(
        "EXIT: no fixed take-profit | no trailing take-profit | "
        "profit protection=first downward net P/L check after activation | "
        "ordinary SL=-%.2f%% net, armed=%ss, confirmations=%s | "
        "catastrophic SL=-%.2f%% net immediate | "
        "normal momentum minimum hold=%ss | momentum confirmations=%s | "
        "hard max=%sm",
        STOP_LOSS_NET_PCT,
        STOP_LOSS_ARM_SECONDS,
        STOP_LOSS_CONFIRMATION_CHECKS,
        CATASTROPHIC_LOSS_NET_PCT,
        MIN_NORMAL_HOLD_SECONDS,
        MOMENTUM_CONFIRMATION_CYCLES,
        MAX_HOLDING_MINUTES,
    )

    log.info(
        "Profit reversal tolerance: %.8f USDT",
        PROFIT_REVERSAL_EPSILON_USDT,
    )

    log.info(
        "PAPER ONLY: no order placement, transfer or withdrawal methods called."
    )


def start_workers():
    global workers_started

    with worker_lock:
        if workers_started:
            return

        initialize()

        threading.Thread(
            target=scanner_loop,
            name="MATU-scanner",
            daemon=True,
        ).start()

        threading.Thread(
            target=position_manager_loop,
            name="MATU-position-manager",
            daemon=True,
        ).start()

        workers_started = True

        telegram(
            f"MATU started in PAPER MODE.\n"
            f"Markets loaded: {len(markets)}\n"
            f"Starting virtual balance: ${PAPER_CAPITAL_USDT:.2f}\n"
            f"Scan interval: {SCAN_INTERVAL_SECONDS}s\n"
            f"Position check interval: {POSITION_CHECK_SECONDS}s\n"
            f"Maximum positions: {MAX_OPEN_POSITIONS}\n"
            f"Target allocation: ${POSITION_BUDGET_USDT:.2f} each\n"
            f"Candle confirmation: 1m/5m/10m/15m/20m\n"
            f"Structural stop below recent support\n"
            f"Red candle exit protection enabled\n"
            f"Profit protection: first downward net P/L check after activation\n"
            f"Ordinary net stop-loss: {STOP_LOSS_NET_PCT:.2f}%\n"
            f"Catastrophic net stop-loss: {CATASTROPHIC_LOSS_NET_PCT:.2f}%\n"
            f"No fixed take-profit.\n"
            f"No real orders will be placed.",
            key="startup",
        )


@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME,
        "status": "running" if workers_started else "starting",
        "mode": "PAPER_ONLY",
        "message": (
            "All eligible active Bitget Spot markets are scanned continuously."
        ),
    })


@app.route("/ping")
def ping():
    return jsonify({
        "ok": True,
        "app": APP_NAME,
        "time": utc_text(),
    })


@app.route("/account")
def account_route():
    with state_lock:
        open_positions = list(positions.items())

    unrealized = 0.0

    for symbol, position in open_positions:
        unrealized += (
            safe_float(position.get("last_net_pnl_usdt"), 0.0) or 0.0
        )

    snapshot = account_snapshot(unrealized)
    snapshot["mode"] = "PAPER_ONLY"
    snapshot["state_file"] = PAPER_STATE_FILE

    return jsonify(snapshot)


@app.route("/status")
def status():
    with state_lock:
        open_list = list(positions.values())

        unrealized = sum(
            safe_float(p.get("last_net_pnl_usdt"), 0.0) or 0.0
            for p in open_list
        )

        account = account_snapshot(unrealized)

        return jsonify({
            "app": APP_NAME,
            "mode": "PAPER_ONLY",
            "workers_started": workers_started,
            "markets_loaded": len(markets),
            "scan_count": scan_count,
            "last_scan_time": last_scan_time,
            "last_scan_error": last_scan_error,
            "scan_interval_seconds": SCAN_INTERVAL_SECONDS,
            "position_check_seconds": POSITION_CHECK_SECONDS,
            "max_open_positions": MAX_OPEN_POSITIONS,
            "position_budget_usdt": POSITION_BUDGET_USDT,
            "account": account,
            "open_positions": open_list,
            "qualified_candidates": len(latest_ranked),
            "candle_settings": {
                "timeframes": list(CANDLE_TIMEFRAMES_MINUTES),
                "minimum_bullish_higher_timeframes": (
                    CANDLE_MIN_BULLISH_TIMEFRAMES
                ),
                "support_lookback": CANDLE_SUPPORT_LOOKBACK,
                "maximum_structural_stop_distance_pct": (
                    CANDLE_MAX_STOP_DISTANCE_PCT
                ),
                "red_candle_exit_count": CANDLE_RED_EXIT_COUNT,
                "red_candle_exit_rule": (
                    "3 consecutive red candles OR 2 strong red candles "
                    "with lower-low break"
                ),
            },
            "exit_settings": {
                "fixed_take_profit_enabled": False,
                "trailing_take_profit_enabled": False,
                "profit_protection": (
                    "first downward net P/L check after positive net P/L"
                ),
                "profit_reversal_epsilon_usdt": (
                    PROFIT_REVERSAL_EPSILON_USDT
                ),
                "ordinary_stop_loss_net_pct": STOP_LOSS_NET_PCT,
                "ordinary_stop_loss_arm_seconds": STOP_LOSS_ARM_SECONDS,
                "ordinary_stop_loss_confirmations": (
                    STOP_LOSS_CONFIRMATION_CHECKS
                ),
                "catastrophic_stop_loss_net_pct": (
                    CATASTROPHIC_LOSS_NET_PCT
                ),
                "catastrophic_stop_loss_immediate": True,
                "structural_candle_stop_enabled": True,
                "structural_stop_max_distance_pct": (
                    CANDLE_MAX_STOP_DISTANCE_PCT
                ),
                "normal_exit_minimum_hold_seconds": (
                    MIN_NORMAL_HOLD_SECONDS
                ),
                "maximum_holding_minutes": MAX_HOLDING_MINUTES,
            },
        })


@app.route("/positions")
def positions_route():
    with state_lock:
        return jsonify({
            "mode": "PAPER_ONLY",
            "positions": list(positions.values()),
        })


@app.route("/markets")
def markets_route():
    return jsonify({
        "count": len(markets),
        "symbols": list(markets.keys()),
    })


@app.route("/rankings")
def rankings_route():
    with state_lock:
        return jsonify({
            "ranked_candidates": latest_ranked,
        })


@app.route("/history")
def history_route():
    with state_lock:
        return jsonify({
            "closed_trades": list(closed_trades),
        })


try:
    start_workers()
except Exception:
    log.exception("MATU startup failed; web endpoints remain available")
    last_scan_error = "Startup failed. Check Render logs."


if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))
    app.run(
        host="0.0.0.0",
        port=port,
        threaded=True,
    )
