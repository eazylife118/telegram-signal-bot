import os
import time
import math
import logging
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone

import ccxt
import requests
from flask import Flask, jsonify

# ============================================================
# MATU - BITGET SPOT MOMENTUM SCANNER
# PAPER MODE ONLY: NEVER places orders or transfers funds.
#
# - Scans all active eligible Bitget Spot pairs (all quote assets)
# - Ranks momentum candidates; opens up to 2 paper positions
# - Target allocation: $5 USDT-equivalent per position
# - Keeps scanning while positions are open
# - A separate worker manages open positions continuously
# - Simulates order-book fills, fees, spread and slippage
# - Requires a known Bitget taker fee; never invents a fee
# ============================================================

APP_NAME = "MATU"
PAPER_MODE = True

SCAN_INTERVAL_SECONDS = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
POSITION_CHECK_SECONDS = max(2, int(os.getenv("POSITION_CHECK_SECONDS", "3")))
PAPER_CAPITAL_USDT = float(os.getenv("PAPER_CAPITAL_USDT", "20"))
POSITION_BUDGET_USDT = float(os.getenv("POSITION_BUDGET_USDT", "5"))
MAX_OPEN_POSITIONS = max(1, int(os.getenv("MAX_OPEN_POSITIONS", "2")))
MAX_CANDIDATES_PER_CYCLE = max(5, int(os.getenv("MAX_CANDIDATES_PER_CYCLE", "40")))
ORDER_BOOK_LIMIT = max(5, int(os.getenv("ORDER_BOOK_LIMIT", "20")))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "0.35"))
MIN_24H_QUOTE_VOLUME_USDT = float(os.getenv("MIN_24H_QUOTE_VOLUME_USDT", "0"))
MIN_MOMENTUM_SCORE = float(os.getenv("MIN_MOMENTUM_SCORE", "55"))
MAX_5M_RISE_PCT = float(os.getenv("MAX_5M_RISE_PCT", "4.0"))
MAX_DATA_AGE_SECONDS = float(os.getenv("MAX_DATA_AGE_SECONDS", "20"))
MAX_DEPTH_SLIPPAGE_PCT = float(os.getenv("MAX_DEPTH_SLIPPAGE_PCT", "0.60"))
TAKE_PROFIT_NET_PCT = float(os.getenv("TAKE_PROFIT_NET_PCT", "0.80"))
STOP_LOSS_NET_PCT = float(os.getenv("STOP_LOSS_NET_PCT", "1.00"))
TRAIL_ACTIVATION_NET_PCT = float(os.getenv("TRAIL_ACTIVATION_NET_PCT", "0.55"))
TRAIL_GIVEBACK_PCT = float(os.getenv("TRAIL_GIVEBACK_PCT", "0.40"))
ENTRY_COOLDOWN_SECONDS = int(os.getenv("ENTRY_COOLDOWN_SECONDS", "180"))
FEE_CACHE_SECONDS = int(os.getenv("FEE_CACHE_SECONDS", "3600"))
TELEGRAM_COOLDOWN_SECONDS = int(os.getenv("TELEGRAM_COOLDOWN_SECONDS", "30"))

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
closed_trades = deque(maxlen=300)
latest_ranked = []
last_scan_time = None
last_scan_error = None
scan_count = 0
telegram_last_sent = {}
paper_realized_pnl = 0.0
paper_capital_used = 0.0
workers_started = False
scanner_exchange = None
manager_exchange = None


def now_ts():
    return time.time()


def utc_text(ts=None):
    return datetime.fromtimestamp(ts or now_ts(), timezone.utc).isoformat()


def make_exchange():
    config = {
        "enableRateLimit": True,
        "timeout": 15000,
        "options": {"defaultType": "spot"},
    }
    if BITGET_API_KEY and BITGET_SECRET and BITGET_PASSPHRASE:
        config.update({
            "apiKey": BITGET_API_KEY,
            "secret": BITGET_SECRET,
            "password": BITGET_PASSPHRASE,
        })
    ex = ccxt.bitget(config)
    return ex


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


def safe_float(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def valid_num(value):
    return value is not None and math.isfinite(value) and value > 0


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
        if not market.get("base") or not market.get("quote"):
            continue
        if market.get("id") is None:
            continue
        selected[symbol] = market
    if not selected:
        raise RuntimeError("Bitget returned no eligible active Spot markets")
    return selected


def get_fee_rate(ex, symbol):
    """Return a verified account fee or published market taker fee; otherwise None."""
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
        market = markets.get(symbol, {})
        rate = safe_float(market.get("taker"))
        if rate is not None and 0 <= rate < 0.05:
            source = "Bitget published market taker fee"

    if rate is None:
        return None, "unverified - entry blocked"

    fee_cache[symbol] = {"rate": rate, "source": source, "time": current}
    return rate, source


def get_quote_usdt_rate(ex, quote, tickers):
    """USDT value of one quote asset. Direct spot market only; no guessed conversions."""
    if quote == "USDT":
        return 1.0, "USDT"
    direct = f"{quote}/USDT"
    inverse = f"USDT/{quote}"

    if direct in markets:
        t = tickers.get(direct) or {}
        bid = safe_float(t.get("bid"))
        ask = safe_float(t.get("ask"))
        last = safe_float(t.get("last"))
        # Conservative buy conversion: use ask to value the quote asset.
        value = ask or last or bid
        if valid_num(value):
            return value, direct

    if inverse in markets:
        t = tickers.get(inverse) or {}
        bid = safe_float(t.get("bid"))
        ask = safe_float(t.get("ask"))
        last = safe_float(t.get("last"))
        # One USDT buys quote at bid quote/USDT; invert for USDT value of quote.
        value = bid or last or ask
        if valid_num(value):
            return 1.0 / value, inverse

    return None, "no direct USDT valuation market"


def price_at(history, seconds):
    if not history:
        return None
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
    mid = (bid + ask) / 2.0
    return ((ask - bid) / mid) * 100.0 if mid else None


def score_candidate(symbol, ticker, quote_rate):
    last = safe_float(ticker.get("last"))
    bid = safe_float(ticker.get("bid"))
    ask = safe_float(ticker.get("ask"))
    if not all(valid_num(v) for v in (last, bid, ask)) or ask < bid:
        return None

    spread = spread_pct(bid, ask)
    if spread is None or spread > MAX_SPREAD_PCT:
        return None

    quote_volume = safe_float(ticker.get("quoteVolume"), 0.0) or 0.0
    volume_usdt = quote_volume * quote_rate
    if MIN_24H_QUOTE_VOLUME_USDT > 0 and volume_usdt < MIN_24H_QUOTE_VOLUME_USDT:
        return None

    hist = symbol_history[symbol]
    r1 = pct_change(last, price_at(hist, 60))
    r3 = pct_change(last, price_at(hist, 180))
    r5 = pct_change(last, price_at(hist, 300))
    if r1 is None or r3 is None or r5 is None:
        return None
    if r5 <= 0 or r5 > MAX_5M_RISE_PCT:
        return None

    acceleration = r1 - (r3 / 3.0)
    # Reward consistent positive momentum and acceleration, penalize chasing/spread.
    raw = (r1 * 8.0) + (r3 * 3.0) + (r5 * 1.5) + (acceleration * 5.0)
    liquidity_bonus = min(10.0, math.log10(max(volume_usdt, 1.0)) - 4.0)
    spread_penalty = spread * 18.0
    score = raw + liquidity_bonus - spread_penalty
    score = max(0.0, min(100.0, score + 45.0))

    return {
        "symbol": symbol,
        "last": last,
        "bid": bid,
        "ask": ask,
        "spread_pct": spread,
        "quote_volume_usdt": volume_usdt,
        "return_1m_pct": r1,
        "return_3m_pct": r3,
        "return_5m_pct": r5,
        "acceleration": acceleration,
        "score": score,
        "quote_rate": quote_rate,
    }


def estimate_holding_minutes(score, r1, r3, r5):
    """Heuristic estimate only; refreshed as new data arrives."""
    strength = max(0.0, min(1.0, (score - MIN_MOMENTUM_SCORE) / 35.0))
    consistency = 1.0 if r1 > 0 and r3 > 0 and r5 > 0 else 0.0
    estimate = 5.0 + (strength * 20.0) + (consistency * 5.0)
    return int(max(5, min(30, estimate)))


def consume_asks(orderbook, quote_budget):
    remaining = quote_budget
    base_received = 0.0
    quote_spent = 0.0
    levels = (orderbook or {}).get("asks") or []
    if not levels:
        return None
    for price, amount in levels:
        price = safe_float(price)
        amount = safe_float(amount)
        if not valid_num(price) or not valid_num(amount):
            continue
        available_quote = price * amount
        spend = min(remaining, available_quote)
        if spend <= 0:
            continue
        base_received += spend / price
        quote_spent += spend
        remaining -= spend
        if remaining <= max(1e-12, quote_budget * 1e-9):
            break
    if remaining > max(1e-8, quote_budget * 0.002):
        return None
    if base_received <= 0:
        return None
    avg = quote_spent / base_received
    return base_received, quote_spent, avg


def consume_bids(orderbook, base_amount):
    remaining = base_amount
    quote_received = 0.0
    base_sold = 0.0
    levels = (orderbook or {}).get("bids") or []
    if not levels:
        return None
    for price, amount in levels:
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
    if remaining > max(1e-8, base_amount * 0.002):
        return None
    if base_sold <= 0:
        return None
    return quote_received, base_sold, quote_received / base_sold


def check_order_minimum(market, amount, cost):
    limits = market.get("limits") or {}
    amount_min = safe_float(((limits.get("amount") or {}).get("min")))
    cost_min = safe_float(((limits.get("cost") or {}).get("min")))
    if amount_min is not None and amount < amount_min:
        return False, f"amount {amount:g} below minimum {amount_min:g}"
    if cost_min is not None and cost < cost_min:
        return False, f"cost {cost:g} below minimum {cost_min:g}"
    return True, "ok"


def simulate_entry(ex, candidate, tickers):
    symbol = candidate["symbol"]
    market = markets[symbol]
    fee_rate, fee_source = get_fee_rate(ex, symbol)
    if fee_rate is None:
        return None, "fee unavailable"

    quote = market["quote"]
    quote_rate, conversion_source = get_quote_usdt_rate(ex, quote, tickers)
    if not valid_num(quote_rate):
        return None, "quote asset has no direct USDT valuation"

    quote_budget = POSITION_BUDGET_USDT / quote_rate
    try:
        book = ex.fetch_order_book(symbol, limit=ORDER_BOOK_LIMIT)
    except Exception as exc:
        return None, f"order book error: {exc}"

    fill = consume_asks(book, quote_budget)
    if not fill:
        return None, "insufficient ask depth for target allocation"

    gross_base, quote_spent, avg_price = fill
    net_base = gross_base * (1.0 - fee_rate)
    if not valid_num(net_base):
        return None, "fee leaves no base quantity"

    try:
        precise_amount = float(ex.amount_to_precision(symbol, net_base))
    except Exception:
        precise_amount = net_base
    if not valid_num(precise_amount):
        return None, "amount precision rounded to zero"

    ok, reason = check_order_minimum(market, precise_amount, quote_spent)
    if not ok:
        return None, f"exchange minimum: {reason}"

    best_ask = safe_float((book.get("asks") or [[None]])[0][0])
    best_bid = safe_float((book.get("bids") or [[None]])[0][0])
    if not valid_num(best_ask) or not valid_num(best_bid):
        return None, "incomplete order book"
    entry_slippage = pct_change(avg_price, best_ask)
    if entry_slippage is None or entry_slippage > MAX_DEPTH_SLIPPAGE_PCT:
        return None, "entry depth slippage too high"

    entry_cost_usdt = quote_spent * quote_rate
    if entry_cost_usdt > POSITION_BUDGET_USDT * 1.02:
        return None, "entry exceeds configured allocation"

    return {
        "symbol": symbol,
        "base": market["base"],
        "quote": quote,
        "qty": precise_amount,
        "entry_avg_price": avg_price,
        "entry_quote_spent": quote_spent,
        "entry_cost_usdt": entry_cost_usdt,
        "entry_fee_rate": fee_rate,
        "fee_source": fee_source,
        "quote_conversion_source": conversion_source,
        "opened_at": now_ts(),
        "opened_at_utc": utc_text(),
        "best_score_at_entry": candidate["score"],
        "estimated_holding_minutes": estimate_holding_minutes(
            candidate["score"],
            candidate["return_1m_pct"],
            candidate["return_3m_pct"],
            candidate["return_5m_pct"],
        ),
        "highest_net_pct": -999.0,
        "last_net_pct": 0.0,
        "last_liquidation_usdt": 0.0,
        "last_momentum_score": candidate["score"],
        "status": "OPEN_PAPER",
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
    ticker_map = tickers or {}
    quote_rate, conversion_source = get_quote_usdt_rate(ex, position["quote"], ticker_map)
    if not valid_num(quote_rate):
        return None, "quote conversion unavailable"

    fee_rate = position["entry_fee_rate"]
    net_quote = gross_quote * (1.0 - fee_rate)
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
    }, "ok"


def close_position(symbol, mark, reason):
    global paper_realized_pnl, paper_capital_used
    with state_lock:
        position = positions.pop(symbol, None)
        if not position:
            return
        pnl = mark["pnl_usdt"]
        paper_realized_pnl += pnl
        paper_capital_used = max(0.0, paper_capital_used - position["entry_cost_usdt"])
        record = {
            "symbol": symbol,
            "closed_at": utc_text(),
            "reason": reason,
            "entry_cost_usdt": position["entry_cost_usdt"],
            "exit_value_usdt": mark["liquidation_usdt"],
            "pnl_usdt": pnl,
            "pnl_pct": mark["pnl_pct"],
            "holding_seconds": now_ts() - position["opened_at"],
        }
        closed_trades.appendleft(record)
        last_entry_time[symbol] = now_ts()

    message = (
        f"MATU PAPER EXIT\n{symbol}\nReason: {reason}\n"
        f"Net P/L: {pnl:+.5f} USDT ({mark['pnl_pct']:+.3f}%)\n"
        f"Estimated liquidation: {mark['liquidation_usdt']:.5f} USDT\n"
        f"Realized paper P/L: {paper_realized_pnl:+.5f} USDT"
    )
    log.info(message.replace("\n", " | "))
    telegram(message, key=f"exit-{symbol}")


def position_manager_loop():
    global manager_exchange
    while True:
        try:
            with state_lock:
                snapshot = list(positions.items())
            if snapshot:
                # Fetch all tickers for quote-asset conversion marks.
                try:
                    tickers = manager_exchange.fetch_tickers()
                except Exception:
                    tickers = {}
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
                        current["last_liquidation_usdt"] = mark["liquidation_usdt"]
                        current["highest_net_pct"] = max(
                            current["highest_net_pct"], mark["pnl_pct"]
                        )
                        age_minutes = (now_ts() - current["opened_at"]) / 60.0
                        holding_limit = current["estimated_holding_minutes"]
                        current["last_checked_at"] = utc_text()
                        highest = current["highest_net_pct"]
                        score = current.get("last_momentum_score", 0.0)

                    reason = None
                    if mark["pnl_pct"] >= TAKE_PROFIT_NET_PCT:
                        reason = "net take-profit reached"
                    elif mark["pnl_pct"] <= -STOP_LOSS_NET_PCT:
                        reason = "net stop-loss reached"
                    elif highest >= TRAIL_ACTIVATION_NET_PCT and (
                        highest - mark["pnl_pct"] >= TRAIL_GIVEBACK_PCT
                    ):
                        reason = "trailing protection"
                    elif age_minutes >= holding_limit:
                        reason = "estimated holding window expired"
                    elif score < (MIN_MOMENTUM_SCORE - 8):
                        reason = "momentum score deteriorated"

                    if reason:
                        close_position(symbol, mark, reason)

        except Exception:
            log.exception("Position manager loop error")
        time.sleep(POSITION_CHECK_SECONDS)


def scanner_loop():
    global scanner_exchange, latest_ranked, last_scan_time, last_scan_error, scan_count, paper_capital_used
    while True:
        cycle_start = now_ts()
        try:
            tickers = scanner_exchange.fetch_tickers()
            candidates = []

            for symbol, market in list(markets.items()):
                ticker = tickers.get(symbol)
                if not ticker:
                    continue
                last = safe_float(ticker.get("last"))
                if not valid_num(last):
                    continue

                timestamp = safe_float(ticker.get("timestamp"))
                if timestamp:
                    age = max(0.0, now_ts() - timestamp / 1000.0)
                    if age > MAX_DATA_AGE_SECONDS:
                        continue

                with state_lock:
                    symbol_history[symbol].append((now_ts(), last))

                quote_rate, _ = get_quote_usdt_rate(scanner_exchange, market["quote"], tickers)
                if not valid_num(quote_rate):
                    continue
                candidate = score_candidate(symbol, ticker, quote_rate)
                if candidate:
                    candidates.append(candidate)
                    # Refresh momentum for already-open positions; position management
                    # remains independent and can exit when momentum deteriorates.
                    with state_lock:
                        if symbol in positions:
                            positions[symbol]["last_momentum_score"] = candidate["score"]
                            positions[symbol]["latest_momentum"] = {
                                "score": candidate["score"],
                                "return_1m_pct": candidate["return_1m_pct"],
                                "return_3m_pct": candidate["return_3m_pct"],
                                "return_5m_pct": candidate["return_5m_pct"],
                            }

            candidates.sort(key=lambda x: x["score"], reverse=True)
            ranked = candidates[:MAX_CANDIDATES_PER_CYCLE]
            with state_lock:
                latest_ranked = ranked[:20]
                last_scan_time = utc_text()
                last_scan_error = None
                scan_count += 1

            # Only the best candidates are deeply checked. Existing positions do not
            # block scanning or candidate ranking.
            for candidate in ranked:
                with state_lock:
                    if candidate["symbol"] in positions:
                        continue
                    if len(positions) >= MAX_OPEN_POSITIONS:
                        break
                    if now_ts() - last_entry_time.get(candidate["symbol"], 0) < ENTRY_COOLDOWN_SECONDS:
                        continue
                    if candidate["score"] < MIN_MOMENTUM_SCORE:
                        continue
                    available = PAPER_CAPITAL_USDT - paper_capital_used
                    if available < POSITION_BUDGET_USDT:
                        break

                position, reason = simulate_entry(scanner_exchange, candidate, tickers)
                if not position:
                    log.debug("Candidate rejected %s: %s", candidate["symbol"], reason)
                    continue

                with state_lock:
                    if candidate["symbol"] in positions or len(positions) >= MAX_OPEN_POSITIONS:
                        continue
                    available = PAPER_CAPITAL_USDT - paper_capital_used
                    if available < position["entry_cost_usdt"]:
                        continue
                    positions[candidate["symbol"]] = position
                    paper_capital_used += position["entry_cost_usdt"]

                message = (
                    f"MATU PAPER ENTRY\n{candidate['symbol']}\n"
                    f"Allocation: {position['entry_cost_usdt']:.5f} USDT\n"
                    f"Entry average: {position['entry_avg_price']:.10g}\n"
                    f"Momentum score: {candidate['score']:.1f}/100\n"
                    f"1m/3m/5m: {candidate['return_1m_pct']:+.3f}% / "
                    f"{candidate['return_3m_pct']:+.3f}% / {candidate['return_5m_pct']:+.3f}%\n"
                    f"Estimated holding window: {position['estimated_holding_minutes']} min\n"
                    f"Fee: {position['entry_fee_rate'] * 100:.4f}% ({position['fee_source']})\n"
                    f"Paper mode only - no real order placed."
                )
                log.info(message.replace("\n", " | "))
                telegram(message, key=f"entry-{candidate['symbol']}")

            duration = now_ts() - cycle_start
            log.info(
                "Scan #%s | markets=%s | qualified=%s | open_positions=%s | "
                "paper_used=%.4f/%.2f USDT | duration=%.2fs",
                scan_count, len(markets), len(candidates), len(positions),
                paper_capital_used, PAPER_CAPITAL_USDT, duration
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
    # Separate client for the manager avoids sharing one CCXT client across threads.
    manager_exchange.load_markets()
    log.info("MATU initialized: %s active eligible Bitget Spot pairs", len(markets))
    log.info(
        "PAPER MODE | scan=%ss | max positions=%s | target=$%.2f each | "
        "paper capital=$%.2f | all quote assets",
        SCAN_INTERVAL_SECONDS, MAX_OPEN_POSITIONS,
        POSITION_BUDGET_USDT, PAPER_CAPITAL_USDT
    )
    log.info("No orders, transfers or withdrawals can be placed by this program.")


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
            f"Scan interval: {SCAN_INTERVAL_SECONDS}s\n"
            f"Maximum positions: {MAX_OPEN_POSITIONS}\n"
            f"Target allocation: ${POSITION_BUDGET_USDT:.2f} each\n"
            "No real orders will be placed.",
            key="startup"
        )


@app.route("/")
def home():
    return jsonify({
        "app": APP_NAME,
        "status": "running" if workers_started else "starting",
        "mode": "PAPER_ONLY",
        "message": "All eligible Bitget Spot pairs are scanned continuously.",
    })


@app.route("/ping")
def ping():
    return jsonify({"ok": True, "app": APP_NAME, "time": utc_text()})


@app.route("/status")
def status():
    with state_lock:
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
            "paper_capital_usdt": PAPER_CAPITAL_USDT,
            "paper_capital_used_usdt": round(paper_capital_used, 8),
            "paper_capital_free_usdt": round(max(0, PAPER_CAPITAL_USDT - paper_capital_used), 8),
            "realized_pnl_usdt": round(paper_realized_pnl, 8),
            "open_positions": list(positions.values()),
        })


@app.route("/positions")
def positions_route():
    with state_lock:
        return jsonify({"mode": "PAPER_ONLY", "positions": list(positions.values())})


@app.route("/markets")
def markets_route():
    with state_lock:
        return jsonify({
            "count": len(markets),
            "symbols": list(markets.keys()),
        })


@app.route("/rankings")
def rankings_route():
    with state_lock:
        return jsonify({"ranked_candidates": latest_ranked})


@app.route("/history")
def history_route():
    with state_lock:
        return jsonify({"closed_trades": list(closed_trades)})


# Start once when imported by Gunicorn or run directly.
try:
    start_workers()
except Exception:
    log.exception("MATU startup failed; web endpoints remain available")
    last_scan_error = "Startup failed. Check Render logs."


if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
