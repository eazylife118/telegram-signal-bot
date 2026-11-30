import os
import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

import ccxt
import requests
from flask import Flask, jsonify

# MATU: read-only public spot-market arbitrage scanner.
# It never places trades, requests private keys, or moves funds.

app = Flask(__name__)
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("MATU")

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID", "").strip()
           or os.getenv("CHAT_ID", "").strip())

SCAN_INTERVAL = max(60, int(os.getenv("SCAN_INTERVAL_SECONDS", "180")))
MIN_NET_PROFIT_PCT = float(os.getenv("MIN_NET_PROFIT_PCT", "1.0"))
# Conservative placeholder. Set this to your actual taker fee per exchange
# before relying on any alert.
ESTIMATED_TAKER_FEE = float(os.getenv("ESTIMATED_TAKER_FEE", "0.002"))
ORDER_BOOK_LIMIT = max(5, min(100, int(os.getenv("ORDER_BOOK_LIMIT", "20"))))
MAX_WORKERS = max(2, min(8, int(os.getenv("MAX_WORKERS", "6"))))
MAX_CANDIDATES = max(5, int(os.getenv("MAX_CANDIDATES", "30")))
ALERT_COOLDOWN = max(60, int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800")))
QUOTE_BUDGETS = {
    "USDT": float(os.getenv("BUDGET_USDT", "20")),
    "USDC": float(os.getenv("BUDGET_USDC", "20")),
    "NGN": float(os.getenv("BUDGET_NGN", "20000")),
    "BTC": float(os.getenv("BUDGET_BTC", "0.0002")),
    "ETH": float(os.getenv("BUDGET_ETH", "0.01")),
    "EUR": float(os.getenv("BUDGET_EUR", "20")),
    "USD": float(os.getenv("BUDGET_USD", "20")),
}

# Only the platforms selected from the user's screenshots + Binance.
# No automatic discovery of unrelated exchanges.
EXCHANGE_IDS = [
    "binance", "bingx", "bitget", "bitrue", "bybit", "cex",
    "digifinex", "gate", "htx", "latoken", "lbank", "mexc",
    "phemex", "poloniex", "toobit", "weex", "xt"
]

EXCHANGES = {}
EXCHANGE_TESTS = {}
ALERT_TIMES = {}
SCAN_LOCK = threading.Lock()
STOP_EVENT = threading.Event()

STATE = {
    "status": "starting",
    "last_scan": None,
    "exchanges_tested": 0,
    "exchanges_working": 0,
    "exchanges_failed": 0,
    "spot_markets": 0,
    "ticker_rows": 0,
    "candidates_checked": 0,
    "verified_opportunities": 0,
    "alerts_sent": 0,
    "errors": 0,
}


def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        log.info("Telegram not configured; message follows:\n%s", message)
        return False
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            json={"chat_id": CHAT_ID, "text": message,
                  "disable_web_page_preview": True},
            timeout=15
        )
        response.raise_for_status()
        return True
    except Exception as exc:
        STATE["errors"] += 1
        log.error("Telegram send failed: %s", str(exc)[:200])
        return False


def create_and_test_exchange(exchange_id):
    """Load markets, fetch real tickers, then test one real order book."""
    try:
        exchange_class = getattr(ccxt, exchange_id)
        client = exchange_class({
            "enableRateLimit": True,
            "timeout": 20000,
            "options": {"defaultType": "spot"}
        })

        client.load_markets()
        markets = {
            symbol: market for symbol, market in client.markets.items()
            if market.get("spot") is True
            and market.get("active") is not False
            and market.get("base") and market.get("quote")
            and market.get("base") != market.get("quote")
        }
        if not markets:
            raise RuntimeError("No active spot markets")

        if client.has.get("fetchTickers") is not True:
            raise RuntimeError("CCXT bulk ticker endpoint not supported")
        if client.has.get("fetchOrderBook") is not True:
            raise RuntimeError("CCXT order-book endpoint not supported")

        tickers = client.fetch_tickers()
        usable = []
        for symbol, ticker in tickers.items():
            if symbol not in markets:
                continue
            bid, ask = ticker.get("bid"), ticker.get("ask")
            if bid and ask and float(bid) > 0 and float(ask) >= float(bid):
                usable.append(symbol)

        if not usable:
            raise RuntimeError("Ticker endpoint returned no usable spot bid/ask")

        # Verify order-book endpoint using a symbol returned by live tickers.
        probe_symbol = usable[0]
        book = client.fetch_order_book(probe_symbol, 5)
        if not book or not book.get("bids") or not book.get("asks"):
            raise RuntimeError(f"Order book empty for test market {probe_symbol}")

        return exchange_id, {
            "client": client,
            "markets": markets,
            "test_symbol": probe_symbol,
            "ticker_count": len(usable),
        }, None
    except Exception as exc:
        return exchange_id, None, str(exc)[:240]


def initialize_exchanges():
    EXCHANGES.clear()
    EXCHANGE_TESTS.clear()
    STATE["status"] = "testing_exchange_apis"
    STATE["exchanges_tested"] = len(EXCHANGE_IDS)

    log.info("Testing public APIs for %s selected exchanges", len(EXCHANGE_IDS))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(create_and_test_exchange, eid)
                   for eid in EXCHANGE_IDS]
        for future in as_completed(futures):
            exchange_id, result, error = future.result()
            if result:
                EXCHANGES[exchange_id] = result
                EXCHANGE_TESTS[exchange_id] = {
                    "status": "working",
                    "test_market": result["test_symbol"],
                    "usable_tickers": result["ticker_count"],
                    "active_spot_markets": len(result["markets"]),
                }
                log.info("%s API OK: %s markets, %s tickers",
                         exchange_id, len(result["markets"]),
                         result["ticker_count"])
            else:
                EXCHANGE_TESTS[exchange_id] = {
                    "status": "failed_or_unsupported",
                    "reason": error
                }
                log.warning("%s skipped: %s", exchange_id, error)

    STATE["exchanges_working"] = len(EXCHANGES)
    STATE["exchanges_failed"] = len(EXCHANGE_IDS) - len(EXCHANGES)
    STATE["spot_markets"] = sum(len(x["markets"]) for x in EXCHANGES.values())

    send_telegram(
        "MATU API TEST COMPLETE\n"
        f"Selected exchanges: {len(EXCHANGE_IDS)}\n"
        f"Working: {STATE['exchanges_working']}\n"
        f"Skipped/failed: {STATE['exchanges_failed']}\n"
        f"Active spot markets: {STATE['spot_markets']}\n"
        "Only exchanges passing live ticker and order-book tests will be scanned.\n"
        "Read-only mode: no trades or transfers."
    )


def fetch_tickers(exchange_id, item):
    try:
        tickers = item["client"].fetch_tickers()
        rows = []
        for symbol, ticker in tickers.items():
            market = item["markets"].get(symbol)
            if not market:
                continue
            bid, ask = ticker.get("bid"), ticker.get("ask")
            if bid is None or ask is None:
                continue
            try:
                bid, ask = float(bid), float(ask)
            except (TypeError, ValueError):
                continue
            if bid <= 0 or ask < bid or ask <= 0:
                continue
            rows.append({
                "exchange": exchange_id,
                "symbol": symbol,
                "base": market["base"],
                "quote": market["quote"],
                "base_id": market.get("baseId"),
                "quote_id": market.get("quoteId"),
                "bid": bid,
                "ask": ask,
                "timestamp": ticker.get("timestamp"),
            })
        return rows
    except Exception as exc:
        STATE["errors"] += 1
        log.warning("%s ticker request failed: %s", exchange_id, str(exc)[:180])
        return []


def collect_tickers():
    rows = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(fetch_tickers, eid, item)
                   for eid, item in EXCHANGES.items()]
        for future in as_completed(futures):
            rows.extend(future.result())
    STATE["ticker_rows"] = len(rows)
    return rows


def find_candidates(rows):
    grouped = defaultdict(list)
    for row in rows:
        # Same normalized symbol and quote only; do not compare different quotes.
        grouped[(row["base"], row["quote"])].append(row)

    candidates = []
    for (base, quote), markets in grouped.items():
        if len(markets) < 2:
            continue
        for buy in markets:
            for sell in markets:
                if buy["exchange"] == sell["exchange"]:
                    continue
                # Avoid comparing assets with different exchange-specific IDs
                # when both exchanges expose those IDs.
                if (buy["base_id"] and sell["base_id"]
                        and buy["base_id"].lower() != sell["base_id"].lower()):
                    continue
                if (buy["quote_id"] and sell["quote_id"]
                        and buy["quote_id"].lower() != sell["quote_id"].lower()):
                    continue
                gross = (sell["bid"] / buy["ask"] - 1) * 100
                net_est = (
                    sell["bid"] * (1 - ESTIMATED_TAKER_FEE)
                    / (buy["ask"] * (1 + ESTIMATED_TAKER_FEE)) - 1
                ) * 100
                if gross > 0:
                    candidates.append({
                        "symbol": f"{base}/{quote}",
                        "quote": quote,
                        "buy": buy,
                        "sell": sell,
                        "gross_pct": gross,
                        "net_est_pct": net_est,
                    })

    candidates.sort(key=lambda x: x["net_est_pct"], reverse=True)
    STATE["candidates_checked"] = len(candidates)
    return candidates[:MAX_CANDIDATES]


def simulate_buy(asks, budget):
    remaining = budget
    acquired = spent = 0.0
    for price, amount in asks or []:
        price, amount = float(price), float(amount)
        if price <= 0 or amount <= 0:
            continue
        cost = min(remaining, price * amount)
        acquired += cost / price
        spent += cost
        remaining -= cost
        if remaining <= max(1e-10, budget * 1e-8):
            break
    if spent <= 0 or remaining > budget * 0.01:
        return None
    return acquired, spent


def simulate_sell(bids, amount):
    remaining = amount
    proceeds = 0.0
    for price, available in bids or []:
        price, available = float(price), float(available)
        if price <= 0 or available <= 0:
            continue
        sold = min(remaining, available)
        proceeds += sold * price
        remaining -= sold
        if remaining <= max(1e-10, amount * 1e-8):
            break
    if proceeds <= 0 or remaining > amount * 0.01:
        return None
    return proceeds


def verify_candidate(candidate):
    buy, sell = candidate["buy"], candidate["sell"]
    budget = QUOTE_BUDGETS.get(candidate["quote"])
    if not budget:
        return None
    buy_client = EXCHANGES[buy["exchange"]]["client"]
    sell_client = EXCHANGES[sell["exchange"]]["client"]
    symbol = buy["symbol"]
    try:
        buy_book = buy_client.fetch_order_book(symbol, ORDER_BOOK_LIMIT)
        sell_book = sell_client.fetch_order_book(symbol, ORDER_BOOK_LIMIT)
        bought = simulate_buy(buy_book.get("asks"), budget)
        if not bought:
            return None
        base_amount, cost = bought
        proceeds = simulate_sell(sell_book.get("bids"), base_amount)
        if proceeds is None:
            return None
        buy_fee = cost * ESTIMATED_TAKER_FEE
        sell_fee = proceeds * ESTIMATED_TAKER_FEE
        net = proceeds - sell_fee - cost - buy_fee
        net_pct = net / cost * 100 if cost else -999
        return {
            "symbol": candidate["symbol"],
            "quote": candidate["quote"],
            "buy_exchange": buy["exchange"],
            "sell_exchange": sell["exchange"],
            "buy_cost": cost,
            "sell_proceeds": proceeds,
            "fees": buy_fee + sell_fee,
            "net": net,
            "net_pct": net_pct,
            "base_amount": base_amount,
        }
    except Exception as exc:
        STATE["errors"] += 1
        log.debug("Order book verification failed: %s", str(exc)[:180])
        return None


def alert_opportunity(result):
    key = (result["symbol"], result["buy_exchange"], result["sell_exchange"])
    now = time.time()
    if now - ALERT_TIMES.get(key, 0) < ALERT_COOLDOWN:
        return
    message = (
        "MATU â ORDER-BOOK VERIFIED ARBITRAGE CANDIDATE\n\n"
        f"Pair: {result['symbol']}\n"
        f"Buy on: {result['buy_exchange']}\n"
        f"Sell on: {result['sell_exchange']}\n"
        f"Buy cost: {result['buy_cost']:.8g} {result['quote']}\n"
        f"Sell proceeds: {result['sell_proceeds']:.8g} {result['quote']}\n"
        f"Estimated trading fees: {result['fees']:.8g} {result['quote']}\n"
        f"Estimated net: {result['net']:.8g} {result['quote']}\n"
        f"Estimated net return: {result['net_pct']:.3f}%\n\n"
        "IMPORTANT: Trading fees are estimates. Withdrawal/network fees,\n"
        "deposit status, transfer delays, minimums and account restrictions\n"
        "are not included. Funds generally need to be pre-positioned on\n"
        "both exchanges. Verify everything manually before trading.\n"
        "READ-ONLY ALERT â no trade was placed."
    )
    if send_telegram(message):
        ALERT_TIMES[key] = now
        STATE["alerts_sent"] += 1


def scan_once():
    if not SCAN_LOCK.acquire(blocking=False):
        return
    try:
        rows = collect_tickers()
        if not rows:
            log.warning("No usable ticker data this scan.")
            STATE["last_scan"] = time.strftime("%Y-%m-%d %H:%M:%S")
            return

        candidates = find_candidates(rows)
        verified = 0
        for candidate in candidates:
            if candidate["net_est_pct"] < MIN_NET_PROFIT_PCT:
                continue
            result = verify_candidate(candidate)
            if result and result["net_pct"] >= MIN_NET_PROFIT_PCT:
                alert_opportunity(result)
                verified += 1

        STATE["verified_opportunities"] = verified
        STATE["last_scan"] = time.strftime("%Y-%m-%d %H:%M:%S")
        STATE["status"] = "running"
        log.info("Scan complete: %s ticker rows, %s candidates, %s verified",
                 len(rows), len(candidates), verified)
    except Exception:
        STATE["errors"] += 1
        log.exception("Scan cycle failed")
    finally:
        SCAN_LOCK.release()


def scanner_loop():
    initialize_exchanges()
    if not EXCHANGES:
        STATE["status"] = "no_working_exchanges"
        send_telegram("MATU WARNING: none of the selected exchange APIs passed testing.")
        return
    STATE["status"] = "running"
    while not STOP_EVENT.is_set():
        started = time.time()
        scan_once()
        STOP_EVENT.wait(max(5, SCAN_INTERVAL - (time.time() - started)))


@app.route("/")
def home():
    return jsonify({
        "name": "MATU Arbitrage Scanner",
        **STATE,
        "mode": "public_read_only",
        "automatic_trading": False,
        "exchange_api_tests": EXCHANGE_TESTS,
    })


@app.route("/ping")
def ping():
    return "OK", 200


@app.route("/exchanges")
def exchanges_status():
    return jsonify({
        "working_count": len(EXCHANGES),
        "tests": EXCHANGE_TESTS,
        "working_exchanges": list(EXCHANGES.keys()),
    })


if __name__ == "__main__":
    worker = threading.Thread(target=scanner_loop, daemon=True)
    worker.start()
    app.run(host="0.0.0.0",
            port=int(os.getenv("PORT", "10000")),
            use_reloader=False,
            threaded=True)
