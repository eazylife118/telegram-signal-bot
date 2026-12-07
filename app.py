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
# All active Spot markets -> prune dead ends -> complete triangles -> six directions.
# Ticker screening -> bounded fee lookups -> deep order-book checks.
# Three-leg simulation includes taker fees and leftover balances.
# ============================================================

APP_NAME = "MATU"
PORT = int(os.getenv("PORT", "10000"))
SCAN_INTERVAL = max(5, int(os.getenv("SCAN_INTERVAL_SECONDS", "5")))
START_CAPITAL_USDT = max(1.0, float(os.getenv("START_CAPITAL_USDT", "25")))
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

BITGET_SPOT_SYMBOLS_URL = "https://bitget.com"
BITGET_SPOT_TICKERS_URL = "https://bitget.com"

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
last_alert_by_route = {}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def env_first(*names):
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def parse_positive_float(value):
    try:
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def send_telegram(message):
    token = env_first("BOT_TOKEN")
    chat_id = env_first("TELEGRAM_CHAT_ID", "CHAT_ID")
    if not token or not chat_id:
        log.warning("Telegram not configured; alert not sent.")
        return False
    try:
        response = telegram_session.post(
            f"https://telegram.org{token}/sendMessage",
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
    interval = (
        SYMBOL_RULES_RETRY_SECONDS
        if not symbol_rules or symbol_rules_last_error
        else SYMBOL_RULES_REFRESH_SECONDS
    )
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
            parsed[sid] = {
                "min_trade_usdt": parse_positive_float(row.get("minTradeUSDT")),
                "max_market_order_usdt": parse_positive_float(row.get("maxMarketOrderValue")),
                "min_order_qty": parse_positive_float(row.get("minTradeAmount")),
                "max_order_qty": parse_positive_float(row.get("maxTradeAmount")),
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

    raw_pairs = {}
    for symbol, market in exchange.markets.items():
        if market.get("spot") is not True or market.get("active") is not True:
            continue
        base, quote = market.get("base"), market.get("quote")
        if not base or not quote or base == quote:
            continue
        sid = str(market.get("id") or symbol.replace("/", "")).upper()
        rule = symbol_rules.get(sid)
        # Require an official online rule row; do not silently accept unknown or halted symbols.
        if not rule or rule.get("status") != "online":
            continue
        if rule.get("base") and rule["base"] != base.upper():
            continue
        if rule.get("quote") and rule["quote"] != quote.upper():
            continue
        raw_pairs[(base, quote)] = (symbol, sid)

    # Iteratively prune degree-1 assets (cannot participate in any closed triangle)
    pruned_pairs = dict(raw_pairs)
    while True:
        degree = defaultdict(int)
        for base, quote in pruned_pairs:
            degree[base] += 1
            degree[quote] += 1
        dead_assets = {asset for asset, deg in degree.items() if deg < 2}
        if not dead_assets:
            break
        pruned_pairs = {
            (base, quote): meta
            for (base, quote), meta in pruned_pairs.items()
            if base not in dead_assets and quote not in dead_assets
        }

    market_symbols, market_by_pair, market_by_id, assets = set(), {}, {}, set()
    for (base, quote), (symbol, sid) in pruned_pairs.items():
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
