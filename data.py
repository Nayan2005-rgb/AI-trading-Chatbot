"""Stock symbol detection and live market data fetching via yfinance.

This module is strictly read-only for market information and never places orders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import re
from typing import Any, Final

import pandas as pd
import yfinance as yf

# Common Indian (NSE) and US company names / shorthand mapped to Yahoo Finance symbols.
COMMON_SYMBOL_MAP: Final[dict[str, str]] = {
    # Indian stocks (NSE default)
    "reliance industries": "RELIANCE.NS",
    "reliance": "RELIANCE.NS",
    "ril": "RELIANCE.NS",
    "tata consultancy services": "TCS.NS",
    "tata consultancy": "TCS.NS",
    "tcs": "TCS.NS",
    "infosys": "INFY.NS",
    "infy": "INFY.NS",
    "hdfc bank": "HDFCBANK.NS",
    "hdfcbank": "HDFCBANK.NS",
    "hdfc": "HDFCBANK.NS",
    "icici bank": "ICICIBANK.NS",
    "icici": "ICICIBANK.NS",
    "state bank of india": "SBIN.NS",
    "state bank": "SBIN.NS",
    "sbi": "SBIN.NS",
    "sbin": "SBIN.NS",
    "wipro": "WIPRO.NS",
    "itc": "ITC.NS",
    "tata motors": "TATAMOTORS.NS",
    "tatamotors": "TATAMOTORS.NS",
    "tata steel": "TATASTEEL.NS",
    "tatasteel": "TATASTEEL.NS",
    "bharti airtel": "BHARTIARTL.NS",
    "airtel": "BHARTIARTL.NS",
    "hcl tech": "HCLTECH.NS",
    "hcl technologies": "HCLTECH.NS",
    "hcltech": "HCLTECH.NS",
    "kotak mahindra bank": "KOTAKBANK.NS",
    "kotak bank": "KOTAKBANK.NS",
    "kotak": "KOTAKBANK.NS",
    "axis bank": "AXISBANK.NS",
    "axisbank": "AXISBANK.NS",
    "bajaj finance": "BAJFINANCE.NS",
    "bajaj": "BAJFINANCE.NS",
    "maruti suzuki": "MARUTI.NS",
    "maruti": "MARUTI.NS",
    "larsen and toubro": "LT.NS",
    "larsen & toubro": "LT.NS",
    "l&t": "LT.NS",
    "asian paints": "ASIANPAINT.NS",
    "adani enterprises": "ADANIENT.NS",
    "adani ports": "ADANIPORTS.NS",
    "sun pharma": "SUNPHARMA.NS",
    "sunpharma": "SUNPHARMA.NS",
    "titan": "TITAN.NS",
    "zomato": "ETERNAL.NS",
    "eternal": "ETERNAL.NS",
    "mahindra": "M&M.NS",
    "hindustan unilever": "HINDUNILVR.NS",
    "hul": "HINDUNILVR.NS",
    "nifty 50": "^NSEI",
    "nifty": "^NSEI",
    "bank nifty": "^NSEBANK",
    "sensex": "^BSESN",
    # US stocks & indices
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "meta": "META",
    "facebook": "META",
    "netflix": "NFLX",
    "amd": "AMD",
    "intel": "INTC",
    "berkshire": "BRK-B",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "palantir": "PLTR",
    "s&p 500": "^GSPC",
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
}

# Common English / finance words that must not be mistaken for ticker symbols.
STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "A", "I", "AM", "AN", "AND", "ARE", "AS", "AT", "BE", "BEST", "BIG", "BULL",
        "BEAR", "BUY", "CAN", "DAY", "DID", "DO", "DOES", "DOWN", "EARN", "EPS",
        "ETF", "ETFS", "FALL", "FELL", "FOR", "FROM", "GAIN", "GET", "GIVE", "GO",
        "GOOD", "GOT", "HAS", "HAVE", "HEDGE", "HIGH", "HOLD", "HOW", "IF", "IN",
        "INDEX", "INFO", "INTO", "IPO", "IS", "IT", "ITS", "JUST", "KEEP", "KNOW",
        "LAST", "LIKE", "LONG", "LOOK", "LOSS", "LOW", "MAKE", "MARKET", "MAY",
        "ME", "MEAN", "MEDIUM", "MORE", "MOVE", "MY", "NEAR", "NEW", "NEWS", "NEXT",
        "NO", "NOT", "NOW", "NSE", "BSE", "OF", "ON", "ONE", "ONLY", "OR", "OUR",
        "OUT", "OVER", "OWN", "PE", "PLAN", "PRICE", "PUT", "PUTS", "REAL", "RISK",
        "RISKS", "RISE", "ROSE", "RSI", "SAFE", "SAY", "SELL", "SET", "SHARE",
        "SHARES", "SHORT", "SHOW", "SO", "SOME", "STOCK", "STOCKS", "STOP", "SURE",
        "TAKE", "TAX", "TELL", "THAN", "THAT", "THE", "THEIR", "THEM", "THEN",
        "THERE", "THESE", "THEY", "THIS", "TIME", "TO", "TODAY", "TOP", "TRADE",
        "TRADES", "TRADING", "TREND", "TRY", "TWO", "UP", "US", "USD", "INR", "USE",
        "VERY", "VIEW", "VOL", "VOLUME", "WAIT", "WANT", "WAY", "WE", "WEEK",
        "WELL", "WERE", "WHAT", "WHEN", "WHERE", "WHICH", "WHO", "WHY", "WILL",
        "WITH", "WORK", "WORTH", "WOULD", "YEAR", "YES", "YET", "YOU", "YOUR",
        "AI", "API", "CEO", "CFO", "GDP", "FED", "RBI", "SEBI", "OPTION", "OPTIONS",
        "CALL", "CALLS", "ABOUT", "AFTER", "BEFORE", "EXPLAIN", "COULD", "SHOULD",
        "AGAIN", "FIRST", "SECOND", "THIRD", "THINK", "MONEY", "PROFIT", "PROFITS",
        "RETURN", "RETURNS", "PLEASE", "SIMPLE", "TERMS", "COMPARE", "BETTER",
        "WORSE", "DOWNTURN", "RALLY", "CRASH", "DROP", "JUMP", "DIP",
    }
)

_EXPLICIT_SUFFIX_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9&\-]{1,15}\.(?:NS|BO|L|TO|HK|AX|SI|DE|PA|SW|KS|T))(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EXPLICIT_INDEX_OR_DOLLAR_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(\^[A-Za-z]{2,10}|\$[A-Za-z]{1,6})(?![A-Za-z0-9])"
)
_UPPERCASE_TICKER_PATTERN = re.compile(r"\b([A-Z]{2,5}(?:-[A-Z])?)\b")
_SEARCH_INTENT_PATTERN = re.compile(
    r"\b(?:about|stock|share|shares|ticker|buy|sell|options?\s+on|why\s+is|analyze|analyse)\s+"
    r"([A-Za-z][A-Za-z0-9&.\-]{1,20})\b",
    re.IGNORECASE,
)

# Pre-sorted by descending key length so multi-word names match before shorter substrings.
_SORTED_NAME_KEYS: Final[list[str]] = sorted(
    COMMON_SYMBOL_MAP.keys(), key=len, reverse=True
)


@dataclass
class SymbolDetectionResult:
    """Outcome of detecting a stock symbol from a user message."""

    symbol: str | None
    source: str
    matched_term: str | None = None


@dataclass
class MarketData:
    """Structured read-only snapshot of a stock's recent market data."""

    symbol: str
    company_name: str
    currency: str
    exchange: str
    current_price: float | None
    previous_close: float | None
    day_change: float | None
    day_change_pct: float | None
    day_high: float | None
    day_low: float | None
    volume: int | None
    avg_volume_30d: int | None
    market_cap: float | None
    change_30d_pct: float | None
    high_30d: float | None
    low_30d: float | None
    history_30d: list[dict[str, Any]] = field(default_factory=list)
    news: list[dict[str, str]] = field(default_factory=list)
    fetched_at: str = ""


@dataclass
class MarketDataResult:
    """Result wrapper for market data retrieval with clear error classification."""

    ok: bool
    data: MarketData | None = None
    error_code: str | None = None
    error_message: str | None = None


def _search_yahoo_symbol(query: str) -> str | None:
    """Try resolving a company name via yfinance.Search if available."""
    if not query or query.upper() in STOPWORDS:
        return None
    try:
        search = yf.Search(query=query, max_results=5)
        quotes = getattr(search, "quotes", None) or []
        for quote in quotes:
            if not isinstance(quote, dict):
                continue
            sym = quote.get("symbol")
            qtype = (quote.get("quoteType") or "").upper()
            if sym and qtype in {"EQUITY", "ETF", "INDEX", ""}:
                return str(sym).upper()
    except Exception:
        # Gracefully fall back if Search is unavailable or offline.
        return None
    return None


def detect_symbol(
    question: str,
    fallback_symbol: str | None = None,
    allow_online_search: bool = True,
) -> SymbolDetectionResult:
    """Detect a Yahoo Finance stock symbol from a natural-language user question."""
    text = (question or "").strip()
    if not text:
        if fallback_symbol:
            return SymbolDetectionResult(fallback_symbol, "previous_context")
        return SymbolDetectionResult(None, "none")

    # 1. Explicit exchange-qualified symbol like RELIANCE.NS or TCS.BO
    match = _EXPLICIT_SUFFIX_PATTERN.search(text)
    if match:
        sym = match.group(1).upper()
        return SymbolDetectionResult(sym, "explicit_ticker", match.group(1))

    # 2. Explicit index (^NSEI) or cashtag ($AAPL)
    match = _EXPLICIT_INDEX_OR_DOLLAR_PATTERN.search(text)
    if match:
        raw = match.group(1)
        sym = raw.lstrip("$").upper()
        return SymbolDetectionResult(sym, "explicit_ticker", raw)

    # 3. Known Indian / US company names and aliases (whole-word, longest first)
    lowered = text.lower()
    for name in _SORTED_NAME_KEYS:
        pattern = r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            return SymbolDetectionResult(
                COMMON_SYMBOL_MAP[name], "name_match", name
            )

    # 4. Uppercase ticker tokens in original text (excluding common words)
    for token in _UPPERCASE_TICKER_PATTERN.findall(text):
        if token in STOPWORDS:
            continue
        if token.lower() in COMMON_SYMBOL_MAP:
            return SymbolDetectionResult(
                COMMON_SYMBOL_MAP[token.lower()], "name_match", token
            )
        return SymbolDetectionResult(token, "explicit_ticker", token)

    # 5. Optional Yahoo Finance search for an unrecognized company name in context
    if allow_online_search:
        intent_match = _SEARCH_INTENT_PATTERN.search(text)
        if intent_match:
            candidate = intent_match.group(1).strip(".,?!'\"")
            if candidate.upper() not in STOPWORDS and len(candidate) >= 3:
                found = _search_yahoo_symbol(candidate)
                if found:
                    return SymbolDetectionResult(found, "yahoo_search", candidate)

    # 6. Follow-up fallback to last discussed symbol
    if fallback_symbol:
        return SymbolDetectionResult(
            fallback_symbol, "previous_context", fallback_symbol
        )

    return SymbolDetectionResult(None, "none")


def _safe_float(value: Any) -> float | None:
    """Convert numeric value to float safely, returning None on invalid/NaN values."""
    if value is None:
        return None
    try:
        num = float(value)
        if num != num:  # NaN check
            return None
        return num
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    """Convert numeric value to int safely, returning None on invalid values."""
    num = _safe_float(value)
    if num is None:
        return None
    return int(round(num))


def _extract_news_items(raw_news: Any, limit: int = 5) -> list[dict[str, str]]:
    """Normalize Yahoo Finance news entries across old and new yfinance schemas."""
    if not raw_news or not isinstance(raw_news, list):
        return []

    items: list[dict[str, str]] = []
    for entry in raw_news:
        if not isinstance(entry, dict):
            continue

        # New yfinance schema nests metadata under "content"
        content = entry.get("content") if isinstance(entry.get("content"), dict) else None
        if content:
            title = str(content.get("title") or "").strip()
            provider = content.get("provider")
            publisher = (
                str(provider.get("displayName") or "").strip()
                if isinstance(provider, dict)
                else ""
            )
            pub_date = str(content.get("pubDate") or "").strip()
            if pub_date:
                pub_date = pub_date[:10]
            canonical = content.get("canonicalUrl")
            link = (
                str(canonical.get("url") or "").strip()
                if isinstance(canonical, dict)
                else ""
            )
        else:
            title = str(entry.get("title") or "").strip()
            publisher = str(entry.get("publisher") or "").strip()
            ts = entry.get("providerPublishTime")
            if isinstance(ts, (int, float)):
                pub_date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
                    "%Y-%m-%d"
                )
            else:
                pub_date = ""
            link = str(entry.get("link") or "").strip()

        if title:
            items.append(
                {
                    "title": title,
                    "publisher": publisher or "Unknown source",
                    "published_at": pub_date or "Unknown date",
                    "link": link,
                }
            )
        if len(items) >= limit:
            break

    return items


def _classify_fetch_error(exc: Exception, symbol: str) -> MarketDataResult:
    """Map an exception raised by yfinance/requests to a friendly error message."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    network_markers = (
        "connectionerror",
        "connecttimeout",
        "readtimeout",
        "timeout",
        "max retries exceeded",
        "failed to resolve",
        "could not resolve",
        "dnserror",
        "name resolution",
        "getaddrinfo failed",
        "network is unreachable",
        "curl: (6)",
        "curl: (7)",
        "curl: (28)",
        "dns",
        "proxyerror",
        "sslerror",
    )
    if any(marker in msg for marker in network_markers):
        return MarketDataResult(
            ok=False,
            error_code="network_error",
            error_message=(
                f"Could not connect to fetch live data for {symbol}. "
                "Please check your internet connection and try again."
            ),
        )

    provider_markers = (
        "429",
        "too many requests",
        "rate limit",
        "500",
        "502",
        "503",
        "504",
        "jsondecodeerror",
        "expecting value",
        "service unavailable",
    )
    if any(marker in msg for marker in provider_markers):
        return MarketDataResult(
            ok=False,
            error_code="provider_error",
            error_message=(
                f"The market data provider is temporarily unavailable or rate-limiting "
                f"requests while fetching {symbol}. Please try again shortly."
            ),
        )

    not_found_markers = ("404", "not found", "no data found", "delisted", "no timezone")
    if any(marker in msg for marker in not_found_markers):
        return MarketDataResult(
            ok=False,
            error_code="unknown_symbol",
            error_message=(
                f"No market data was found for symbol '{symbol}'. "
                "Please double-check the ticker (for Indian stocks, try adding .NS for NSE or .BO for BSE)."
            ),
        )

    return MarketDataResult(
        ok=False,
        error_code="provider_error",
        error_message=(
            f"Unable to fetch live market data for {symbol} right now "
            f"({type(exc).__name__}). Live data is unavailable."
        ),
    )


def fetch_market_data(symbol: str, days: int = 30) -> MarketDataResult:
    """Fetch live snapshot, last 30 calendar days of price history, and recent news."""
    clean_symbol = (symbol or "").strip().upper()
    if not clean_symbol:
        return MarketDataResult(
            ok=False,
            error_code="no_symbol",
            error_message="No stock symbol was specified.",
        )

    try:
        ticker = yf.Ticker(clean_symbol)
        hist = ticker.history(period="45d", interval="1d", auto_adjust=False)
    except Exception as exc:
        return _classify_fetch_error(exc, clean_symbol)

    # Read metadata defensively since Yahoo occasionally errors on .info
    info: dict[str, Any] = {}
    try:
        raw_info = ticker.info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception:
        pass

    history_rows: list[dict[str, Any]] = []
    if hist is not None and not hist.empty:
        cutoff_date = (datetime.now(tz=timezone.utc) - timedelta(days=days)).date()
        for idx, row in hist.iterrows():
            try:
                row_date = idx.date()
            except Exception:
                continue
            if row_date < cutoff_date:
                continue
            history_rows.append(
                {
                    "date": row_date.isoformat(),
                    "open": _safe_float(row.get("Open")),
                    "high": _safe_float(row.get("High")),
                    "low": _safe_float(row.get("Low")),
                    "close": _safe_float(row.get("Close")),
                    "volume": _safe_int(row.get("Volume")),
                }
            )

        # Fallback to available rows if timezone/market holiday left none inside cutoff
        if not history_rows:
            for idx, row in hist.tail(days).iterrows():
                try:
                    row_date = idx.date()
                except Exception:
                    continue
                history_rows.append(
                    {
                        "date": row_date.isoformat(),
                        "open": _safe_float(row.get("Open")),
                        "high": _safe_float(row.get("High")),
                        "low": _safe_float(row.get("Low")),
                        "close": _safe_float(row.get("Close")),
                        "volume": _safe_int(row.get("Volume")),
                    }
                )

    current_price = (
        _safe_float(info.get("currentPrice"))
        or _safe_float(info.get("regularMarketPrice"))
        or (history_rows[-1]["close"] if history_rows else None)
    )

    if current_price is None and not history_rows:
        return MarketDataResult(
            ok=False,
            error_code="unknown_symbol",
            error_message=(
                f"No market data was found for '{clean_symbol}'. "
                "Please check the ticker symbol (for Indian stocks, try adding .NS for NSE or .BO for BSE)."
            ),
        )

    previous_close = (
        _safe_float(info.get("previousClose"))
        or _safe_float(info.get("regularMarketPreviousClose"))
        or (history_rows[-2]["close"] if len(history_rows) >= 2 else None)
    )

    day_change: float | None = None
    day_change_pct: float | None = None
    if current_price is not None and previous_close not in (None, 0.0):
        day_change = current_price - previous_close
        day_change_pct = (day_change / previous_close) * 100.0

    day_high = (
        _safe_float(info.get("dayHigh"))
        or _safe_float(info.get("regularMarketDayHigh"))
        or (history_rows[-1]["high"] if history_rows else None)
    )
    day_low = (
        _safe_float(info.get("dayLow"))
        or _safe_float(info.get("regularMarketDayLow"))
        or (history_rows[-1]["low"] if history_rows else None)
    )
    volume = (
        _safe_int(info.get("volume"))
        or _safe_int(info.get("regularMarketVolume"))
        or (history_rows[-1]["volume"] if history_rows else None)
    )

    valid_volumes = [r["volume"] for r in history_rows if r["volume"] is not None and r["volume"] > 0]
    avg_volume_30d = int(round(sum(valid_volumes) / len(valid_volumes))) if valid_volumes else None

    valid_closes = [r["close"] for r in history_rows if r["close"] is not None]
    change_30d_pct: float | None = None
    if len(valid_closes) >= 2 and valid_closes[0] != 0.0:
        change_30d_pct = ((valid_closes[-1] - valid_closes[0]) / valid_closes[0]) * 100.0

    valid_highs = [r["high"] for r in history_rows if r["high"] is not None]
    valid_lows = [r["low"] for r in history_rows if r["low"] is not None]
    high_30d = max(valid_highs) if valid_highs else None
    low_30d = min(valid_lows) if valid_lows else None

    currency = str(
        info.get("currency")
        or ("INR" if clean_symbol.endswith((".NS", ".BO")) else "USD")
    ).upper()
    exchange = str(
        info.get("exchange")
        or ("NSE" if clean_symbol.endswith(".NS") else "BSE" if clean_symbol.endswith(".BO") else "Unknown")
    )
    company_name = str(
        info.get("longName") or info.get("shortName") or clean_symbol
    ).strip()
    market_cap = _safe_float(info.get("marketCap"))

    # Fetch recent news defensively (news failure must never fail the whole quote)
    news_items: list[dict[str, str]] = []
    try:
        news_items = _extract_news_items(ticker.news, limit=5)
    except Exception:
        news_items = []

    fetched_at = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    data = MarketData(
        symbol=clean_symbol,
        company_name=company_name,
        currency=currency,
        exchange=exchange,
        current_price=current_price,
        previous_close=previous_close,
        day_change=day_change,
        day_change_pct=day_change_pct,
        day_high=day_high,
        day_low=day_low,
        volume=volume,
        avg_volume_30d=avg_volume_30d,
        market_cap=market_cap,
        change_30d_pct=change_30d_pct,
        high_30d=high_30d,
        low_30d=low_30d,
        history_30d=history_rows,
        news=news_items,
        fetched_at=fetched_at,
    )
    return MarketDataResult(ok=True, data=data)


def format_price(value: float | None, currency: str = "USD") -> str:
    """Format a price with currency symbol, or 'Unavailable' when missing."""
    if value is None:
        return "Unavailable"
    curr = (currency or "USD").upper()
    if curr == "INR":
        return f"₹{value:,.2f}"
    if curr == "USD":
        return f"${value:,.2f}"
    return f"{curr} {value:,.2f}"


def format_volume(value: int | None) -> str:
    """Format share volume in a readable form."""
    if value is None:
        return "Unavailable"
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:,}"


def format_market_cap(value: float | None, currency: str = "USD") -> str:
    """Format market cap compactly."""
    if value is None:
        return "Unavailable"
    symbol = "₹" if currency.upper() == "INR" else "$" if currency.upper() == "USD" else f"{currency.upper()} "
    if value >= 1_000_000_000_000:
        return f"{symbol}{value / 1_000_000_000_000:.2f}T"
    if value >= 1_000_000_000:
        return f"{symbol}{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{symbol}{value / 1_000_000:.2f}M"
    return f"{symbol}{value:,.0f}"


def format_market_context(
    result: MarketDataResult,
    detected: SymbolDetectionResult,
) -> str:
    """Format market data (or explicit unavailability notice) for the LLM prompt."""
    if not result.ok or result.data is None:
        reason = result.error_message or "No live market data could be retrieved."
        if detected.symbol:
            return (
                f"STATUS: LIVE MARKET DATA UNAVAILABLE for symbol '{detected.symbol}'.\n"
                f"REASON: {reason}\n"
                f"INSTRUCTION: Explicitly tell the user that live market data is unavailable. "
                f"Do NOT invent, estimate, or recall prices, percentages, volumes, or news."
            )
        return (
            "STATUS: NO SPECIFIC STOCK SYMBOL DETECTED.\n"
            f"NOTE: {reason}\n"
            "INSTRUCTION: Answer in plain language without inventing live prices or stats. "
            "If the user is asking about a specific stock, politely invite them to include its "
            "ticker (for example RELIANCE.NS, TCS.NS, or AAPL)."
        )

    d = result.data
    day_change_str = (
        f"{d.day_change:+.2f} ({d.day_change_pct:+.2f}%)"
        if d.day_change is not None and d.day_change_pct is not None
        else "Unavailable"
    )
    change_30d_str = f"{d.change_30d_pct:+.2f}%" if d.change_30d_pct is not None else "Unavailable"

    lines = [
        f"STATUS: LIVE DATA AVAILABLE (fetched {d.fetched_at} via Yahoo Finance / yfinance)",
        f"Symbol: {d.symbol} ({d.exchange})",
        f"Company: {d.company_name}",
        f"Currency: {d.currency}",
        f"Note on symbol detection: {detected.source}"
        + (f" (matched '{detected.matched_term}')" if detected.matched_term else ""),
        "",
        "LATEST SNAPSHOT:",
        f"- Current / Last Price: {format_price(d.current_price, d.currency)}",
        f"- Previous Close: {format_price(d.previous_close, d.currency)}",
        f"- Day Change: {day_change_str}",
        f"- Day Range: {format_price(d.day_low, d.currency)} to {format_price(d.day_high, d.currency)}",
        f"- Volume: {format_volume(d.volume)} (raw: {d.volume if d.volume is not None else 'Unavailable'})",
        f"- Avg Daily Volume (last 30d): {format_volume(d.avg_volume_30d)}",
        f"- Market Cap: {format_market_cap(d.market_cap, d.currency)}",
        f"- 30-Day Change: {change_30d_str}",
        f"- 30-Day Range: {format_price(d.low_30d, d.currency)} to {format_price(d.high_30d, d.currency)}",
        "",
        f"LAST 30 DAYS DAILY PRICE HISTORY ({len(d.history_30d)} trading sessions, oldest to newest):",
    ]

    if d.history_30d:
        lines.append("Date | Open | High | Low | Close | Volume")
        for row in d.history_30d:
            o = f"{row['open']:.2f}" if row["open"] is not None else "N/A"
            h = f"{row['high']:.2f}" if row["high"] is not None else "N/A"
            l = f"{row['low']:.2f}" if row["low"] is not None else "N/A"
            c = f"{row['close']:.2f}" if row["close"] is not None else "N/A"
            v = str(row["volume"]) if row["volume"] is not None else "N/A"
            lines.append(f"{row['date']} | {o} | {h} | {l} | {c} | {v}")
    else:
        lines.append("No daily history rows available.")

    lines.append("")
    lines.append("RECENT NEWS HEADLINES:")
    if d.news:
        for item in d.news:
            lines.append(
                f"- [{item['published_at']}] {item['title']} ({item['publisher']})"
            )
    else:
        lines.append("- No recent news headlines returned by provider.")

    return "\n".join(lines)


@dataclass
class HistoricalSeriesResult:
    """Result wrapper for multi-month daily closing price history."""

    ok: bool
    symbol: str
    company_name: str = ""
    currency: str = "USD"
    history_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    error_message: str | None = None


def fetch_price_history(symbol: str, period: str = "2y") -> HistoricalSeriesResult:
    """Fetch extended daily price history for forecasting and walk-forward backtests."""
    clean_symbol = (symbol or "").strip().upper()
    if not clean_symbol:
        return HistoricalSeriesResult(
            ok=False,
            symbol="",
            error_message="No stock symbol was provided.",
        )

    try:
        ticker = yf.Ticker(clean_symbol)
        hist = ticker.history(period=period, interval="1d", auto_adjust=False)
    except Exception as exc:
        err = _classify_fetch_error(exc, clean_symbol)
        return HistoricalSeriesResult(
            ok=False,
            symbol=clean_symbol,
            error_message=err.error_message,
        )

    if hist is None or hist.empty:
        return HistoricalSeriesResult(
            ok=False,
            symbol=clean_symbol,
            error_message=(
                f"No historical price data found for '{clean_symbol}'. "
                "For Indian stocks, try adding .NS (NSE) or .BO (BSE)."
            ),
        )

    rows: list[dict[str, Any]] = []
    for idx, row in hist.iterrows():
        close_val = _safe_float(row.get("Close"))
        if close_val is None or close_val <= 0:
            continue
        try:
            date_str = idx.date().isoformat()
        except Exception:
            continue
        rows.append(
            {
                "date": date_str,
                "open": _safe_float(row.get("Open")),
                "high": _safe_float(row.get("High")),
                "low": _safe_float(row.get("Low")),
                "close": close_val,
                "volume": _safe_int(row.get("Volume")),
            }
        )

    if not rows:
        return HistoricalSeriesResult(
            ok=False,
            symbol=clean_symbol,
            error_message=f"No valid daily closing prices returned for '{clean_symbol}'.",
        )

    info: dict[str, Any] = {}
    try:
        raw_info = ticker.info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception:
        pass

    currency = str(
        info.get("currency")
        or ("INR" if clean_symbol.endswith((".NS", ".BO")) else "USD")
    ).upper()
    company_name = str(
        info.get("longName") or info.get("shortName") or clean_symbol
    ).strip()

    return HistoricalSeriesResult(
        ok=True,
        symbol=clean_symbol,
        company_name=company_name,
        currency=currency,
        history_df=pd.DataFrame(rows),
    )


def fetch_fx_rate_to_inr(currency: str) -> tuple[float | None, str | None]:
    """Fetch live conversion rate from `currency` to INR using Yahoo Finance.

    Returns (rate, error_message). INR always returns (1.0, None).
    """
    curr = (currency or "INR").strip().upper()
    if curr == "INR":
        return 1.0, None

    pair = f"{curr}INR=X"
    try:
        ticker = yf.Ticker(pair)
        hist = ticker.history(period="5d", interval="1d", auto_adjust=False)
        if hist is not None and not hist.empty:
            closes = [
                _safe_float(val)
                for val in hist["Close"].tolist()
                if _safe_float(val) is not None and _safe_float(val) > 0
            ]
            if closes:
                return float(closes[-1]), None
        info = ticker.info if isinstance(ticker.info, dict) else {}
        rate = _safe_float(info.get("regularMarketPrice")) or _safe_float(info.get("previousClose"))
        if rate is not None and rate > 0:
            return float(rate), None
        return None, (
            f"Live FX rate for {curr} to INR ({pair}) is unavailable right now. "
            "Try an NSE/BSE INR stock (e.g. RELIANCE.NS, TCS.NS) or retry shortly."
        )
    except Exception as exc:
        return None, (
            f"Could not fetch live {curr}/INR exchange rate ({type(exc).__name__}). "
            "Paper trades require a live INR conversion rate for non-INR stocks."
        )
