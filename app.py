"""Streamlit interface for the educational AI Trading Assistant.

Includes:
1. Chat assistant (informational Q&A powered by Yahoo Finance & Claude)
2. Local paper trading simulator (virtual ₹1,00,000, mandatory order confirmation,
   holdings, P&L, trade history, JSON persistence, max trade amount, daily loss
   limit, and emergency stop button — NO real broker connection)
3. Upstox sandbox order ticket (official upstox-python-sdk with sandbox=True only,
   buy & sell order forms with mandatory Confirm dialog, full response history —
   NEVER connects to live trading)
4. Statistical 5-trading-day price forecast with likely range and walk-forward
   backtest compared against the "price stays the same" baseline (estimates only)
"""

from __future__ import annotations

from datetime import datetime
import os
from typing import Any, Final

import anthropic
from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from data import (
    HistoricalSeriesResult,
    MarketData,
    MarketDataResult,
    SymbolDetectionResult,
    detect_symbol,
    fetch_fx_rate_to_inr,
    fetch_market_data,
    fetch_price_history,
    format_market_cap,
    format_market_context,
    format_price,
    format_volume,
)
from forecast import (
    DEFAULT_METHOD,
    ESTIMATE_NOTICE,
    FORECAST_METHODS,
    BacktestResult,
    ForecastResult,
    backtest_forecast,
    forecast_next_5_days,
)
from paper_trading import (
    DEFAULT_PORTFOLIO_PATH,
    DEFAULT_STARTING_CASH,
    OrderPreview,
    PortfolioSnapshot,
    PortfolioState,
    compute_portfolio_snapshot,
    execute_order,
    format_inr,
    load_portfolio,
    preview_order,
    reset_portfolio,
    rollover_day_if_needed,
    set_trading_stopped,
    update_risk_settings,
)
from prompts import (
    DEFAULT_MODEL,
    DISCLAIMER,
    RISK_PROFILES,
    build_system_prompt,
    build_user_message,
    normalize_risk_level,
)
from upstox_sandbox import (
    APP_PASSWORD_ENV,
    ORDER_TYPES,
    PRESET_INSTRUMENTS,
    PRODUCT_OPTIONS,
    SANDBOX_TOKEN_ENV,
    SYMBOL_TO_INSTRUMENT_TOKEN,
    VALIDITY_OPTIONS,
    SandboxOrderRequest,
    SandboxOrderResult,
    get_app_password,
    get_sandbox_token,
    is_app_password_configured,
    is_sdk_installed,
    is_valid_sandbox_token,
    place_sandbox_order,
    validate_order_request,
    verify_app_password,
)

load_dotenv()

MAX_MEMORY_MESSAGES: Final[int] = 10
SAMPLE_QUESTIONS: Final[list[str]] = [
    "Why is Reliance down today?",
    "What are my options on TCS?",
    "How has AAPL moved over the last 30 days?",
    "What should I consider with NVDA right now?",
]
QUICK_SYMBOLS: Final[list[str]] = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "ITC.NS",
    "AAPL",
    "NVDA",
    "MSFT",
]
VIEW_OPTIONS: Final[list[str]] = ["chat", "paper", "sandbox", "forecast"]
VIEW_LABELS: Final[dict[str, str]] = {
    "chat": ":material/chat: Chat assistant",
    "paper": ":material/account_balance_wallet: Paper trading",
    "sandbox": ":material/science: Upstox sandbox",
    "forecast": ":material/monitoring: Price forecast",
}


# ---------------------------------------------------------------------------
# Cached market data helpers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=60, show_spinner=False)
def _cached_market_data(symbol: str) -> MarketDataResult:
    """Cache recent Yahoo Finance snapshots briefly to keep UI interactions snappy."""
    return fetch_market_data(symbol, days=30)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_fx_rate(currency: str) -> tuple[float | None, str | None]:
    """Cache FX conversion rate to INR for 5 minutes."""
    return fetch_fx_rate_to_inr(currency)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_price_history(symbol: str, period: str = "2y") -> HistoricalSeriesResult:
    """Cache multi-year daily price history for forecasting and backtesting."""
    return fetch_price_history(symbol, period=period)


def _fetch_live_prices_inr(symbols: list[str]) -> tuple[dict[str, float], dict[str, str]]:
    """Fetch current INR mark-to-market prices for a list of held symbols."""
    prices_inr: dict[str, float] = {}
    errors: dict[str, str] = {}
    fx_cache: dict[str, tuple[float | None, str | None]] = {}

    for sym in sorted(set(s.upper() for s in symbols if s)):
        result = _cached_market_data(sym)
        if not result.ok or result.data is None or result.data.current_price is None:
            errors[sym] = result.error_message or "Live price unavailable."
            continue

        curr = result.data.currency.upper()
        if curr not in fx_cache:
            fx_cache[curr] = _cached_fx_rate(curr)
        rate, fx_err = fx_cache[curr]
        if rate is None:
            errors[sym] = fx_err or f"FX rate unavailable for {curr}/INR."
            continue

        prices_inr[sym] = float(result.data.current_price) * float(rate)

    return prices_inr, errors


# ---------------------------------------------------------------------------
# Claude chat helpers
# ---------------------------------------------------------------------------


def _is_valid_api_key(api_key: str | None) -> bool:
    """Return True if an API key looks configured (not empty or example placeholder)."""
    if not api_key:
        return False
    cleaned = api_key.strip()
    if not cleaned:
        return False
    placeholders = ("your_anthropic_api_key_here", "your-api-key", "sk-ant-xxx")
    return cleaned.lower() not in placeholders


def build_api_messages(
    history: list[dict[str, Any]],
    current_user_message: str,
    max_messages: int = MAX_MEMORY_MESSAGES,
) -> list[dict[str, str]]:
    """Build Anthropic Messages API payload keeping at most the last `max_messages` turns."""
    prior_limit = max(0, max_messages - 1)
    recent_prior = [
        {"role": msg["role"], "content": str(msg["content"])}
        for msg in history
        if msg.get("role") in {"user", "assistant"}
        and not msg.get("is_error")
        and str(msg.get("content", "")).strip()
    ]
    recent_prior = [] if prior_limit == 0 else recent_prior[-prior_limit:]

    while recent_prior and recent_prior[0]["role"] != "user":
        recent_prior.pop(0)

    normalized: list[dict[str, str]] = []
    for msg in recent_prior:
        if normalized and normalized[-1]["role"] == msg["role"]:
            normalized[-1]["content"] += "\n\n" + msg["content"]
        else:
            normalized.append(msg)

    if normalized and normalized[-1]["role"] == "user":
        normalized[-1]["content"] += "\n\n" + current_user_message
    else:
        normalized.append({"role": "user", "content": current_user_message})

    return normalized


def call_claude(
    api_key: str,
    model: str,
    system_prompt: str,
    api_messages: list[dict[str, str]],
) -> tuple[str | None, str | None]:
    """Send a conversation to Anthropic Claude and return (reply_text, error_message)."""
    if not _is_valid_api_key(api_key):
        return None, (
            "Anthropic API key is not configured yet. Copy `.env.example` to `.env`, "
            "set `ANTHROPIC_API_KEY`, and restart the app to get AI explanations."
        )

    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=1200,
            system=system_prompt,
            messages=api_messages,
        )
        text_parts = [
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ]
        reply = "\n".join(text_parts).strip()
        if not reply:
            return None, "Claude returned an empty response. Please try asking again."
        return reply, None
    except anthropic.AuthenticationError:
        return None, (
            "Authentication failed with the Anthropic API. Please check that "
            "`ANTHROPIC_API_KEY` in your `.env` file is valid."
        )
    except anthropic.RateLimitError:
        return None, (
            "The Anthropic API rate limit was reached. Please wait a moment and try again."
        )
    except anthropic.APIConnectionError:
        return None, (
            "Could not reach the Anthropic API. Please check your internet connection and try again."
        )
    except anthropic.APIStatusError as exc:
        return None, (
            f"The Anthropic API returned an error (status {exc.status_code}). "
            "Please try again shortly or verify your `ANTHROPIC_MODEL` setting."
        )
    except Exception as exc:
        return None, f"Unexpected error contacting Claude ({type(exc).__name__}). Please try again."


# ---------------------------------------------------------------------------
# Dialogs (mandatory confirmations)
# ---------------------------------------------------------------------------


@st.dialog("Confirm paper order", width="medium")
def _confirm_order_dialog(preview: OrderPreview) -> None:
    """Ask the user to explicitly confirm every paper buy/sell order."""
    st.warning(
        "This uses virtual money from your ₹1,00,000 paper wallet. "
        "No real broker is connected and no real order will be placed.",
        title="Paper trade confirmation",
    )

    if preview.original_currency != "INR":
        price_label = (
            f"{format_inr(preview.price_inr)} "
            f"({format_price(preview.price_original, preview.original_currency)} "
            f"@ {preview.fx_rate:.4f} INR)"
        )
    else:
        price_label = format_inr(preview.price_inr)

    rows: dict[str, str] = {
        "Action": f"**{preview.side}** (virtual)",
        "Stock": f"**{preview.company_name}** (`{preview.symbol}`)",
        "Quantity": f"{preview.quantity} share(s)",
        "Execution price": price_label,
        "Order total": f"**{format_inr(preview.total_inr)}**",
        "Cash before → after": (
            f"{format_inr(preview.cash_before_inr)} → {format_inr(preview.cash_after_inr)}"
        ),
        "Shares held before → after": f"{preview.held_qty_before} → {preview.held_qty_after}",
    }
    if preview.side == "SELL" and preview.estimated_realized_pnl_inr is not None:
        rows["Estimated realized P&L"] = format_inr(preview.estimated_realized_pnl_inr, signed=True)

    st.table(
        rows,
        border="horizontal",
        alt="Summary of the paper order awaiting confirmation",
    )

    for warn in preview.warnings:
        st.info(warn)
    for err in preview.errors:
        st.error(err)

    col_confirm, col_cancel = st.columns(2)
    with col_confirm:
        if st.button(
            f"Confirm paper {preview.side}",
            type="primary",
            icon=":material/check_circle:",
            disabled=not preview.allowed,
            width="stretch",
            key="dialog_confirm_order_btn",
        ):
            portfolio: PortfolioState = st.session_state.portfolio
            live_prices: dict[str, float] = st.session_state.get("live_prices_inr", {})
            ok, _record, message = execute_order(
                state=portfolio,
                side=preview.side,
                symbol=preview.symbol,
                company_name=preview.company_name,
                quantity=preview.quantity,
                price_original=preview.price_original,
                original_currency=preview.original_currency,
                fx_rate=preview.fx_rate,
                live_prices_inr=live_prices,
                save_path=DEFAULT_PORTFOLIO_PATH,
            )
            if ok:
                st.session_state.paper_feedback = ("success", message)
            else:
                st.session_state.paper_feedback = ("error", message)
            st.rerun()
    with col_cancel:
        if st.button(
            "Cancel",
            type="secondary",
            width="stretch",
            key="dialog_cancel_order_btn",
        ):
            st.rerun()


@st.dialog("Reset paper account?", width="small")
def _confirm_reset_dialog() -> None:
    """Confirm resetting virtual balance, holdings, and trade history."""
    st.warning(
        "This will erase all saved paper holdings and trade history and reset your "
        "virtual cash back to ₹1,00,000.00.",
        title="Confirm reset",
    )
    keep_limits = st.checkbox(
        "Keep my current max trade amount and daily loss limit",
        value=True,
        key="reset_keep_limits_chk",
    )
    col_yes, col_no = st.columns(2)
    with col_yes:
        if st.button(
            "Reset to ₹1,00,000",
            type="primary",
            icon=":material/restart_alt:",
            width="stretch",
            key="dialog_confirm_reset_btn",
        ):
            st.session_state.portfolio = reset_portfolio(
                keep_limits=keep_limits,
                previous_state=st.session_state.portfolio,
                save_path=DEFAULT_PORTFOLIO_PATH,
            )
            st.session_state.paper_feedback = (
                "success",
                "Paper account reset to ₹1,00,000.00 cash with empty holdings and trade history.",
            )
            st.rerun()
    with col_no:
        if st.button("Cancel", type="secondary", width="stretch", key="dialog_cancel_reset_btn"):
            st.rerun()


@st.dialog("Resume paper trading?", width="small")
def _confirm_resume_dialog(daily_loss_breached: bool, daily_loss_used: float, limit: float) -> None:
    """Confirm clearing the Stop button, warning loudly if daily loss limit is still hit."""
    if daily_loss_breached:
        st.warning(
            f"Today's loss is {format_inr(daily_loss_used)}, which has reached your daily loss "
            f"limit of {format_inr(limit)}. Even after resuming, new BUY orders will stay "
            "blocked for today until tomorrow or until you raise the limit.",
            title="Daily loss limit reached",
        )
    else:
        st.write("Resume allowing paper BUY and SELL orders (each order still asks to confirm)?")

    col_yes, col_no = st.columns(2)
    with col_yes:
        if st.button(
            "Resume paper trading",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="dialog_confirm_resume_btn",
        ):
            set_trading_stopped(
                st.session_state.portfolio,
                stopped=False,
                save_path=DEFAULT_PORTFOLIO_PATH,
            )
            st.session_state.paper_feedback = ("success", "Paper trading resumed.")
            st.rerun()
    with col_no:
        if st.button("Keep stopped", type="secondary", width="stretch", key="dialog_keep_stopped_btn"):
            st.rerun()


@st.dialog("Confirm Upstox sandbox order", width="medium")
def _confirm_sandbox_order_dialog(order: SandboxOrderRequest) -> None:
    """Ask the user to explicitly press Confirm before placing a sandbox order."""
    req = order.normalized()
    st.warning(
        f"You are about to send a **{req.transaction_type}** order to the **Upstox Sandbox** "
        "(`sandbox=True`). This will **never** connect to live trading.",
        title="Upstox sandbox confirmation",
    )
    st.table(
        req.to_summary_rows(),
        border="horizontal",
        alt="Summary of the Upstox sandbox order awaiting confirmation",
    )
    errors = validate_order_request(req)
    for err in errors:
        st.error(err)

    col_confirm, col_cancel = st.columns(2)
    with col_confirm:
        if st.button(
            f"Confirm {req.transaction_type}",
            type="primary",
            icon=":material/check_circle:",
            disabled=bool(errors),
            width="stretch",
            key="sandbox_dialog_confirm_btn",
        ):
            with st.spinner("Sending order to Upstox Sandbox (sandbox=True)..."):
                result = place_sandbox_order(req)
            st.session_state.sandbox_order_responses.append(result)
            st.session_state.sandbox_latest_response = result
            st.rerun()
    with col_cancel:
        if st.button(
            "Cancel",
            type="secondary",
            width="stretch",
            key="sandbox_dialog_cancel_btn",
        ):
            st.rerun()


def _require_authentication() -> None:
    """Protect the entire app behind a password read from APP_PASSWORD."""
    expected_password = get_app_password()
    if not is_app_password_configured(expected_password):
        st.title("AI Trading Assistant — Locked")
        st.error(
            f"App password is not configured. Set `{APP_PASSWORD_ENV}` in your `.env` file "
            "(see `.env.example`) and restart Streamlit.",
            title="APP_PASSWORD required",
        )
        st.stop()

    if st.session_state.get("authenticated") is True:
        return

    _, center_col, _ = st.columns([1, 1.4, 1])
    with center_col:
        st.space("large")
        with st.container(border=True):
            st.title("AI Trading Assistant")
            st.caption("Enter the app password (`APP_PASSWORD`) to continue.")
            with st.form("app_login_form", clear_on_submit=True):
                entered = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter password",
                    key="app_login_password_input",
                )
                submitted = st.form_submit_button(
                    "Unlock app",
                    type="primary",
                    icon=":material/lock_open:",
                    width="stretch",
                )
            if submitted:
                if verify_app_password(entered, expected_password):
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Incorrect password. Please try again.")
    st.stop()


# ---------------------------------------------------------------------------
# Navigation callbacks
# ---------------------------------------------------------------------------


def _jump_to_paper_trade(symbol: str) -> None:
    """Navigate to Paper trading and prefill symbol without auto-placing any order."""
    st.session_state.paper_symbol_input = symbol.upper()
    st.session_state.paper_quick_pick = "(custom)"
    st.session_state.active_view = "paper"


def _jump_to_sandbox(symbol: str) -> None:
    """Navigate to Upstox sandbox and prefill instrument token without placing any order."""
    sym_upper = symbol.upper()
    token = SYMBOL_TO_INSTRUMENT_TOKEN.get(sym_upper)
    if token:
        st.session_state.sandbox_buy_token_input = token
        st.session_state.sandbox_sell_token_input = token
        st.session_state.sandbox_buy_preset = "(custom)"
        st.session_state.sandbox_sell_preset = "(custom)"
    st.session_state.active_view = "sandbox"


def _jump_to_forecast(symbol: str) -> None:
    """Navigate to Price forecast and prefill symbol."""
    st.session_state.forecast_symbol_input = symbol.upper()
    st.session_state.active_view = "forecast"


def _activate_emergency_stop() -> None:
    """Immediately engage the stop button and persist it to disk."""
    set_trading_stopped(
        st.session_state.portfolio,
        stopped=True,
        reason="Stopped manually by user",
        save_path=DEFAULT_PORTFOLIO_PATH,
    )
    st.session_state.paper_feedback = (
        "warning",
        "Emergency Stop activated. All paper BUY and SELL orders are blocked until you resume.",
    )


# ---------------------------------------------------------------------------
# Shared UI components
# ---------------------------------------------------------------------------


def _render_snapshot_card(data: MarketData) -> None:
    """Render a compact live market snapshot card inside a chat turn."""
    col1, col2, col3, col4 = st.columns(4)
    delta_str = (
        f"{data.day_change:+.2f} ({data.day_change_pct:+.2f}%)"
        if data.day_change is not None and data.day_change_pct is not None
        else None
    )
    col1.metric(
        label=f"{data.symbol} price",
        value=format_price(data.current_price, data.currency),
        delta=delta_str,
        height="stretch",
    )
    col2.metric(
        label="30-day change",
        value=f"{data.change_30d_pct:+.2f}%" if data.change_30d_pct is not None else "Unavailable",
        height="stretch",
    )
    col3.metric(
        label="Volume",
        value=format_volume(data.volume),
        delta=f"Avg {format_volume(data.avg_volume_30d)}" if data.avg_volume_30d is not None else None,
        delta_color="off",
        height="stretch",
    )
    col4.metric(
        label="Market cap",
        value=format_market_cap(data.market_cap, data.currency),
        height="stretch",
    )


def _render_sidebar_snapshot(result: MarketDataResult | None) -> None:
    """Show the latest fetched stock chart and stats in the sidebar."""
    if not result:
        return
    st.divider()
    st.subheader("Latest stock snapshot")
    if not result.ok or result.data is None:
        st.caption(result.error_message or "Live market data unavailable.")
        return

    d = result.data
    st.markdown(f"**{d.company_name}** (`{d.symbol}`)")
    delta_str = (
        f"{d.day_change:+.2f} ({d.day_change_pct:+.2f}%)"
        if d.day_change is not None and d.day_change_pct is not None
        else None
    )
    st.metric(
        label=f"Price ({d.exchange})",
        value=format_price(d.current_price, d.currency),
        delta=delta_str,
    )
    st.caption(
        f"30D range: {format_price(d.low_30d, d.currency)} – {format_price(d.high_30d, d.currency)}  \n"
        f"Updated: {d.fetched_at}"
    )

    if d.history_30d:
        chart_df = pd.DataFrame(d.history_30d)[["date", "close"]].dropna()
        if not chart_df.empty:
            st.echarts_chart(
                {
                    "grid": {"left": 8, "right": 8, "top": 12, "bottom": 24, "containLabel": True},
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
                    "yAxis": {"type": "value", "scale": True},
                    "series": [
                        {
                            "type": "line",
                            "name": "Close",
                            "showSymbol": False,
                            "encode": {"x": "date", "y": "close"},
                        }
                    ],
                },
                height=160,
                alt=f"30-day closing price trend for {d.symbol}",
            )


def _render_sidebar(snapshot: PortfolioSnapshot, api_key: str, model: str) -> str:
    """Render sidebar with emergency stop, risk limits, wallet summary, and chat controls."""
    portfolio: PortfolioState = st.session_state.portfolio

    with st.sidebar:
        st.header("Safety controls")
        if portfolio.trading_stopped:
            st.error(
                f"Stopped ({portfolio.stopped_reason or 'manual'})."
                + (f" At {portfolio.stopped_at}." if portfolio.stopped_at else ""),
                title="Trading stopped",
            )
            st.button(
                "Resume paper trading",
                icon=":material/play_arrow:",
                type="secondary",
                width="stretch",
                key="sidebar_resume_btn",
                on_click=_confirm_resume_dialog,
                args=(
                    snapshot.daily_loss_limit_breached,
                    snapshot.daily_loss_used_inr,
                    snapshot.daily_loss_limit_inr,
                ),
            )
        else:
            st.button(
                "STOP trading",
                icon=":material/stop_circle:",
                type="primary",
                width="stretch",
                key="sidebar_stop_btn",
                on_click=_activate_emergency_stop,
            )
            st.caption("Blocks all paper BUY and SELL orders immediately until resumed.")

        with st.container(border=True):
            st.markdown(f"**Virtual wallet** (`{DEFAULT_PORTFOLIO_PATH.name}`)")
            st.caption(
                f"Cash: **{format_inr(snapshot.cash_inr)}**  \n"
                f"Portfolio value: **{format_inr(snapshot.total_equity_inr)}**  \n"
                f"Total P&L: **{format_inr(snapshot.total_pnl_inr, signed=True)}** "
                f"({snapshot.total_pnl_pct:+.2f}%)  \n"
                f"Daily loss used: **{format_inr(snapshot.daily_loss_used_inr)}** / "
                f"{format_inr(snapshot.daily_loss_limit_inr)}"
            )

        with st.expander("Edit trade & loss limits", icon=":material/tune:"):
            with st.form("risk_limits_form"):
                max_trade_val = st.number_input(
                    "Maximum amount per trade (₹)",
                    min_value=100.0,
                    max_value=1_000_000.0,
                    value=float(portfolio.max_trade_amount_inr),
                    step=1_000.0,
                    help="Caps the total INR value of any single paper BUY or SELL order.",
                )
                daily_loss_val = st.number_input(
                    "Daily loss limit (₹)",
                    min_value=100.0,
                    max_value=1_000_000.0,
                    value=float(portfolio.daily_loss_limit_inr),
                    step=500.0,
                    help="When today's combined loss hits this limit, new BUY orders are blocked.",
                )
                if st.form_submit_button("Save limits", type="primary", width="stretch"):
                    ok, msg = update_risk_settings(
                        portfolio,
                        max_trade_amount_inr=max_trade_val,
                        daily_loss_limit_inr=daily_loss_val,
                        save_path=DEFAULT_PORTFOLIO_PATH,
                    )
                    st.session_state.paper_feedback = ("success" if ok else "error", msg)
                    st.rerun()

        st.divider()
        st.subheader("Chat settings")
        risk_level = st.radio(
            "Risk level",
            options=["low", "medium", "high"],
            index=1,
            format_func=lambda key: RISK_PROFILES[key]["label"],
            help="Adjusts how cautious or active the chat assistant's options are.",
        )
        risk_level = normalize_risk_level(risk_level)
        st.caption(RISK_PROFILES[risk_level]["summary"])

        memory_count = min(len(st.session_state.messages), MAX_MEMORY_MESSAGES)
        st.caption(f"Memory window: **{memory_count} / {MAX_MEMORY_MESSAGES}** recent messages")

        if _is_valid_api_key(api_key):
            st.success(f"Anthropic API key loaded (`{model}`)")
        else:
            st.error(
                "Missing `ANTHROPIC_API_KEY`. Copy `.env.example` to `.env`, add your key, "
                "and restart Streamlit."
            )

        sandbox_token = get_sandbox_token()
        if is_valid_sandbox_token(sandbox_token):
            st.success(f"Upstox sandbox token loaded (`sandbox=True`)")
        else:
            st.warning(f"Missing `{SANDBOX_TOKEN_ENV}` for Upstox sandbox orders.")

        if st.button(
            "Lock app",
            type="secondary",
            icon=":material/lock:",
            width="stretch",
            key="sidebar_lock_app_btn",
        ):
            st.session_state.authenticated = False
            st.rerun()

        if st.session_state.active_view == "chat":
            st.divider()
            st.subheader("Try a sample question")
            for idx, sample in enumerate(SAMPLE_QUESTIONS):
                if st.button(sample, key=f"sample_{idx}", width="stretch"):
                    st.session_state.pending_prompt = sample

            if st.button(
                "Clear chat",
                type="secondary",
                icon=":material/delete_sweep:",
                width="stretch",
            ):
                st.session_state.messages = []
                st.session_state.last_symbol = None
                st.session_state.last_market_data = None
                st.session_state.pending_prompt = None
                st.rerun()

        _render_sidebar_snapshot(st.session_state.last_market_data)

    return risk_level


# ---------------------------------------------------------------------------
# View 1: Chat assistant
# ---------------------------------------------------------------------------


def _process_user_prompt(user_question: str, risk_level: str, api_key: str, model: str) -> None:
    """Detect stock symbol, fetch live market data, call Claude, and update session state."""
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": user_question})

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Detecting stock symbol and fetching live market data..."):
            detected: SymbolDetectionResult = detect_symbol(
                user_question,
                fallback_symbol=st.session_state.last_symbol,
                allow_online_search=True,
            )

            if detected.symbol:
                market_result = fetch_market_data(detected.symbol, days=30)
                if market_result.ok and market_result.data is not None:
                    st.session_state.last_symbol = market_result.data.symbol
                st.session_state.last_market_data = market_result
            else:
                market_result = MarketDataResult(
                    ok=False,
                    error_code="no_symbol",
                    error_message=(
                        "No stock symbol was detected in your message. "
                        "Mention a stock name or ticker (for example RELIANCE.NS, TCS.NS, or AAPL) "
                        "for live market data."
                    ),
                )

        meta: dict[str, Any] = {"symbol": detected.symbol, "market_ok": market_result.ok}
        if market_result.ok and market_result.data is not None:
            meta["company_name"] = market_result.data.company_name
            meta["snapshot"] = market_result.data
            _render_snapshot_card(market_result.data)
            with st.expander(
                f"Live data passed to Claude ({market_result.data.symbol} • "
                f"{len(market_result.data.history_30d)} sessions • "
                f"{len(market_result.data.news)} news items)"
            ):
                if market_result.data.news:
                    st.markdown("**Recent headlines:**")
                    for item in market_result.data.news:
                        st.markdown(
                            f"- [{item['published_at']}] {item['title']} *({item['publisher']})*"
                        )
                else:
                    st.caption("No recent headlines returned by Yahoo Finance.")
        else:
            st.warning(
                market_result.error_message
                or "Live market data is currently unavailable. No prices will be invented."
            )

        market_context = format_market_context(market_result, detected)
        system_prompt = build_system_prompt(risk_level)
        user_payload = build_user_message(user_question, market_context)
        api_messages = build_api_messages(
            prior_history, user_payload, max_messages=MAX_MEMORY_MESSAGES
        )

        with st.spinner("Analyzing options with Claude..."):
            reply_text, api_error = call_claude(
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                api_messages=api_messages,
            )

        if api_error:
            fallback_msg = (
                "**Live data check:** "
                + (
                    f"Fetched live data for **{market_result.data.symbol}** "
                    f"({format_price(market_result.data.current_price, market_result.data.currency)})."
                    if market_result.ok and market_result.data is not None
                    else (market_result.error_message or "Live market data unavailable.")
                )
                + f"\n\n**Assistant error:** {api_error}"
            )
            st.error(api_error)
            st.session_state.messages.append(
                {"role": "assistant", "content": fallback_msg, "is_error": True, "meta": meta}
            )
        else:
            st.markdown(reply_text)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply_text, "meta": meta}
            )


def _render_chat_view(risk_level: str, api_key: str, model: str) -> None:
    """Render the educational stock Q&A chat interface."""
    if not st.session_state.messages:
        st.info(
            "Ask about an Indian stock (like **Reliance**, **TCS**, **RELIANCE.NS**, **INFY.NS**) "
            "or a US stock (like **AAPL**, **NVDA**, **Tesla**). Every reply includes:\n"
            "1. A plain-language explanation of what is happening\n"
            "2. Two or three trading options tailored to your risk level\n"
            "3. The main risk of each option"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            meta = message.get("meta") or {}
            snapshot = meta.get("snapshot")
            if isinstance(snapshot, MarketData):
                _render_snapshot_card(snapshot)
            if message.get("is_error"):
                st.error(message["content"])
            else:
                st.markdown(message["content"])

    # Quick handoff buttons for the most recently discussed stock
    last_sym = st.session_state.last_symbol
    if last_sym:
        with st.container(horizontal=True):
            st.button(
                f"Paper trade {last_sym}",
                icon=":material/shopping_cart:",
                key="chat_jump_paper",
                on_click=_jump_to_paper_trade,
                args=(last_sym,),
            )
            if last_sym.upper() in SYMBOL_TO_INSTRUMENT_TOKEN:
                st.button(
                    f"Sandbox order {last_sym}",
                    icon=":material/science:",
                    key="chat_jump_sandbox",
                    on_click=_jump_to_sandbox,
                    args=(last_sym,),
                )
            st.button(
                f"Forecast {last_sym}",
                icon=":material/monitoring:",
                key="chat_jump_forecast",
                on_click=_jump_to_forecast,
                args=(last_sym,),
            )

    chat_prompt = st.chat_input(
        "Ask about a stock (e.g., Why is Reliance down today? or What are my options on TCS?)"
    )
    active_prompt = chat_prompt or st.session_state.pending_prompt
    if active_prompt:
        st.session_state.pending_prompt = None
        _process_user_prompt(active_prompt, risk_level=risk_level, api_key=api_key, model=model)
        st.rerun()


# ---------------------------------------------------------------------------
# View 2: Paper trading simulator
# ---------------------------------------------------------------------------


def _render_paper_trading_view(
    snapshot: PortfolioSnapshot,
    price_errors: dict[str, str],
) -> None:
    """Render virtual ₹1,00,000 paper trading ticket, holdings, P&L, and history."""
    portfolio: PortfolioState = st.session_state.portfolio

    st.info(
        "All buys and sells use **virtual money** (starting balance ₹1,00,000.00) and are saved "
        "locally on your computer. Every order asks you to confirm first. **No real broker is connected.**",
        title="Paper trading mode (virtual money only)",
    )

    feedback = st.session_state.pop("paper_feedback", None)
    if feedback:
        level, msg = feedback
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    if snapshot.daily_loss_limit_breached:
        st.error(
            f"Today's loss is {format_inr(snapshot.daily_loss_used_inr)}, reaching your "
            f"daily loss limit of {format_inr(snapshot.daily_loss_limit_inr)}. "
            "New BUY orders are blocked for today (selling to reduce risk remains available "
            "unless the Stop button is active).",
            title="Daily loss limit reached",
        )

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Portfolio value",
        format_inr(snapshot.total_equity_inr),
        delta=f"{snapshot.total_pnl_pct:+.2f}% vs ₹1,00,000",
        height="stretch",
    )
    c2.metric(
        "Available cash",
        format_inr(snapshot.cash_inr),
        delta=f"Invested {format_inr(snapshot.invested_cost_inr)}",
        delta_color="off",
        height="stretch",
    )
    c3.metric(
        "Total P&L",
        format_inr(snapshot.total_pnl_inr, signed=True),
        delta=(
            f"Realized {format_inr(snapshot.realized_pnl_inr, signed=True)} • "
            f"Unreal. {format_inr(snapshot.unrealized_pnl_inr, signed=True)}"
        ),
        delta_color="off",
        height="stretch",
    )
    c4.metric(
        "Today's P&L",
        format_inr(snapshot.today_pnl_inr, signed=True),
        delta=(
            "LIMIT HIT"
            if snapshot.daily_loss_limit_breached
            else f"Loss used {format_inr(snapshot.daily_loss_used_inr)} / "
            f"{format_inr(snapshot.daily_loss_limit_inr)}"
        ),
        delta_color="inverse" if snapshot.daily_loss_limit_breached else "off",
        height="stretch",
    )

    # Guardrail status bar
    loss_ratio = (
        min(1.0, snapshot.daily_loss_used_inr / snapshot.daily_loss_limit_inr)
        if snapshot.daily_loss_limit_inr > 0
        else 1.0
    )
    st.progress(
        loss_ratio,
        text=(
            f"Daily loss limit usage: {format_inr(snapshot.daily_loss_used_inr)} / "
            f"{format_inr(snapshot.daily_loss_limit_inr)} ({loss_ratio * 100:.0f}%)  •  "
            f"Max per trade: {format_inr(portfolio.max_trade_amount_inr)}  •  "
            f"Status: {'STOPPED' if portfolio.trading_stopped else 'ACTIVE'}"
        ),
    )

    st.space("small")

    # Order ticket card
    with st.card("Place a paper order", icon=":material/shopping_cart:"):
        ticket_col1, ticket_col2 = st.columns([3, 2], vertical_alignment="top")
        with ticket_col1:
            sym_row_1, sym_row_2, sym_row_3 = st.columns([2, 2, 1], vertical_alignment="bottom")
            with sym_row_1:
                raw_symbol = st.text_input(
                    "Stock symbol (Yahoo Finance ticker)",
                    key="paper_symbol_input",
                    help="Use .NS for NSE (e.g. RELIANCE.NS, TCS.NS), .BO for BSE, or US tickers like AAPL.",
                )
            with sym_row_2:
                held_and_quick = list(dict.fromkeys(list(portfolio.holdings.keys()) + QUICK_SYMBOLS))
                picked = st.selectbox(
                    "Or pick a symbol",
                    options=["(custom)"] + held_and_quick,
                    key="paper_quick_pick",
                )
            with sym_row_3:
                refresh_quote = st.button(
                    "Refresh",
                    icon=":material/refresh:",
                    width="stretch",
                    key="paper_refresh_quote_btn",
                )
            if refresh_quote:
                _cached_market_data.clear()
                _cached_fx_rate.clear()
                st.rerun()

            active_symbol = (
                picked.upper()
                if picked and picked != "(custom)"
                else (raw_symbol or "").strip().upper()
            )
            if not active_symbol:
                active_symbol = "RELIANCE.NS"

            side = st.segmented_control(
                "Order action",
                options=["BUY", "SELL"],
                selection_mode="single",
                required=True,
                key="paper_order_side",
            )
            quantity = st.number_input(
                "Quantity (whole shares)",
                min_value=1,
                max_value=100_000,
                value=1,
                step=1,
                key="paper_order_qty",
            )

        quote_result = _cached_market_data(active_symbol)
        fx_rate: float | None = None
        fx_error: str | None = None
        price_original = 0.0
        currency = "INR"
        company_name = active_symbol

        if quote_result.ok and quote_result.data is not None and quote_result.data.current_price:
            d = quote_result.data
            price_original = float(d.current_price)
            currency = d.currency.upper()
            company_name = d.company_name
            fx_rate, fx_error = _cached_fx_rate(currency)

        with ticket_col2:
            if not quote_result.ok or quote_result.data is None or not price_original:
                st.error(
                    quote_result.error_message
                    or f"Live price unavailable for '{active_symbol}'. Cannot place a paper order without a live price."
                )
                order_preview = None
            elif fx_rate is None:
                st.error(fx_error or f"Live {currency}/INR rate unavailable.")
                order_preview = None
            else:
                price_inr = price_original * fx_rate
                day_delta = (
                    f"{quote_result.data.day_change:+.2f} ({quote_result.data.day_change_pct:+.2f}%)"
                    if quote_result.data.day_change is not None
                    and quote_result.data.day_change_pct is not None
                    else None
                )
                st.metric(
                    label=f"{company_name} ({active_symbol})",
                    value=format_inr(price_inr),
                    delta=day_delta,
                )
                if currency != "INR":
                    st.caption(
                        f"Quote: {format_price(price_original, currency)} "
                        f"• FX: 1 {currency} = {fx_rate:.4f} INR"
                    )
                order_preview = preview_order(
                    state=portfolio,
                    side=str(side or "BUY"),
                    symbol=active_symbol,
                    company_name=company_name,
                    quantity=int(quantity),
                    price_original=price_original,
                    original_currency=currency,
                    fx_rate=fx_rate,
                    live_prices_inr=st.session_state.get("live_prices_inr", {}),
                )
                st.caption(
                    f"Order total: **{format_inr(order_preview.total_inr)}**  \n"
                    f"Max allowed shares right now: **{order_preview.max_allowed_shares}**  \n"
                    f"Shares currently held: **{order_preview.held_qty_before}**"
                )
                if order_preview.side == "SELL" and order_preview.estimated_realized_pnl_inr is not None:
                    st.caption(
                        f"Estimated realized P&L: "
                        f"**{format_inr(order_preview.estimated_realized_pnl_inr, signed=True)}**"
                    )

        if order_preview is not None:
            for warn in order_preview.warnings:
                st.info(warn)
            for err in order_preview.errors:
                st.error(err)

            if st.button(
                f"Review & confirm paper {order_preview.side}",
                type="primary",
                icon=":material/fact_check:",
                disabled=not order_preview.allowed,
                key="open_order_confirm_btn",
            ):
                _confirm_order_dialog(order_preview)

    # Holdings & refresh
    st.space("small")
    h_col, r_col = st.columns([4, 1], vertical_alignment="center")
    with h_col:
        st.subheader("Holdings")
    with r_col:
        if st.button(
            "Refresh prices",
            icon=":material/refresh:",
            width="stretch",
            key="holdings_refresh_btn",
        ):
            _cached_market_data.clear()
            _cached_fx_rate.clear()
            st.rerun()

    if price_errors:
        failed_list = ", ".join(sorted(price_errors.keys()))
        st.warning(
            f"Could not refresh live prices for: {failed_list}. Showing last saved prices for those holdings."
        )

    if snapshot.holdings:
        holdings_df = pd.DataFrame(
            [
                {
                    "Symbol": h.symbol,
                    "Company": h.company_name,
                    "Qty": h.quantity,
                    "Avg cost (₹)": h.avg_cost_inr,
                    "Current price (₹)": h.current_price_inr,
                    "Market value (₹)": h.market_value_inr,
                    "Unrealized P&L (₹)": h.unrealized_pnl_inr,
                    "Unrealized P&L (%)": h.unrealized_pnl_pct,
                    "Price source": "Saved (stale)" if h.price_is_stale else "Live",
                }
                for h in snapshot.holdings
            ]
        )
        st.dataframe(
            holdings_df,
            hide_index=True,
            column_config={
                "Qty": st.column_config.NumberColumn(format="%d"),
                "Avg cost (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Current price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Market value (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Unrealized P&L (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Unrealized P&L (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
            alt="Current paper trading holdings with average cost, live value, and unrealized profit or loss",
        )
    else:
        st.info("No open paper holdings yet. Place a confirmed paper BUY order above to start.")

    # Trade history
    st.subheader("Trade history")
    if portfolio.trades:
        history_rows = [
            {
                "Timestamp": t.timestamp,
                "ID": t.trade_id,
                "Side": t.side,
                "Symbol": t.symbol,
                "Qty": t.quantity,
                "Price (₹)": t.price_inr,
                "Original": f"{t.price_original:.2f} {t.original_currency}"
                if t.original_currency != "INR"
                else "INR",
                "Total (₹)": t.total_inr,
                "Realized P&L (₹)": t.realized_pnl_inr,
                "Cash after (₹)": t.cash_after_inr,
            }
            for t in reversed(portfolio.trades)
        ]
        history_df = pd.DataFrame(history_rows)
        st.dataframe(
            history_df,
            hide_index=True,
            column_config={
                "Qty": st.column_config.NumberColumn(format="%d"),
                "Price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Total (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Realized P&L (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Cash after (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            },
            alt="Chronological paper trade history with prices, totals, realized profit or loss, and cash balance",
        )
        csv_bytes = history_df.to_csv(index=False).encode("utf-8")
        with st.container(horizontal=True):
            st.download_button(
                "Download trade history (CSV)",
                data=csv_bytes,
                file_name=f"paper_trades_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                icon=":material/download:",
            )
            st.button(
                "Reset paper account",
                icon=":material/restart_alt:",
                type="secondary",
                key="open_reset_dialog_btn",
                on_click=_confirm_reset_dialog,
            )
    else:
        st.caption("No paper trades executed yet.")
        st.button(
            "Reset paper account",
            icon=":material/restart_alt:",
            type="secondary",
            key="open_reset_dialog_empty_btn",
            on_click=_confirm_reset_dialog,
        )

    st.caption(
        f"Saved locally to `{DEFAULT_PORTFOLIO_PATH.name}` (last updated {portfolio.updated_at}). "
        f"Starting virtual balance: {format_inr(DEFAULT_STARTING_CASH)}."
    )


# ---------------------------------------------------------------------------
# View 3: Upstox Sandbox (sandbox=True only — never live trading)
# ---------------------------------------------------------------------------


def _render_sandbox_order_form(side: str, key_prefix: str, ready_to_submit: bool) -> None:
    """Render a BUY or SELL Upstox Sandbox order form that opens a Confirm dialog."""
    side_upper = side.upper()
    preset_labels = ["(custom)"] + list(PRESET_INSTRUMENTS.keys())
    preset_key = f"{key_prefix}_preset"
    token_key = f"{key_prefix}_token_input"

    with st.container(border=True):
        st.subheader(f"{side_upper} order (Sandbox)")
        preset_choice = st.selectbox(
            "Select NSE stock preset",
            options=preset_labels,
            key=preset_key,
        )
        custom_token = st.text_input(
            "Or enter custom instrument token",
            key=token_key,
            disabled=(preset_choice != "(custom)"),
            help="Upstox format: EXCHANGE_SEGMENT|KEY, e.g. NSE_EQ|INE002A01018.",
        )
        instrument_token = (
            PRESET_INSTRUMENTS[preset_choice]
            if preset_choice in PRESET_INSTRUMENTS
            else (custom_token or "").strip()
        )
        st.caption(f"Instrument token: `{instrument_token or 'not set'}`")

        with st.form(f"{key_prefix}_order_form"):
            row1_col1, row1_col2 = st.columns(2)
            with row1_col1:
                quantity = st.number_input(
                    "Quantity",
                    min_value=1,
                    max_value=100_000,
                    value=1,
                    step=1,
                    key=f"{key_prefix}_qty",
                )
            with row1_col2:
                product = st.selectbox(
                    "Product",
                    options=list(PRODUCT_OPTIONS.keys()),
                    format_func=lambda k: PRODUCT_OPTIONS[k],
                    key=f"{key_prefix}_product",
                )

            row2_col1, row2_col2 = st.columns(2)
            with row2_col1:
                order_type = st.selectbox(
                    "Order type",
                    options=list(ORDER_TYPES),
                    key=f"{key_prefix}_order_type",
                )
            with row2_col2:
                validity = st.selectbox(
                    "Validity",
                    options=list(VALIDITY_OPTIONS),
                    key=f"{key_prefix}_validity",
                )

            row3_col1, row3_col2 = st.columns(2)
            with row3_col1:
                price = st.number_input(
                    "Limit price (₹)",
                    min_value=0.0,
                    value=0.0,
                    step=0.05,
                    format="%.2f",
                    help="Used for LIMIT and SL orders. Sent as 0.00 for MARKET / SL-M.",
                    key=f"{key_prefix}_price",
                )
            with row3_col2:
                trigger_price = st.number_input(
                    "Trigger price (₹)",
                    min_value=0.0,
                    value=0.0,
                    step=0.05,
                    format="%.2f",
                    help="Used for SL and SL-M orders. Sent as 0.00 otherwise.",
                    key=f"{key_prefix}_trigger_price",
                )

            row4_col1, row4_col2 = st.columns(2)
            with row4_col1:
                disclosed_qty = st.number_input(
                    "Disclosed quantity",
                    min_value=0,
                    max_value=100_000,
                    value=0,
                    step=1,
                    key=f"{key_prefix}_disclosed_qty",
                )
            with row4_col2:
                tag = st.text_input(
                    "Order tag (optional)",
                    value=f"chat_{side_upper.lower()}",
                    max_chars=20,
                    key=f"{key_prefix}_tag",
                )

            is_amo = st.checkbox(
                "After-market order (AMO)",
                value=False,
                key=f"{key_prefix}_is_amo",
            )

            review_clicked = st.form_submit_button(
                f"Review {side_upper} order",
                type="primary" if side_upper == "BUY" else "secondary",
                icon=":material/fact_check:",
                width="stretch",
                disabled=not ready_to_submit,
            )

        if review_clicked:
            order_req = SandboxOrderRequest(
                transaction_type=side_upper,
                instrument_token=instrument_token,
                quantity=int(quantity),
                product=str(product),
                order_type=str(order_type),
                validity=str(validity),
                price=float(price),
                trigger_price=float(trigger_price),
                disclosed_quantity=int(disclosed_qty),
                is_amo=bool(is_amo),
                tag=str(tag),
            )
            errors = validate_order_request(order_req)
            if errors:
                for err in errors:
                    st.error(err)
            else:
                _confirm_sandbox_order_dialog(order_req)


def _render_sandbox_response_body(result: SandboxOrderResult) -> None:
    """Render a single Upstox Sandbox order result and its full API response."""
    if result.ok:
        st.success(result.message)
    else:
        detail = f" — {result.error_detail}" if result.error_detail else ""
        st.error(f"{result.message}{detail}")

    req = result.request
    st.caption(
        f"Time: **{result.timestamp}**  •  Environment: **sandbox=True**  •  "
        f"{req.get('transaction_type', '')} **{req.get('quantity', '')}** × "
        f"`{req.get('instrument_token', '')}` ({req.get('order_type', '')}, "
        f"{req.get('product', '')}, {req.get('validity', '')})"
    )
    if result.response_data is not None:
        st.markdown("**Order API response:**")
        if isinstance(result.response_data, (dict, list)):
            st.json(result.response_data)
        else:
            st.code(str(result.response_data))
    else:
        st.caption("No response payload returned.")


def _render_sandbox_view() -> None:
    """Render the Upstox Sandbox buy/sell order forms and full response history."""
    st.info(
        "Connected exclusively to the **Upstox Sandbox** using the official "
        "`upstox-python-sdk` with `Configuration(sandbox=True)`. "
        "Every order opens a confirmation dialog and is sent **only after you press Confirm**. "
        "**Never connects to live trading.**",
        title="Upstox Sandbox mode (sandbox=True)",
    )

    sdk_ok = is_sdk_installed()
    token_ok = is_valid_sandbox_token(get_sandbox_token())

    s1, s2, s3 = st.columns(3)
    s1.metric("Environment", "SANDBOX", delta="sandbox=True enforced", delta_color="off")
    s2.metric(
        "upstox-python-sdk",
        "Installed" if sdk_ok else "Missing",
        delta="Ready" if sdk_ok else "Run pip install -r requirements.txt",
        delta_color="normal" if sdk_ok else "inverse",
    )
    s3.metric(
        SANDBOX_TOKEN_ENV,
        "Configured" if token_ok else "Not set",
        delta="Loaded from env" if token_ok else "Add to .env",
        delta_color="normal" if token_ok else "inverse",
    )

    if not sdk_ok:
        st.error(
            "`upstox-python-sdk` is not installed in this Python environment. "
            "Install dependencies with `pip install -r requirements.txt` and restart Streamlit."
        )
    if not token_ok:
        st.warning(
            f"`{SANDBOX_TOKEN_ENV}` is missing or still a placeholder. "
            "Add your Upstox **Sandbox** access token to `.env` (never use a live token) "
            "and restart Streamlit."
        )

    ready = sdk_ok and token_ok

    buy_col, sell_col = st.columns(2, vertical_alignment="top")
    with buy_col:
        _render_sandbox_order_form("BUY", "sandbox_buy", ready_to_submit=ready)
    with sell_col:
        _render_sandbox_order_form("SELL", "sandbox_sell", ready_to_submit=ready)

    st.divider()
    header_col, clear_col = st.columns([4, 1], vertical_alignment="center")
    with header_col:
        st.subheader("Order responses")
    responses: list[SandboxOrderResult] = st.session_state.sandbox_order_responses
    with clear_col:
        if responses and st.button(
            "Clear log",
            icon=":material/delete_sweep:",
            type="secondary",
            width="stretch",
            key="sandbox_clear_responses_btn",
        ):
            st.session_state.sandbox_order_responses = []
            st.session_state.sandbox_latest_response = None
            st.rerun()

    if not responses:
        st.caption(
            "No sandbox orders submitted yet in this session. "
            "Fill in a BUY or SELL form above, review it, and press **Confirm** to see the response here."
        )
        return

    latest: SandboxOrderResult = responses[-1]
    with st.container(border=True):
        st.markdown("#### Latest order response")
        _render_sandbox_response_body(latest)

    if len(responses) > 1:
        st.markdown(f"#### All responses ({len(responses)})")
        for idx, resp in enumerate(reversed(responses), start=1):
            req = resp.request
            status_tag = "OK" if resp.ok else "ERROR"
            label = (
                f"[{status_tag}] {resp.timestamp} — {req.get('transaction_type', '')} "
                f"{req.get('quantity', '')} × {req.get('instrument_token', '')}"
            )
            if resp.order_ids:
                label += f" — ID: {', '.join(resp.order_ids)}"
            with st.expander(label, expanded=(idx == 1)):
                _render_sandbox_response_body(resp)


# ---------------------------------------------------------------------------
# View 4: 5-trading-day price forecast & walk-forward backtest
# ---------------------------------------------------------------------------


def _render_forecast_chart(result: ForecastResult, currency: str) -> None:
    """Render actual history + 5-day estimate fan chart using ECharts stacked band."""
    conf_pct = int(round(result.confidence * 100))
    df = result.chart_df.copy()
    last_actual = result.last_close
    last_est = float(result.forecast_table["estimate"].iloc[-1])
    direction = "higher" if last_est > last_actual else "lower" if last_est < last_actual else "flat"

    band_common = {
        "type": "line",
        "name": f"Likely {conf_pct}% range",
        "stack": "likely_band",
        "stackStrategy": "all",
        "showSymbol": False,
        "tooltip": {"show": False},
        "lineStyle": {"width": 0},
    }

    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
            "grid": {"left": 12, "right": 16, "top": 42, "bottom": 28, "containLabel": True},
            "dataset": {"source": df},
            "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
            "yAxis": {"type": "value", "scale": True, "name": currency},
            "series": [
                {
                    **band_common,
                    "encode": {"x": "date", "y": "range_low"},
                },
                {
                    **band_common,
                    "encode": {"x": "date", "y": "range_width"},
                    "areaStyle": {"opacity": 0.22},
                },
                {
                    "type": "line",
                    "name": "Actual close",
                    "showSymbol": False,
                    "encode": {"x": "date", "y": "actual"},
                    "markLine": {
                        "symbol": "none",
                        "label": {"formatter": "Estimate starts", "position": "insideEndTop"},
                        "data": [{"xAxis": result.last_date}],
                    },
                },
                {
                    "type": "line",
                    "name": "Estimate (not a guarantee)",
                    "showSymbol": True,
                    "lineStyle": {"type": "dashed", "width": 2},
                    "encode": {
                        "x": "date",
                        "y": "estimate",
                        "tooltip": ["range_high", "estimate", "range_low"],
                    },
                },
                {
                    "type": "line",
                    "name": "Price stays the same",
                    "showSymbol": False,
                    "lineStyle": {"type": "dotted", "width": 1.5},
                    "encode": {"x": "date", "y": "stays_same"},
                },
            ],
        },
        height=390,
        alt=(
            f"Recent closing prices and 5-trading-day estimate for {result.symbol} "
            f"with a {conf_pct}% likely range; Day +5 estimate is {direction} than the last close"
        ),
    )


def _render_backtest_comparison_chart(bt: BacktestResult) -> None:
    """Render grouped bar chart comparing model error vs 'price stays the same' by horizon."""
    chart_df = bt.horizon_table[
        ["horizon_day", "model_mape_pct", "stays_same_mape_pct"]
    ].rename(
        columns={
            "horizon_day": "Day",
            "model_mape_pct": f"{bt.method_label} error (%)",
            "stays_same_mape_pct": "Price stays the same error (%)",
        }
    )
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
            "grid": {"left": 12, "right": 16, "top": 42, "bottom": 28, "containLabel": True},
            "dataset": {"source": chart_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "Avg % error"},
            "series": [
                {"type": "bar", "name": f"{bt.method_label} error (%)"},
                {"type": "bar", "name": "Price stays the same error (%)"},
            ],
        },
        height=320,
        alt=(
            f"Backtest average percentage error by trading day horizon for {bt.symbol}, "
            f"comparing {bt.method_label} against price stays the same"
        ),
    )


def _render_forecast_view() -> None:
    """Render 5-trading-day price forecast, likely range, and honest backtest."""
    st.warning(
        f"**{ESTIMATE_NOTICE}** This tool uses simple historical statistics and always "
        "compares itself against the naive \"price stays the same\" baseline.",
        title="Statistical estimate — not a guarantee",
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2, 2, 1.2, 1.2], vertical_alignment="bottom")
        with c1:
            sym_input = st.text_input(
                "Stock symbol",
                key="forecast_symbol_input",
                help="Use .NS for NSE (e.g. RELIANCE.NS, TCS.NS), .BO for BSE, or US tickers like AAPL.",
            )
        with c2:
            method_key = st.selectbox(
                "Estimate method",
                options=list(FORECAST_METHODS.keys()),
                format_func=lambda k: FORECAST_METHODS[k]["label"],
                index=list(FORECAST_METHODS.keys()).index(DEFAULT_METHOD),
                key="forecast_method_select",
            )
        with c3:
            confidence = st.selectbox(
                "Likely range",
                options=[0.80, 0.90, 0.95],
                format_func=lambda v: f"{int(round(v * 100))}%",
                index=0,
                key="forecast_conf_select",
            )
        with c4:
            test_windows = st.selectbox(
                "Backtest windows",
                options=[60, 120, 200],
                index=1,
                key="forecast_windows_select",
            )
        st.caption(FORECAST_METHODS[method_key]["description"])

    symbol = (sym_input or "").strip().upper()
    if not symbol:
        st.info("Enter a stock ticker (for example `RELIANCE.NS`, `TCS.NS`, or `AAPL`) to run the estimate and backtest.")
        return

    with st.skeleton(height=280):
        hist_result = _cached_price_history(symbol, period="2y")
        if not hist_result.ok:
            st.error(hist_result.error_message or f"Could not load price history for {symbol}.")
            return

        try:
            forecast_res = forecast_next_5_days(
                history_df=hist_result.history_df,
                symbol=hist_result.symbol,
                method=method_key,
                confidence=float(confidence),
            )
        except Exception as exc:
            st.error(f"Could not generate 5-day estimate for {symbol}: {exc}")
            return

        bt_result: BacktestResult | None = None
        bt_error: str | None = None
        try:
            bt_result = backtest_forecast(
                history_df=hist_result.history_df,
                symbol=hist_result.symbol,
                method=method_key,
                test_windows=int(test_windows),
                confidence=float(confidence),
            )
        except Exception as exc:
            bt_error = str(exc)

        day5_row = forecast_res.forecast_table.iloc[-1]
        conf_pct = int(round(float(confidence) * 100))
        curr = hist_result.currency

        st.subheader(f"{hist_result.company_name} (`{hist_result.symbol}`) — 5-day estimate")
        st.caption(
            f"Based on {len(hist_result.history_df)} daily closes ending **{forecast_res.last_date}** "
            f"(currency: {curr}). {ESTIMATE_NOTICE}"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Last close price",
            format_price(forecast_res.last_close, curr),
            delta=forecast_res.last_date,
            delta_color="off",
            height="stretch",
        )
        m2.metric(
            "Day +5 estimate (not guaranteed)",
            format_price(float(day5_row["estimate"]), curr),
            delta=f"{float(day5_row['est_change_pct']):+.2f}% vs last close",
            height="stretch",
        )
        m3.metric(
            f"Day +5 likely range ({conf_pct}%)",
            f"{format_price(float(day5_row['range_low']), curr)} – {format_price(float(day5_row['range_high']), curr)}",
            height="stretch",
        )
        m4.metric(
            "Recent daily volatility",
            f"{forecast_res.daily_volatility_pct:.2f}% / day",
            height="stretch",
        )

        _render_forecast_chart(forecast_res, curr)

    # 5-day estimate table
    price_fmt = "₹%.2f" if curr == "INR" else "$%.2f" if curr == "USD" else "%.2f"
    table_df = forecast_res.forecast_table[
        ["day_label", "date", "estimate", "range_low", "range_high", "stays_same", "est_change_pct"]
    ].rename(
        columns={
            "day_label": "Trading day",
            "date": "Estimated date",
            "estimate": "Estimate (not a guarantee)",
            "range_low": f"{conf_pct}% range low",
            "range_high": f"{conf_pct}% range high",
            "stays_same": "Price stays the same",
            "est_change_pct": "Est. change (%)",
        }
    )
    st.dataframe(
        table_df,
        hide_index=True,
        column_config={
            "Estimate (not a guarantee)": st.column_config.NumberColumn(format=price_fmt),
            f"{conf_pct}% range low": st.column_config.NumberColumn(format=price_fmt),
            f"{conf_pct}% range high": st.column_config.NumberColumn(format=price_fmt),
            "Price stays the same": st.column_config.NumberColumn(format=price_fmt),
            "Est. change (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
        alt=f"5-trading-day price estimate table for {hist_result.symbol} with likely range and flat baseline",
    )
    st.caption(
        "Estimated dates skip weekends (Monday–Friday) and do not exclude public exchange holidays. "
        f"{ESTIMATE_NOTICE}"
    )

    # Backtest section
    st.divider()
    st.subheader("Backtest: past error vs \"price stays the same\"")
    if bt_result is None:
        st.warning(bt_error or "Not enough historical data to run a walk-forward backtest.")
        return

    st.caption(
        f"Tested strictly out-of-sample across **{bt_result.num_windows} rolling windows** "
        f"({bt_result.total_predictions} total predictions from {bt_result.test_start_date} "
        f"to {bt_result.test_end_date}). Each test only saw prices up to that day."
    )

    diff_pp = bt_result.model_mape - bt_result.naive_mape
    if diff_pp < -0.05:
        st.success(bt_result.verdict, title="Model beat baseline in this backtest (past only)")
    elif diff_pp > 0.05:
        st.warning(bt_result.verdict, title="\"Price stays the same\" had lower error")
    else:
        st.info(bt_result.verdict, title="Similar error to \"price stays the same\"")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric(
        f"{bt_result.method_label} avg error",
        f"{bt_result.model_mape:.2f}%",
        delta=f"{diff_pp:+.2f} pp vs baseline ({format_price(bt_result.model_mae, curr)} MAE)",
        delta_color="inverse",
        height="stretch",
    )
    b2.metric(
        "\"Price stays the same\" error",
        f"{bt_result.naive_mape:.2f}%",
        delta=f"{format_price(bt_result.naive_mae, curr)} MAE",
        delta_color="off",
        height="stretch",
    )
    b3.metric(
        f"Actual inside {conf_pct}% range",
        f"{bt_result.coverage_pct:.1f}%",
        delta=f"Target {conf_pct}%",
        delta_color="off",
        height="stretch",
    )
    b4.metric(
        "Direction accuracy",
        f"{bt_result.direction_accuracy_pct:.1f}%"
        if bt_result.direction_accuracy_pct is not None
        else "N/A",
        delta="Up/down calls vs random 50%",
        delta_color="off",
        height="stretch",
    )

    _render_backtest_comparison_chart(bt_result)

    bt_df = bt_result.horizon_table.rename(
        columns={
            "horizon_day": "Horizon",
            "model_mae": f"Model MAE ({curr})",
            "stays_same_mae": f"Stays-same MAE ({curr})",
            "model_mape_pct": "Model error (%)",
            "stays_same_mape_pct": "Stays-same error (%)",
            "error_diff_pct": "Diff (pp, lower is better)",
            "range_coverage_pct": f"Inside {conf_pct}% range (%)",
        }
    )
    st.dataframe(
        bt_df,
        hide_index=True,
        column_config={
            f"Model MAE ({curr})": st.column_config.NumberColumn(format=price_fmt),
            f"Stays-same MAE ({curr})": st.column_config.NumberColumn(format=price_fmt),
            "Model error (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Stays-same error (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Diff (pp, lower is better)": st.column_config.NumberColumn(format="%+.2f pp"),
            f"Inside {conf_pct}% range (%)": st.column_config.NumberColumn(format="%.1f%%"),
        },
        alt=f"Backtest error comparison table by horizon for {hist_result.symbol}",
    )

    trace_expander = st.expander(
        "See past Day +5 predictions vs actual prices",
        on_change="rerun",
    )
    if trace_expander.open:
        with trace_expander:
            trace = bt_result.day5_trace.copy()
            trace["range_width"] = (trace["range_high"] - trace["range_low"]).round(2)
            band_bt = {
                "type": "line",
                "name": f"Past {conf_pct}% range",
                "stack": "bt_band",
                "stackStrategy": "all",
                "showSymbol": False,
                "tooltip": {"show": False},
                "lineStyle": {"width": 0},
            }
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                    "grid": {"left": 12, "right": 16, "top": 42, "bottom": 28, "containLabel": True},
                    "dataset": {"source": trace},
                    "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
                    "yAxis": {"type": "value", "scale": True, "name": curr},
                    "series": [
                        {**band_bt, "encode": {"x": "date", "y": "range_low"}},
                        {
                            **band_bt,
                            "encode": {"x": "date", "y": "range_width"},
                            "areaStyle": {"opacity": 0.16},
                        },
                        {
                            "type": "line",
                            "name": "Actual close",
                            "showSymbol": False,
                            "encode": {"x": "date", "y": "actual"},
                        },
                        {
                            "type": "line",
                            "name": "5-day-earlier estimate",
                            "showSymbol": False,
                            "lineStyle": {"type": "dashed"},
                            "encode": {"x": "date", "y": "estimate"},
                        },
                    ],
                },
                height=300,
                alt=f"Backtest comparison of actual closing prices against 5-day-earlier estimates for {hist_result.symbol}",
            )
            st.caption(
                "MAE = Mean Absolute Error (average miss in currency). "
                "MAPE = Mean Absolute Percentage Error (average miss as a %). "
                "Remember: a backtest only measures past behavior—future surprises, earnings, "
                "and news can move prices outside any estimated range."
            )


# ---------------------------------------------------------------------------
# App entry point & state initialization
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once per session."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_symbol", None)
    st.session_state.setdefault("last_market_data", None)
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("active_view", "chat")
    st.session_state.setdefault("paper_symbol_input", "RELIANCE.NS")
    st.session_state.setdefault("paper_quick_pick", "(custom)")
    st.session_state.setdefault("paper_order_side", "BUY")
    st.session_state.setdefault("forecast_symbol_input", "RELIANCE.NS")
    st.session_state.setdefault("live_prices_inr", {})
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("sandbox_buy_preset", "(custom)")
    st.session_state.setdefault("sandbox_sell_preset", "(custom)")
    st.session_state.setdefault("sandbox_buy_token_input", "NSE_EQ|INE002A01018")
    st.session_state.setdefault("sandbox_sell_token_input", "NSE_EQ|INE002A01018")
    st.session_state.setdefault("sandbox_order_responses", [])
    st.session_state.setdefault("sandbox_latest_response", None)
    if "portfolio" not in st.session_state:
        state, load_warn = load_portfolio(DEFAULT_PORTFOLIO_PATH)
        st.session_state.portfolio = state
        st.session_state.portfolio_load_warning = load_warn


def main() -> None:
    """Run the Streamlit AI Trading Assistant application."""
    st.set_page_config(
        page_title="AI Trading Assistant — Chat, Paper Trading & Forecast",
        page_icon=":material/trending_up:",
        layout="wide",
    )
    _init_session_state()
    _require_authentication()

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    model = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    portfolio: PortfolioState = st.session_state.portfolio

    # Refresh mark-to-market prices for open holdings (cached for 60s)
    held_symbols = list(portfolio.holdings.keys())
    live_prices_inr: dict[str, float] = {}
    price_errors: dict[str, str] = {}
    if held_symbols:
        live_prices_inr, price_errors = _fetch_live_prices_inr(held_symbols)
    st.session_state.live_prices_inr = live_prices_inr

    # Reset daily equity baseline when the calendar day rolls over
    rollover_day_if_needed(
        portfolio,
        live_prices_inr=live_prices_inr,
        save_path=DEFAULT_PORTFOLIO_PATH if DEFAULT_PORTFOLIO_PATH.exists() else None,
    )
    snapshot = compute_portfolio_snapshot(portfolio, live_prices_inr=live_prices_inr)

    # Top disclaimers & emergency status banners
    st.warning(
        f"**{DISCLAIMER}** Paper trading uses virtual ₹1,00,000 locally. Upstox integration "
        "is locked strictly to the **Sandbox** (`sandbox=True`) and never connects to live trading. "
        "Price forecasts are statistical estimates, never guarantees."
    )
    if st.session_state.get("portfolio_load_warning"):
        st.warning(st.session_state.portfolio_load_warning)
    if portfolio.trading_stopped:
        st.error(
            f"All paper BUY and SELL orders are frozen ({portfolio.stopped_reason or 'manual stop'}). "
            "Use **Resume paper trading** in the sidebar when you are ready.",
            title="Emergency stop is active",
        )

    st.title("AI Trading Assistant")
    st.caption(
        "Plain-language market explanations, local paper trading (virtual ₹1,00,000), "
        "and backtested 5-trading-day price estimates."
    )

    active_view = st.segmented_control(
        "Choose a workspace view",
        options=VIEW_OPTIONS,
        format_func=lambda key: VIEW_LABELS[key],
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key="active_view",
    )

    risk_level = _render_sidebar(snapshot=snapshot, api_key=api_key, model=model)

    if active_view == "chat":
        _render_chat_view(risk_level=risk_level, api_key=api_key, model=model)
    elif active_view == "paper":
        _render_paper_trading_view(snapshot=snapshot, price_errors=price_errors)
    elif active_view == "sandbox":
        _render_sandbox_view()
    else:
        _render_forecast_view()


if __name__ == "__main__":
    main()
