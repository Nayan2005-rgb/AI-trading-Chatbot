"""Local paper trading engine with virtual ₹1,00,000 wallet and risk controls.

Safety: Strictly a local simulation persisted to a JSON file. Never connects
to any brokerage account and never executes real trades.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Final
import uuid

DEFAULT_STARTING_CASH: Final[float] = 100_000.0
DEFAULT_MAX_TRADE_AMOUNT: Final[float] = 25_000.0
DEFAULT_DAILY_LOSS_LIMIT: Final[float] = 5_000.0
DEFAULT_PORTFOLIO_PATH: Final[Path] = Path(__file__).resolve().parent / "paper_portfolio.json"


def _round_money(value: float) -> float:
    """Round currency value cleanly to 2 decimal places, normalizing -0.0."""
    rounded = round(float(value), 2)
    return 0.0 if rounded == 0.0 else rounded


def _local_today_iso() -> str:
    """Return today's local date as YYYY-MM-DD."""
    return datetime.now().strftime("%Y-%m-%d")


def _local_timestamp() -> str:
    """Return current local timestamp as a readable string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_inr(amount: float | None, signed: bool = False) -> str:
    """Format an amount in Indian Rupees with standard Indian grouping (₹1,00,000.00)."""
    if amount is None or not math.isfinite(amount):
        return "Unavailable"
    value = float(amount)
    negative = value < 0
    abs_val = abs(value)
    whole_str, dec_str = f"{abs_val:.2f}".split(".")

    if len(whole_str) > 3:
        last_three = whole_str[-3:]
        rest = whole_str[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted_whole = ",".join(groups) + "," + last_three
    else:
        formatted_whole = whole_str

    if negative:
        return f"-₹{formatted_whole}.{dec_str}"
    if signed and value > 0:
        return f"+₹{formatted_whole}.{dec_str}"
    return f"₹{formatted_whole}.{dec_str}"


@dataclass
class Holding:
    """Virtual stock holding stored at INR average cost."""

    symbol: str
    company_name: str
    quantity: int
    avg_cost_inr: float
    original_currency: str = "INR"
    last_price_inr: float = 0.0
    last_price_original: float = 0.0
    last_fx_rate: float = 1.0


@dataclass
class TradeRecord:
    """Immutable record of an executed paper trade."""

    trade_id: str
    timestamp: str
    date: str
    side: str  # "BUY" or "SELL"
    symbol: str
    company_name: str
    quantity: int
    price_inr: float
    original_currency: str
    price_original: float
    fx_rate: float
    total_inr: float
    realized_pnl_inr: float | None
    cash_after_inr: float


@dataclass
class PortfolioState:
    """Persisted state of the local paper trading account."""

    starting_cash_inr: float = DEFAULT_STARTING_CASH
    cash_inr: float = DEFAULT_STARTING_CASH
    max_trade_amount_inr: float = DEFAULT_MAX_TRADE_AMOUNT
    daily_loss_limit_inr: float = DEFAULT_DAILY_LOSS_LIMIT
    trading_stopped: bool = False
    stopped_reason: str = ""
    stopped_at: str = ""
    day_start_date: str = field(default_factory=_local_today_iso)
    day_start_equity_inr: float = DEFAULT_STARTING_CASH
    holdings: dict[str, Holding] = field(default_factory=dict)
    trades: list[TradeRecord] = field(default_factory=list)
    updated_at: str = field(default_factory=_local_timestamp)


@dataclass
class OrderPreview:
    """Validation and cost breakdown shown to the user before confirming an order."""

    side: str
    symbol: str
    company_name: str
    quantity: int
    original_currency: str
    price_original: float
    fx_rate: float
    price_inr: float
    total_inr: float
    cash_before_inr: float
    cash_after_inr: float
    held_qty_before: int
    held_qty_after: int
    estimated_realized_pnl_inr: float | None
    max_allowed_shares: int
    allowed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class HoldingView:
    """Holding enriched with latest mark-to-market INR valuation."""

    symbol: str
    company_name: str
    quantity: int
    avg_cost_inr: float
    current_price_inr: float
    cost_basis_inr: float
    market_value_inr: float
    unrealized_pnl_inr: float
    unrealized_pnl_pct: float
    price_is_stale: bool
    original_currency: str


@dataclass
class PortfolioSnapshot:
    """Complete computed summary of the paper trading account."""

    cash_inr: float
    invested_cost_inr: float
    holdings_value_inr: float
    total_equity_inr: float
    realized_pnl_inr: float
    unrealized_pnl_inr: float
    total_pnl_inr: float
    total_pnl_pct: float
    today_date: str
    day_start_equity_inr: float
    today_pnl_inr: float
    today_realized_pnl_inr: float
    daily_loss_used_inr: float
    daily_loss_limit_inr: float
    daily_loss_limit_breached: bool
    holdings: list[HoldingView]


def _serialize_state(state: PortfolioState) -> dict[str, Any]:
    return {
        "version": 1,
        "starting_cash_inr": _round_money(state.starting_cash_inr),
        "cash_inr": _round_money(state.cash_inr),
        "max_trade_amount_inr": _round_money(state.max_trade_amount_inr),
        "daily_loss_limit_inr": _round_money(state.daily_loss_limit_inr),
        "trading_stopped": bool(state.trading_stopped),
        "stopped_reason": str(state.stopped_reason or ""),
        "stopped_at": str(state.stopped_at or ""),
        "day_start_date": str(state.day_start_date or _local_today_iso()),
        "day_start_equity_inr": _round_money(state.day_start_equity_inr),
        "holdings": {sym: asdict(holding) for sym, holding in state.holdings.items()},
        "trades": [asdict(trade) for trade in state.trades],
        "updated_at": _local_timestamp(),
    }


def _deserialize_state(raw: dict[str, Any]) -> PortfolioState:
    holdings: dict[str, Holding] = {}
    raw_holdings = raw.get("holdings")
    if isinstance(raw_holdings, dict):
        for sym, item in raw_holdings.items():
            if not isinstance(item, dict):
                continue
            qty = int(item.get("quantity", 0))
            if qty <= 0:
                continue
            symbol_clean = str(item.get("symbol") or sym).upper()
            holdings[symbol_clean] = Holding(
                symbol=symbol_clean,
                company_name=str(item.get("company_name") or symbol_clean),
                quantity=qty,
                avg_cost_inr=float(item.get("avg_cost_inr", 0.0)),
                original_currency=str(item.get("original_currency") or "INR").upper(),
                last_price_inr=float(item.get("last_price_inr", item.get("avg_cost_inr", 0.0))),
                last_price_original=float(item.get("last_price_original", 0.0)),
                last_fx_rate=float(item.get("last_fx_rate", 1.0)),
            )

    trades: list[TradeRecord] = []
    raw_trades = raw.get("trades")
    if isinstance(raw_trades, list):
        for item in raw_trades:
            if not isinstance(item, dict):
                continue
            pnl = item.get("realized_pnl_inr")
            trades.append(
                TradeRecord(
                    trade_id=str(item.get("trade_id") or uuid.uuid4().hex[:8]),
                    timestamp=str(item.get("timestamp") or ""),
                    date=str(item.get("date") or str(item.get("timestamp") or "")[:10]),
                    side=str(item.get("side") or "BUY").upper(),
                    symbol=str(item.get("symbol") or "").upper(),
                    company_name=str(item.get("company_name") or item.get("symbol") or ""),
                    quantity=int(item.get("quantity", 0)),
                    price_inr=float(item.get("price_inr", 0.0)),
                    original_currency=str(item.get("original_currency") or "INR").upper(),
                    price_original=float(item.get("price_original", item.get("price_inr", 0.0))),
                    fx_rate=float(item.get("fx_rate", 1.0)),
                    total_inr=float(item.get("total_inr", 0.0)),
                    realized_pnl_inr=float(pnl) if pnl is not None else None,
                    cash_after_inr=float(item.get("cash_after_inr", 0.0)),
                )
            )

    starting_cash = float(raw.get("starting_cash_inr", DEFAULT_STARTING_CASH))
    return PortfolioState(
        starting_cash_inr=starting_cash,
        cash_inr=float(raw.get("cash_inr", starting_cash)),
        max_trade_amount_inr=max(1.0, float(raw.get("max_trade_amount_inr", DEFAULT_MAX_TRADE_AMOUNT))),
        daily_loss_limit_inr=max(1.0, float(raw.get("daily_loss_limit_inr", DEFAULT_DAILY_LOSS_LIMIT))),
        trading_stopped=bool(raw.get("trading_stopped", False)),
        stopped_reason=str(raw.get("stopped_reason") or ""),
        stopped_at=str(raw.get("stopped_at") or ""),
        day_start_date=str(raw.get("day_start_date") or _local_today_iso()),
        day_start_equity_inr=float(raw.get("day_start_equity_inr", starting_cash)),
        holdings=holdings,
        trades=trades,
        updated_at=str(raw.get("updated_at") or _local_timestamp()),
    )


def save_portfolio(state: PortfolioState, path: Path | str = DEFAULT_PORTFOLIO_PATH) -> None:
    """Atomically save portfolio state to disk as JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _serialize_state(state)
    state.updated_at = payload["updated_at"]

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_portfolio(path: Path | str = DEFAULT_PORTFOLIO_PATH) -> tuple[PortfolioState, str | None]:
    """Load portfolio state from JSON, returning (state, warning_message)."""
    target = Path(path)
    if not target.exists():
        return PortfolioState(), None

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Portfolio JSON root must be an object.")
        return _deserialize_state(raw), None
    except Exception as exc:
        warning = (
            f"Could not read saved paper portfolio from {target.name} ({type(exc).__name__}). "
            "Loaded a fresh ₹1,00,000.00 paper account in memory until you save or reset."
        )
        return PortfolioState(), warning


def _current_equity_estimate(
    state: PortfolioState,
    live_prices_inr: dict[str, float] | None = None,
) -> float:
    prices = live_prices_inr or {}
    holdings_value = 0.0
    for sym, holding in state.holdings.items():
        price = prices.get(sym)
        if price is None or not math.isfinite(price) or price <= 0:
            price = holding.last_price_inr if holding.last_price_inr > 0 else holding.avg_cost_inr
        holdings_value += holding.quantity * price
    return _round_money(state.cash_inr + holdings_value)


def rollover_day_if_needed(
    state: PortfolioState,
    live_prices_inr: dict[str, float] | None = None,
    today_str: str | None = None,
    save_path: Path | str | None = None,
) -> bool:
    """If the calendar day changed, reset the daily equity baseline for loss tracking.

    Note: Does NOT clear a manual Stop button flag.
    """
    today = today_str or _local_today_iso()
    if state.day_start_date == today:
        return False

    state.day_start_date = today
    state.day_start_equity_inr = _current_equity_estimate(state, live_prices_inr)
    if save_path is not None:
        save_portfolio(state, save_path)
    return True


def compute_portfolio_snapshot(
    state: PortfolioState,
    live_prices_inr: dict[str, float] | None = None,
    today_str: str | None = None,
) -> PortfolioSnapshot:
    """Compute live valuations, realized/unrealized P&L, and daily loss status."""
    prices = live_prices_inr or {}
    today = today_str or _local_today_iso()

    holding_views: list[HoldingView] = []
    invested_cost = 0.0
    holdings_value = 0.0

    for sym in sorted(state.holdings.keys()):
        holding = state.holdings[sym]
        live_price = prices.get(sym)
        if live_price is not None and math.isfinite(live_price) and live_price > 0:
            mark_price = float(live_price)
            is_stale = False
        else:
            mark_price = (
                holding.last_price_inr if holding.last_price_inr > 0 else holding.avg_cost_inr
            )
            is_stale = True

        cost_basis = holding.quantity * holding.avg_cost_inr
        mkt_value = holding.quantity * mark_price
        unrealized = mkt_value - cost_basis
        unrealized_pct = (unrealized / cost_basis * 100.0) if cost_basis > 0 else 0.0

        invested_cost += cost_basis
        holdings_value += mkt_value
        holding_views.append(
            HoldingView(
                symbol=holding.symbol,
                company_name=holding.company_name,
                quantity=holding.quantity,
                avg_cost_inr=holding.avg_cost_inr,
                current_price_inr=mark_price,
                cost_basis_inr=_round_money(cost_basis),
                market_value_inr=_round_money(mkt_value),
                unrealized_pnl_inr=_round_money(unrealized),
                unrealized_pnl_pct=round(unrealized_pct, 2),
                price_is_stale=is_stale,
                original_currency=holding.original_currency,
            )
        )

    realized_pnl = sum(
        trade.realized_pnl_inr
        for trade in state.trades
        if trade.side == "SELL" and trade.realized_pnl_inr is not None
    )
    today_realized_pnl = sum(
        trade.realized_pnl_inr
        for trade in state.trades
        if trade.side == "SELL"
        and trade.date == today
        and trade.realized_pnl_inr is not None
    )

    total_equity = state.cash_inr + holdings_value
    unrealized_pnl = holdings_value - invested_cost
    total_pnl = total_equity - state.starting_cash_inr
    total_pnl_pct = (
        total_pnl / state.starting_cash_inr * 100.0
        if state.starting_cash_inr > 0
        else 0.0
    )

    baseline = (
        state.day_start_equity_inr
        if state.day_start_date == today
        else total_equity
    )
    today_pnl = total_equity - baseline
    daily_loss_used = max(0.0, -today_pnl)
    limit_breached = daily_loss_used >= state.daily_loss_limit_inr - 1e-6

    return PortfolioSnapshot(
        cash_inr=_round_money(state.cash_inr),
        invested_cost_inr=_round_money(invested_cost),
        holdings_value_inr=_round_money(holdings_value),
        total_equity_inr=_round_money(total_equity),
        realized_pnl_inr=_round_money(realized_pnl),
        unrealized_pnl_inr=_round_money(unrealized_pnl),
        total_pnl_inr=_round_money(total_pnl),
        total_pnl_pct=round(total_pnl_pct, 2),
        today_date=today,
        day_start_equity_inr=_round_money(baseline),
        today_pnl_inr=_round_money(today_pnl),
        today_realized_pnl_inr=_round_money(today_realized_pnl),
        daily_loss_used_inr=_round_money(daily_loss_used),
        daily_loss_limit_inr=_round_money(state.daily_loss_limit_inr),
        daily_loss_limit_breached=limit_breached,
        holdings=holding_views,
    )


def preview_order(
    state: PortfolioState,
    side: str,
    symbol: str,
    company_name: str,
    quantity: int,
    price_original: float,
    original_currency: str = "INR",
    fx_rate: float = 1.0,
    live_prices_inr: dict[str, float] | None = None,
    today_str: str | None = None,
) -> OrderPreview:
    """Validate an order against all risk controls and return a confirmation preview."""
    side_clean = (side or "").strip().upper()
    sym_clean = (symbol or "").strip().upper()
    curr_clean = (original_currency or "INR").strip().upper()
    errors: list[str] = []
    warnings: list[str] = []

    if side_clean not in {"BUY", "SELL"}:
        errors.append("Order side must be BUY or SELL.")
    if not sym_clean:
        errors.append("No stock symbol selected.")

    try:
        qty = int(quantity)
    except (TypeError, ValueError):
        qty = 0
    if qty < 1:
        errors.append("Quantity must be at least 1 whole share.")

    if not math.isfinite(price_original) or price_original <= 0:
        errors.append("A valid live share price is required before placing a paper order.")
    if not math.isfinite(fx_rate) or fx_rate <= 0:
        errors.append("A valid currency conversion rate to INR is required.")

    price_inr = (
        price_original * fx_rate
        if math.isfinite(price_original) and price_original > 0 and math.isfinite(fx_rate) and fx_rate > 0
        else 0.0
    )
    total_inr = _round_money(price_inr * max(0, qty))

    held = state.holdings.get(sym_clean)
    held_before = held.quantity if held else 0

    if side_clean == "BUY":
        max_by_trade = int(state.max_trade_amount_inr // price_inr) if price_inr > 0 else 0
        max_by_cash = int(state.cash_inr // price_inr) if price_inr > 0 else 0
        max_allowed_shares = max(0, min(max_by_trade, max_by_cash))
    elif side_clean == "SELL":
        max_by_trade = int(state.max_trade_amount_inr // price_inr) if price_inr > 0 else 0
        max_allowed_shares = max(0, min(max_by_trade, held_before))
    else:
        max_allowed_shares = 0

    if state.trading_stopped:
        reason = f" ({state.stopped_reason})" if state.stopped_reason else ""
        errors.append(
            f"Trading is paused by the Stop button{reason}. Resume paper trading before placing orders."
        )

    if total_inr > state.max_trade_amount_inr + 1e-6:
        errors.append(
            f"Order value {format_inr(total_inr)} exceeds your maximum amount per trade "
            f"of {format_inr(state.max_trade_amount_inr)} "
            f"(max {max_by_trade if price_inr > 0 else 0} share(s) at this price)."
        )

    prices_for_snapshot = dict(live_prices_inr or {})
    if sym_clean and price_inr > 0:
        prices_for_snapshot[sym_clean] = price_inr
    snapshot = compute_portfolio_snapshot(
        state,
        live_prices_inr=prices_for_snapshot,
        today_str=today_str,
    )

    estimated_realized_pnl: float | None = None
    cash_after = state.cash_inr
    held_after = held_before

    if side_clean == "BUY":
        cash_after = _round_money(state.cash_inr - total_inr)
        held_after = held_before + max(0, qty)
        if snapshot.daily_loss_limit_breached:
            errors.append(
                f"Daily loss limit reached: today's loss is {format_inr(snapshot.daily_loss_used_inr)} "
                f"against your limit of {format_inr(state.daily_loss_limit_inr)}. "
                "New BUY orders are blocked for today."
            )
        if total_inr > state.cash_inr + 1e-6:
            errors.append(
                f"Insufficient virtual cash: need {format_inr(total_inr)}, "
                f"have {format_inr(state.cash_inr)}."
            )
        if (
            not snapshot.daily_loss_limit_breached
            and snapshot.daily_loss_used_inr >= state.daily_loss_limit_inr * 0.8
        ):
            warnings.append(
                f"Close to daily loss limit ({format_inr(snapshot.daily_loss_used_inr)} / "
                f"{format_inr(state.daily_loss_limit_inr)} used today)."
            )
    elif side_clean == "SELL":
        cash_after = _round_money(state.cash_inr + total_inr)
        held_after = max(0, held_before - max(0, qty))
        if qty > held_before:
            errors.append(
                f"Cannot sell {qty} share(s) of {sym_clean}: you currently hold {held_before}."
            )
        if held is not None and qty > 0 and price_inr > 0:
            estimated_realized_pnl = _round_money((price_inr - held.avg_cost_inr) * qty)
        if snapshot.daily_loss_limit_breached:
            warnings.append(
                "Daily loss limit is reached for today. Selling is still allowed to reduce risk, "
                "unless the Stop button is active."
            )

    if curr_clean != "INR":
        warnings.append(
            f"Converted from {curr_clean} at 1 {curr_clean} = {fx_rate:.4f} INR for your virtual ₹ wallet."
        )

    return OrderPreview(
        side=side_clean,
        symbol=sym_clean,
        company_name=company_name or sym_clean,
        quantity=qty,
        original_currency=curr_clean,
        price_original=round(float(price_original), 4) if math.isfinite(price_original) else 0.0,
        fx_rate=round(float(fx_rate), 6) if math.isfinite(fx_rate) else 1.0,
        price_inr=_round_money(price_inr),
        total_inr=total_inr,
        cash_before_inr=_round_money(state.cash_inr),
        cash_after_inr=cash_after,
        held_qty_before=held_before,
        held_qty_after=held_after,
        estimated_realized_pnl_inr=estimated_realized_pnl,
        max_allowed_shares=max_allowed_shares,
        allowed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )


def execute_order(
    state: PortfolioState,
    side: str,
    symbol: str,
    company_name: str,
    quantity: int,
    price_original: float,
    original_currency: str = "INR",
    fx_rate: float = 1.0,
    live_prices_inr: dict[str, float] | None = None,
    today_str: str | None = None,
    save_path: Path | str | None = DEFAULT_PORTFOLIO_PATH,
) -> tuple[bool, TradeRecord | None, str]:
    """Re-validate and execute a confirmed paper trade, persisting to JSON."""
    preview = preview_order(
        state=state,
        side=side,
        symbol=symbol,
        company_name=company_name,
        quantity=quantity,
        price_original=price_original,
        original_currency=original_currency,
        fx_rate=fx_rate,
        live_prices_inr=live_prices_inr,
        today_str=today_str,
    )
    if not preview.allowed:
        return False, None, " ".join(preview.errors)

    today = today_str or _local_today_iso()
    ts = f"{today} {datetime.now().strftime('%H:%M:%S')}"
    sym = preview.symbol
    realized_pnl: float | None = None

    if preview.side == "BUY":
        state.cash_inr = _round_money(state.cash_inr - preview.total_inr)
        existing = state.holdings.get(sym)
        if existing:
            new_qty = existing.quantity + preview.quantity
            total_cost = (existing.quantity * existing.avg_cost_inr) + (
                preview.quantity * preview.price_inr
            )
            existing.quantity = new_qty
            existing.avg_cost_inr = round(total_cost / new_qty, 4)
            existing.company_name = preview.company_name
            existing.original_currency = preview.original_currency
            existing.last_price_inr = preview.price_inr
            existing.last_price_original = preview.price_original
            existing.last_fx_rate = preview.fx_rate
        else:
            state.holdings[sym] = Holding(
                symbol=sym,
                company_name=preview.company_name,
                quantity=preview.quantity,
                avg_cost_inr=round(preview.price_inr, 4),
                original_currency=preview.original_currency,
                last_price_inr=preview.price_inr,
                last_price_original=preview.price_original,
                last_fx_rate=preview.fx_rate,
            )
    else:
        holding = state.holdings[sym]
        realized_pnl = _round_money((preview.price_inr - holding.avg_cost_inr) * preview.quantity)
        state.cash_inr = _round_money(state.cash_inr + preview.total_inr)
        remaining = holding.quantity - preview.quantity
        if remaining <= 0:
            del state.holdings[sym]
        else:
            holding.quantity = remaining
            holding.last_price_inr = preview.price_inr
            holding.last_price_original = preview.price_original
            holding.last_fx_rate = preview.fx_rate

    record = TradeRecord(
        trade_id=uuid.uuid4().hex[:8].upper(),
        timestamp=ts,
        date=today,
        side=preview.side,
        symbol=sym,
        company_name=preview.company_name,
        quantity=preview.quantity,
        price_inr=preview.price_inr,
        original_currency=preview.original_currency,
        price_original=preview.price_original,
        fx_rate=preview.fx_rate,
        total_inr=preview.total_inr,
        realized_pnl_inr=realized_pnl,
        cash_after_inr=state.cash_inr,
    )
    state.trades.append(record)

    if save_path is not None:
        save_portfolio(state, save_path)

    if preview.side == "BUY":
        msg = (
            f"Paper BUY confirmed: {preview.quantity} share(s) of {sym} at "
            f"{format_inr(preview.price_inr)} ({format_inr(preview.total_inr)} total)."
        )
    else:
        pnl_txt = format_inr(realized_pnl, signed=True)
        msg = (
            f"Paper SELL confirmed: {preview.quantity} share(s) of {sym} at "
            f"{format_inr(preview.price_inr)} (realized P&L: {pnl_txt})."
        )
    return True, record, msg


def update_risk_settings(
    state: PortfolioState,
    max_trade_amount_inr: float,
    daily_loss_limit_inr: float,
    save_path: Path | str | None = DEFAULT_PORTFOLIO_PATH,
) -> tuple[bool, str]:
    """Update max trade size and daily loss limit with validation."""
    if not math.isfinite(max_trade_amount_inr) or max_trade_amount_inr < 100.0:
        return False, "Maximum amount per trade must be at least ₹100.00."
    if not math.isfinite(daily_loss_limit_inr) or daily_loss_limit_inr < 100.0:
        return False, "Daily loss limit must be at least ₹100.00."

    state.max_trade_amount_inr = _round_money(max_trade_amount_inr)
    state.daily_loss_limit_inr = _round_money(daily_loss_limit_inr)
    if save_path is not None:
        save_portfolio(state, save_path)
    return (
        True,
        f"Saved limits: max {format_inr(state.max_trade_amount_inr)} per trade, "
        f"daily loss limit {format_inr(state.daily_loss_limit_inr)}.",
    )


def set_trading_stopped(
    state: PortfolioState,
    stopped: bool,
    reason: str = "",
    save_path: Path | str | None = DEFAULT_PORTFOLIO_PATH,
) -> None:
    """Activate or deactivate the emergency stop button and persist immediately."""
    state.trading_stopped = bool(stopped)
    if stopped:
        state.stopped_reason = reason or "Stopped manually by user"
        state.stopped_at = _local_timestamp()
    else:
        state.stopped_reason = ""
        state.stopped_at = ""
    if save_path is not None:
        save_portfolio(state, save_path)


def reset_portfolio(
    keep_limits: bool = True,
    previous_state: PortfolioState | None = None,
    save_path: Path | str | None = DEFAULT_PORTFOLIO_PATH,
) -> PortfolioState:
    """Reset the paper account back to ₹1,00,000.00 cash with zero holdings/trades."""
    max_trade = (
        previous_state.max_trade_amount_inr
        if keep_limits and previous_state is not None
        else DEFAULT_MAX_TRADE_AMOUNT
    )
    daily_loss = (
        previous_state.daily_loss_limit_inr
        if keep_limits and previous_state is not None
        else DEFAULT_DAILY_LOSS_LIMIT
    )
    fresh = PortfolioState(
        starting_cash_inr=DEFAULT_STARTING_CASH,
        cash_inr=DEFAULT_STARTING_CASH,
        max_trade_amount_inr=max_trade,
        daily_loss_limit_inr=daily_loss,
        trading_stopped=False,
        stopped_reason="",
        stopped_at="",
        day_start_date=_local_today_iso(),
        day_start_equity_inr=DEFAULT_STARTING_CASH,
        holdings={},
        trades=[],
    )
    if save_path is not None:
        save_portfolio(fresh, save_path)
    return fresh
