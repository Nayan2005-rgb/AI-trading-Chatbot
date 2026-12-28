"""Transparent 5-trading-day price forecast and walk-forward backtester.

All outputs are statistical estimates based on historical prices — NEVER guarantees
or financial advice. Compares every method against the "price stays the same"
(naive random-walk) baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from statistics import NormalDist
from typing import Final

import numpy as np
import pandas as pd

ESTIMATE_NOTICE: Final[str] = (
    "Estimate only — not a guarantee. Stock prices are uncertain and past accuracy "
    "does not guarantee future results."
)

FORECAST_METHODS: Final[dict[str, dict[str, str]]] = {
    "ewma_damped": {
        "label": "Shrunk EWMA trend",
        "description": (
            "Uses exponentially weighted recent returns (heavily shrunk toward zero so "
            "short-term noise doesn't dominate) and recent volatility to draw a likely range."
        ),
    },
    "mean_reversion": {
        "label": "20-day mean reversion",
        "description": (
            "Assumes prices drift modestly back toward their 20-day average, "
            "with a volatility-based range around the path."
        ),
    },
    "linear_trend": {
        "label": "20-day linear trend",
        "description": (
            "Projects the straight-line trend of the last 20 trading days forward. "
            "Often overshoots when markets turn—useful to compare against 'price stays the same'."
        ),
    },
}

DEFAULT_METHOD: Final[str] = "ewma_damped"
HORIZON_DAYS: Final[int] = 5
MIN_TRAIN_DAYS: Final[int] = 60


def _z_score(confidence: float) -> float:
    """Return two-sided normal z-score for a confidence level (e.g., 0.80 -> 1.2816)."""
    clamped = min(max(float(confidence), 0.50), 0.99)
    return float(NormalDist().inv_cdf((1.0 + clamped) / 2.0))


def _ewma_weights(length: int, half_life: float) -> np.ndarray:
    """Return normalized exponentially decaying weights (oldest -> newest)."""
    if length <= 0:
        return np.array([], dtype=float)
    decay = math.log(2.0) / max(half_life, 1.0)
    ages = np.arange(length - 1, -1, -1, dtype=float)
    raw = np.exp(-decay * ages)
    return raw / raw.sum()


def _predict_from_closes(
    closes: np.ndarray,
    method: str,
    horizon: int = HORIZON_DAYS,
    confidence: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (point_estimates, low_bounds, high_bounds, daily_vol) from historical closes."""
    arr = np.asarray(closes, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size < 2:
        raise ValueError("At least 2 valid daily closing prices are required.")

    last_close = float(arr[-1])
    log_closes = np.log(arr)
    log_returns = np.diff(log_closes)

    # Exponentially weighted daily volatility (last up to 60 trading days)
    vol_window = log_returns[-60:]
    vol_weights = _ewma_weights(vol_window.size, half_life=20.0)
    weighted_mean_ret = float(np.sum(vol_weights * vol_window))
    weighted_var = float(np.sum(vol_weights * (vol_window - weighted_mean_ret) ** 2))
    daily_vol = math.sqrt(max(weighted_var, 0.0))
    # Tiny floor prevents zero-width bands on synthetic flat series
    daily_vol = max(daily_vol, 1e-4)

    steps = np.arange(1, horizon + 1, dtype=float)
    method_key = method if method in FORECAST_METHODS else DEFAULT_METHOD

    if method_key == "ewma_damped":
        # Shrink drift strongly toward zero and damp each day ahead
        shrunk_drift = weighted_mean_ret * 0.25
        damp_factor = 0.75
        cum_drift = np.cumsum(shrunk_drift * (damp_factor ** (steps - 1.0)))
        log_preds = math.log(last_close) + cum_drift
    elif method_key == "mean_reversion":
        ma_window = log_closes[-min(20, log_closes.size) :]
        target_log = float(np.mean(ma_window))
        kappa = 0.08  # gentle 8% daily pull toward 20-day mean
        log_preds = target_log + (math.log(last_close) - target_log) * ((1.0 - kappa) ** steps)
    else:  # linear_trend
        win = log_closes[-min(20, log_closes.size) :]
        x = np.arange(win.size, dtype=float)
        slope, intercept = np.polyfit(x, win, 1)
        future_x = win.size - 1.0 + steps
        log_preds = intercept + slope * future_x

    z = _z_score(confidence)
    sigma_h = daily_vol * np.sqrt(steps)
    point = np.exp(log_preds)
    low = np.exp(log_preds - z * sigma_h)
    high = np.exp(log_preds + z * sigma_h)
    return point, low, high, daily_vol


def _clean_history(history_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a price history DataFrame to sorted ['date', 'close'] rows."""
    if history_df is None or history_df.empty:
        return pd.DataFrame(columns=["date", "close"])

    df = history_df.copy()
    if "date" not in df.columns:
        df = df.reset_index()
        first_col = df.columns[0]
        df = df.rename(columns={first_col: "date"})
    if "close" not in df.columns:
        for candidate in ("Close", "adj_close", "Adj Close"):
            if candidate in df.columns:
                df = df.rename(columns={candidate: "close"})
                break
    if "date" not in df.columns or "close" not in df.columns:
        return pd.DataFrame(columns=["date", "close"])

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return df[["date", "close"]]


@dataclass
class ForecastResult:
    """5-trading-day estimate output."""

    symbol: str
    method: str
    method_label: str
    confidence: float
    last_date: str
    last_close: float
    daily_volatility_pct: float
    forecast_table: pd.DataFrame
    chart_df: pd.DataFrame
    notice: str = ESTIMATE_NOTICE


@dataclass
class BacktestResult:
    """Out-of-sample walk-forward backtest comparing a method vs 'price stays the same'."""

    symbol: str
    method: str
    method_label: str
    confidence: float
    num_windows: int
    total_predictions: int
    test_start_date: str
    test_end_date: str
    # Overall metrics averaged across horizons 1..5
    model_mae: float
    naive_mae: float
    model_mape: float
    naive_mape: float
    model_rmse: float
    naive_rmse: float
    # Day +5 specific comparison
    day5_model_mape: float
    day5_naive_mape: float
    # Range & direction calibration
    coverage_pct: float
    direction_accuracy_pct: float | None
    verdict: str
    horizon_table: pd.DataFrame
    day5_trace: pd.DataFrame = field(default_factory=pd.DataFrame)


def forecast_next_5_days(
    history_df: pd.DataFrame,
    symbol: str = "",
    method: str = DEFAULT_METHOD,
    confidence: float = 0.80,
    history_chart_days: int = 60,
) -> ForecastResult:
    """Estimate the next 5 trading days with a likely range (estimate, not a guarantee)."""
    clean = _clean_history(history_df)
    if len(clean) < 10:
        raise ValueError(
            f"Need at least 10 daily closing prices to build an estimate (got {len(clean)})."
        )

    method_key = method if method in FORECAST_METHODS else DEFAULT_METHOD
    closes = clean["close"].to_numpy(dtype=float)
    last_date_ts = pd.Timestamp(clean["date"].iloc[-1])
    last_close = float(closes[-1])

    point, low, high, daily_vol = _predict_from_closes(
        closes=closes,
        method=method_key,
        horizon=HORIZON_DAYS,
        confidence=confidence,
    )

    future_dates = pd.bdate_range(start=last_date_ts, periods=HORIZON_DAYS + 1)[1:]
    rows = []
    for idx in range(HORIZON_DAYS):
        est = float(point[idx])
        lo = float(low[idx])
        hi = float(high[idx])
        pct_change = (est - last_close) / last_close * 100.0
        rows.append(
            {
                "horizon_day": idx + 1,
                "day_label": f"Day +{idx + 1}",
                "date": future_dates[idx].strftime("%Y-%m-%d"),
                "estimate": round(est, 2),
                "range_low": round(lo, 2),
                "range_high": round(hi, 2),
                "stays_same": round(last_close, 2),
                "est_change_pct": round(pct_change, 2),
            }
        )
    forecast_table = pd.DataFrame(rows)

    # Combined chart dataframe: recent history + anchor point + 5 forecast days
    recent = clean.tail(max(10, history_chart_days)).copy()
    recent_rows = [
        {
            "date": row.date.strftime("%Y-%m-%d"),
            "actual": round(float(row.close), 2),
            "estimate": None,
            "range_low": None,
            "range_high": None,
            "range_width": None,
            "stays_same": None,
        }
        for row in recent.itertuples(index=False)
    ]
    # Anchor the last known close so the forecast line and fan start seamlessly from it
    if recent_rows:
        recent_rows[-1]["estimate"] = round(last_close, 2)
        recent_rows[-1]["range_low"] = round(last_close, 2)
        recent_rows[-1]["range_high"] = round(last_close, 2)
        recent_rows[-1]["range_width"] = 0.0
        recent_rows[-1]["stays_same"] = round(last_close, 2)

    forecast_chart_rows = [
        {
            "date": row["date"],
            "actual": None,
            "estimate": row["estimate"],
            "range_low": row["range_low"],
            "range_high": row["range_high"],
            "range_width": round(row["range_high"] - row["range_low"], 2),
            "stays_same": row["stays_same"],
        }
        for row in rows
    ]
    chart_df = pd.DataFrame(recent_rows + forecast_chart_rows)

    return ForecastResult(
        symbol=(symbol or "").upper(),
        method=method_key,
        method_label=FORECAST_METHODS[method_key]["label"],
        confidence=float(confidence),
        last_date=last_date_ts.strftime("%Y-%m-%d"),
        last_close=round(last_close, 2),
        daily_volatility_pct=round(daily_vol * 100.0, 2),
        forecast_table=forecast_table,
        chart_df=chart_df,
    )


def backtest_forecast(
    history_df: pd.DataFrame,
    symbol: str = "",
    method: str = DEFAULT_METHOD,
    test_windows: int = 120,
    confidence: float = 0.80,
) -> BacktestResult:
    """Run a strict walk-forward out-of-sample backtest against 'price stays the same'."""
    clean = _clean_history(history_df)
    total_len = len(clean)
    min_needed = MIN_TRAIN_DAYS + HORIZON_DAYS + 5
    if total_len < min_needed:
        raise ValueError(
            f"Need at least {min_needed} daily closing prices to backtest reliably "
            f"(got {total_len})."
        )

    method_key = method if method in FORECAST_METHODS else DEFAULT_METHOD
    closes = clean["close"].to_numpy(dtype=float)
    dates = clean["date"].dt.strftime("%Y-%m-%d").to_numpy()

    last_origin = total_len - HORIZON_DAYS - 1
    first_origin = max(MIN_TRAIN_DAYS - 1, last_origin - max(10, int(test_windows)) + 1)

    records: list[dict[str, object]] = []
    for origin in range(first_origin, last_origin + 1):
        # Strict out-of-sample slice: uses only closes up to and including `origin`
        train_closes = closes[: origin + 1]
        base_price = float(closes[origin])
        pred, low, high, _ = _predict_from_closes(
            closes=train_closes,
            method=method_key,
            horizon=HORIZON_DAYS,
            confidence=confidence,
        )
        for h_idx in range(HORIZON_DAYS):
            target_idx = origin + h_idx + 1
            actual = float(closes[target_idx])
            est = float(pred[h_idx])
            lo = float(low[h_idx])
            hi = float(high[h_idx])
            naive = base_price

            err_model = actual - est
            err_naive = actual - naive
            dir_match: bool | None = None
            pred_move = est - base_price
            actual_move = actual - base_price
            if abs(pred_move) > 1e-9 and abs(actual_move) > 1e-9:
                dir_match = (pred_move > 0) == (actual_move > 0)

            records.append(
                {
                    "horizon": h_idx + 1,
                    "origin_date": str(dates[origin]),
                    "target_date": str(dates[target_idx]),
                    "actual": actual,
                    "estimate": est,
                    "naive": naive,
                    "range_low": lo,
                    "range_high": hi,
                    "abs_err_model": abs(err_model),
                    "abs_err_naive": abs(err_naive),
                    "sq_err_model": err_model * err_model,
                    "sq_err_naive": err_naive * err_naive,
                    "pct_err_model": abs(err_model) / actual * 100.0,
                    "pct_err_naive": abs(err_naive) / actual * 100.0,
                    "in_range": bool(lo <= actual <= hi),
                    "dir_match": dir_match,
                }
            )

    rec_df = pd.DataFrame(records)
    horizon_rows = []
    for h in range(1, HORIZON_DAYS + 1):
        sub = rec_df[rec_df["horizon"] == h]
        m_mae = float(sub["abs_err_model"].mean())
        n_mae = float(sub["abs_err_naive"].mean())
        m_mape = float(sub["pct_err_model"].mean())
        n_mape = float(sub["pct_err_naive"].mean())
        cov = float(sub["in_range"].mean() * 100.0)
        horizon_rows.append(
            {
                "horizon_day": f"Day +{h}",
                "model_mae": round(m_mae, 2),
                "stays_same_mae": round(n_mae, 2),
                "model_mape_pct": round(m_mape, 2),
                "stays_same_mape_pct": round(n_mape, 2),
                "error_diff_pct": round(m_mape - n_mape, 2),
                "range_coverage_pct": round(cov, 1),
            }
        )
    horizon_table = pd.DataFrame(horizon_rows)

    model_mae = float(rec_df["abs_err_model"].mean())
    naive_mae = float(rec_df["abs_err_naive"].mean())
    model_mape = float(rec_df["pct_err_model"].mean())
    naive_mape = float(rec_df["pct_err_naive"].mean())
    model_rmse = math.sqrt(float(rec_df["sq_err_model"].mean()))
    naive_rmse = math.sqrt(float(rec_df["sq_err_naive"].mean()))
    coverage_pct = float(rec_df["in_range"].mean() * 100.0)

    day5 = rec_df[rec_df["horizon"] == HORIZON_DAYS]
    day5_model_mape = float(day5["pct_err_model"].mean())
    day5_naive_mape = float(day5["pct_err_naive"].mean())

    valid_dirs = rec_df["dir_match"].dropna()
    dir_acc = float(valid_dirs.mean() * 100.0) if not valid_dirs.empty else None

    diff = model_mape - naive_mape
    if diff < -0.05:
        verdict = (
            f"Better than baseline: average error was {model_mape:.2f}% vs "
            f"{naive_mape:.2f}% for 'price stays the same' ({abs(diff):.2f} pp lower)."
        )
    elif diff > 0.05:
        verdict = (
            f"Worse than baseline: average error was {model_mape:.2f}% vs "
            f"{naive_mape:.2f}% for 'price stays the same' ({diff:.2f} pp higher). "
            "Short-term stock moves are hard to beat."
        )
    else:
        verdict = (
            f"About the same as baseline: average error was {model_mape:.2f}% vs "
            f"{naive_mape:.2f}% for 'price stays the same'."
        )

    day5_trace = day5[["target_date", "actual", "estimate", "naive", "range_low", "range_high"]].copy()
    day5_trace = day5_trace.rename(columns={"target_date": "date"})
    for col in ("actual", "estimate", "naive", "range_low", "range_high"):
        day5_trace[col] = day5_trace[col].round(2)
    day5_trace = day5_trace.reset_index(drop=True)

    return BacktestResult(
        symbol=(symbol or "").upper(),
        method=method_key,
        method_label=FORECAST_METHODS[method_key]["label"],
        confidence=float(confidence),
        num_windows=int(last_origin - first_origin + 1),
        total_predictions=int(len(rec_df)),
        test_start_date=str(dates[first_origin]),
        test_end_date=str(dates[last_origin + HORIZON_DAYS]),
        model_mae=round(model_mae, 2),
        naive_mae=round(naive_mae, 2),
        model_mape=round(model_mape, 2),
        naive_mape=round(naive_mape, 2),
        model_rmse=round(model_rmse, 2),
        naive_rmse=round(naive_rmse, 2),
        day5_model_mape=round(day5_model_mape, 2),
        day5_naive_mape=round(day5_naive_mape, 2),
        coverage_pct=round(coverage_pct, 1),
        direction_accuracy_pct=round(dir_acc, 1) if dir_acc is not None else None,
        verdict=verdict,
        horizon_table=horizon_table,
        day5_trace=day5_trace,
    )
