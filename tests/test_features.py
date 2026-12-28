"""Unit tests for paper_trading.py and forecast.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from forecast import (
    ESTIMATE_NOTICE,
    FORECAST_METHODS,
    backtest_forecast,
    forecast_next_5_days,
)
from paper_trading import (
    DEFAULT_DAILY_LOSS_LIMIT,
    DEFAULT_MAX_TRADE_AMOUNT,
    DEFAULT_STARTING_CASH,
    compute_portfolio_snapshot,
    execute_order,
    format_inr,
    load_portfolio,
    preview_order,
    reset_portfolio,
    rollover_day_if_needed,
    save_portfolio,
    set_trading_stopped,
    update_risk_settings,
)


def _make_price_df(prices: np.ndarray, start: str = "2025-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(prices))
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": prices})


class TestPaperTrading(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "paper_portfolio.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_format_inr(self) -> None:
        self.assertEqual(format_inr(100_000.0), "₹1,00,000.00")
        self.assertEqual(format_inr(25_000.5), "₹25,000.50")
        self.assertEqual(format_inr(-1234.5), "-₹1,234.50")
        self.assertEqual(format_inr(500.0, signed=True), "+₹500.00")
        self.assertEqual(format_inr(0.0, signed=True), "₹0.00")
        self.assertEqual(format_inr(12_34_56_789.99), "₹12,34,56,789.99")

    def test_initial_state_and_persistence(self) -> None:
        state, warn = load_portfolio(self.path)
        self.assertIsNone(warn)
        self.assertEqual(state.cash_inr, DEFAULT_STARTING_CASH)
        self.assertEqual(state.max_trade_amount_inr, DEFAULT_MAX_TRADE_AMOUNT)
        self.assertEqual(state.daily_loss_limit_inr, DEFAULT_DAILY_LOSS_LIMIT)
        self.assertFalse(state.trading_stopped)
        self.assertEqual(state.holdings, {})
        self.assertEqual(state.trades, [])

        ok, rec, _ = execute_order(
            state,
            side="BUY",
            symbol="TCS.NS",
            company_name="TCS",
            quantity=5,
            price_original=4000.0,
            today_str="2026-12-27",
            save_path=self.path,
        )
        self.assertTrue(ok)
        self.assertIsNotNone(rec)
        self.assertTrue(self.path.exists())

        reloaded, warn2 = load_portfolio(self.path)
        self.assertIsNone(warn2)
        self.assertEqual(reloaded.cash_inr, 80_000.0)
        self.assertEqual(reloaded.holdings["TCS.NS"].quantity, 5)
        self.assertEqual(len(reloaded.trades), 1)

    def test_buy_sell_average_cost_and_realized_pnl(self) -> None:
        state, _ = load_portfolio(self.path)
        ok, _, _ = execute_order(
            state, "BUY", "INFY.NS", "Infosys", 10, 1000.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertTrue(ok)
        ok, _, _ = execute_order(
            state, "BUY", "INFY.NS", "Infosys", 10, 1200.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertTrue(ok)
        self.assertEqual(state.holdings["INFY.NS"].quantity, 20)
        self.assertAlmostEqual(state.holdings["INFY.NS"].avg_cost_inr, 1100.0)
        self.assertAlmostEqual(state.cash_inr, 78_000.0)

        # Partial sell at profit (+₹200 per share * 5 = +₹1,000)
        ok, sell_rec, _ = execute_order(
            state, "SELL", "INFY.NS", "Infosys", 5, 1300.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertTrue(ok)
        self.assertIsNotNone(sell_rec)
        self.assertAlmostEqual(sell_rec.realized_pnl_inr, 1000.0)
        self.assertEqual(state.holdings["INFY.NS"].quantity, 15)
        self.assertAlmostEqual(state.cash_inr, 84_500.0)

        snap = compute_portfolio_snapshot(state, live_prices_inr={"INFY.NS": 1400.0}, today_str="2026-12-27")
        self.assertAlmostEqual(snap.realized_pnl_inr, 1000.0)
        self.assertAlmostEqual(snap.unrealized_pnl_inr, 4500.0)
        self.assertAlmostEqual(snap.total_pnl_inr, 5500.0)
        self.assertAlmostEqual(snap.total_equity_inr, 105_500.0)

        # Sell remaining shares removes holding cleanly
        ok, _, _ = execute_order(
            state, "SELL", "INFY.NS", "Infosys", 15, 1100.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertTrue(ok)
        self.assertNotIn("INFY.NS", state.holdings)

    def test_max_trade_amount_enforced(self) -> None:
        state, _ = load_portfolio(self.path)
        update_risk_settings(state, max_trade_amount_inr=10_000.0, daily_loss_limit_inr=5_000.0, save_path=self.path)
        preview = preview_order(state, "BUY", "RELIANCE.NS", "Reliance", 10, 1500.0, today_str="2026-12-27")
        self.assertFalse(preview.allowed)
        self.assertEqual(preview.max_allowed_shares, 6)
        self.assertTrue(any("maximum amount per trade" in e for e in preview.errors))

        ok, _, _ = execute_order(
            state, "BUY", "RELIANCE.NS", "Reliance", 10, 1500.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertFalse(ok)
        self.assertEqual(state.cash_inr, DEFAULT_STARTING_CASH)

    def test_daily_loss_limit_blocks_buy_allows_protective_sell(self) -> None:
        state, _ = load_portfolio(self.path)
        update_risk_settings(state, max_trade_amount_inr=50_000.0, daily_loss_limit_inr=5_000.0, save_path=self.path)
        state.day_start_date = "2026-12-27"
        state.day_start_equity_inr = 100_000.0

        ok, _, _ = execute_order(
            state, "BUY", "TCS.NS", "TCS", 10, 3000.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertTrue(ok)

        # Price drops ₹600 per share => ₹6,000 loss (>= ₹5,000 daily limit)
        live = {"TCS.NS": 2400.0}
        buy_blocked = preview_order(
            state, "BUY", "TCS.NS", "TCS", 1, 2400.0, live_prices_inr=live, today_str="2026-12-27"
        )
        self.assertFalse(buy_blocked.allowed)
        self.assertTrue(any("Daily loss limit" in e for e in buy_blocked.errors))

        # Protective SELL is still allowed when Stop button is OFF
        sell_allowed = preview_order(
            state, "SELL", "TCS.NS", "TCS", 5, 2400.0, live_prices_inr=live, today_str="2026-12-27"
        )
        self.assertTrue(sell_allowed.allowed)

    def test_stop_button_blocks_buy_and_sell_and_persists(self) -> None:
        state, _ = load_portfolio(self.path)
        ok, _, _ = execute_order(
            state, "BUY", "SBIN.NS", "SBI", 5, 800.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertTrue(ok)

        set_trading_stopped(state, True, "Emergency stop test", save_path=self.path)
        reloaded, _ = load_portfolio(self.path)
        self.assertTrue(reloaded.trading_stopped)

        ok_buy, _, _ = execute_order(
            reloaded, "BUY", "SBIN.NS", "SBI", 1, 800.0, today_str="2026-12-27", save_path=self.path
        )
        ok_sell, _, _ = execute_order(
            reloaded, "SELL", "SBIN.NS", "SBI", 1, 800.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertFalse(ok_buy)
        self.assertFalse(ok_sell)

        # Day rollover must NOT clear manual stop
        rollover_day_if_needed(reloaded, today_str="2026-12-28", save_path=self.path)
        self.assertTrue(reloaded.trading_stopped)
        self.assertEqual(reloaded.day_start_date, "2026-12-28")

    def test_no_short_selling_and_insufficient_cash(self) -> None:
        state, _ = load_portfolio(self.path)
        ok_sell, _, _ = execute_order(
            state, "SELL", "AAPL", "Apple", 1, 200.0, "USD", 84.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertFalse(ok_sell)

        update_risk_settings(state, max_trade_amount_inr=200_000.0, daily_loss_limit_inr=5_000.0, save_path=self.path)
        ok_buy, _, _ = execute_order(
            state, "BUY", "AAPL", "Apple", 10, 200.0, "USD", 84.0, today_str="2026-12-27", save_path=self.path
        )
        self.assertFalse(ok_buy)

    def test_reset_portfolio(self) -> None:
        state, _ = load_portfolio(self.path)
        update_risk_settings(state, 15_000.0, 3_000.0, save_path=self.path)
        execute_order(state, "BUY", "ITC.NS", "ITC", 10, 450.0, save_path=self.path)
        set_trading_stopped(state, True, "test", save_path=self.path)

        fresh = reset_portfolio(keep_limits=True, previous_state=state, save_path=self.path)
        self.assertEqual(fresh.cash_inr, DEFAULT_STARTING_CASH)
        self.assertEqual(fresh.holdings, {})
        self.assertEqual(fresh.trades, [])
        self.assertFalse(fresh.trading_stopped)
        self.assertEqual(fresh.max_trade_amount_inr, 15_000.0)
        self.assertEqual(fresh.daily_loss_limit_inr, 3_000.0)


class TestForecast(unittest.TestCase):
    def test_forecast_5_days_and_range_order(self) -> None:
        rng = np.random.default_rng(42)
        rets = rng.normal(0.0005, 0.015, size=200)
        prices = 1000.0 * np.exp(np.cumsum(rets))
        df = _make_price_df(prices)

        for method in FORECAST_METHODS:
            res = forecast_next_5_days(df, symbol="TEST.NS", method=method, confidence=0.80)
            self.assertEqual(len(res.forecast_table), 5)
            self.assertEqual(res.notice, ESTIMATE_NOTICE)
            self.assertTrue((res.forecast_table["range_low"] <= res.forecast_table["estimate"]).all())
            self.assertTrue((res.forecast_table["estimate"] <= res.forecast_table["range_high"]).all())
            # Range widens as horizon increases
            widths = res.forecast_table["range_high"] - res.forecast_table["range_low"]
            self.assertGreater(float(widths.iloc[-1]), float(widths.iloc[0]))

    def test_backtest_compares_against_stays_same_and_coverage(self) -> None:
        rng = np.random.default_rng(7)
        rets = rng.normal(0.0, 0.012, size=260)
        prices = 500.0 * np.exp(np.cumsum(rets))
        df = _make_price_df(prices)

        bt = backtest_forecast(df, symbol="RW.NS", method="ewma_damped", test_windows=100, confidence=0.80)
        self.assertEqual(bt.num_windows, 100)
        self.assertEqual(bt.total_predictions, 500)
        self.assertEqual(len(bt.horizon_table), 5)
        self.assertGreater(bt.coverage_pct, 55.0)
        self.assertLess(bt.coverage_pct, 98.0)
        self.assertIn("price stays the same", bt.verdict.lower())
        # Zero-drift random walk: naive baseline should stay close to shrunk EWMA
        self.assertLess(abs(bt.model_mape - bt.naive_mape), 0.5)

    def test_linear_trend_overshoots_mean_reverting_series(self) -> None:
        t = np.arange(220, dtype=float)
        prices = 100.0 + 10.0 * np.sin(t / 4.0)
        df = _make_price_df(prices)

        bt_lin = backtest_forecast(df, symbol="OSC.NS", method="linear_trend", test_windows=80)
        bt_mr = backtest_forecast(df, symbol="OSC.NS", method="mean_reversion", test_windows=80)
        self.assertLess(bt_mr.model_mape, bt_lin.model_mape)

    def test_short_history_raises_clear_error(self) -> None:
        df = _make_price_df(np.linspace(100.0, 105.0, 20))
        with self.assertRaises(ValueError):
            backtest_forecast(df, symbol="SHORT.NS")


if __name__ == "__main__":
    unittest.main()
