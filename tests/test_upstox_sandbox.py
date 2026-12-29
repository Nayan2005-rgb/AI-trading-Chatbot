"""Unit tests for upstox_sandbox.py (no real network calls or live credentials)."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import patch

from upstox_sandbox import (
    APP_PASSWORD_ENV,
    SANDBOX_TOKEN_ENV,
    SandboxOrderRequest,
    SandboxSafetyError,
    build_sandbox_api_client,
    get_app_password,
    get_sandbox_token,
    is_app_password_configured,
    is_valid_sandbox_token,
    place_sandbox_order,
    validate_order_request,
    verify_app_password,
)


def _make_fake_upstox_modules(
    *,
    force_sandbox_attr: bool | None = None,
    force_host: str = "https://sandbox.upstox.com",
    response_payload: dict | None = None,
    raise_api_exception: Exception | None = None,
    raise_api_exception_kwargs: dict | None = None,
):
    """Build lightweight fake upstox_client modules for isolated unit testing."""
    recorded: dict = {"configs": [], "requests": [], "calls": 0}

    class FakeConfiguration:
        def __init__(self, sandbox: bool = False) -> None:
            self.sandbox = sandbox if force_sandbox_attr is None else force_sandbox_attr
            self.host = force_host
            self.access_token = None
            recorded["configs"].append(self)

    class FakeApiClient:
        def __init__(self, configuration: FakeConfiguration) -> None:
            self.configuration = configuration

    class FakePlaceOrderV3Request:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            recorded["requests"].append(kwargs)

    class FakeResponse:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def to_dict(self) -> dict:
            return self._payload

    class FakeApiException(Exception):
        def __init__(self, status: int = 400, reason: str = "Bad Request", body: str = "") -> None:
            super().__init__(f"{status} {reason}")
            self.status = status
            self.reason = reason
            self.body = body

    class FakeOrderApiV3:
        def __init__(self, api_client: FakeApiClient) -> None:
            self.api_client = api_client

        def place_order(self, body: FakePlaceOrderV3Request):
            recorded["calls"] += 1
            if raise_api_exception is not None:
                raise raise_api_exception
            if raise_api_exception_kwargs is not None:
                raise FakeApiException(**raise_api_exception_kwargs)
            return FakeResponse(
                response_payload
                if response_payload is not None
                else {"status": "success", "data": {"order_ids": ["240101000000001"]}}
            )

    pkg = types.ModuleType("upstox_client")
    pkg.Configuration = FakeConfiguration
    pkg.ApiClient = FakeApiClient
    pkg.OrderApiV3 = FakeOrderApiV3
    pkg.PlaceOrderV3Request = FakePlaceOrderV3Request

    rest_mod = types.ModuleType("upstox_client.rest")
    rest_mod.ApiException = FakeApiException
    pkg.rest = rest_mod

    return {"upstox_client": pkg, "upstox_client.rest": rest_mod}, recorded, FakeApiException


class TestEnvironmentAndAuth(unittest.TestCase):
    def test_sandbox_token_env_and_placeholders(self) -> None:
        with patch.dict(os.environ, {SANDBOX_TOKEN_ENV: "your_upstox_sandbox_token_here"}):
            self.assertFalse(is_valid_sandbox_token(get_sandbox_token()))
        with patch.dict(os.environ, {SANDBOX_TOKEN_ENV: "   "}):
            self.assertFalse(is_valid_sandbox_token(get_sandbox_token()))
        with patch.dict(os.environ, {SANDBOX_TOKEN_ENV: "sbx-real-test-token"}):
            self.assertTrue(is_valid_sandbox_token(get_sandbox_token()))

    def test_app_password_verification(self) -> None:
        with patch.dict(os.environ, {APP_PASSWORD_ENV: "your_app_password_here"}):
            pw = get_app_password()
            self.assertFalse(is_app_password_configured(pw))
            self.assertFalse(verify_app_password("your_app_password_here", pw))

        with patch.dict(os.environ, {APP_PASSWORD_ENV: "s3cr3t!Pass"}):
            pw = get_app_password()
            self.assertTrue(is_app_password_configured(pw))
            self.assertTrue(verify_app_password("s3cr3t!Pass", pw))
            self.assertFalse(verify_app_password("wrong", pw))
            self.assertFalse(verify_app_password("", pw))


class TestOrderValidation(unittest.TestCase):
    def test_valid_buy_market_normalizes_prices(self) -> None:
        req = SandboxOrderRequest(
            transaction_type="buy",
            instrument_token="NSE_EQ|INE002A01018",
            quantity=2,
            product="d",
            order_type="market",
            validity="day",
            price=999.0,
            trigger_price=888.0,
        )
        self.assertEqual(validate_order_request(req), [])
        norm = req.normalized()
        self.assertEqual(norm.transaction_type, "BUY")
        self.assertEqual(norm.product, "D")
        self.assertEqual(norm.price, 0.0)
        self.assertEqual(norm.trigger_price, 0.0)

    def test_limit_and_sl_require_prices(self) -> None:
        limit_req = SandboxOrderRequest(
            transaction_type="SELL",
            instrument_token="NSE_EQ|INE467B01029",
            quantity=1,
            order_type="LIMIT",
            price=0.0,
        )
        self.assertTrue(any("Price must be greater than 0" in e for e in validate_order_request(limit_req)))

        sl_req = SandboxOrderRequest(
            transaction_type="SELL",
            instrument_token="NSE_EQ|INE467B01029",
            quantity=1,
            order_type="SL",
            price=3500.0,
            trigger_price=0.0,
        )
        self.assertTrue(
            any("Trigger price must be greater than 0" in e for e in validate_order_request(sl_req))
        )

    def test_bad_token_and_ioc_disclosed_rejected(self) -> None:
        req = SandboxOrderRequest(
            transaction_type="BUY",
            instrument_token="RELIANCE.NS",
            quantity=1,
            validity="IOC",
            disclosed_quantity=1,
        )
        errs = validate_order_request(req)
        self.assertTrue(any("Instrument token" in e for e in errs))
        self.assertTrue(any("IOC" in e for e in errs))

    def test_invalid_side_and_disclosed_exceeds_qty(self) -> None:
        req = SandboxOrderRequest(
            transaction_type="HOLD",
            instrument_token="NSE_EQ|INE002A01018",
            quantity=2,
            disclosed_quantity=5,
        )
        errs = validate_order_request(req)
        self.assertTrue(any("BUY or SELL" in e for e in errs))
        self.assertTrue(any("Disclosed quantity cannot exceed" in e for e in errs))


class TestSandboxClientSafetyAndOrders(unittest.TestCase):
    def test_client_always_uses_sandbox_true(self) -> None:
        modules, recorded, _ = _make_fake_upstox_modules()
        with patch.dict(sys.modules, modules):
            client = build_sandbox_api_client("sbx-token-123")
            self.assertTrue(client.configuration.sandbox)
            self.assertEqual(client.configuration.access_token, "sbx-token-123")
            self.assertEqual(len(recorded["configs"]), 1)
            self.assertTrue(recorded["configs"][0].sandbox)

    def test_blocks_if_sdk_sandbox_flag_false(self) -> None:
        modules, _, _ = _make_fake_upstox_modules(force_sandbox_attr=False)
        with patch.dict(sys.modules, modules):
            with self.assertRaises(SandboxSafetyError):
                build_sandbox_api_client("sbx-token-123")

    def test_blocks_if_sdk_host_is_live(self) -> None:
        modules, _, _ = _make_fake_upstox_modules(
            force_sandbox_attr=True,
            force_host="https://api.upstox.com",
        )
        with patch.dict(sys.modules, modules):
            with self.assertRaises(SandboxSafetyError):
                build_sandbox_api_client("sbx-token-123")

    def test_place_buy_and_sell_orders_return_full_response(self) -> None:
        modules, recorded, _ = _make_fake_upstox_modules(
            response_payload={"status": "success", "data": {"order_ids": ["SBX-101"]}}
        )
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, {SANDBOX_TOKEN_ENV: "sbx-secret-token"}
        ):
            buy = SandboxOrderRequest(
                transaction_type="BUY",
                instrument_token="NSE_EQ|INE002A01018",
                quantity=3,
                product="D",
                order_type="LIMIT",
                price=1250.5,
                tag="test_buy",
            )
            res = place_sandbox_order(buy)
            self.assertTrue(res.ok)
            self.assertTrue(res.sandbox)
            self.assertEqual(res.order_ids, ["SBX-101"])
            self.assertEqual(res.response_data["status"], "success")
            self.assertNotIn("sbx-secret-token", str(res))
            self.assertEqual(recorded["requests"][0]["transaction_type"], "BUY")
            self.assertTrue(recorded["configs"][0].sandbox)

    def test_api_exception_returns_parsed_error_body(self) -> None:
        modules, _, _ = _make_fake_upstox_modules(
            raise_api_exception_kwargs={
                "status": 401,
                "reason": "Unauthorized",
                "body": '{"status":"error","errors":[{"errorCode":"UDAPI100050","message":"Invalid token"}]}',
            }
        )
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, {SANDBOX_TOKEN_ENV: "sbx-bad-token"}
        ):
            sell = SandboxOrderRequest(
                transaction_type="SELL",
                instrument_token="NSE_EQ|INE009A01021",
                quantity=1,
            )
            res = place_sandbox_order(sell)
            self.assertFalse(res.ok)
            self.assertEqual(res.status_code, 401)
            self.assertEqual(res.response_data["errors"][0]["errorCode"], "UDAPI100050")
            self.assertNotIn("sbx-bad-token", str(res))

    def test_missing_token_does_not_call_sdk(self) -> None:
        modules, recorded, _ = _make_fake_upstox_modules()
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, {SANDBOX_TOKEN_ENV: ""}, clear=False
        ):
            res = place_sandbox_order(
                SandboxOrderRequest(
                    transaction_type="BUY",
                    instrument_token="NSE_EQ|INE002A01018",
                    quantity=1,
                )
            )
            self.assertFalse(res.ok)
            self.assertEqual(recorded["calls"], 0)


if __name__ == "__main__":
    unittest.main()
