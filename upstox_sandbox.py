"""Upstox Sandbox integration using the official upstox-python-sdk.

Safety guarantees:
- Hardcodes ``upstox_client.Configuration(sandbox=True)``.
- Verifies sandbox configuration at runtime before creating an API client.
- Reads ``UPSTOX_SANDBOX_TOKEN`` and ``APP_PASSWORD`` from environment variables.
- Never connects to live trading and never logs or returns access tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import hmac
import json
import os
import re
from typing import Any, Final

SANDBOX_TOKEN_ENV: Final[str] = "UPSTOX_SANDBOX_TOKEN"
APP_PASSWORD_ENV: Final[str] = "APP_PASSWORD"

_TOKEN_PLACEHOLDERS: Final[frozenset[str]] = frozenset(
    {
        "your_upstox_sandbox_token_here",
        "your-upstox-sandbox-token",
        "your_sandbox_token_here",
        "your-sandbox-token",
    }
)
_PASSWORD_PLACEHOLDERS: Final[frozenset[str]] = frozenset(
    {
        "your_app_password_here",
        "your-app-password",
    }
)

_INSTRUMENT_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z_]+\|[A-Za-z0-9._-]+$")
_TAG_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{0,20}$")

# Verified NSE equity ISIN instrument tokens for convenience.
PRESET_INSTRUMENTS: Final[dict[str, str]] = {
    "RELIANCE.NS — Reliance Industries": "NSE_EQ|INE002A01018",
    "TCS.NS — Tata Consultancy Services": "NSE_EQ|INE467B01029",
    "INFY.NS — Infosys": "NSE_EQ|INE009A01021",
    "HDFCBANK.NS — HDFC Bank": "NSE_EQ|INE040A01034",
    "ICICIBANK.NS — ICICI Bank": "NSE_EQ|INE090A01021",
    "SBIN.NS — State Bank of India": "NSE_EQ|INE062A01020",
    "ITC.NS — ITC": "NSE_EQ|INE154A01025",
}

SYMBOL_TO_INSTRUMENT_TOKEN: Final[dict[str, str]] = {
    "RELIANCE.NS": "NSE_EQ|INE002A01018",
    "TCS.NS": "NSE_EQ|INE467B01029",
    "INFY.NS": "NSE_EQ|INE009A01021",
    "HDFCBANK.NS": "NSE_EQ|INE040A01034",
    "ICICIBANK.NS": "NSE_EQ|INE090A01021",
    "SBIN.NS": "NSE_EQ|INE062A01020",
    "ITC.NS": "NSE_EQ|INE154A01025",
}

PRODUCT_OPTIONS: Final[dict[str, str]] = {
    "D": "Delivery (D)",
    "I": "Intraday (I)",
}
ORDER_TYPES: Final[tuple[str, ...]] = ("MARKET", "LIMIT", "SL", "SL-M")
VALIDITY_OPTIONS: Final[tuple[str, ...]] = ("DAY", "IOC")


class SandboxSafetyError(RuntimeError):
    """Raised if the Upstox SDK client is not strictly configured for sandbox mode."""


@dataclass(frozen=True)
class SandboxOrderRequest:
    """Validated parameters for a single Upstox Sandbox order."""

    transaction_type: str  # "BUY" or "SELL"
    instrument_token: str
    quantity: int
    product: str = "D"  # "D" (Delivery) or "I" (Intraday)
    order_type: str = "MARKET"  # "MARKET", "LIMIT", "SL", "SL-M"
    validity: str = "DAY"  # "DAY" or "IOC"
    price: float = 0.0
    trigger_price: float = 0.0
    disclosed_quantity: int = 0
    is_amo: bool = False
    tag: str = "chatbot_sbx"

    def normalized(self) -> SandboxOrderRequest:
        """Return a copy with normalized casing and zeroed unused price fields."""
        order_type = self.order_type.strip().upper()
        price = float(self.price) if order_type in {"LIMIT", "SL"} else 0.0
        trigger_price = float(self.trigger_price) if order_type in {"SL", "SL-M"} else 0.0
        return SandboxOrderRequest(
            transaction_type=self.transaction_type.strip().upper(),
            instrument_token=self.instrument_token.strip(),
            quantity=int(self.quantity),
            product=self.product.strip().upper(),
            order_type=order_type,
            validity=self.validity.strip().upper(),
            price=round(price, 2),
            trigger_price=round(trigger_price, 2),
            disclosed_quantity=int(self.disclosed_quantity),
            is_amo=bool(self.is_amo),
            tag=(self.tag or "").strip(),
        )

    def to_summary_rows(self) -> dict[str, str]:
        """Return human-readable key/value rows for the confirmation dialog."""
        req = self.normalized()
        return {
            "Environment": "Upstox SANDBOX (sandbox=True — never live)",
            "Action": req.transaction_type,
            "Instrument token": req.instrument_token,
            "Quantity": f"{req.quantity}",
            "Product": PRODUCT_OPTIONS.get(req.product, req.product),
            "Order type": req.order_type,
            "Validity": req.validity,
            "Limit price (₹)": f"₹{req.price:,.2f}" if req.order_type in {"LIMIT", "SL"} else "Market (0.00)",
            "Trigger price (₹)": f"₹{req.trigger_price:,.2f}" if req.order_type in {"SL", "SL-M"} else "None (0.00)",
            "Disclosed quantity": f"{req.disclosed_quantity}",
            "After-market order (AMO)": "Yes" if req.is_amo else "No",
            "Tag": req.tag or "(none)",
        }


@dataclass
class SandboxOrderResult:
    """Structured record of an Upstox Sandbox order attempt and its response."""

    ok: bool
    timestamp: str
    request: dict[str, Any]
    status_code: int | None = None
    message: str = ""
    order_ids: list[str] = field(default_factory=list)
    response_data: Any = None
    error_detail: str = ""
    sandbox: bool = True


def _now_timestamp() -> str:
    """Return local timestamp formatted for display."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_sandbox_token() -> str:
    """Read UPSTOX_SANDBOX_TOKEN from environment variables."""
    return os.getenv(SANDBOX_TOKEN_ENV, "").strip()


def is_valid_sandbox_token(token: str | None) -> bool:
    """Return True when a non-placeholder Upstox sandbox token is configured."""
    if not token:
        return False
    cleaned = token.strip()
    return bool(cleaned) and cleaned.lower() not in _TOKEN_PLACEHOLDERS


def get_app_password() -> str:
    """Read APP_PASSWORD from environment variables."""
    return os.getenv(APP_PASSWORD_ENV, "")


def is_app_password_configured(password: str | None) -> bool:
    """Return True when a non-placeholder APP_PASSWORD is configured."""
    if not password:
        return False
    cleaned = password.strip()
    return bool(cleaned) and cleaned.lower() not in _PASSWORD_PLACEHOLDERS


def verify_app_password(entered: str, expected: str) -> bool:
    """Constant-time password check against APP_PASSWORD."""
    if not is_app_password_configured(expected) or not entered:
        return False
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))


def is_sdk_installed() -> bool:
    """Return True if the official upstox-python-sdk package is importable."""
    try:
        import upstox_client  # noqa: F401
    except ImportError:
        return False
    return True


def validate_order_request(order: SandboxOrderRequest) -> list[str]:
    """Validate a sandbox order request and return human-readable error strings."""
    req = order.normalized()
    errors: list[str] = []

    if req.transaction_type not in {"BUY", "SELL"}:
        errors.append("Order action must be BUY or SELL.")
    if not _INSTRUMENT_TOKEN_RE.match(req.instrument_token):
        errors.append(
            "Instrument token must use Upstox format like 'NSE_EQ|INE002A01018' "
            "(segment|instrument_key)."
        )
    if req.quantity < 1:
        errors.append("Quantity must be at least 1.")
    if req.product not in PRODUCT_OPTIONS:
        errors.append(f"Product must be one of: {', '.join(PRODUCT_OPTIONS)}.")
    if req.order_type not in ORDER_TYPES:
        errors.append(f"Order type must be one of: {', '.join(ORDER_TYPES)}.")
    if req.validity not in VALIDITY_OPTIONS:
        errors.append(f"Validity must be one of: {', '.join(VALIDITY_OPTIONS)}.")
    if req.order_type in {"LIMIT", "SL"} and req.price <= 0:
        errors.append(f"Price must be greater than 0 for {req.order_type} orders.")
    if req.order_type in {"SL", "SL-M"} and req.trigger_price <= 0:
        errors.append(f"Trigger price must be greater than 0 for {req.order_type} orders.")
    if req.disclosed_quantity < 0:
        errors.append("Disclosed quantity cannot be negative.")
    elif req.disclosed_quantity > req.quantity:
        errors.append("Disclosed quantity cannot exceed order quantity.")
    if req.validity == "IOC" and req.disclosed_quantity > 0:
        errors.append("Disclosed quantity must be 0 for IOC orders.")
    if req.tag and not _TAG_RE.match(req.tag):
        errors.append("Tag may contain only letters, numbers, underscores, or hyphens (max 20 chars).")

    return errors


def _assert_sandbox_configuration(configuration: Any) -> None:
    """Verify the SDK Configuration object is strictly locked to sandbox mode."""
    if getattr(configuration, "sandbox", False) is not True:
        raise SandboxSafetyError(
            "Refusing to connect: Upstox SDK Configuration does not have sandbox=True."
        )
    host = str(getattr(configuration, "host", "") or "").lower()
    if host and "sandbox" not in host:
        raise SandboxSafetyError(
            f"Refusing to connect: Upstox SDK host '{host}' is not a sandbox URL."
        )


def build_sandbox_api_client(token: str) -> Any:
    """Create an Upstox SDK ApiClient locked strictly to sandbox=True."""
    if not is_valid_sandbox_token(token):
        raise ValueError(
            f"{SANDBOX_TOKEN_ENV} is not configured. Add your Upstox sandbox access token "
            "to .env and restart the app."
        )

    import upstox_client

    configuration = upstox_client.Configuration(sandbox=True)
    _assert_sandbox_configuration(configuration)
    configuration.access_token = token.strip()
    return upstox_client.ApiClient(configuration)


def _serialize_sdk_response(response: Any) -> Any:
    """Convert an SDK response model into JSON-serializable data."""
    if response is None:
        return None
    if hasattr(response, "to_dict") and callable(response.to_dict):
        return response.to_dict()
    if isinstance(response, (dict, list, str, int, float, bool)):
        return response
    return str(response)


def _extract_order_ids(payload: Any) -> list[str]:
    """Extract order_id / order_ids from an Upstox V2 or V3 response payload."""
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    ids: list[str] = []
    if isinstance(data.get("order_ids"), list):
        ids.extend(str(item) for item in data["order_ids"] if item is not None)
    if data.get("order_id") is not None:
        oid = str(data["order_id"])
        if oid not in ids:
            ids.append(oid)
    return ids


def _parse_api_exception_body(body: Any) -> Any:
    """Parse an Upstox ApiException body into JSON when possible."""
    if isinstance(body, (bytes, bytearray)):
        text = body.decode("utf-8", errors="replace")
    elif isinstance(body, str):
        text = body
    else:
        return body
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def place_sandbox_order(
    order: SandboxOrderRequest,
    token: str | None = None,
) -> SandboxOrderResult:
    """Place a single BUY or SELL order in the Upstox Sandbox only.

    Always uses ``upstox_client.Configuration(sandbox=True)`` and returns the
    complete parsed response (or structured API error) without leaking tokens.
    """
    req = order.normalized()
    ts = _now_timestamp()
    req_dict = asdict(req)

    validation_errors = validate_order_request(req)
    if validation_errors:
        return SandboxOrderResult(
            ok=False,
            timestamp=ts,
            request=req_dict,
            message="Order validation failed.",
            error_detail=" ".join(validation_errors),
        )

    resolved_token = token.strip() if token is not None else get_sandbox_token()
    if not is_valid_sandbox_token(resolved_token):
        return SandboxOrderResult(
            ok=False,
            timestamp=ts,
            request=req_dict,
            message=f"{SANDBOX_TOKEN_ENV} is missing or still a placeholder.",
            error_detail=(
                f"Set {SANDBOX_TOKEN_ENV} in your .env file to a valid Upstox sandbox "
                "access token and restart the app."
            ),
        )

    try:
        import upstox_client
        from upstox_client.rest import ApiException
    except ImportError:
        return SandboxOrderResult(
            ok=False,
            timestamp=ts,
            request=req_dict,
            message="upstox-python-sdk is not installed.",
            error_detail="Install it with `pip install upstox-python-sdk` (or `pip install -r requirements.txt`).",
        )

    try:
        api_client = build_sandbox_api_client(resolved_token)
        order_api = upstox_client.OrderApiV3(api_client)
        body = upstox_client.PlaceOrderV3Request(
            quantity=req.quantity,
            product=req.product,
            validity=req.validity,
            price=req.price,
            tag=req.tag,
            instrument_token=req.instrument_token,
            order_type=req.order_type,
            transaction_type=req.transaction_type,
            disclosed_quantity=req.disclosed_quantity,
            trigger_price=req.trigger_price,
            is_amo=req.is_amo,
        )
        raw_response = order_api.place_order(body)
        payload = _serialize_sdk_response(raw_response)
        order_ids = _extract_order_ids(payload)
        id_summary = f" (Order ID: {', '.join(order_ids)})" if order_ids else ""
        return SandboxOrderResult(
            ok=True,
            timestamp=ts,
            request=req_dict,
            status_code=200,
            message=f"Sandbox {req.transaction_type} order submitted{id_summary}.",
            order_ids=order_ids,
            response_data=payload,
        )
    except SandboxSafetyError as exc:
        return SandboxOrderResult(
            ok=False,
            timestamp=ts,
            request=req_dict,
            message="Blocked by sandbox safety check.",
            error_detail=str(exc),
        )
    except ApiException as exc:
        parsed_body = _parse_api_exception_body(getattr(exc, "body", None))
        status_code = getattr(exc, "status", None)
        reason = str(getattr(exc, "reason", "") or "API error")
        return SandboxOrderResult(
            ok=False,
            timestamp=ts,
            request=req_dict,
            status_code=status_code,
            message=f"Upstox sandbox API rejected the order ({status_code}: {reason}).",
            response_data=parsed_body,
            error_detail=f"{status_code} {reason}".strip(),
        )
    except Exception as exc:
        return SandboxOrderResult(
            ok=False,
            timestamp=ts,
            request=req_dict,
            message=f"Unexpected error placing sandbox order ({type(exc).__name__}).",
            error_detail=str(exc),
        )
