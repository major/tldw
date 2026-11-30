import hmac
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs

import pytest

CHANNEL = "UC0123456789012345678901"
CALLBACK = "https://example.test/private-callback"
SECRET = "secret with + &"
VERIFY_KEY = hmac.digest(SECRET.encode(), f"verify:{CHANNEL}".encode(), "sha256").hex()


@pytest.fixture
def request_subscription(monkeypatch: pytest.MonkeyPatch):
    """Load the standalone WebSub module from the Lambda intake directory."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "infra/aws/intake"))
    from websub_request import request_subscription  # ty: ignore[import-not-found]

    return request_subscription


@pytest.mark.parametrize("status", [200, 204, 299])
def test_subscription_request_matches_callback_contract(status: int, request_subscription) -> None:
    """Send the callback's expected form to the fixed TLS endpoint."""
    with patch("http.client.HTTPSConnection") as connect:
        connection = connect.return_value
        connection.getresponse.return_value.status = status

        assert request_subscription(CHANNEL, CALLBACK, SECRET) is None

        connect.assert_called_once_with("pubsubhubbub.appspot.com", timeout=5)
        connection.request.assert_called_once()
        method, path = connection.request.call_args.args
        assert (method, path) == ("POST", "/subscribe")
        assert connection.request.call_args.kwargs["headers"]["Content-Type"] == (
            "application/x-www-form-urlencoded"
        )
        body = connection.request.call_args.kwargs["body"]
        assert parse_qs(body, strict_parsing=True) == {
            "hub.mode": ["subscribe"],
            "hub.topic": [f"https://www.youtube.com/xml/feeds/videos.xml?channel_id={CHANNEL}"],
            "hub.verify": ["async"],
            "hub.lease_seconds": ["432000"],
            "hub.secret": [SECRET],
            "hub.callback": [f"{CALLBACK}?verify_key={VERIFY_KEY}"],
        }
        connection.getresponse.assert_called_once_with()
        connection.close.assert_called_once_with()


@pytest.mark.parametrize("status", [302, 400, 503, None])
def test_subscription_failure_is_sanitized(status: int | None, request_subscription) -> None:
    """Reject non-2xx responses and network errors without exposing payloads."""
    payload = f"{CALLBACK}?verify_key={VERIFY_KEY} {SECRET}"
    with patch("http.client.HTTPSConnection") as connect:
        connection = connect.return_value
        if status is None:
            connection.getresponse.side_effect = TimeoutError(payload)
        else:
            response = connection.getresponse.return_value
            response.status = status
            response.reason = payload
            response.getheader.return_value = payload

        with pytest.raises(RuntimeError) as error:
            request_subscription(CHANNEL, CALLBACK, SECRET)

        assert str(status if status is not None else "TimeoutError") in str(error.value)
        assert all(value not in str(error.value) for value in (CALLBACK, VERIFY_KEY, SECRET))
        assert error.value.__cause__ is None
        assert error.value.__context__ is None
        connect.assert_called_once()
        connection.request.assert_called_once()
        connection.close.assert_called_once_with()
