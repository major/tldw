"""Submit WebSub subscription requests from the private renewer."""

import hmac
import http.client
from urllib.parse import urlencode


def request_subscription(channel_id: str, callback_url: str, secret: str) -> None:
    """Return on hub acceptance; raise a sanitized error otherwise."""
    verify_key = hmac.digest(
        secret.encode(), f"verify:{channel_id}".encode(), "sha256"
    ).hex()
    body = urlencode({
        "hub.mode": "subscribe",
        "hub.topic": f"https://www.youtube.com/xml/feeds/videos.xml?channel_id={channel_id}",
        "hub.verify": "async",
        "hub.lease_seconds": "432000",
        "hub.secret": secret,
        "hub.callback": f"{callback_url}?verify_key={verify_key}",
    })
    try:
        connection = http.client.HTTPSConnection("pubsubhubbub.appspot.com", timeout=5)
        try:
            connection.request(
                "POST",
                "/subscribe",
                body=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            status = connection.getresponse().status
        finally:
            connection.close()
    except (OSError, http.client.HTTPException) as error:
        failure = type(error).__name__
    else:
        if 200 <= status < 300:
            return
        failure = f"HTTP {status}"

    # 🔒 Raise outside the except block so the original error is not retained.
    raise RuntimeError(f"WebSub subscription request failed: {failure}")
