"""Verify YouTube WebSub callbacks and queue authenticated deliveries."""

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import re
from functools import cache
from typing import Any

_LOGGER = logging.getLogger(__name__)
_LOGGER.setLevel(logging.INFO)
_PATH = "/pubsub/callback"
_TOPIC_PREFIX = "https://www.youtube.com/xml/feeds/videos.xml?channel_id="
_MAX_BODY = 128 * 1024
_MAX_ENCODED_BODY = 4 * ((_MAX_BODY + 2) // 3)
_SIGNATURE = re.compile(r"sha1=([0-9a-fA-F]{40})")


@cache
def _client(service: str) -> Any:
    """Reuse a lazily created client from the Lambda runtime SDK."""
    import boto3  # ty: ignore[import-not-found]

    return boto3.client(service)


def _response(status: int, body: str = "") -> dict[str, Any]:
    """Build a plain-text Lambda URL v2 response."""
    return {"statusCode": status, "headers": {"content-type": "text/plain"}, "body": body}


def _verify(params: dict[str, str]) -> dict[str, Any]:
    """Echo the challenge only for an exact configured topic."""
    mode = params.get("hub.mode")
    challenge = params.get("hub.challenge")
    if mode not in ("subscribe", "unsubscribe") or not challenge:
        return _response(404)

    topic = params.get("hub.topic")
    for entry in os.environ.get("CHANNEL_IDS", "").split(","):
        channel = entry.strip()
        if channel and topic == _TOPIC_PREFIX + channel:
            _LOGGER.info(json.dumps({"event": "verification", "channel": channel, "mode": mode}))
            return _response(200, challenge)
    return _response(404)


def _deliver(event: dict[str, Any]) -> dict[str, Any]:
    """Bound, authenticate, and durably enqueue a delivery before acknowledging it."""
    body = event.get("body") or ""
    encoded = event.get("isBase64Encoded", False)
    if len(body) > (_MAX_ENCODED_BODY if encoded else _MAX_BODY):
        return _response(413)
    try:
        raw = base64.b64decode(body, validate=True) if encoded else body.encode("utf-8")
    except (binascii.Error, ValueError):
        return _response(400)
    if len(raw) > _MAX_BODY:
        return _response(413)

    signature = next(
        (
            value
            for name, value in (event.get("headers") or {}).items()
            if name.lower() == "x-hub-signature"
        ),
        "",
    )
    match = _SIGNATURE.fullmatch(signature)
    if not match:
        return _response(403)

    try:
        secret = _client("secretsmanager").get_secret_value(
            SecretId=os.environ["HUB_SECRET_ARN"]
        )["SecretString"]
        expected = hmac.digest(secret.encode("utf-8"), raw, hashlib.sha1)
    except Exception:
        _LOGGER.warning("secret retrieval failed")
        return _response(503)
    if not hmac.compare_digest(expected, bytes.fromhex(match[1])):
        return _response(403)

    message = json.dumps({"version": 1, "body_b64": base64.b64encode(raw).decode("ascii")})
    try:
        _client("sqs").send_message(QueueUrl=os.environ["QUEUE_URL"], MessageBody=message)
    except Exception:
        _LOGGER.warning("delivery enqueue failed")
        return _response(503)
    return _response(200)


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Route a Lambda function URL v2 event to the callback."""
    if event.get("rawPath") != _PATH:
        return _response(404)
    method = event["requestContext"]["http"]["method"]
    if method == "GET":
        return _verify(event.get("queryStringParameters") or {})
    if method == "POST":
        return _deliver(event)
    return _response(405)
