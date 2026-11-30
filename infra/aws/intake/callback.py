"""Verify YouTube WebSub callbacks and queue authenticated deliveries."""

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import re
import time
from functools import cache
from typing import Any

_LOGGER = logging.getLogger(__name__)
_LOGGER.setLevel(logging.INFO)
_PATH = "/pubsub/callback"
_TOPIC_PREFIX = "https://www.youtube.com/xml/feeds/videos.xml?channel_id="
_MAX_BODY = 128 * 1024
_MAX_ENCODED_BODY = 4 * ((_MAX_BODY + 2) // 3)
_SIGNATURE = re.compile(r"sha1=([0-9a-fA-F]{40})")
_VERIFY_KEY = re.compile(r"[0-9a-f]{64}")
_CHALLENGE = re.compile(r"[+\-./0-9=A-Z_a-z]{1,512}")
_LEASE_SECONDS = re.compile(r"[0-9]{1,10}")


@cache
def _client(service: str) -> Any:
    """Reuse a lazily created client from the Lambda runtime SDK."""
    import boto3  # ty: ignore[import-not-found]

    return boto3.client(service)


def _response(status: int, body: str = "") -> dict[str, Any]:
    """Build a plain-text Lambda URL v2 response."""
    return {
        "statusCode": status,
        "headers": {"content-type": "text/plain", "x-content-type-options": "nosniff"},
        "body": body,
    }


def _verify(params: dict[str, str], secret: bytes) -> dict[str, Any]:
    """Echo a valid challenge only after consuming a matching operator intent."""
    mode = params.get("hub.mode")
    challenge = params.get("hub.challenge", "")
    key = params.get("verify_key", "")
    if (
        mode not in ("subscribe", "unsubscribe")
        or not _CHALLENGE.fullmatch(challenge)
        or not _VERIFY_KEY.fullmatch(key)
    ):
        return _response(404)

    topic = params.get("hub.topic")
    channels = (entry.strip() for entry in os.environ.get("CHANNEL_IDS", "").split(","))
    channel = next(
        (entry for entry in channels if entry and topic == _TOPIC_PREFIX + entry), None
    )
    if channel is None:
        return _response(404)

    expected = hmac.digest(secret, f"verify:{channel}".encode("utf-8"), "sha256")
    if not hmac.compare_digest(expected, bytes.fromhex(key)):
        return _response(404)

    lease = 0
    if mode == "subscribe":
        grant = params.get("hub.lease_seconds", "")
        if not _LEASE_SECONDS.fullmatch(grant) or not (lease := int(grant)):
            return _response(404)

    try:
        now = int(time.time())
        table = os.environ["PENDING_INTENTS_TABLE"]
        lease_key = {"channel_id": {"S": f"lease#{channel}"}}
        lease_change = {"Delete": {"TableName": table, "Key": lease_key}}
        if mode == "subscribe":
            lease_change = {
                "Put": {
                    "TableName": table,
                    "Item": {
                        **lease_key,
                        "verified_at": {"N": str(now)},
                        "lease_seconds": {"N": str(lease)},
                        "lease_end": {"N": str(now + lease)},
                        "renew_at": {"N": str(now + min(lease, 432000) // 2)},
                    },
                }
            }
        intents = _client("dynamodb")
        try:
            intents.transact_write_items(
                TransactItems=[
                    {
                        "Delete": {
                            "TableName": table,
                            "Key": {"channel_id": {"S": channel}},
                            "ConditionExpression": "#mode = :mode AND expires_at > :now",
                            "ExpressionAttributeNames": {"#mode": "mode"},
                            "ExpressionAttributeValues": {
                                ":mode": {"S": mode},
                                ":now": {"N": str(now)},
                            },
                        }
                    },
                    lease_change,
                ],
            )
        except intents.exceptions.TransactionCanceledException as error:
            reasons = error.response.get("CancellationReasons")
            if isinstance(reasons, list) and [
                reason.get("Code") for reason in reasons
            ] == ["ConditionalCheckFailed", "None"]:
                return _response(404)
            raise
    except Exception:
        _LOGGER.warning("verification transaction failed")
        return _response(503)

    _LOGGER.info(
        json.dumps({"event": "verification", "channel": channel, "mode": mode})
    )
    return _response(200, challenge)


def _deliver(event: dict[str, Any], secret: bytes) -> dict[str, Any]:
    """Bound, authenticate, and durably enqueue a delivery before acknowledging it."""
    body = event.get("body") or ""
    encoded = event.get("isBase64Encoded", False)
    if len(body) > (_MAX_ENCODED_BODY if encoded else _MAX_BODY):
        return _response(413)
    try:
        raw = base64.b64decode(body, validate=True) if encoded else body.encode("utf-8")
    except binascii.Error, ValueError:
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

    expected = hmac.digest(secret, raw, hashlib.sha1)
    if not hmac.compare_digest(expected, bytes.fromhex(match[1])):
        return _response(403)

    message = json.dumps(
        {"version": 1, "body_b64": base64.b64encode(raw).decode("ascii")}
    )
    try:
        _client("sqs").send_message(
            QueueUrl=os.environ["QUEUE_URL"], MessageBody=message
        )
    except Exception:
        _LOGGER.warning("delivery enqueue failed")
        return _response(503)
    return _response(200)


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Route a Lambda function URL v2 event to the callback."""
    if event.get("rawPath") != _PATH:
        return _response(404)
    method = event["requestContext"]["http"]["method"]
    if method not in ("GET", "POST"):
        return _response(405)
    secret = os.environ.get("HUB_SECRET")
    if not secret:
        return _response(503)
    secret_bytes = secret.encode("utf-8")
    if method == "GET":
        return _verify(event.get("queryStringParameters") or {}, secret_bytes)
    return _deliver(event, secret_bytes)
