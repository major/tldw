"""Exercise the Lambda URL handler without contacting AWS."""

import base64
import hashlib
import hmac
import json
import time
from pathlib import Path
from unittest.mock import Mock, call

import pytest

CALLBACK_DIR = Path(__file__).resolve().parents[1] / "infra/aws/intake"
PATH = "/pubsub/callback"
TOPIC = "https://www.youtube.com/xml/feeds/videos.xml?channel_id=allowed"
SECRET = "test secret"
BODY = "<feed>café</feed>\r\n".encode()
LIMIT = 128 * 1024
NOW = 1_800_000_000
VERIFY_KEY = hmac.digest(SECRET.encode(), b"verify:allowed", "sha256").hex()


class TransactionCanceled(Exception):
    """Stand in for DynamoDB's modeled transaction rejection."""

    def __init__(self, *codes):
        """Provide positional cancellation reasons."""
        self.response = {"CancellationReasons": [{"Code": code} for code in codes]}


@pytest.fixture
def aws(monkeypatch):
    """Load the standalone handler as Lambda does and substitute AWS clients."""
    monkeypatch.syspath_prepend(str(CALLBACK_DIR))
    import callback  # ty: ignore[import-not-found]

    monkeypatch.setenv("CHANNEL_IDS", "other,allowed")
    monkeypatch.setenv("HUB_SECRET", SECRET)
    monkeypatch.setenv("PENDING_INTENTS_TABLE", "test-intents")
    monkeypatch.setenv("QUEUE_URL", "test-queue")
    monkeypatch.setattr(time, "time", lambda: NOW)
    intents = Mock()
    intents.exceptions.TransactionCanceledException = TransactionCanceled
    queue = Mock()
    monkeypatch.setattr(
        callback, "_client", {"dynamodb": intents, "sqs": queue}.__getitem__
    )
    return callback.handler, intents, queue


def verification(
    mode="subscribe", topic=TOPIC, challenge="private-challenge", key=VERIFY_KEY
):
    """Build a Lambda URL v2 GET verification request."""
    params = {"hub.mode": mode, "hub.topic": topic}
    if mode == "subscribe":
        params["hub.lease_seconds"] = "9999999999"
    if challenge is not None:
        params["hub.challenge"] = challenge
    if key is not None:
        params["verify_key"] = key
    return {
        "rawPath": PATH,
        "requestContext": {"http": {"method": "GET"}},
        "queryStringParameters": params,
    }


def delivery(body=BODY, *, encoded=False):
    """Build a signed Lambda URL v2 POST for the given bytes."""
    digest = hmac.new(SECRET.encode(), body, hashlib.sha1).hexdigest()
    return {
        "rawPath": PATH,
        "requestContext": {"http": {"method": "POST"}},
        "headers": {"x-hub-signature": f"sha1={digest}"},
        "isBase64Encoded": encoded,
        "body": base64.b64encode(body).decode() if encoded else body.decode(),
    }


@pytest.mark.parametrize(
    ("mode", "topic", "challenge", "status"),
    [
        ("subscribe", TOPIC, "private-challenge", 200),
        ("unsubscribe", TOPIC, "private-challenge", 200),
        ("subscribe", TOPIC + "&extra=1", "private-challenge", 404),
        ("subscribe", TOPIC.replace("allowed", "unknown"), "private-challenge", 404),
        ("unknown", TOPIC, "private-challenge", 404),
        ("subscribe", TOPIC, None, 404),
        ("subscribe", TOPIC, "", 404),
    ],
)
def test_verify_channel(aws, caplog, mode, topic, challenge, status):
    """Echo only valid challenges and log their channel and mode, not the token."""
    handler, intents, queue = aws
    event = verification(mode, topic, challenge)

    with caplog.at_level("INFO"):
        response = handler(event, None)

    assert response["statusCode"] == status
    assert response["body"] == (challenge if status == 200 else "")
    if status == 200:
        assert response["headers"]["content-type"] == "text/plain"
        assert any(
            {"event": "verification", "channel": "allowed", "mode": mode}.items()
            <= json.loads(record.message).items()
            for record in caplog.records
        )
    assert "private-challenge" not in caplog.text
    assert VERIFY_KEY not in caplog.text
    assert SECRET not in caplog.text
    assert intents.transact_write_items.call_count == int(status == 200)
    if status == 200 and mode == "unsubscribe":
        assert intents.transact_write_items.call_args.kwargs["TransactItems"][1] == {
            "Delete": {
                "TableName": "test-intents",
                "Key": {"channel_id": {"S": "lease#allowed"}},
            }
        }
    queue.send_message.assert_not_called()


@pytest.mark.parametrize(
    ("pending", "storage_error", "statuses"),
    [
        (None, False, [404]),
        (("subscribe", NOW), False, [404]),
        (("unsubscribe", NOW + 1), False, [404]),
        (("subscribe", NOW + 1), False, [200, 404]),
        (
            ("subscribe", NOW + 1),
            RuntimeError(f"storage-marker {VERIFY_KEY} private-challenge {SECRET}"),
            [503],
        ),
        (
            ("subscribe", NOW + 1),
            TransactionCanceled("ConditionalCheckFailed", "TransactionConflict"),
            [503],
        ),
        (
            ("subscribe", NOW + 1),
            TransactionCanceled("None", "ConditionalCheckFailed"),
            [503],
        ),
        (("subscribe", NOW + 1), TransactionCanceled("ConditionalCheckFailed"), [503]),
    ],
    ids=[
        "absent",
        "expired",
        "wrong-mode",
        "committed",
        "storage-error",
        "mixed",
        "second",
        "incomplete",
    ],
)
def test_pending_verification_intent(aws, caplog, pending, storage_error, statuses):
    """Require an atomic conditional delete and map its outcomes without leaks."""
    handler, intents, queue = aws

    def transact_write_items(**_kwargs):
        """Simulate the storage outcome for the test intent."""
        nonlocal pending
        if storage_error:
            raise storage_error
        if pending is None or pending[0] != "subscribe" or pending[1] <= NOW:
            raise TransactionCanceled("ConditionalCheckFailed", "None")
        pending = None

    intents.transact_write_items.side_effect = transact_write_items
    responses = [handler(verification(), None) for _ in statuses]

    assert [response["statusCode"] for response in responses] == statuses
    assert [response["body"] for response in responses] == [
        "private-challenge" if status == 200 else "" for status in statuses
    ]
    assert intents.transact_write_items.call_args_list == [
        call(
            TransactItems=[
                {
                    "Delete": {
                        "TableName": "test-intents",
                        "Key": {"channel_id": {"S": "allowed"}},
                        "ConditionExpression": "#mode = :mode AND expires_at > :now",
                        "ExpressionAttributeNames": {"#mode": "mode"},
                        "ExpressionAttributeValues": {
                            ":mode": {"S": "subscribe"},
                            ":now": {"N": str(NOW)},
                        },
                    }
                },
                {
                    "Put": {
                        "TableName": "test-intents",
                        "Item": {
                            "channel_id": {"S": "lease#allowed"},
                            "verified_at": {"N": str(NOW)},
                            "lease_seconds": {"N": "9999999999"},
                            "lease_end": {"N": str(NOW + 9999999999)},
                            "renew_at": {"N": str(NOW + 216000)},
                        },
                    }
                },
            ],
        )
    ] * len(statuses)
    queue.send_message.assert_not_called()
    for value in ("storage-marker", VERIFY_KEY, "private-challenge", SECRET):
        assert value not in caplog.text


@pytest.mark.parametrize(
    "lease", [None, "", "0", "-1", "+1", " 1", "１", "1.0", "00000000001"]
)
def test_verify_rejects_invalid_lease(aws, lease):
    """Reject missing or invalid grants before touching storage."""
    handler, intents, _ = aws
    event = verification()
    if lease is None:
        del event["queryStringParameters"]["hub.lease_seconds"]
    else:
        event["queryStringParameters"]["hub.lease_seconds"] = lease

    assert handler(event, None)["statusCode"] == 404
    intents.transact_write_items.assert_not_called()


def test_verify_stores_short_grant(aws):
    """Record an actual short grant and round the renewal offset down."""
    handler, intents, _ = aws
    event = verification()
    event["queryStringParameters"]["hub.lease_seconds"] = "00003"

    assert handler(event, None)["statusCode"] == 200
    item = intents.transact_write_items.call_args.kwargs["TransactItems"][1]["Put"][
        "Item"
    ]
    assert item["lease_seconds"] == {"N": "3"}
    assert item["lease_end"] == {"N": str(NOW + 3)}
    assert item["renew_at"] == {"N": str(NOW + 1)}


@pytest.mark.parametrize(
    ("key", "challenge", "status"),
    [
        (None, "valid", 404),
        ("0" * 64, "valid", 404),
        (VERIFY_KEY.upper(), "valid", 404),
        ("é" * 64, "valid", 404),
        (VERIFY_KEY, "<script>", 404),
        (VERIFY_KEY, "é", 404),
        (VERIFY_KEY, "a" * 513, 404),
        (VERIFY_KEY, "a" * 512, 200),
        (VERIFY_KEY, "+-./09=AZ_az", 200),
    ],
)
def test_verify_capability(aws, key, challenge, status):
    """Reject malformed verification before storage and protect echoed plaintext."""
    handler, intents, queue = aws

    response = handler(verification(challenge=challenge, key=key), None)

    assert response["statusCode"] == status
    assert response["body"] == (challenge if status == 200 else "")
    if status == 200:
        assert response["headers"]["x-content-type-options"] == "nosniff"
    assert intents.transact_write_items.call_count == int(status == 200)
    queue.send_message.assert_not_called()


@pytest.mark.parametrize(
    ("body", "encoded", "status"),
    [(b"\xff\x00\x80", True, 200), ("é".encode() * (LIMIT // 2 + 1), False, 413)],
)
def test_binary_payload_and_utf8_byte_limit(aws, body, encoded, status):
    """Preserve arbitrary signed bytes and count UTF-8 bytes, not characters."""
    handler, intents, queue = aws

    response = handler(delivery(body, encoded=encoded), None)

    assert response["statusCode"] == status
    if status == 200:
        queue.send_message.assert_called_once()
        message = json.loads(queue.send_message.call_args.kwargs["MessageBody"])
        assert base64.b64decode(message["body_b64"]) == body
    else:
        queue.send_message.assert_not_called()
    intents.transact_write_items.assert_not_called()


@pytest.mark.parametrize("secret", [None, ""])
def test_missing_deployed_secret(aws, monkeypatch, secret):
    """Fail closed before storage when the deployed secret is unavailable."""
    handler, intents, queue = aws
    if secret is None:
        monkeypatch.delenv("HUB_SECRET")
    else:
        monkeypatch.setenv("HUB_SECRET", secret)

    responses = [handler(event, None) for event in (verification(), delivery())]

    assert [response["statusCode"] for response in responses] == [503, 503]
    intents.transact_write_items.assert_not_called()
    queue.send_message.assert_not_called()


@pytest.mark.parametrize("encoded", [False, True])
def test_signed_delivery_is_durable(aws, encoded):
    """Store exact signed bytes once, using the queue's default delay."""
    handler, intents, queue = aws
    event = delivery(encoded=encoded)
    event["headers"]["X-Hub-Signature"] = event["headers"].pop("x-hub-signature")

    response = handler(event, None)

    assert response["statusCode"] == 200
    intents.transact_write_items.assert_not_called()
    queue.send_message.assert_called_once()
    kwargs = queue.send_message.call_args.kwargs
    assert set(kwargs) == {"QueueUrl", "MessageBody"}
    assert kwargs["QueueUrl"] == "test-queue"
    assert json.loads(kwargs["MessageBody"]) == {
        "version": 1,
        "body_b64": base64.b64encode(BODY).decode(),
    }


@pytest.mark.parametrize("signature", [None, "sha1=" + "z" * 40, "sha1=" + "0" * 40])
def test_rejects_bad_signature(aws, signature):
    """Reject bad signatures even with a valid verification key."""
    handler, intents, queue = aws
    event = delivery()
    event["queryStringParameters"] = {"verify_key": VERIFY_KEY}
    event["headers"] = {} if signature is None else {"x-hub-signature": signature}

    assert handler(event, None)["statusCode"] == 403
    intents.transact_write_items.assert_not_called()
    queue.send_message.assert_not_called()


@pytest.mark.parametrize(
    ("size", "encoded", "status"),
    [
        (None, True, 400),
        (LIMIT + 1, True, 413),
        (LIMIT + 2, True, 413),
        (LIMIT + 1, False, 413),
        (LIMIT, True, 200),
    ],
)
def test_body_guards(aws, size, encoded, status):
    """Reject corrupt and oversized bodies, but accept the exact byte limit."""
    handler, intents, queue = aws
    event = delivery(b"x" * (size or 1), encoded=encoded)
    if size is None:
        event["body"] = "!!!!"

    assert handler(event, None)["statusCode"] == status
    intents.transact_write_items.assert_not_called()
    assert queue.send_message.call_count == int(status == 200)


def test_service_failure_is_retryable(aws, caplog):
    """Do not acknowledge a failed enqueue or expose its exception string."""
    handler, intents, queue = aws
    queue.send_message.side_effect = RuntimeError(
        f"exception-marker {SECRET} {BODY.decode()}"
    )

    assert handler(delivery(), None)["statusCode"] == 503
    queue.send_message.assert_called_once()
    intents.transact_write_items.assert_not_called()
    assert "exception-marker" not in caplog.text
    assert SECRET not in caplog.text
    assert BODY.decode().strip() not in caplog.text


@pytest.mark.parametrize(
    ("path", "method", "status"), [("/other", "GET", 404), (PATH, "PUT", 405)]
)
def test_unsupported_route(aws, path, method, status):
    """Reject unsupported paths and methods without calling AWS."""
    handler, intents, queue = aws
    event = {"rawPath": path, "requestContext": {"http": {"method": method}}}

    assert handler(event, None)["statusCode"] == status
    intents.transact_write_items.assert_not_called()
    queue.send_message.assert_not_called()
