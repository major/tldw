"""Exercise the Lambda URL handler without contacting AWS."""

import base64
import hashlib
import hmac
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

CALLBACK_DIR = Path(__file__).resolve().parents[1] / "infra/aws/intake"
PATH = "/pubsub/callback"
TOPIC = "https://www.youtube.com/xml/feeds/videos.xml?channel_id=allowed"
SECRET = "test secret"
BODY = "<feed>café</feed>\r\n".encode()
LIMIT = 128 * 1024


@pytest.fixture
def aws(monkeypatch):
    """Load the standalone handler as Lambda does and substitute AWS clients."""
    monkeypatch.syspath_prepend(str(CALLBACK_DIR))
    import callback  # ty: ignore[import-not-found]

    monkeypatch.setenv("CHANNEL_IDS", "other,allowed")
    monkeypatch.setenv("HUB_SECRET_ARN", "test-arn")
    monkeypatch.setenv("QUEUE_URL", "test-queue")
    secrets = Mock()
    secrets.get_secret_value.return_value = {"SecretString": SECRET}
    queue = Mock()
    monkeypatch.setattr(callback, "_client", {"secretsmanager": secrets, "sqs": queue}.__getitem__)
    return callback.handler, secrets, queue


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
    handler, secrets, queue = aws
    event = {
        "rawPath": PATH,
        "requestContext": {"http": {"method": "GET"}},
        "queryStringParameters": {"hub.mode": mode, "hub.topic": topic},
    }
    if challenge is not None:
        event["queryStringParameters"]["hub.challenge"] = challenge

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
    secrets.get_secret_value.assert_not_called()
    queue.send_message.assert_not_called()


@pytest.mark.parametrize("encoded", [False, True])
def test_signed_delivery_is_durable(aws, encoded):
    """Store exact signed bytes once, using the queue's default delay."""
    handler, secrets, queue = aws
    event = delivery(encoded=encoded)
    event["headers"]["X-Hub-Signature"] = event["headers"].pop("x-hub-signature")

    response = handler(event, None)

    assert response["statusCode"] == 200
    secrets.get_secret_value.assert_called_once_with(SecretId="test-arn")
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
    """Reject all bad signatures and skip secret lookup for malformed ones."""
    handler, secrets, queue = aws
    event = delivery()
    event["headers"] = {} if signature is None else {"x-hub-signature": signature}

    assert handler(event, None)["statusCode"] == 403
    assert secrets.get_secret_value.call_count == int(signature == "sha1=" + "0" * 40)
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
    handler, secrets, queue = aws
    event = delivery(b"x" * (size or 1), encoded=encoded)
    if size is None:
        event["body"] = "!!!!"

    assert handler(event, None)["statusCode"] == status
    assert secrets.get_secret_value.call_count == int(status == 200)
    assert queue.send_message.call_count == int(status == 200)


@pytest.mark.parametrize("service", ["secrets", "queue"])
def test_service_failure_is_retryable(aws, caplog, service):
    """Do not acknowledge failed AWS calls or expose their exception strings."""
    handler, secrets, queue = aws
    operation = secrets.get_secret_value if service == "secrets" else queue.send_message
    operation.side_effect = RuntimeError(f"exception-marker {SECRET} {BODY.decode()}")

    assert handler(delivery(), None)["statusCode"] == 503
    operation.assert_called_once()
    assert queue.send_message.call_count == int(service == "queue")
    assert "exception-marker" not in caplog.text
    assert SECRET not in caplog.text
    assert BODY.decode().strip() not in caplog.text


@pytest.mark.parametrize(("path", "method", "status"), [("/other", "GET", 404), (PATH, "PUT", 405)])
def test_unsupported_route(aws, path, method, status):
    """Reject unsupported paths and methods without calling AWS."""
    handler, secrets, queue = aws
    event = {"rawPath": path, "requestContext": {"http": {"method": method}}}

    assert handler(event, None)["statusCode"] == status
    secrets.get_secret_value.assert_not_called()
    queue.send_message.assert_not_called()
