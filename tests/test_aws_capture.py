"""Exercise capture without contacting AWS."""

import base64
import json
from unittest.mock import Mock

import pytest

from test_aws_intake import CALLBACK_DIR

CHANNEL = "UC" + "a" * 22
UNKNOWN = "UC" + "b" * 22
FIRST = "abcdefghijk"
SECOND = "12345678901"
OK = {"batchItemFailures": []}
FAILED = {"batchItemFailures": [{"itemIdentifier": "msg"}]}


class Duplicate(Exception):
    """Represent DynamoDB's modeled conditional exception."""


def entry(video=FIRST, channel=CHANNEL, url=None):
    """Build an Atom entry with a watch link by default."""
    if url is None:
        url = f"https://www.youtube.com/watch?v={video}"
    return (
        f"<entry><yt:videoId>{video}</yt:videoId><yt:channelId>{channel}</yt:channelId>"
        f'<link rel="alternate" href="{url}"/><title>A title</title>'
        "<author><name>A channel</name></author>"
        "<published>2026-01-02T12:00:00Z</published></entry>"
    )


def feed(*entries):
    """Wrap notifications in an Atom feed."""
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:yt="http://www.youtube.com/xml/schemas/2015">'
        + "".join(entries)
        + "</feed>"
    )


def record(xml, *, version=1, message_id="msg", body_b64=None):
    """Wrap a delivery in the SQS event source format."""
    raw = xml.encode() if isinstance(xml, str) else xml
    return {
        "messageId": message_id,
        "attributes": {"SentTimestamp": "1767355200999"},
        "body": json.dumps(
            {
                "version": version,
                "body_b64": (
                    base64.b64encode(raw).decode() if body_b64 is None else body_b64
                ),
            }
        ),
    }


@pytest.fixture
def aws(monkeypatch):
    """Install configuration and a modeled DynamoDB client seam."""
    monkeypatch.syspath_prepend(str(CALLBACK_DIR))
    import capture  # ty: ignore[import-not-found]

    monkeypatch.setenv("CHANNEL_IDS", f"{CHANNEL}, UC{'c' * 22}")
    monkeypatch.setenv("JOBS_TABLE", "jobs")
    db = Mock()
    db.exceptions.ConditionalCheckFailedException = Duplicate
    monkeypatch.setattr(capture, "_client", lambda: db)
    return capture.handler, db


def test_capture_stores_jobs_and_preserves_first_write(aws):
    """Retry a partial write without replacing an already advanced job."""
    handler, db = aws
    message = record(feed(entry(url=f"https://youtu.be/{FIRST}?si=share"), entry(SECOND)))
    rows = {}

    def put(*, TableName, Item, ConditionExpression):
        """Model a conditional write and a one-time service failure."""
        assert TableName == "jobs"
        assert ConditionExpression == "attribute_not_exists(video_id)"
        key = Item["video_id"]["S"]
        if key in rows:
            raise Duplicate
        if key == SECOND and rows[FIRST]["status"] == {"S": "pending"}:
            raise RuntimeError("temporary storage failure")
        rows[key] = Item

    db.put_item.side_effect = put

    assert handler({"Records": [message]}, None) == FAILED
    assert rows == {
        FIRST: {
            "video_id": {"S": FIRST},
            "channel_id": {"S": CHANNEL},
            "channel_name": {"S": "A channel"},
            "title": {"S": "A title"},
            "url": {"S": f"https://www.youtube.com/watch?v={FIRST}"},
            "published": {"S": "2026-01-02T12:00:00Z"},
            "topic_id": {"S": "default"},
            "status": {"S": "pending"},
            "attempts": {"N": "0"},
            "enqueued_at": {"N": "1767355200"},
            "next_attempt_at": {"N": "1767355500"},
        }
    }
    rows[FIRST]["status"] = {"S": "completed"}

    assert handler({"Records": [message]}, None) == OK
    assert rows[FIRST]["status"] == {"S": "completed"}
    assert rows[SECOND]["status"] == {"S": "pending"}


@pytest.mark.parametrize(
    "xml",
    [
        feed(entry(video="ignored", channel=UNKNOWN, url="https://example.org/")),
        feed(entry(url=f"https://m.youtube.com/shorts/{FIRST}")),
        feed(),
        feed('<at:deleted-entry xmlns:at="http://purl.org/atompub/tombstones/1.0"/>'),
    ],
)
def test_capture_filters(aws, xml):
    """A filtered notification is acknowledged without storage."""
    handler, db = aws

    assert handler({"Records": [record(xml)]}, None) == OK
    db.put_item.assert_not_called()


@pytest.mark.parametrize(
    "message",
    [
        record(feed(), version=True),
        record(feed(), version=1.0),
        record(feed(), version=2),
        record(feed(), body_b64="%%%="),
        record(b" " * (128 * 1024 + 1)),
        record(b"\xff"),
        record("<feed"),
        record('<other xmlns="http://www.w3.org/2005/Atom"/>'),
        record(feed('<entry xmlns="urn:not-atom"/>')),
        record(feed(entry(channel="malformed"))),
        record(feed(entry(video="ébcdefghijk"))),
        record(feed(entry(url="https://youtube.com.example.org/watch?v=abcdefghijk"))),
        record(feed(entry(url="https://www.youtube.com/watch"))),
    ],
)
def test_capture_rejects_malformed_record(aws, message):
    """Malformed deliveries are retried and never stored."""
    handler, db = aws

    assert handler({"Records": [message]}, None) == FAILED
    db.put_item.assert_not_called()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("CHANNEL_IDS", None),
        ("CHANNEL_IDS", ""),
        ("CHANNEL_IDS", f"{CHANNEL},broken"),
        ("CHANNEL_IDS", f"{CHANNEL},"),
        ("JOBS_TABLE", None),
    ],
)
def test_capture_requires_configuration(aws, monkeypatch, key, value):
    """Missing or malformed configuration fails closed."""
    handler, db = aws
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)

    assert handler({"Records": [record(feed(entry()))]}, None) == FAILED
    db.put_item.assert_not_called()


def test_capture_isolates_failed_message(aws):
    """A bad record does not prevent a later valid record from committing."""
    handler, db = aws
    good = record(
        feed(entry().replace("<published>2026-01-02T12:00:00Z</published>", "")),
        message_id="good",
    )

    assert handler({"Records": [record("<broken"), good]}, None) == FAILED
    db.put_item.assert_called_once()
    assert "published" not in db.put_item.call_args.kwargs["Item"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [(Duplicate(), OK), (RuntimeError("ConditionalCheckFailedException"), FAILED)],
)
def test_capture_duplicate_vs_storage_error(aws, error, expected):
    """Only the modeled conditional exception is acknowledged as a duplicate."""
    handler, db = aws
    db.put_item.side_effect = error

    assert handler({"Records": [record(feed(entry()))]}, None) == expected
    db.put_item.assert_called_once()
