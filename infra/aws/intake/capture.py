"""Turn authenticated YouTube deliveries from SQS into DynamoDB jobs."""

import base64
import json
import logging
import os
import re
from functools import cache
from typing import Any
from urllib.parse import parse_qs, urlsplit

from tldw.feed import VideoEntry, parse_atom

_LOGGER = logging.getLogger(__name__)
_MAX_BODY = 128 * 1024
_MAX_ENCODED_BODY = 4 * ((_MAX_BODY + 2) // 3)
_CHANNEL_ID = re.compile(r"UC[A-Za-z0-9_-]{22}")
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


@cache
def _client() -> Any:
    """Reuse the Lambda runtime's DynamoDB client."""
    import boto3  # ty: ignore[import-not-found]

    return boto3.client("dynamodb")


def _config() -> tuple[set[str], str]:
    """Read a nonempty allowlist and job table, rejecting malformed settings."""
    channels = {value.strip() for value in os.environ["CHANNEL_IDS"].split(",")}
    if not all(_CHANNEL_ID.fullmatch(channel) for channel in channels):
        raise ValueError("invalid CHANNEL_IDS")
    table = os.environ["JOBS_TABLE"].strip()
    if not table:
        raise ValueError("missing JOBS_TABLE")
    return channels, table


def _entries(message: dict[str, Any]) -> list[VideoEntry]:
    """Decode a bounded version-one delivery and check its Atom structure."""
    envelope = json.loads(message["body"])
    if type(envelope["version"]) is not int or envelope["version"] != 1:
        raise ValueError("unsupported delivery version")
    encoded = envelope["body_b64"]
    if not isinstance(encoded, str) or len(encoded) > _MAX_ENCODED_BODY:
        raise ValueError("invalid encoded delivery")
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) > _MAX_BODY:
        raise ValueError("delivery exceeds size limit")
    return parse_atom(raw, strict_root=True)


def _is_short(url: str) -> bool:
    """Classify supported YouTube URLs without opening or storing them."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or parts.username is not None:
        raise ValueError("invalid YouTube URL")
    if host == "youtu.be" and _VIDEO_ID.fullmatch(parts.path.removeprefix("/")):
        return False
    if host == "youtube.com" or host.endswith(".youtube.com"):
        if parts.path.startswith("/shorts/") and _VIDEO_ID.fullmatch(
            parts.path.removeprefix("/shorts/")
        ):
            return True
        if parts.path == "/watch":
            ids = parse_qs(parts.query, keep_blank_values=True).get("v", [])
            if len(ids) == 1 and _VIDEO_ID.fullmatch(ids[0]):
                return False
    raise ValueError("invalid YouTube video link")


def _store(entry: VideoEntry, table: str, enqueued_at: int) -> None:
    """Write the pending job once, preserving any earlier job state."""
    item = {
        "video_id": {"S": entry.video_id},
        "channel_id": {"S": entry.channel_id},
        "channel_name": {"S": entry.channel_name},
        "title": {"S": entry.title},
        "url": {"S": f"https://www.youtube.com/watch?v={entry.video_id}"},
        "topic_id": {"S": "default"},
        "status": {"S": "pending"},
        "attempts": {"N": "0"},
        "enqueued_at": {"N": str(enqueued_at)},
        "next_attempt_at": {"N": str(enqueued_at + 300)},
    }
    if entry.published is not None:
        item["published"] = {"S": entry.published}
    db = _client()
    try:
        db.put_item(
            TableName=table, Item=item, ConditionExpression="attribute_not_exists(video_id)"
        )
    except db.exceptions.ConditionalCheckFailedException:
        return


def _capture(message: dict[str, Any]) -> None:
    """Filter a delivery and enqueue jobs for eligible entries."""
    channels, table = _config()
    entries = _entries(message)
    enqueued_at = int(message["attributes"]["SentTimestamp"]) // 1000
    for entry in entries:
        if not _CHANNEL_ID.fullmatch(entry.channel_id):
            raise ValueError("invalid channel ID")
        if entry.channel_id not in channels:
            continue
        if not _VIDEO_ID.fullmatch(entry.video_id):
            raise ValueError("invalid video ID")
        if not _is_short(entry.url):
            _store(entry, table, enqueued_at)


def handler(event: dict[str, Any], context: Any) -> dict[str, list[dict[str, str]]]:
    """Report failed messages to SQS while processing the rest of the batch."""
    failures = []
    for message in event["Records"]:
        try:
            _capture(message)
        except Exception:
            _LOGGER.warning("capture failed for an SQS record")
            failures.append({"itemIdentifier": message["messageId"]})
    return {"batchItemFailures": failures}
