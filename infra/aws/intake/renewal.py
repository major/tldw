"""Claim and request renewal for managed YouTube WebSub subscriptions."""

import os
import time
from functools import cache
from typing import Any

_WINDOW = 600
_SAFE_LEAD = 4800


@cache
def _client() -> Any:
    """Reuse the Lambda runtime's DynamoDB client."""
    import boto3  # ty: ignore[import-not-found]

    return boto3.client("dynamodb")


def _channels(name: str) -> set[str]:
    """Read distinct nonempty channel IDs from a CSV environment value."""
    return {
        channel
        for entry in os.environ.get(name, "").split(",")
        if (channel := entry.strip())
    }


def _claim(db: Any, table: str, channel: str, now: int) -> bool:
    """Record a request and reserve its verification intent together."""
    timestamp = {"N": str(now)}
    try:
        db.transact_write_items(
            TransactItems=[
                {
                    "Update": {
                        "TableName": table,
                        "Key": {"channel_id": {"S": f"lease#{channel}"}},
                        "UpdateExpression": "SET requested_at = :now",
                        "ConditionExpression": (
                            "(attribute_not_exists(renew_at) OR renew_at <= :now) AND "
                            "(attribute_not_exists(requested_at) OR requested_at <= :cutoff)"
                        ),
                        "ExpressionAttributeValues": {
                            ":now": timestamp,
                            ":cutoff": {"N": str(now - _WINDOW)},
                        },
                    }
                },
                {
                    "Put": {
                        "TableName": table,
                        "Item": {
                            "channel_id": {"S": channel},
                            "mode": {"S": "subscribe"},
                            "expires_at": {"N": str(now + _WINDOW)},
                        },
                        "ConditionExpression": "attribute_not_exists(channel_id) OR expires_at <= :now",
                        "ExpressionAttributeValues": {":now": timestamp},
                    }
                },
            ]
        )
    except db.exceptions.TransactionCanceledException as error:
        reasons = error.response.get("CancellationReasons")
        if isinstance(reasons, list) and len(reasons) == 2:
            codes = [reason.get("Code") for reason in reasons]
            if "ConditionalCheckFailed" in codes and all(
                code in ("None", "ConditionalCheckFailed") for code in codes
            ):
                return False
        raise
    return True


def handler(event: dict[str, Any], context: Any) -> None:
    """Renew eligible subscriptions and report sanitized incident counts."""
    managed = _channels("MANAGED_CHANNEL_IDS")
    if not managed:
        return
    callback_url = os.environ.get("CALLBACK_URL", "")
    secret = os.environ.get("HUB_SECRET", "")
    table = os.environ.get("PENDING_INTENTS_TABLE", "")
    if (
        not managed <= _channels("CHANNEL_IDS")
        or not callback_url.strip()
        or "?" in callback_url
        or "#" in callback_url
        or not secret
        or not table.strip()
    ):
        raise RuntimeError("Invalid renewal settings")
    try:
        clock = time.time()
        # ⏱️ Keep both the current timestamp and the intent expiry within DynamoDB precision.
        if not clock >= 0:
            raise ValueError
        now = int(clock)
        if now + _WINDOW >= 10**38:
            raise ValueError
        from websub_request import request_subscription

        db = _client()
    except Exception:
        raise RuntimeError("Renewal initialization failed") from None

    failures = overdue = short = 0
    for channel in sorted(managed):
        try:
            row = db.get_item(
                TableName=table,
                Key={"channel_id": {"S": f"lease#{channel}"}},
                ConsistentRead=True,
            ).get("Item", {})
            if "requested_at" in row:
                overdue += int(row["requested_at"]["N"]) <= now - _WINDOW
            if "renew_at" in row:
                renew_at = int(row["renew_at"]["N"])
                short += int(row["lease_end"]["N"]) - renew_at < _SAFE_LEAD
                if renew_at > now:
                    continue
            if _claim(db, table, channel, now):
                request_subscription(channel, callback_url, secret)
        except Exception:
            failures += 1
    if failures or overdue or short:
        raise RuntimeError(
            f"Renewal incidents: failures={failures}, overdue={overdue}, short={short}"
        )
