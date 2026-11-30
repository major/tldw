"""Exercise scheduled renewal without AWS or the hub."""

import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from test_aws_intake import CALLBACK_DIR, NOW, TransactionCanceled

URL = "https://callback.example/pubsub/callback"
SECRET = "private-secret"


def lease(**fields):
    """Encode numeric attributes as returned by DynamoDB."""
    return {"Item": {key: {"N": str(value)} for key, value in fields.items()}}


@pytest.fixture
def aws(monkeypatch):
    """Install deterministic storage and hub seams."""
    monkeypatch.syspath_prepend(str(CALLBACK_DIR))
    import renewal  # ty: ignore[import-not-found]

    for key, value in {
        "CHANNEL_IDS": "one,two,unmanaged",
        "MANAGED_CHANNEL_IDS": "one",
        "CALLBACK_URL": URL,
        "HUB_SECRET": SECRET,
        "PENDING_INTENTS_TABLE": "intents",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(time, "time", lambda: NOW)
    db = Mock()
    db.exceptions.TransactionCanceledException = TransactionCanceled
    db.get_item.return_value = {}
    request = Mock()
    monkeypatch.setitem(
        sys.modules, "websub_request", SimpleNamespace(request_subscription=request)
    )
    monkeypatch.setattr(renewal, "_client", Mock(return_value=db))
    return renewal.handler, db, request


@pytest.mark.parametrize("row", [{}, lease(renew_at=NOW, lease_end=NOW + 4800)])
def test_unknown_or_due_requests_subscription(aws, row):
    """Strongly read and claim only a managed, due channel before requesting."""
    handler, db, request = aws
    db.get_item.return_value = row
    request.side_effect = lambda *_args: db.transact_write_items.assert_called_once()

    handler({"ignored": True}, None)

    db.get_item.assert_called_once_with(
        TableName="intents", Key={"channel_id": {"S": "lease#one"}}, ConsistentRead=True
    )
    update, put = db.transact_write_items.call_args.kwargs["TransactItems"]
    assert update["Update"] == {
        "TableName": "intents",
        "Key": {"channel_id": {"S": "lease#one"}},
        "UpdateExpression": "SET requested_at = :now",
        "ConditionExpression": (
            "(attribute_not_exists(renew_at) OR renew_at <= :now) AND "
            "(attribute_not_exists(requested_at) OR requested_at <= :cutoff)"
        ),
        "ExpressionAttributeValues": {
            ":now": {"N": str(NOW)},
            ":cutoff": {"N": str(NOW - 600)},
        },
    }
    assert put["Put"] == {
        "TableName": "intents",
        "Item": {
            "channel_id": {"S": "one"},
            "mode": {"S": "subscribe"},
            "expires_at": {"N": str(NOW + 600)},
        },
        "ConditionExpression": "attribute_not_exists(channel_id) OR expires_at <= :now",
        "ExpressionAttributeValues": {":now": {"N": str(NOW)}},
    }
    request.assert_called_once_with("one", URL, SECRET)


@pytest.mark.parametrize(
    "codes",
    [None, ("ConditionalCheckFailed", "None"), ("None", "ConditionalCheckFailed")],
)
def test_not_due_or_busy_skips(aws, codes):
    """Skip a future deadline, a lost claim, or an active intent."""
    handler, db, request = aws
    if codes is None:
        db.get_item.return_value = lease(renew_at=NOW + 1, lease_end=NOW + 6000)
    else:
        db.transact_write_items.side_effect = TransactionCanceled(*codes)

    handler({}, None)

    assert db.transact_write_items.call_count == int(codes is not None)
    request.assert_not_called()


def test_overdue_verification_reports_failure_after_retry(aws):
    """A new request does not erase evidence of an overdue verification."""
    handler, db, request = aws
    db.get_item.return_value = lease(requested_at=NOW - 600)

    with pytest.raises(RuntimeError, match="overdue"):
        handler({}, None)

    request.assert_called_once_with("one", URL, SECRET)


@pytest.mark.parametrize("stage", ["post", "read", "mixed", "unknown"])
def test_channel_failure_does_not_block_peers(aws, monkeypatch, caplog, stage):
    """Keep processing and surface non-benign failures without input leaks."""
    handler, db, request = aws
    monkeypatch.setenv("MANAGED_CHANNEL_IDS", "one,two")
    private = RuntimeError(f"{SECRET} {URL}")
    if stage == "post":
        request.side_effect = [private, None]
    elif stage == "read":
        db.get_item.side_effect = [private, {}]
    else:
        codes = (
            ("ConditionalCheckFailed", "TransactionConflict")
            if stage == "mixed"
            else ()
        )
        db.transact_write_items.side_effect = [TransactionCanceled(*codes), None]

    with pytest.raises(RuntimeError, match="fail") as error:
        handler({}, None)

    assert request.call_args_list == (
        [call("one", URL, SECRET)] if stage == "post" else []
    ) + [call("two", URL, SECRET)]
    for value in (SECRET, URL):
        assert value not in caplog.text
        assert value not in str(error.value)


@pytest.mark.parametrize(
    ("key", "value", "invalid"),
    [
        ("MANAGED_CHANNEL_IDS", "", False),
        ("MANAGED_CHANNEL_IDS", "one,private-input", True),
        ("CHANNEL_IDS", "", True),
        ("CALLBACK_URL", URL + "?private-input", True),
        ("CALLBACK_URL", "", True),
        ("HUB_SECRET", "", True),
        ("PENDING_INTENTS_TABLE", "", True),
        (None, -1, True),
    ],
)
def test_invalid_or_empty_managed_set(aws, monkeypatch, caplog, key, value, invalid):
    """Reject bad settings or clock values before storage, without echoing input."""
    handler, db, request = aws
    if key is None:
        monkeypatch.setattr(time, "time", lambda: value)
    else:
        monkeypatch.setenv(key, value)

    if invalid:
        with pytest.raises(RuntimeError) as error:
            handler({}, None)
        assert "private-input" not in str(error.value) + caplog.text
    else:
        handler({}, None)

    assert not db.mock_calls
    request.assert_not_called()


def test_short_granted_lease_alerts(aws):
    """Flag an unsafe verified lease even before its renewal is due."""
    handler, db, request = aws
    db.get_item.return_value = lease(
        verified_at=NOW, lease_seconds=9598, renew_at=NOW + 4799, lease_end=NOW + 9598
    )

    with pytest.raises(RuntimeError, match="short"):
        handler({}, None)

    db.transact_write_items.assert_not_called()
    request.assert_not_called()
