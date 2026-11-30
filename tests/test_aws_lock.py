"""Exercise the worker lock without AWS calls."""

from typing import Any

import pytest

from tldw.aws_lock import WorkerLock

KEY = {"video_id": {"S": "!worker_lock"}}
MINE = {**KEY, "task_arn": {"S": "mine"}, "owner": {"S": "me"}}
PRIOR = {**KEY, "task_arn": {"S": "prior"}, "owner": {"S": "them"}}


class Conflict(Exception):
    """Mimic the conditional failure returned by DynamoDB."""

    response = {"Error": {"Code": "ConditionalCheckFailedException"}}


class Database:
    """Model the reserved row and concurrent replacement before CAS."""

    row: dict[str, Any] | None = None
    race = False

    def get_item(self, **kwargs: Any) -> dict[str, Any]:
        """Return the reserved row only on a strongly consistent read."""
        assert kwargs == {"TableName": "videos", "Key": KEY, "ConsistentRead": True}
        return {"Item": self.row} if self.row else {}

    def matches(self, kwargs: dict[str, Any]) -> bool:
        """Evaluate the condition against the current row."""
        expression = kwargs["ConditionExpression"]
        names = kwargs.get("ExpressionAttributeNames", {})
        for alias, name in names.items():
            expression = expression.replace(alias, name)
        if expression == "attribute_not_exists(video_id)":
            return self.row is None
        if self.race:
            self.row = {**PRIOR, "owner": {"S": "racer"}}
        values = kwargs["ExpressionAttributeValues"]
        comparisons = {}
        for clause in expression.split(" AND "):
            field, value = clause.split("=")
            comparisons[field.strip()] = values[value.strip()]
        assert set(comparisons) == {"task_arn", "owner"}
        return self.row is not None and all(self.row[k] == v for k, v in comparisons.items())

    def put_item(self, **kwargs: Any) -> None:
        """Write only if the condition matches."""
        assert kwargs["TableName"] == "videos"
        assert kwargs["Item"] == MINE
        if not self.matches(kwargs):
            raise Conflict
        self.row = kwargs["Item"]

    def delete_item(self, **kwargs: Any) -> None:
        """Delete only if the condition matches."""
        assert kwargs["TableName"] == "videos"
        assert kwargs["Key"] == KEY
        if not self.matches(kwargs):
            raise Conflict
        self.row = None


class Tasks:
    """Return the configured ECS answer for the prior task."""

    def __init__(self, result: Any = None) -> None:
        """Store the configured result; None means no call is expected."""
        self.result = result

    def describe_tasks(self, **kwargs: Any) -> Any:
        """Check the lookup and return the response or raise its error."""
        assert kwargs == {"cluster": "cluster", "tasks": ["prior"]}
        assert self.result is not None
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_first_acquire_and_idempotent() -> None:
    """Acquire once and accept the same owner and task on retry."""
    db = Database()
    lock = WorkerLock("videos", "cluster", "mine", "me", db, Tasks())

    assert lock.acquire() is True
    assert lock.acquire() is True
    assert db.row == MINE


@pytest.mark.parametrize(
    ("result", "running"),
    [
        ({"tasks": [{"taskArn": "prior", "lastStatus": "RUNNING"}]}, True),
        ({"tasks": [{"taskArn": "prior", "lastStatus": "UNKNOWN"}]}, False),
        ({"tasks": [{"taskArn": "different", "lastStatus": "STOPPED"}]}, False),
        ({"tasks": []}, False),
        ({"tasks": [{"taskArn": "prior", "lastStatus": "STOPPED"}], "failures": [{}]}, False),
        (OSError("private detail"), False),
    ],
)
def test_running_or_unconfirmed_owner(result: Any, running: bool) -> None:
    """Keep the occupied row unless ECS confirms its exact task stopped."""
    db = Database()
    db.row = PRIOR
    lock = WorkerLock("videos", "cluster", "mine", "me", db, Tasks(result))

    if running:
        assert lock.acquire() is False
    else:
        with pytest.raises(RuntimeError) as error:
            lock.acquire()
        assert "private detail" not in str(error.value)
        assert "prior" not in str(error.value)
    assert db.row == PRIOR


@pytest.mark.parametrize("race", [False, True])
def test_stopped_owner_cas(race: bool) -> None:
    """Reclaim a stopped task only while the old row still matches."""
    db = Database()
    db.row = PRIOR
    db.race = race
    ecs = Tasks({"tasks": [{"taskArn": "prior", "lastStatus": "STOPPED"}], "failures": []})
    lock = WorkerLock("videos", "cluster", "mine", "me", db, ecs)

    assert lock.acquire() is (not race)
    assert db.row == ({**PRIOR, "owner": {"S": "racer"}} if race else MINE)


@pytest.mark.parametrize(("task", "owner"), [("mine", "me"), ("mine", "other"), ("other", "me"), ("", "me"), ("mine", "")])
def test_release_and_fence(task: str, owner: str) -> None:
    """Require both identity fields for fencing and release."""
    db = Database()
    db.row = MINE
    if not task or not owner:
        with pytest.raises(ValueError):
            WorkerLock("videos", "cluster", task, owner, db, Tasks())
        assert db.row == MINE
        return
    lock = WorkerLock("videos", "cluster", task, owner, db, Tasks())
    owns_row = task == "mine" and owner == "me"

    check = lock.condition_check()["ConditionCheck"]
    assert check["TableName"] == "videos"
    assert check["Key"] == KEY
    assert db.matches(check) is owns_row
    lock.release()
    assert db.row == (None if owns_row else MINE)
