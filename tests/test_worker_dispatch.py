"""Exercise the scheduled launcher without contacting AWS."""

from pathlib import Path
from unittest.mock import Mock

import pytest

CLUSTER = "arn:aws:ecs:us-east-1:123456789012:cluster/worker"
DEFINITION = "arn:aws:ecs:us-east-1:123456789012:task-definition/worker:7"
OWNER = "arn:aws:ecs:us-east-1:123456789012:task/worker/owner"
LOCK_KEY = {"video_id": {"S": "!worker_lock"}}
LOCK_ROW = {**LOCK_KEY, "task_arn": {"S": OWNER}, "owner": {"S": "nonce"}}
EVENT = {"time": "2026-01-02T12:00:00Z"}
NOW = 1767355260


@pytest.fixture
def aws(monkeypatch):
    """Inject clients, a fixed clock, and Lambda configuration."""
    source = Path(__file__).resolve().parents[1] / "infra/aws/worker"
    if source.is_dir():
        monkeypatch.syspath_prepend(str(source))
    import dispatch  # ty: ignore[import-not-found]

    monkeypatch.setenv("AWS_JOBS_TABLE", "jobs")
    monkeypatch.setenv("WORKER_CLUSTER_ARN", CLUSTER)
    monkeypatch.setenv("WORKER_TASK_DEFINITION_ARN", DEFINITION)
    monkeypatch.setenv("WORKER_SECURITY_GROUP", "sg-worker")
    monkeypatch.setenv("WORKER_SUBNETS", "subnet-a, subnet-b")
    db, ecs = Mock(), Mock()
    db.scan.return_value = {"Items": [{"video_id": {"S": "abcdefghijk"}}]}
    db.get_item.return_value = {}
    ecs.run_task.return_value = {"tasks": [{"taskArn": OWNER}], "failures": []}
    monkeypatch.setattr(dispatch, "_client", {"dynamodb": db, "ecs": ecs}.__getitem__)
    monkeypatch.setattr(dispatch, "_now", lambda: NOW)
    return dispatch.handler, db, ecs


@pytest.mark.parametrize("has_due_job", [False, True])
def test_empty_and_paginated_scan(aws, has_due_job):
    """Continue through filtered-out pages and launch only for due default work."""
    handler, db, ecs = aws
    cursor = {"video_id": {"S": "previous"}}
    db.scan.side_effect = [
        {"Items": [], "LastEvaluatedKey": cursor},
        {"Items": [{"video_id": {"S": "abcdefghijk"}}] if has_due_job else []},
    ]

    handler(EVENT, None)

    first, second = [call.kwargs for call in db.scan.call_args_list]
    assert "ExclusiveStartKey" not in first
    assert second.pop("ExclusiveStartKey") == cursor
    assert first == second
    assert first["TableName"] == "jobs"
    assert first["ConsistentRead"] is True
    expression = first["FilterExpression"]
    for key, value in first.get("ExpressionAttributeNames", {}).items():
        expression = expression.replace(key, value)
    for key, value in first["ExpressionAttributeValues"].items():
        expression = expression.replace(key, next(iter(value.values())))
    assert set(expression.split(" AND ")) == {
        "status = pending",
        "topic_id = default",
        f"next_attempt_at <= {NOW}",
        "attribute_not_exists(terminal_state)",
        "attribute_not_exists(legacy_terminal_state)",
        "attribute_not_exists(send_intent)",
    }
    assert ecs.run_task.call_count == int(has_due_job)
    assert {call[0] for call in db.mock_calls} <= {"scan", "get_item"}


@pytest.mark.parametrize("status", ["PROVISIONING", "RUNNING", "STOPPING", "STOPPED"])
def test_owner_lifecycle(aws, status):
    """Only a confirmed stopped owner allows a launch."""
    handler, db, ecs = aws
    db.get_item.return_value = {"Item": LOCK_ROW}
    ecs.describe_tasks.return_value = {
        "tasks": [{"taskArn": OWNER, "lastStatus": status}],
        "failures": [],
    }

    handler(EVENT, None)

    db.get_item.assert_called_once_with(TableName="jobs", Key=LOCK_KEY, ConsistentRead=True)
    ecs.describe_tasks.assert_called_once_with(cluster=CLUSTER, tasks=[OWNER])
    assert ecs.run_task.call_count == int(status == "STOPPED")
    assert {call[0] for call in db.mock_calls} <= {"scan", "get_item"}


def test_launch_is_slot_idempotent(aws, monkeypatch):
    """Use the same token for one UTC slot and vary it by slot, revision, and cluster."""
    handler, _, ecs = aws

    handler(EVENT, None)
    handler({"time": "2026-01-02T06:00:59-06:00"}, None)
    handler({"time": "2026-01-02T12:01:00Z"}, None)
    monkeypatch.setenv("WORKER_TASK_DEFINITION_ARN", DEFINITION.replace(":7", ":8"))
    handler(EVENT, None)
    monkeypatch.setenv("WORKER_TASK_DEFINITION_ARN", DEFINITION)
    monkeypatch.setenv("WORKER_CLUSTER_ARN", CLUSTER + "-new")
    handler(EVENT, None)

    first, repeat, minute, revision, cluster = [call.kwargs for call in ecs.run_task.call_args_list]
    assert first == repeat
    assert len({call["clientToken"] for call in (first, minute, revision, cluster)}) == 4
    assert 0 < len(first.pop("clientToken")) <= 64
    assert first == {
        "cluster": CLUSTER,
        "taskDefinition": DEFINITION,
        "count": 1,
        "launchType": "FARGATE",
        "networkConfiguration": {
            "awsvpcConfiguration": {
                "assignPublicIp": "ENABLED",
                "securityGroups": ["sg-worker"],
                "subnets": ["subnet-a", "subnet-b"],
            }
        },
    }


@pytest.mark.parametrize(
    "failure",
    [
        "time", "naive-time", "lock-row", "scan", "lock", "describe", "missing",
        "wrong-owner", "run", "rejected", "empty", "multiple",
    ],
)
def test_failure_closed(aws, failure, caplog):
    """Do not launch on uncertain state; reject failed or non-singleton launches."""
    handler, db, ecs = aws
    secret = "sensitive AWS details"
    if failure == "scan":
        db.scan.side_effect = RuntimeError(secret)
    if failure == "lock":
        db.get_item.side_effect = RuntimeError(secret)
    if failure == "lock-row":
        db.get_item.return_value = {"Item": LOCK_KEY}
    if failure in {"describe", "missing"}:
        db.get_item.return_value = {"Item": LOCK_ROW}
        ecs.describe_tasks.side_effect = RuntimeError(secret) if failure == "describe" else None
        ecs.describe_tasks.return_value = {"tasks": [], "failures": [{"reason": "MISSING"}]}
    if failure == "wrong-owner":
        db.get_item.return_value = {"Item": LOCK_ROW}
        ecs.describe_tasks.return_value = {
            "tasks": [{"taskArn": OWNER + "-other", "lastStatus": "STOPPED"}],
            "failures": [],
        }
    if failure == "run":
        ecs.run_task.side_effect = RuntimeError(secret)
    if failure == "rejected":
        ecs.run_task.return_value["failures"] = [{"detail": secret}]
    if failure == "empty":
        ecs.run_task.return_value["tasks"] = []
    if failure == "multiple":
        ecs.run_task.return_value["tasks"] *= 2

    event = {
        "time": {"time": "not ISO"},
        "naive-time": {"time": "2026-01-02T12:00:00"},
    }.get(failure, EVENT)
    with pytest.raises((ValueError, RuntimeError)) as error:
        handler(event, None)

    assert secret not in str(error.value)
    assert secret not in caplog.text
    assert ecs.run_task.call_count == int(failure in {"run", "rejected", "empty", "multiple"})
    if failure in {"time", "naive-time"}:
        assert not db.mock_calls
