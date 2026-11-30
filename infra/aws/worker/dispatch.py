"""Launch a Fargate worker for due jobs without taking ownership of them."""

import hashlib
import os
import re
from datetime import UTC, datetime
from functools import cache
from time import time as _now
from typing import Any

_EVENT_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})"
)


@cache
def _client(service: str) -> Any:
    """Reuse clients provided by the Lambda runtime."""
    import boto3

    return boto3.client(service)


def _slot(event: dict[str, Any]) -> str:
    """Return the UTC minute of a scheduled EventBridge event."""
    value = event.get("time")
    message = "Expected an ISO timestamp with a timezone in event time"
    if not isinstance(value, str) or not _EVENT_TIME.fullmatch(value):
        raise ValueError(message)
    try:
        stamp = datetime.fromisoformat(value).astimezone(UTC)
    except (ValueError, OverflowError):
        raise ValueError(message) from None
    return stamp.isoformat(timespec="minutes")


def _has_due_job(db: Any, table: str) -> bool:
    """Read consistently until a filtered scan page contains a due job."""
    request = {
        "TableName": table,
        "ConsistentRead": True,
        "FilterExpression": (
            "#status = :pending AND topic_id = :topic AND next_attempt_at <= :now "
            "AND attribute_not_exists(terminal_state) "
            "AND attribute_not_exists(legacy_terminal_state) "
            "AND attribute_not_exists(send_intent)"
        ),
        "ExpressionAttributeNames": {"#status": "status"},
        "ExpressionAttributeValues": {
            ":pending": {"S": "pending"},
            ":topic": {"S": "default"},
            ":now": {"N": str(_now())},
        },
        "ProjectionExpression": "video_id",
    }
    try:
        while True:
            page = db.scan(**request)
            if page["Items"]:
                return True
            cursor = page.get("LastEvaluatedKey")
            if not cursor:
                return False
            # 🔎 A filtered page can be empty before the scan is complete.
            request["ExclusiveStartKey"] = cursor
    except Exception:
        raise RuntimeError("Could not scan for due worker jobs") from None


def _owner_allows_launch(db: Any, ecs: Any, table: str, cluster: str) -> bool:
    """Allow launch only when the lock is absent or ECS confirms its owner stopped."""
    try:
        lock = db.get_item(
            TableName=table, Key={"video_id": {"S": "!worker_lock"}}, ConsistentRead=True
        )
        if "Item" not in lock:
            return True
        row = lock["Item"]
        task_arn, owner = row["task_arn"]["S"], row["owner"]["S"]
        if not all(isinstance(value, str) and value.strip() for value in (task_arn, owner)):
            raise ValueError
        result = ecs.describe_tasks(cluster=cluster, tasks=[task_arn])
        tasks = result["tasks"]
        if not result.get("failures") and len(tasks) == 1 and tasks[0]["taskArn"] == task_arn:
            status = tasks[0]["lastStatus"]
            if isinstance(status, str) and status:
                return status == "STOPPED"
    except Exception:
        raise RuntimeError("Could not confirm worker lock owner") from None
    raise RuntimeError("Could not confirm worker lock owner")


def handler(event: dict[str, Any], context: Any) -> None:
    """Launch at most one task for this slot and exact task definition."""
    slot = _slot(event)
    table = os.environ["AWS_JOBS_TABLE"]
    db = _client("dynamodb")
    if not _has_due_job(db, table):
        return
    cluster = os.environ["WORKER_CLUSTER_ARN"]
    ecs = _client("ecs")
    if not _owner_allows_launch(db, ecs, table, cluster):
        return

    definition = os.environ["WORKER_TASK_DEFINITION_ARN"]
    token = hashlib.sha256(f"{slot}\n{cluster}\n{definition}".encode()).hexdigest()
    network = {
        "awsvpcConfiguration": {
            "assignPublicIp": "ENABLED",
            "securityGroups": [os.environ["WORKER_SECURITY_GROUP"]],
            "subnets": [subnet.strip() for subnet in os.environ["WORKER_SUBNETS"].split(",")],
        }
    }
    try:
        result = ecs.run_task(
            cluster=cluster,
            taskDefinition=definition,
            clientToken=token,
            count=1,
            launchType="FARGATE",
            networkConfiguration=network,
        )
        if not result.get("failures") and len(result["tasks"]) == 1:
            return
    except Exception:
        raise RuntimeError("Could not launch exactly one worker task") from None
    raise RuntimeError("Could not launch exactly one worker task")
