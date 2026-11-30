"""Coordinate AWS workers through a DynamoDB lock fenced by ECS task identity."""

from dataclasses import dataclass
from typing import Any


def _key() -> dict[str, Any]:
    """Build the reserved DynamoDB key."""
    return {"video_id": {"S": "!worker_lock"}}


def _match(task_arn: str, owner: str) -> dict[str, Any]:
    """Build a condition that matches both parts of a lock identity."""
    return {
        "ConditionExpression": "#task = :task AND #owner = :owner",
        "ExpressionAttributeNames": {"#task": "task_arn", "#owner": "owner"},
        "ExpressionAttributeValues": {":task": {"S": task_arn}, ":owner": {"S": owner}},
    }


def _is_conflict(error: Exception) -> bool:
    """Recognize the low-level client's conditional failure without boto imports."""
    return (
        getattr(error, "response", {}).get("Error", {}).get("Code")
        == "ConditionalCheckFailedException"
    )


@dataclass(frozen=True)
class WorkerLock:
    """Own and fence a lock for a single ECS task and worker identity."""

    table: str
    cluster: str
    task_arn: str
    owner: str
    db: Any
    ecs: Any

    def __post_init__(self) -> None:
        """Reject an empty lock identity before making any AWS calls."""
        if not self.task_arn.strip() or not self.owner.strip():
            raise ValueError("Worker lock requires a task ARN and owner")

    def _put(self, condition: dict[str, Any]) -> bool:
        """Write our identity if the supplied condition still holds."""
        item = {**_key(), "task_arn": {"S": self.task_arn}, "owner": {"S": self.owner}}
        try:
            self.db.put_item(TableName=self.table, Item=item, **condition)
        except Exception as error:
            if _is_conflict(error):
                return False
            raise
        return True

    def _task_status(self, task_arn: str) -> str:
        """Return a confirmed status without exposing ECS response details."""
        message = "Could not confirm worker lock task status in ECS"
        try:
            result = self.ecs.describe_tasks(cluster=self.cluster, tasks=[task_arn])
            tasks = result["tasks"]
            if not result.get("failures") and len(tasks) == 1 and tasks[0]["taskArn"] == task_arn:
                status = tasks[0]["lastStatus"]
                if status in ("RUNNING", "STOPPED"):
                    return status
        except Exception:
            raise RuntimeError(message) from None
        raise RuntimeError(message)

    def acquire(self) -> bool:
        """Acquire an empty lock or replace only a confirmed stopped task."""
        if self._put({"ConditionExpression": "attribute_not_exists(video_id)"}):
            return True

        row = self.db.get_item(TableName=self.table, Key=_key(), ConsistentRead=True).get("Item")
        if row is None:
            return False
        try:
            task_arn, owner = row["task_arn"]["S"], row["owner"]["S"]
            if not isinstance(task_arn, str) or not task_arn.strip():
                raise ValueError
            if not isinstance(owner, str) or not owner.strip():
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("Worker lock row has an invalid identity") from None
        if (task_arn, owner) == (self.task_arn, self.owner):
            return True
        if self._task_status(task_arn) == "RUNNING":
            return False
        return self._put(_match(task_arn, owner))

    def release(self) -> None:
        """Delete the lock only if it still belongs to this worker."""
        try:
            self.db.delete_item(TableName=self.table, Key=_key(), **_match(self.task_arn, self.owner))
        except Exception as error:
            if not _is_conflict(error):
                raise

    def condition_check(self) -> dict[str, Any]:
        """Build a transaction action that fences writes to the current lock holder."""
        return {
            "ConditionCheck": {
                "TableName": self.table,
                "Key": _key(),
                **_match(self.task_arn, self.owner),
            }
        }
