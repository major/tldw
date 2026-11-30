"""DynamoDB queue adapter for the single-tick AWS worker."""

import time
from collections.abc import Collection
from typing import Any

from tldw.aws_artifacts import ArtifactCache, ArtifactKind
from tldw.aws_lock import WorkerLock
from tldw.queue import FailureAlert, QueueRecord, TerminalState


class DynamoJobs:
    """Read captured jobs and fence every queue mutation to the lock holder."""

    def __init__(
        self,
        lock: WorkerLock,
        artifacts: ArtifactCache,
        *,
        canary_video_id: str | None = None,
    ) -> None:
        """Bind a lock and its table to this task's artifact cache."""
        self.lock = lock
        self.artifacts = artifacts
        self.canary_video_id = canary_video_id
        self.selected_video_id: str | None = None

    def next_due(
        self, *, now: float | None = None, topic_ids: Collection[str] | None = None
    ) -> QueueRecord | None:
        """Find the oldest eligible default-topic job across all scan pages."""
        self.selected_video_id = None
        if topic_ids is not None and "default" not in topic_ids:
            return None
        now = time.time() if now is None else now
        selected = None
        oldest = None
        cursor = {}
        while True:
            page = self.lock.db.scan(
                TableName=self.lock.table, ConsistentRead=True, **cursor
            )
            for row in page.get("Items", []):
                if (
                    row.get("status") != {"S": "pending"}
                    or "send_intent" in row
                    or "legacy_terminal_state" in row
                    or row.get("topic_id") != {"S": "default"}
                ):
                    continue
                video_id = row["video_id"]["S"]
                if (
                    self.canary_video_id is not None
                    and video_id != self.canary_video_id
                ):
                    continue
                due = float(row["next_attempt_at"]["N"])
                order = (due, video_id)
                if due <= now and (oldest is None or order < oldest):
                    selected, oldest = row, order
            if not (key := page.get("LastEvaluatedKey")):
                break
            cursor = {"ExclusiveStartKey": key}
        if selected is None:
            return None
        record = self._record(selected)
        self.selected_video_id = record.video_id
        return record

    def _record(self, row: dict[str, Any]) -> QueueRecord:
        """Decode capture fields and restore any durable checkpoints."""
        video_id = row["video_id"]["S"]

        def restore(kind: ArtifactKind) -> str | None:
            """Return a local copy only for a saved key."""
            item = row.get(f"{kind}_key")
            return (
                str(self.artifacts.restore(video_id, kind, item["S"])) if item else None
            )

        return QueueRecord(
            video_id=video_id,
            url=row["url"]["S"],
            channel_id=row["channel_id"]["S"],
            channel_name=row["channel_name"]["S"],
            title=row["title"]["S"],
            published=row.get("published", {}).get("S"),
            enqueued_at=float(row["enqueued_at"]["N"]),
            attempts=int(row.get("attempts", {}).get("N", "0")),
            last_attempt_at=float(row["last_attempt_at"]["N"])
            if "last_attempt_at" in row
            else None,
            next_attempt_at=float(row["next_attempt_at"]["N"]),
            transcript_path=restore("transcript"),
            audio_path=restore("audio"),
            terminal_state=None,
            detail=row.get("detail", {}).get("S"),
            rate_limit_streak=int(row.get("rate_limit_streak", {}).get("N", "0")),
            llm_attempts=int(row.get("llm_attempts", {}).get("N", "0")),
            topic_id=row["topic_id"]["S"],
        )

    def _update(
        self,
        video_id: str,
        *,
        fields: dict[str, Any] | None = None,
        increment: str | None = None,
        remove: str | None = None,
        done: bool = False,
    ) -> None:
        """Apply a conditional update without recreating or reopening a job."""
        names = {"#status": "status"}
        values: dict[str, Any] = {":pending": {"S": "pending"}}
        parts = []
        assignments = []
        for index, (field, value) in enumerate((fields or {}).items()):
            name, token = f"#f{index}", f":v{index}"
            names[name], values[token] = field, value
            assignments.append(f"{name} = {token}")
        if assignments:
            parts.append("SET " + ", ".join(assignments))
        if remove:
            names["#remove"] = remove
            parts.append("REMOVE #remove")
        if increment:
            names["#counter"], values[":one"] = increment, {"N": "1"}
            parts.append("ADD #counter :one")
        if not parts:
            return
        intent_check = "attribute_not_exists(send_intent)"
        if done:
            intent_check = "send_intent = :intent"
            values[":intent"] = {"BOOL": True}
        self.lock.db.transact_write_items(
            TransactItems=[
                self.lock.condition_check(),
                {
                    "Update": {
                        "TableName": self.lock.table,
                        "Key": {"video_id": {"S": video_id}},
                        "ConditionExpression": (
                            "#status = :pending AND attribute_not_exists(legacy_terminal_state)"
                            f" AND {intent_check}"
                        ),
                        "UpdateExpression": " ".join(parts),
                        "ExpressionAttributeNames": names,
                        "ExpressionAttributeValues": values,
                    }
                },
            ]
        )

    def _checkpoint(
        self,
        video_id: str,
        next_attempt_at: float | None,
        audio_path: str | None,
        transcript_path: str | None,
    ) -> dict[str, Any]:
        """Upload artifacts before including their keys in the database update."""
        fields = {}
        if next_attempt_at is not None:
            fields["next_attempt_at"] = {"N": str(next_attempt_at)}
        if audio_path is not None:
            fields["audio_key"] = {
                "S": self.artifacts.save(video_id, "audio", audio_path)
            }
        if transcript_path is not None:
            fields["transcript_key"] = {
                "S": self.artifacts.save(video_id, "transcript", transcript_path)
            }
        return fields

    def mark_attempt(
        self,
        video_id: str,
        *,
        now: float | None = None,
        next_attempt_at: float | None = None,
        transcript_path: str | None = None,
        audio_path: str | None = None,
    ) -> None:
        """Count one download attempt and optionally checkpoint progress."""
        fields = self._checkpoint(
            video_id, next_attempt_at, audio_path, transcript_path
        )
        fields["last_attempt_at"] = {"N": str(time.time() if now is None else now)}
        self._update(video_id, fields=fields, increment="attempts")

    def mark_llm_attempt(self, video_id: str) -> None:
        """Count an LLM attempt independently of download attempts."""
        self._update(video_id, increment="llm_attempts")

    def reschedule(
        self,
        video_id: str,
        *,
        next_attempt_at: float | None = None,
        transcript_path: str | None = None,
        audio_path: str | None = None,
        rate_limit_streak: int | None = None,
        now: float | None = None,
    ) -> None:
        """Checkpoint progress without changing attempt counters."""
        fields = self._checkpoint(
            video_id, next_attempt_at, audio_path, transcript_path
        )
        if rate_limit_streak is not None:
            fields["rate_limit_streak"] = {"N": str(rate_limit_streak)}
        self._update(video_id, fields=fields)

    def clear_audio_path(self, video_id: str) -> None:
        """Forget the durable audio pointer."""
        self._update(video_id, remove="audio_key")

    def mark_send_intent(self, video_id: str) -> None:
        """Make the job non-drainable before any Discord side effect."""
        self._update(video_id, fields={"send_intent": {"BOOL": True}})

    def mark_terminal(
        self, video_id: str, state: TerminalState, *, detail: str | None = None
    ) -> None:
        """Complete this job without reopening it or masking ambiguous delivery."""
        fields = {"status": {"S": "terminal"}, "terminal_state": {"S": state.value}}
        if detail is not None:
            fields["detail"] = {"S": detail}
        self._update(
            video_id,
            fields=fields,
            remove="detail" if detail is None else None,
            done=state == TerminalState.DONE,
        )

    def enqueue_failure_alert(
        self,
        video_id: str,
        stage: str,
        reason: str,
        retrying: bool,
        *,
        now: float | None = None,
    ) -> None:
        """Reject unsupported failure alert persistence."""
        raise NotImplementedError("AWS failure alerts are not supported")

    def next_failure_alert(
        self, *, topic_ids: Collection[str] | None = None
    ) -> FailureAlert | None:
        """Reject unsupported failure alert reads."""
        raise NotImplementedError("AWS failure alerts are not supported")

    def mark_failure_alert_sent(
        self, video_id: str, stage: str, *, now: float | None = None
    ) -> None:
        """Reject unsupported failure alert updates."""
        raise NotImplementedError("AWS failure alerts are not supported")
