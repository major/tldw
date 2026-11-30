"""DynamoDB queue adapter for the single-tick AWS worker."""

import time
from collections.abc import Collection
from typing import Any

from botocore.exceptions import ClientError

from tldw.aws_artifacts import ArtifactCache, ArtifactKind
from tldw.aws_lock import WorkerLock
from tldw.queue import FailureAlert, QueueRecord, TerminalState

_TERMINAL_MARKERS = ("legacy_terminal_state", "terminal_state")
_MISSING_CHECKPOINT_DELAY = 60.0


class DynamoJobs:
    """Read captured jobs and fence every queue mutation to the lock holder."""

    def __init__(
        self,
        lock: WorkerLock,
        artifacts: ArtifactCache,
        *,
        giveup_seconds: float,
        canary_video_id: str | None = None,
    ) -> None:
        """Bind a lock and its table to this task's artifact cache."""
        self.lock = lock
        self.artifacts = artifacts
        self.giveup_seconds = giveup_seconds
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
                    or any(field in row for field in _TERMINAL_MARKERS)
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
        video_id = selected["video_id"]["S"]
        audio_path = transcript_path = None
        if now - float(selected["enqueued_at"]["N"]) <= self.giveup_seconds:
            kind: ArtifactKind = (
                "transcript" if "transcript_key" in selected else "audio"
            )
            pointer = f"{kind}_key"
            if pointer in selected:
                key = selected[pointer]["S"]
                try:
                    path = str(self.artifacts.restore(video_id, kind, key))
                except ClientError as exc:
                    if exc.response.get("Error", {}).get("Code") not in {
                        "404",
                        "NoSuchKey",
                        "NotFound",
                    }:
                        raise
                    self._update(
                        video_id,
                        fields={
                            "next_attempt_at": {
                                "N": str(now + _MISSING_CHECKPOINT_DELAY)
                            }
                        },
                        remove=pointer,
                        expected_pointer=key,
                    )
                    return None
                if kind == "transcript":
                    transcript_path = path
                else:
                    audio_path = path
        record = self._record(selected, audio_path, transcript_path)
        self.selected_video_id = record.video_id
        return record

    def _record(
        self, row: dict[str, Any], audio_path: str | None, transcript_path: str | None
    ) -> QueueRecord:
        """Decode capture fields alongside the local checkpoint, if needed."""
        return QueueRecord(
            video_id=row["video_id"]["S"],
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
            transcript_path=transcript_path,
            audio_path=audio_path,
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
        expected_pointer: str | None = None,
        done: bool = False,
    ) -> None:
        """Apply a conditional update without recreating or reopening a job."""
        names: dict[str, str] = {}
        values: dict[str, Any] = {}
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
        condition = ""
        if expected_pointer is not None:
            condition = " AND #remove = :pointer"
            values[":pointer"] = {"S": expected_pointer}
        self._fenced_job(
            video_id,
            require_intent=done,
            condition_suffix=condition,
            update_expression=" ".join(parts),
            names=names,
            values=values,
        )

    def _fenced_job(
        self,
        video_id: str,
        *,
        require_intent: bool,
        condition_suffix: str = "",
        update_expression: str | None = None,
        names: dict[str, str] | None = None,
        values: dict[str, Any] | None = None,
    ) -> None:
        """Atomically check the exact lock owner and the pending job state."""
        names = {"#status": "status", **(names or {})}
        values = {":pending": {"S": "pending"}, **(values or {})}
        conditions = ["#status = :pending"]
        conditions.extend(
            f"attribute_not_exists({field})" for field in _TERMINAL_MARKERS
        )
        if require_intent:
            conditions.append("send_intent = :intent")
            values[":intent"] = {"BOOL": True}
        else:
            conditions.append("attribute_not_exists(send_intent)")
        request = {
            "TableName": self.lock.table,
            "Key": {"video_id": {"S": video_id}},
            "ConditionExpression": " AND ".join(conditions) + condition_suffix,
            "ExpressionAttributeNames": names,
            "ExpressionAttributeValues": values,
        }
        action = "ConditionCheck"
        if update_expression is not None:
            action = "Update"
            request["UpdateExpression"] = update_expression
        self.lock.db.transact_write_items(
            TransactItems=[self.lock.condition_check(), {action: request}]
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

    def check_send_intent(self, video_id: str) -> None:
        """Fence another POST without modifying the job or its existing intent."""
        self._fenced_job(video_id, require_intent=True)

    def check_delivery_outcome(self) -> None:
        """Report selected jobs with intent but no durable DONE for reconciliation."""
        if (video_id := self.selected_video_id) is None:
            return
        message = f"Discord delivery outcome needs reconciliation for video {video_id}"
        try:
            row = self.lock.db.get_item(
                TableName=self.lock.table,
                Key={"video_id": {"S": video_id}},
                ConsistentRead=True,
            ).get("Item", {})
        except Exception:
            raise RuntimeError(message) from None
        if row.get("send_intent") == {"BOOL": True} and not (
            row.get("status") == {"S": "terminal"}
            and row.get("terminal_state") == {"S": TerminalState.DONE.value}
        ):
            raise RuntimeError(message)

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
