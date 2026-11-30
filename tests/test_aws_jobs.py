"""Exercise worker queue state against injected DynamoDB and S3 clients."""

from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tldw.aws_artifacts import ArtifactCache
from tldw.aws_lock import WorkerLock
from tldw.config import Settings
from tldw.queue import TerminalState

VIDEO = "abcdefghijk"
OTHER = "ABCDEFGHIJK"


def captured(video=VIDEO, due=5, **extra):
    """Build a row in the intake writer's format."""
    return {
        "video_id": {"S": video},
        "url": {"S": f"https://www.youtube.com/watch?v={video}"},
        "channel_id": {"S": "channel"},
        "channel_name": {"S": "Channel"},
        "title": {"S": "Title"},
        "published": {"S": "2026-11-29"},
        "topic_id": {"S": "default"},
        "status": {"S": "pending"},
        "attempts": {"N": "0"},
        "enqueued_at": {"N": "1"},
        "next_attempt_at": {"N": str(due)},
        **extra,
    }


class Rejected(RuntimeError):
    """A failed transaction condition."""


class Dynamo:
    """Expose paginated reads and apply conditional writes to low-level items."""

    def __init__(self, *rows):
        """Initialize a table with a live owner and capture rows."""
        self.rows = {row["video_id"]["S"]: row for row in rows}
        self.owner = "owner"
        self.expected_owner = "owner"
        self.fail_done = False

    def get_item(self, *, TableName, Key, ConsistentRead):
        """Read the current job."""
        assert TableName == "jobs" and ConsistentRead
        return {"Item": self.rows.get(Key["video_id"]["S"], {})}

    def scan(self, *, TableName, ConsistentRead, ExclusiveStartKey=None):
        """Return one row per page in insertion order."""
        assert TableName == "jobs" and ConsistentRead
        keys = list(self.rows)
        start = (
            keys.index(ExclusiveStartKey["video_id"]["S"]) + 1
            if ExclusiveStartKey
            else 0
        )
        result = {"Items": [self.rows[key] for key in keys[start : start + 1]]}
        if start + 1 < len(keys):
            result["LastEvaluatedKey"] = {"video_id": {"S": keys[start]}}
        return result

    def transact_write_items(self, *, TransactItems):
        """Apply a transaction only if both the lock and job predicates hold."""
        fence, change = TransactItems
        lock = fence["ConditionCheck"]
        assert (
            lock
            == WorkerLock(
                "jobs", "cluster", "task", self.expected_owner, self, None
            ).condition_check()["ConditionCheck"]
        )
        update = change.get("Update", change.get("ConditionCheck"))
        video = update["Key"]["video_id"]["S"]
        row = self.rows.get(video, {})
        values = update["ExpressionAttributeValues"]
        names = update["ExpressionAttributeNames"]
        for condition in update["ConditionExpression"].split(" AND "):
            if condition.startswith("attribute_not_exists("):
                holds = names.get(condition[21:-1], condition[21:-1]) not in row
            elif condition.startswith("attribute_exists("):
                holds = names.get(condition[17:-1], condition[17:-1]) in row
            else:
                name, value = condition.split(" = ")
                holds = row.get(names.get(name, name)) == values[value]
            if not holds or self.owner != self.expected_owner:
                raise Rejected
        if "ConditionCheck" in change:
            return
        if self.fail_done and {"S": "DONE"} in values.values():
            raise Rejected
        operation = ""
        tokens = iter(update["UpdateExpression"].replace(",", "").split())
        for part in tokens:
            if part in {"SET", "REMOVE", "ADD"}:
                operation = part
                continue
            field = names.get(part, part)
            if operation == "SET":
                assert next(tokens) == "="
                row[field] = values[next(tokens)]
            elif operation == "ADD":
                value = values[next(tokens)]["N"]
                row[field] = {
                    "N": str(int(row.get(field, {"N": "0"})["N"]) + int(value))
                }
            else:
                row.pop(field, None)


class S3:
    """Store durable bytes independently of either worker's scratch path."""

    def __init__(self):
        """Initialize an empty bucket."""
        self.objects = {}

    def upload_file(self, filename, bucket, key):
        """Persist bytes at the requested key."""
        assert bucket == "artifacts"
        self.objects[key] = Path(filename).read_bytes()

    def download_file(self, bucket, key, filename):
        """Rehydrate bytes from the requested key."""
        assert bucket == "artifacts"
        if key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        Path(filename).write_bytes(self.objects[key])


def queue(db, s3, scratch, **kwargs):
    """Create an independent worker queue backed by the same durable clients."""
    from tldw.aws_jobs import DynamoJobs

    lock = WorkerLock("jobs", "cluster", "task", "owner", db, None)
    kwargs.setdefault("giveup_seconds", Settings().giveup_seconds)
    return DynamoJobs(lock, ArtifactCache(s3, "artifacts", scratch), **kwargs)


def test_paginated_due_selection(tmp_path):
    """Select the earliest due default job, not legacy, intent, or future rows."""
    db = Dynamo(
        captured("lllllllllll", 0, status={"S": "legacy_terminal"}),
        captured("iiiiiiiiiii", 0, send_intent={"BOOL": True}),
        captured("fffffffffff", 20),
        captured("ttttttttttt", 0, topic_id={"S": "other"}),
        captured(OTHER, 7),
        captured(),
    )
    record = queue(db, S3(), tmp_path).next_due(now=10, topic_ids=("default",))
    assert record is not None
    assert (record.video_id, record.title, record.published, record.topic_id) == (
        VIDEO,
        "Title",
        "2026-11-29",
        "default",
    )


def test_checkpoint_resume_and_retry(tmp_path):
    """Restore durable files with new scratch and preserve independent counters."""
    db, s3 = Dynamo(captured()), S3()
    first = queue(db, s3, tmp_path / "first")
    audio = tmp_path / "a.webm"
    audio.write_bytes(b"audio")
    first.mark_attempt(VIDEO, now=6)
    first.reschedule(
        VIDEO, audio_path=str(audio), next_attempt_at=8, rate_limit_streak=2
    )
    audio.unlink()
    retry = queue(db, s3, tmp_path / "retry")
    assert retry.next_due(now=7) is None
    restored = retry.next_due(now=8)
    assert restored and restored.audio_path
    assert Path(restored.audio_path).read_bytes() == b"audio"
    transcript = tmp_path / "t.txt"
    transcript.write_text("transcript")
    retry.reschedule(VIDEO, transcript_path=str(transcript))
    retry.mark_llm_attempt(VIDEO)
    transcript.unlink()
    final = queue(db, s3, tmp_path / "last").next_due(now=9)
    assert final and final.transcript_path
    assert Path(final.transcript_path).read_text() == "transcript"
    assert (
        final.attempts,
        final.last_attempt_at,
        final.llm_attempts,
        final.rate_limit_streak,
    ) == (1, 6, 1, 2)
    assert (
        "audio_path" not in db.rows[VIDEO] and "transcript_path" not in db.rows[VIDEO]
    )


def test_send_intent_fence(tmp_path):
    """Permit DONE only after intent and never reschedule an ambiguous send."""
    db = Dynamo(captured(), captured(OTHER))
    store = queue(db, S3(), tmp_path)
    with pytest.raises(Rejected):
        store.mark_terminal(VIDEO, TerminalState.DONE)
    store.mark_send_intent(VIDEO)
    with pytest.raises(Rejected):
        store.reschedule(VIDEO, next_attempt_at=10)
    assert db.rows[VIDEO]["next_attempt_at"] == {"N": "5"}
    record = store.next_due(now=100)
    assert record and record.video_id == OTHER
    store.mark_terminal(VIDEO, TerminalState.DONE, detail="llm_embeds")
    assert db.rows[VIDEO]["terminal_state"] == {"S": "DONE"}
    assert db.rows[VIDEO]["detail"] == {"S": "llm_embeds"}


@pytest.mark.parametrize(
    "checkpoint", ["missing", "expired", "transcript", "transient"]
)
def test_missing_checkpoint_does_not_starve_second_job(
    tmp_path, monkeypatch, checkpoint
):
    """Only missing required data is cleared; expiry and transcripts bypass audio."""
    audio = f"audio/{VIDEO}.webm"
    transcript = f"transcripts/{VIDEO}.txt"
    first = captured(audio_key={"S": audio})
    s3 = S3()
    if checkpoint == "transcript":
        first["transcript_key"] = {"S": transcript}
        s3.objects[transcript] = b"transcript"
    if checkpoint == "expired":
        first["enqueued_at"] = {"N": "-172800"}
    second = captured(OTHER, due=6)
    db = Dynamo(first, second)
    store = queue(db, s3, tmp_path)
    if checkpoint == "transient":

        def unavailable(*args):
            """Simulate a retryable failure rather than an absent object."""
            raise ClientError({"Error": {"Code": "503"}}, "HeadObject")

        monkeypatch.setattr(s3, "download_file", unavailable)
        with pytest.raises(ClientError, match="503"):
            store.next_due(now=7)
        assert first["audio_key"] == {"S": audio}
        assert first["next_attempt_at"] == {"N": "5"}
        return

    record = store.next_due(now=7)
    if checkpoint == "missing":
        assert record is None or record.video_id == OTHER
        assert "audio_key" not in first
        assert 7 < float(first["next_attempt_at"]["N"]) < float("inf")
        record = store.next_due(now=7)
        assert record and record.video_id == OTHER
    else:
        assert record and record.video_id == VIDEO and record.audio_path is None
        assert bool(record.transcript_path) == (checkpoint == "transcript")
        assert first["audio_key"] == {"S": audio}


def test_mixed_terminal_row_rejected(tmp_path):
    """A pending status cannot override an existing terminal marker."""
    row = captured(terminal_state={"S": "DONE"})
    store = queue(Dynamo(row, captured(OTHER, due=6)), S3(), tmp_path)
    record = store.next_due(now=7)
    assert record and record.video_id == OTHER
    with pytest.raises(Rejected):
        store.mark_send_intent(VIDEO)
    with pytest.raises(Rejected):
        store.reschedule(VIDEO, next_attempt_at=20)


def test_lost_owner_and_crash(tmp_path):
    """A stale worker cannot write, and a successor cannot drain a crash after intent."""
    db = Dynamo(captured())
    store = queue(db, S3(), tmp_path)
    store.mark_send_intent(VIDEO)
    db.owner = "successor"
    with pytest.raises(Rejected):
        store.mark_terminal(VIDEO, TerminalState.DONE)
    assert "terminal_state" not in db.rows[VIDEO]
    assert queue(db, S3(), tmp_path / "successor").next_due(now=100) is None


def test_canary_only(tmp_path):
    """Canary mode never selects another pending job, even if it is earlier due."""
    db = Dynamo(captured(OTHER, 1), captured(VIDEO, 8))
    store = queue(db, S3(), tmp_path, canary_video_id=VIDEO)
    assert store.next_due(now=7) is None
    record = store.next_due(now=8)
    assert record and record.video_id == VIDEO
    assert db.rows[OTHER] == captured(OTHER, 1)
