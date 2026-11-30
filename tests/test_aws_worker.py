"""Check the ECS task entrypoint without live services."""

import httpx2
import pytest

from tldw.config import Settings


@pytest.mark.parametrize(
    "outcome",
    [
        "text",
        "embeds",
        "crash",
        "lost",
        "busy",
        "missing",
        "missing_arn",
        "alerts",
        "unconfigured",
    ],
)
async def test_task_lifecycle(monkeypatch, outcome):
    """Validate early, fence either sender, and release before scratch cleanup."""
    from tldw import aws_worker

    events = []
    scratch = None
    monkeypatch.setenv("AWS_JOBS_TABLE", "jobs")
    monkeypatch.setenv("AWS_ARTIFACT_BUCKET", "artifacts")
    monkeypatch.setenv("AWS_WORKER_CLUSTER", "cluster")
    monkeypatch.setenv("TLDW_CANARY_VIDEO_ID", "abcdefghijk")
    monkeypatch.setenv("ECS_CONTAINER_METADATA_URI_V4", "http://metadata")
    if outcome == "missing":
        monkeypatch.delenv("ECS_CONTAINER_METADATA_URI_V4")

    def metadata_get(uri, *, timeout, trust_env):
        """Return an injected metadata identity."""
        assert uri == "http://metadata/task"
        assert timeout == 5 and not trust_env
        return httpx2.Response(
            200,
            json={} if outcome == "missing_arn" else {"TaskARN": "task"},
            request=httpx2.Request("GET", uri),
        )

    class Lock:
        """Observe lock ownership and cleanup order."""

        def __init__(self, table, cluster, task_arn, owner, db, ecs):
            """Check configuration is passed to the lock."""
            assert (table, cluster, task_arn, db, ecs) == (
                "jobs",
                "cluster",
                "task",
                "dynamodb",
                "ecs",
            )
            assert owner

        def acquire(self):
            """Return whether this task is the owner."""
            events.append("acquire")
            return outcome != "busy"

        def release(self):
            """Release while local scratch is still present."""
            assert scratch is None or scratch.is_dir()
            events.append("release")

    async def tick(settings, store, client, *, once, send, send_embeds):
        """Exercise the real sender wrappers using a selected row."""
        nonlocal scratch
        assert once
        scratch = settings.audio_dir.parent
        assert scratch.is_dir() and settings.transcript_dir.parent == scratch
        assert store.canary_video_id == "abcdefghijk"
        store.selected_video_id = "abcdefghijk"
        await (send_embeds if outcome == "embeds" else send)(client, "webhook", [])

    def intent(self, video_id):
        """Observe the intent write targeting the selected row."""
        assert video_id == "abcdefghijk"
        events.append("intent")
        if outcome == "lost":
            raise RuntimeError("not lock owner")

    async def post(client, webhook, payload):
        """Assert no outbound call can precede durable intent."""
        assert events == ["acquire", "intent"]
        events.append("post")
        if outcome == "crash":
            raise RuntimeError("crash")

    monkeypatch.setattr(aws_worker.httpx2, "get", metadata_get)
    monkeypatch.setattr(aws_worker, "WorkerLock", Lock)
    monkeypatch.setattr(aws_worker, "transcript_loop", tick)
    monkeypatch.setattr(aws_worker.DynamoJobs, "mark_send_intent", intent)
    monkeypatch.setattr(aws_worker, "discord_send", post)
    monkeypatch.setattr(aws_worker, "discord_send_embeds", post)
    settings = Settings(
        discord_webhook_url="webhook",
        openai_api_key="" if outcome == "unconfigured" else "key",
        discord_alert_user_id="12345678901234567" if outcome == "alerts" else None,
    )
    early_failure = {"missing", "missing_arn", "alerts", "unconfigured"}
    if outcome in early_failure | {"crash", "lost"}:
        with pytest.raises((ValueError, RuntimeError)):
            await aws_worker.run(settings, client_factory=lambda service: service)
    else:
        await aws_worker.run(settings, client_factory=lambda service: service)
    if outcome in early_failure:
        assert events == []
    elif outcome == "busy":
        assert events == ["acquire"]
    elif outcome == "lost":
        assert events == ["acquire", "intent", "release"]
        assert scratch is not None and not scratch.exists()
    else:
        assert events == ["acquire", "intent", "post", "release"]
        assert scratch is not None and not scratch.exists()
