"""Check the ECS task entrypoint without live services."""

import time
from uuid import UUID

import httpx2
import pytest
from test_aws_jobs import VIDEO, Dynamo, S3, captured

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

    async def post(client, webhook, payload, *, before_post):
        """Assert no outbound call can precede durable intent."""
        before_post()
        assert events == ["acquire", "intent"]
        events.append("post")
        if outcome == "crash":
            raise RuntimeError("crash")

    monkeypatch.setattr(aws_worker.httpx2, "get", metadata_get)
    monkeypatch.setattr(aws_worker, "WorkerLock", Lock)
    monkeypatch.setattr(aws_worker, "transcript_loop", tick)
    monkeypatch.setattr(aws_worker.DynamoJobs, "mark_send_intent", intent)
    monkeypatch.setattr(
        aws_worker.DynamoJobs, "check_delivery_outcome", lambda self: None
    )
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


@pytest.fixture
def delivery_tick(monkeypatch):
    """Wire fake AWS and HTTP to the real once-mode pipeline."""
    from tldw import aws_worker

    for name, value in {
        "AWS_JOBS_TABLE": "jobs",
        "AWS_ARTIFACT_BUCKET": "artifacts",
        "AWS_WORKER_CLUSTER": "cluster",
        "ECS_CONTAINER_METADATA_URI_V4": "http://metadata",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("TLDW_CANARY_VIDEO_ID", raising=False)
    key = f"transcripts/{VIDEO}.txt"
    db = Dynamo(
        captured(enqueued_at={"N": str(time.time())}, transcript_key={"S": key})
    )
    s3 = S3()
    s3.objects[key] = b""
    db.rows[VIDEO]["title"] = {"S": "long title " * 250}
    monkeypatch.setattr(aws_worker, "_task_arn", lambda url: "task")

    owner = UUID(int=1)
    monkeypatch.setattr(aws_worker, "uuid4", lambda: owner)

    def put(*, Item, **kwargs):
        """Capture the actual runtime lock owner."""
        db.owner = Item["owner"]["S"]

    db.expected_owner = owner.hex
    monkeypatch.setattr(db, "put_item", put, raising=False)
    monkeypatch.setattr(db, "delete_item", lambda **kwargs: None, raising=False)

    async def run(handler):
        """Execute a real tick with only the HTTP transport replaced."""
        client = httpx2.AsyncClient
        with monkeypatch.context() as patch:
            patch.setattr(
                aws_worker.httpx2,
                "AsyncClient",
                lambda: client(transport=httpx2.MockTransport(handler)),
            )
            await aws_worker.run(
                Settings(
                    discord_webhook_url="https://example.com/webhook",
                    openai_api_key="key",
                ),
                client_factory={"dynamodb": db, "s3": s3, "ecs": None}.__getitem__,
            )

    return db, run


@pytest.mark.parametrize("failure", ["second_chunk", "done_write"])
async def test_ambiguous_chunk_exit(delivery_tick, failure):
    """An ambiguous send exits loudly, retains intent, and cannot replay."""
    db, run = delivery_tick
    db.fail_done = failure == "done_write"
    posts = []

    def post(request):
        """Accept the first chunk and optionally reject the next one."""
        assert request.method == "POST"
        assert db.rows[VIDEO]["send_intent"] == {"BOOL": True}
        posts.append(request)
        return httpx2.Response(
            500 if failure == "second_chunk" and len(posts) == 2 else 200
        )

    with pytest.raises(RuntimeError, match=VIDEO) as error:
        await run(post)
    assert "https://" not in str(error.value)
    assert len(posts) >= 2
    assert db.rows[VIDEO]["send_intent"] == {"BOOL": True}
    assert db.rows[VIDEO]["status"] == {"S": "pending"}
    assert db.rows[VIDEO]["next_attempt_at"] == {"N": "5"}
    count = len(posts)
    await run(post)
    assert len(posts) == count


async def test_retry_rechecks_ownership(delivery_tick):
    """A 429 never triggers another POST if ownership has changed."""
    db, run = delivery_tick
    posts = []

    def post(request):
        """Lose ownership after the first POST and request a retry."""
        posts.append(request)
        db.owner = "replacement"
        return httpx2.Response(
            429 if len(posts) == 1 else 200, headers={"Retry-After": "0"}
        )

    with pytest.raises(RuntimeError, match=VIDEO):
        await run(post)
    assert len(posts) == 1
    assert db.rows[VIDEO]["send_intent"] == {"BOOL": True}
