"""Characterize durable topic routing in the queue."""

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from helpers import make_capturing_transport, make_settings, make_takeaways, make_video_entry
from tldw import alerts, worker
from tldw.app import create_app
from tldw.async_queue import AsyncQueueStore
from tldw.outputs import Layout
from tldw.queue import QueueStore, TerminalState, open_store
from tldw.topics import load_topics


@pytest.fixture
def topic_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create two independent topics and their destinations."""
    monkeypatch.setenv("WEBHOOK_ONE", "https://example.test/one")
    monkeypatch.setenv("WEBHOOK_TWO", "https://example.test/two")
    (tmp_path / "one.txt").write_text("first prompt")
    (tmp_path / "two.txt").write_text("second prompt")
    path = tmp_path / "topics.yml"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "topics": {
                    "default": {
                        "channels": [{"channel_id": "UCabcdefghijklmnopqrstuv"}],
                        "prompt": {"file": "one.txt"},
                        "discord": {"webhook_env": "WEBHOOK_ONE"},
                    },
                    "second": {
                        "channels": [{"channel_id": "UCABCDEFGHIJKLMNOPQRSTUV"}],
                        "prompt": {"file": "two.txt"},
                        "discord": {"webhook_env": "WEBHOOK_TWO"},
                    },
                },
            }
        )
    )
    return path


def atom(video: str, channel: str) -> bytes:
    """Create one small Atom delivery."""
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:yt="http://www.youtube.com/xml/schemas/2015"><entry>'
        f"<yt:videoId>{video}</yt:videoId><yt:channelId>{channel}</yt:channelId>"
        f'<title>Title</title><link rel="alternate" href="https://youtube.com/watch?v={video}"/>'
        "<author><name>Feed name</name></author></entry></feed>"
    ).encode()


def test_duplicate_keeps_original_topic_and_filters_due(tmp_path: Path) -> None:
    """Duplicate notifications cannot change a saved route."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    entry = make_video_entry("video")

    # Act
    assert store.enqueue(entry, now=1, topic_id="first")
    assert not store.enqueue(entry, now=2, topic_id="second")

    # Assert
    assert store.next_due(now=3, topic_ids=[]) is None
    assert store.next_due(now=3, topic_ids=["second"]) is None
    record = store.next_due(now=3, topic_ids=["first"])
    assert record is not None and record.topic_id == "first"
    store.close()


def test_terminal_alert_keeps_topic_and_is_filterable(tmp_path: Path) -> None:
    """An alert remains routable after its video becomes terminal."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry("video"), now=1, topic_id="first")
    store.enqueue_failure_alert("video", "download", "failed", False, now=2)
    store.mark_terminal("video", TerminalState.GIVE_UP_NEVER)

    # Act
    alert = store.next_failure_alert(topic_ids=["first"])

    # Assert
    assert store.next_failure_alert(topic_ids=[]) is None
    assert store.next_failure_alert(topic_ids=["second"]) is None
    assert alert is not None and alert.topic_id == "first"
    store.close()


def test_migration_preserves_old_rows(tmp_path: Path) -> None:
    """A genuinely pre-topic database retains artifacts and terminal state."""
    # Arrange
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE videos (video_id TEXT PRIMARY KEY, url TEXT NOT NULL, "
            "channel_id TEXT NOT NULL, channel_name TEXT NOT NULL, title TEXT NOT NULL, "
            "published TEXT, enqueued_at REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, "
            "last_attempt_at REAL, next_attempt_at REAL NOT NULL, transcript_path TEXT, "
            "audio_path TEXT, terminal_state TEXT, detail TEXT, "
            "rate_limit_streak INTEGER NOT NULL DEFAULT 0)"
        )
        db.executemany(
            "INSERT INTO videos VALUES (?, 'url', 'channel', 'name', 'title', NULL, "
            "10, 3, 20, 30, 'transcript', 'audio', ?, 'detail', 2)",
            [("pending", None), ("terminal", "GIVE_UP_AUDIO")],
        )
        before = db.execute("SELECT * FROM videos ORDER BY video_id").fetchall()

    # Act
    store = open_store(path)
    store.close()
    store = open_store(path)
    store.close()

    # Assert
    with sqlite3.connect(path) as db:
        after = db.execute("SELECT * FROM videos ORDER BY video_id").fetchall()
        new_columns = db.execute(
            "SELECT llm_attempts, topic_id FROM videos ORDER BY video_id"
        ).fetchall()
    assert [row[: len(before[0])] for row in after] == before
    assert new_columns == [(0, "default"), (0, "default")]


@pytest.mark.parametrize("conflict", [False, True])
def test_invalid_config_has_no_startup_side_effects(
    tmp_path: Path, conflict: bool
) -> None:
    """Invalid YAML or a CSV conflict fails before queue and subscription work."""
    # Arrange
    path = tmp_path / "topics.yml"
    path.write_text("invalid")
    settings = make_settings(
        tmp_path,
        topics_file=path,
        callback_url="https://callback.test",
        channel_ids_env_override="UCabcdefghijklmnopqrstuv" if conflict else None,
    )
    calls = []
    transport = httpx2.MockTransport(
        lambda request: calls.append(request) or httpx2.Response(204)
    )

    # Act and assert
    with pytest.raises(ValueError):
        with TestClient(create_app(settings, transport=transport)):
            pass
    assert not settings.queue_file.exists()
    assert not settings.transcript_dir.exists()
    assert not calls


@pytest.mark.parametrize(
    ("override", "conflict"),
    [
        (None, False),
        ("", False),
        (",", False),
        (" , ", False),
        (", UCabcdefghijklmnopqrstuv ,", True),
    ],
)
def test_csv_override_conflict_uses_nonblank_entries(
    tmp_path: Path, topic_file: Path, override: str | None, conflict: bool
) -> None:
    """Only actual CSV entries conflict with an otherwise valid topic document."""
    # Arrange
    settings = make_settings(
        tmp_path,
        topics_file=topic_file,
        channel_ids_env_override=override,
        callback_url=None,
    )
    app = create_app(
        settings, transport=httpx2.MockTransport(lambda _: httpx2.Response(204))
    )

    # Act and assert
    if conflict:
        with pytest.raises(ValueError, match="cannot be combined"):
            with TestClient(app):
                pass
        assert not settings.queue_file.exists()
    else:
        with TestClient(app):
            assert app.state.topics is not None


@asynccontextmanager
async def _callback_client(app: FastAPI) -> AsyncGenerator[httpx2.AsyncClient]:
    """Run the app lifespan and HTTP requests on the queue's event loop."""
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        yield client


async def test_callback_uses_immutable_topic_snapshot(
    tmp_path: Path, topic_file: Path
) -> None:
    """Callbacks keep original routing even after the YAML file changes."""
    # Arrange
    settings = make_settings(tmp_path, topics_file=topic_file, discord_webhook_url=None)
    app = create_app(
        settings, transport=httpx2.MockTransport(lambda _: httpx2.Response(204))
    )
    first = "UCabcdefghijklmnopqrstuv"
    second = "UCABCDEFGHIJKLMNOPQRSTUV"

    # Act
    async with _callback_client(app) as client:
        topic_file.write_text("invalid")
        response = await client.post("/pubsub/callback", content=atom("one", first))
        assert response.status_code == 200
        response = await client.post("/pubsub/callback", content=atom("two", second))
        assert response.status_code == 200
        response = await client.post(
            "/pubsub/callback", content=atom("unknown", "UCxxxxxxxxxxxxxxxxxxxxxx")
        )
        assert response.status_code == 200
        one = await app.state.queue.run(
            QueueStore.next_due, now=1e12, topic_ids=["default"]
        )
        two = await app.state.queue.run(
            QueueStore.next_due, now=1e12, topic_ids=["second"]
        )
        assert one is not None and one.video_id == "one"
        assert two is not None and two.video_id == "two"
        assert (await app.state.queue.run(QueueStore.counts))["pending"] == 2


async def test_worker_binds_saved_topic_prompt_and_webhook(
    tmp_path: Path,
    topic_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    queue_store: QueueStore,
    async_queue_store: AsyncQueueStore,
) -> None:
    """A disabled route still uses its prompt and webhook, unless the URL is missing."""
    # Arrange
    doc = json.loads(topic_file.read_text())
    second = doc["topics"]["second"]
    second["enabled"] = False
    doc["topics"]["missing"] = {
        **second,
        "channels": [],
        "discord": {"webhook_env": "WEBHOOK_MISSING"},
    }
    topic_file.write_text(json.dumps(doc))
    monkeypatch.delenv("WEBHOOK_MISSING", raising=False)
    registry = load_topics(topic_file)
    settings = make_settings(
        tmp_path, topics_file=topic_file, discord_webhook_url=None, openai_api_key="key",
        llm_model="gpt-6.2-sol",
    )
    transcript = tmp_path / "cached.txt"
    transcript.write_text("transcript")
    for video, topic in [("one", "default"), ("two", "second"), ("orphan", "missing")]:
        queue_store.enqueue(make_video_entry(video), topic_id=topic)
        queue_store.reschedule(video, transcript_path=str(transcript))
    seen = []

    class Analyzer:
        """Record the prompt attached to each production analyzer."""

        def __init__(
            self,
            _settings: object,
            *,
            system_prompt: str,
            layout: Layout | None = None,
        ) -> None:
            """Save the prompt and response layout selected for this topic."""
            self.prompt = system_prompt
            self.layout = layout

        async def analyze(self, _text: str, *, video_id: str, title: str) -> BaseModel:
            """Record the video and return a layout-valid result."""
            seen.append((video_id, self.prompt))
            assert self.layout is not None
            return self.layout.response_model.model_validate(
                make_takeaways().model_dump()
            )

    sends = []

    async def send_embeds(_client, url, _embeds):
        """Record the destination for each message."""
        sends.append(url)

    async def stop(_delay: float) -> None:
        """Stop once the scheduler runs out of eligible work."""
        raise asyncio.CancelledError

    monkeypatch.setattr(worker, "OpenAIAnalyzer", Analyzer)
    # Act
    async with httpx2.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            await worker.transcript_loop(
                settings,
                async_queue_store,
                client,
                registry=registry,
                send_embeds=send_embeds,
                sleep=stop,
            )

    # Assert
    assert seen == [("one", "first prompt"), ("two", "second prompt")]
    assert sends == ["https://example.test/one", "https://example.test/two"]
    orphan = queue_store.next_due()
    assert orphan is not None and orphan.video_id == "orphan"


async def test_callback_restart_reassignment_preserves_saved_route(
    tmp_path: Path, topic_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved routes survive restart while new intake uses reassigned sources."""
    # Arrange
    source = "UCabcdefghijklmnopqrstuv"
    other = "UCABCDEFGHIJKLMNOPQRSTUV"
    settings = make_settings(
        tmp_path,
        topics_file=topic_file,
        callback_url=None,
        discord_webhook_url=None,
        audio_download_delay_seconds=0,
        openai_api_key=None,
        llm_model=None,
    )
    transport = httpx2.MockTransport(lambda _: httpx2.Response(204))
    app = create_app(settings, transport=transport)
    async with _callback_client(app) as client:
        response = await client.post("/pubsub/callback", content=atom("old", source))
        assert response.status_code == 200
        old = await app.state.queue.run(QueueStore.next_due, topic_ids=["default"])
        assert old is not None and old.video_id == "old"

    document = json.loads(topic_file.read_text())
    document["topics"]["default"]["channels"] = [{"channel_id": other}]
    document["topics"]["second"]["channels"] = [{"channel_id": source}]
    topic_file.write_text(json.dumps(document))
    (tmp_path / "one.txt").write_text("updated first prompt")
    (tmp_path / "two.txt").write_text("updated second prompt")
    monkeypatch.setenv("WEBHOOK_ONE", "https://example.test/updated-one")
    monkeypatch.setenv("WEBHOOK_TWO", "https://example.test/updated-two")
    app = create_app(settings, transport=transport)
    transcript = tmp_path / "cached.txt"
    transcript.write_text("cached transcript")
    async with _callback_client(app) as client:
        response = await client.post("/pubsub/callback", content=atom("new", source))
        assert response.status_code == 200
        new = await app.state.queue.run(QueueStore.next_due, topic_ids=["second"])
        assert new is not None and new.video_id == "new"
        for video in ("old", "new"):
            await app.state.queue.run(
                QueueStore.reschedule, video, transcript_path=str(transcript)
            )

    registry = load_topics(topic_file)
    analyzed = []
    requests = []

    class Analyzer:
        """Record the configured prompt for each saved route."""

        def __init__(
            self,
            _settings: object,
            *,
            system_prompt: str,
            layout: Layout | None = None,
        ) -> None:
            """Save the restarted topic's prompt and response layout."""
            self.prompt = system_prompt
            self.layout = layout

        async def analyze(self, _text: str, *, video_id: str, title: str) -> BaseModel:
            """Return a layout-valid result and record the chosen prompt."""
            analyzed.append((video_id, self.prompt))
            assert self.layout is not None
            return self.layout.response_model.model_validate(
                make_takeaways().model_dump()
            )

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Capture each Discord request without a network connection."""
        requests.append((str(request.url), json.loads(request.content)))
        return httpx2.Response(204)

    async def stop(_delay: float) -> None:
        """Stop once the scheduler runs out of eligible work."""
        raise asyncio.CancelledError

    monkeypatch.setattr(worker, "OpenAIAnalyzer", Analyzer)
    # Enable analysis only for the worker driven by this test.
    worker_settings = settings.model_copy(
        update={"openai_api_key": "test-key", "llm_model": "gpt-6.2-sol"}
    )

    # Act
    store = await AsyncQueueStore.open(settings.queue_file)
    try:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
            with pytest.raises(asyncio.CancelledError):
                await worker.transcript_loop(
                    worker_settings, store, client, registry=registry, sleep=stop
                )
        counts = await store.run(QueueStore.counts)
    finally:
        await store.close()

    # Assert
    assert analyzed == [
        ("old", "updated first prompt"),
        ("new", "updated second prompt"),
    ]
    assert [url.split("?")[0] for url, _ in requests] == [
        "https://example.test/updated-one",
        "https://example.test/updated-two",
    ]
    assert "old" in requests[0][1]["embeds"][0]["url"]
    assert "new" in requests[1][1]["embeds"][0]["url"]
    assert counts["DONE"] == 2


@pytest.mark.parametrize("failure", ["status", "transport"])
async def test_delivery_logs_do_not_expose_webhook(
    tmp_path: Path,
    topic_file: Path,
    caplog: pytest.LogCaptureFixture,
    failure: str,
    queue_store: QueueStore,
    async_queue_store: AsyncQueueStore,
) -> None:
    """HTTP status and transport failures never log webhook credentials."""
    # Arrange
    secret = "sentinel-webhook-token"
    url = f"https://example.test/{secret}"
    settings = make_settings(
        tmp_path, discord_webhook_url=url, discord_alert_user_id="1" * 18
    )
    queue_store.enqueue(make_video_entry("one"))
    queue_store.enqueue_failure_alert("one", "stage", "failed", True)

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Simulate a Discord failure without network access."""
        if failure == "transport":
            raise httpx2.ConnectError(f"failed {request.url}", request=request)
        return httpx2.Response(403)

    # Act
    caplog.set_level(logging.INFO)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        assert not await alerts.flush_failure_alert(settings, async_queue_store, client)

    # Assert
    assert secret not in caplog.text


@pytest.mark.parametrize("failure", ["status", "transport"])
async def test_nested_delivery_failures_do_not_log_exception_chain(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    queue_store: QueueStore,
    async_queue_store: AsyncQueueStore,
) -> None:
    """Retrying delivery failures stay silent even when reschedule persistence fails."""
    # Arrange
    secret = "sentinel-chained-webhook-token"
    settings = make_settings(
        tmp_path,
        openai_api_key="key",
        discord_alert_user_id="1" * 18,
        discord_webhook_url=f"https://example.test/{secret}",
    )
    queue_store.enqueue(make_video_entry("video"))
    transcript = tmp_path / "cached.txt"
    transcript.write_text("")
    queue_store.reschedule("video", transcript_path=str(transcript))

    def fail_store(*_args: object, **_kwargs: object) -> None:
        """Fail both alert persistence and the delivery reschedule."""
        raise sqlite3.OperationalError("database unavailable")

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Return a status failure or a URL-bearing transport exception."""
        if failure == "transport":
            raise httpx2.ConnectError(f"failed {request.url}", request=request)
        return httpx2.Response(403)

    async def analyze(_text: str, _video: str, _title: str):
        """Provide the required analyzer without contacting an API."""
        return make_takeaways()

    async def stop(_delay: float) -> None:
        """Stop after one iteration regardless of its outcome."""
        raise asyncio.CancelledError

    monkeypatch.setattr(QueueStore, "enqueue_failure_alert", fail_store)
    monkeypatch.setattr(QueueStore, "reschedule", fail_store)
    caplog.set_level(logging.INFO)

    # Act
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        with pytest.raises(asyncio.CancelledError):
            await worker.transcript_loop(
                settings, async_queue_store, client, analyze=analyze, sleep=stop
            )

    # Assert
    assert "could not persist failure alert" not in caplog.text
    assert "processing raised" in caplog.text
    assert secret not in caplog.text


async def test_disabled_topic_drains_and_bad_alert_does_not_starve_other(
    tmp_path: Path,
    topic_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    queue_store: QueueStore,
    async_queue_store: AsyncQueueStore,
) -> None:
    """The alert loop retries even a disabled route without delaying healthy routes."""
    # Arrange
    doc = json.loads(topic_file.read_text())
    doc["topics"]["default"]["enabled"] = False
    topic_file.write_text(json.dumps(doc))
    registry = load_topics(topic_file)
    settings = make_settings(
        tmp_path,
        discord_webhook_url=None,
        openai_api_key=None,
        discord_alert_user_id="1" * 18,
    )
    for video, route in [("bad", "default"), ("good", "second")]:
        queue_store.enqueue(make_video_entry(video), topic_id=route)
        queue_store.enqueue_failure_alert(video, "stage", "failure", False)
        queue_store.mark_terminal(video, TerminalState.GIVE_UP_NEVER)
    requests: list[tuple[str, float]] = []
    elapsed = 0.0

    def monotonic() -> float:
        """Provide a fake clock just for the alert cooldowns."""
        return elapsed

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Reject only the disabled topic's first request."""
        requests.append((request.url.path, elapsed))
        return httpx2.Response(403 if len(requests) == 1 else 204)

    async def advance(delay: float) -> None:
        """Advance through cooldown polls and stop once the backlog drains."""
        nonlocal elapsed
        assert elapsed < 120
        if len(requests) >= 3:
            raise asyncio.CancelledError
        elapsed += delay

    monkeypatch.setattr(alerts, "time", SimpleNamespace(monotonic=monotonic))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        with pytest.raises(asyncio.CancelledError):
            await alerts.alert_loop(
                settings, async_queue_store, client, registry=registry, sleep=advance
            )

    assert [path for path, _ in requests] == ["/one", "/two", "/one"]
    assert requests[0][1] == 0
    assert requests[1][1] < 60
    assert requests[2][1] == 60
    assert queue_store.next_failure_alert() is None


@pytest.mark.parametrize("has_saved_route", [False, True])
async def test_disabled_only_snapshot_routes_backlog_but_drops_callbacks(
    tmp_path: Path,
    topic_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    queue_store: QueueStore,
    has_saved_route: bool,
) -> None:
    """No active sources still allows saved routes and warns about stranded alerts."""
    # Arrange
    doc = json.loads(topic_file.read_text())
    for topic in doc["topics"].values():
        topic["enabled"] = False
    topic_file.write_text(json.dumps(doc))
    monkeypatch.delenv("WEBHOOK_TWO")
    if not has_saved_route:
        monkeypatch.delenv("WEBHOOK_ONE")
    queue_store.enqueue(make_video_entry("old-default"), topic_id="default")
    queue_store.enqueue(make_video_entry("old-second"), topic_id="second")
    queue_store.enqueue_failure_alert("old-second", "download", "failed", False)
    queue_store.open_circuit(
        blocked_until=901, failure_count=1, reason="HTTP 429", now=1, topic_id="removed"
    )
    settings = make_settings(
        tmp_path,
        topics_file=topic_file,
        discord_webhook_url="https://example.test/ignored-legacy",
        discord_alert_user_id="1" * 18,
        openai_api_key=None,
    )
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(requests, default_status=204)
    app = create_app(settings, transport=transport)

    # Act and assert
    caplog.set_level(logging.INFO)
    async with _callback_client(app) as client:
        assert (app.state.transcript_task is not None) is has_saved_route
        assert (app.state.alert_task is not None) is has_saved_route
        response = await client.post(
            "/pubsub/callback", content=atom("disabled", "UCabcdefghijklmnopqrstuv")
        )
        assert response.status_code == 200
        response = await client.post(
            "/pubsub/callback", content=atom("unknown", "UCxxxxxxxxxxxxxxxxxxxxxx")
        )
        assert response.status_code == 200
        assert (await app.state.queue.run(QueueStore.counts))["pending"] == 2

    warnings = {
        message for message in caplog.messages if message.startswith("unroutable backlog ")
    }
    expected = {
        "unroutable backlog topic=removed pending=0 alerts=1",
        "unroutable backlog topic=second pending=1 alerts=1",
    }
    if not has_saved_route:
        expected.add("unroutable backlog topic=default pending=1 alerts=0")
    assert warnings == expected
    assert not requests
    assert "https://example.test/" not in caplog.text


async def test_legacy_does_not_drain_nondefault_and_repair_keeps_expiry(
    tmp_path: Path,
    topic_file: Path,
    queue_store: QueueStore,
    async_queue_store: AsyncQueueStore,
) -> None:
    """Unsetting YAML cannot reroute a job; restoring it keeps its original age."""
    # Arrange
    settings = make_settings(
        tmp_path,
        openai_api_key="key",
        discord_webhook_url="https://example.test/legacy",
    )
    queue_store.enqueue(
        make_video_entry("old"),
        now=time.time() - settings.giveup_seconds - 1,
        topic_id="second",
    )
    sleeps = 0

    async def stop(_delay: float) -> None:
        """Stop the worker after one iteration."""
        nonlocal sleeps
        sleeps += 1
        raise asyncio.CancelledError

    async def analyze(_text: str, _video: str, _title: str):
        """Return a result without contacting the model."""
        return make_takeaways()

    # Act
    async with httpx2.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            await worker.transcript_loop(
                settings, async_queue_store, client, sleep=stop, analyze=analyze
            )
        record = queue_store.next_due()
        assert record is not None and record.attempts == 0
        with pytest.raises(asyncio.CancelledError):
            await worker.transcript_loop(
                settings,
                async_queue_store,
                client,
                sleep=stop,
                analyze=analyze,
                registry=load_topics(topic_file),
            )

    # Assert
    assert sleeps == 2
    assert queue_store.next_due() is None
    assert queue_store.counts()["GIVE_UP_NEVER"] == 1


async def test_only_disabled_route_retries_one_terminal_analysis_alert(
    tmp_path: Path,
    topic_file: Path,
    queue_store: QueueStore,
    async_queue_store: AsyncQueueStore,
) -> None:
    """A failed webhook retries the queued alert without a second plain notice."""
    # Arrange
    doc = json.loads(topic_file.read_text())
    doc["topics"] = {"default": doc["topics"]["default"]}
    doc["topics"]["default"]["enabled"] = False
    topic_file.write_text(json.dumps(doc))
    registry = load_topics(topic_file)
    settings = make_settings(
        tmp_path,
        discord_webhook_url=None,
        openai_api_key="key",
        discord_alert_user_id="1" * 18,
    )
    transcript = tmp_path / "cached.txt"
    transcript.write_text("some transcript")
    queue_store.enqueue(make_video_entry("cached"), topic_id="default")
    queue_store.reschedule("cached", transcript_path=str(transcript))
    queue_store.enqueue(make_video_entry("terminal"), topic_id="default")
    queue_store.mark_terminal("terminal", TerminalState.GIVE_UP_NEVER)
    queue_store.enqueue_failure_alert("terminal", "download", "failed", False)
    requests = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Capture Discord calls without network access."""
        requests.append((str(request.url), json.loads(request.content)))
        return httpx2.Response(503 if len(requests) == 2 else 204)

    async def fail_analysis(_text: str, _video: str, _title: str):
        """Force a permanent failure with private exception text."""
        raise RuntimeError("model unavailable")

    async def stop(_delay: float) -> None:
        """Stop after the first iteration."""
        raise asyncio.CancelledError

    # Act
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        with pytest.raises(asyncio.CancelledError):
            await worker.transcript_loop(
                settings,
                async_queue_store,
                client,
                registry=registry,
                analyze=fail_analysis,
                sleep=stop,
            )
        assert requests == []  # The video worker only queues the notices.
        assert queue_store.counts()["DONE"] == 1
        assert await alerts.flush_failure_alert(
            settings, async_queue_store, client, registry=registry
        )
        assert "Stage: download" in requests[0][1]["content"]
        assert not await alerts.flush_failure_alert(
            settings, async_queue_store, client, registry=registry
        )
        assert queue_store.next_failure_alert() is not None
        assert await alerts.flush_failure_alert(
            settings, async_queue_store, client, registry=registry
        )

    # Assert
    assert len(requests) == 3
    assert all(url.startswith("https://example.test/one?") for url, _ in requests)
    assert requests[1] == requests[2]
    content = requests[2][1]["content"]
    assert content.startswith(f"<@{settings.discord_alert_user_id}>")
    assert "Stage: analysis" in content
    assert "No summary was generated; no automatic retry." in content
    assert "some transcript" not in content and "model unavailable" not in content
    assert queue_store.next_failure_alert() is None


async def test_failed_summary_does_not_block_other_topic(
    tmp_path: Path,
    topic_file: Path,
    caplog: pytest.LogCaptureFixture,
    queue_store: QueueStore,
    async_queue_store: AsyncQueueStore,
) -> None:
    """A bad webhook reschedules only its video and never logs its token."""
    # Arrange
    doc = json.loads(topic_file.read_text())
    doc["topics"]["default"]["discord"]["webhook_env"] = "SECRET_WEBHOOK"
    topic_file.write_text(json.dumps(doc))
    registry = load_topics(
        topic_file,
        environ={
            "SECRET_WEBHOOK": "https://example.test/sentinel-webhook-token",
            "WEBHOOK_TWO": "https://example.test/two",
        },
    )
    settings = make_settings(tmp_path, openai_api_key="key", discord_webhook_url=None)
    transcript = tmp_path / "cached.txt"
    transcript.write_text("")
    for video, topic in [("bad", "default"), ("good", "second")]:
        queue_store.enqueue(make_video_entry(video), topic_id=topic)
        queue_store.reschedule(video, transcript_path=str(transcript))
    requests = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Reject a bad destination and accept the other."""
        requests.append(str(request.url))
        return httpx2.Response(403 if "sentinel" in str(request.url) else 204)

    async def analyze(_text: str, _video: str, _title: str):
        """Provide the required injected analyzer."""
        return make_takeaways()

    async def stop(_delay: float) -> None:
        """Stop once the scheduler runs out of eligible work."""
        raise asyncio.CancelledError

    # Act
    caplog.set_level(logging.INFO)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        with pytest.raises(asyncio.CancelledError):
            await worker.transcript_loop(
                settings,
                async_queue_store,
                client,
                registry=registry,
                analyze=analyze,
                sleep=stop,
            )

    # Assert
    assert len(requests) == 2
    assert queue_store.counts() == {"pending": 1, "DONE": 1}
    assert "sentinel-webhook-token" not in caplog.text
