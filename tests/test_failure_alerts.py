"""Offline coverage for durable operational alerts and their import boundary."""

import asyncio
import json
import sqlite3
import subprocess
import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, closing
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from typing import Concatenate

import httpx2
import pytest

from helpers import make_capturing_transport, make_settings, make_video_entry, read_queue_row
from tldw import alerts, worker
from tldw.async_queue import AsyncQueueStore
from tldw.audio import DownloadResult, ProbeState
from tldw.config import Settings
from tldw.queue import QueueStore, TerminalState
from tldw.topics import Topic, TopicRegistry
from tldw.transcribe import TranscribeError
from test_worker_audio import (
    FakeAnalyze,
    FakeCompress,
    FakeDownload,
    FakeTranscribe,
    CountingSend,
    CountingSendEmbeds,
)

# Valid Discord snowflake used to enable alert delivery.
USER = "559804419261071363"


@asynccontextmanager
async def _open_alert_store(path: Path) -> AsyncGenerator[AsyncQueueStore]:
    """Open and close a threaded queue connection at a restart-test boundary."""
    store = await AsyncQueueStore.open(path)
    try:
        yield store
    finally:
        await store.close()


def test_alert_import_does_not_load_discord_rendering() -> None:
    """Importing the alert sender in a fresh process skips briefing rendering."""
    source = Path(__file__).resolve().parents[1] / "src"
    probe = dedent("""\
        import sys
        from pathlib import Path
        import pytest_socket

        pytest_socket.disable_socket()
        source = Path(sys.argv[1])
        sys.path.insert(0, str(source))

        import tldw.alerts
        assert Path(tldw.alerts.__file__).resolve() == source / "tldw" / "alerts.py"
        forbidden = ("tldw.discord", "tldw.outputs", "tldw.prompts")
        loaded = sorted(
            name
            for name in sys.modules
            if any(
                name == prefix or name.startswith(prefix + ".") for prefix in forbidden
            )
        )
        assert not loaded, f"Alert import loaded briefing modules: {loaded}"
        """)

    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(source)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_outbox_keeps_first_failure_across_reopen(tmp_path: Path) -> None:
    """A transition preserves an older alert and later calls are no-ops."""
    path = tmp_path / "queue.db"
    with closing(QueueStore(path)) as store:
        store.enqueue(make_video_entry("video1"), now=1)
        store.enqueue_failure_alert("video1", "download", "first", False, now=2)
        store.mark_terminal(
            "video1",
            TerminalState.GIVE_UP_UNAVAILABLE,
            detail="unavailable",
            failure_alert=("download", "second"),
            now=3,
        )
    with closing(QueueStore(path)) as store:
        alert = store.next_failure_alert()
        assert alert is not None
        assert (alert.reason, alert.retrying, alert.created_at) == ("first", False, 2)
        assert alert.current_terminal_state == TerminalState.GIVE_UP_UNAVAILABLE
        assert alert.current_detail == "unavailable"
        store.mark_failure_alert_sent(alert.video_id, alert.stage, now=4)
        store.mark_terminal(
            "video1",
            TerminalState.GIVE_UP_AUDIO,
            detail="audio failed",
            failure_alert=("transcription", "third"),
            now=5,
        )
    with closing(QueueStore(path)) as store:
        assert store.next_failure_alert() is None
        row = read_queue_row(path, "video1")
        assert (row["terminal_state"], row["detail"]) == (
            TerminalState.GIVE_UP_UNAVAILABLE,
            "unavailable",
        )


@pytest.mark.parametrize(
    ("state", "detail", "expected"),
    [
        (TerminalState.DONE, None, "Video summary delivered successfully."),
        (
            TerminalState.DONE,
            "llm_fallback",
            "Delivered using a plain transcript fallback.",
        ),
        (
            TerminalState.DONE,
            "llm_error",
            "No summary was generated; no automatic retry.",
        ),
        (TerminalState.GIVE_UP_AUDIO, None, "Stopped; no automatic retry."),
        (
            TerminalState.SKIPPED_LIVE,
            None,
            "Skipped because live events are excluded; no automatic retry.",
        ),
        (None, None, "Video remains queued for processing."),
    ],
)
async def test_delayed_alert_reports_current_outcome(
    tmp_path: Path,
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    state: TerminalState | None,
    detail: str | None,
    expected: str,
) -> None:
    """Delayed alerts distinguish the failure time from the current outcome."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_alert_user_id=USER,
        discord_webhook_url="https://discord.test/hook",
    )
    queue_store.enqueue(make_video_entry("video1"), now=1)
    queue_store.enqueue_failure_alert("video1", "analysis", "Failed.", True, now=2)
    if state is not None:
        queue_store.mark_terminal("video1", state, detail=detail)
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(requests, [httpx2.Response(204)])
    # Act
    async with httpx2.AsyncClient(transport=transport) as client:
        assert await alerts.flush_failure_alert(settings, async_queue_store, client)
    # Assert
    content = json.loads(requests[0].content)["content"]
    assert "1970-01-01 00:00:02 UTC" in content
    assert expected in content
    assert "Automatic retry scheduled" not in content
    assert "Requires attention" not in content
    assert len(content) <= 2000


async def test_circuit_alerts_survive_restart_and_precede_video_failures(
    tmp_path: Path,
) -> None:
    """Each transition is delivered once, ahead of older per-video failures."""
    settings = make_settings(
        tmp_path,
        discord_alert_user_id=USER,
        discord_webhook_url="https://discord.test/hook",
    )
    path = tmp_path / "queue.db"
    store = QueueStore(path)
    store.enqueue(make_video_entry("video1"), now=1)
    store.enqueue_failure_alert("video1", "analysis", "Failed.", False, now=2)
    store.open_circuit(
        blocked_until=1000, failure_count=1, reason="HTTP 429", now=100,
        topic_id="default",
    )
    store.close()

    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(requests, default_status=204)
    async with httpx2.AsyncClient(transport=transport) as client:
        async with _open_alert_store(path) as async_store:
            assert await alerts.flush_failure_alert(settings, async_store, client)
        with closing(QueueStore(path)) as store:
            store.open_circuit(
                blocked_until=2800, failure_count=2, reason="HTTP 429", now=1000,
                topic_id="default",
            )
            store.reset_circuit(now=2800)
            store.reset_circuit(now=2900)
        async with _open_alert_store(path) as async_store:
            assert await alerts.flush_failure_alert(settings, async_store, client)
            assert await alerts.flush_failure_alert(settings, async_store, client)
        async with _open_alert_store(path) as async_store:
            assert await alerts.flush_failure_alert(settings, async_store, client) is None

    pause, resume, failure = [json.loads(req.content)["content"] for req in requests]
    assert "YouTube downloads paused" in pause
    assert "Reason: HTTP 429" in pause
    assert "Next probe: 1970-01-01 00:16:40 UTC" in pause
    assert "YouTube downloads resumed" in resume
    assert "Next probe: Not needed" in resume
    for content in (pause, resume):
        assert content.startswith(f"<@{USER}>")
        assert "Pending videos: 1" in content
    assert "Stage: analysis" in failure


async def test_legacy_alert_delivery_leaves_nondefault_alerts_pending(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """The legacy webhook sends default alerts without draining other saved topics."""
    settings = make_settings(
        tmp_path,
        discord_alert_user_id=USER,
        discord_webhook_url="https://discord.test/legacy",
    )
    queue_store.enqueue(make_video_entry("other-video"), now=1, topic_id="second")
    queue_store.enqueue(make_video_entry("default-video"), now=2)
    queue_store.enqueue_failure_alert("other-video", "analysis", "Failed.", False, now=3)
    queue_store.enqueue_failure_alert("default-video", "analysis", "Failed.", False, now=4)
    queue_store.open_circuit(
        blocked_until=1000, failure_count=1, reason="HTTP 429", now=100,
        topic_id="second",
    )
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(requests, default_status=204)

    async with httpx2.AsyncClient(transport=transport) as client:
        assert await alerts.flush_failure_alert(settings, async_queue_store, client)
        assert await alerts.flush_failure_alert(settings, async_queue_store, client) is None

    (request,) = requests
    assert request.url.path == "/legacy"
    assert "default-video" in json.loads(request.content)["content"]
    unsent = queue_store.next_failure_alert()
    assert unsent is not None and unsent.topic_id == "second"
    assert queue_store.next_circuit_alert(topic_ids=("second",)) is not None


async def test_circuit_alert_failure_isolated_to_original_topic(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """A broken webhook delays only its own alerts, not circuit recovery."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    registry = TopicRegistry(
        topics={
            key: Topic(key, True, (), "prompt", "HOOK", f"https://discord.test/{key}")
            for key in ("default", "second")
        },
        by_channel={},
    )
    queue_store.enqueue(make_video_entry("video1"), now=1)
    queue_store.enqueue_failure_alert("video1", "analysis", "Failed.", True, now=2)
    queue_store.open_circuit(
        blocked_until=1000, failure_count=1, reason="HTTP 429", now=100,
        topic_id="second",
    )
    paused = queue_store.read_circuit()
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(
        requests, [httpx2.Response(500)], default_status=204
    )
    cooldowns: dict[str, float] = {}
    async with httpx2.AsyncClient(transport=transport) as client:
        assert not await alerts.flush_failure_alert(
            settings, async_queue_store, client, registry=registry, cooldowns=cooldowns
        )
        assert queue_store.read_circuit() == paused
        assert await alerts.flush_failure_alert(
            settings, async_queue_store, client, registry=registry, cooldowns=cooldowns
        )
        cooldowns.clear()
        assert await alerts.flush_failure_alert(
            settings, async_queue_store, client, registry=registry
        )
        queue_store.open_circuit(
            blocked_until=2800, failure_count=2, reason="HTTP 429", now=1000,
            topic_id="default",
        )
        queue_store.reset_circuit(now=2800)
        assert await alerts.flush_failure_alert(
            settings, async_queue_store, client, registry=registry
        )

    assert [req.url.path for req in requests] == [
        "/second", "/default", "/second", "/second"
    ]
    assert requests[0].content == requests[2].content
    assert "downloads paused" in json.loads(requests[2].content)["content"]
    assert "downloads resumed" in json.loads(requests[3].content)["content"]


async def test_cancelled_alert_delivery_remains_pending(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """Cancellation during HTTP delivery leaves the alert pending."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_alert_user_id=USER,
        discord_webhook_url="https://discord.test/hook",
    )
    queue_store.enqueue(make_video_entry("video1"), now=1)
    queue_store.enqueue_failure_alert("video1", "download", "Failed.", True, now=2)

    async def cancel(_request: httpx2.Request) -> httpx2.Response:
        """Cancel the in-flight request immediately."""
        raise asyncio.CancelledError

    # Act
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(cancel)) as client:
        with pytest.raises(asyncio.CancelledError):
            await alerts.flush_failure_alert(settings, async_queue_store, client)
    # Assert
    assert queue_store.next_failure_alert() is not None


def test_existing_database_gains_empty_outbox(tmp_path: Path) -> None:
    """Opening a pre-outbox database adds the table without backfilling."""
    path = tmp_path / "queue.db"
    store = QueueStore(path)
    store.enqueue(make_video_entry("old"), now=1)
    store.mark_terminal("old", TerminalState.GIVE_UP_AUDIO)
    store.close()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE failure_alerts")
    store = QueueStore(path)
    assert store.next_failure_alert() is None
    store.close()


async def test_reopen_removes_legacy_retrying_alerts_and_preserves_state(
    tmp_path: Path,
) -> None:
    """An upgraded outbox drops retrying rows without losing terminal state."""
    settings = make_settings(
        tmp_path,
        discord_alert_user_id=USER,
        discord_webhook_url="https://discord.test/hook",
    )
    path = tmp_path / "queue.db"
    store = QueueStore(path)
    for video_id in ("legacy-sent", "legacy-unsent", "kept-alert"):
        store.enqueue(make_video_entry(video_id), now=1)
    store.mark_terminal("kept-alert", TerminalState.DONE, detail="llm_error")
    store.enqueue_failure_alert(
        "kept-alert", "analysis", "kept terminal failure", False, now=2
    )
    store.open_circuit(
        blocked_until=1000,
        failure_count=1,
        reason="HTTP 429",
        now=100,
        topic_id="default",
    )
    circuit_alert = store.next_circuit_alert(topic_ids={"default"})
    assert circuit_alert is not None
    store.mark_circuit_alert_sent(circuit_alert.id)
    store.close()

    # Simulate rows left behind by an older build that persisted retrying
    # alerts: one already sent and one still pending delivery.
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany(
            "INSERT INTO failure_alerts "
            "(video_id, stage, reason, retrying, created_at, sent_at) "
            "VALUES (?, ?, ?, 1, ?, ?)",
            [
                ("legacy-sent", "analysis", "stale sent retry", 3.0, 10.0),
                ("legacy-unsent", "analysis", "stale unsent retry", 4.0, None),
            ],
        )

    store = QueueStore(path)
    preserved_circuit = store.read_circuit()
    assert store.counts() == {"pending": 2, TerminalState.DONE: 1}
    assert preserved_circuit.blocked_until == 1000
    assert preserved_circuit.failure_count == 1
    assert preserved_circuit.reason == "HTTP 429"
    preserved_alert = store.next_failure_alert()
    assert preserved_alert is not None
    assert preserved_alert.video_id == "kept-alert"
    assert preserved_alert.reason == "kept terminal failure"

    # The legacy retry keys are free for later terminal alerts at the same stage.
    for video_id in ("legacy-sent", "legacy-unsent"):
        store.mark_terminal(
            video_id,
            TerminalState.DONE,
            detail="llm_error",
            failure_alert=("analysis", f"terminal failure for {video_id}"),
        )
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(requests, default_status=204)
    store.close()
    async with (
        _open_alert_store(path) as async_store,
        httpx2.AsyncClient(transport=transport) as client,
    ):
        for _ in range(3):
            assert await alerts.flush_failure_alert(settings, async_store, client)

    contents = [json.loads(request.content)["content"] for request in requests]
    assert len(contents) == 3
    assert {content.split("Reason: ", 1)[1].splitlines()[0] for content in contents} == {
        "kept terminal failure",
        "terminal failure for legacy-sent",
        "terminal failure for legacy-unsent",
    }


@pytest.mark.parametrize("value", ["123", "x" * 18, "1" * 21])
def test_alert_user_id_rejects_invalid_values(value: str) -> None:
    """Reject invalid Discord snowflakes at configuration time."""
    with pytest.raises(ValueError):
        Settings(discord_alert_user_id=value)


@pytest.mark.parametrize(
    ("status", "code", "expected", "retrying"),
    [
        (
            429,
            "insufficient_quota",
            "OpenAI credits or quota exhausted; check billing.",
            True,
        ),
        (503, None, "Transcription failed (HTTP 503).", True),
        (400, "secret-provider-code", "Transcription failed (HTTP 400).", False),
    ],
)
async def test_transcription_failure_is_queued(
    tmp_path: Path,
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    caplog: pytest.LogCaptureFixture,
    status: int,
    code: str | None,
    expected: str,
    retrying: bool,
) -> None:
    """Only permanent transcription errors create an alert; retries log safely."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        async_queue_store,
        transcribe=FakeTranscribe(
            raises=TranscribeError(status_code=status, error_code=code)
        ),
        now=1,
    )
    alert = queue_store.next_failure_alert()
    assert expected in caplog.text and "secret" not in caplog.text
    if retrying:
        assert alert is None
        assert queue_store.counts() == {"pending": 1}
    else:
        assert alert is not None
        assert alert.reason == expected
        assert alert.retrying is False


async def test_terminal_failure_alert_always_sees_terminal_disposition(
    tmp_path: Path,
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An independent reader only sees an alert with its committed disposition."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=0)
    record = queue_store.next_due(now=0)
    assert record is not None
    run = async_queue_store.run

    async def run_then_poll[**P, R](
        operation: Callable[Concatenate[QueueStore, P], R],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        """Give the alert drain a lookup between each pair of worker operations."""
        result = await run(operation, *args, **kwargs)
        alert = queue_store.next_failure_alert(topic_ids=("default",))
        if alert is not None:
            assert alert.current_terminal_state == TerminalState.GIVE_UP_AUDIO
            assert alert.current_detail == "Transcription failed (HTTP 400)."
            assert alert.created_at == 0
        return result

    monkeypatch.setattr(async_queue_store, "run", run_then_poll)
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        async_queue_store,
        transcribe=FakeTranscribe(raises=TranscribeError(status_code=400)),
        now=0,
    )
    assert queue_store.next_failure_alert() is not None


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("duration_limit", "Audio exceeds the provider duration limit."),
        ("secret-category", None),
    ],
)
async def test_transcription_reason_is_safe_in_alert_detail_and_log(
    tmp_path: Path,
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    caplog: pytest.LogCaptureFixture,
    category: str,
    expected: str | None,
) -> None:
    """Persist and log only the allowlisted reason, never exception text."""
    # Arrange
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    error = TranscribeError(status_code=400, reason=category)
    error.add_note("secret @everyone https://secret.test")
    # Act
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        async_queue_store,
        transcribe=FakeTranscribe(raises=error),
        now=1,
    )
    # Assert
    alert = queue_store.next_failure_alert()
    assert alert is not None
    detail = queue_store._conn.execute(
        "SELECT detail FROM videos WHERE video_id = ?", ("video1",)
    ).fetchone()[0]
    for text in (alert.reason, detail, caplog.text):
        assert "secret" not in text and "@everyone" not in text
        if expected:
            assert expected in text
    assert "400" in caplog.text


@pytest.mark.parametrize("user_id", [None, USER], ids=["disabled", "enabled"])
async def test_permanent_api_error_without_http_status(
    tmp_path: Path,
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    user_id: str | None,
) -> None:
    """A normalized permanent API error stores safe detail and alerts if enabled."""
    # Arrange
    settings = make_settings(tmp_path, discord_alert_user_id=user_id)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    error = TranscribeError(reason="api_failed", permanent=True)
    # Act
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        async_queue_store,
        transcribe=FakeTranscribe(raises=error),
        now=1,
    )
    # Assert
    detail = queue_store._conn.execute(
        "SELECT detail FROM videos WHERE video_id = ?", ("video1",)
    ).fetchone()[0]
    assert detail == "Transcription API failed."
    alert = queue_store.next_failure_alert()
    if user_id is None:
        assert alert is None
    else:
        assert alert is not None and alert.reason == detail


@pytest.mark.parametrize("permanent", [False, True])
async def test_local_preparation_failure_disposition(
    tmp_path: Path,
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    caplog: pytest.LogCaptureFixture,
    permanent: bool,
) -> None:
    """Only deterministic local preparation failures stop and create an alert."""
    # Arrange
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    error = TranscribeError(reason="invalid_duration", permanent=permanent)

    # Act
    await worker._transcribe_stage(
        tmp_path / "audio", record, settings, async_queue_store,
        transcribe=FakeTranscribe(raises=error), now=1,
    )

    # Assert
    alert = queue_store.next_failure_alert()
    if permanent:
        assert alert is not None
        assert alert.retrying is False
        assert alert.current_terminal_state == "GIVE_UP_AUDIO"
        assert "Audio duration is unavailable or invalid." in alert.reason
        assert "secret" not in alert.reason and "HTTP" not in alert.reason
    else:
        assert alert is None
        assert queue_store.counts() == {"pending": 1}
        assert "Audio duration is unavailable or invalid." in caplog.text
        assert "secret" not in caplog.text and "HTTP" not in caplog.text


async def test_quota_alert_takes_precedence_over_safe_reason(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """Billing guidance wins over audio-specific guidance for permanent quota errors."""
    # Arrange
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    error = TranscribeError(
        status_code=403,
        error_code="insufficient_quota",
        reason="duration_limit",
    )
    # Act
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        async_queue_store,
        transcribe=FakeTranscribe(raises=error),
        now=1,
    )
    # Assert
    alert = queue_store.next_failure_alert()
    assert alert is not None
    assert alert.retrying is False
    assert alert.current_terminal_state == "GIVE_UP_AUDIO"
    assert alert.current_detail == alert.reason == (
        "OpenAI credits or quota exhausted; check billing."
    )


async def test_alert_loop_retries_legacy_webhook_after_cooldown(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """Keep a failed delivery pending during cooldown, then retry and mark sent."""
    settings = make_settings(
        tmp_path,
        discord_alert_user_id=USER,
        discord_webhook_url="https://discord.test/hook",
    )
    queue_store.enqueue(make_video_entry("video1", title="@everyone"), now=1)
    queue_store.mark_terminal("video1", TerminalState.GIVE_UP_AUDIO)
    queue_store.enqueue_failure_alert(
        "video1", "transcription", "Failed.", False, now=2
    )
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(
        requests, [httpx2.Response(500), httpx2.Response(204)]
    )

    waits: list[float] = []

    async def advance(delay: float) -> None:
        """Observe the real delay and stop once the sender has no work left."""
        waits.append(delay)
        if len(waits) == 1:
            assert len(requests) == 1
            assert queue_store.next_failure_alert() is not None
        else:
            raise asyncio.CancelledError

    async with httpx2.AsyncClient(transport=transport) as client:
        with pytest.raises(asyncio.CancelledError):
            await alerts.alert_loop(settings, async_queue_store, client, sleep=advance)

    assert waits == [60.0, alerts.ALERT_POLL_SECONDS]
    assert queue_store.next_failure_alert() is None
    first, retry = requests
    assert first.content == retry.content
    payload = json.loads(retry.content)
    assert payload["content"].startswith(f"<@{USER}>")
    assert payload["allowed_mentions"] == {"parse": [], "users": [USER]}
    assert str(requests[-1].url).endswith("?wait=true")


async def test_not_ready_and_old_terminal_are_silent(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """Normal waiting and historical terminal records do not create alerts."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER, audio_dir=tmp_path)
    queue_store.enqueue(make_video_entry("old"), now=1)
    queue_store.mark_terminal("old", TerminalState.GIVE_UP_AUDIO)
    queue_store.enqueue(make_video_entry("new"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    await worker._download_stage(
        record,
        settings,
        async_queue_store,
        download_audio=FakeDownload(
            [DownloadResult(state=ProbeState.NOT_READY, path=None, detail=None)]
        ),
        now=1,
    )
    assert queue_store.next_failure_alert() is None


async def test_failed_terminal_update_leaves_no_sendable_alert(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """A download give-up that cannot finalize leaves no alert for the drainer."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    with closing(sqlite3.connect(settings.queue_file)) as db, db:
        db.execute(
            "CREATE TRIGGER broken_terminal AFTER UPDATE OF terminal_state ON videos "
            "BEGIN SELECT RAISE(FAIL, 'terminal update failed'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="terminal update failed"):
        await worker._download_stage(
            record,
            settings,
            async_queue_store,
            download_audio=FakeDownload(
                [DownloadResult(ProbeState.UNAVAILABLE, None, "video is private")]
            ),
            now=1,
        )

    pending = queue_store.next_due(now=1)
    assert pending is not None and pending.video_id == record.video_id
    assert queue_store.next_failure_alert() is None


async def test_late_terminal_failure_does_not_alert_or_change_resolved_video(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore
) -> None:
    """A stale worker cannot attach a new failure alert to a resolved video."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    queue_store.mark_terminal(record.video_id, TerminalState.DONE, detail="llm_embeds")

    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        async_queue_store,
        transcribe=FakeTranscribe(raises=TranscribeError(status_code=400)),
        now=2,
    )

    row = read_queue_row(settings.queue_file, record.video_id)
    assert (row["terminal_state"], row["detail"]) == (TerminalState.DONE, "llm_embeds")
    assert queue_store.next_failure_alert() is None


@pytest.mark.parametrize("conflict_action", ["ABORT", "FAIL", "ROLLBACK"])
async def test_outbox_failure_does_not_change_video_outcome(
    tmp_path: Path,
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    conflict_action: str,
) -> None:
    """A failed optional insert leaves only the intended terminal disposition."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None

    # An AFTER trigger with FAIL leaves the inserted row in the transaction;
    # ROLLBACK instead undoes the whole transaction, not just the insert.
    with closing(sqlite3.connect(settings.queue_file)) as db, db:
        db.execute(
            "CREATE TRIGGER broken_outbox AFTER INSERT ON failure_alerts "
            f"BEGIN SELECT RAISE({conflict_action}, 'outbox unavailable'); END"
        )
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        async_queue_store,
        transcribe=FakeTranscribe(raises=TranscribeError(status_code=400)),
        now=1,
    )
    assert queue_store.next_due(now=999999) is None
    assert queue_store.counts()[TerminalState.GIVE_UP_AUDIO] == 1
    assert queue_store.next_failure_alert() is None


async def test_repeated_retrying_download_failures_stay_silent(
    tmp_path: Path, async_queue_store: AsyncQueueStore, queue_store: QueueStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated transient download failures log without creating Discord alerts."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_alert_user_id=USER,
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
        poll_base_seconds=10,
        poll_cap_seconds=10,
        download_timeout_seconds=120,
    )
    queue_store.enqueue(make_video_entry("video1"), now=1000)
    download = FakeDownload(
        [DownloadResult(ProbeState.TIMEOUT, None, "download_timeout")] * 3
    )
    clock = [1000.0]
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: clock[0]))

    # Act
    async with httpx2.AsyncClient() as client:
        for now in (1000, 1010, 1020):
            clock[0] = now
            record = queue_store.next_due(now=now)
            assert record is not None
            await worker._process_record_audio(
                record,
                settings,
                async_queue_store,
                client,
                download_audio=download,
                compress_audio=FakeCompress(),
                transcribe=FakeTranscribe(),
                analyze=FakeAnalyze(),
                send=CountingSend(),
                send_embeds=CountingSendEmbeds(),
                now=now,
            )
            assert queue_store.next_failure_alert() is None

    # Assert
    assert download.call_count == 3
    assert queue_store.counts() == {"pending": 1}
