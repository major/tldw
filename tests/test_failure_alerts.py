"""Offline coverage for durable operational alerts."""

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from helpers import make_capturing_transport, make_settings, make_video_entry
from tldw import alerts, worker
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

USER = "559804419261071363"


def test_outbox_keeps_first_failure_across_reopen(tmp_path: Path) -> None:
    """Only the first failure per stage is stored, including after restart."""
    # Arrange
    path = tmp_path / "queue.db"
    store = QueueStore(path)
    store.enqueue(make_video_entry("video1"), now=1)
    store.enqueue_failure_alert("video1", "download", "first", False, now=2)
    store.enqueue_failure_alert("video1", "download", "second", False, now=3)
    store.close()
    store = QueueStore(path)
    alert = store.next_failure_alert()
    assert alert is not None
    assert (alert.reason, alert.retrying) == ("first", False)
    store.mark_failure_alert_sent(alert.video_id, alert.stage, now=4)
    # Act
    store.enqueue_failure_alert("video1", "download", "third", False, now=5)
    store.close()
    store = QueueStore(path)
    # Assert
    assert store.next_failure_alert() is None
    store.close()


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
        assert await alerts.flush_failure_alert(settings, queue_store, client)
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
        store = QueueStore(path)
        assert await alerts.flush_failure_alert(settings, store, client)
        store.close()
        store = QueueStore(path)
        store.open_circuit(
            blocked_until=2800, failure_count=2, reason="HTTP 429", now=1000,
            topic_id="default",
        )
        store.reset_circuit(now=2800)
        store.reset_circuit(now=2900)
        store.close()
        store = QueueStore(path)
        assert await alerts.flush_failure_alert(settings, store, client)
        assert await alerts.flush_failure_alert(settings, store, client)
        store.close()
        store = QueueStore(path)
        assert await alerts.flush_failure_alert(settings, store, client)
        store.close()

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


async def test_circuit_alert_failure_isolated_to_original_topic(
    tmp_path: Path, queue_store: QueueStore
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
            settings, queue_store, client, registry=registry, cooldowns=cooldowns
        )
        assert queue_store.read_circuit() == paused
        assert await alerts.flush_failure_alert(
            settings, queue_store, client, registry=registry, cooldowns=cooldowns
        )
        cooldowns.clear()
        assert await alerts.flush_failure_alert(
            settings, queue_store, client, registry=registry
        )
        queue_store.open_circuit(
            blocked_until=2800, failure_count=2, reason="HTTP 429", now=1000,
            topic_id="default",
        )
        queue_store.reset_circuit(now=2800)
        assert await alerts.flush_failure_alert(
            settings, queue_store, client, registry=registry
        )

    assert [req.url.path for req in requests] == [
        "/second", "/default", "/second", "/second"
    ]
    assert requests[0].content == requests[2].content
    assert "downloads paused" in json.loads(requests[2].content)["content"]
    assert "downloads resumed" in json.loads(requests[3].content)["content"]


async def test_cancelled_alert_delivery_remains_pending(
    tmp_path: Path, queue_store: QueueStore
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
            await alerts.flush_failure_alert(settings, queue_store, client)
    # Assert
    assert queue_store.next_failure_alert() is not None


async def test_worker_alert_failure_cools_down(
    tmp_path: Path, queue_store: QueueStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed notification is not retried during the 60-second cooldown."""
    # Arrange
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    clock = [100.0]
    attempts: list[float] = []
    sleeps = 0

    async def fail(*args: object, **kwargs: object) -> bool:
        """Record a failed alert attempt."""
        attempts.append(clock[0])
        return False

    async def advance(_delay: float) -> None:
        """Advance without waiting and stop after two iterations."""
        nonlocal sleeps
        sleeps += 1
        clock[0] += 59
        if sleeps == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(worker, "flush_failure_alert", fail)
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    # Act
    async with httpx2.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            await worker._run_loop(
                queue_store,
                client,
                settings,
                sleep=advance,
                download_audio=FakeDownload([]),
                compress_audio=FakeCompress(),
                transcribe=FakeTranscribe(),
                analyze=FakeAnalyze(),
                send=CountingSend(),
                send_embeds=CountingSendEmbeds(),
            )
    # Assert
    assert attempts == [100.0]


def test_existing_database_gains_empty_outbox(tmp_path: Path) -> None:
    """Opening a pre-outbox database adds the table without backfilling."""
    path = tmp_path / "queue.db"
    store = QueueStore(path)
    store.enqueue(make_video_entry("old"), now=1)
    store.mark_terminal("old", TerminalState.GIVE_UP_AUDIO)
    store.close()
    with sqlite3.connect(path) as db:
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
    async with httpx2.AsyncClient(transport=transport) as client:
        for _ in range(3):
            assert await alerts.flush_failure_alert(settings, store, client)
    store.close()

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
        (429, "insufficient_quota", None, True),
        (400, None, "HTTP 400", False),
    ],
)
async def test_transcription_failure_is_queued(
    tmp_path: Path,
    queue_store: QueueStore,
    caplog: pytest.LogCaptureFixture,
    status: int,
    code: str | None,
    expected: str | None,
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
        queue_store,
        transcribe=FakeTranscribe(
            raises=TranscribeError("secret", status_code=status, error_code=code)
        ),
        now=1,
    )
    alert = queue_store.next_failure_alert()
    if retrying:
        assert alert is None
        assert queue_store.counts() == {"pending": 1}
        assert "secret" not in caplog.text
    else:
        assert alert is not None
        assert expected is not None and expected in alert.reason
        assert "secret" not in alert.reason
        assert alert.retrying is False


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("duration_limit", "Audio exceeds the provider duration limit."),
        ("secret-category", None),
    ],
)
async def test_transcription_reason_is_safe_in_alert_detail_and_log(
    tmp_path: Path,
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
    error = TranscribeError(
        "secret @everyone https://secret.test", status_code=400, reason=category
    )
    # Act
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        queue_store,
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


async def test_fallback_api_error_never_persists_provider_text(
    tmp_path: Path, queue_store: QueueStore
) -> None:
    """The direct SDK error fallback stores a fixed terminal detail."""
    # Arrange
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    error = openai.APIError(
        "secret", request=httpx2.Request("POST", "https://example.test"), body=None
    )
    # Act
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        queue_store,
        transcribe=FakeTranscribe(raises=error),
        now=1,
    )
    # Assert
    detail = queue_store._conn.execute(
        "SELECT detail FROM videos WHERE video_id = ?", ("video1",)
    ).fetchone()[0]
    assert detail == "Transcription API failed."


@pytest.mark.parametrize("permanent", [False, True])
async def test_local_preparation_failure_disposition(
    tmp_path: Path,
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
    error = TranscribeError(
        "secret", reason="invalid_duration", permanent=permanent
    )

    # Act
    await worker._transcribe_stage(
        tmp_path / "audio", record, settings, queue_store,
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
    tmp_path: Path, queue_store: QueueStore
) -> None:
    """Billing guidance wins over audio-specific guidance for permanent quota errors."""
    # Arrange
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None
    error = TranscribeError(
        "secret",
        status_code=429,
        error_code="insufficient_quota",
        reason="duration_limit",
        permanent=True,
    )
    # Act
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        queue_store,
        transcribe=FakeTranscribe(raises=error),
        now=1,
    )
    # Assert
    alert = queue_store.next_failure_alert()
    assert alert is not None
    assert alert.retrying is False
    assert alert.current_terminal_state == "GIVE_UP_AUDIO"
    assert "check billing" in alert.reason and "duration" not in alert.reason


async def test_failed_delivery_then_idle_worker_flush(
    tmp_path: Path, queue_store: QueueStore
) -> None:
    """A failed HTTP send stays pending and the idle worker sends it later."""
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

    async def stop(_delay: float) -> None:
        """Stop after the idle iteration without waiting."""
        raise asyncio.CancelledError

    async with httpx2.AsyncClient(transport=transport) as client:
        assert not await alerts.flush_failure_alert(
            settings, queue_store, client, now=3
        )
        assert queue_store.next_failure_alert() is not None
        with pytest.raises(asyncio.CancelledError):
            await worker._run_loop(
                queue_store,
                client,
                settings,
                sleep=stop,
                download_audio=FakeDownload([]),
                compress_audio=FakeCompress(),
                transcribe=FakeTranscribe(),
                analyze=FakeAnalyze(),
                send=CountingSend(),
                send_embeds=CountingSendEmbeds(),
            )

    assert queue_store.next_failure_alert() is None
    payload = json.loads(requests[-1].content)
    assert payload["content"].startswith(f"<@{USER}>")
    assert payload["allowed_mentions"] == {"parse": [], "users": [USER]}
    assert str(requests[-1].url).endswith("?wait=true")


async def test_not_ready_and_old_terminal_are_silent(
    tmp_path: Path, queue_store: QueueStore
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
        queue_store,
        download_audio=FakeDownload(
            [DownloadResult(state=ProbeState.NOT_READY, path=None, detail=None)]
        ),
        now=1,
    )
    assert queue_store.next_failure_alert() is None


async def test_outbox_failure_does_not_change_video_outcome(
    tmp_path: Path, queue_store: QueueStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken outbox cannot prevent a permanent failure from resolving."""
    settings = make_settings(tmp_path, discord_alert_user_id=USER)
    queue_store.enqueue(make_video_entry("video1"), now=1)
    record = queue_store.next_due(now=1)
    assert record is not None

    def broken(*args: object, **kwargs: object) -> None:
        """Simulate an outbox write failure."""
        raise RuntimeError("outbox unavailable")

    monkeypatch.setattr(queue_store, "enqueue_failure_alert", broken)
    await worker._transcribe_stage(
        tmp_path / "audio",
        record,
        settings,
        queue_store,
        transcribe=FakeTranscribe(raises=TranscribeError("bad", status_code=400)),
        now=1,
    )
    assert queue_store.next_due(now=999999) is None
    assert queue_store.counts()[TerminalState.GIVE_UP_AUDIO] == 1


async def test_repeated_retrying_download_failures_stay_silent(
    tmp_path: Path, queue_store: QueueStore, monkeypatch: pytest.MonkeyPatch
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
                queue_store,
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
