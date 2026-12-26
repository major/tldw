"""Tests for the worker's audio backend pipeline.

Every I/O seam is injected: a fake download, a fake compress, a fake transcribe,
a fake analyze, fake sends, and a fake sleep. The async worker and the sync
assertions use separate connections to the same temporary queue database.
No test touches the network or waits on a real sleep.
``_process_record_audio`` is tested directly for the per-record state machine,
and ``transcript_loop`` is tested for debounce, retry, and cooldown deadlines.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from helpers import (
    counting_sleep,
    make_settings,
    make_takeaways,
    make_video_entry,
    never_sleep,
    read_queue_row,
)
from tldw import worker
from tldw.async_queue import AsyncQueueStore
from tldw.audio import CompressError, DownloadResult, ProbeState, classify_error
from tldw.config import Settings
from tldw.llm import Takeaways
from tldw.queue import QueueRecord, QueueStore
from tldw.topics import Topic, TopicRegistry
from tldw.transcribe import TranscribeError
from tldw.worker import (
    DEFAULT_EMPTY_QUEUE_SLEEP,
    DEFAULT_RECORD_PACING,
    _process_record_audio,
    transcript_loop,
)

# Default identifier for videos enqueued by the pipeline tests.
_VIDEO_ID = "dQw4w9WgXcQ"


# ---------------------------------------------------------------------------
# Fixtures and builders
# ---------------------------------------------------------------------------


def _fetch(queue_store: QueueStore, now: float) -> QueueRecord:
    """Fetch the single pending record, asserting it exists."""
    record = queue_store.next_due(now=now)
    assert record is not None
    return record


def _enqueue(queue_store: QueueStore, now: float, video_id: str = _VIDEO_ID) -> None:
    """Enqueue a single pending record due at ``now``."""
    queue_store.enqueue(make_video_entry(video_id), now=now)


def _enqueue_cached(
    queue_store: QueueStore,
    tmp_path: Path,
    now: float,
    *,
    video_id: str = _VIDEO_ID,
    audio_path: Path | None = None,
    transcript_path: Path | None = None,
) -> None:
    """Enqueue a record and pre-set its cached audio or transcript path."""
    queue_store.enqueue(make_video_entry(video_id), now=now)
    queue_store.mark_attempt(
        video_id,
        now=now,
        next_attempt_at=now,
        audio_path=str(audio_path) if audio_path is not None else None,
        transcript_path=str(transcript_path) if transcript_path is not None else None,
    )


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeDownload:
    """Download fake that returns results or raises exceptions in call order.

    Exhausting the sequence raises so a test that expects a single download
    cannot silently pass on an extra call.
    """

    def __init__(
        self,
        results: Sequence[DownloadResult | Exception],
        *,
        order: list[str] | None = None,
    ) -> None:
        """Initialize the canned outcomes and argument tracking."""
        self._results = list(results)
        self.call_count = 0
        self.last_url: str | None = None
        self.include_live: bool | None = None
        self.timeout_s: float | None = None
        self.last_dest_dir: Path | None = None
        self._order = order

    async def __call__(
        self,
        url: str,
        *,
        include_live: bool,
        cookies_file: Path | None,
        timeout_s: float,
        dest_dir: Path,
    ) -> DownloadResult:
        """Capture the download arguments and replay the next canned outcome."""
        self.call_count += 1
        self.last_url = url
        self.include_live = include_live
        self.timeout_s = timeout_s
        self.last_dest_dir = dest_dir
        if self._order is not None:
            self._order.append("download")
        if not self._results:
            raise AssertionError("FakeDownload has no result left")
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeCompress:
    """Compress fake that records its arguments and optionally creates ``dst``."""

    def __init__(
        self,
        *,
        creates: bool = False,
        raises: Exception | None = None,
        order: list[str] | None = None,
    ) -> None:
        """Configure the output-file behavior and optional compression error."""
        self.call_count = 0
        self.last_src: Path | None = None
        self.last_dst: Path | None = None
        self.last_bitrate: str | None = None
        self.last_timeout_s: float | None = None
        self.raises = raises
        self._creates = creates
        self._order = order

    def __call__(
        self,
        src: Path,
        dst: Path,
        *,
        bitrate: str = "32k",
        timeout_s: float = 900.0,
    ) -> Path:
        """Record the invocation and simulate compression or its failure."""
        self.call_count += 1
        self.last_src = src
        self.last_dst = dst
        self.last_bitrate = bitrate
        self.last_timeout_s = timeout_s
        if self._order is not None:
            self._order.append("compress")
        if self.raises is not None:
            raise self.raises
        if self._creates:
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(b"compressed")
        return Path(dst)


class FakeTranscribe:
    """Return canned transcripts or raise the adapter's normalized TranscribeError.

    Tests may also inject an unexpected exception to exercise the retry fallback.
    """

    def __init__(
        self,
        *,
        transcripts: Sequence[str] | None = None,
        raises: Exception | None = None,
        order: list[str] | None = None,
    ) -> None:
        """Set the canned transcripts or transcription error."""
        self.transcripts = (
            list(transcripts) if transcripts is not None else ["hello world"]
        )
        self.call_count = 0
        self.last_path: Path | None = None
        self.raises = raises
        self._order = order

    async def __call__(self, path: Path, **_kwargs: Any) -> str:
        """Record the input path and return the next transcript or raise."""
        self.call_count += 1
        self.last_path = path
        if self._order is not None:
            self._order.append("transcribe")
        if self.raises is not None:
            raise self.raises
        if not self.transcripts:
            raise AssertionError("FakeTranscribe has no transcript left")
        return self.transcripts.pop(0)


class FakeAnalyze:
    """Analyze fake that returns a canned result or raises."""

    def __init__(
        self,
        *,
        result: Takeaways | None = None,
        raises: BaseException | None = None,
        order: list[str] | None = None,
    ) -> None:
        """Configure the analysis outcome and optional stage trace."""
        self.calls = 0
        self.result = result
        self.raises = raises
        self._order = order

    async def __call__(self, text: str, video_id: str, title: str) -> Takeaways:
        """Count the analysis request and return its configured outcome."""
        self.calls += 1
        if self._order is not None:
            self._order.append("analyze")
        if self.raises is not None:
            raise self.raises
        assert self.result is not None
        return self.result


class CountingSend:
    """Plain-send fake that counts calls and records the message bodies."""

    def __init__(self, *, order: list[str] | None = None) -> None:
        """Start a fresh list of messages and optionally track stage order."""
        self.calls = 0
        self.contents: list[str] = []
        self._order = order

    async def __call__(
        self, client: object, url: str, content: str, **kwargs: object
    ) -> None:
        """Capture a plain message without contacting Discord."""
        self.calls += 1
        self.contents.append(content)
        if self._order is not None:
            self._order.append("send_plain")


class CountingSendEmbeds:
    """Embed-send fake that counts calls and records the embed lists."""

    def __init__(self, *, order: list[str] | None = None) -> None:
        """Start a fresh list of embed payloads and optionally track stage order."""
        self.calls = 0
        self.embeds: list[list[dict[str, Any]]] = []
        self._order = order

    async def __call__(
        self,
        client: object,
        url: str,
        embeds: list[dict[str, Any]],
        **kwargs: object,
    ) -> None:
        """Capture an embed payload without contacting Discord."""
        self.calls += 1
        self.embeds.append(embeds)
        if self._order is not None:
            self._order.append("send_embeds")


# ---------------------------------------------------------------------------
# Sleep stubs and the per-record driver
# ---------------------------------------------------------------------------


async def _run_audio(
    queue_store: QueueStore,
    settings: Settings,
    *,
    now: float,
    download: FakeDownload,
    compress: FakeCompress,
    transcribe: FakeTranscribe,
    analyze: FakeAnalyze,
    sender: CountingSend,
    embeds_sender: CountingSendEmbeds,
) -> None:
    """Drive the audio pipeline against a separate connection to the test DB."""
    record = _fetch(queue_store, now)
    store = await AsyncQueueStore.open(settings.queue_file)
    try:
        async with httpx2.AsyncClient() as client:
            await _process_record_audio(
                record,
                settings,
                store,
                client,
                download_audio=download,
                compress_audio=compress,
                transcribe=transcribe,
                analyze=analyze,
                send=sender,
                send_embeds=embeds_sender,
                now=now,
            )
    finally:
        await store.close()


def _ready_raw(tmp_path: Path, name: str = "raw.webm") -> Path:
    """Write a raw audio file and return its path."""
    path = tmp_path / name
    path.write_bytes(b"raw-audio")
    return path


# ---------------------------------------------------------------------------
# Happy path and caching
# ---------------------------------------------------------------------------


async def test_process_record_audio_happy_path_calls_every_stage_in_order(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """The happy path runs download, compress, transcribe, analyze, embeds."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    order: list[str] = []
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)],
        order=order,
    )
    compress = FakeCompress(creates=True, order=order)
    transcribe = FakeTranscribe(transcripts=["hello world"], order=order)
    analyze = FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}"), order=order)
    sender = CountingSend(order=order)
    embeds_sender = CountingSendEmbeds(order=order)

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=compress,
        transcribe=transcribe,
        analyze=analyze,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert order == ["download", "compress", "transcribe", "analyze", "send_embeds"]
    assert download.call_count == 1
    assert compress.call_count == 1
    assert transcribe.call_count == 1
    assert analyze.calls == 1
    assert embeds_sender.calls == 1
    assert sender.calls == 0
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert row["detail"] == "llm_embeds"


async def test_process_record_audio_skips_download_when_audio_path_cached(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A cached audio_path skips download and compress but still transcribes."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    cached = tmp_path / "audio" / f"{_VIDEO_ID}.compressed.webm"
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"cached")
    _enqueue_cached(queue_store, tmp_path, now, audio_path=cached)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    compress = FakeCompress()
    transcribe = FakeTranscribe(transcripts=["hello world"])

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=compress,
        transcribe=transcribe,
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert download.call_count == 0
    assert compress.call_count == 0
    assert transcribe.call_count == 1
    assert transcribe.last_path == cached
    assert read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)["terminal_state"] == "DONE"


async def test_process_record_audio_re_downloads_when_cached_audio_path_missing(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A stale audio_path that no longer points at a file must trigger re-download.

    The compressed audio is best-effort-deleted after a successful transcribe,
    but the row keeps the old ``audio_path`` until the next reschedule
    successfully writes a fresh path. If the LLM step failed downstream on
    a previous attempt, the file is gone but the row still references it.
    Without the existence check, the worker would skip download+compress and
    feed transcribe a vanished path on every retry.
    """
    # Arrange: enqueue a row whose audio_path points at a file we never create.
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    stale = tmp_path / "audio" / f"{_VIDEO_ID}.compressed.webm"
    stale.parent.mkdir(parents=True, exist_ok=True)
    # NB: deliberately do NOT write the file.
    _enqueue_cached(queue_store, tmp_path, now, audio_path=stale)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    compress = FakeCompress(creates=True)
    transcribe = FakeTranscribe(transcripts=["hello world"])

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=compress,
        transcribe=transcribe,
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert: download and compress ran because the cached file was gone, the
    # new compressed path is persisted on the row, and the run finished DONE.
    assert download.call_count == 1
    assert compress.call_count == 1
    assert transcribe.call_count == 1
    fresh = settings.audio_dir / f"{_VIDEO_ID}.compressed.{settings.audio_format}"
    assert compress.last_dst is not None and compress.last_dst.name == fresh.name
    assert read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)["audio_path"] == str(fresh)
    assert read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)["terminal_state"] == "DONE"


async def test_process_record_audio_skips_download_and_compress_when_transcript_path_cached(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A cached transcript_path skips download, compress, and transcribe."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    txt = tmp_path / "transcripts" / f"{_VIDEO_ID}.txt"
    txt.parent.mkdir(parents=True, exist_ok=True)
    txt.write_text("cached transcript text", encoding="utf-8")
    _enqueue_cached(queue_store, tmp_path, now, transcript_path=txt)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    compress = FakeCompress()
    transcribe = FakeTranscribe()
    analyze = FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}"))

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=compress,
        transcribe=transcribe,
        analyze=analyze,
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert download.call_count == 0
    assert compress.call_count == 0
    assert transcribe.call_count == 0
    assert analyze.calls == 1
    assert read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)["terminal_state"] == "DONE"


async def test_unreadable_cached_transcript_reschedules_without_changing_checkpoints(
    queue_store: QueueStore, tmp_path: Path,
) -> None:
    """A failed cached read backs off from the pass start without counting work."""
    settings = make_settings(tmp_path, poll_base_seconds=30, poll_cap_seconds=90)
    now = 1000.0
    audio = tmp_path / "cached.webm"
    audio.write_bytes(b"audio")
    transcript = tmp_path / "missing.txt"
    _enqueue_cached(
        queue_store, tmp_path, now - 10, audio_path=audio, transcript_path=transcript
    )
    queue_store.mark_attempt(_VIDEO_ID, now=now - 5)
    queue_store.mark_llm_attempt(_VIDEO_ID)
    download = FakeDownload([])
    transcribe = FakeTranscribe()
    analyze = FakeAnalyze()
    sender = CountingSend()

    await _run_audio(
        queue_store, settings, now=now, download=download,
        compress=FakeCompress(), transcribe=transcribe, analyze=analyze,
        sender=sender, embeds_sender=CountingSendEmbeds(),
    )

    assert queue_store.next_due(now=1089) is None
    retry = _fetch(queue_store, 1090)
    # Two recorded probes make this backoff use attempt three (120s, capped at 90s).
    assert retry.next_attempt_at == 1090
    assert retry.attempts == 2 and retry.last_attempt_at == now - 5
    assert retry.llm_attempts == 1
    assert retry.audio_path == str(audio)
    assert retry.transcript_path == str(transcript)
    assert audio.exists()
    assert download.call_count == transcribe.call_count == analyze.calls == sender.calls == 0


# ---------------------------------------------------------------------------
# Download outcome classification
# ---------------------------------------------------------------------------


async def test_shared_429_drains_only_cached_work_across_topics(
    async_queue_store: AsyncQueueStore, queue_store: QueueStore, tmp_path: Path
) -> None:
    """Run cached jobs without starting extra YouTube probes during a shared pause."""
    settings = make_settings(
        tmp_path, openai_api_key="sk-test", audio_dir=tmp_path,
        youtube_rate_limit_cooldown_seconds=123,
    )
    topics = {
        key: Topic(key, True, (), "prompt", "HOOK", f"https://example.org/{key}")
        for key in ("default", "second")
    }
    now = time.time() - 100
    for index in range(50):
        queue_store.enqueue(
            make_video_entry(str(index)), now=now + index,
            topic_id="second" if index % 2 else "default",
        )
    queue_store.reschedule("0", rate_limit_streak=7)
    queue_store.reschedule("1", audio_path=str(tmp_path / "missing"))
    audio = tmp_path / "cached.mp3"
    audio.write_bytes(b"audio")
    queue_store.reschedule("3", audio_path=str(audio))
    transcript = tmp_path / "cached.txt"
    transcript.write_text("cached transcript")
    queue_store.reschedule("4", transcript_path=str(transcript))
    queue_store.enqueue(make_video_entry("orphan"), now=now, topic_id="disabled")
    queue_store.reschedule("orphan", transcript_path=str(transcript))
    download = FakeDownload([DownloadResult(ProbeState.RATE_LIMITED, None, "429")])
    delays: list[float] = []
    sender = CountingSend()
    async with httpx2.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            await transcript_loop(
                settings, async_queue_store, client, registry=TopicRegistry(topics, {}),
                sleep=counting_sleep(delays, cancel_after=6),
                download_audio=download, transcribe=FakeTranscribe(transcripts=["fresh"]),
                send=sender,
            )

    assert download.call_count == 1
    assert len(sender.contents) == 2
    assert delays[-2:] == [DEFAULT_EMPTY_QUEUE_SLEEP] * 2
    assert queue_store.counts() == {"pending": 49, "DONE": 2}
    first = read_queue_row(settings.queue_file, "0")
    assert first["attempts"] == 1
    assert first["rate_limit_streak"] == 0
    state = queue_store.read_circuit()
    assert state.last_failure_at is not None
    assert first["next_attempt_at"] == state.blocked_until == state.last_failure_at + 123
    stale = read_queue_row(settings.queue_file, "1")
    assert stale["attempts"] == 0
    assert stale["audio_path"] is None
    assert read_queue_row(settings.queue_file, "orphan")["terminal_state"] is None


@pytest.mark.parametrize(
    ("message", "reason", "delay"),
    [
        ("HTTP Error 403: Forbidden", "403", 1800),
        ("Forbidden", "403", 1800),
        ("Sign in to confirm you're not a bot", "bot confirmation", 3600),
    ],
)
async def test_process_record_audio_retries_access_errors_and_resets_rate_limit_streak(
    queue_store: QueueStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    message: str,
    reason: str,
    delay: int,
) -> None:
    """Retry after the access failure, clear the 429 streak, and stay silent."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        discord_alert_user_id="123456789012345678",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    failed_at = now + 300.0
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: failed_at))
    _enqueue(queue_store, now)
    queue_store.reschedule(_VIDEO_ID, rate_limit_streak=2)
    state, detail = classify_error(message)
    download = FakeDownload([DownloadResult(state, None, detail)])

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(),
        transcribe=FakeTranscribe(),
        analyze=FakeAnalyze(),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert queue_store.counts() == {"pending": 1}
    retry_at = failed_at + delay
    assert queue_store.next_due(now=retry_at - 1.0) is None
    updated = _fetch(queue_store, retry_at)
    assert updated.next_attempt_at == retry_at
    assert updated.rate_limit_streak == 0
    assert queue_store.next_failure_alert() is None
    if state is ProbeState.AUTH_REQUIRED:
        pause = queue_store.next_circuit_alert(topic_ids=["default"])
        assert pause is not None and reason in pause.reason

    monkeypatch.setattr(worker, "time", time)
    await _run_audio(
        queue_store,
        settings,
        now=retry_at,
        download=FakeDownload(
            [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
        ),
        compress=FakeCompress(creates=True),
        transcribe=FakeTranscribe(transcripts=["hello world"]),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )
    assert queue_store.counts() == {"pending": 0, "DONE": 1}
    assert queue_store.read_circuit().failure_count == 0


@pytest.mark.parametrize("include_live", [False, True])
async def test_live_skip_is_terminal_without_failure_or_downstream_calls(
    queue_store: QueueStore, tmp_path: Path, include_live: bool
) -> None:
    """A live skip is terminal, is not a failure, and passes the setting through."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        discord_alert_user_id="123456789012345678",
        include_live=include_live,
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.SKIPPED_LIVE, None, "live_event_excluded")]
    )
    compress = FakeCompress()
    transcribe = FakeTranscribe()
    analyze = FakeAnalyze()
    sender = CountingSend()
    embeds = CountingSendEmbeds()

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=compress,
        transcribe=transcribe,
        analyze=analyze,
        sender=sender,
        embeds_sender=embeds,
    )

    # Assert
    assert download.include_live is include_live
    assert queue_store.counts() == {"pending": 0, "SKIPPED_LIVE": 1}
    assert queue_store.next_due(now=now + 100_000) is None
    assert queue_store.next_failure_alert() is None
    assert compress.call_count == 0
    assert transcribe.call_count == 0
    assert analyze.calls == 0
    assert sender.calls == 0
    assert embeds.calls == 0
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["detail"] == "live_event_excluded"


async def test_process_record_audio_unavailable_marks_give_up(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """An UNAVAILABLE download is permanent and marks the record terminal."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        discord_alert_user_id="123456789012345678",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.UNAVAILABLE, None, "video is gone")]
    )

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(),
        transcribe=FakeTranscribe(),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert queue_store.counts() == {"pending": 0, "GIVE_UP_UNAVAILABLE": 1}
    alert = queue_store.next_failure_alert()
    assert alert is not None
    assert alert.stage == "download"
    assert alert.retrying is False
    assert alert.current_terminal_state == "GIVE_UP_UNAVAILABLE"


@pytest.mark.parametrize(
    ("result", "due_at"),
    [
        pytest.param(RuntimeError("download raised"), 1180, id="exception-uses-fresh-time"),
        pytest.param(
            DownloadResult(ProbeState.READY, None, None), 1060, id="missing-path-uses-pass-start"
        ),
    ],
)
async def test_download_exception_or_missing_path_reschedules_one_probe(
    queue_store: QueueStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: DownloadResult | Exception,
    due_at: float,
) -> None:
    """Both outcomes use the probe attempt and update only the retry deadline."""
    settings = make_settings(tmp_path, poll_base_seconds=30, poll_cap_seconds=200)
    now = 1000.0
    _enqueue(queue_store, now - 10)
    queue_store.mark_attempt(_VIDEO_ID, now=now - 5)
    queue_store.mark_llm_attempt(_VIDEO_ID)
    queue_store.reschedule(_VIDEO_ID, rate_limit_streak=3)
    download = FakeDownload([result])
    compress = FakeCompress()
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: 1120))

    await _run_audio(
        queue_store, settings, now=now, download=download,
        compress=compress, transcribe=FakeTranscribe(), analyze=FakeAnalyze(),
        sender=CountingSend(), embeds_sender=CountingSendEmbeds(),
    )

    assert queue_store.next_due(now=due_at - 1) is None
    retry = _fetch(queue_store, due_at)
    assert retry.next_attempt_at == due_at
    assert retry.attempts == 2 and retry.last_attempt_at == now
    assert retry.llm_attempts == 1
    assert retry.detail is None and retry.rate_limit_streak == 3
    assert download.call_count == 1 and compress.call_count == 0


async def test_timeout_does_not_block_next_video_or_later_success(
    queue_store: QueueStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local timeout reschedules one video without pausing other videos."""
    settings = make_settings(
        tmp_path, audio_dir=tmp_path / "audio", download_timeout_seconds=120,
        poll_base_seconds=30, discord_webhook_url="https://discord.com/api/webhooks/x/y",
        discord_alert_user_id="123456789012345678", openai_api_key="sk-test",
    )
    _enqueue(queue_store, 1000)
    _enqueue(queue_store, 1001, "second")
    download = FakeDownload([
        DownloadResult(ProbeState.TIMEOUT, None, "download_timeout"),
        DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path, "second.webm")), None),
        DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None),
    ])

    async def process(now: float) -> None:
        """Run one due record at the given test clock time."""
        await _run_audio(
            queue_store, settings, now=now, download=download,
            compress=FakeCompress(creates=True), transcribe=FakeTranscribe(transcripts=["ok"]),
            analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
            sender=CountingSend(), embeds_sender=CountingSendEmbeds(),
        )

    with monkeypatch.context() as clock:
        clock.setattr(worker, "time", SimpleNamespace(time=lambda: 1120))
        await process(1000)
    assert download.timeout_s == 120
    assert queue_store.read_circuit().failure_count == 0
    assert queue_store.next_failure_alert() is None
    assert _fetch(queue_store, 1120).video_id == "second"
    await process(1120)
    assert queue_store.next_due(now=1149) is None
    retry = _fetch(queue_store, 1150)
    assert retry.video_id == _VIDEO_ID and retry.detail == "download_timeout"
    assert retry.next_attempt_at == 1150
    assert retry.attempts == 1
    await process(1150)
    assert queue_store.counts() == {"pending": 0, "DONE": 2}


async def test_process_record_audio_not_ready_reschedules_with_poll_backoff(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A NOT_READY download re-arms with the poll base and resets the streak."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload([DownloadResult(ProbeState.NOT_READY, None, None)])

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(),
        transcribe=FakeTranscribe(),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert queue_store.counts() == {"pending": 1}
    updated = queue_store.next_due(now=now + 100_000)
    assert updated is not None
    assert abs((updated.next_attempt_at - now) - settings.poll_base_seconds) <= 1.0
    assert updated.rate_limit_streak == 0
    # One download means exactly one attempt.
    assert updated.attempts == 1


# ---------------------------------------------------------------------------
# Compress failure
# ---------------------------------------------------------------------------


async def test_process_record_audio_compress_error_reschedules_with_300s_backoff(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A CompressError reschedules with the 300 second base."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    transcribe = FakeTranscribe()

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(raises=CompressError("ffmpeg exploded")),
        transcribe=transcribe,
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert queue_store.counts() == {"pending": 1}
    updated = queue_store.next_due(now=now + 100_000)
    assert updated is not None
    assert abs((updated.next_attempt_at - now) - 300.0) <= 1.0
    assert transcribe.call_count == 0


async def test_process_record_audio_compress_error_does_not_set_audio_path(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A failed compress leaves audio_path unset so the next pass re-downloads."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(raises=CompressError("ffmpeg exploded")),
        transcribe=FakeTranscribe(),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)["audio_path"] is None


# ---------------------------------------------------------------------------
# Transcription failure classification
# ---------------------------------------------------------------------------


async def test_process_record_permanent_transcription_error_marks_give_up_audio(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A permanent 4xx transcription error marks GIVE_UP_AUDIO."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    transcribe = FakeTranscribe(raises=TranscribeError(status_code=400))

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(creates=True),
        transcribe=transcribe,
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert queue_store.counts() == {"pending": 0, "GIVE_UP_AUDIO": 1}


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(TranscribeError(status_code=429), id="rate-limit"),
        pytest.param(TranscribeError(status_code=503), id="server-error"),
        pytest.param(TranscribeError(reason="connection_failed"), id="connection"),
        pytest.param(TranscribeError(reason="timeout"), id="deadline"),
        pytest.param(RuntimeError("unexpected-secret"), id="unexpected"),
    ],
)
async def test_process_record_transcription_retry_preserves_audio_path(
    queue_store: QueueStore,
    tmp_path: Path,
    failure: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Retryable and unexpected failures keep the checkpoint and probe count."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
        poll_base_seconds=30,
        poll_cap_seconds=200,
    )
    now = 1000.0
    _enqueue(queue_store, now - 10)
    queue_store.mark_attempt(_VIDEO_ID, now=now - 5)
    queue_store.mark_llm_attempt(_VIDEO_ID)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    transcribe = FakeTranscribe(raises=failure)
    compressed = settings.audio_dir / f"{_VIDEO_ID}.compressed.{settings.audio_format}"
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(creates=True),
        transcribe=transcribe,
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert queue_store.counts() == {"pending": 1}
    assert queue_store.next_due(now=1059) is None
    updated = _fetch(queue_store, 1060)
    assert updated.next_attempt_at == 1060
    assert updated.attempts == 2 and updated.last_attempt_at == now
    assert updated.llm_attempts == 1
    assert updated.audio_path == str(compressed)
    assert compressed.exists()
    assert sender.calls == embeds_sender.calls == 0
    assert "unexpected-secret" not in caplog.text


# ---------------------------------------------------------------------------
# Transcript artifacts
# ---------------------------------------------------------------------------


async def test_process_record_audio_empty_transcript_marks_done_with_detail_empty_transcript(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """An empty transcript sends the plain digest with the empty_transcript marker."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    transcribe = FakeTranscribe(transcripts=["   \n  "])
    analyze = FakeAnalyze(raises=AssertionError("analyze should not run"))
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(creates=True),
        transcribe=transcribe,
        analyze=analyze,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert analyze.calls == 0
    assert sender.calls == 1
    assert embeds_sender.calls == 0
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert row["detail"] == "empty_transcript"


async def test_process_record_audio_writes_transcript_txt_and_persists_transcript_path(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """The transcript is written to a .txt and its path is persisted."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    txt = settings.transcript_dir / f"{_VIDEO_ID}.txt"

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(creates=True),
        transcribe=FakeTranscribe(transcripts=["hello world"]),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert txt.read_text(encoding="utf-8") == "hello world"
    assert read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)["transcript_path"] == str(txt)


async def test_process_record_audio_deletes_compressed_audio_after_transcription(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """The compressed audio is deleted once the .txt transcript is written."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    compress = FakeCompress(creates=True)
    compressed = settings.audio_dir / f"{_VIDEO_ID}.compressed.{settings.audio_format}"

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=compress,
        transcribe=FakeTranscribe(transcripts=["hello world"]),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert compress.call_count == 1
    assert not compressed.exists()


# ---------------------------------------------------------------------------
# Give-up and settings wiring
# ---------------------------------------------------------------------------


async def test_process_record_audio_48h_give_up_short_circuits_before_download(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A record past the give-up window is retired without a download."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        discord_alert_user_id="123456789012345678",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
        giveup_seconds=0.0,
    )
    now = 1000.0
    queue_store.enqueue(make_video_entry(), now=now - 1)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=FakeCompress(),
        transcribe=FakeTranscribe(),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert download.call_count == 0
    assert queue_store.counts() == {"pending": 0, "GIVE_UP_NEVER": 1}
    alert = queue_store.next_failure_alert()
    assert alert is not None
    assert alert.stage == "processing"
    assert alert.retrying is False
    assert alert.current_terminal_state == "GIVE_UP_NEVER"


async def test_process_record_audio_uses_audio_settings_for_dest_dir_and_format(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """The download dest dir and compress output come from the audio settings."""
    # Arrange
    custom_dir = tmp_path / "custom-audio"
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="sk-test",
        audio_dir=custom_dir,
        audio_format="mp3",
        audio_bitrate="24k",
    )
    now = 1000.0
    _enqueue(queue_store, now)
    download = FakeDownload(
        [DownloadResult(ProbeState.READY, str(_ready_raw(tmp_path)), None)]
    )
    compress = FakeCompress(creates=True)

    # Act
    await _run_audio(
        queue_store,
        settings,
        now=now,
        download=download,
        compress=compress,
        transcribe=FakeTranscribe(transcripts=["hello world"]),
        analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
        sender=CountingSend(),
        embeds_sender=CountingSendEmbeds(),
    )

    # Assert
    assert download.last_dest_dir == custom_dir
    assert compress.last_dst is not None
    assert compress.last_dst.parent.parent == custom_dir
    assert compress.last_dst.name == f"{_VIDEO_ID}.compressed.mp3"
    assert not compress.last_dst.parent.exists()
    assert compress.last_bitrate == "24k"


# ---------------------------------------------------------------------------
# transcript_loop guards and pacing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("openai_api_key", "webhook"),
    [(None, "https://discord.com/api/webhooks/x/y"), ("sk-test", None)],
)
async def test_transcript_loop_requires_configuration(
    async_queue_store: AsyncQueueStore, queue_store: QueueStore,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    openai_api_key: str | None, webhook: str | None,
) -> None:
    """The worker returns before work when either credential is missing."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url=webhook,
        audio_dir=tmp_path / "audio",
        openai_api_key=openai_api_key,
    )
    _enqueue(queue_store, time.time() - 1)

    async def fake_audio(*args: object, **kwargs: object) -> None:
        """Fail if the guarded worker attempts to process a record."""
        raise AssertionError("processor should not run")

    monkeypatch.setattr(worker, "_process_record_audio", fake_audio)

    # Act
    # never_sleep raises if the loop reaches a sleep, so a clean return proves
    # the guard fired before the loop started.
    async with httpx2.AsyncClient() as client:
        await transcript_loop(settings, async_queue_store, client, sleep=never_sleep)

    # Assert
    assert not (tmp_path / "audio").exists()


async def test_transcript_loop_uses_real_compression(
    async_queue_store: AsyncQueueStore, queue_store: QueueStore,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop forwards audio settings to the default compressor and finishes."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="sk-test",
        audio_dir=tmp_path / "audio",
        transcript_dir=tmp_path / "transcripts",
        audio_format="webm",
        audio_bitrate="24k",
        ffmpeg_timeout_seconds=123,
    )
    _enqueue(queue_store, time.time() - 1)
    raw = _ready_raw(tmp_path)
    compressed = settings.audio_dir / f"{_VIDEO_ID}.compressed.webm"
    download = FakeDownload([DownloadResult(ProbeState.READY, str(raw), None)])
    embeds = CountingSendEmbeds()
    calls: list[tuple[list[str], dict[str, Any]]] = []
    delays: list[float] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        """Record the ffmpeg invocation and create its output."""
        calls.append((argv, kwargs))
        Path(argv[-1]).write_bytes(b"compressed")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr("tldw.audio.subprocess.run", fake_run)

    # Act
    async with httpx2.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            await transcript_loop(
                settings, async_queue_store, client, download_audio=download,
                transcribe=FakeTranscribe(transcripts=["hello world"]),
                analyze=FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}")),
                send=CountingSend(), send_embeds=embeds,
                sleep=counting_sleep(delays, cancel_after=1),
            )

    # Assert
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert Path(argv[argv.index("-i") + 1]) == raw
    staged = Path(argv[-1])
    assert staged.parent.parent == compressed.parent
    assert staged.name == compressed.name
    assert not staged.parent.exists()
    assert argv[argv.index("-b:a") + 1] == "24k"
    assert kwargs["timeout"] == 123
    assert download.call_count == 1
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert embeds.calls == 1
    transcript = Path(row["transcript_path"])
    assert transcript.is_file()
    assert transcript.read_text() == "hello world"
    assert not compressed.exists()
    assert len(delays) == 1
    assert 0 < delays[0] <= DEFAULT_RECORD_PACING


async def test_transcript_loop_transcribes_without_opencode(
    async_queue_store: AsyncQueueStore, queue_store: QueueStore,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An OpenAI key still enables transcription and plain digest delivery."""
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="sk-test",
        opencode_url=None,
        audio_dir=tmp_path / "audio",
        transcribe_model="test-transcribe-model",
    )
    _enqueue(queue_store, time.time() - 1)
    raw = _ready_raw(tmp_path)
    download = FakeDownload([DownloadResult(ProbeState.READY, str(raw), None)])
    sender = CountingSend()
    embeds = CountingSendEmbeds()
    calls: list[tuple[bytes, str, str]] = []

    async def transcribe_audio(path: Path, **kwargs: Any) -> str:
        """Capture the audio and credentials sent to the transcription client."""
        calls.append((path.read_bytes(), kwargs["api_key"], kwargs["model"]))
        return "hello world"

    monkeypatch.setattr(worker, "transcribe", transcribe_audio)

    async with httpx2.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            await transcript_loop(
                settings, async_queue_store, client,
                download_audio=download, compress_audio=FakeCompress(creates=True),
                send=sender, send_embeds=embeds, sleep=counting_sleep([], cancel_after=1),
            )

    assert calls == [(b"compressed", "sk-test", "test-transcribe-model")]
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert Path(row["transcript_path"]).read_text() == "hello world"
    assert row["terminal_state"] == "DONE"
    assert row["llm_attempts"] == 0
    assert len(sender.contents) == 1
    assert "hello world" in sender.contents[0]
    assert embeds.calls == 0


@pytest.mark.parametrize("stage", ["debounce", "retry", "cooldown"])
async def test_transcript_loop_waits_until_next_eligible_deadline(
    async_queue_store: AsyncQueueStore,
    queue_store: QueueStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """Poll periodically and probe at the deadline, without an extra idle poll."""
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    now = 1000.0
    deadline = now + DEFAULT_EMPTY_QUEUE_SLEEP + 15.0
    monkeypatch.setattr(
        worker, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now)
    )
    queue_store.enqueue(
        make_video_entry("v1"), now=now,
        delay_seconds=deadline - now if stage == "debounce" else 0.0,
    )
    if stage == "retry":
        queue_store.reschedule("v1", next_attempt_at=deadline)
    elif stage == "cooldown":
        queue_store.open_circuit(
            blocked_until=deadline, failure_count=1, reason="HTTP 429",
            now=now, topic_id=None,
        )
    download = FakeDownload([DownloadResult(ProbeState.NOT_READY, None, None)])
    delays: list[float] = []

    async def advance_clock(delay: float) -> None:
        """Advance through idle waits, stopping at the first record pacing wait."""
        nonlocal now
        delays.append(delay)
        if download.call_count:
            assert now == deadline
            raise asyncio.CancelledError
        assert len(delays) <= 2, "did not process the record at its deadline"
        now += delay

    async with httpx2.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            await transcript_loop(
                settings, async_queue_store, client, sleep=advance_clock,
                download_audio=download,
            )

    assert download.call_count == 1
    assert delays == [DEFAULT_EMPTY_QUEUE_SLEEP, 15.0, DEFAULT_RECORD_PACING]
