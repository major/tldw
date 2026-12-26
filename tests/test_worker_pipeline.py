"""Regression tests for the bounded transcript scheduler and its restart behavior."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import AsyncGenerator, Coroutine
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
from helpers import make_settings, make_takeaways, make_video_entry

from tldw import worker
from tldw.async_queue import AsyncQueueStore
from tldw.audio import DownloadResult, ProbeState
from tldw.config import Settings
from tldw.queue import QueueStore, open_store
from tldw.takeaways import Takeaways
from tldw.topics import Topic, TopicRegistry


def _settings(tmp_path: Path) -> Settings:
    """Configure an isolated queue and fake provider endpoints."""
    return make_settings(
        tmp_path,
        openai_api_key="test-key",
        discord_webhook_url="https://example.test/default",
        audio_dir=tmp_path / "audio",
    )


@asynccontextmanager
async def _worker_queue(path: Path) -> AsyncGenerator[AsyncQueueStore]:
    """Open a worker store and join its SQLite executor before leaving the test."""
    store = await AsyncQueueStore.open(path)
    try:
        yield store
    finally:
        await store.close()


@asynccontextmanager
async def _running(loop: Coroutine[Any, Any, None]) -> AsyncGenerator[None]:
    """Run the scheduler in the background, then cancel and join it."""
    task = asyncio.create_task(loop)
    try:
        async with asyncio.timeout(5):
            yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _compress(raw: Path, dest: Path, **_kwargs: Any) -> Path:
    """Stand in for ffmpeg and keep a recognizable artifact per video."""
    dest.write_bytes(raw.read_bytes())
    return dest


async def _no_download(*_args: Any, **_kwargs: Any) -> DownloadResult:
    """Return a terminal error if a cached job unexpectedly tries YouTube."""
    return DownloadResult(ProbeState.UNAVAILABLE, None, "unexpected download")


def _claimed(path: Path) -> set[str]:
    """Inspect committed claims through a separate SQLite connection."""
    with sqlite3.connect(path) as reader:
        return {row[0] for row in reader.execute("SELECT video_id FROM videos WHERE claimed")}


@pytest.mark.parametrize("stage", ["transcribe", "analyze", "send"])
async def test_slow_downstream_stage_does_not_hold_up_second_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Finish a second fresh video while the first is held at a downstream stage."""
    settings = _settings(tmp_path)
    monkeypatch.setattr(worker, "DEFAULT_RECORD_PACING", 0)
    entered = asyncio.Event()
    release = asyncio.Event()
    fast_delivered = asyncio.Event()
    idle = asyncio.Event()
    downloads: list[str] = []
    topics = {
        key: Topic(key, True, (), "prompt", "HOOK", f"https://example.test/{key}")
        for key in ("slow", "fast")
    }

    async def download(url: str, *, dest_dir: Path, **_kwargs: Any) -> DownloadResult:
        """Write a separate raw file per video and wait for the intended overlap."""
        video = url.split("=")[-1]
        downloads.append(video)
        if video == "fast":
            await entered.wait()
        raw = dest_dir / f"{video}.raw"
        raw.write_text(video)
        return DownloadResult(ProbeState.READY, str(raw), None)

    async def transcribe(path: Path, **_kwargs: Any) -> str:
        """Pause the first transcription when exercising that stage."""
        video = path.read_text()
        if stage == "transcribe" and video == "slow":
            entered.set()
            await release.wait()
        return video

    async def analyze(_text: str, video: str, _title: str) -> Takeaways:
        """Pause first analysis when exercising that stage."""
        if stage == "analyze" and video == "slow":
            entered.set()
            await release.wait()
        return make_takeaways()

    async def send(_client: httpx2.AsyncClient, url: str, _embeds: object) -> None:
        """Pause one destination without holding the other destination's slot."""
        if url.endswith("/slow") and stage == "send":
            entered.set()
            await release.wait()
        if url.endswith("/fast"):
            fast_delivered.set()

    async def sleep(_delay: float) -> None:
        """Observe the scheduler once both claims have completed."""
        idle.set()
        await asyncio.Future()

    store = open_store(settings.queue_file)
    try:
        store.enqueue(make_video_entry("slow"), topic_id="slow")
        store.enqueue(make_video_entry("fast"), topic_id="fast")
        async with (
            httpx2.AsyncClient() as client,
            _worker_queue(settings.queue_file) as queue,
            _running(worker.transcript_loop(
                settings, queue, client, registry=TopicRegistry(topics, {}),
                sleep=sleep, download_audio=download, compress_audio=_compress,
                transcribe=transcribe, analyze=analyze, send_embeds=send,
            )),
        ):
            await fast_delivered.wait()
            assert entered.is_set() and not release.is_set()
            assert "slow" in _claimed(settings.queue_file)
            assert downloads == ["slow", "fast"]
            release.set()
            await idle.wait()
        assert store.counts() == {"pending": 0, "DONE": 2}
    finally:
        store.close()


async def test_downloads_stay_serial_and_paced_while_cached_work_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Complete cached work during a probe; start the next probe after the pause."""
    settings = _settings(tmp_path)
    pacing = 0.05
    monkeypatch.setattr(worker, "DEFAULT_RECORD_PACING", pacing)
    started = asyncio.Event()
    release = asyncio.Event()
    cached_delivered = asyncio.Event()
    next_probe = asyncio.Event()
    probes: list[str] = []
    completed_at = 0.0

    async def download(url: str, **_kwargs: Any) -> DownloadResult:
        """Hold the first probe and record the start time of the second one."""
        nonlocal completed_at
        video = url.split("=")[-1]
        probes.append(video)
        if video == "one":
            started.set()
            await release.wait()
            completed_at = time.monotonic()
        else:
            assert time.monotonic() - completed_at >= pacing
            next_probe.set()
        return DownloadResult(ProbeState.NOT_READY, None, None)

    async def send(_client: httpx2.AsyncClient, _url: str, _text: str) -> None:
        """Observe delivery of the only cached video."""
        cached_delivered.set()

    transcript = settings.transcript_dir / "cached.txt"
    transcript.parent.mkdir()
    transcript.write_text("cached transcript")
    store = open_store(settings.queue_file)
    try:
        store.enqueue(make_video_entry("one"))
        store.enqueue(make_video_entry("two"))
        store.enqueue(make_video_entry("cached"))
        store.reschedule("cached", transcript_path=str(transcript))
        async with (
            httpx2.AsyncClient() as client,
            _worker_queue(settings.queue_file) as queue,
            _running(worker.transcript_loop(
                settings, queue, client, download_audio=download, send=send,
            )),
        ):
            await started.wait()
            await cached_delivered.wait()
            assert probes == ["one"]
            release.set()
            await next_probe.wait()
            assert probes == ["one", "two"]
    finally:
        store.close()


async def test_claim_batch_and_provider_calls_are_bounded(tmp_path: Path) -> None:
    """Claim only a bounded batch and run at most two concurrent transcriptions."""
    settings = _settings(tmp_path)
    parked = asyncio.Event()
    started = asyncio.Event()
    calls: list[Path] = []

    class ObserveWakeup(asyncio.Event):
        """Signal when the scheduler waits rather than admitting another job."""

        async def wait(self) -> Literal[True]:
            """Observe admission pressure before parking the scheduler."""
            parked.set()
            return await super().wait()

    async def transcribe(path: Path, **_kwargs: Any) -> str:
        """Fill all transcription slots without finishing a call."""
        calls.append(path)
        if len(calls) == 2:
            started.set()
        return await asyncio.Future()

    store = open_store(settings.queue_file)
    try:
        for number in range(10):
            video = str(number)
            path = tmp_path / f"{video}.webm"
            path.write_bytes(b"audio")
            store.enqueue(make_video_entry(video))
            store.reschedule(video, audio_path=str(path))
        async with (
            httpx2.AsyncClient() as client,
            _worker_queue(settings.queue_file) as queue,
            _running(worker.transcript_loop(
                settings, queue, client, wakeup=ObserveWakeup(),
                transcribe=transcribe, download_audio=_no_download,
            )),
        ):
            await parked.wait()
            await started.wait()
            assert len(_claimed(settings.queue_file)) == 4
            assert len(calls) == 2
        assert _claimed(settings.queue_file) == set()
        assert store.counts() == {"pending": 10}
    finally:
        store.close()


@pytest.mark.parametrize("checkpoint", ["audio", "transcript"])
async def test_shutdown_resumes_from_last_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkpoint: str
) -> None:
    """Resume a cancelled job after reopening SQLite without redownloading it."""
    settings = _settings(tmp_path)
    monkeypatch.setattr(worker, "DEFAULT_RECORD_PACING", 0)
    interrupted = asyncio.Event()
    transcriptions: list[bytes] = []
    deliveries: list[str] = []

    async def download(_url: str, *, dest_dir: Path, **_kwargs: Any) -> DownloadResult:
        """Write the initial audio artifact once."""
        raw = dest_dir / "resume.raw"
        raw.write_bytes(b"durable audio")
        return DownloadResult(ProbeState.READY, str(raw), None)

    async def transcribe(path: Path, **_kwargs: Any) -> str:
        """Stop at the audio checkpoint, or complete transcription."""
        transcriptions.append(path.read_bytes())
        if checkpoint == "audio" and not interrupted.is_set():
            interrupted.set()
            await asyncio.Future()
        return "durable transcript"

    async def send(_client: httpx2.AsyncClient, _url: str, text: str) -> None:
        """Stop at the transcript checkpoint, or capture the restarted delivery."""
        if checkpoint == "transcript" and not interrupted.is_set():
            interrupted.set()
            await asyncio.Future()
        deliveries.append(text)

    async def stop_when_idle(_delay: float) -> None:
        """Stop the restarted scheduler after it has drained its work."""
        raise asyncio.CancelledError

    store = open_store(settings.queue_file)
    async with httpx2.AsyncClient() as client:
        try:
            store.enqueue(make_video_entry("resume"))
            async with (
                _worker_queue(settings.queue_file) as queue,
                _running(worker.transcript_loop(
                    settings, queue, client, download_audio=download, compress_audio=_compress,
                    transcribe=transcribe, send=send,
                )),
            ):
                await interrupted.wait()
                assert _claimed(settings.queue_file) == {"resume"}
            assert _claimed(settings.queue_file) == set()
        finally:
            store.close()

        async with _worker_queue(settings.queue_file) as reopened, asyncio.timeout(5):
            with pytest.raises(asyncio.CancelledError):
                await worker.transcript_loop(
                    settings, reopened, client, download_audio=_no_download,
                    transcribe=transcribe, send=send, sleep=stop_when_idle,
                )
            assert await reopened.run(QueueStore.counts) == {"pending": 0, "DONE": 1}

    assert transcriptions == [b"durable audio"] * (2 if checkpoint == "audio" else 1)
    assert len(deliveries) == 1 and "durable transcript" in deliveries[0]


async def test_cancel_during_lock_acquisition_does_not_leak_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Release the lock if the DB thread acquired it just as shutdown began."""
    settings = _settings(tmp_path)
    loop = asyncio.get_running_loop()
    acquired = asyncio.Event()
    report = threading.Event()
    start_processing = QueueStore.start_processing

    def acquire(store: QueueStore) -> bool:
        """Pause before reporting a successful acquisition back to the scheduler."""
        result = start_processing(store)
        if result:
            loop.call_soon_threadsafe(acquired.set)
            assert report.wait(5), "test did not release acquisition"
        return result

    monkeypatch.setattr(QueueStore, "start_processing", acquire)
    async with httpx2.AsyncClient() as client, _worker_queue(settings.queue_file) as queue:
        task = asyncio.create_task(worker.transcript_loop(settings, queue, client))
        try:
            await asyncio.wait_for(acquired.wait(), timeout=5)
        finally:
            task.cancel()
            report.set()
            with suppress(asyncio.CancelledError):
                await task
        assert await queue.run(QueueStore.start_processing)


async def test_shutdown_keeps_claim_while_ffmpeg_thread_is_running(tmp_path: Path) -> None:
    """Do not hand ownership to another scheduler while a file writer is active."""
    settings = _settings(tmp_path)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    async def download(_url: str, *, dest_dir: Path, **_kwargs: Any) -> DownloadResult:
        """Produce raw media for the blocking compressor."""
        raw = dest_dir / "one.raw"
        raw.write_bytes(b"audio")
        return DownloadResult(ProbeState.READY, str(raw), None)

    def compress(raw: Path, dest: Path, **kwargs: Any) -> Path:
        """Hold a file write in a thread after scheduler cancellation."""
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5), "test did not release the compressor"
        return _compress(raw, dest, **kwargs)

    store = open_store(settings.queue_file)
    contender = open_store(settings.queue_file)
    try:
        store.enqueue(make_video_entry("one"))
        async with httpx2.AsyncClient() as client, _worker_queue(settings.queue_file) as queue:
            task = asyncio.create_task(worker.transcript_loop(
                settings, queue, client, download_audio=download, compress_audio=compress,
            ))
            try:
                async with asyncio.timeout(5):
                    await started.wait()
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                    assert _claimed(settings.queue_file) == {"one"}
                    assert not contender.start_processing()
            finally:
                release.set()
                if not task.cancelling():
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            assert _claimed(settings.queue_file) == set()
            assert contender.start_processing()
    finally:
        contender.close()
        store.close()
