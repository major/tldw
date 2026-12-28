"""Tests for the worker's LLM takeaway path.

Every I/O seam is injected: a fake download, compress, and transcribe (none of
which should run for a cached transcript), a fake plain ``send``, a fake
``send_embeds``, and a fake ``analyze``. The async worker and the sync assertions
use separate connections to the same temporary queue database. No test touches
the network or waits on a real sleep.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError

from helpers import (
    make_settings,
    make_takeaways,
    make_video_entry,
    read_queue_row,
)
from tldw.async_queue import AsyncQueueStore
from tldw.audio import DownloadResult
from tldw.config import Settings
from tldw.llm import Takeaways
from tldw.analyzer import AnalysisError, AnalysisUnavailableError, InvalidAnalysisReply
from tldw.queue import QueueRecord, QueueStore
from tldw.worker import DEFAULT_MAX_LLM_ATTEMPTS, _process_record_audio

# Identifier shared by the cached-transcript test records.
_VIDEO_ID = "dQw4w9WgXcQ"
# make_video_entry defaults to this title and channel, so the header assertion
# checks that the worker passes record.title through to the builder.
_VIDEO_TITLE = f"Test {_VIDEO_ID}"
_CHANNEL = "Test Channel"
# Any valid snowflake turns alerts on, so a missing failure_alerts row means something.
_ALERT_USER = "559804419261071363"


def _write_txt(tmp_path: Path, video_id: str) -> Path:
    """Write a small ``.txt`` transcript file and return its path."""
    path = tmp_path / f"{video_id}.txt"
    path.write_text("Hello transcript\n", encoding="utf-8")
    return path


def _write_empty_txt(tmp_path: Path, video_id: str) -> Path:
    """Write an empty ``.txt`` transcript so the LLM stage sees no text."""
    path = tmp_path / f"{video_id}.txt"
    path.write_text("", encoding="utf-8")
    return path


def _enqueue_with_path(
    queue_store: QueueStore, path: Path, video_id: str, now: float
) -> None:
    """Enqueue a record and pre-set its cached transcript path."""
    queue_store.enqueue(make_video_entry(video_id), now=now)
    queue_store.mark_attempt(
        video_id, now=now, next_attempt_at=now, transcript_path=str(path)
    )


def _fetch(queue_store: QueueStore, now: float) -> QueueRecord:
    """Fetch the single pending record, asserting it exists."""
    record = queue_store.next_due(now=now)
    assert record is not None
    return record


async def _download_should_not_run(*args: object, **kwargs: object) -> DownloadResult:
    """Download fake that fails the test if it is ever called."""
    raise AssertionError("download should not have been called")


def _compress_should_not_run(*args: object, **kwargs: object) -> Path:
    """Compress fake that fails the test if it is ever called."""
    raise AssertionError("compress should not have been called")


async def _transcribe_should_not_run(*args: object, **kwargs: object) -> str:
    """Transcribe fake that fails the test if it is ever called."""
    raise AssertionError("transcribe should not have been called")


class CountingSend:
    """Plain-send fake that counts calls and records the message bodies."""

    def __init__(self) -> None:
        """Start with no recorded messages."""
        self.calls = 0
        self.contents: list[str] = []

    async def __call__(
        self, client: object, url: str, content: str, **kwargs: object
    ) -> None:
        """Capture a plain message without contacting Discord."""
        self.calls += 1
        self.contents.append(content)


class CountingSendEmbeds:
    """Capture embed sends and optionally simulate a delivery failure."""

    def __init__(self, *, raises: Exception | None = None) -> None:
        """Start with no recorded payloads and configure any delivery error."""
        self.calls = 0
        self.embeds: list[list[dict[str, Any]]] = []
        self.raises = raises

    async def __call__(
        self, client: object, url: str, embeds: list[dict[str, Any]], **kwargs: object
    ) -> None:
        """Capture an embed payload and replay any configured failure."""
        self.calls += 1
        self.embeds.append(embeds)
        if self.raises is not None:
            raise self.raises


class FakeAnalyze:
    """Analyze fake that returns a canned result or raises."""

    def __init__(
        self,
        *,
        result: Takeaways | None = None,
        raises: BaseException | None = None,
    ) -> None:
        """Configure the result or failure returned by analysis."""
        self.calls = 0
        self.result = result
        self.raises = raises

    async def __call__(self, rendered: str, video_id: str, title: str) -> Takeaways:
        """Count the analysis request and produce the configured outcome."""
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        assert self.result is not None
        return self.result


async def _run(
    queue_store: QueueStore,
    tmp_path: Path,
    *,
    settings: Settings,
    now: float,
    analyze: FakeAnalyze,
    sender: CountingSend,
    embeds_sender: CountingSendEmbeds,
) -> None:
    """Drive a cached-transcript record on a separate connection to the test DB."""
    record = _fetch(queue_store, now)
    store = await AsyncQueueStore.open(tmp_path / "queue.sqlite3")
    try:
        async with httpx2.AsyncClient() as client:
            await _process_record_audio(
                record,
                settings,
                store,
                client,
                download_audio=_download_should_not_run,
                compress_audio=_compress_should_not_run,
                transcribe=_transcribe_should_not_run,
                analyze=analyze,
                send=sender,
                send_embeds=embeds_sender,
                now=now,
            )
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


async def test_llm_success_sends_embeds_and_marks_done(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A successful analysis posts three embeds and marks DONE with llm_embeds."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="test-key",
    )
    now = 1000.0
    _enqueue_with_path(queue_store, _write_txt(tmp_path, _VIDEO_ID), _VIDEO_ID, now)
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()
    analyzer = FakeAnalyze(
        result=make_takeaways(
            bullet_text="Bullet {i}",
            bullet_times=[[0], [30], [60]],
            bottom_line="Stocks rally",
        )
    )

    # Act
    await _run(
        queue_store,
        tmp_path,
        settings=settings,
        now=now,
        analyze=analyzer,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert analyzer.calls == 1
    assert embeds_sender.calls == 1
    embeds = embeds_sender.embeds[0]
    assert len(embeds) == 4
    assert embeds[0]["title"] == f"{_CHANNEL}: {_VIDEO_TITLE}"
    assert "**Bottom line:** Stocks rally" in embeds[0]["description"]
    assert sender.calls == 0
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert row["detail"] == "llm_embeds"


# ---------------------------------------------------------------------------
# Skip paths
# ---------------------------------------------------------------------------


async def test_empty_transcript_skips_analysis_and_sends_plain(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """An empty transcript skips the LLM and sends the plain digest."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="test-key",
    )
    now = 1000.0
    path = _write_empty_txt(tmp_path, _VIDEO_ID)
    _enqueue_with_path(queue_store, path, _VIDEO_ID, now)
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()
    analyzer = FakeAnalyze(raises=AssertionError("analyze should not have run"))

    # Act
    await _run(
        queue_store,
        tmp_path,
        settings=settings,
        now=now,
        analyze=analyzer,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert analyzer.calls == 0
    assert sender.calls == 1
    assert embeds_sender.calls == 0
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert row["detail"] == "empty_transcript"


# ---------------------------------------------------------------------------
# Fallback paths
# ---------------------------------------------------------------------------


def _validation_error() -> ValidationError:
    """Produce a real ValidationError from a deliberately invalid model."""
    try:
        Takeaways.model_validate({"items": []})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected Takeaways validation to fail")


def _alert_count(path: Path, video_id: str) -> int:
    """Count failure_alerts rows for one video straight from the SQLite file."""
    conn = sqlite3.connect(str(path))
    try:
        (count,) = conn.execute(
            "SELECT COUNT(*) FROM failure_alerts WHERE video_id = ?", (video_id,)
        ).fetchone()
    finally:
        conn.close()
    return count


# Transient failures retry until the final attempt; the boundary is tested below.
@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError(),
        AnalysisUnavailableError("OpenAI summary request returned HTTP 503"),
        InvalidAnalysisReply("OpenAI returned invalid takeaway JSON"),
    ],
    ids=["builtin_timeout", "openai_unavailable", "invalid_json"],
)
@pytest.mark.parametrize(("prior_attempts", "delay"), [(0, 30), (1, 60)], ids=["first", "second"])
async def test_transient_llm_failure_reschedules_without_posting(
    queue_store: QueueStore,
    tmp_path: Path,
    exc: BaseException,
    prior_attempts: int,
    delay: float,
) -> None:
    """A transient failure retries on the LLM count without posting or alerting."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="test-key",
        discord_alert_user_id=_ALERT_USER,
        poll_base_seconds=30,
    )
    now = 1000.0
    transcript = _write_txt(tmp_path, _VIDEO_ID)
    _enqueue_with_path(queue_store, transcript, _VIDEO_ID, now)
    for _ in range(2):
        queue_store.mark_attempt(_VIDEO_ID, now=now)
    for _ in range(prior_attempts):
        queue_store.mark_llm_attempt(_VIDEO_ID)
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()
    analyzer = FakeAnalyze(raises=exc)

    # Act
    await _run(
        queue_store,
        tmp_path,
        settings=settings,
        now=now,
        analyze=analyzer,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert analyzer.calls == 1
    assert sender.calls == 0
    assert embeds_sender.calls == 0
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] is None
    assert row["next_attempt_at"] == now + delay
    assert row["attempts"] == 3
    assert row["llm_attempts"] == prior_attempts + 1
    assert row["transcript_path"] == str(transcript)
    assert _alert_count(tmp_path / "queue.sqlite3", _VIDEO_ID) == 0


async def test_embed_delivery_failure_reschedules_with_delivery_backoff(
    queue_store: QueueStore, tmp_path: Path,
) -> None:
    """A failed send uses the 300s base and preserves the cached transcript."""
    settings = make_settings(tmp_path, poll_base_seconds=30)
    now = 1000.0
    transcript = _write_txt(tmp_path, _VIDEO_ID)
    _enqueue_with_path(queue_store, transcript, _VIDEO_ID, now)
    queue_store.mark_attempt(_VIDEO_ID, now=now)
    analyzer = FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}"))
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds(raises=RuntimeError("webhook unavailable"))

    await _run(
        queue_store, tmp_path, settings=settings, now=now,
        analyze=analyzer, sender=sender, embeds_sender=embeds_sender,
    )

    assert queue_store.next_due(now=2199) is None
    retry = _fetch(queue_store, 2200)
    assert retry.next_attempt_at == 2200  # Attempt three: 300 * 4 seconds.
    assert retry.attempts == 2 and retry.llm_attempts == 1
    assert retry.transcript_path == str(transcript)
    assert transcript.exists()
    assert analyzer.calls == embeds_sender.calls == 1
    assert sender.calls == 0


@pytest.mark.parametrize("failure", [
    "UPDATE OF terminal_state ON videos",
    "INSERT ON failure_alerts WHEN NEW.stage = 'analysis'",
])
async def test_analysis_alert_and_terminal_state_roll_back_together(
    queue_store: QueueStore, tmp_path: Path, failure: str
) -> None:
    """An interrupted final write leaves neither a stale alert nor a lost job."""
    settings = make_settings(tmp_path, discord_alert_user_id=_ALERT_USER)
    now = 1000.0
    _enqueue_with_path(queue_store, _write_txt(tmp_path, _VIDEO_ID), _VIDEO_ID, now)
    db = tmp_path / "queue.sqlite3"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            f"CREATE TRIGGER interrupt BEFORE {failure} "
            "BEGIN SELECT RAISE(ABORT, 'interrupted'); END"
        )
    await _run(
        queue_store, tmp_path, settings=settings, now=now,
        analyze=FakeAnalyze(raises=ValueError("permanent failure")),
        sender=CountingSend(), embeds_sender=CountingSendEmbeds(),
    )
    row = read_queue_row(db, _VIDEO_ID)
    assert row["terminal_state"] is None
    assert row["next_attempt_at"] > now
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute(
            "SELECT 1 FROM failure_alerts WHERE stage = 'analysis'"
        ).fetchone() is None


async def test_llm_attempts_at_cap_skips_analysis_and_posts_notice(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """A record that already used every attempt posts a notice without calling the LLM."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="test-key",
    )
    now = 1000.0
    _enqueue_with_path(queue_store, _write_txt(tmp_path, _VIDEO_ID), _VIDEO_ID, now)
    for _ in range(DEFAULT_MAX_LLM_ATTEMPTS):
        queue_store.mark_llm_attempt(_VIDEO_ID)
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()
    analyzer = FakeAnalyze(raises=TimeoutError())

    # Act
    await _run(
        queue_store,
        tmp_path,
        settings=settings,
        now=now,
        analyze=analyzer,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert analyzer.calls == 0
    assert sender.calls == 1
    assert embeds_sender.calls == 0
    assert (
        f"⚠️ Summary failed after {DEFAULT_MAX_LLM_ATTEMPTS} attempts"
        in sender.contents[0]
    )
    assert "Hello transcript" not in sender.contents[0]
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert row["detail"] == "llm_error"


@pytest.mark.parametrize("exc", [TimeoutError(), InvalidAnalysisReply()])
async def test_final_transient_llm_failure_posts_error_notice_only(
    queue_store: QueueStore, tmp_path: Path, exc: Exception
) -> None:
    """A third transient failure posts one notice with no transcript text."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="test-key",
    )
    now = 1000.0
    _enqueue_with_path(queue_store, _write_txt(tmp_path, _VIDEO_ID), _VIDEO_ID, now)
    queue_store.mark_llm_attempt(_VIDEO_ID)
    queue_store.mark_llm_attempt(_VIDEO_ID)
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()
    analyzer = FakeAnalyze(raises=exc)

    # Act
    await _run(
        queue_store,
        tmp_path,
        settings=settings,
        now=now,
        analyze=analyzer,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert sender.calls == 1
    assert embeds_sender.calls == 0
    assert sender.contents[0].count(f"⚠️ Summary failed: {type(exc).__name__}") == 1
    assert "Hello transcript" not in sender.contents[0]
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert row["detail"] == "llm_error"
    assert row["llm_attempts"] == 3


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            AnalysisError("OpenAI refused to summarize the transcript"),
            "⚠️ Summary failed: AnalysisError: OpenAI refused to summarize the transcript",
        ),
        (_validation_error(), "⚠️ Summary failed: ValidationError"),
        (RuntimeError("weird"), "⚠️ Summary failed: RuntimeError: weird"),
    ],
    ids=["refusal", "validation", "catch_all"],
)
async def test_permanent_llm_failure_posts_error_notice_immediately(
    queue_store: QueueStore, tmp_path: Path, exc: BaseException, expected: str
) -> None:
    """A permanent failure posts the error type and message on the first attempt."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="test-key",
    )
    now = 1000.0
    _enqueue_with_path(queue_store, _write_txt(tmp_path, _VIDEO_ID), _VIDEO_ID, now)
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()
    analyzer = FakeAnalyze(raises=exc)

    # Act
    await _run(
        queue_store,
        tmp_path,
        settings=settings,
        now=now,
        analyze=analyzer,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert analyzer.calls == 1
    assert sender.calls == 1
    assert embeds_sender.calls == 0
    assert expected in sender.contents[0]
    assert "Hello transcript" not in sender.contents[0]
    # The summary is one line: nothing follows it, even for multi-line messages.
    assert "\n" not in sender.contents[0].split("⚠️ Summary failed:", 1)[1]
    row = read_queue_row(tmp_path / "queue.sqlite3", _VIDEO_ID)
    assert row["terminal_state"] == "DONE"
    assert row["detail"] == "llm_error"
    # An LLM failure is not a probe, so attempts stays at the cached-path value.
    assert row["attempts"] == 1


# ---------------------------------------------------------------------------
# Optional timestamps (audio backend)
# ---------------------------------------------------------------------------


async def test_takeaways_without_timestamps_render_plain(
    queue_store: QueueStore, tmp_path: Path
) -> None:
    """Audio-backend takeaways render plain bullet lines, not deep links."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="test-key",
    )
    now = 1000.0
    _enqueue_with_path(queue_store, _write_txt(tmp_path, _VIDEO_ID), _VIDEO_ID, now)
    sender = CountingSend()
    embeds_sender = CountingSendEmbeds()
    analyzer = FakeAnalyze(result=make_takeaways(bullet_text="Bullet {i}"))

    # Act
    await _run(
        queue_store,
        tmp_path,
        settings=settings,
        now=now,
        analyze=analyzer,
        sender=sender,
        embeds_sender=embeds_sender,
    )

    # Assert
    assert analyzer.calls == 1
    assert embeds_sender.calls == 1
    takeaway_embeds = embeds_sender.embeds[0][1:]
    descriptions = [embed["description"] for embed in takeaway_embeds]
    assert len(descriptions) == 3
    assert all("youtu.be" not in description for description in descriptions)
    assert all("- Bullet" in description for description in descriptions)
