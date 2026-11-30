"""Background worker that drains the transcript queue.

This module is the heartbeat of the transcript pipeline. It runs forever,
pulling one record at a time out of the SQLite queue, downloading the video's
audio track with yt-dlp, compressing it with ffmpeg, transcribing it with
OpenAI, and posting the takeaways to Discord.

The design is deliberately serial. One worker, one record, one YouTube request
at a time is the main defense against rate limiting: a burst of notifications
for a freshly published batch of videos cannot thunder the extractor. A small
pacing sleep between records adds a second layer for a full backlog.

Crash safety comes from ordering. Before the blocking download runs, the
record's attempt count and last-attempt time are written to disk, and each
stage's artifact (compressed audio, then the ``.txt`` transcript) is persisted
before the next stage runs. If the process is killed mid-stage, the row is
already rescheduled and will resume at the last completed artifact instead of
being stuck as if the attempt never happened.

The queue caches the transcript path on the record. Once the ``.txt``
transcript is on disk, later passes skip download, compress, and transcribe and
go straight to the LLM and send. That means a Discord outage costs retries
against Discord, never against the YouTube request budget.

Two terminal outcomes are not failures of the process. A video whose enqueue
time is older than ``giveup_seconds`` (48 hours by default) is marked
GIVE_UP_NEVER. A video that hits the rate limit
``DEFAULT_MAX_RATE_LIMIT_ATTEMPTS`` times in a row is marked
GIVE_UP_RATE_LIMITED_DEAD so a dead rate-limit budget stops consuming the loop.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import Protocol

import httpx2

# Lazy imports (PEP 810): ``openai`` exception classes and
# ``pydantic_ai.exceptions`` are only referenced inside ``except`` clauses
# below. Eagerly loading ``openai`` here pulls its full client stack
# (httpx, distro, etc.) at module import time, which is wasted work when
# the worker is configured without a key (the transcript pipeline refuses
# to start, so every exception path is dead code in that mode). Defer the
# load to first reference and let the cost ride with the error path.
lazy import openai
lazy import pydantic_ai.exceptions

from tldw.alerts import AlertStore, flush_failure_alert, record_failure
from tldw.audio import (
    CompressError,
    DownloadResult,
    ProbeState,
    build_audio_ydl_opts,
)
from tldw.audio import compress_audio as audio_compress
from tldw.audio import download_audio as audio_download
from tldw.backoff import backoff_delay
from tldw.config import Settings
from tldw.discord import build_takeaway_embeds, format_message
from tldw.discord import send as discord_send
from tldw.discord import send_embeds as discord_send_embeds
from tldw.llm import OpenAIAnalyzer, TakeawayAnalyzer, Takeaways
from tldw.queue import QueueRecord, TerminalState
from tldw.topics import TopicRegistry
from tldw.transcribe import TranscribeError, build_prompt, transcribe

__all__ = ["transcript_loop"]

logger = logging.getLogger(__name__)

# Seconds to sleep when the queue is empty. Long enough to avoid busy-waiting,
# short enough to feel responsive when a new video arrives.
DEFAULT_EMPTY_QUEUE_SLEEP: float = 60.0
# Per-record pacing. The serial design is the main rate-limit defense; this is
# the secondary pacing for a full backlog.
DEFAULT_RECORD_PACING: float = 5.0
# After this many consecutive RATE_LIMITED results for one record, give up
# rather than drain the rate-limit budget. With backoff base 300s and cap
# 3600s, seven waits total roughly 4 hours before the eighth 429 trips.
DEFAULT_MAX_RATE_LIMIT_ATTEMPTS: int = 8
# 🧭 Total takeaway LLM calls per record, counting the first try. Transient
# failures reschedule until this many calls have run; the last failure then
# posts an error notice instead of retrying again.
DEFAULT_MAX_LLM_ATTEMPTS: int = 3

# Type aliases for the injectable seams. The download and compress signatures
# are left open (``...``) because the real implementations use keyword-only
# arguments; tests inject callables with the same shape.
SleepFn = Callable[[float], Awaitable[None]]
SendFn = Callable[..., Awaitable[None]]
SendEmbedsFn = Callable[..., Awaitable[None]]
AnalyzeFn = Callable[[str, str, str], Awaitable[Takeaways]]
"""Signature: (rendered_transcript, video_id, title) -> Takeaways."""
DownloadAudioFn = Callable[..., DownloadResult]
"""Signature mirrors the real download; the real call is kwarg-only, tests inject the same shape."""
CompressAudioFn = Callable[..., Path]
"""Signature mirrors the real compress; the real call is kwarg-only, tests inject the same shape."""
TranscribeFn = Callable[..., Awaitable[str]]
"""Signature: (audio_path, **context) -> transcript text. The keyword
context lets the caller pass ``title`` and ``channel_name`` so the
transcription prompt can be built from the entry metadata. Tests inject
fakes via the same shape."""


class WorkerStore(AlertStore, Protocol):
    """Queue operations used by the transcript pipeline."""

    def next_due(self, *, topic_ids: Collection[str] | None = None) -> QueueRecord | None:
        """Find a due job."""
        ...

    def mark_attempt(self, video_id: str, *, now: float | None = None) -> None:
        """Count an attempt."""
        ...

    def mark_llm_attempt(self, video_id: str) -> None:
        """Count an LLM attempt."""
        ...

    def reschedule(
        self,
        video_id: str,
        *,
        next_attempt_at: float | None = None,
        transcript_path: str | None = None,
        audio_path: str | None = None,
        rate_limit_streak: int | None = None,
    ) -> None:
        """Update the schedule or checkpoints."""
        ...

    def clear_audio_path(self, video_id: str) -> None:
        """Clear the audio checkpoint."""
        ...

    def mark_terminal(
        self, video_id: str, state: TerminalState, *, detail: str | None = None
    ) -> None:
        """Resolve a job."""
        ...


def _default_analyze_factory(
    settings: Settings, *, system_prompt: str | None = None
) -> AnalyzeFn:
    """Build the production analyzer from settings. Returns a closure."""
    analyzer: TakeawayAnalyzer = (
        OpenAIAnalyzer(settings)
        if system_prompt is None
        else OpenAIAnalyzer(settings, system_prompt=system_prompt)
    )

    async def _analyze(rendered: str, video_id: str, title: str) -> Takeaways:
        return await analyzer.analyze(rendered, video_id=video_id, title=title)

    return _analyze


def _default_transcribe_factory(settings: Settings) -> TranscribeFn:
    """Bind transcribe() with settings; the worker injects the seam."""

    async def _transcribe(
        path: Path,
        *,
        title: str | None = None,
        channel_name: str | None = None,
    ) -> str:
        prompt = build_prompt(title=title, channel_name=channel_name)
        return await transcribe(
            path,
            model=settings.transcribe_model,
            api_key=settings.openai_api_key or "",
            base_url=settings.openai_base_url,
            timeout_s=settings.transcribe_timeout_seconds,
            prompt=prompt,
            keywords=settings.transcribe_keywords or None,
        )

    return _transcribe


async def transcript_loop(
    settings: Settings,
    store: WorkerStore,
    client: httpx2.AsyncClient,
    *,
    once: bool = False,
    sleep: SleepFn = asyncio.sleep,
    send: SendFn = discord_send,
    send_embeds: SendEmbedsFn = discord_send_embeds,
    analyze: AnalyzeFn | None = None,
    download_audio: DownloadAudioFn | None = None,
    compress_audio: CompressAudioFn | None = None,
    transcribe: TranscribeFn | None = None,
    registry: TopicRegistry | None = None,
) -> None:
    """Drain the queue until cancelled, or run one tick with ``once=True``.

    Mirrors the lifecycle of ``_renewal_loop`` in app.py: it returns immediately
    when the pipeline is not configured, then runs forever in a ``while True``,
    catching and logging per-record exceptions so a single bad record never
    kills the loop.

    A single tick handles at most one due record and one alert, without
    sleeping between iterations. Queue read failures propagate in this mode.

    The default ``send`` and ``send_embeds`` are the real modules; tests inject
    fakes through the keyword arguments. The default ``sleep`` is
    ``asyncio.sleep``. ``analyze``, ``transcribe``, ``download_audio``, and
    ``compress_audio`` are resolved once from settings when not injected, so the
    seams can be faked in tests without touching the network or the filesystem.
    """
    if not (
        any(t.webhook_url for t in registry.topics.values())
        if registry is not None
        else settings.discord_webhook_url
    ):
        logger.info("transcript worker skipping: TLDW_DISCORD_WEBHOOK_URL is not set")
        return
    # The audio backend has no plain-digest fallback without a key: without it,
    # transcription can never run, so the worker refuses to start.
    if not settings.openai_api_key:
        logger.error("audio backend requires TLDW_OPENAI_API_KEY; worker not starting")
        return
    analyzers: dict[str, AnalyzeFn] | None = None
    if analyze is None:
        if registry is None:
            analyze = _default_analyze_factory(settings)
        else:
            analyzers = {
                key: _default_analyze_factory(
                    settings, system_prompt=topic.system_prompt
                )
                for key, topic in registry.topics.items()
                if topic.webhook_url
            }
            analyze = next(iter(analyzers.values()))
    if transcribe is None:
        transcribe = _default_transcribe_factory(settings)
    if download_audio is None:
        download_audio = audio_download
    if compress_audio is None:
        compress_audio = audio_compress
    settings.audio_dir.mkdir(parents=True, exist_ok=True)
    await _run_loop(
        store,
        client,
        settings,
        once=once,
        sleep=sleep,
        download_audio=download_audio,
        compress_audio=compress_audio,
        transcribe=transcribe,
        analyze=analyze,
        send=send,
        send_embeds=send_embeds,
        registry=registry,
        analyzers=analyzers,
    )


async def _run_loop(
    store: WorkerStore,
    client: httpx2.AsyncClient,
    settings: Settings,
    *,
    once: bool = False,
    sleep: SleepFn,
    download_audio: DownloadAudioFn,
    compress_audio: CompressAudioFn,
    transcribe: TranscribeFn,
    analyze: AnalyzeFn,
    send: SendFn,
    send_embeds: SendEmbedsFn,
    registry: TopicRegistry | None = None,
    analyzers: dict[str, AnalyzeFn] | None = None,
) -> None:
    """Run the serial drain loop.

    Each iteration pulls the oldest due record from the supplied store and hands
    it to ``_process_record_audio`` with the shared seams, then checks for an
    alert. In daemon mode, the loop sleeps after the tick or after a queue read
    failure. In once mode, it exits after the tick or raises on a read failure.
    A per-record exception is logged without stopping alert delivery.
    """
    next_alert_attempt_at = 0.0
    cooldowns: dict[str, float] = {}
    drainable = (
        tuple(key for key, topic in registry.topics.items() if topic.webhook_url)
        if registry is not None
        else ("default",)
    )

    while True:
        try:
            record = store.next_due(topic_ids=drainable)
        except Exception:
            if once:
                raise
            logger.exception("queue next_due raised")
            await sleep(DEFAULT_EMPTY_QUEUE_SLEEP)
            continue

        if record is not None:
            try:
                record_settings = settings
                if registry is not None:
                    record_settings = settings.model_copy(
                        update={
                            "discord_webhook_url": registry.topics[
                                record.topic_id
                            ].webhook_url
                        }
                    )
                await _process_record_audio(
                    record,
                    record_settings,
                    store,
                    client,
                    download_audio=download_audio,
                    compress_audio=compress_audio,
                    transcribe=transcribe,
                    analyze=analyzers[record.topic_id]
                    if analyzers is not None
                    else analyze,
                    send=send,
                    send_embeds=send_embeds,
                )
            except Exception as exc:
                logger.warning(
                    "processing raised: video=%s topic=%s error=%s",
                    record.video_id,
                    record.topic_id,
                    type(exc).__name__,
                )
                record_failure(
                    settings,
                    store,
                    record,
                    "processing",
                    "Video processing failed.",
                    True,
                )
        if registry is not None:
            await flush_failure_alert(
                settings, store, client, registry=registry, cooldowns=cooldowns
            )
        elif time.monotonic() >= next_alert_attempt_at:
            if not await flush_failure_alert(settings, store, client):
                next_alert_attempt_at = time.monotonic() + 60.0
        if once:
            return
        await sleep(
            DEFAULT_EMPTY_QUEUE_SLEEP if record is None else DEFAULT_RECORD_PACING
        )


def first_lines(text: str, n: int) -> list[str]:
    """Return the first ``n`` non-empty lines of ``text``, each stripped.

    Raises ValueError when ``n`` is negative, since that is a caller bug rather
    than an empty result.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    lines: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped:
            lines.append(stripped)
    return lines[:n]


# ---------------------------------------------------------------------------
# Audio backend
# ---------------------------------------------------------------------------


async def _process_record_audio(
    record: QueueRecord,
    settings: Settings,
    store: WorkerStore,
    client: httpx2.AsyncClient,
    *,
    download_audio: DownloadAudioFn,
    compress_audio: CompressAudioFn,
    transcribe: TranscribeFn,
    analyze: AnalyzeFn,
    send: SendFn,
    send_embeds: SendEmbedsFn,
    now: float | None = None,
) -> None:
    """Process one record through the audio pipeline.

    Stage sequence:
      1. 48h give-up.
      2. If transcript_path is set, read it and skip to LLM/send.
      3. If audio_path is set, skip download+compress and go to transcribe.
      4. Otherwise: mark_attempt(now), download_audio (to_thread).
         - RATE_LIMITED streak / give-up
         - UNAVAILABLE give-up
         - NOT_READY backoff
         - READY: compress_audio (to_thread); on CompressError, reschedule
         - On compress success, delete raw, persist audio_path.
      5. transcribe (await); on 4xx APIStatusError → GIVE_UP_AUDIO.
      6. Write .txt transcript; delete compressed audio; reschedule
         transcript_path= (so a worker crash resumes at the LLM stage).
      7. analyze (LLM); a transient failure reschedules without posting until
         DEFAULT_MAX_LLM_ATTEMPTS, and a permanent or final failure posts an
         error notice with no transcript text.
      8. send_embeds; mark_terminal(DONE, detail="llm_embeds"), or
         mark_terminal(DONE, detail="llm_error") after an error notice.

    Each stage's success is persisted before the next stage runs, so a crash
    resumes at the last completed artifact. ``now`` is the clock seam for tests
    and defaults to ``time.time()``.
    """
    if now is None:
        now = time.time()

    # 48 hour give-up. Measured from enqueued_at, not the video's publish time:
    # the cutoff is about how long we have been trying, not how old the video is.
    if now - record.enqueued_at > settings.giveup_seconds:
        record_failure(
            settings,
            store,
            record,
            "processing",
            "Video processing exceeded the retry window.",
            False,
            now,
        )
        store.mark_terminal(
            record.video_id,
            TerminalState.GIVE_UP_NEVER,
            detail=f"no transcript after {settings.giveup_seconds}s",
        )
        return

    text: str
    if record.transcript_path is not None:
        # The .txt transcript is already cached, so skip download, compress, and
        # transcribe and go straight to the LLM/send stage.
        txt_path = Path(record.transcript_path)
        try:
            text = txt_path.read_text(encoding="utf-8")
        except OSError:
            logger.exception("cached transcript unreadable for %s", record.video_id)
            record_failure(
                settings,
                store,
                record,
                "transcription",
                "Cached transcript could not be read.",
                True,
                now,
            )
            delay = backoff_delay(
                record.attempts + 1,
                base=settings.poll_base_seconds,
                cap=settings.poll_cap_seconds,
                jitter=0.0,
            )
            store.reschedule(record.video_id, next_attempt_at=now + delay)
            return
        logger.info(
            "using cached transcript: video=%s path=%s", record.video_id, txt_path
        )
    else:
        # The compressed audio may already be cached on the row, but a stale
        # path is possible: the audio file is best-effort-deleted after a
        # successful transcribe, while the row's audio_path is only rewritten
        # on a successful re-compress. If the LLM step failed downstream on
        # a previous attempt, the path on disk and the path on the row can
        # disagree, and a naive ``Path(record.audio_path)`` here would
        # point transcribe at a vanished file. Verify the file is present
        # before short-circuiting download+compress; otherwise clear the
        # stale pointer and fall through to re-download.
        compressed: Path | None = None
        if record.audio_path is not None:
            cached = Path(record.audio_path)
            if cached.exists():
                compressed = cached
                logger.info(
                    "using cached audio: video=%s path=%s",
                    record.video_id,
                    compressed,
                )
            else:
                logger.warning(
                    "cached audio_path missing, re-downloading: video=%s path=%s",
                    record.video_id,
                    cached,
                )
                try:
                    store.clear_audio_path(record.video_id)
                except Exception:
                    logger.exception(
                        "failed to clear stale audio_path for %s",
                        record.video_id,
                    )
        if compressed is None:
            raw = await _download_stage(
                record, settings, store, download_audio=download_audio, now=now
            )
            if raw is None:
                return
            compressed = await _compress_stage(
                raw, record, settings, store, compress_audio=compress_audio, now=now
            )
            if compressed is None:
                return
            # Persist before transcribing so a crash resumes at transcribe.
            store.reschedule(record.video_id, audio_path=str(compressed))
        transcribed = await _transcribe_stage(
            compressed, record, settings, store, transcribe=transcribe, now=now
        )
        if transcribed is None:
            return
        text = transcribed

    await _llm_and_send_stage(
        text,
        record,
        settings,
        store,
        client,
        analyze=analyze,
        send=send,
        send_embeds=send_embeds,
        now=now,
    )


async def _download_stage(
    record: QueueRecord,
    settings: Settings,
    store: WorkerStore,
    *,
    download_audio: DownloadAudioFn,
    now: float,
) -> Path | None:
    """Download the raw audio for one record.

    Returns the raw file path, or None when the worker should stop this pass
    (a terminal state was set or the record was rescheduled). The attempt is
    counted before the blocking download, so a process killed mid-download
    still records the attempt.
    """
    store.mark_attempt(record.video_id, now=now)
    opts = build_audio_ydl_opts(
        settings.audio_dir,
        cookies_file=settings.ytdlp_cookies_file,
        include_live=settings.include_live,
    )
    try:
        result = await asyncio.to_thread(
            download_audio,
            record.url,
            opts=opts,
            ydl_class=None,
            dest_dir=settings.audio_dir,
        )
    except Exception:
        logger.exception("audio download raised for %s", record.video_id)
        record_failure(
            settings, store, record, "download", "Audio download failed.", True, now
        )
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        store.reschedule(record.video_id, next_attempt_at=now + delay)
        return None

    if result.state is ProbeState.READY:
        if result.path is None:
            # A READY result without a path should not happen. Reschedule with
            # backoff rather than leaving the record immediately due again.
            logger.info("audio ready: video=%s path=None", record.video_id)
            record_failure(
                settings,
                store,
                record,
                "download",
                "Audio download returned no file path.",
                True,
                now,
            )
            delay = backoff_delay(
                record.attempts + 1,
                base=settings.poll_base_seconds,
                cap=settings.poll_cap_seconds,
                jitter=0.0,
            )
            store.reschedule(record.video_id, next_attempt_at=now + delay)
            return None
        path = Path(result.path)
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        logger.info(
            "audio ready: video=%s path=%s size_bytes=%d",
            record.video_id,
            path,
            size,
        )
        return path

    if result.state is ProbeState.RATE_LIMITED:
        # Count consecutive 429s on the row. Any other outcome resets this to 0,
        # so the give-up budget only trips on a real streak.
        new_streak = record.rate_limit_streak + 1
        record_failure(
            settings,
            store,
            record,
            "download",
            "Audio download was rate limited.",
            new_streak < DEFAULT_MAX_RATE_LIMIT_ATTEMPTS,
            now,
        )
        if new_streak >= DEFAULT_MAX_RATE_LIMIT_ATTEMPTS:
            store.mark_terminal(
                record.video_id,
                TerminalState.GIVE_UP_RATE_LIMITED_DEAD,
                detail=result.detail,
            )
        else:
            delay = backoff_delay(
                new_streak,
                base=300.0,
                cap=settings.poll_cap_seconds,
                jitter=0.0,
            )
            store.reschedule(
                record.video_id,
                next_attempt_at=now + delay,
                rate_limit_streak=new_streak,
            )
        return None

    if result.state is ProbeState.UNAVAILABLE:
        record_failure(
            settings,
            store,
            record,
            "download",
            "Video audio is unavailable.",
            False,
            now,
        )
        store.mark_terminal(
            record.video_id,
            TerminalState.GIVE_UP_UNAVAILABLE,
            detail=result.detail,
        )
        return None

    if result.state is ProbeState.SKIPPED_LIVE:
        store.mark_terminal(
            record.video_id, TerminalState.SKIPPED_LIVE, detail=result.detail
        )
        logger.info("live event skipped: video=%s", record.video_id)
        return None

    # NOT_READY: the audio is not available yet. Back off and reset the streak.
    delay = backoff_delay(
        record.attempts + 1,
        base=settings.poll_base_seconds,
        cap=settings.poll_cap_seconds,
        jitter=0.0,
    )
    store.reschedule(
        record.video_id,
        next_attempt_at=now + delay,
        rate_limit_streak=0,
    )
    return None


async def _compress_stage(
    raw: Path,
    record: QueueRecord,
    settings: Settings,
    store: WorkerStore,
    *,
    compress_audio: CompressAudioFn,
    now: float,
) -> Path | None:
    """Compress the raw download into the small Opus file the API wants.

    Returns the compressed path, or None when ffmpeg failed and the record was
    rescheduled. On success the raw file is deleted (best effort) so only the
    compressed artifact stays on disk.
    """
    # The raw download lands at audio_dir/{video_id}.{yt-dlp ext} (see
    # build_ydl_opts outtmpl). If that extension happens to equal
    # settings.audio_format - both default to "webm" - the compressed
    # destination would be the same path as the input and ffmpeg exits 234
    # with "Output ... same as Input". Append a ".compressed" segment so the
    # two paths are always distinct, regardless of the configured format.
    dst = settings.audio_dir / f"{record.video_id}.compressed.{settings.audio_format}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        await asyncio.to_thread(
            compress_audio,
            raw,
            dst,
            bitrate=settings.audio_bitrate,
            timeout_s=settings.ffmpeg_timeout_seconds,
        )
    except CompressError:
        logger.exception("compress failed for %s", record.video_id)
        record_failure(
            settings,
            store,
            record,
            "compression",
            "Audio compression failed.",
            True,
            now,
        )
        delay = backoff_delay(
            record.attempts + 1,
            base=300.0,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        store.reschedule(record.video_id, next_attempt_at=now + delay)
        return None
    # Best effort: a failed unlink must not fail the record; the compressed
    # file is the artifact that matters from here on.
    try:
        raw.unlink(missing_ok=True)
    except OSError:
        logger.warning("could not delete raw audio %s", raw)
    return dst


async def _transcribe_stage(
    compressed: Path,
    record: QueueRecord,
    settings: Settings,
    store: WorkerStore,
    *,
    transcribe: TranscribeFn,
    now: float,
) -> str | None:
    """Transcribe the compressed audio and persist the .txt transcript.

    Returns the transcript text, or None when the record was resolved or
    rescheduled. Permanent local errors and 4xx (except 429) mark GIVE_UP_AUDIO;
    a 429, connection error, or timeout reschedules with backoff. On success the .txt
    is written, the compressed audio is deleted, and the record is rescheduled
    with ``transcript_path`` set so a crash resumes at the LLM stage.
    """
    try:
        text = await transcribe(
            compressed,
            title=record.title,
            channel_name=record.channel_name,
        )
    except TranscribeError as exc:
        status = exc.status_code
        retrying = not (
            exc.permanent
            or (status is not None and 400 <= status < 500 and status != 429)
        )
        if exc.error_code in {"credit_balance_exhausted", "insufficient_quota"}:
            reason = "OpenAI credits or quota exhausted; check billing."
        else:
            reason = (
                f"Transcription failed (HTTP {status})."
                if isinstance(status, int)
                else "Transcription failed."
            )
            if exc.reason:
                reason += f" {exc.reason}"
        logger.warning(
            "transcription failed for %s: status=%s code=%s reason=%s",
            record.video_id,
            status,
            exc.error_code,
            exc.reason,
        )
        record_failure(settings, store, record, "transcription", reason, retrying, now)
        if not retrying:
            # Retrying cannot fix a permanent local or client error.
            store.mark_terminal(
                record.video_id, TerminalState.GIVE_UP_AUDIO, detail=reason
            )
            return None
        # 429 and 5xx are transient; fall through to the backoff reschedule.
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        store.reschedule(record.video_id, next_attempt_at=now + delay)
        return None
    except (
        openai.RateLimitError,
        openai.APIConnectionError,
        asyncio.TimeoutError,
    ) as exc:
        # The production transcribe wraps APIStatusError, but a fake seam or a
        # future direct call can still surface these; treat them as transient.
        logger.warning(
            "transcription retryable for %s: %s", record.video_id, type(exc).__name__
        )
        record_failure(
            settings,
            store,
            record,
            "transcription",
            "Transcription request failed.",
            True,
            now,
        )
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        store.reschedule(record.video_id, next_attempt_at=now + delay)
        return None
    except openai.APIError:
        record_failure(
            settings,
            store,
            record,
            "transcription",
            "Transcription API failed.",
            False,
            now,
        )
        store.mark_terminal(
            record.video_id,
            TerminalState.GIVE_UP_AUDIO,
            detail="Transcription API failed.",
        )
        return None
    except Exception as exc:
        logger.warning(
            "transcription raised for %s: %s", record.video_id, type(exc).__name__
        )
        record_failure(
            settings,
            store,
            record,
            "transcription",
            "Transcription failed unexpectedly.",
            True,
            now,
        )
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        store.reschedule(record.video_id, next_attempt_at=now + delay)
        return None

    txt_path = settings.transcript_dir / f"{record.video_id}.txt"
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(text, encoding="utf-8")
    # Best effort: the .txt is now the artifact the LLM stage reads.
    try:
        compressed.unlink(missing_ok=True)
    except OSError:
        logger.warning("could not delete compressed audio %s", compressed)
    store.reschedule(
        record.video_id,
        next_attempt_at=now + DEFAULT_RECORD_PACING,
        transcript_path=str(txt_path),
    )
    return text


def _llm_error_line(exc: BaseException) -> str:
    """Build the one-line error notice for an LLM failure.

    Only the first line of ``str(exc)`` is kept, stripped and capped at 300
    characters, because ValidationError and ModelHTTPError messages span several
    lines. An empty message, such as ``TimeoutError()``, shows only the type name.
    """
    name = type(exc).__name__
    # 🧭 Strip first, so the first line never starts or ends with blanks.
    text = str(exc).strip()
    if not text:
        return f"⚠️ Summary failed: {name}"
    return f"⚠️ Summary failed: {name}: {text.splitlines()[0].strip()[:300]}"


async def _llm_and_send_stage(
    text: str,
    record: QueueRecord,
    settings: Settings,
    store: WorkerStore,
    client: httpx2.AsyncClient,
    *,
    analyze: AnalyzeFn,
    send: SendFn,
    send_embeds: SendEmbedsFn,
    now: float,
) -> None:
    """Run the LLM takeaway path over plain text and deliver the result.

    The audio backend has no timed cues, so the LLM gets the raw transcript and
    ``snap_timestamps`` is not called: bullets may or may not carry timestamps.

    A transient LLM failure reschedules without posting or alerting until
    ``DEFAULT_MAX_LLM_ATTEMPTS`` calls have run. A permanent failure, or a
    transient one on the final call, posts an error notice that never includes
    transcript text, then marks the record DONE with ``llm_error``. A record that
    already used every attempt skips the LLM and gets the same notice. An empty
    transcript or a missing key sends the plain digest. A send failure
    reschedules without bumping attempts.
    """

    async def _send_plain(detail: str | None) -> None:
        """Send the plain text digest and mark the record DONE."""
        lines = first_lines(text, settings.transcript_lines)
        message = format_message(record.title, record.channel_name, record.url, lines)
        logger.info(
            "calling discord: video=%s kind=plain digest_lines=%d",
            record.video_id,
            len(lines),
        )
        _t0 = time.monotonic()
        await send(client, settings.discord_webhook_url, message)
        logger.info(
            "called discord: video=%s kind=plain duration_s=%.2f",
            record.video_id,
            time.monotonic() - _t0,
        )
        store.mark_terminal(record.video_id, TerminalState.DONE, detail=detail)

    async def _send_llm_error(line: str) -> None:
        """Post a one-line error notice, record the failure, then mark DONE.

        ``line`` comes from ``_llm_error_line`` or the attempts-used-up message,
        so the notice never carries transcript text.
        """
        message = format_message(record.title, record.channel_name, record.url, [line])
        await send(client, settings.discord_webhook_url, message)
        record_failure(
            settings,
            store,
            record,
            "analysis",
            "Analysis failed; posted an error notice.",
            False,
            now,
        )
        store.mark_terminal(record.video_id, TerminalState.DONE, detail="llm_error")

    try:
        if not text.strip():
            # An empty transcript still notifies; it is not a failure, so it
            # carries its own detail marker rather than the fallback one.
            logger.info(
                "empty transcript for %s, sending plain digest", record.video_id
            )
            await _send_plain(detail="empty_transcript")
            return
        if settings.openai_api_key:
            # 🧭 Checked before the call, so a crash or failed send after the last
            # call cannot start a fourth one.
            if record.llm_attempts >= DEFAULT_MAX_LLM_ATTEMPTS:
                logger.warning(
                    "LLM attempts used up for %s; posting an error notice",
                    record.video_id,
                )
                await _send_llm_error(
                    f"⚠️ Summary failed after {DEFAULT_MAX_LLM_ATTEMPTS} attempts"
                )
                return
            logger.info(
                "handing off to LLM: video=%s model=%s max_output_tokens=%d "
                "transcript_chars=%d",
                record.video_id,
                settings.openai_model,
                settings.llm_max_output_tokens,
                len(text),
            )
            # 🧭 Persist the call count before the call, so a crash mid-call still counts.
            store.mark_llm_attempt(record.video_id)
            attempt = record.llm_attempts + 1
            _llm_t0 = time.monotonic()
            try:
                takeaways = await analyze(text, record.video_id, record.title)
            except (
                TimeoutError,
                # 🧭 ModelTimeoutError is a ModelConnectionError, so one entry covers both.
                pydantic_ai.exceptions.ModelConnectionError,
                pydantic_ai.exceptions.ModelRateLimitError,
                pydantic_ai.exceptions.ModelRequestTimeout,
                pydantic_ai.exceptions.ModelServerError,
                pydantic_ai.exceptions.ModelUnavailableError,
            ) as exc:
                if attempt < DEFAULT_MAX_LLM_ATTEMPTS:
                    logger.warning(
                        "LLM call failed for %s with %s; attempt %d of %d, retrying",
                        record.video_id,
                        type(exc).__name__,
                        attempt,
                        DEFAULT_MAX_LLM_ATTEMPTS,
                    )
                    # 🧭 No failure alert here. failure_alerts keeps one row per video
                    # and stage, so a retry alert would block the final one.
                    # No jitter: the retry count is small and the delay stays predictable.
                    delay = backoff_delay(
                        attempt,
                        base=settings.poll_base_seconds,
                        cap=settings.poll_cap_seconds,
                        jitter=0.0,
                    )
                    store.reschedule(record.video_id, next_attempt_at=now + delay)
                    return
                logger.warning(
                    "LLM call failed for %s with %s on the last attempt; posting notice",
                    record.video_id,
                    type(exc).__name__,
                )
                await _send_llm_error(_llm_error_line(exc))
                return
            except Exception as exc:
                # 🧭 Any other failure is final, so the user hears about it at once.
                logger.warning(
                    "LLM analysis failed for %s with %s; posting an error notice",
                    record.video_id,
                    type(exc).__name__,
                )
                await _send_llm_error(_llm_error_line(exc))
                return
            _bullets = sum(len(t.bullets) for t in takeaways.items)
            logger.info(
                "LLM returned: video=%s takeaways=%d bullets=%d duration_s=%.2f",
                record.video_id,
                len(takeaways.items),
                _bullets,
                time.monotonic() - _llm_t0,
            )
            # No cues to snap to: the LLM may return bullets with or without
            # timestamps, and both render correctly downstream.
            embeds = build_takeaway_embeds(
                takeaways,
                video_id=record.video_id,
                video_url=record.url,
                video_title=record.title,
                channel_name=record.channel_name,
            )
            logger.info(
                "calling discord: video=%s kind=embeds embed_count=%d",
                record.video_id,
                len(embeds),
            )
            _discord_t0 = time.monotonic()
            await send_embeds(client, settings.discord_webhook_url, embeds)
            logger.info(
                "called discord: video=%s kind=embeds duration_s=%.2f",
                record.video_id,
                time.monotonic() - _discord_t0,
            )
            store.mark_terminal(
                record.video_id,
                TerminalState.DONE,
                detail="llm_embeds",
            )
            return
        await _send_plain(detail=None)
    except Exception as exc:
        logger.warning("send raised for %s: %s", record.video_id, type(exc).__name__)
        record_failure(
            settings,
            store,
            record,
            "delivery",
            "Final summary processing failed.",
            True,
            now,
        )
        delay = backoff_delay(
            record.attempts + 1,
            base=300.0,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        # A send failure is not a download, so it must not bump attempts. The
        # cached transcript_path means the retry will not re-download audio.
        store.reschedule(record.video_id, next_attempt_at=now + delay)
        return
