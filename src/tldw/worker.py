"""Background worker that drains the transcript queue.

This module is the heartbeat of the transcript pipeline. It runs forever,
pulling one record at a time out of the SQLite queue, downloading the video's
audio track with yt-dlp, compressing it with ffmpeg, transcribing it with
OpenAI, and posting the takeaways to Discord.

The design is deliberately serial. One worker, one record, one YouTube request
at a time is the main defense against rate limiting: a burst of notifications
for a freshly published batch of videos cannot thunder the extractor. A small
pacing sleep between records adds a second layer for a full backlog. An idle
worker rechecks SQLite when signaled, when a deadline arrives, or periodically
if no notification arrives.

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
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

import httpx2
from pydantic import BaseModel

# Load the OpenAI client stack only when needed for transcription.
lazy import openai

from tldw.async_queue import AsyncQueueStore
from tldw.audio import (
    CompressError,
    DownloadResult,
    ProbeState,
)
from tldw.audio import compress_audio as audio_compress
from tldw.downloader import download_audio as audio_download
from tldw.alerts import record_failure
from tldw.backoff import backoff_delay
from tldw.circuit import access_failure, blocked
from tldw.config import Settings
from tldw.discord import build_takeaway_embeds, format_message
from tldw.discord import send as discord_send
from tldw.discord import send_embeds as discord_send_embeds
from tldw.outputs import Layout
from tldw.prompts import ChannelBriefing, default_layout, trading_prompt
from tldw.opencode import InvalidOpenCodeReply, OpenCodeAnalyzer, OpenCodeUnavailableError
from tldw.queue import QueueRecord, QueueStore, TerminalState
from tldw.transcribe import TranscribeError, build_prompt, transcribe
from tldw.topics import TopicRegistry

__all__ = ["transcript_loop"]

# Logger for the serial queue drain and per-video pipeline stages.
logger = logging.getLogger(__name__)

# Maximum idle wait between SQLite checks, even without a callback signal.
DEFAULT_EMPTY_QUEUE_SLEEP: float = 60.0
# Per-record pacing. The serial design is the main rate-limit defense; this is
# the secondary pacing for a full backlog.
DEFAULT_RECORD_PACING: float = 5.0
# 🧭 Total takeaway LLM calls per record, counting the first try. Transient
# failures reschedule until this many calls have run; the last failure then
# posts an error notice instead of retrying again.
DEFAULT_MAX_LLM_ATTEMPTS: int = 3

# Type aliases for the injectable seams. The download and compress signatures
# are left open (``...``) because the real implementations use keyword-only
# arguments; tests inject callables with the same shape.
SleepFn = Callable[[float], Awaitable[None]]
"""Asynchronous idle or pacing wait, in seconds."""
SendFn = Callable[..., Awaitable[None]]
"""Asynchronous plain-message delivery seam."""
SendEmbedsFn = Callable[..., Awaitable[None]]
"""Asynchronous Discord embed delivery seam."""
AnalyzeFn = Callable[[str, str, str], Awaitable[BaseModel]]
"""Signature: (rendered_transcript, video_id, title) -> BaseModel."""
DownloadAudioFn = Callable[..., Awaitable[DownloadResult]]
"""Signature mirrors the real download; the real call is kwarg-only, tests inject the same shape."""
CompressAudioFn = Callable[..., Path]
"""Signature mirrors the real compress; the real call is kwarg-only, tests inject the same shape."""
TranscribeFn = Callable[..., Awaitable[str]]
"""Signature: (audio_path, **context) -> transcript text. The keyword
context lets the caller pass ``title`` and ``channel_name`` so the
transcription prompt can be built from the entry metadata. Tests inject
fakes via the same shape."""


def _default_analyze_factory(
    settings: Settings, *, system_prompt: str, layout: Layout | None = None
) -> AnalyzeFn:
    """Build the production analyzer from settings. Returns a closure."""
    analyzer = OpenCodeAnalyzer(settings, system_prompt=system_prompt, layout=layout)

    async def _analyze(rendered: str, video_id: str, title: str) -> BaseModel:
        """Adapt the analyzer to the worker's callable signature."""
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
        """Transcribe with the configured provider and per-video prompt."""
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
    store: AsyncQueueStore,
    client: httpx2.AsyncClient,
    *,
    sleep: SleepFn = asyncio.sleep,
    send: SendFn = discord_send,
    send_embeds: SendEmbedsFn = discord_send_embeds,
    analyze: AnalyzeFn | None = None,
    download_audio: DownloadAudioFn | None = None,
    compress_audio: CompressAudioFn | None = None,
    transcribe: TranscribeFn | None = None,
    registry: TopicRegistry | None = None,
    channel_prompts: Mapping[str, ChannelBriefing] | None = None,
    wakeup: asyncio.Event | None = None,
) -> None:
    """Drain the queue forever, one record at a time, until cancelled.

    Mirrors the lifecycle of ``_renewal_loop`` in app.py: it returns immediately
    when the pipeline is not configured, then runs forever in a ``while True``,
    catching and logging per-record exceptions so a single bad record never
    kills the loop.

    The default ``send`` and ``send_embeds`` are the real modules; tests inject
    fakes through the keyword arguments. The default ``sleep`` is
    ``asyncio.sleep``. Production analysis selects briefing instructions for
    each queued video. The other seams are resolved from settings at startup.
    When supplied, ``wakeup`` lets an idle worker recheck SQLite early.
    """
    if not (
        any(t.webhook_url for t in registry.topics.values())
        if registry is not None
        else settings.discord_webhook_url
    ):
        logger.info("transcript worker skipping: TLDW_DISCORD_WEBHOOK_URL is not set")
        return
    if not settings.openai_api_key:
        logger.error("audio backend requires TLDW_OPENAI_API_KEY; worker not starting")
        return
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
        sleep=sleep,
        download_audio=download_audio,
        compress_audio=compress_audio,
        transcribe=transcribe,
        analyze=analyze,
        send=send,
        send_embeds=send_embeds,
        registry=registry,
        channel_prompts=channel_prompts,
        wakeup=wakeup,
    )


def _select_pending(
    store: QueueStore, topic_ids: tuple[str, ...]
) -> tuple[float, float | None, QueueRecord | None]:
    """Read the circuit and choose eligible work in one serialized operation."""
    now = time.time()
    cooldown_until = store.read_circuit().blocked_until
    cooling_down = now < cooldown_until
    record = store.next_pending(topic_ids=topic_ids, cached_only=cooling_down)
    return now, cooldown_until if cooling_down else None, record


async def _run_loop(
    store: AsyncQueueStore,
    client: httpx2.AsyncClient,
    settings: Settings,
    *,
    sleep: SleepFn,
    download_audio: DownloadAudioFn,
    compress_audio: CompressAudioFn,
    transcribe: TranscribeFn,
    analyze: AnalyzeFn | None,
    send: SendFn,
    send_embeds: SendEmbedsFn,
    registry: TopicRegistry | None = None,
    channel_prompts: Mapping[str, ChannelBriefing] | None = None,
    wakeup: asyncio.Event | None = None,
) -> None:
    """Run the serial drain loop.

    Process one due record per iteration, log per-record failures, and always
    pace between records. Alert delivery runs separately. If no record is due,
    wait for a signal, the next record or cooldown deadline, or the fallback
    poll, whichever comes first.
    """
    drainable = (
        tuple(key for key, topic in registry.topics.items() if topic.webhook_url)
        if registry is not None
        else ("default",)
    )

    while True:
        if wakeup is not None:
            # Clear before submitting the lookup so signals arriving from
            # that point through the idle wait are not lost.
            wakeup.clear()
        try:
            now, next_check_at, record = await store.run(_select_pending, drainable)
        except Exception:
            logger.exception("queue lookup raised")
            await sleep(DEFAULT_EMPTY_QUEUE_SLEEP)
            continue

        if record is not None and record.next_attempt_at > now:
            if next_check_at is None or record.next_attempt_at < next_check_at:
                next_check_at = record.next_attempt_at
            record = None

        if record is not None:
            try:
                topic = registry.topics[record.topic_id] if registry is not None else None
                record_settings = settings
                if topic is not None:
                    record_settings = settings.model_copy(
                        update={"discord_webhook_url": topic.webhook_url}
                    )
                channel_briefing = (
                    channel_prompts.get(record.channel_id)
                    if channel_prompts
                    else None
                )
                layout = (
                    channel_briefing.layout
                    if channel_briefing is not None
                    else default_layout()
                )
                record_analyze = analyze
                if record_analyze is None and settings.opencode_url:
                    prompt = topic.system_prompt if topic is not None else trading_prompt()
                    channel_prompt = (
                        channel_briefing.prompt
                        if channel_briefing is not None
                        else None
                    )
                    if channel_prompt is not None:
                        prompt = (
                            f"{prompt}\n\n"
                            "Channel-specific priorities. Apply these only where they "
                            "fit the briefing instructions and output schema:\n"
                            f"{channel_prompt}"
                        )
                        logger.info(
                            "Selected channel prompt: video=%s channel=%s",
                            record.video_id,
                            record.channel_id,
                        )
                    record_analyze = _default_analyze_factory(
                        settings, system_prompt=prompt, layout=layout
                    )
                await _process_record_audio(
                    record,
                    record_settings,
                    store,
                    client,
                    download_audio=download_audio,
                    compress_audio=compress_audio,
                    transcribe=transcribe,
                    analyze=record_analyze,
                    send=send,
                    send_embeds=send_embeds,
                    layout=layout,
                )
            except Exception as exc:
                logger.warning(
                    "processing raised: video=%s topic=%s error=%s",
                    record.video_id,
                    record.topic_id,
                    type(exc).__name__,
                )
        if record is not None:
            await sleep(DEFAULT_RECORD_PACING)
            continue

        delay = DEFAULT_EMPTY_QUEUE_SLEEP
        if next_check_at is not None:
            delay = min(delay, max(0.0, next_check_at - time.time()))
        if wakeup is None:
            await sleep(delay)
        else:
            try:
                async with asyncio.timeout(delay):
                    await wakeup.wait()
            except TimeoutError:
                pass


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


def _record_terminal_failure(
    store: QueueStore,
    settings: Settings,
    record: QueueRecord,
    stage: str,
    reason: str,
    state: TerminalState,
    *,
    detail: str | None,
    now: float,
) -> None:
    """Record the alert and outcome without an alert lookup between them.

    Alert persistence remains best effort: an outbox failure must not stop
    the video from reaching its terminal state.
    """
    record_failure(store, settings, record, stage, reason, False, now)
    store.mark_terminal(record.video_id, state, detail=detail)


async def _process_record_audio(
    record: QueueRecord,
    settings: Settings,
    store: AsyncQueueStore,
    client: httpx2.AsyncClient,
    *,
    download_audio: DownloadAudioFn,
    compress_audio: CompressAudioFn,
    transcribe: TranscribeFn,
    analyze: AnalyzeFn | None,
    send: SendFn,
    send_embeds: SendEmbedsFn,
    layout: Layout | None = None,
    now: float | None = None,
) -> None:
    """Process one record through the audio pipeline.

    Stage sequence:
      1. Enforce the retry window (48 hours by default).
      2. If transcript_path is set, read it and skip to LLM/send.
      3. If audio_path is set, skip download+compress and go to transcribe.
      4. Otherwise: mark_attempt(now), then await the supervised download.
         - Shared access failures pause downloads; isolated 403s retry locally.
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
        await store.run(
            _record_terminal_failure,
            settings,
            record,
            "processing",
            "Video processing exceeded the retry window.",
            TerminalState.GIVE_UP_NEVER,
            detail=f"no transcript after {settings.giveup_seconds}s",
            now=now,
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
            delay = backoff_delay(
                record.attempts + 1,
                base=settings.poll_base_seconds,
                cap=settings.poll_cap_seconds,
                jitter=0.0,
            )
            await store.run(
                QueueStore.reschedule, record.video_id, next_attempt_at=now + delay
            )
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
                    await store.run(QueueStore.clear_audio_path, record.video_id)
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
            await store.run(
                QueueStore.reschedule, record.video_id, audio_path=str(compressed)
            )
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
        layout=layout,
        now=now,
    )


def _mark_download_attempt(store: QueueStore, video_id: str, now: float) -> bool:
    """Check the circuit and count a permitted attempt without interleaving."""
    if blocked(store, now):
        return False
    store.mark_attempt(video_id, now=now)
    return True


async def _download_stage(
    record: QueueRecord,
    settings: Settings,
    store: AsyncQueueStore,
    *,
    download_audio: DownloadAudioFn,
    now: float,
) -> Path | None:
    """Download the raw audio for one record.

    Returns the raw file path, or None when the worker should stop this pass
    (a terminal state was set or the record was rescheduled). The attempt is
    counted before the blocking download, so a process killed mid-download
    still records the attempt. Access challenges reset the HTTP 429 streak.
    """
    # A stale audio pointer may have admitted this record as cached work.
    if not await store.run(_mark_download_attempt, record.video_id, now):
        return None
    try:
        result = await download_audio(
            record.url,
            dest_dir=settings.audio_dir,
            cookies_file=settings.ytdlp_cookies_file,
            include_live=settings.include_live,
            timeout_s=settings.download_timeout_seconds,
        )
    except Exception:
        now = time.time()
        logger.exception("audio download raised for %s", record.video_id)
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        await store.run(QueueStore.reschedule, record.video_id, next_attempt_at=now + delay)
        return None

    if result.state is ProbeState.READY:
        if result.path is None:
            # A READY result without a path should not happen. Reschedule with
            # backoff rather than leaving the record immediately due again.
            logger.info("audio ready: video=%s path=None", record.video_id)
            delay = backoff_delay(
                record.attempts + 1,
                base=settings.poll_base_seconds,
                cap=settings.poll_cap_seconds,
                jitter=0.0,
            )
            await store.run(
                QueueStore.reschedule, record.video_id, next_attempt_at=now + delay
            )
            return None
        await store.run(QueueStore.reset_circuit, now=time.time())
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

    if result.state in (
        ProbeState.RATE_LIMITED, ProbeState.AUTH_REQUIRED, ProbeState.FORBIDDEN
    ):
        failed_at = time.time()
        deadline = await store.run(
            access_failure, result.state, record.video_id,
            topic_id=record.topic_id if settings.discord_alert_user_id else None,
            now=failed_at, settings=settings,
        )
        if deadline is None:
            deadline = failed_at + settings.youtube_forbidden_cooldown_seconds
        await store.run(
            QueueStore.reschedule,
            record.video_id,
            next_attempt_at=deadline,
            rate_limit_streak=0,
        )
        return None

    if result.state is ProbeState.UNAVAILABLE:
        await store.run(
            _record_terminal_failure,
            settings,
            record,
            "download",
            "Video audio is unavailable.",
            TerminalState.GIVE_UP_UNAVAILABLE,
            detail=result.detail,
            now=now,
        )
        return None

    if result.state is ProbeState.SKIPPED_LIVE:
        await store.run(
            QueueStore.mark_terminal,
            record.video_id, TerminalState.SKIPPED_LIVE, detail=result.detail,
        )
        logger.info("live event skipped: video=%s", record.video_id)
        return None

    # A local deadline is not evidence of a shared YouTube outage.
    if result.state is ProbeState.TIMEOUT:
        now = time.time()
        logger.warning("Audio download timed out: video=%s", record.video_id)
    delay = backoff_delay(
        record.attempts + 1,
        base=settings.poll_base_seconds,
        cap=settings.poll_cap_seconds,
        jitter=0.0,
    )
    await store.run(
        QueueStore.reschedule,
        record.video_id,
        next_attempt_at=now + delay,
        rate_limit_streak=0,
        detail="download_timeout" if result.state is ProbeState.TIMEOUT else None,
    )
    return None


async def _compress_stage(
    raw: Path,
    record: QueueRecord,
    settings: Settings,
    store: AsyncQueueStore,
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
        delay = backoff_delay(
            record.attempts + 1,
            base=300.0,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        await store.run(QueueStore.reschedule, record.video_id, next_attempt_at=now + delay)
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
    store: AsyncQueueStore,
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
        if not retrying:
            # Retrying cannot fix a permanent local or client error.
            await store.run(
                _record_terminal_failure,
                settings,
                record,
                "transcription",
                reason,
                TerminalState.GIVE_UP_AUDIO,
                detail=reason,
                now=now,
            )
            return None
        # 429 and 5xx are transient; fall through to the backoff reschedule.
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        await store.run(QueueStore.reschedule, record.video_id, next_attempt_at=now + delay)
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
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        await store.run(QueueStore.reschedule, record.video_id, next_attempt_at=now + delay)
        return None
    except openai.APIError:
        await store.run(
            _record_terminal_failure,
            settings,
            record,
            "transcription",
            "Transcription API failed.",
            TerminalState.GIVE_UP_AUDIO,
            detail="Transcription API failed.",
            now=now,
        )
        return None
    except Exception as exc:
        logger.warning(
            "transcription raised for %s: %s", record.video_id, type(exc).__name__
        )
        delay = backoff_delay(
            record.attempts + 1,
            base=settings.poll_base_seconds,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        await store.run(QueueStore.reschedule, record.video_id, next_attempt_at=now + delay)
        return None

    txt_path = settings.transcript_dir / f"{record.video_id}.txt"
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(text, encoding="utf-8")
    # Best effort: the .txt is now the artifact the LLM stage reads.
    try:
        compressed.unlink(missing_ok=True)
    except OSError:
        logger.warning("could not delete compressed audio %s", compressed)
    await store.run(
        QueueStore.reschedule,
        record.video_id,
        next_attempt_at=now + DEFAULT_RECORD_PACING,
        transcript_path=str(txt_path),
    )
    return text


def _llm_error_line(exc: BaseException) -> str:
    """Build the one-line error notice for an LLM failure.

    Only the first line of ``str(exc)`` is kept, stripped and capped at 300
    characters. An empty message, such as ``TimeoutError()``, shows only the
    type name.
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
    store: AsyncQueueStore,
    client: httpx2.AsyncClient,
    *,
    analyze: AnalyzeFn | None,
    send: SendFn,
    send_embeds: SendEmbedsFn,
    now: float,
    layout: Layout | None = None,
) -> None:
    """Run the LLM takeaway path over plain text and deliver the result.

    A transient LLM failure reschedules without posting or alerting until
    ``DEFAULT_MAX_LLM_ATTEMPTS`` calls have run. A permanent failure, or a
    transient one on the final call, queues an alert or posts a plain notice,
    then marks the record DONE with ``llm_error``. A record that
    already used every attempt skips the LLM and gets the same notice. An empty
    transcript or a missing analyzer sends the plain digest. A send failure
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
        await store.run(
            QueueStore.mark_terminal, record.video_id, TerminalState.DONE, detail=detail
        )

    async def _send_llm_error(line: str) -> None:
        """Finalize the video with one queued alert or a plain notice."""
        alert = None
        if settings.discord_alert_user_id:
            alert = ("analysis", "Summary generation failed.")
        else:
            message = format_message(record.title, record.channel_name, record.url, [line])
            await send(client, settings.discord_webhook_url, message)
        await store.run(
            QueueStore.mark_terminal,
            record.video_id, TerminalState.DONE, detail="llm_error", failure_alert=alert,
        )

    try:
        if not text.strip():
            # An empty transcript still notifies; it is not a failure, so it
            # carries its own detail marker rather than the fallback one.
            logger.info(
                "empty transcript for %s, sending plain digest", record.video_id
            )
            await _send_plain(detail="empty_transcript")
            return
        if analyze is not None:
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
                "handing off to LLM: video=%s transcript_chars=%d",
                record.video_id,
                len(text),
            )
            # 🧭 Persist the call count before the call, so a crash mid-call still counts.
            await store.run(QueueStore.mark_llm_attempt, record.video_id)
            attempt = record.llm_attempts + 1
            _llm_t0 = time.monotonic()
            try:
                response = await analyze(text, record.video_id, record.title)
            except (TimeoutError, OpenCodeUnavailableError, InvalidOpenCodeReply) as exc:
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
                    await store.run(
                        QueueStore.reschedule, record.video_id, next_attempt_at=now + delay
                    )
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
            logger.info(
                "LLM returned: video=%s duration_s=%.2f",
                record.video_id,
                time.monotonic() - _llm_t0,
            )
            embeds = build_takeaway_embeds(
                response,
                video_id=record.video_id,
                video_url=record.url,
                video_title=record.title,
                channel_name=record.channel_name,
                layout=layout,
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
            await store.run(
                QueueStore.mark_terminal,
                record.video_id,
                TerminalState.DONE,
                detail="llm_embeds",
            )
            return
        await _send_plain(detail=None)
    except Exception as exc:
        logger.warning("send raised for %s: %s", record.video_id, type(exc).__name__)
        delay = backoff_delay(
            record.attempts + 1,
            base=300.0,
            cap=settings.poll_cap_seconds,
            jitter=0.0,
        )
        # A send failure is not a download, so it must not bump attempts. The
        # cached transcript_path means the retry will not re-download audio.
        await store.run(QueueStore.reschedule, record.video_id, next_attempt_at=now + delay)
        return
