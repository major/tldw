"""FastAPI application factory for the tldw PubSubHubbub subscriber.

The application has a single callback path that the hub uses in two ways. It
calls the path with GET to run the verification challenge, and it POSTs
new-video notifications to the same path. This module owns the factory, the GET
verification handler, and the POST notify handler. The POST handler optionally
checks the HMAC signature, parses the Atom feed, and prints one line per video.
When a new video is committed to the queue, the handler signals the worker.

The lifespan awaits a bounded batch of hub subscriptions at startup using a
shared HTTP client. A background renewal loop then re-subscribes the same
channels in bounded batches before the hub lease expires. Operational alerts
are delivered by a separate background task, independently of video processing.
All queue operations run on one dedicated SQLite thread.

Settings are attached to ``app.state.settings`` so handlers can read them from
the request without importing global state. The shared HTTP client is attached
to ``app.state.http_client`` so tests and later commits can reach it.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from xml.etree import ElementTree as ET

import httpx2
from fastapi import FastAPI, Request
from starlette.responses import JSONResponse, PlainTextResponse

from tldw import _version
from tldw import alerts as tldw_alerts
from tldw import config as tldw_config
from tldw import hub as tldw_hub
from tldw import worker as tldw_worker
from tldw.async_queue import AsyncQueueStore
from tldw.config import Settings
from tldw.feed import VideoEntry, is_short_url, parse_atom
from tldw.prompts import load_channel_prompts
from tldw.queue import QueueStore
from tldw.renderer import format_video_line
from tldw.topics import TopicRegistry, load_topics

__all__ = ["create_app", "renewal_delay"]

logger = logging.getLogger(__name__)

# Renew at 80% of the lease so we re-subscribe before expiry.
RENEWAL_FRACTION: float = 0.8

# Limit simultaneous subscription requests to the hub in startup and renewal.
_HUB_SUBSCRIBE_CONCURRENCY = 4

# Query parameter names used by the PubSubHubbub verification handshake. The
# names contain dots, so they are read from the query string map rather than as
# function parameters, which must be valid Python identifiers.
_MODE_PARAM = "hub.mode"
_CHALLENGE_PARAM = "hub.challenge"

# The hub verifies a subscription by asking the callback to echo a challenge.
# Only these two modes count as verification; anything else is not a handshake.
_VERIFY_MODES = frozenset({"subscribe", "unsubscribe"})

# The hub signs deliveries with HMAC-SHA1 and sends the digest in this header,
# prefixed with the algorithm name. Any other prefix is not a signature we can
# verify, so it is treated as if the header were absent.
_SIGNATURE_HEADER = "X-Hub-Signature"
_SIGNATURE_PREFIX = "sha1="


async def _subscribe_batch(
    client: httpx2.AsyncClient,
    channel_ids: Sequence[str],
    callback_url: str,
    *,
    secret: str | None,
    renewal: bool = False,
) -> None:
    """Wait for a bounded batch of hub POSTs, logging failures per channel."""
    action = "renewal subscribe" if renewal else "subscribe"
    remaining = iter(channel_ids)

    async def subscribe_remaining() -> None:
        """Take the next channel from the shared iterator as each request finishes."""
        for channel_id in remaining:
            try:
                await tldw_hub.subscribe(client, channel_id, callback_url, secret=secret)
            except httpx2.HTTPStatusError as exc:
                logger.warning(
                    "%s failed for channel %s with status %s",
                    action,
                    channel_id,
                    exc.response.status_code,
                )
            except Exception:
                logger.exception("%s raised for channel %s", action, channel_id)

    async with asyncio.TaskGroup() as tasks:
        for _ in range(min(_HUB_SUBSCRIBE_CONCURRENCY, len(channel_ids))):
            tasks.create_task(subscribe_remaining())


async def _subscribe_resolved_channels(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    """Wait for initial subscriptions, or log why there are none to attempt."""
    settings: Settings = app.state.settings
    if not settings.callback_url:
        logger.info("skipping subscribe: TLDW_CALLBACK_URL is not set")
        return
    topics: TopicRegistry | None = getattr(app.state, "topics", None)
    channel_ids = (
        topics.channel_ids
        if topics is not None
        else tldw_config.resolve_channel_ids(settings)
    )
    if not channel_ids:
        logger.info("skipping subscribe: no channel ids resolved")
        return
    await _subscribe_batch(
        client, channel_ids, settings.callback_url, secret=settings.hub_secret
    )


def renewal_delay(lease_seconds: int, fraction: float = RENEWAL_FRACTION) -> float:
    """Return the renewal sleep duration in seconds.

    The renewal loop sleeps for ``lease_seconds * fraction`` between
    re-subscribes. Using a fraction under 1.0 ensures we re-subscribe before
    the hub expires the lease.
    """
    return lease_seconds * fraction


async def _renewal_loop(
    app: FastAPI,
    client: httpx2.AsyncClient,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Re-subscribe the resolved channels forever, sleeping between cycles.

    Returns early when the callback URL is missing or no channels resolve. On
    each cycle it sleeps for ``renewal_delay(DEFAULT_LEASE_SECONDS)`` seconds,
    then waits for the bounded subscription batch to finish before starting
    the next cycle.
    """
    settings: Settings = app.state.settings
    if not settings.callback_url:
        return
    topics: TopicRegistry | None = getattr(app.state, "topics", None)
    channel_ids = (
        topics.channel_ids
        if topics is not None
        else tldw_config.resolve_channel_ids(settings)
    )
    if not channel_ids:
        return
    delay = renewal_delay(tldw_hub.DEFAULT_LEASE_SECONDS)
    while True:
        await sleep(delay)
        await _subscribe_batch(
            client,
            channel_ids,
            settings.callback_url,
            secret=settings.hub_secret,
            renewal=True,
        )


async def _filter_known_channels(
    entries: list[VideoEntry], settings: Settings
) -> list[VideoEntry]:
    """Return only the entries whose channel is still in the configured list.

    The hub keeps delivering a channel until its lease expires, which can be up
    to five days after the channel is removed from the list. Dropping those
    entries stops removed channels from being processed.

    Resolve the list on every delivery so file edits take effect without a
    restart. Run resolution in a thread so YAML reads and parsing do not block
    other requests. If the list is empty or resolution fails, pass entries
    through unfiltered so the hub still gets a 200.
    """
    try:
        known = set(await asyncio.to_thread(tldw_config.resolve_channel_ids, settings))
    except Exception:
        # Broad on purpose: invalid IDs, YAML, or schema raise ValueError, and
        # file access can raise OSError. Errors must not cause a 500 and hub retry.
        logger.exception("could not resolve channel ids; skipping channel filter")
        return entries
    if not known:
        return entries
    kept = [entry for entry in entries if entry.channel_id in known]
    dropped = [entry for entry in entries if entry.channel_id not in known]
    if dropped:
        logger.info(
            "filtered unknown channels from delivery: dropped=%d kept=%d "
            "total=%d channel_ids=%s",
            len(dropped),
            len(kept),
            len(entries),
            ",".join(sorted({entry.channel_id for entry in dropped})),
        )
    return kept


def create_app(
    settings: Settings,
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the FastAPI application for the subscriber.

    The settings are stored on ``app.state.settings`` so handlers can read them
    from the request. The lifespan opens a shared HTTP client, subscribes every
    resolved channel, and runs renewal, transcript processing, and configured
    alert delivery. It cancels the tasks before closing resources. Passing a
    transport lets tests run real HTTP callers against a recorded in-memory wire.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        """Open shared resources and supervise the renewal, video, and alert tasks."""
        settings: Settings = app.state.settings
        transcript_wakeup = asyncio.Event()
        app.state.transcript_wakeup = transcript_wakeup
        channel_prompts = load_channel_prompts(settings.prompts_file)
        if settings.topics_file is not None:
            if any(
                part.strip()
                for part in (settings.channel_ids_env_override or "").split(",")
            ):
                raise ValueError(
                    "topics file cannot be combined with channel IDs override"
                )
            app.state.topics = load_topics(settings.topics_file)
        else:
            app.state.topics = None
        async with (
            httpx2.AsyncClient(transport=transport) as client,
            AsyncExitStack() as resources,
        ):
            app.state.http_client = client
            settings.transcript_dir.mkdir(parents=True, exist_ok=True)
            try:
                store = await AsyncQueueStore.open(settings.queue_file)
            except Exception:
                # A malformed or unreadable queue file must not stop the app
                # from starting; notifications then degrade to print-only.
                logger.exception(
                    "failed to open queue store at %s; continuing without it",
                    settings.queue_file,
                )
                store = None
            else:
                resources.push_async_callback(store.close)
            app.state.queue = store
            topics: TopicRegistry | None = app.state.topics
            drainable = (
                {key for key, topic in topics.topics.items() if topic.webhook_url}
                if topics is not None
                else ({"default"} if settings.discord_webhook_url else set())
            )
            if store is not None:
                routing_counts = await store.run(QueueStore.routing_counts)
                for topic_id, counts in routing_counts.items():
                    if topic_id not in drainable:
                        logger.warning(
                            "unroutable backlog topic=%s pending=%d alerts=%d",
                            topic_id,
                            *counts,
                        )
            await _subscribe_resolved_channels(app, client)
            app.state.renewal_task = asyncio.create_task(_renewal_loop(app, client))
            app.state.alert_task = None
            if store is None or not drainable:
                # Without a queue and a usable destination, neither worker can drain.
                app.state.transcript_task = None
            else:
                app.state.transcript_task = asyncio.create_task(
                    tldw_worker.transcript_loop(
                        settings,
                        store,
                        client,
                        registry=topics,
                        channel_prompts=channel_prompts,
                        wakeup=transcript_wakeup,
                    )
                )
                if settings.discord_alert_user_id:
                    app.state.alert_task = asyncio.create_task(
                        tldw_alerts.alert_loop(
                            settings, store, client, registry=topics
                        )
                    )
            try:
                yield
            finally:
                # Stop background tasks before closing their shared resources.
                tasks = [
                    task
                    for task in (
                        app.state.alert_task,
                        app.state.transcript_task,
                        app.state.renewal_task,
                    )
                    if task is not None
                ]
                for task in tasks:
                    task.cancel()
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException) and not isinstance(
                        result, asyncio.CancelledError
                    ):
                        raise result

    app = FastAPI(lifespan=lifespan)
    app.state.settings = settings
    app.state.topics = None
    app.state.transcript_wakeup = None

    @app.get("/version")
    async def version() -> dict[str, str]:
        """Return the build identity as JSON.

        Kubernetes probes and operators use this to confirm which commit and
        build is live without scraping container logs. The values mirror what
        the startup banner logs on stdout, so both surfaces agree.
        """
        return _version.snapshot()

    @app.get("/pubsub/callback")
    async def verify_subscription(request: Request) -> PlainTextResponse:
        """Echo the hub challenge when the request is a real verification.

        The hub sends ``hub.mode`` (subscribe or unsubscribe) and
        ``hub.challenge``. A known mode with a non-empty challenge is answered
        with the challenge as text/plain and status 200, which is how the hub
        learns the callback is live. Anything else returns 404 so a stray or
        malformed request never looks like a successful verification. Other
        handshake fields such as the topic and lease are deliberately ignored.
        """
        mode = request.query_params.get(_MODE_PARAM)
        challenge = request.query_params.get(_CHALLENGE_PARAM)
        if mode in _VERIFY_MODES and challenge:
            return PlainTextResponse(content=challenge, status_code=200)
        return PlainTextResponse(status_code=404)

    @app.post("/pubsub/callback")
    async def notify(request: Request) -> PlainTextResponse:
        """Handle one hub delivery and print a line per new video.

        The raw body is read once so the same bytes feed both the HMAC check
        and the parser. When a secret is configured the ``X-Hub-Signature``
        header must carry a matching ``sha1=`` digest, or the delivery is
        rejected with 403. A missing or malformed feed is logged and answered
        with 200 rather than an error: the hub retries failed deliveries, so
        raising would only cause it to hammer the callback.

        Eligible entries are written in one transaction, awaited before
        acknowledging the delivery. Only a successful new insert signals the
        transcript worker.
        """
        body = await request.body()

        settings: Settings = app.state.settings

        signatures = request.headers.getlist(_SIGNATURE_HEADER)
        header = signatures[0].strip() if signatures else None
        if header is not None and not header.startswith(_SIGNATURE_PREFIX):
            # An unknown algorithm prefix cannot be verified, so treat the
            # header as if it were missing.
            header = None

        secret = settings.hub_secret
        if secret:
            if header is None:
                logger.warning("hub delivery is missing a valid %s header", _SIGNATURE_HEADER)
                return PlainTextResponse(status_code=403)
            expected = hmac.new(
                secret.encode("utf-8"), body, hashlib.sha1
            ).hexdigest()
            provided = header[len(_SIGNATURE_PREFIX):]
            if not hmac.compare_digest(expected, provided):
                logger.warning("hub delivery signature does not match the body")
                return PlainTextResponse(status_code=403)

        try:
            entries = parse_atom(body)
        except ET.ParseError:
            logger.warning("failed to parse hub delivery body as Atom XML")
            return PlainTextResponse(status_code=200)

        # Shorts are filtered by default so the digest focuses on full-length
        # videos. Set TLDW_INCLUDE_SHORTS=true (or pass include_shorts=True to
        # the Settings constructor) to keep them.
        if not settings.include_shorts:
            kept = [entry for entry in entries if not is_short_url(entry.url)]
            dropped = len(entries) - len(kept)
            if dropped:
                logger.info(
                    "filtered shorts from delivery: dropped=%d kept=%d "
                    "total=%d",
                    dropped,
                    len(kept),
                    len(entries),
                )
            entries = kept

        # A removed channel keeps arriving until the hub lease expires, which can
        # take up to five days. Drop entries from channels that are no longer in
        # the configured list so they are not processed.
        topics: TopicRegistry | None = app.state.topics
        if topics is None:
            entries = await _filter_known_channels(entries, settings)
        else:
            dropped = [
                entry for entry in entries if entry.channel_id not in topics.by_channel
            ]
            if dropped:
                logger.info(
                    "filtered unknown or disabled channels: dropped=%d", len(dropped)
                )
            entries = [
                entry for entry in entries if entry.channel_id in topics.by_channel
            ]

        store: AsyncQueueStore | None = getattr(app.state, "queue", None)
        wakeup: asyncio.Event | None = app.state.transcript_wakeup
        # Without a successful enqueue we cannot detect duplicates, so print
        # every eligible entry rather than silently losing the delivery.
        inserted = [True] * len(entries)
        if store is not None and entries:
            batch = [
                (
                    entry,
                    topics.by_channel[entry.channel_id].topic_id
                    if topics is not None else "default",
                )
                for entry in entries
            ]
            try:
                inserted = await store.run(
                    QueueStore.enqueue_many,
                    batch,
                    delay_seconds=settings.audio_download_delay_seconds,
                )
            except Exception:
                # A queue failure must not cause the hub to retry indefinitely.
                logger.exception("queue enqueue failed for delivery: entries=%d", len(batch))
            else:
                if any(inserted) and wakeup is not None:
                    wakeup.set()
        for entry, is_new in zip(entries, inserted, strict=True):
            if is_new:
                print(format_video_line(entry), flush=True)
            else:
                # The hub re-delivered a video already in the queue. Log the
                # body details at INFO so an operator can grep and diff later
                # deliveries without treating this as an error.
                logger.info(
                    "duplicate delivery observed: video_id=%s body_size=%d "
                    "body_sha256=%s body_preview=%r",
                    entry.video_id,
                    len(body),
                    hashlib.sha256(body).hexdigest(),
                    body[:200].decode("utf-8", errors="replace").replace("\n", " "),
                )

        return PlainTextResponse(status_code=200)

    @app.get("/queue")
    async def queue_counts() -> JSONResponse:
        """Return the queue's record counts grouped by state.

        Operators poll this to see backlog depth and how many videos have been
        given up on. When the queue store failed to open, returns 503.
        """
        store: AsyncQueueStore | None = getattr(app.state, "queue", None)
        if store is None:
            return JSONResponse(
                {"error": "queue store unavailable"}, status_code=503
            )
        return JSONResponse(await store.run(QueueStore.counts))

    return app
