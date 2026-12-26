"""Persist operational failures and drain them independently of the pipeline."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Collection
from datetime import UTC, datetime

import httpx2

from tldw import discord
from tldw.async_queue import AsyncQueueStore
from tldw.config import Settings
from tldw.queue import CircuitAlert, FailureAlert, QueueRecord, QueueStore
from tldw.topics import TopicRegistry

# Logger for alert persistence and delivery failures.
logger = logging.getLogger(__name__)

# Check for newly queued alerts this often when there is no deliverable work.
ALERT_POLL_SECONDS: float = 5.0
# Cool down failed routes for one minute before trying them again.
ALERT_RETRY_SECONDS: float = 60.0


def record_failure(
    store: QueueStore,
    settings: Settings,
    record: QueueRecord,
    stage: str,
    reason: str,
    retrying: bool,
    now: float | None = None,
) -> None:
    """Record an actual failure before changing the video's queue state.

    Call from a synchronous queue operation. Retryable failures stay in
    worker logs; only terminal failures create an alert row so a retrying
    video does not post repeatedly to Discord.
    """
    if retrying or not settings.discord_alert_user_id:
        return
    try:
        store.enqueue_failure_alert(record.video_id, stage, reason, retrying, now=now)
    except Exception as exc:
        logger.warning(
            "could not persist failure alert: video=%s topic=%s stage=%s error=%s",
            record.video_id,
            record.topic_id,
            stage,
            type(exc).__name__,
        )


def _utc_time(timestamp: float) -> str:
    """Format an alert timestamp in UTC for display in Discord."""
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _alert_content(alert: CircuitAlert | FailureAlert) -> str:
    """Render the circuit transition or the video's current disposition."""
    if isinstance(alert, CircuitAlert):
        if alert.blocked_until:
            status = "YouTube downloads paused."
            probe = _utc_time(alert.blocked_until)
        else:
            status = "YouTube downloads resumed."
            probe = "Not needed."
        return (
            f"{status}\nReason: {alert.reason[:300]}\n"
            f"Next probe: {probe}\nPending videos: {alert.pending}"
        )

    if alert.current_terminal_state == "DONE":
        if alert.current_detail == "llm_fallback":
            # Older rows from before the error-notice change.
            disposition = "Delivered using a plain transcript fallback."
        elif alert.current_detail == "llm_error":
            disposition = "No summary was generated; no automatic retry."
        else:
            disposition = "Video summary delivered successfully."
    elif alert.current_terminal_state == "SKIPPED_LIVE":
        disposition = "Skipped because live events are excluded; no automatic retry."
    elif alert.current_terminal_state and alert.current_terminal_state.startswith(
        "GIVE_UP"
    ):
        disposition = "Stopped; no automatic retry."
    else:
        disposition = "Video remains queued for processing."
    return (
        f"Video: {alert.title[:300]}\nChannel: {alert.channel_name[:200]}\n"
        f"URL: {alert.url[:700]}\nStage: {alert.stage[:100]}\n"
        f"Failure time: {_utc_time(alert.created_at)}\nReason: {alert.reason[:300]}\n"
        f"Current status: {disposition}"
    )


def _next_alert(
    store: QueueStore, topic_ids: Collection[str]
) -> CircuitAlert | FailureAlert | None:
    """Select a circuit alert first, without queue work interleaving the fallback."""
    return store.next_circuit_alert(topic_ids=topic_ids) or store.next_failure_alert(
        topic_ids=topic_ids
    )


async def flush_failure_alert(
    settings: Settings,
    store: AsyncQueueStore,
    client: httpx2.AsyncClient,
    now: float | None = None,
    *,
    registry: TopicRegistry | None = None,
    cooldowns: dict[str, float] | None = None,
) -> bool | None:
    """Return True after sending, False on error, or None if no alert is due."""
    if not settings.discord_alert_user_id:
        return None
    current = time.monotonic()
    routes = (
        {
            key: topic.webhook_url
            for key, topic in registry.topics.items()
            if topic.webhook_url
        }
        if registry is not None
        else {"default": settings.discord_webhook_url}
        if settings.discord_webhook_url
        else {}
    )
    eligible = [
        key for key in routes if cooldowns is None or cooldowns.get(key, 0) <= current
    ]
    alert = None
    try:
        alert = await store.run(_next_alert, eligible)
        if alert is None:
            return None
        await asyncio.wait_for(
            discord.send_alert(
                client,
                routes[alert.topic_id],
                _alert_content(alert),
                user_id=settings.discord_alert_user_id,
            ),
            timeout=10,
        )
        if isinstance(alert, CircuitAlert):
            await store.run(QueueStore.mark_circuit_alert_sent, alert.id)
        else:
            await store.run(
                QueueStore.mark_failure_alert_sent, alert.video_id, alert.stage, now=now
            )
        return True
    except Exception as exc:
        logger.warning("could not deliver failure alert: %s", type(exc).__name__)
        if registry is not None and cooldowns is not None and alert is not None:
            cooldowns[alert.topic_id] = current + ALERT_RETRY_SECONDS
        return False


async def alert_loop(
    settings: Settings,
    store: AsyncQueueStore,
    client: httpx2.AsyncClient,
    *,
    registry: TopicRegistry | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Drain the durable alert queue until cancelled, regardless of video progress.

    Check immediately at startup, then poll when no alert is deliverable.
    In legacy mode a failed attempt pauses the only route; in topic mode a
    failed route cools down independently while other routes remain eligible.
    The lifespan starts this loop only when alert delivery is configured.
    """
    cooldowns: dict[str, float] = {}
    while True:
        sent = await flush_failure_alert(
            settings, store, client, registry=registry, cooldowns=cooldowns
        )
        if sent is True:
            continue
        if sent is False and registry is None:
            await sleep(ALERT_RETRY_SECONDS)
        else:
            await sleep(ALERT_POLL_SECONDS)
