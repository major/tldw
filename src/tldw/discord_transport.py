"""Post text, alerts, and prepared embeds without loading briefing rendering.

A 429 is answered with one retry after the ``Retry-After`` header (or a
fallback delay). Other failures propagate so callers can apply their own
backoff. HTTP request logs are suppressed only around the webhook POST to
avoid exposing its secret URL.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

import httpx2

# Logger for webhook delivery, without the secret URL.
logger = logging.getLogger(__name__)

# Whether the current task is making a webhook request.
_webhook_request: ContextVar[bool] = ContextVar("webhook_request", default=False)


class _WebhookLogFilter(logging.Filter):
    """Suppress HTTP client request logs while sending secret webhook URLs."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Keep unrelated HTTP logs from other tasks."""
        return not _webhook_request.get()


logging.getLogger("httpx2").addFilter(_WebhookLogFilter())

# Discord's hard limit on text content per message.
DEFAULT_MAX_CHARS: int = 2000

# Discord's hard limit on embeds per message, shared with the renderer.
DISCORD_MAX_EMBEDS: int = 10

# Asking Discord to wait makes the response carry the rate-limit headers,
# including Retry-After, instead of dropping the message silently.
DEFAULT_WEBHOOK_QUERY: str = "?wait=true"

# Used when a 429 arrives without a usable Retry-After header.
DEFAULT_RETRY_AFTER_SECONDS: float = 5.0


def chunk_message(content: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split content into chunks of at most ``max_chars`` on newline boundaries.

    Lines are accumulated while they fit, and a line that would overflow starts
    a new chunk. A single line longer than ``max_chars`` cannot be split politely,
    so it is hard-sliced into ``max_chars`` pieces. Returns ``[]`` for empty
    input and at least one chunk otherwise.
    """
    if not content:
        return []
    if len(content) <= max_chars:
        return [content]

    chunks: list[str] = []
    current = ""
    for line in content.split("\n"):
        if not current:
            # An empty current also means we are at a chunk boundary, where a
            # blank line carries no information, so it is dropped here.
            current = line
        elif len(current) + 1 + len(line) <= max_chars:
            current = f"{current}\n{line}"
        else:
            chunks.append(current)
            current = line
    if current:
        chunks.append(current)

    # A chunk still over the limit means a single line was too long to split on
    # a newline; slicing mid-line is the only remaining option.
    result: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            result.append(chunk)
        else:
            result.extend(
                chunk[start : start + max_chars]
                for start in range(0, len(chunk), max_chars)
            )
    return result


def _retry_after_seconds(response: httpx2.Response) -> float:
    """Return the Retry-After header as seconds, or the default when unusable."""
    raw = response.headers.get("Retry-After")
    if raw is None:
        return DEFAULT_RETRY_AFTER_SECONDS
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_RETRY_AFTER_SECONDS


async def _post_payload(
    client: httpx2.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """POST a JSON payload to a Discord webhook with one retry on 429.

    Honors the Retry-After header on 429 (seconds). All other non-2xx responses
    raise. Caller is responsible for payload size and shape.
    """
    attempts = 0
    while True:
        attempts += 1
        token = _webhook_request.set(True)
        try:
            response = await client.post(url, json=payload)
        finally:
            _webhook_request.reset(token)
        try:
            response.raise_for_status()
        except httpx2.HTTPStatusError as exc:
            if exc.response.status_code == 429 and attempts == 1:
                retry_after = _retry_after_seconds(exc.response)
                logger.warning(
                    "discord rate limited; retrying in %s seconds", retry_after
                )
                await sleep(retry_after)
                continue
            raise
        return


async def send(
    client: httpx2.AsyncClient,
    webhook_url: str,
    content: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """POST the chunked content to the Discord webhook.

    Posts one request per chunk to ``webhook_url`` plus ``?wait=true``. A 429 on
    a chunk is slept off for ``Retry-After`` seconds and retried exactly once;
    any other HTTP error, or a second 429, raises ``httpx2.HTTPStatusError``.
    Transport errors propagate unchanged. Empty content is a no-op.
    """
    chunks = chunk_message(content, max_chars=max_chars)
    if not chunks:
        logger.debug("discord send skipped: empty content")
        return

    url = webhook_url + DEFAULT_WEBHOOK_QUERY
    for index, chunk in enumerate(chunks):
        await _post_payload(
            client,
            url,
            {"content": chunk, "allowed_mentions": {"parse": []}},
            sleep=sleep,
        )
        logger.debug("posted discord chunk %d (%d chars)", index, len(chunk))


async def send_alert(
    client: httpx2.AsyncClient,
    webhook_url: str,
    content: str,
    *,
    user_id: str,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Send one capped alert with only the configured user allowed to be mentioned."""
    mention = f"<@{user_id}>"
    payload = {
        "content": f"{mention} {content}"[:DEFAULT_MAX_CHARS],
        "allowed_mentions": {"parse": [], "users": [user_id]},
    }
    await _post_payload(
        client, webhook_url + DEFAULT_WEBHOOK_QUERY, payload, sleep=sleep
    )


async def send_embeds(
    client: httpx2.AsyncClient,
    webhook_url: str,
    embeds: list[dict[str, Any]],
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Post all prepared embeds as one message, with mentions disabled.

    Raises ``ValueError`` when ``embeds`` is empty or exceeds Discord's embed
    count limit. The caller is responsible for the embeds' character budgets.
    """
    if not embeds:
        raise ValueError("send_embeds requires at least one embed")
    if len(embeds) > DISCORD_MAX_EMBEDS:
        raise ValueError(
            f"send_embeds accepts at most {DISCORD_MAX_EMBEDS} embeds, "
            f"got {len(embeds)}"
        )
    url = webhook_url + DEFAULT_WEBHOOK_QUERY
    await _post_payload(
        client, url, {"embeds": embeds, "allowed_mentions": {"parse": []}}, sleep=sleep
    )
    logger.debug("posted discord embeds message (%d embeds)", len(embeds))
