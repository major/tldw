"""Discord webhook sender for the transcript worker.

This module has two rendering modes. The regular digest path sends plain
``{"content": "..."}`` text: the title, the channel, the watch URL, and the
first few transcript lines. The LLM-takeaway path sends one message with
embeds: first the video header and any populated header sections, then one
embed per populated layout section or takeaway with timestamped deep-link
bullets. Plain text has a 2000 character cap, so digests are chunked. The embed
message has a 6000 character cap across all of its embeds, which the embed
builders enforce.

Both paths share one retry policy. A 429 is answered with one retry after the
``Retry-After`` header (or a default when the header is missing), and any other
failure raises immediately. Bounded retries keep a Discord outage from turning
into an infinite loop inside one send; the worker handles longer outages through
its own backoff and queue schedule.
"""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx2
from pydantic import BaseModel

from tldw.outputs import (
    BulletsSection,
    Layout,
    TakeawaysSection,
    TextSection,
    default_layout,
)
from tldw.takeaways import Takeaway, TakeawayBullet, Takeaways
from tldw.youtube import format_timestamp, youtube_deep_link

__all__ = [
    "format_message",
    "chunk_message",
    "send",
    "send_embeds",
    "build_header_embed",
    "build_takeaway_embed",
    "build_takeaway_embeds",
]

logger = logging.getLogger(__name__)

_webhook_request: ContextVar[bool] = ContextVar("webhook_request", default=False)


class _WebhookLogFilter(logging.Filter):
    """Suppress HTTP client request logs while sending secret webhook URLs."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Keep unrelated HTTP logs from other tasks."""
        return not _webhook_request.get()


logging.getLogger("httpx2").addFilter(_WebhookLogFilter())

# Discord's hard limit per message.
DEFAULT_MAX_CHARS: int = 2000

# Discord's hard limit on embeds in one message.
DISCORD_MAX_EMBEDS: int = 10

# Discord's hard limit on title, description, and footer text summed over all
# embeds in one message.
DISCORD_MESSAGE_MAX_CHARS: int = 6000

# Discord's per-embed caps for a title, description, and footer.
_EMBED_TITLE_MAX_CHARS: int = 256
_EMBED_DESCRIPTION_MAX_CHARS: int = 4096
_EMBED_FOOTER_MAX_CHARS: int = 2048
_ELLIPSIS: str = "..."
_DEFAULT_EMBED_COLOR: int = 0x5865F2

# Asking Discord to wait makes the response carry the rate-limit headers,
# including Retry-After, instead of dropping the message silently.
DEFAULT_WEBHOOK_QUERY: str = "?wait=true"

# Used when a 429 arrives without a usable Retry-After header.
DEFAULT_RETRY_AFTER_SECONDS: float = 5.0


def format_message(
    title: str,
    channel_name: str,
    url: str,
    lines: Sequence[str],
) -> str:
    """Render the Discord message body.

    Shape::

        **{title}** ({channel_name})
        {url}

        > {line1}
        > {line2}

    Each line is stripped before it is quoted and blank lines are dropped. When
    ``lines`` is empty the blockquote section is omitted entirely. No trailing
    newline is added; Discord handles the message as-is.
    """
    parts = [f"**{title}** ({channel_name})", url]
    quoted = [f"> {line.strip()}" for line in lines if line.strip()]
    if quoted:
        parts.append("")
        parts.extend(quoted)
    return "\n".join(parts)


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
    any other error, or a second 429, raises ``httpx2.HTTPStatusError``. Empty
    content is a no-op so callers do not have to guard it.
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
    """Send one alert with only the configured user allowed to be mentioned."""
    mention = f"<@{user_id}>"
    payload = {
        "content": f"{mention} {content}"[:DEFAULT_MAX_CHARS],
        "allowed_mentions": {"parse": [], "users": [user_id]},
    }
    await _post_payload(
        client, webhook_url + DEFAULT_WEBHOOK_QUERY, payload, sleep=sleep
    )


def _truncate(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` chars, ending in an ellipsis when cut.

    The ellipsis counts toward the limit, so the result never exceeds it.
    """
    if len(text) <= limit:
        return text
    return text[: limit - len(_ELLIPSIS)] + _ELLIPSIS


def _strip_incomplete_link(text: str) -> str:
    """Remove a trailing partial timestamp bullet link, leaving other brackets."""
    marker = text.rfind("\n- [")
    if marker == -1:
        if not text.startswith("- ["):
            return text
        start = 0
    else:
        start = marker + 1
    fragment = text[start:]
    after = fragment[len("- [") :]
    if after and not after[0].isdigit():
        return text
    close_bracket = fragment.find("](")
    if close_bracket != -1 and ")" in fragment[close_bracket + 2 :]:
        return text
    return text[:start].rstrip()


def _truncate_safe(text: str, limit: int) -> str:
    """Truncate text without leaving a dangling markdown link."""
    if len(text) <= limit:
        return text
    if limit <= len(_ELLIPSIS):
        return text[:limit]
    prefix = _strip_incomplete_link(text[: limit - len(_ELLIPSIS)])
    return prefix + _ELLIPSIS


def _format_bullet(bullet: TakeawayBullet, video_id: str) -> str:
    """Render one bullet as a Discord markdown line.

    Bullets with a ``timestamp_seconds`` become ``- [m:ss](deep-link) text`` so
    the bullet links to the moment in the video. Bullets without one
    (audio-backend takeaways, where the transcript has no cues) render as a
    plain ``- text`` line.
    """
    if bullet.timestamp_seconds is None:
        return f"- {bullet.text}"
    ts = format_timestamp(bullet.timestamp_seconds)
    link = youtube_deep_link(video_id, bullet.timestamp_seconds)
    return f"- [{ts}]({link}) {bullet.text}"


def _format_list_item(item: str | TakeawayBullet, video_id: str) -> str:
    """Render a plain list item or a typed bullet as a markdown line."""
    if isinstance(item, str):
        return f"- {item}"
    return _format_bullet(item, video_id)


def _bullets_description(
    items: Sequence[str | TakeawayBullet], video_id: str
) -> str:
    """Join list items into a markdown bullet block."""
    return "\n".join(_format_list_item(item, video_id) for item in items)


def _text_fragment(title: str, value: str) -> str:
    """Style a text section for the shared header embed."""
    return f"**{title}:** {value}"


def _bullets_fragment(
    title: str, items: Sequence[str | TakeawayBullet], video_id: str
) -> str:
    """Style a bullet section for the shared header embed."""
    return f"**{title}**\n{_bullets_description(items, video_id)}"


def build_header_embed(
    takeaways: Takeaways,
    *,
    video_url: str,
    video_title: str,
    channel_name: str,
    color: int = _DEFAULT_EMBED_COLOR,
) -> dict[str, Any]:
    """Build the legacy fixed briefing header: the bottom line and watch list.

    Kept for compatibility with callers using the fixed ``Takeaways`` model.
    Use :func:`build_takeaway_embeds` for layout-driven briefings.

    The title names the channel and the video, and the url makes it clickable.
    The description opens with the bottom line. When the model gave watch items,
    they follow under a bold **Watch** heading as a bullet list. The header has
    no footer because the channel name already appears in the title.
    """
    description = _text_fragment("Bottom line", takeaways.bottom_line)
    if takeaways.watch:
        description += f"\n\n{_bullets_fragment('Watch', takeaways.watch, '')}"
    return {
        "title": _truncate(f"{channel_name}: {video_title}", _EMBED_TITLE_MAX_CHARS),
        "url": video_url,
        "description": _truncate(description, _EMBED_DESCRIPTION_MAX_CHARS),
        "color": color,
    }


def _takeaway_description(
    summary: str, bullets: Sequence[TakeawayBullet], video_id: str
) -> str:
    """Render a takeaway summary followed by its supporting bullets."""
    bullets_md = "\n".join(_format_bullet(b, video_id) for b in bullets)
    return f"{summary}\n\n{bullets_md}" if bullets_md else summary


def build_takeaway_embed(
    takeaway: Takeaway,
    *,
    video_id: str,
    index: int,
    color: int = _DEFAULT_EMBED_COLOR,
) -> dict[str, Any]:
    """Build the Discord embed for one takeaway.

    The title is numbered, such as ``"1. Headline"``. The description holds the
    summary followed by one bullet per supporting point. Titles are capped at
    256 chars and descriptions at 4096 chars, and longer text is cut with an
    ellipsis. This builder sets no footer; ``build_takeaway_embeds`` puts the
    channel name on the last embed only.

    The embed has no ``url`` on purpose. Discord merges embeds in one message
    that share a ``url`` (that is how image galleries work) and keeps only the
    first embed's text, so a shared video url hid every takeaway behind the
    header. Only the header embed links to the video.
    """
    description = _takeaway_description(
        takeaway.summary, takeaway.bullets, video_id
    )
    return {
        "title": _truncate(f"{index}. {takeaway.title}", _EMBED_TITLE_MAX_CHARS),
        "description": _truncate(description, _EMBED_DESCRIPTION_MAX_CHARS),
        "color": color,
    }


def _message_chars(embeds: Sequence[dict[str, Any]]) -> int:
    """Count the characters Discord counts toward the per-message cap.

    Discord sums the title, description, and footer text over every embed. URLs,
    colors, and bullet markup are not counted. A missing field counts as zero.
    """
    total = 0
    for embed in embeds:
        total += len(embed.get("title", ""))
        total += len(embed.get("description", ""))
        total += len(embed.get("footer", {}).get("text", ""))
    return total


def _nonblank_text(value: object) -> bool:
    """Return whether a section value holds visible text."""
    return isinstance(value, str) and bool(value.strip())


def _copy_layout_values(
    takeaways: BaseModel, layout: Layout
) -> dict[str, Any]:
    """Copy layout section values so trimming never mutates the model."""
    values: dict[str, Any] = {}
    for section in layout.sections:
        value = getattr(takeaways, section.id, None)
        if isinstance(section, TextSection):
            values[section.id] = value if isinstance(value, str) else ""
        elif isinstance(value, Sequence) and not isinstance(value, str):
            values[section.id] = list(value)
        else:
            values[section.id] = []
    return values


def _header_description(
    layout: Layout, values: dict[str, Any], video_id: str
) -> str:
    """Combine populated header sections in layout order."""
    fragments: list[str] = []
    for section in layout.sections:
        if not section.header:
            continue
        if isinstance(section, TextSection):
            value = values[section.id]
            if _nonblank_text(value):
                fragments.append(_text_fragment(section.title, value))
        elif isinstance(section, BulletsSection):
            items = values[section.id]
            if items:
                fragments.append(
                    _bullets_fragment(section.title, items, video_id)
                )
    return "\n\n".join(fragments)


def _pop_trailing_list_item(
    layout: Layout,
    values: dict[str, Any],
    *,
    header_only: bool = False,
) -> bool:
    """Drop one whole trailing bullet from the last qualifying list section."""
    for section in reversed(layout.sections):
        if not isinstance(section, BulletsSection):
            continue
        if header_only and not section.header:
            continue
        items = values[section.id]
        if len(items) > 1:
            items.pop()
            return True
    return False


def _build_header_embed_from_layout(
    layout: Layout,
    values: dict[str, Any],
    *,
    video_id: str,
    video_url: str,
    video_title: str,
    channel_name: str,
) -> tuple[dict[str, Any], bool]:
    """Build the first embed: video title and link plus header sections."""
    trimmed = False
    description = _header_description(layout, values, video_id)
    while len(description) > _EMBED_DESCRIPTION_MAX_CHARS:
        if not _pop_trailing_list_item(layout, values, header_only=True):
            description = _truncate_safe(
                description, _EMBED_DESCRIPTION_MAX_CHARS
            )
            trimmed = True
            break
        trimmed = True
        description = _header_description(layout, values, video_id)
    embed: dict[str, Any] = {
        "title": _truncate(f"{channel_name}: {video_title}", _EMBED_TITLE_MAX_CHARS),
        "url": video_url,
    }
    if description:
        embed["description"] = description
    embed["color"] = _DEFAULT_EMBED_COLOR
    return embed, trimmed


def _section_embed(title: str, description: str) -> dict[str, Any]:
    """Build one non-header layout section embed."""
    return {
        "title": _truncate(title, _EMBED_TITLE_MAX_CHARS),
        "description": description,
        "color": _DEFAULT_EMBED_COLOR,
    }


def _render_layout_embeds(
    layout: Layout,
    values: dict[str, Any],
    *,
    video_id: str,
    video_url: str,
    video_title: str,
    channel_name: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Render every populated layout section as Discord embeds."""
    header, trimmed = _build_header_embed_from_layout(
        layout,
        values,
        video_id=video_id,
        video_url=video_url,
        video_title=video_title,
        channel_name=channel_name,
    )
    embeds: list[dict[str, Any]] = [header]
    for section in layout.sections:
        if section.header:
            continue
        if isinstance(section, TextSection):
            value = values[section.id]
            if not _nonblank_text(value):
                continue
            description = value
            if len(description) > _EMBED_DESCRIPTION_MAX_CHARS:
                description = _truncate_safe(
                    description, _EMBED_DESCRIPTION_MAX_CHARS
                )
                trimmed = True
            embeds.append(_section_embed(section.title, description))
        elif isinstance(section, BulletsSection):
            items = values[section.id]
            if not items:
                continue
            while (
                len(items) > 1
                and len(_bullets_description(items, video_id))
                > _EMBED_DESCRIPTION_MAX_CHARS
            ):
                items.pop()
                trimmed = True
            description = _bullets_description(items, video_id)
            if len(description) > _EMBED_DESCRIPTION_MAX_CHARS:
                description = _truncate_safe(
                    description, _EMBED_DESCRIPTION_MAX_CHARS
                )
                trimmed = True
            embeds.append(_section_embed(section.title, description))
        elif isinstance(section, TakeawaysSection):
            for index, item in enumerate(values[section.id]):
                embeds.append(
                    build_takeaway_embed(
                        item, video_id=video_id, index=index + 1
                    )
                )
    if len(embeds) > DISCORD_MAX_EMBEDS:
        embeds = embeds[:DISCORD_MAX_EMBEDS]
        trimmed = True
    embeds[-1]["footer"] = {
        "text": _truncate(channel_name, _EMBED_FOOTER_MAX_CHARS)
    }
    return embeds, trimmed


def _richest_takeaway(
    layout: Layout, values: dict[str, Any]
) -> tuple[str, int] | None:
    """Return the section id and index of the takeaway with the most bullets."""
    best: tuple[str, int] | None = None
    best_bullets = 1
    for section in layout.sections:
        if not isinstance(section, TakeawaysSection):
            continue
        for index, item in enumerate(values[section.id]):
            count = len(item.bullets)
            if count > best_bullets:
                best = (section.id, index)
                best_bullets = count
    return best


def _drop_takeaway_bullet(
    layout: Layout, values: dict[str, Any]
) -> bool:
    """Drop one bullet from the takeaway with the most bullets."""
    found = _richest_takeaway(layout, values)
    if found is None:
        return False
    section_id, index = found
    items = values[section_id]
    item = items[index]
    items[index] = item.model_copy(update={"bullets": item.bullets[:-1]})
    return True


def _truncate_longest_descriptions(embeds: list[dict[str, Any]]) -> None:
    """Cut the longest descriptions in place until the message fits the cap.

    This is the last resort, used only after bullets run out. Each pass shortens
    the longest description by the remaining overflow, or by as much as it can,
    and keeps an ellipsis. It stops early when no description can shrink, which
    only happens when titles and footers alone exceed the cap.
    """
    while _message_chars(embeds) > DISCORD_MESSAGE_MAX_CHARS:
        longest = max(
            embeds, key=lambda embed: len(embed.get("description", ""))
        )
        description = longest.get("description", "")
        overflow = _message_chars(embeds) - DISCORD_MESSAGE_MAX_CHARS
        cut = min(overflow, len(description) - len(_ELLIPSIS))
        if cut <= 0:
            return
        keep = len(description) - cut - len(_ELLIPSIS)
        prefix = _strip_incomplete_link(description[:keep])
        longest["description"] = prefix + _ELLIPSIS


def build_takeaway_embeds(
    takeaways: BaseModel,
    *,
    layout: Layout | None = None,
    video_id: str,
    video_url: str,
    video_title: str,
    channel_name: str,
) -> list[dict[str, Any]]:
    """Build the briefing as Discord embeds from a layout and response model.

    If no layout is given, use the built-in briefing layout.
    The first embed always carries the clickable video title. Populated header
    sections are combined in it, and each populated non-header section follows
    in layout order. The result fits within ten embeds, per-embed description
    limits, and ``DISCORD_MESSAGE_MAX_CHARS``. Trimmed bullets are removed whole
    before any description is cut, and a WARNING is logged when trimming occurs.
    """
    resolved_layout = layout if layout is not None else default_layout()
    values = _copy_layout_values(takeaways, resolved_layout)
    embeds, trimmed = _render_layout_embeds(
        resolved_layout,
        values,
        video_id=video_id,
        video_url=video_url,
        video_title=video_title,
        channel_name=channel_name,
    )
    original_chars = _message_chars(embeds)

    while _message_chars(embeds) > DISCORD_MESSAGE_MAX_CHARS:
        if not (
            _drop_takeaway_bullet(resolved_layout, values)
            or _pop_trailing_list_item(resolved_layout, values)
        ):
            break
        embeds, render_trimmed = _render_layout_embeds(
            resolved_layout,
            values,
            video_id=video_id,
            video_url=video_url,
            video_title=video_title,
            channel_name=channel_name,
        )
        trimmed = trimmed or render_trimmed

    if _message_chars(embeds) > DISCORD_MESSAGE_MAX_CHARS:
        _truncate_longest_descriptions(embeds)
        trimmed = True

    if trimmed or original_chars > DISCORD_MESSAGE_MAX_CHARS:
        logger.warning(
            "discord briefing for video=%s trimmed from %d to %d chars (limit %d)",
            video_id,
            original_chars,
            _message_chars(embeds),
            DISCORD_MESSAGE_MAX_CHARS,
        )
    return embeds


async def send_embeds(
    client: httpx2.AsyncClient,
    webhook_url: str,
    embeds: list[dict[str, Any]],
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Post all embeds to a Discord webhook as one message.

    Earlier versions sent one message per embed, because the feed preview shows
    only the top embed and a stacked message hid every takeaway after the first.
    The top embed is now the header (bottom line and watch list), so the preview
    shows the most useful part. One message is also all-or-nothing, and it needs
    one webhook call instead of one per embed.

    Raises ``ValueError`` when ``embeds`` is empty or has more than Discord's 10
    embeds per message. A 429 is retried once through the shared
    ``_post_payload`` helper. The caller keeps the 6000 char total under the
    limit, which ``build_takeaway_embeds`` enforces.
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
