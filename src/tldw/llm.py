"""Shared prompts and helpers for transcript takeaways."""

from __future__ import annotations

import logging
from typing import Any, cast

from pydantic import BaseModel

from tldw.outputs import Layout, TakeawaysSection
from tldw.takeaways import BOTTOM_LINE_MAX_CHARS as BOTTOM_LINE_MAX_CHARS
from tldw.takeaways import BULLET_MAX_CHARS as BULLET_MAX_CHARS
from tldw.takeaways import MAX_BULLETS as MAX_BULLETS
from tldw.takeaways import MAX_WATCH_ITEMS as MAX_WATCH_ITEMS
from tldw.takeaways import SUMMARY_MAX_CHARS as SUMMARY_MAX_CHARS
from tldw.takeaways import TITLE_MAX_CHARS as TITLE_MAX_CHARS
from tldw.takeaways import WATCH_ITEM_MAX_CHARS as WATCH_ITEM_MAX_CHARS
from tldw.takeaways import Takeaway as Takeaway
from tldw.takeaways import TakeawayBullet as TakeawayBullet
from tldw.takeaways import Takeaways as Takeaways

__all__ = [
    "TakeawayBullet",
    "Takeaway",
    "Takeaways",
    "SHARED_INSTRUCTIONS",
    "format_layout",
    "cap_bullets",
]

logger = logging.getLogger(__name__)

SHARED_INSTRUCTIONS = (
    "Skip filler, sponsor reads, channel plugs, and requests to like or subscribe.\n"
    "When the transcript marks moments as [m:ss] or [h:mm:ss] anchors at the "
    "start of each block, set timestamp_seconds to the moment the bullet refers "
    "to, computed from those anchors. When the transcript has no anchors, omit "
    "timestamp_seconds. Concrete details are still wanted when there are no "
    "anchors.\n"
    "Never invent details that are not in the transcript.\n"
    "Always write every field in US English, even when the transcript is in "
    "another language."
)


def format_layout(layout: Layout) -> str:
    """Render selected layout section instructions for the model prompt."""
    lines: list[str] = []
    for section in layout.sections:
        title = f" ({section.title})" if section.title else ""
        requirement = "required" if section.required else "optional; omit when empty"
        line = f"- {section.id}{title}: {section.type}, {requirement}"
        instructions = section.instructions.strip()
        if instructions:
            line += f". {instructions}"
        if isinstance(section, TakeawaysSection):
            line += (
                '\n  Use objects for each takeaway’s bullets, for example: '
                '"bullets": [{"text": "Supporting detail"}]'
            )
        lines.append(line)
    return "\n".join(lines)


def limit_transcript(transcript: str, *, video_id: str, max_chars: int) -> str:
    """Apply the transcript-only input cap and log when text is dropped."""
    if len(transcript) > max_chars:
        logger.warning(
            "transcript for %s is %d chars, truncating to %d",
            video_id,
            len(transcript),
            max_chars,
        )
        return transcript[:max_chars]
    return transcript


def cap_bullets(response: BaseModel, cap: int, layout: Layout) -> BaseModel:
    """Cap bullets inside takeaways sections without touching standalone lists."""
    if cap <= 0:
        return response
    updates: dict[str, Any] = {}
    for section in layout.sections:
        if not isinstance(section, TakeawaysSection):
            continue
        items = cast(list[Takeaway], getattr(response, section.id))
        updates[section.id] = [
            item.model_copy(update={"bullets": item.bullets[:cap]})
            for item in items
        ]
    return response.model_copy(update=updates) if updates else response
