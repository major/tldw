"""Shared prompts and helpers for transcript takeaways."""

from __future__ import annotations

import logging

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
    "DEFAULT_FORMAT",
]

logger = logging.getLogger(__name__)

DEFAULT_FORMAT = (
    "Return a bottom_line, a watch list, and exactly 3 takeaways, most important "
    "first.\n"
    "bottom_line: one sentence with the overall conclusion and main reason.\n"
    "watch: up to 4 concrete developments to monitor. Use an empty list when "
    "the video gives nothing concrete.\n"
    "Each takeaway has a title, a summary, and one to five bullets.\n"
    "Summary: one or two sentences that state the conclusion first.\n"
)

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


def cap_bullets(takeaways: Takeaways, cap: int) -> Takeaways:
    """Cap the bullets per item while preserving the briefing header."""
    if cap <= 0:
        return takeaways
    capped_items = [
        item.model_copy(update={"bullets": item.bullets[:cap]})
        for item in takeaways.items
    ]
    return takeaways.model_copy(update={"items": capped_items})
