"""Parsing for YouTube Atom pubsub notification feeds.

The module turns the XML that YouTube sends through PubSubHubbub into plain
VideoEntry objects so the rest of the program never touches namespaces or
ElementTree directly.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from types import MappingProxyType

# Single source of truth for the three namespaces a YouTube feed uses. Keeping
# them in one immutable mapping avoids scattering namespace string literals
# across the code. Accidental item assignment raises ``TypeError``.
NS = MappingProxyType(
    {
        "atom": "http://www.w3.org/2005/Atom",
        "yt": "http://www.youtube.com/xml/schemas/2015",
        "media": "http://search.yahoo.com/mrss/",
    }
)

# YouTube Shorts URLs all share this path segment on every known subdomain
# (www, m, music). Matching on the literal segment is enough because a watch
# URL never contains ``/shorts/`` and a shorts URL never uses ``/watch?v=``.
_SHORTS_URL_SEGMENT = "/shorts/"


@dataclass(frozen=True, slots=True)
class VideoEntry:
    """A single video notification from a YouTube Atom feed."""

    video_id: str
    channel_id: str
    title: str
    url: str
    channel_name: str
    published: str | None
    updated: str | None


def _text_or_none(element: ET.Element | None) -> str | None:
    """Return stripped element text, or None when absent or blank."""
    if element is None or element.text is None:
        return None
    stripped = element.text.strip()
    return stripped or None


def _entry_url(entry: ET.Element) -> str:
    """Return the entry's watch URL, preferring the alternate link."""
    atom = NS["atom"]
    links = entry.findall(f"{{{atom}}}link")
    if not links:
        raise ValueError("entry is missing an Atom <link> element")
    alternate = next((link for link in links if link.get("rel") == "alternate"), None)
    chosen = alternate if alternate is not None else links[0]
    href = chosen.get("href")
    if href is None:
        raise ValueError("entry <link> is missing its href attribute")
    return href


def is_short_url(url: str) -> bool:
    """Return True when ``url`` points at a YouTube Shorts video.

    Every Shorts URL the hub delivers uses the ``/shorts/<id>`` path segment,
    on whichever subdomain the publisher or the mobile client chose. A watch
    URL (``/watch?v=<id>``) or a youtu.be share URL never carries that
    segment, so the substring check is enough to distinguish the two.
    """
    return _SHORTS_URL_SEGMENT in url


def _parse_entry(entry: ET.Element, *, defer_link_validation: bool = False) -> VideoEntry:
    """Build one VideoEntry from a single Atom <entry> element."""
    atom = NS["atom"]
    yt = NS["yt"]
    media = NS["media"]

    atom_title = _text_or_none(entry.find(f"{{{atom}}}title"))
    # media:title lives inside media:group, so search descendants.
    media_title = _text_or_none(entry.find(f".//{{{media}}}title"))

    try:
        url = _entry_url(entry)
    except ValueError:
        if not defer_link_validation:
            raise
        url = ""

    return VideoEntry(
        video_id=_text_or_none(entry.find(f"{{{yt}}}videoId")) or "",
        channel_id=_text_or_none(entry.find(f"{{{yt}}}channelId")) or "",
        title=atom_title or media_title or "",
        url=url,
        channel_name=_text_or_none(entry.find(f"{{{atom}}}author/{{{atom}}}name")) or "",
        published=_text_or_none(entry.find(f"{{{atom}}}published")),
        updated=_text_or_none(entry.find(f"{{{atom}}}updated")),
    )


def parse_atom(body: bytes | str, *, strict_root: bool = False) -> list[VideoEntry]:
    """Parse a YouTube Atom feed body into a list of VideoEntry objects.

    Accepts raw bytes or an already decoded string. Malformed XML raises the
    underlying xml.etree.ElementTree.ParseError. A feed with no entries yields
    an empty list. Strict mode requires an Atom feed and Atom entry tags,
    and leaves missing links empty for callers to validate after filtering.
    """
    if isinstance(body, bytes):
        body = body.decode("utf-8")
    root = ET.fromstring(body)
    atom = f"{{{NS['atom']}}}"
    if strict_root:
        if root.tag != f"{atom}feed":
            raise ValueError("expected an Atom feed")
        if any(
            child.tag.rsplit("}", 1)[-1] == "entry" and child.tag != f"{atom}entry"
            for child in root
        ):
            raise ValueError("entry must use the Atom namespace")
    return [
        _parse_entry(entry, defer_link_validation=strict_root)
        for entry in root.findall(f"{atom}entry")
    ]
