"""Audio-only download and compression for the audio pipeline.

This module owns the two blocking steps that turn a YouTube URL into a small
mono Opus file the speech-to-text backend can consume:

1. ``download_audio`` asks yt-dlp for the smallest audio-only stream. It does
   not use yt-dlp's ``-x``/``--extract-audio`` option, because that runs an
   extra lossy encode before our own ffmpeg pass and would stack two
   generations of compression.
2. ``compress_audio`` runs one ffmpeg pass that downmixes to mono 16 kHz Opus,
   which is the shape the transcription service wants.

Both functions are blocking. The worker calls them through
``asyncio.to_thread(...)`` so the event loop keeps serving requests while
yt-dlp waits on the network or ffmpeg grinds on the CPU.

The download result uses the ``ProbeState`` enum this module owns so the worker
state machine does not need a second vocabulary for the same outcomes.
"""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, cast
from urllib.parse import parse_qs, urlparse

# Lazy imports (PEP 810): ``yt_dlp`` is only used inside ``download_audio`` and
# is the heaviest transitive dep this module touches. Deferring the import
# keeps ``tldw.audio`` importable without paying the yt-dlp load cost, which
# matters for tests that inject a fake ``YoutubeDL`` and for the case where
# the worker is configured without a download backend.
lazy import yt_dlp
lazy from yt_dlp.postprocessor.common import PostProcessor
lazy from yt_dlp.utils import YoutubeDLError

__all__ = [
    "ProbeState",
    "DownloadResult",
    "build_audio_ydl_opts",
    "download_audio",
    "CompressError",
    "compress_audio",
]

logger = logging.getLogger(__name__)

# The extensions yt-dlp can produce for an audio-only selection, in the order
# the scan prefers them. The extractor's reported ``info["ext"]`` is not
# reliable for the on-disk name, so the file is located by globbing instead.
_AUDIO_EXTS = ("webm", "m4a", "mp4", "opus", "mkv")

_RE_429 = re.compile(r"HTTP (?:Error )?429\b|Too Many Requests|RequestBlocked", re.I)
_RE_403 = re.compile(r"HTTP (?:Error )?403\b|\bForbidden\b", re.I)
_RE_AUTH = re.compile(r"Sign in to confirm you(?:['’]re| are) not a bot", re.I)
_RE_UNAVAILABLE = re.compile(
    r"\bprivate video\b|\bvideo is private\b|"
    r"\bvideo (?:has been |was |is )?(?:removed|deleted)\b|"
    r"\b(?:uploader|owner) (?:has )?removed (?:this|the) video\b|"
    r"\baccount\b.*\bhas been terminated\b",
    re.I,
)
_RE_PO_TOKEN = re.compile(r"PO Token was not provided|PO token was not provided")


class _YtDlpLogger(logging.LoggerAdapter[logging.Logger]):
    """Keep raw HTTP 403 messages out of logs without changing the error raised."""

    def process(
        self, msg: object, kwargs: MutableMapping[str, Any]
    ) -> tuple[object, MutableMapping[str, Any]]:
        """Replace 403 request details, which may include signed URLs."""
        if isinstance(msg, str) and _RE_403.search(msg):
            msg = "HTTP Error 403 (request details omitted)"
        return msg, kwargs


class YoutubeDLProtocol(Protocol):
    """Subset of yt_dlp.YoutubeDL the download uses. Lets tests inject fakes."""

    def __enter__(self) -> YoutubeDLProtocol: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool: ...

    def extract_info(self, url: str, download: bool = True) -> dict[str, object]: ...


class ProbeState(StrEnum):
    """Outcome of one download, from the worker's point of view.

    READY means the download succeeded. UNAVAILABLE is permanent, and
    SKIPPED_LIVE is a normal terminal skip. Other outcomes are retryable.
    """

    READY = "READY"  # media file written
    NOT_READY = "NOT_READY"  # no media; either pending or never (worker decides)
    UNAVAILABLE = "UNAVAILABLE"  # permanent download failure
    RATE_LIMITED = "RATE_LIMITED"  # HTTP 429; transient
    FORBIDDEN = "FORBIDDEN"  # HTTP 403 or bare Forbidden
    AUTH_REQUIRED = "AUTH_REQUIRED"  # YouTube bot confirmation challenge
    SKIPPED_LIVE = "SKIPPED_LIVE"  # excluded by content policy


def classify_error(message: str) -> tuple[ProbeState, str]:
    """Map a yt-dlp error message to ``(ProbeState, short detail)``.

    Only explicit privacy or removal messages are permanent.
    """
    if _RE_429.search(message):
        return ProbeState.RATE_LIMITED, "rate_limited"
    if _RE_AUTH.search(message):
        return ProbeState.AUTH_REQUIRED, "auth_required"
    if _RE_403.search(message):
        return ProbeState.FORBIDDEN, "forbidden"
    if _RE_UNAVAILABLE.search(message):
        return ProbeState.UNAVAILABLE, "unavailable"
    if _RE_PO_TOKEN.search(message):
        return ProbeState.NOT_READY, "po_token"
    return ProbeState.NOT_READY, f"unknown:{message}"


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """The state of one audio download plus an optional path and detail."""

    state: ProbeState
    path: str | None
    detail: str | None


def build_audio_ydl_opts(
    dest_dir: Path,
    *,
    cookies_file: Path | None = None,
    include_live: bool = False,
) -> dict[str, object]:
    """Build the ``yt_dlp.YoutubeDL`` opts dict for an audio-only download.

    No ``-x``/``--extract-audio``: yt-dlp would decode the chosen stream and
    re-encode it, and ``compress_audio`` already does one ffmpeg pass. Two
    lossy encodes in a row waste quality for nothing.

    The format chain prefers an audio-only webm, then an audio-only m4a, then
    any audio-only stream. ``format_sort`` prefers the original-language
    track over auto-dubbed ones, then breaks ties toward the smallest
    bitrate and size. The player client ladder starts with ``visionos``;
    ``tv_embedded`` was removed in 2026.

    ``cookies_file`` is added as ``cookiefile`` only when provided, so an
    unauthenticated download sends no cookie header at all.
    """
    opts: dict[str, object] = {
        "_tldw_include_live": include_live,
        "format": "bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio",
        # ``lang`` must come first. yt-dlp puts user sort fields ahead of its
        # defaults, so without it ``+abr`` picks the smallest track, which is
        # often one of YouTube's auto-dubbed tracks (French, Telugu, ...)
        # instead of the original audio.
        "format_sort": ["lang", "+abr", "+size"],
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        # Route diagnostics through the shared JSON handler instead of stderr.
        # yt-dlp sends routine progress to DEBUG, keeping quiet mode quiet.
        "logger": _YtDlpLogger(logging.getLogger("yt_dlp")),
        "nocolor": True,
        # We want a DownloadError raised so the worker can classify it.
        "ignoreerrors": False,
        "retries": 3,
        "socket_timeout": 30,
        # A page with no playable formats should not fail the download; the
        # worker marks the record NOT_READY and reschedules it.
        "ignore_no_formats_error": True,
        # Cluster egress IPs are commonly bot-checked on the default web client
        # but accepted on mobile or embedded clients: visionos first, then
        # web_safari, tv, mweb, web_embedded.
        "extractor_args": {
            "youtube": {
                "player_client": [
                    "visionos",
                    "web_safari",
                    "tv",
                    "mweb",
                    "web_embedded",
                ]
            }
        },
    }
    if cookies_file is not None:
        opts["cookiefile"] = str(cookies_file)
    return opts


def _audio_id_from_url(url: str) -> str:
    """Return the YouTube video id from a watch or short URL.

    Handles ``watch?v=ID`` and the ``youtu.be/ID`` short form. Returns an empty
    string when neither shape yields an id, so the caller can skip the file
    scan instead of globbing for everything.
    """
    parsed = urlparse(url)
    values = parse_qs(parsed.query).get("v")
    if values:
        return values[0]
    path = parsed.path.rstrip("/")
    if not path:
        return ""
    return path.rsplit("/", 1)[-1]


def _find_audio_file(dest_dir: Path, video_id: str) -> Path | None:
    """Return the first downloaded audio file for ``video_id``, or None."""
    if not video_id:
        return None
    for ext in _AUDIO_EXTS:
        matches = sorted(dest_dir.glob(f"{video_id}*.{ext}"))
        if matches:
            return matches[0]
    return None


def _log_field(value: object, *, limit: int = 64) -> str:
    """Return a bounded log token, never raw text or a URL."""
    if (
        isinstance(value, str)
        and len(value) <= limit
        and re.fullmatch(r"[A-Za-z0-9_.+-]+", value)
    ):
        return value
    return "-"


def _media_hostname(value: object) -> str:
    """Return only the selected HTTP media URL's hostname, if well formed."""
    if not isinstance(value, str):
        return "-"
    try:
        parsed = urlparse(value)
        if parsed.scheme in ("http", "https"):
            return _log_field(parsed.hostname, limit=253)
    except ValueError:
        pass  # Diagnostics must not prevent the download or change its result.
    return "-"


def download_audio(
    url: str,
    *,
    opts: dict[str, object],
    ydl_class: Callable[..., YoutubeDLProtocol] | None = None,
    dest_dir: Path,
) -> DownloadResult:
    """Blocking audio-only download. Call via ``asyncio.to_thread()``.

    Uses ``ydl_class`` if given, else ``yt_dlp.YoutubeDL``. ``extract_info``
    runs with ``download=True`` so yt-dlp fetches the chosen audio stream and
    writes it under the outtmpl directory.

    Any yt-dlp error is classified through ``classify_error``
    into a retryable or permanent state. When the call returns without an error
    but no file landed on disk, the result is NOT_READY so the worker retries.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = opts.copy()
    include_live = ydl_opts.pop("_tldw_include_live", False)
    rejected_live = False
    media_fields: tuple[str, str, str, str] | None = None

    def exclude_live(info: dict[str, object], *, incomplete: object = False) -> str | None:
        """Reject metadata that identifies an upcoming or past live event."""
        nonlocal rejected_live
        if (
            info.get("live_status") in ("is_upcoming", "is_live", "post_live", "was_live")
            or info.get("is_live") is True
            or info.get("was_live") is True
            or info.get("media_type") == "livestream"
        ):
            rejected_live = True
            return "live_event_excluded"
        return None

    if not include_live:
        ydl_opts["match_filter"] = exclude_live

    try:
        if ydl_class is None:
            class CaptureMediaInfoPP(PostProcessor):
                """Observe the selected format without modifying it."""

                def run(
                    self, information: dict[str, object]
                ) -> tuple[list[str], dict[str, object]]:
                    """Capture safe fields before any download progress events."""
                    nonlocal media_fields
                    media_fields = (
                        _log_field(information.get("format_id")),
                        _log_field(information.get("ext")),
                        _log_field(information.get("protocol")),
                        _media_hostname(information.get("url")),
                    )
                    return [], information

            backend = yt_dlp.YoutubeDL(ydl_opts)
            backend.add_post_processor(CaptureMediaInfoPP(), when="before_dl")
            downloader = cast(YoutubeDLProtocol, backend)
        else:
            downloader = ydl_class(ydl_opts)
        with downloader as ydl:
            ydl.extract_info(url, download=True)
    except YoutubeDLError as exc:
        # YoutubeDLError is the common base of DownloadError and ExtractorError,
        # so both the download layer and the extractor layer are covered.
        state, detail = classify_error(str(exc))
        if state is ProbeState.FORBIDDEN:
            try:
                video_id = _log_field(_audio_id_from_url(url))
            except ValueError:
                video_id = "-"
            logger.warning(
                "yt-dlp HTTP 403: video=%s stage=%s format_id=%s ext=%s protocol=%s media_host=%s",
                video_id,
                "extract" if media_fields is None else "download",
                *(media_fields or ("-", "-", "-", "-")),
            )
        return DownloadResult(state=state, path=None, detail=detail)

    if rejected_live:
        return DownloadResult(ProbeState.SKIPPED_LIVE, None, "live_event_excluded")

    video_id = _audio_id_from_url(url)
    audio = _find_audio_file(dest_dir, video_id)
    if audio is not None:
        return DownloadResult(state=ProbeState.READY, path=str(audio), detail=None)
    return DownloadResult(state=ProbeState.NOT_READY, path=None, detail=None)


class CompressError(RuntimeError):
    """Raised when the ffmpeg compress step cannot produce its output."""


def compress_audio(
    src: Path,
    dst: Path,
    *,
    bitrate: str = "32k",
    timeout_s: float = 900.0,
) -> Path:
    """Compress ``src`` to a mono 16 kHz Opus webm at ``dst``.

    One ffmpeg pass downmixes to mono, resamples to 16 kHz, and encodes Opus in
    the ``voip`` application profile, which is tuned for speech and keeps the
    file small. The argv is always a list and ``shell`` is never used, so no
    path or bitrate value can be interpreted by a shell.

    Raises ``CompressError`` when ffmpeg is missing, when it times out, or when
    it exits nonzero; the last 500 characters of stderr are included so the
    failure is debuggable without a full log.
    """
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libopus",
        "-b:a",
        bitrate,
        "-vbr",
        "on",
        "-application",
        "voip",
        "-f",
        "webm",
        str(dst),
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise CompressError("ffmpeg not found in PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise CompressError(f"ffmpeg timed out after {timeout_s}s") from exc
    if completed.returncode != 0:
        stderr_tail = (completed.stderr or "")[-500:].strip()
        raise CompressError(f"ffmpeg exit {completed.returncode}: {stderr_tail}")
    return dst


# Transcription segments compressed audio afterward. Compression itself remains
# a single pass and may still time out for very long recordings.
