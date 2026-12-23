"""Tests for the audio-only yt-dlp download.

``build_audio_ydl_opts`` is a pure function and is tested directly.
``download_audio`` is tested with an injected ``FakeYoutubeDL`` so no test
touches the network, the real yt-dlp library, or a live YouTube request. The
fake can return a canned info dict, raise a canned error, and drop a
pre-written media file into the output directory so the READY/NOT_READY file
scan is exercised end to end.
"""

from __future__ import annotations

import json
import logging
from functools import partial
from io import StringIO
from pathlib import Path

import pytest
from yt_dlp.utils import DownloadError

from tldw.audio import (
    DownloadResult,
    ProbeState,
    build_audio_ydl_opts,
    download_audio,
)
from tldw.cli import _JSONFormatter


class FakeYoutubeDL:
    """Test double for yt_dlp.YoutubeDL. Configurable per test.

    ``write_files`` drops files into the outtmpl directory so the download scan
    finds them exactly where yt-dlp would have written them.
    """

    def __init__(
        self,
        opts: dict[str, object],
        *,
        info: dict[str, object] | None = None,
        error: Exception | None = None,
        write_files: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.opts = opts
        self._info = info
        self._error = error
        self._write_files = write_files

    def __enter__(self) -> FakeYoutubeDL:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def extract_info(self, url: str, download: bool = True) -> dict[str, object]:
        match_filter = self.opts.get("match_filter")
        if callable(match_filter) and match_filter(self._info or {}, incomplete=False):
            return self._info or {}
        # Write any pre-configured files to the outtmpl directory so the
        # download sees them exactly where yt-dlp would have put them.
        if self._write_files:
            dest = Path(str(self.opts["outtmpl"])).parent
            dest.mkdir(parents=True, exist_ok=True)
            for name, content in self._write_files:
                (dest / name).write_text(content, encoding="utf-8")
        if self._error is not None:
            raise self._error
        return self._info or {}


def _fake(
    *,
    info: dict[str, object] | None = None,
    error: Exception | None = None,
    write_files: tuple[tuple[str, str], ...] = (),
) -> partial[FakeYoutubeDL]:
    """Build a ydl_class the download can call with just the opts dict."""
    return partial(FakeYoutubeDL, info=info, error=error, write_files=write_files)


_VIDEO_ID = "abc123"
_SHORT_URL = f"https://youtu.be/{_VIDEO_ID}"
_WATCH_URL = f"https://www.youtube.com/watch?v={_VIDEO_ID}"
# A short URL with no id in the path, used to exercise the empty-id guard.
_ID_LESS_URL = "https://youtu.be/"


# ---------------------------------------------------------------------------
# build_audio_ydl_opts
# ---------------------------------------------------------------------------


def test_build_audio_ydl_opts_default_format_chain(tmp_path: Path) -> None:
    """The format chain prefers webm/m4a audio-only, original language first.

    ``lang`` must lead ``format_sort``. yt-dlp puts user sort fields ahead
    of its defaults, so a leading ``+abr`` picks the smallest track, which
    is often a YouTube auto-dubbed track (French, Telugu, ...) instead of
    the original audio.
    """
    # Arrange
    # tmp_path stands in for the download destination.

    # Act
    opts = build_audio_ydl_opts(tmp_path)

    # Assert
    assert opts["format"] == "bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio"
    assert opts["format_sort"] == ["lang", "+abr", "+size"]


def _audio_format(format_id: str, language: str, preference: int, abr: float) -> dict[str, object]:
    """Build one audio-only format dict shaped like yt-dlp's YouTube output.

    YouTube marks the original track with ``language_preference=10`` and
    auto-dubbed tracks with ``-1``.
    """
    return {
        "format_id": format_id,
        "url": f"https://example.invalid/{format_id}",
        "ext": "webm",
        "vcodec": "none",
        "acodec": "opus",
        "abr": abr,
        "language": language,
        "language_preference": preference,
        "protocol": "https",
    }


def test_build_audio_ydl_opts_selects_original_over_smaller_dub(tmp_path: Path) -> None:
    """The real yt-dlp selector picks the original track, not a smaller dub.

    Regression: with ``format_sort=["+abr", "+size"]`` yt-dlp picked the
    lowest-bitrate auto-dubbed track, so summaries came out in Telugu or
    French. This runs the real selector offline (``download=False``).
    """
    # Arrange
    import yt_dlp

    info = {
        "id": "vid",
        "title": "t",
        "extractor": "youtube",
        "extractor_key": "Youtube",
        "webpage_url": "https://example.invalid",
        "formats": [
            _audio_format("original", "en-US", 10, 50.5),
            _audio_format("dub-fr", "fr-FR", -1, 48.6),
            _audio_format("dub-te", "te", -1, 47.0),
        ],
    }
    opts = build_audio_ydl_opts(tmp_path)

    # Act
    with yt_dlp.YoutubeDL(opts) as ydl:
        result = ydl.process_ie_result(info, download=False)

    # Assert
    assert result["format_id"] == "original"


@pytest.mark.parametrize("live_status", ["is_upcoming", "is_live", "post_live", "was_live"])
def test_match_filter_runs_before_formats_and_download(tmp_path: Path, live_status: str) -> None:
    """Real yt-dlp exposes live metadata to the filter before selecting or downloading formats."""
    # Arrange
    import yt_dlp

    observed: list[tuple[object, bool]] = []

    def reject(info: dict[str, object], *, incomplete: bool = False) -> str:
        """Record the metadata and reject the video with a sentinel reason."""
        observed.append((info.get("live_status"), incomplete))
        return "sentinel rejection"

    def fail_download(*args: object, **kwargs: object) -> None:
        """Prevent any media download if filtering fails."""
        pytest.fail("Media download must not start")

    info = {
        "id": "vid",
        "title": "t",
        "extractor": "youtube",
        "extractor_key": "Youtube",
        "webpage_url": "https://example.invalid",
        "live_status": live_status,
        "formats": [] if live_status in {"is_upcoming", "post_live"} else [
            _audio_format("original", "en-US", 10, 50.5)
        ],
    }
    opts = build_audio_ydl_opts(tmp_path)
    opts["match_filter"] = reject

    # Act
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.process_info = fail_download
        result = ydl.process_ie_result(info, download=True)

    # Assert
    assert result["live_status"] == live_status
    assert observed and observed[0][0] == live_status
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "metadata",
    [
        {"live_status": status}
        for status in ("is_upcoming", "is_live", "post_live", "was_live")
    ]
    + [{"is_live": True}, {"was_live": True}, {"media_type": "livestream"}],
)
def test_download_rejects_live_metadata_before_download(
    tmp_path: Path, metadata: dict[str, object]
) -> None:
    """The real yt-dlp filter rejects live metadata before formats or stale files are used."""
    # Arrange
    import yt_dlp

    info = {
        "id": _VIDEO_ID,
        "title": "t",
        "extractor": "youtube",
        "extractor_key": "Youtube",
        "webpage_url": "https://example.invalid",
        "formats": [],
        **metadata,
    }
    (tmp_path / f"{_VIDEO_ID}.webm").write_text("stale")
    opts = build_audio_ydl_opts(tmp_path)
    original = opts.copy()

    class OfflineYoutubeDL(FakeYoutubeDL):
        """Exercise yt-dlp processing without an extractor or network."""

        def extract_info(self, url: str, download: bool = True) -> dict[str, object]:
            """Process the supplied extractor result offline."""
            with yt_dlp.YoutubeDL(self.opts) as ydl:
                return ydl.process_ie_result(info.copy(), download=download)

    # Act
    result = download_audio(
        _SHORT_URL, opts=opts, ydl_class=OfflineYoutubeDL, dest_dir=tmp_path
    )

    # Assert
    assert result == DownloadResult(ProbeState.SKIPPED_LIVE, None, "live_event_excluded")
    assert opts == original


@pytest.mark.parametrize(
    "include_live,metadata",
    [
        (True, {"live_status": "is_live"}),
        (False, {"live_status": "not_live"}),
        (False, {"live_status": "unknown", "is_live": False}),
    ],
)
def test_download_allows_live_opt_in_and_ordinary_video(
    tmp_path: Path, include_live: bool, metadata: dict[str, object]
) -> None:
    """Opted-in live events and ordinary metadata can produce audio."""
    # Arrange
    opts = build_audio_ydl_opts(tmp_path, include_live=include_live)
    ydl = _fake(info=metadata, write_files=((f"{_VIDEO_ID}.webm", "audio"),))

    # Act
    result = download_audio(_SHORT_URL, opts=opts, ydl_class=ydl, dest_dir=tmp_path)

    # Assert
    assert result.state == ProbeState.READY


def test_live_rejection_is_per_call_and_opts_are_unchanged(tmp_path: Path) -> None:
    """A rejected call does not affect a later call using the same options."""
    # Arrange
    opts = build_audio_ydl_opts(tmp_path)
    original = opts.copy()

    # Act
    rejected = download_audio(
        _SHORT_URL, opts=opts, ydl_class=_fake(info={"is_live": True}), dest_dir=tmp_path
    )
    allowed = download_audio(
        _SHORT_URL,
        opts=opts,
        ydl_class=_fake(write_files=((f"{_VIDEO_ID}.webm", "audio"),)),
        dest_dir=tmp_path,
    )

    # Assert
    assert rejected.state == ProbeState.SKIPPED_LIVE
    assert allowed.state == ProbeState.READY
    assert opts == original


def test_build_audio_ydl_opts_routes_diagnostics_to_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real yt-dlp diagnostics propagate as JSON without console output or chatter."""
    # Arrange
    import yt_dlp

    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(_JSONFormatter())
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [handler])
    monkeypatch.setattr(root, "level", logging.INFO)
    ydl_logger = logging.getLogger("yt_dlp")
    monkeypatch.setattr(ydl_logger, "handlers", [])
    monkeypatch.setattr(ydl_logger, "level", logging.NOTSET)
    monkeypatch.setattr(ydl_logger, "propagate", True)
    monkeypatch.setattr(ydl_logger, "disabled", False)
    opts = build_audio_ydl_opts(tmp_path)

    # Act
    with yt_dlp.YoutubeDL(opts, auto_init=False) as ydl:
        ydl.to_screen("[youtube] Extracting URL")
        ydl.write_debug("debug details")
        ydl.report_warning("[youtube] This live event will begin in 2 days.")
        with pytest.raises(DownloadError, match="No video formats found!"):
            ydl.report_error("[youtube] abc123: No video formats found!")

    # Assert
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == ""
    fields = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [(item["level"], item["logger"], item["msg"]) for item in fields] == [
        ("WARNING", "yt_dlp", "[youtube] This live event will begin in 2 days."),
        ("ERROR", "yt_dlp", "ERROR: [youtube] abc123: No video formats found!"),
    ]
    assert all("\x1b" not in item["msg"] for item in fields)
    assert opts["nocolor"] is True


def test_build_audio_ydl_opts_uses_2026_player_clients(tmp_path: Path) -> None:
    """The client ladder starts with visionos; tv_embedded is gone in 2026."""
    # Arrange
    # Default opts.

    # Act
    opts = build_audio_ydl_opts(tmp_path)

    # Assert
    extractor_args = opts["extractor_args"]
    assert isinstance(extractor_args, dict)
    youtube = extractor_args["youtube"]
    assert isinstance(youtube, dict)
    assert youtube["player_client"] == [
        "visionos",
        "web_safari",
        "tv",
        "mweb",
        "web_embedded",
    ]
    assert "tv_embedded" not in youtube["player_client"]


def test_build_audio_ydl_opts_without_cookies_omits_cookiefile(
    tmp_path: Path,
) -> None:
    """No cookies file means no cookiefile key at all."""
    # Arrange
    # cookies_file defaults to None.

    # Act
    opts = build_audio_ydl_opts(tmp_path)

    # Assert
    assert "cookiefile" not in opts


def test_build_audio_ydl_opts_with_cookies_passes_cookiefile(
    tmp_path: Path,
) -> None:
    """A cookies file is passed through as a string path."""
    # Arrange
    cookies = tmp_path / "cookies.txt"

    # Act
    opts = build_audio_ydl_opts(tmp_path, cookies_file=cookies)

    # Assert
    assert opts["cookiefile"] == str(cookies)


# ---------------------------------------------------------------------------
# download_audio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("url", [_SHORT_URL, _WATCH_URL])
def test_download_audio_returns_ready_when_file_written(
    tmp_path: Path, url: str
) -> None:
    """A landed media file makes the download READY for both URL forms."""
    # Arrange
    dest = tmp_path / "audio"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(
        info={"id": _VIDEO_ID, "ext": "webm"},
        write_files=((f"{_VIDEO_ID}.webm", "binary-ish"),),
    )

    # Act
    result = download_audio(url, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert isinstance(result, DownloadResult)
    assert result.state == ProbeState.READY
    assert result.path is not None
    assert result.path.endswith(f"{_VIDEO_ID}.webm")


@pytest.mark.parametrize("url", [_SHORT_URL, _ID_LESS_URL])
def test_download_audio_returns_not_ready_when_no_file(
    tmp_path: Path, url: str
) -> None:
    """An info dict without a landed file is retryable NOT_READY.

    The id-less URL case proves the empty-video-id guard skips the file scan
    instead of globbing for everything.
    """
    # Arrange
    dest = tmp_path / "audio"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(info={"id": _VIDEO_ID, "ext": "webm"})

    # Act
    result = download_audio(url, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert result.state == ProbeState.NOT_READY
    assert result.path is None


@pytest.mark.parametrize(
    "message",
    [
        "HTTP Error 429: too many requests",
        "HTTP Error 429: Too Many Requests",
        "Too Many Requests",
    ],
)
def test_download_audio_classifies_429_as_rate_limited(
    tmp_path: Path, message: str
) -> None:
    """A 429 download error becomes the transient RATE_LIMITED state."""
    # Arrange
    dest = tmp_path / "audio"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(error=DownloadError(message))

    # Act
    result = download_audio(_SHORT_URL, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert result.state == ProbeState.RATE_LIMITED
    assert result.path is None


@pytest.mark.parametrize(
    ("message", "state", "detail"),
    [
        ("Private video", ProbeState.UNAVAILABLE, "unavailable"),
        ("This video is private", ProbeState.UNAVAILABLE, "unavailable"),
        ("This video has been removed by the uploader", ProbeState.UNAVAILABLE, "unavailable"),
        ("Sign in to confirm you're not a bot", ProbeState.AUTH_REQUIRED, "auth_required"),
        ("Sign in to confirm you’re not a bot", ProbeState.AUTH_REQUIRED, "auth_required"),
    ],
)
def test_download_audio_distinguishes_challenges_from_unavailable(
    tmp_path: Path, message: str, state: ProbeState, detail: str
) -> None:
    """Only explicit privacy and removal errors are permanent."""
    # Arrange
    dest = tmp_path / "audio"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(error=DownloadError(message))

    # Act
    result = download_audio(_SHORT_URL, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert result.state == state
    assert result.path is None
    assert result.detail == detail


@pytest.mark.parametrize(
    "message",
    [
        "unable to download video data: HTTP Error 403: Forbidden",
        "HTTP Error 403",
        "Forbidden",
        "Forbidden - You must be signed in to watch this video",
    ],
)
def test_download_audio_classifies_403_as_forbidden(
    tmp_path: Path, message: str
) -> None:
    """HTTP 403 and bare Forbidden are retryable."""
    # Arrange
    dest = tmp_path / "audio"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(error=DownloadError(message))

    # Act
    result = download_audio(_SHORT_URL, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert result.state == ProbeState.FORBIDDEN
    assert result.path is None
    assert result.detail == "forbidden"


@pytest.mark.parametrize(
    ("stage", "format_fields"),
    [
        ("extract", "format_id=- ext=- protocol=- media_host=-"),
        ("download", "format_id=251 ext=webm protocol=https media_host=media.example.invalid"),
    ],
)
def test_download_audio_logs_sanitized_403(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stage: str,
    format_fields: str,
) -> None:
    """The real yt-dlp download path reports its phase without leaking request details."""
    import yt_dlp

    # Arrange
    media_url = (
        "https://test-user:test-password@media.example.invalid:8443/private-path"
        "?sig=private-token#private-fragment"
    )
    error = f"HTTP Error 403: {media_url} Cookie: private-cookie"
    info = {
        "id": _VIDEO_ID,
        "title": "Fixture",
        "formats": [dict(_audio_format("251", "en-US", 10, 50), url=media_url)],
    }

    def extract(ydl: yt_dlp.YoutubeDL, url: str, download: bool) -> dict[str, object]:
        """Fail extraction or pass offline metadata into real format selection."""
        if stage == "extract":
            ydl.report_error(error)
        return ydl.process_ie_result(info, download=download)

    def fail_transfer(ydl: yt_dlp.YoutubeDL, *args: object) -> None:
        """Fail before any bytes or progress events are produced."""
        ydl.report_error(error)

    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", extract)
    monkeypatch.setattr(yt_dlp.YoutubeDL, "dl", fail_transfer)

    # Act
    result = download_audio(_SHORT_URL, opts=build_audio_ydl_opts(tmp_path), dest_dir=tmp_path)

    # Assert
    assert result == DownloadResult(ProbeState.FORBIDDEN, None, "forbidden")
    assert [
        record.getMessage() for record in caplog.records if record.name == "tldw.audio"
    ] == [f"yt-dlp HTTP 403: video={_VIDEO_ID} stage={stage} {format_fields}"]
    for secret in ("test-user", "test-password", "8443", "private-", "Cookie:"):
        assert secret not in caplog.text


@pytest.mark.parametrize(
    "message",
    [
        "mystery extractor glitch",
        "This video is unavailable",
        "Requested format is not available",
        "Connection terminated",
    ],
)
def test_download_audio_classifies_unknown_as_not_ready(tmp_path: Path, message: str) -> None:
    """An unseen download error is retryable and keeps the raw detail."""
    # Arrange
    dest = tmp_path / "audio"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(error=DownloadError(message))

    # Act
    result = download_audio(_SHORT_URL, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert result.state == ProbeState.NOT_READY
    assert result.path is None
    assert result.detail is not None
    assert result.detail.startswith("unknown:")


def test_download_audio_creates_dest_dir(tmp_path: Path) -> None:
    """A missing destination directory is created before the download runs."""
    # Arrange
    dest = tmp_path / "does" / "not" / "exist"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(info={})

    # Act
    result = download_audio(_SHORT_URL, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert dest.is_dir()
    assert result.state == ProbeState.NOT_READY


def test_download_audio_uses_destination_dir_for_glob(tmp_path: Path) -> None:
    """The landed file is found under the real outtmpl directory."""
    # Arrange
    dest = tmp_path / "nested" / "audio"
    opts = build_audio_ydl_opts(dest)
    ydl = _fake(
        info={"id": _VIDEO_ID, "ext": "m4a"},
        write_files=((f"{_VIDEO_ID}.m4a", "binary-ish"),),
    )

    # Act
    result = download_audio(_SHORT_URL, opts=opts, ydl_class=ydl, dest_dir=dest)

    # Assert
    assert result.state == ProbeState.READY
    assert result.path is not None
    assert Path(result.path).parent == dest
    assert Path(result.path).is_file()
