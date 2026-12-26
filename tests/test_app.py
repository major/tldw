"""Tests for the tldw FastAPI application factory.

These tests pin down both halves of the PubSubHubbub callback. The GET half
answers the hub verification challenge with the challenge echoed as plain text,
and anything malformed returns 404. The POST half accepts a delivery, verifies
the optional HMAC signature, parses the Atom feed, and prints one line per
video. The POST tests are sociable: they drive the real ``feed.parse_atom`` and
the real ``renderer.format_video_line`` and observe stdout, so they exercise the
whole path instead of mocking the parser or the renderer. The legacy allowlist
concurrency test uses two in-process ASGI requests on the same event loop.
Lifespan tests also exercise queue workers with SQLite and a mocked HTTP wire.
An isolated process checks that importing the app does not load the transcription SDK.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac as _hmac
import json
import logging
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import closing
from pathlib import Path
from textwrap import dedent
from urllib.parse import parse_qs

import httpx2
import pytest
from fastapi.testclient import TestClient

from helpers import (
    counting_sleep,
    make_capturing_transport,
    make_channels_file,
    make_settings,
    make_video_entry,
    never_sleep,
    read_titles,
)
from tldw import _version, alerts, worker
from tldw.app import _renewal_loop, create_app, renewal_delay
from tldw.async_queue import AsyncQueueStore
from tldw.audio import DownloadResult
from tldw.config import Settings
from tldw.feed import VideoEntry
from tldw.queue import QueueRecord, QueueStore, TerminalState, open_store


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Build Settings pointing at a channels file that does not exist."""
    return make_settings(tmp_path)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """Yield a TestClient for the application. Uses the context manager so lifespan runs."""
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def test_app_import_does_not_load_openai_sdk() -> None:
    """Import the app in an isolated interpreter without loading the provider SDK."""
    source = Path(__file__).resolve().parents[1] / "src"
    probe = dedent("""\
        import sys
        from pathlib import Path
        import pytest_socket

        pytest_socket.disable_socket()
        source = Path(sys.argv[1])
        sys.path.insert(0, str(source))
        assert "openai" not in sys.modules, "OpenAI was already loaded at startup"

        import tldw.app
        assert Path(tldw.app.__file__).resolve() == source / "tldw" / "app.py"
        assert not any(
            name == "openai" or name.startswith("openai.") for name in sys.modules
        ), "app import loaded the OpenAI SDK"
        """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(source)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_get_subscribe_challenge_echoed(client: TestClient) -> None:
    """A subscribe challenge is echoed exactly as plain text with status 200."""
    # Arrange
    params = {"hub.mode": "subscribe", "hub.challenge": "abc123"}

    # Act
    response = client.get("/pubsub/callback", params=params)

    # Assert
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "abc123"


def test_get_unsubscribe_challenge_echoed(client: TestClient) -> None:
    """An unsubscribe challenge is echoed exactly as plain text with status 200."""
    # Arrange
    params = {"hub.mode": "unsubscribe", "hub.challenge": "abc123"}

    # Act
    response = client.get("/pubsub/callback", params=params)

    # Assert
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "abc123"


def test_get_missing_challenge_returns_404(client: TestClient) -> None:
    """A subscribe request without a challenge is not a verification, so 404."""
    # Arrange
    params = {"hub.mode": "subscribe"}

    # Act
    response = client.get("/pubsub/callback", params=params)

    # Assert
    assert response.status_code == 404


def test_get_missing_mode_returns_404(client: TestClient) -> None:
    """A challenge without a mode is not a verification, so 404."""
    # Arrange
    params = {"hub.challenge": "abc123"}

    # Act
    response = client.get("/pubsub/callback", params=params)

    # Assert
    assert response.status_code == 404


def test_get_unknown_mode_returns_404(client: TestClient) -> None:
    """An unknown mode is rejected even when a challenge is present."""
    # Arrange
    params = {"hub.mode": "banana", "hub.challenge": "abc123"}

    # Act
    response = client.get("/pubsub/callback", params=params)

    # Assert
    assert response.status_code == 404


def test_get_extra_query_params_are_ignored(client: TestClient) -> None:
    """Topic and lease params do not change the verification response."""
    # Arrange
    params = {
        "hub.mode": "subscribe",
        "hub.challenge": "abc123",
        "hub.topic": (
            "https://www.youtube.com/xml/feeds/videos.xml"
            "?channel_id=UC_x5XG1OV2P6uZZ5FSM9Ttw"
        ),
        "hub.lease_seconds": "432000",
    }

    # Act
    response = client.get("/pubsub/callback", params=params)

    # Assert
    assert response.status_code == 200
    assert response.text == "abc123"


def test_get_no_params_returns_404(client: TestClient) -> None:
    """A bare GET without any query string is not a verification, so 404."""
    # Arrange
    # No params are sent.

    # Act
    response = client.get("/pubsub/callback")

    # Assert
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# /version endpoint and startup banner.
#
# The endpoint and the banner both read the module-level constants in
# tldw._version, which are captured at import time. Tests monkeypatch those
# constants so the test does not depend on the value of TLDW_GIT_SHA in the
# developer's shell.
# ---------------------------------------------------------------------------


def test_version_returns_build_identity(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The endpoint reports the git sha, build time, and start time."""
    # Arrange
    monkeypatch.setattr(_version, "GIT_SHA", "abc1234")
    monkeypatch.setattr(_version, "BUILD_TIME", "2026-10-07T10:35:00+00:00")
    monkeypatch.setattr(_version, "STARTED_AT", "2026-10-07T10:36:00+00:00")

    # Act
    response = client.get("/version")

    # Assert
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "git_sha": "abc1234",
        "build_time": "2026-10-07T10:35:00+00:00",
        "started_at": "2026-10-07T10:36:00+00:00",
    }


def test_log_banner_emits_one_info_line(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The banner logs the build identity in a single INFO line."""
    # Arrange
    monkeypatch.setattr(_version, "GIT_SHA", "deadbeef")
    monkeypatch.setattr(_version, "BUILD_TIME", "2026-10-07T10:35:00+00:00")
    monkeypatch.setattr(_version, "STARTED_AT", "2026-10-07T10:36:00+00:00")
    logger = logging.getLogger("tldw.test_banner")

    # Act
    with caplog.at_level(logging.INFO, logger="tldw.test_banner"):
        _version.log_banner(logger)

    # Assert
    info_records = [record for record in caplog.records if record.levelno == logging.INFO]
    assert len(info_records) == 1
    record = info_records[0]
    assert "deadbeef" in record.getMessage()
    assert "2026-10-07T10:35:00+00:00" in record.getMessage()
    assert "2026-10-07T10:36:00+00:00" in record.getMessage()


# ---------------------------------------------------------------------------
# POST delivery fixtures and tests.
#
# These are sociable: the request flows through the real feed.parse_atom and
# the real renderer.format_video_line and the handler prints to stdout. The
# tests assert on the captured stdout, so they pin the whole pipeline rather
# than a mocked seam.
# ---------------------------------------------------------------------------

_HMAC_SECRET = "topsecret"


def _sign(body: bytes, secret: str = _HMAC_SECRET) -> str:
    """Return the ``sha1=`` HMAC header value the hub would send for ``body``."""
    return "sha1=" + _hmac.new(secret.encode("utf-8"), body, hashlib.sha1).hexdigest()


@pytest.fixture
def settings_with_secret(tmp_path: Path) -> Settings:
    """Settings configured with an HMAC secret."""
    return make_settings(tmp_path, hub_secret=_HMAC_SECRET)


@pytest.fixture
def settings_without_secret(tmp_path: Path) -> Settings:
    """Settings with hub_secret=None (the default)."""
    return make_settings(tmp_path)


@pytest.fixture
def client_with_secret(settings_with_secret: Settings) -> Iterator[TestClient]:
    """Yield a TestClient whose app requires an HMAC signature."""
    with TestClient(create_app(settings_with_secret)) as c:
        yield c


@pytest.fixture
def client_without_secret(settings_without_secret: Settings) -> Iterator[TestClient]:
    """Yield a TestClient whose app accepts unsigned deliveries."""
    with TestClient(create_app(settings_without_secret)) as c:
        yield c


def test_post_signed_multi_entry_prints_each_video(
    client_with_secret: TestClient,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A signed two-entry feed prints one rendered line per entry and returns 200."""
    # Arrange
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    # Act
    response = client_with_secret.post(
        "/pubsub/callback", content=multi_entry_payload, headers=headers
    )

    # Assert
    out = capsys.readouterr().out
    assert response.status_code == 200
    assert "Fixture Video One" in out
    assert "Fixture Video Two" in out
    assert "[YouTube] Fixture Channel:" in out


def test_post_signed_real_payload_prints_first_video(
    client_with_secret: TestClient,
    real_atom_payload: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The captured real feed parses and renders end to end after signing."""
    # Arrange
    headers = {"X-Hub-Signature": _sign(real_atom_payload)}

    # Act
    response = client_with_secret.post(
        "/pubsub/callback", content=real_atom_payload, headers=headers
    )

    # Assert
    out = capsys.readouterr().out
    assert response.status_code == 200
    assert "Google for Developers" in out
    assert "lTQHImoeuEY" in out


def test_post_unsigned_with_secret_returns_403_and_prints_nothing(
    client_with_secret: TestClient,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A secret is configured but no signature is sent, so the delivery is rejected."""
    # Arrange
    # No X-Hub-Signature header is sent.

    # Act
    with caplog.at_level(logging.WARNING):
        response = client_with_secret.post(
            "/pubsub/callback", content=multi_entry_payload
        )

    # Assert
    assert response.status_code == 403
    assert capsys.readouterr().out == ""
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_post_wrong_signature_with_secret_returns_403(
    client_with_secret: TestClient,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A signature that does not match the body is rejected without printing."""
    # Arrange
    headers = {"X-Hub-Signature": "sha1=" + "deadbeef" * 5}

    # Act
    with caplog.at_level(logging.WARNING):
        response = client_with_secret.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )

    # Assert
    assert response.status_code == 403
    assert capsys.readouterr().out == ""
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_post_unsigned_without_secret_prints_lines(
    client_without_secret: TestClient,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without a configured secret an unsigned delivery is still processed."""
    # Arrange
    # No secret and no signature: the operator opted out of HMAC checking.

    # Act
    response = client_without_secret.post(
        "/pubsub/callback", content=multi_entry_payload
    )

    # Assert
    assert response.status_code == 200
    assert "Fixture Video One" in capsys.readouterr().out


def test_post_malformed_xml_returns_200_and_logs(
    client_with_secret: TestClient,
    malformed_atom_payload: bytes,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Malformed XML is logged and answered 200 so the hub does not retry forever."""
    # Arrange
    headers = {"X-Hub-Signature": _sign(malformed_atom_payload)}

    # Act
    with caplog.at_level(logging.WARNING):
        response = client_with_secret.post(
            "/pubsub/callback", content=malformed_atom_payload, headers=headers
        )

    # Assert
    assert response.status_code == 200
    assert any(
        record.levelno == logging.WARNING and "parse" in record.getMessage().lower()
        for record in caplog.records
    )


def test_post_empty_feed_returns_200_and_prints_nothing(
    client_with_secret: TestClient,
    empty_atom_envelope: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A signed feed with no entries is accepted and prints nothing."""
    # Arrange
    headers = {"X-Hub-Signature": _sign(empty_atom_envelope)}

    # Act
    response = client_with_secret.post(
        "/pubsub/callback", content=empty_atom_envelope, headers=headers
    )

    # Assert
    assert response.status_code == 200
    assert capsys.readouterr().out == ""


def test_post_signature_with_wrong_prefix_is_rejected(
    client_with_secret: TestClient,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A signature with a non-sha1 algorithm prefix is treated as missing."""
    # Arrange
    headers = {"X-Hub-Signature": "md5=" + "deadbeef" * 5}

    # Act
    with caplog.at_level(logging.WARNING):
        response = client_with_secret.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )

    # Assert
    assert response.status_code == 403
    assert capsys.readouterr().out == ""
    assert any(record.levelno == logging.WARNING for record in caplog.records)


# ---------------------------------------------------------------------------
# Lifespan subscription fixtures and tests.
#
# The lifespan runs the real hub.subscribe at startup. The transport is the
# only seam: tests hand create_app a MockTransport whose handler records the
# wire requests. The assertions read the captured request bodies, so the tests
# pin the actual form the hub would receive instead of a mocked subscribe call.
# ---------------------------------------------------------------------------

_CHANNEL_1 = "UC_FIXTUREAAAAAAAAAAAAA1"
_CHANNEL_2 = "UC_FIXTUREAAAAAAAAAAAAA2"
_TOPIC_1 = f"https://www.youtube.com/xml/feeds/videos.xml?channel_id={_CHANNEL_1}"
_TOPIC_2 = f"https://www.youtube.com/xml/feeds/videos.xml?channel_id={_CHANNEL_2}"


@pytest.fixture
def settings_with_channels(tmp_path: Path) -> Settings:
    """Settings with a callback URL, two channels, and an HMAC secret."""
    channels_file = make_channels_file(tmp_path, [_CHANNEL_1, _CHANNEL_2])
    return make_settings(
        tmp_path, channel_ids_file=channels_file, hub_secret="topsecret"
    )


@pytest.fixture
def settings_without_callback(tmp_path: Path) -> Settings:
    """Settings with channels but no callback URL."""
    channels_file = make_channels_file(tmp_path, [_CHANNEL_1, _CHANNEL_2])
    return make_settings(
        tmp_path,
        channel_ids_file=channels_file,
        hub_secret=None,
        callback_url=None,
    )


@pytest.fixture
def empty_channels_file(tmp_path: Path) -> Path:
    """A YAML channel file with an empty channels list."""
    return make_channels_file(tmp_path, [])


@pytest.fixture
def settings_empty_channels(tmp_path: Path, empty_channels_file: Path) -> Settings:
    """Settings with a callback URL but an empty channel list."""
    return make_settings(tmp_path, channel_ids_file=empty_channels_file)


@pytest.fixture
def captured_hub_requests() -> list[httpx2.Request]:
    """Mutable list the MockTransport handler appends to."""
    return []


async def _drive_renewal_loop(
    settings: Settings,
    *,
    sleep: Callable[[float], Awaitable[None]],
    captured: list[httpx2.Request],
    responses: list[httpx2.Response] | None = None,
) -> None:
    """Build an app + MockTransport client, run the renewal loop, close the client."""
    app = create_app(settings)
    transport = make_capturing_transport(
        captured, responses=responses, default_status=202
    )
    async with httpx2.AsyncClient(transport=transport) as client:
        await _renewal_loop(app, client, sleep=sleep)


def test_lifespan_subscribes_to_every_resolved_channel(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """Startup POSTs one subscribe per resolved channel with the right topic."""
    # Arrange
    transport = make_capturing_transport(
        captured_hub_requests, default_status=202
    )
    app = create_app(settings_with_channels, transport=transport)

    # Act
    with TestClient(app):
        pass

    # Assert
    assert len(captured_hub_requests) == 2
    topics = set()
    for request in captured_hub_requests:
        assert request.method == "POST"
        assert request.url.host == "pubsubhubbub.appspot.com"
        assert request.url.path == "/subscribe"
        form = parse_qs(request.content.decode("utf-8"))
        topics.add(form["hub.topic"][0])
    assert topics == {_TOPIC_1, _TOPIC_2}


def test_lifespan_includes_hub_secret_in_body_when_configured(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """A configured hub secret is sent as hub.secret in every subscribe body."""
    # Arrange
    transport = make_capturing_transport(
        captured_hub_requests, default_status=202
    )
    app = create_app(settings_with_channels, transport=transport)

    # Act
    with TestClient(app):
        pass

    # Assert
    assert len(captured_hub_requests) == 2
    for request in captured_hub_requests:
        form = parse_qs(request.content.decode("utf-8"))
        assert form["hub.secret"][0] == "topsecret"


def test_lifespan_skips_subscribe_when_callback_url_is_missing(
    settings_without_callback: Settings,
    captured_hub_requests: list[httpx2.Request],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without a callback URL no subscribe is sent and the reason is logged."""
    # Arrange
    transport = make_capturing_transport(
        captured_hub_requests, default_status=202
    )
    app = create_app(settings_without_callback, transport=transport)

    # Act
    with caplog.at_level(logging.INFO):
        with TestClient(app):
            pass

    # Assert
    assert captured_hub_requests == []
    assert any(
        record.levelno == logging.INFO and "TLDW_CALLBACK_URL" in record.getMessage()
        for record in caplog.records
    )


def test_lifespan_skips_subscribe_when_no_channels_resolve(
    settings_empty_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An empty channel list sends no subscribe and logs that none resolved."""
    # Arrange
    transport = make_capturing_transport(
        captured_hub_requests, default_status=202
    )
    app = create_app(settings_empty_channels, transport=transport)

    # Act
    with caplog.at_level(logging.INFO):
        with TestClient(app):
            pass

    # Assert
    assert captured_hub_requests == []
    assert any(
        record.levelno == logging.INFO and "no channel ids" in record.getMessage()
        for record in caplog.records
    )


def test_lifespan_closes_http_client_on_shutdown(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """The lifespan closes the shared HTTP client when the app shuts down."""
    # Arrange
    transport = make_capturing_transport(
        captured_hub_requests, default_status=202
    )
    app = create_app(settings_with_channels, transport=transport)

    # Act
    with TestClient(app) as client:
        pass

    # Assert
    assert app.state.http_client.is_closed is True
    assert client is not None


def test_lifespan_passes_default_hub_url(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """The default hub URL points at the public hub, not a local mock."""
    # Arrange
    transport = make_capturing_transport(
        captured_hub_requests, default_status=202
    )
    app = create_app(settings_with_channels, transport=transport)

    # Act
    with TestClient(app):
        pass

    # Assert
    assert len(captured_hub_requests) == 2
    for request in captured_hub_requests:
        assert request.url.host == "pubsubhubbub.appspot.com"
        assert request.url.host != "localhost"


def test_lifespan_continues_when_hub_returns_non_2xx(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-2xx subscribe logs a warning for that channel and the loop continues."""
    # Arrange
    def hub_response(request: httpx2.Request) -> httpx2.Response:
        """Reject the second channel's topic regardless of request order."""
        captured_hub_requests.append(request)
        form = parse_qs(request.content.decode("utf-8"))
        if form["hub.topic"] == [_TOPIC_2]:
            return httpx2.Response(400, text="bad topic")
        return httpx2.Response(202)

    app = create_app(
        settings_with_channels, transport=httpx2.MockTransport(hub_response)
    )

    # Act
    with caplog.at_level(logging.WARNING):
        with TestClient(app):
            pass

    # Assert
    assert len(captured_hub_requests) == 2
    assert any(
        record.levelno == logging.WARNING and _CHANNEL_2 in record.getMessage()
        for record in caplog.records
    )


# ---------------------------------------------------------------------------
# Renewal loop fixtures and tests.
#
# The renewal loop is exercised end to end: the real _renewal_loop calls the
# real hub.subscribe against a MockTransport. The only seam is the sleep
# callable, which lets tests advance the clock without waiting on the real
# multi-day lease. subscribe is never monkeypatched.
# ---------------------------------------------------------------------------


def test_renewal_delay_uses_default_fraction() -> None:
    """renewal_delay returns 80% of the lease by default and honors an override."""
    # Arrange
    five_day_lease = 432000

    # Act
    default_delay = renewal_delay(five_day_lease)
    half_delay = renewal_delay(100, 0.5)
    full_delay = renewal_delay(100, 1.0)

    # Assert
    assert default_delay == 345600.0
    assert half_delay == 50.0
    assert full_delay == 100.0


async def test_renewal_loop_skips_when_callback_url_missing(
    settings_without_callback: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """A missing callback URL makes the renewal loop return without sleeping or posting."""
    # Arrange
    # never_sleep raises if the loop sleeps when it should have returned early.

    # Act
    await _drive_renewal_loop(
        settings_without_callback,
        sleep=never_sleep,
        captured=captured_hub_requests,
    )

    # Assert
    assert captured_hub_requests == []


async def test_renewal_loop_skips_when_no_channels_resolve(
    settings_empty_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """An empty channel list makes the renewal loop return without sleeping or posting."""
    # Arrange
    # never_sleep raises if the loop sleeps when it should have returned early.

    # Act
    await _drive_renewal_loop(
        settings_empty_channels,
        sleep=never_sleep,
        captured=captured_hub_requests,
    )

    # Assert
    assert captured_hub_requests == []


async def test_renewal_loop_sleeps_then_resubscribes(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """One renewal cycle sleeps once, then re-subscribes every resolved channel."""
    # Arrange
    delays: list[float] = []
    sleep = counting_sleep(delays, cancel_after=2)

    # Act
    with pytest.raises(asyncio.CancelledError):
        await _drive_renewal_loop(
            settings_with_channels,
            sleep=sleep,
            captured=captured_hub_requests,
        )

    # Assert
    assert len(captured_hub_requests) == 2
    assert delays == [renewal_delay(432000), renewal_delay(432000)]
    topics = set()
    for request in captured_hub_requests:
        assert request.method == "POST"
        form = parse_qs(request.content.decode("utf-8"))
        assert form["hub.mode"] == ["subscribe"]
        topics.add(form["hub.topic"][0])
    assert topics == {_TOPIC_1, _TOPIC_2}


async def test_renewal_loop_logs_warning_on_non_2xx_renewal(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-2xx renewal logs a warning naming the channel and continues the loop."""
    # Arrange
    # The renewal loop is driven directly, so no startup subscribe consumes a
    # response: both responses are for the two renewal POSTs.
    responses = [httpx2.Response(400, text="bad"), httpx2.Response(400, text="bad")]
    delays: list[float] = []
    sleep = counting_sleep(delays, cancel_after=2)

    # Act
    with caplog.at_level(logging.WARNING):
        with pytest.raises(asyncio.CancelledError):
            await _drive_renewal_loop(
                settings_with_channels,
                sleep=sleep,
                captured=captured_hub_requests,
                responses=responses,
            )

    # Assert
    assert len(captured_hub_requests) == 2
    assert any(
        record.levelno == logging.WARNING
        and "renewal" in record.getMessage().lower()
        and (_CHANNEL_1 in record.getMessage() or _CHANNEL_2 in record.getMessage())
        for record in caplog.records
    )


def test_lifespan_cancels_renewal_task_on_shutdown(
    settings_with_channels: Settings,
    captured_hub_requests: list[httpx2.Request],
) -> None:
    """The lifespan starts a renewal task and cancels it on shutdown."""
    # Arrange
    transport = make_capturing_transport(
        captured_hub_requests, default_status=202
    )
    app = create_app(settings_with_channels, transport=transport)

    # Act
    with TestClient(app):
        # Assert (while the lifespan is running)
        assert hasattr(app.state, "renewal_task")
        assert isinstance(app.state.renewal_task, asyncio.Task)
        assert app.state.renewal_task.done() is False

    # Assert (after shutdown)
    assert app.state.renewal_task.cancelled() is True


# ---------------------------------------------------------------------------
# Transcript pipeline wiring: queue store, worker task, notify enqueue, /queue.
#
# These tests use a real lifespan through TestClient so the startup and
# shutdown ordering is exercised end to end. The queue and transcript paths
# live under tmp_path so nothing is written into the repository.
# ---------------------------------------------------------------------------


def test_lifespan_opens_queue_store(tmp_path: Path) -> None:
    """The lifespan opens the queue store and the database file exists."""
    # Arrange
    settings = make_settings(tmp_path)
    app = create_app(settings)

    # Act
    with TestClient(app):
        # Assert (while running)
        assert app.state.queue is not None

    # Assert
    assert settings.queue_file.exists()


def test_lifespan_creates_transcript_dir(tmp_path: Path) -> None:
    """The lifespan creates the transcript directory at startup."""
    # Arrange
    transcript_dir = tmp_path / "tx"
    settings = make_settings(tmp_path, transcript_dir=transcript_dir)
    app = create_app(settings)

    # Act
    with TestClient(app):
        # Assert (while running)
        assert transcript_dir.is_dir()

    # Assert
    assert transcript_dir.is_dir()


def test_lifespan_starts_transcript_task(tmp_path: Path) -> None:
    """A configured webhook and queue start the transcript worker task."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    app = create_app(settings)

    # Act
    with TestClient(app):
        # Assert (while the lifespan is running)
        assert isinstance(app.state.transcript_task, asyncio.Task)
        assert app.state.transcript_task.done() is False


# Syntactically valid Discord user ID for the mock requests.
_ALERT_USER_ID = "123456789012345678"

# Test-only Discord destination handled by MockTransport in delivery tests.
_ALERT_WEBHOOK = "https://discord.test/api/webhooks/alerts/token"


def _queue_video_failure(store: QueueStore) -> None:
    """Seed a terminal download failure with an unsent alert in SQLite."""
    assert store.enqueue(make_video_entry("failed-video"))
    store.mark_terminal(
        "failed-video",
        TerminalState.GIVE_UP_AUDIO,
        failure_alert=("download", "Download unavailable."),
    )
    assert store.next_failure_alert() is not None


async def _wait_for_alert_acknowledgement(store: AsyncQueueStore) -> None:
    """Wait for the sender to persist the Discord acknowledgement."""
    async with asyncio.timeout(2):
        while await store.run(QueueStore.next_failure_alert) is not None:
            await asyncio.sleep(0.01)


async def test_lifespan_delivers_alert_while_video_worker_waits_for_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An alert queued during a stuck download is sent before it returns."""
    settings = make_settings(
        tmp_path,
        callback_url=None,
        discord_webhook_url=_ALERT_WEBHOOK,
        discord_alert_user_id=_ALERT_USER_ID,
        openai_api_key="sk-test",
        audio_dir=tmp_path / "audio",
    )
    with closing(open_store(settings.queue_file)) as store:
        assert store.enqueue(make_video_entry("waiting-video"))
    download_started = asyncio.Event()
    download_finished = asyncio.Event()

    async def hold_download(_url: str, **_kwargs: object) -> DownloadResult:
        """Hold the real worker at its external audio download boundary."""
        download_started.set()
        try:
            return await asyncio.Future[DownloadResult]()
        finally:
            download_finished.set()

    monkeypatch.setattr(worker, "audio_download", hold_download)
    monkeypatch.setattr(alerts, "ALERT_POLL_SECONDS", 0.01)
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(requests, default_status=204)
    app = create_app(settings, transport=transport)

    async with app.router.lifespan_context(app):
        await asyncio.wait_for(download_started.wait(), timeout=2)
        store = app.state.queue
        await store.run(_queue_video_failure)
        await _wait_for_alert_acknowledgement(store)

        assert not download_finished.is_set()
        assert (await store.run(QueueStore.counts))["pending"] == 1
        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == f"{_ALERT_WEBHOOK}?wait=true"
        payload = json.loads(request.content)
        assert payload["content"].startswith(f"<@{_ALERT_USER_ID}> ")
        assert "URL: https://www.youtube.com/watch?v=failed-video" in payload["content"]
        assert "Reason: Download unavailable." in payload["content"]


@pytest.mark.parametrize("missing", ["alert-id", "destination", "queue"])
def test_lifespan_skips_alert_task_without_requirements(
    tmp_path: Path, missing: str
) -> None:
    """Each missing alert prerequisite independently prevents task startup."""
    queue_file = tmp_path / "queue.sqlite3"
    if missing == "queue":
        blocking_file = tmp_path / "not-a-directory"
        blocking_file.touch()
        queue_file = blocking_file / queue_file.name
    settings = make_settings(
        tmp_path,
        callback_url=None,
        discord_alert_user_id=None if missing == "alert-id" else _ALERT_USER_ID,
        discord_webhook_url=None if missing == "destination" else _ALERT_WEBHOOK,
        openai_api_key=None,
        queue_file=queue_file,
    )
    app = create_app(settings)

    with TestClient(app):
        assert (app.state.queue is None) == (missing == "queue")
        assert app.state.alert_task is None


async def test_lifespan_awaits_cancelled_alert_before_closing_resources(
    tmp_path: Path,
) -> None:
    """An in-flight Discord request unwinds with both resources still open."""
    settings = make_settings(
        tmp_path,
        callback_url=None,
        discord_alert_user_id=_ALERT_USER_ID,
        discord_webhook_url=_ALERT_WEBHOOK,
        openai_api_key=None,
    )
    with closing(open_store(settings.queue_file)) as store:
        _queue_video_failure(store)
    request_started = asyncio.Event()
    request_cleaned_up = asyncio.Event()

    async def hold_alert(_request: httpx2.Request) -> httpx2.Response:
        """Hold delivery until shutdown, then check its resources during cleanup."""
        request_started.set()
        try:
            return await asyncio.Future[httpx2.Response]()
        finally:
            # A mere cancel() must not let the lifespan race past async cleanup.
            await asyncio.sleep(0)
            assert not app.state.http_client.is_closed
            assert await app.state.queue.run(QueueStore.next_failure_alert) is not None
            request_cleaned_up.set()

    app = create_app(settings, transport=httpx2.MockTransport(hold_alert))
    async with app.router.lifespan_context(app):
        task = app.state.alert_task
        assert isinstance(task, asyncio.Task)
        await asyncio.wait_for(request_started.wait(), timeout=2)
        assert not task.done()

    assert task.cancelled()
    assert request_cleaned_up.is_set()
    assert app.state.http_client.is_closed
    with pytest.raises(RuntimeError, match="queue store is closed"):
        await app.state.queue.run(QueueStore.next_failure_alert)
    with closing(open_store(settings.queue_file)) as store:
        alert = store.next_failure_alert()
        assert alert is not None and alert.video_id == "failed-video"


async def test_lifespan_drains_startup_alert_without_openai_key(tmp_path: Path) -> None:
    """Without an OpenAI key, the video worker exits but startup alerts drain."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url=_ALERT_WEBHOOK,
        discord_alert_user_id=_ALERT_USER_ID,
        openai_api_key=None,
        callback_url=None,
        audio_dir=tmp_path / "audio",
    )
    with closing(open_store(settings.queue_file)) as store:
        _queue_video_failure(store)
    requests: list[httpx2.Request] = []
    transport = make_capturing_transport(requests, default_status=204)
    app = create_app(settings, transport=transport)

    # Act
    async with app.router.lifespan_context(app):
        task = app.state.transcript_task
        assert isinstance(task, asyncio.Task)
        await asyncio.wait_for(task, timeout=2)
        await _wait_for_alert_acknowledgement(app.state.queue)

        # Assert
        assert task.done()
        assert not task.cancelled()
        assert not settings.audio_dir.exists()
        assert len(requests) == 1
        assert "Stage: download" in json.loads(requests[0].content)["content"]


def test_lifespan_skips_transcript_task_without_webhook(tmp_path: Path) -> None:
    """Without a webhook URL there is nothing to send, so no worker task."""
    # Arrange
    settings = make_settings(tmp_path, discord_webhook_url=None)
    app = create_app(settings)

    # Act
    with TestClient(app):
        # Assert
        assert app.state.transcript_task is None


def test_lifespan_cancels_transcript_task_on_shutdown(tmp_path: Path) -> None:
    """The lifespan cancels the transcript worker task on shutdown."""
    # Arrange
    settings = make_settings(
        tmp_path,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        audio_dir=tmp_path / "audio",
        openai_api_key="sk-test",
    )
    app = create_app(settings)

    # Act
    with TestClient(app):
        assert app.state.transcript_task is not None

    # Assert
    assert app.state.transcript_task.cancelled() is True


async def test_lifespan_closes_queue_on_shutdown(tmp_path: Path) -> None:
    """The lifespan closes the queue store on shutdown."""
    app = create_app(make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        store = app.state.queue
        assert await store.run(QueueStore.counts) == {"pending": 0}

    with pytest.raises(RuntimeError, match="queue store is closed"):
        await store.run(QueueStore.enqueue, make_video_entry())


def test_lifespan_survives_queue_store_open_failure(
    tmp_path: Path,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A queue that fails to open leaves the app running and never 500s."""
    # Arrange: a regular file where the queue's parent directory should be
    # makes open_store raise during startup.
    blocking_file = tmp_path / "blocking-file"
    blocking_file.write_text("not a directory", encoding="utf-8")
    settings = make_settings(
        tmp_path, queue_file=blocking_file / "queue.sqlite3"
    )
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    # Act
    with TestClient(app) as client:
        # Assert: startup swallowed the open failure and kept a safe sentinel.
        assert app.state.queue is None
        post = client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )
        queue_response = client.get("/queue")

    # Assert
    assert post.status_code == 200
    assert "Fixture Video One" in capsys.readouterr().out
    assert queue_response.status_code == 503
    assert app.state.queue is None


def test_notify_enqueues_entries_into_queue_store(
    tmp_path: Path,
    multi_entry_payload: bytes,
) -> None:
    """A signed delivery enqueues every entry into the queue store."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    # Act
    with TestClient(app) as client:
        response = client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )

    # Assert
    assert response.status_code == 200
    store = open_store(settings.queue_file)
    try:
        assert store.counts() == {"pending": 2}
    finally:
        store.close()
    assert read_titles(settings.queue_file) == {
        "Fixture Video One",
        "Fixture Video Two",
    }


async def test_slow_delivery_awaits_queue_without_blocking_version(
    tmp_path: Path, multi_entry_payload: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unrelated request can finish while the delivery waits for its batch."""
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    loop = asyncio.get_running_loop()
    enqueue_started = asyncio.Event()
    release_enqueue = threading.Event()
    original_enqueue = QueueStore.enqueue_many

    def hold_enqueue(
        store: QueueStore,
        entries: Iterable[tuple[VideoEntry, str]],
        *,
        delay_seconds: float,
    ) -> list[bool]:
        """Hold a real enqueue until the test lets the SQLite thread proceed."""
        loop.call_soon_threadsafe(enqueue_started.set)
        if not release_enqueue.wait(timeout=5):
            raise TimeoutError("enqueue was not released")
        return original_enqueue(store, entries, delay_seconds=delay_seconds)

    monkeypatch.setattr(QueueStore, "enqueue_many", hold_enqueue)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
        asyncio.TaskGroup() as requests,
    ):
        delivery = requests.create_task(client.post(
            "/pubsub/callback",
            content=multi_entry_payload,
            headers={"X-Hub-Signature": _sign(multi_entry_payload)},
        ))
        try:
            async with asyncio.timeout(2):
                await enqueue_started.wait()
                version = await client.get("/version")
            assert version.status_code == 200
            assert not delivery.done()
            assert not app.state.transcript_wakeup.is_set()
        finally:
            release_enqueue.set()

        assert (await delivery).status_code == 200
        assert app.state.transcript_wakeup.is_set()
        assert (await client.get("/queue")).json() == {"pending": 2}


@pytest.mark.parametrize("trigger", ["idle", "going-idle", "poll"])
async def test_idle_transcript_worker_picks_up_new_work(
    tmp_path: Path,
    multi_entry_payload: bytes,
    monkeypatch: pytest.MonkeyPatch,
    trigger: str,
) -> None:
    """Drain after a wakeup during idle, a pre-set wakeup, or a fallback poll."""
    settings = make_settings(
        tmp_path,
        hub_secret=_HMAC_SECRET,
        discord_webhook_url="https://discord.com/api/webhooks/x/y",
        openai_api_key="sk-test",
        audio_dir=tmp_path / "audio",
        audio_download_delay_seconds=0,
    )
    app = create_app(settings)
    waiting_for_work = asyncio.Event()
    allow_idle = asyncio.Event()
    processed: asyncio.Queue[str] = asyncio.Queue()

    async def process_record(record: QueueRecord, *args: object, **kwargs: object) -> None:
        """Observe the row selected by the real worker without doing media I/O."""
        processed.put_nowait(record.video_id)

    monkeypatch.setattr(worker, "_process_record_audio", process_record)

    if trigger == "poll":
        monkeypatch.setattr(worker, "DEFAULT_EMPTY_QUEUE_SLEEP", 0)

    async with app.router.lifespan_context(app):
        wakeup = app.state.transcript_wakeup
        original_wait = wakeup.wait

        async def observe_wait() -> bool:
            """For going-idle, allow the signal before the Event registers a waiter."""
            waiting_for_work.set()
            if trigger == "going-idle":
                await allow_idle.wait()
            return await original_wait()

        monkeypatch.setattr(wakeup, "wait", observe_wait)
        await asyncio.wait_for(waiting_for_work.wait(), timeout=2)
        if trigger == "poll":
            # A separate writer cannot set the app's event.
            store = open_store(settings.queue_file)
            try:
                assert store.enqueue(make_video_entry("persisted"))
            finally:
                store.close()
            expected = {"persisted"}
        else:
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                response = await client.post(
                    "/pubsub/callback",
                    content=multi_entry_payload,
                    headers={"X-Hub-Signature": _sign(multi_entry_payload)},
                )
            assert response.status_code == 200
            expected = {"v_Fixture1AAAAA", "v_Fixture2AAAAA"}
        allow_idle.set()
        assert await asyncio.wait_for(processed.get(), timeout=2) in expected
        task = app.state.transcript_task

    assert task.cancelled()


def test_notify_duplicate_delivery_enqueues_once(
    tmp_path: Path,
    multi_entry_payload: bytes,
) -> None:
    """A duplicate delivery neither adds rows nor signals the worker again."""
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    with TestClient(app) as client:
        client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )
        assert app.state.transcript_wakeup.is_set()
        app.state.transcript_wakeup.clear()
        client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )
        assert not app.state.transcript_wakeup.is_set()

    store = open_store(settings.queue_file)
    try:
        assert store.counts() == {"pending": 2}
    finally:
        store.close()


def test_notify_enqueue_failure_still_returns_200(
    tmp_path: Path,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failure on the second entry rolls back both, but still gets a 200."""
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    with TestClient(app) as client:
        with closing(sqlite3.connect(settings.queue_file)) as conn, conn:
            conn.execute(
                "CREATE TRIGGER reject_second BEFORE INSERT ON videos "
                "WHEN NEW.video_id = 'v_Fixture2AAAAA' "
                "BEGIN SELECT RAISE(ABORT, 'second insert failed'); END"
            )
        with caplog.at_level(logging.ERROR):
            response = client.post(
                "/pubsub/callback", content=multi_entry_payload, headers=headers
            )
        assert not app.state.transcript_wakeup.is_set()
        assert client.get("/queue").json() == {"pending": 0}

    assert response.status_code == 200
    out = capsys.readouterr().out
    assert "Fixture Video One" in out
    assert "Fixture Video Two" in out
    assert "queue enqueue failed for delivery: entries=2" in caplog.text


def test_notify_does_not_enqueue_when_store_unavailable(
    tmp_path: Path,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With no queue store the delivery still prints and returns 200."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    # Bypass the lifespan: TestClient without the context manager does not run
    # it, so the manual None survives and no store is opened.
    app.state.queue = None
    client = TestClient(app)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    # Act
    response = client.post(
        "/pubsub/callback", content=multi_entry_payload, headers=headers
    )

    # Assert
    assert response.status_code == 200
    assert "Fixture Video One" in capsys.readouterr().out
    store = open_store(settings.queue_file)
    try:
        assert store.counts() == {"pending": 0}
    finally:
        store.close()


def test_notify_duplicate_delivery_prints_once(
    tmp_path: Path,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A repeated delivery prints each video once instead of on every delivery."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    # Act
    with TestClient(app) as client:
        client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )
        client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )

    # Assert
    out = capsys.readouterr().out
    assert out.count("Fixture Video One") == 1
    assert out.count("Fixture Video Two") == 1
    store = open_store(settings.queue_file)
    try:
        assert store.counts() == {"pending": 2}
    finally:
        store.close()


def test_notify_duplicate_delivery_logs_body_details(
    tmp_path: Path,
    multi_entry_payload: bytes,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A duplicate delivery logs an INFO line with the size, hash, and preview."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}
    expected_hash = hashlib.sha256(multi_entry_payload).hexdigest()

    # Act
    with TestClient(app) as client:
        client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )
        with caplog.at_level(logging.INFO):
            client.post(
                "/pubsub/callback", content=multi_entry_payload, headers=headers
            )

    # Assert
    duplicates = [
        record
        for record in caplog.records
        if "duplicate delivery observed" in record.getMessage()
    ]
    assert duplicates
    first = duplicates[0]
    message = first.getMessage()
    assert first.levelno == logging.INFO
    assert "v_Fixture1AAAAA" in message
    assert expected_hash in message
    assert len(expected_hash) == 64
    assert str(len(multi_entry_payload)) in message


def test_notify_first_delivery_logs_no_duplicate(
    tmp_path: Path,
    multi_entry_payload: bytes,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The first delivery is new, so no duplicate log line is emitted."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    # Act
    with TestClient(app) as client:
        with caplog.at_level(logging.INFO):
            client.post(
                "/pubsub/callback", content=multi_entry_payload, headers=headers
            )

    # Assert
    assert not any(
        "duplicate delivery observed" in record.getMessage()
        for record in caplog.records
    )


def test_notify_without_store_prints_every_delivery(
    tmp_path: Path,
    multi_entry_payload: bytes,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no queue store there is no dedup, so every line prints and no log."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    # Bypass the lifespan: TestClient without the context manager does not run
    # it, so the manual None survives and no store is opened.
    app.state.queue = None
    client = TestClient(app)
    headers = {"X-Hub-Signature": _sign(multi_entry_payload)}

    # Act
    with caplog.at_level(logging.INFO):
        client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )
        client.post(
            "/pubsub/callback", content=multi_entry_payload, headers=headers
        )

    # Assert
    out = capsys.readouterr().out
    assert out.count("Fixture Video One") == 2
    assert not any(
        "duplicate delivery observed" in record.getMessage()
        for record in caplog.records
    )


def test_queue_endpoint_returns_counts_json(tmp_path: Path) -> None:
    """GET /queue reports counts grouped by state."""
    # Arrange
    settings = make_settings(tmp_path)
    app = create_app(settings)
    with closing(open_store(settings.queue_file)) as store:
        store.enqueue(make_video_entry("v_a"))
        store.enqueue(make_video_entry("v_b"))
        store.mark_terminal("v_a", TerminalState.DONE)

    # Act
    with TestClient(app) as client:
        response = client.get("/queue")

    # Assert
    assert response.status_code == 200
    assert response.json() == {"pending": 1, "DONE": 1}


def test_queue_endpoint_returns_503_when_store_unavailable(tmp_path: Path) -> None:
    """GET /queue returns 503 when the store failed to open."""
    # Arrange
    settings = make_settings(tmp_path)
    app = create_app(settings)
    app.state.queue = None
    client = TestClient(app)

    # Act
    response = client.get("/queue")

    # Assert
    assert response.status_code == 503
    assert response.json() == {"error": "queue store unavailable"}


def test_queue_endpoint_uses_lifespan_store(
    tmp_path: Path,
    multi_entry_payload: bytes,
) -> None:
    """GET /queue reads the store the lifespan opened."""
    # Arrange
    settings = make_settings(tmp_path)
    app = create_app(settings)

    # Act
    with TestClient(app) as client:
        post = client.post("/pubsub/callback", content=multi_entry_payload)
        response = client.get("/queue")

    # Assert
    assert post.status_code == 200
    assert response.status_code == 200
    assert response.json() == {"pending": 2}


# ---------------------------------------------------------------------------
# Shorts filter: notify handler drops /shorts/ URLs unless opted in.
# ---------------------------------------------------------------------------


_SHORT_VIDEO_ID = "v_Short00000000001"
_LONG_VIDEO_ID = "v_LongVid000000001"


def _mixed_shorts_payload() -> bytes:
    """Return a tiny Atom feed with one Short and one full-length video."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:yt="http://www.youtube.com/xml/schemas/2015">'
        "<entry>"
        f"<yt:videoId>{_SHORT_VIDEO_ID}</yt:videoId>"
        "<title>One Minute Short</title>"
        f'<link rel="alternate" href="https://www.youtube.com/shorts/{_SHORT_VIDEO_ID}"/>'
        "<author><name>Fixture Channel</name></author>"
        "</entry>"
        "<entry>"
        f"<yt:videoId>{_LONG_VIDEO_ID}</yt:videoId>"
        "<title>Long Form Video</title>"
        f'<link rel="alternate" href="https://www.youtube.com/watch?v={_LONG_VIDEO_ID}"/>'
        "<author><name>Fixture Channel</name></author>"
        "</entry>"
        "</feed>"
    ).encode("utf-8")


def test_notify_drops_shorts_by_default(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without TLDW_INCLUDE_SHORTS the shorts URL is neither printed nor enqueued."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    payload = _mixed_shorts_payload()
    headers = {"X-Hub-Signature": _sign(payload)}

    # Act
    with TestClient(app) as client:
        response = client.post(
            "/pubsub/callback", content=payload, headers=headers
        )

    # Assert
    assert response.status_code == 200
    out = capsys.readouterr().out
    assert "One Minute Short" not in out
    assert "Long Form Video" in out
    store = open_store(settings.queue_file)
    try:
        counts = store.counts()
        assert counts == {"pending": 1}
    finally:
        store.close()
    assert read_titles(settings.queue_file) == {"Long Form Video"}


def test_notify_keeps_shorts_when_opted_in(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With TLDW_INCLUDE_SHORTS both shorts and full-length videos are processed."""
    # Arrange
    settings = make_settings(
        tmp_path, hub_secret=_HMAC_SECRET, include_shorts=True
    )
    app = create_app(settings)
    payload = _mixed_shorts_payload()
    headers = {"X-Hub-Signature": _sign(payload)}

    # Act
    with TestClient(app) as client:
        response = client.post(
            "/pubsub/callback", content=payload, headers=headers
        )

    # Assert
    assert response.status_code == 200
    out = capsys.readouterr().out
    assert "One Minute Short" in out
    assert "Long Form Video" in out
    store = open_store(settings.queue_file)
    try:
        assert store.counts() == {"pending": 2}
    finally:
        store.close()


def test_notify_real_payload_drops_shorts_by_default(
    tmp_path: Path,
    real_atom_payload: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The captured feed has 4 shorts and 11 long videos; shorts are filtered by default."""
    # Arrange
    settings = make_settings(tmp_path, hub_secret=_HMAC_SECRET)
    app = create_app(settings)
    headers = {"X-Hub-Signature": _sign(real_atom_payload)}

    # Act
    with TestClient(app) as client:
        response = client.post(
            "/pubsub/callback", content=real_atom_payload, headers=headers
        )

    # Assert
    assert response.status_code == 200
    out = capsys.readouterr().out
    assert "/shorts/" not in out
    store = open_store(settings.queue_file)
    try:
        assert store.counts() == {"pending": 11}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Channel allowlist: notify drops deliveries from channels that were removed.
#
# The hub keeps delivering a channel until its lease expires, which can be up
# to five days after removal. With a channel list configured, entries whose
# channel is not in the list are dropped. With no list, nothing is dropped.
# ---------------------------------------------------------------------------

_REMOVED_CHANNEL = "UC_REMOVEDFIXTURE0000001"


def _delivery_payload(entries: list[tuple[str, str]]) -> bytes:
    """Return an Atom feed with one entry per ``(video_id, channel_id)`` pair.

    Each title is ``Title <video_id>`` so tests can find it in stdout or in the
    queue database.
    """
    items = "".join(
        "<entry>"
        f"<yt:videoId>{video_id}</yt:videoId>"
        f"<yt:channelId>{channel_id}</yt:channelId>"
        f"<title>Title {video_id}</title>"
        f'<link rel="alternate" href="https://www.youtube.com/watch?v={video_id}"/>'
        "<author><name>Fixture Channel</name></author>"
        "</entry>"
        for video_id, channel_id in entries
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:yt="http://www.youtube.com/xml/schemas/2015">'
        f"{items}</feed>"
    ).encode("utf-8")


@pytest.mark.parametrize("channel_id", [_CHANNEL_1, _CHANNEL_2])
def test_notify_enqueues_delivery_from_configured_channel(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    channel_id: str,
) -> None:
    """A delivery from any channel in the configured list is enqueued and printed."""
    # Arrange
    channels_file = make_channels_file(tmp_path, [_CHANNEL_1, _CHANNEL_2])
    # No callback URL: startup skips the hub subscribe so no network call is made.
    settings = make_settings(
        tmp_path, channel_ids_file=channels_file, callback_url=None
    )
    app = create_app(settings)
    payload = _delivery_payload([("v_Configured01", channel_id)])

    # Act
    with TestClient(app) as client:
        response = client.post("/pubsub/callback", content=payload)

    # Assert
    assert response.status_code == 200
    assert "Title v_Configured01" in capsys.readouterr().out
    assert read_titles(settings.queue_file) == {"Title v_Configured01"}


def test_notify_drops_delivery_from_removed_channel(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A delivery from a channel no longer in the list is dropped and logged at INFO."""
    # Arrange
    channels_file = make_channels_file(tmp_path, [_CHANNEL_1])
    # No callback URL: startup skips the hub subscribe so no network call is made.
    settings = make_settings(
        tmp_path, channel_ids_file=channels_file, callback_url=None
    )
    app = create_app(settings)
    payload = _delivery_payload(
        [("v_Kept000001", _CHANNEL_1), ("v_Gone000001", _REMOVED_CHANNEL)]
    )

    # Act
    with TestClient(app) as client, caplog.at_level(logging.INFO):
        response = client.post("/pubsub/callback", content=payload)

    # Assert
    assert response.status_code == 200
    assert "Title v_Gone000001" not in capsys.readouterr().out
    assert read_titles(settings.queue_file) == {"Title v_Kept000001"}
    filter_messages = [
        record.getMessage()
        for record in caplog.records
        if "filtered unknown channels" in record.getMessage()
    ]
    assert filter_messages == [
        "filtered unknown channels from delivery: dropped=1 kept=1 total=2 "
        f"channel_ids={_REMOVED_CHANNEL}"
    ]


async def test_notify_legacy_channel_read_does_not_block_version(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /version completes before a held legacy channel YAML read returns."""
    # Arrange: only the target file read is gated; resolution and parsing are real.
    channels_file = make_channels_file(tmp_path, [_CHANNEL_1])
    app = create_app(make_settings(tmp_path, channel_ids_file=channels_file))
    payload = _delivery_payload(
        [("v_ReadAllowed", _CHANNEL_1), ("v_ReadRejected", _CHANNEL_2)]
    )
    loop = asyncio.get_running_loop()
    loop_thread = threading.current_thread()
    read_started = asyncio.Event()
    release_read = threading.Event()
    read_finished = threading.Event()
    read_text = Path.read_text

    def hold_channel_read(
        path: Path,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> str:
        """Announce the selected read and hold it until the probe completes."""
        if path != channels_file:
            return read_text(path, encoding, errors, newline)
        loop.call_soon_threadsafe(read_started.set)
        try:
            # An inline read cannot wait for its own loop to release it. Let it
            # finish so the ordering assertion fails without waiting for a timer.
            if threading.current_thread() is not loop_thread:
                release_read.wait(timeout=10)
            return read_text(path, encoding, errors, newline)
        finally:
            read_finished.set()

    monkeypatch.setattr(Path, "read_text", hold_channel_read)

    # Act: ASGITransport runs both requests on this loop, without startup work.
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        delivery = asyncio.create_task(
            client.post("/pubsub/callback", content=payload)
        )
        try:
            await asyncio.wait_for(read_started.wait(), timeout=5)
            probe = await asyncio.wait_for(client.get("/version"), timeout=5)

            # Assert before releasing the read. Timeouts are only cleanup bounds.
            assert probe.status_code == 200
            assert not read_finished.is_set(), (
                "/version did not complete before the legacy channel YAML read returned"
            )
        finally:
            release_read.set()
            response = await asyncio.wait_for(delivery, timeout=5)

    assert response.status_code == 200
    out = capsys.readouterr().out
    assert "Title v_ReadAllowed" in out
    assert "Title v_ReadRejected" not in out


def test_notify_reloads_legacy_channel_file_between_deliveries(tmp_path: Path) -> None:
    """Editing the legacy allowlist changes which entries the next POST enqueues."""
    # Arrange: send both channels each time, with distinct IDs to avoid dedup.
    channels_file = make_channels_file(tmp_path, [_CHANNEL_1])
    settings = make_settings(
        tmp_path, channel_ids_file=channels_file, callback_url=None
    )
    first_payload = _delivery_payload(
        [("v_BeforeOne", _CHANNEL_1), ("v_BeforeTwo", _CHANNEL_2)]
    )
    next_payload = _delivery_payload(
        [("v_AfterOne", _CHANNEL_1), ("v_AfterTwo", _CHANNEL_2)]
    )

    # Act: keep the same running app across the edit and both deliveries.
    with TestClient(create_app(settings)) as client:
        first = client.post("/pubsub/callback", content=first_payload)
        make_channels_file(tmp_path, [_CHANNEL_2])
        second = client.post("/pubsub/callback", content=next_payload)

    # Assert
    assert first.status_code == second.status_code == 200
    assert read_titles(settings.queue_file) == {"Title v_BeforeOne", "Title v_AfterTwo"}


def test_notify_channel_env_override_takes_precedence_over_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy delivery uses TLDW_CHANNEL_IDS instead of the YAML allowlist."""
    # Arrange
    channels_file = make_channels_file(tmp_path, [_CHANNEL_1])
    monkeypatch.setenv("TLDW_CHANNEL_IDS", _CHANNEL_2)
    settings = make_settings(
        tmp_path, channel_ids_file=channels_file, callback_url=None
    )
    payload = _delivery_payload(
        [("v_FileAllowed", _CHANNEL_1), ("v_EnvAllowed", _CHANNEL_2)]
    )

    # Act
    with TestClient(create_app(settings)) as client:
        response = client.post("/pubsub/callback", content=payload)

    # Assert
    assert response.status_code == 200
    assert read_titles(settings.queue_file) == {"Title v_EnvAllowed"}


@pytest.mark.parametrize(
    "channel_ids",
    [
        pytest.param(None, id="missing-file"),
        pytest.param([], id="empty-file"),
    ],
)
def test_notify_without_channel_config_enqueues_every_entry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    channel_ids: list[str] | None,
) -> None:
    """With no channel list configured, every delivered entry is still enqueued."""
    # Arrange
    if channel_ids is None:
        channels_file = tmp_path / "missing.yaml"
    else:
        channels_file = make_channels_file(tmp_path, channel_ids)
    settings = make_settings(tmp_path, channel_ids_file=channels_file)
    app = create_app(settings)
    payload = _delivery_payload(
        [("v_Any0000001", _CHANNEL_1), ("v_Any0000002", _REMOVED_CHANNEL)]
    )

    # Act
    with TestClient(app) as client, caplog.at_level(logging.INFO):
        response = client.post("/pubsub/callback", content=payload)

    # Assert
    assert response.status_code == 200
    out = capsys.readouterr().out
    assert "Title v_Any0000001" in out
    assert "Title v_Any0000002" in out
    assert read_titles(settings.queue_file) == {
        "Title v_Any0000001",
        "Title v_Any0000002",
    }
    assert not any(
        "filtered unknown channels" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "file_text",
    [
        pytest.param("channels: [{channel_id: not-a-channel-id}]", id="invalid-id"),
        pytest.param("channels: [", id="malformed-yaml"),
        pytest.param('["UC_REMOVEDFIXTURE0000001"]', id="wrong-shape"),
        pytest.param(None, id="unreadable-directory"),
    ],
)
async def test_notify_unreadable_channel_config_delivers_unfiltered_and_returns_200(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    file_text: str | None,
) -> None:
    """Invalid YAML or a file access error is logged and still delivers everything."""
    # Arrange
    channels_file = tmp_path / "channels.yaml"
    if file_text is None:
        # The path exists but read_text raises OSError, even with privileged CI.
        channels_file.mkdir()
    else:
        channels_file.write_text(file_text, encoding="utf-8")
    settings = make_settings(tmp_path, channel_ids_file=channels_file)
    app = create_app(settings)
    # The lifespan resolves channels at startup and would refuse to start on a
    # bad file, so skip it and attach a store by hand. This exercises the
    # runtime guard in notify, which re-reads the file on every delivery.
    store = await AsyncQueueStore.open(settings.queue_file)
    app.state.queue = store
    payload = _delivery_payload(
        [("v_Bad0000001", _CHANNEL_1), ("v_Bad0000002", _REMOVED_CHANNEL)]
    )

    # Act
    try:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            with caplog.at_level(logging.ERROR):
                response = await client.post("/pubsub/callback", content=payload)
    finally:
        await store.close()

    # Assert
    assert response.status_code == 200
    out = capsys.readouterr().out
    assert "Title v_Bad0000001" in out
    assert "Title v_Bad0000002" in out
    assert read_titles(settings.queue_file) == {
        "Title v_Bad0000001",
        "Title v_Bad0000002",
    }
    assert any(
        record.levelno == logging.ERROR
        and "could not resolve channel ids" in record.getMessage()
        for record in caplog.records
    )
