"""Regression tests for bounded hub subscription batches at startup and renewal."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest

from helpers import make_channels_file, make_settings
from tldw.app import _renewal_loop, create_app
from tldw.config import Settings

# Exercise more channels than the externally expected concurrency limit.
_MAX_IN_FLIGHT = 4
_CHANNELS = tuple(f"UC{index:022d}" for index in range(6))
# Timeouts bound failures; the gate releases drive successful tests.
_TIMEOUT = 2

# Pair the submitted channel with its reply gate: None simulates a wire error.
type _PendingRequest = tuple[str, asyncio.Future[int | None]]


class _GatedHub:
    """Record in-flight hub requests and let the test decide when each replies."""

    def __init__(self) -> None:
        """Set up the transport observations and the final-response checkpoint."""
        self.started: asyncio.Queue[_PendingRequest] = asyncio.Queue()
        self.replied: list[str] = []
        self.all_but_one_replied = asyncio.Event()
        self.in_flight = 0
        self.peak_in_flight = 0

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Identify the channel from the real POST and hold the response open."""
        assert request.method == "POST"
        form = parse_qs(request.content.decode())
        assert form["hub.mode"] == ["subscribe"]
        topic = urlsplit(form["hub.topic"][0])
        channel = parse_qs(topic.query)["channel_id"][0]
        reply = asyncio.get_running_loop().create_future()
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        self.started.put_nowait((channel, reply))
        try:
            status = await reply
            self.replied.append(channel)
            if len(self.replied) == len(_CHANNELS) - 1:
                self.all_but_one_replied.set()
            if status is None:
                raise httpx2.ConnectError("mock hub connection failed", request=request)
            return httpx2.Response(status)
        finally:
            self.in_flight -= 1

    async def wait_for_requests(
        self, count: int, *, expectation: str
    ) -> list[_PendingRequest]:
        """Collect new requests without replying, with a diagnostic for stalls."""
        try:
            async with asyncio.timeout(_TIMEOUT):
                return [await self.started.get() for _ in range(count)]
        except TimeoutError:
            raise AssertionError(
                f"{expectation}; observed peak in flight: {self.peak_in_flight}"
            ) from None


@pytest.fixture
def subscription_settings(tmp_path: Path) -> Settings:
    """Configure six valid channels without external workers or real hub access."""
    channels_file = make_channels_file(tmp_path, list(_CHANNELS))
    return make_settings(tmp_path, channel_ids_file=channels_file)


async def _drive_batch(hub: _GatedHub) -> tuple[str, str]:
    """Fill four concurrent slots, inject both failures, then release a slow tail."""
    first = await hub.wait_for_requests(
        _MAX_IN_FLIGHT,
        expectation=f"expected {_MAX_IN_FLIGHT} concurrent hub POSTs before any reply",
    )
    (status_channel, status_reply), (error_channel, error_reply), *successes = first
    status_reply.set_result(503)
    error_reply.set_result(None)
    for _, reply in successes:
        reply.set_result(202)

    remaining = await hub.wait_for_requests(
        len(_CHANNELS) - len(first),
        expectation="expected remaining channels to reach the hub after both failures",
    )
    *successes, (_, tail_reply) = remaining
    for _, reply in successes:
        reply.set_result(202)
    await asyncio.wait_for(hub.all_but_one_replied.wait(), timeout=_TIMEOUT)
    assert hub.peak_in_flight == _MAX_IN_FLIGHT
    tail_reply.set_result(202)
    return status_channel, error_channel


def _assert_failure_logs(
    caplog: pytest.LogCaptureFixture,
    status_channel: str,
    error_channel: str,
    *,
    prefix: str = "",
) -> None:
    """Check both failure reports name the affected channel and use the right level."""
    records = {(record.levelno, record.getMessage()) for record in caplog.records}
    assert (
        logging.WARNING,
        f"{prefix}subscribe failed for channel {status_channel} with status 503",
    ) in records
    assert (
        logging.ERROR,
        f"{prefix}subscribe raised for channel {error_channel}",
    ) in records


async def test_startup_waits_for_bounded_hub_batch(
    subscription_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Lifespan readiness follows every initial POST despite isolated failures."""
    hub = _GatedHub()
    app = create_app(subscription_settings, transport=httpx2.MockTransport(hub.handle))

    async def replies_at_readiness() -> Counter[str]:
        """Snapshot replies at the actual lifespan startup boundary."""
        async with app.router.lifespan_context(app):
            return Counter(hub.replied)

    startup = asyncio.create_task(replies_at_readiness())
    try:
        status_channel, error_channel = await _drive_batch(hub)
        assert await asyncio.wait_for(startup, timeout=_TIMEOUT) == Counter(_CHANNELS)
    finally:
        startup.cancel()
        await asyncio.gather(startup, return_exceptions=True)
    _assert_failure_logs(caplog, status_channel, error_channel)


async def test_renewal_waits_for_bounded_hub_batch_before_next_cycle(
    subscription_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Renewal delays the next cycle until every POST from this cycle finishes."""
    hub = _GatedHub()
    app = create_app(subscription_settings)
    cycle_boundaries: list[Counter[str]] = []

    async def sleep(_delay: float) -> None:
        """Skip the initial delay and stop at the next cycle's delay boundary."""
        cycle_boundaries.append(Counter(hub.replied))
        if len(cycle_boundaries) == 2:
            raise asyncio.CancelledError

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(hub.handle)) as client:
        renewal = asyncio.create_task(_renewal_loop(app, client, sleep=sleep))
        try:
            status_channel, error_channel = await _drive_batch(hub)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(renewal, timeout=_TIMEOUT)
        finally:
            renewal.cancel()
            await asyncio.gather(renewal, return_exceptions=True)
    assert cycle_boundaries == [Counter(), Counter(_CHANNELS)]
    _assert_failure_logs(caplog, status_channel, error_channel, prefix="renewal ")
