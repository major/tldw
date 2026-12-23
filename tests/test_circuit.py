"""Shared YouTube cooldowns use absolute, injected times."""

from pathlib import Path

import pytest

from helpers import make_settings
from tldw.audio import ProbeState
from tldw.circuit import access_failure, blocked
from tldw.queue import QueueStore, open_store


def fail(store: QueueStore, now: float, state: ProbeState, video: str = 'a') -> float | None:
    return access_failure(
        store, state, video, topic_id="news", now=now, settings=make_settings()
    )


@pytest.mark.parametrize('state,delay', [(ProbeState.RATE_LIMITED, 900), (ProbeState.AUTH_REQUIRED, 3600)])
def test_recovery_boundary_and_cap(
    queue_store: QueueStore, state: ProbeState, delay: int
) -> None:
    now = 100.0
    for count in range(1, 9):
        deadline = now + delay
        assert fail(queue_store, now, state) == deadline
        assert blocked(queue_store, deadline - 0.01)
        assert not blocked(queue_store, deadline)
        assert queue_store.read_circuit().failure_count == count
        now = deadline + 10
        delay = min(21600, 2 * delay)
    queue_store.reset_circuit(now=now)
    assert fail(queue_store, now, ProbeState.RATE_LIMITED) == now + 900


def test_distinct_forbidden_across_restart(tmp_path: Path) -> None:
    path = tmp_path / 'queue.sqlite3'
    store = open_store(path)
    forbidden = ProbeState.FORBIDDEN
    for now in (1, 2, 3):
        assert fail(store, now, forbidden) is None
    assert fail(store, 4, forbidden, 'b') is None
    store.reset_circuit(now=5)
    store.close()
    store = open_store(path)
    # a expired; b is exactly ten minutes old.
    assert fail(store, 604, forbidden, 'c') is None
    assert fail(store, 604, forbidden, 'd') == 2404
    assert not store.read_circuit().forbidden
    assert fail(store, 2404, forbidden, 'd') == 6004
    store.reset_circuit(now=6004)
    assert fail(store, 6005, forbidden, 'd') is None
    store.close()
