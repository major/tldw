"""Exercise the dedicated SQLite thread and cancellation-aware queue lifecycle."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from helpers import make_video_entry
from tldw import queue
from tldw.async_queue import AsyncQueueStore
from tldw.queue import QueueStore


async def test_async_store_uses_one_thread_and_forwards_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Open, unbound methods, ordinary callables, and close share one owner."""
    open_store = queue.open_store
    close = QueueStore.close
    opened_on: list[threading.Thread] = []
    closed_on: list[threading.Thread] = []

    def track_open(path: Path) -> QueueStore:
        """Record the factory thread before opening the real SQLite store."""
        opened_on.append(threading.current_thread())
        return open_store(path)

    def track_close(store: QueueStore) -> None:
        """Record the thread after closing the real SQLite connection."""
        close(store)
        closed_on.append(threading.current_thread())

    def check_owner(store: QueueStore, *, expected: int) -> threading.Thread:
        """Read SQLite and report which thread executed this ordinary callable."""
        assert store.counts() == {"pending": expected}
        return threading.current_thread()

    monkeypatch.setattr(queue, "open_store", track_open)
    monkeypatch.setattr(QueueStore, "close", track_close)
    store = await AsyncQueueStore.open(tmp_path / "queue.sqlite3")
    try:
        assert await store.run(
            QueueStore.enqueue_many, [(make_video_entry("new"), "news")], now=12
        ) == [True]
        record = await store.run(QueueStore.next_due, now=12, topic_ids={"news"})
        assert record is not None and record.video_id == "new"
        owner = await store.run(check_owner, expected=1)
    finally:
        await asyncio.gather(store.close(), store.close())

    assert owner is not threading.current_thread()
    assert opened_on == closed_on == [owner]
    await asyncio.to_thread(owner.join, 5)
    assert not owner.is_alive()
    with pytest.raises(RuntimeError, match="queue store is closed"):
        await store.run(QueueStore.counts)


async def test_close_drains_work_even_when_run_and_close_callers_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing rejects new work but honors running and queued writes."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    closed = asyncio.Event()
    release = threading.Event()
    close = QueueStore.close

    def track_close(store: QueueStore) -> None:
        """Signal the test after the connection closes without a close waiter."""
        close(store)
        loop.call_soon_threadsafe(closed.set)

    monkeypatch.setattr(QueueStore, "close", track_close)
    store = await AsyncQueueStore.open(tmp_path / "queue.sqlite3")

    def blocked_write(sync_store: QueueStore) -> bool:
        """Hold the first operation on the executor until shutdown has started."""
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5), "test did not release the running write"
        return sync_store.enqueue(make_video_entry("running"))

    running = asyncio.create_task(store.run(blocked_write))
    try:
        async with asyncio.timeout(5):
            await started.wait()
            queued_write = asyncio.create_task(
                store.run(QueueStore.enqueue, make_video_entry("queued"))
            )
            queued_read = asyncio.create_task(store.run(QueueStore.counts))
            closing = asyncio.create_task(store.close())
            await asyncio.sleep(0)  # Submit both operations, then start closing.
            assert not closing.done()
            with pytest.raises(RuntimeError, match="queue store is closed"):
                await store.run(QueueStore.counts)

            for waiter in (running, queued_write, closing):
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
            assert not queued_read.done()

            release.set()
            assert await queued_read == {"pending": 2}
            await closed.wait()
    finally:
        release.set()
        await store.close()


def test_cancelled_open_cleans_up_after_event_loop_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A factory that returns after its caller's loop is gone is still closed."""
    open_store = queue.open_store
    close = QueueStore.close
    release = threading.Event()
    opened_on: list[threading.Thread] = []
    closed_on: list[threading.Thread] = []

    async def cancel_open() -> None:
        """Cancel the async open while its factory is blocked on the executor."""
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def blocked_open(path: Path) -> QueueStore:
            """Wait until cancellation has abandoned this in-flight open."""
            opened_on.append(threading.current_thread())
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5), "test did not release the running open"
            return open_store(path)

        monkeypatch.setattr(queue, "open_store", blocked_open)
        opening = asyncio.create_task(AsyncQueueStore.open(tmp_path / "queue.sqlite3"))
        await asyncio.wait_for(started.wait(), 5)
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening

    def track_close(store: QueueStore) -> None:
        """Record successful closure of the abandoned real connection."""
        close(store)
        closed_on.append(threading.current_thread())

    monkeypatch.setattr(QueueStore, "close", track_close)
    try:
        asyncio.run(cancel_open())
    finally:
        release.set()

    (owner,) = opened_on
    owner.join(5)
    assert not owner.is_alive()
    assert closed_on == [owner]


async def test_failed_open_propagates_error_and_shuts_down_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception raised by the factory leaves no dedicated thread running."""
    opened_on: list[threading.Thread] = []

    def fail_open(path: Path) -> QueueStore:
        """Fail after recording which worker thread performed the open."""
        opened_on.append(threading.current_thread())
        raise OSError(f"cannot open {path.name}")

    monkeypatch.setattr(queue, "open_store", fail_open)
    with pytest.raises(OSError, match=r"cannot open queue\.sqlite3"):
        await AsyncQueueStore.open(tmp_path / "queue.sqlite3")
    (owner,) = opened_on
    assert owner is not threading.current_thread()
    await asyncio.to_thread(owner.join, 5)
    assert not owner.is_alive()
