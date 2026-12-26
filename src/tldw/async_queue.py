"""Run synchronous queue persistence on a dedicated SQLite-owning thread."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Concatenate, Self

from tldw import queue
from tldw.queue import QueueStore

# Report cleanup errors when a cancelled open no longer has a caller.
logger = logging.getLogger(__name__)


def _close_abandoned_store(opening: Future[QueueStore]) -> None:
    """Close a successful open whose caller never took ownership."""
    if opening.cancelled() or opening.exception() is not None:
        return
    try:
        opening.result().close()
    except Exception:
        logger.exception("could not close queue store after abandoned open")


def _observe_completion[T](future: asyncio.Future[T]) -> None:
    """Retrieve exceptions even if the caller was cancelled before completion."""
    if not future.cancelled():
        future.exception()


class AsyncQueueStore:
    """Async access to one SQLite queue from a single event loop.

    Use ``open`` to create a store. All database access is serialized on the
    store's dedicated executor thread, including opening and closing it.
    """

    def __init__(self, executor: ThreadPoolExecutor, store: QueueStore) -> None:
        """Take ownership of an already opened store and its executor."""
        self._executor = executor
        self._store = store
        self._closing: asyncio.Future[None] | None = None

    @classmethod
    async def open(cls, path: Path) -> Self:
        """Open the queue off the event loop, cleaning up if open is abandoned."""
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tldw-queue")
        opening: Future[QueueStore] | None = None
        try:
            opening = executor.submit(queue.open_store, path)
            return cls(executor, await asyncio.wrap_future(opening))
        except BaseException:
            try:
                if opening is not None:
                    # Queue cleanup behind open. It must not depend on the
                    # cancelled caller or even on the event loop staying alive.
                    executor.submit(_close_abandoned_store, opening)
            finally:
                executor.shutdown(wait=False)
            raise

    async def run[**P, R](
        self,
        operation: Callable[Concatenate[QueueStore, P], R],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        """Run an unbound store method or synchronous callable on the store.

        Once submitted, an operation runs even if the caller is cancelled,
        so shutdown does not discard a queued state update or acknowledgement.
        """
        if self._closing is not None:
            raise RuntimeError("queue store is closed")
        result = asyncio.wrap_future(
            self._executor.submit(operation, self._store, *args, **kwargs)
        )
        result.add_done_callback(_observe_completion)
        return await asyncio.shield(result)

    async def close(self) -> None:
        """Reject new work and close after submitted work has been resolved."""
        if self._closing is None:
            # With a single worker, close is a barrier after all prior work.
            closed = self._executor.submit(self._store.close)
            self._closing = asyncio.wrap_future(closed)
            self._closing.add_done_callback(_observe_completion)
            # Let the worker finish on its own; never join it on the loop.
            self._executor.shutdown(wait=False)
        await asyncio.shield(self._closing)
