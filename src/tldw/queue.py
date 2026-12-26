"""Durable SQLite-backed queue for the transcript pipeline.

When the hub notifies tldw of a new video, the transcript is usually not ready
yet: YouTube's automatic-speech-recognition pipeline can take anywhere from ten
minutes to an hour. Asking YouTube repeatedly in the meantime both wastes work
and gets the caller rate limited. This module owns the small persistent queue
that lets a notification be accepted immediately and drained later by a
background worker. Because the queue lives in SQLite, it survives a restart:
a video enqueued before a crash is still there after the process comes back.

Enqueue is idempotent. Inserts ignore conflicts on ``video_id``, so the hub
delivering the same notification twice, or a renewal and a fresh notification
racing, only ever produces one row. Records start with a terminal state of
NULL, meaning "pending"; once the worker resolves a video it stamps a
``TerminalState`` so pending lookups stop returning it. The transition and
its failure alert, if any, become visible together to other connections.

Each store belongs to the thread that opened it. Async code uses
``tldw.async_queue.AsyncQueueStore`` to keep blocking SQLite work off the
asyncio event loop.

The database uses WAL journaling with ``synchronous=NORMAL``. WAL lets a reader
and the writer proceed without blocking each other and makes commits crash safe,
while NORMAL drops the extra fsync per commit that FULL would require. For a
queue that can be rebuilt from missed notifications this is the right trade
between durability and latency.

Separately from thread confinement, an exclusive sidecar lock restricts video
claims to one scheduler at a time. SQLite persists claims independently of
retry schedules and cached stage paths. The next scheduler clears abandoned
claims only after acquiring the lock.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import sqlite3
import time
from collections.abc import Collection, Iterable
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from tldw.feed import VideoEntry

# Public types and entry points for the persisted queue.
__all__ = [
    "TerminalState",
    "FailureAlertPolicy",
    "QueueRecord",
    "QueueStore",
    "YouTubeCircuit",
    "CircuitAlert",
    "QueueInspectionError",
    "inspect_routing_counts",
    "open_store",
]

logger = logging.getLogger(__name__)

# The videos table is the whole queue. ``terminal_state`` is NULL while a video
# is still pending and holds a TerminalState value once resolved. The partial
# index covers only pending rows, which is exactly the set the lookups scan, so
# it stays small even as completed history grows. ``rate_limit_streak`` is
# retained for historical rows; new 429s are tracked by the shared circuit.
# ``audio_path`` holds the path to the compressed audio file on disk once the
# download + compress stages have finished; the worker skips both stages on a
# later pass when this column is set. ``claimed`` tracks in-flight work without
# changing whether a row is pending.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id        TEXT PRIMARY KEY,
    url             TEXT NOT NULL,
    channel_id      TEXT NOT NULL,
    channel_name    TEXT NOT NULL,
    title           TEXT NOT NULL,
    published       TEXT,
    enqueued_at     REAL NOT NULL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    last_attempt_at REAL,
    next_attempt_at REAL NOT NULL,
    transcript_path TEXT,
    audio_path      TEXT,
    terminal_state  TEXT,
    detail          TEXT,
    rate_limit_streak INTEGER NOT NULL DEFAULT 0,
    llm_attempts    INTEGER NOT NULL DEFAULT 0,
    topic_id TEXT NOT NULL DEFAULT 'default',
    claimed         INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_due
    ON videos(next_attempt_at)
    WHERE terminal_state IS NULL;
CREATE TABLE IF NOT EXISTS youtube_circuit (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    blocked_until REAL NOT NULL DEFAULT 0,
    failure_count INTEGER NOT NULL DEFAULT 0,
    reason TEXT,
    last_failure_at REAL,
    last_success_at REAL,
    topic_id TEXT,
    forbidden TEXT NOT NULL DEFAULT '{}'
);
INSERT OR IGNORE INTO youtube_circuit (id) VALUES (1);
CREATE TABLE IF NOT EXISTS youtube_alerts (
    id INTEGER PRIMARY KEY,
    topic_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    blocked_until REAL NOT NULL,
    pending INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS failure_alerts (
    video_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    reason TEXT NOT NULL,
    retrying INTEGER NOT NULL,
    created_at REAL NOT NULL,
    sent_at REAL,
    PRIMARY KEY (video_id, stage)
);
"""

# Add columns missing from older queue files. Each ALTER is attempted on every
# open, and a duplicate-column error means the database already has the column.
_MIGRATIONS = (
    "ALTER TABLE videos ADD COLUMN rate_limit_streak INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE videos ADD COLUMN audio_path TEXT",
    "ALTER TABLE videos ADD COLUMN llm_attempts INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE videos ADD COLUMN claimed INTEGER NOT NULL DEFAULT 0",
)


class QueueInspectionError(ValueError):
    """A safe diagnostic for a queue whose backlog cannot be inspected."""


def _routing_counts(db: sqlite3.Connection) -> dict[str, tuple[int, int]]:
    """Group pending videos and pending alerts by saved topic in SQLite.

    Each tuple is (pending videos, pending alerts). An undelivered circuit
    transition contributes one alert on its own topic, without a video join.
    """
    video_columns = {row[1] for row in db.execute("PRAGMA table_info(videos)")}
    if not {"video_id", "terminal_state"} <= video_columns:
        raise QueueInspectionError("queue: missing required videos schema")
    topic = "COALESCE(v.topic_id, 'default')" if "topic_id" in video_columns else "'default'"
    counts = [
        f"SELECT {topic} AS topic_id, COUNT(*) AS pending, 0 AS alerts FROM videos v "
        f"WHERE v.terminal_state IS NULL GROUP BY {topic}"
    ]
    failure_columns = {row[1] for row in db.execute("PRAGMA table_info(failure_alerts)")}
    if failure_columns:
        # Match the purge on QueueStore open without deleting anything offline.
        terminal_only = " AND a.retrying IS NOT 1" if "retrying" in failure_columns else ""
        counts.append(
            f"SELECT {topic}, 0, COUNT(*) FROM failure_alerts a "
            "JOIN videos v ON v.video_id = a.video_id WHERE a.sent_at IS NULL"
            f"{terminal_only} GROUP BY {topic}"
        )
    if db.execute("PRAGMA table_info(youtube_alerts)").fetchone() is not None:
        counts.append("SELECT topic_id, 0, COUNT(*) FROM youtube_alerts GROUP BY topic_id")
    grouped = " UNION ALL ".join(counts)
    return {
        topic_id: (pending, alerts)
        for topic_id, pending, alerts in db.execute(
            f"SELECT topic_id, SUM(pending), SUM(alerts) FROM ({grouped}) GROUP BY topic_id"
        )
    }


def inspect_routing_counts(path: Path) -> dict[str, tuple[int, int]]:
    """Read per-topic backlog counts from a stable offline snapshot without migrating it."""
    resolved = path.resolve()
    # Immutable mode cannot read a WAL; check both the requested and opened path.
    if any(Path(f"{candidate}-wal").exists() for candidate in (path, resolved)):
        raise QueueInspectionError("queue: WAL exists; checkpoint the database before inspection")
    try:
        uri = resolved.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            return _routing_counts(db)
    except sqlite3.Error:
        raise QueueInspectionError("queue: cannot read requested database or schema") from None


class TerminalState(StrEnum):
    """Why a queued video is no longer pending.

    DONE means the transcript was fetched and delivered. The GIVE_UP_* values
    record the four ways the worker stops trying: the 48 hour cutoff with no
    captions ever seen, a private or removed video, a 429 budget that
    has been exhausted, and an audio transcription the API rejected with a
    permanent 4xx error (for example a corrupt upload). SKIPPED_LIVE is a
    normal content-policy skip, not a failure.
    """

    DONE = "DONE"
    SKIPPED_LIVE = "SKIPPED_LIVE"
    GIVE_UP_NEVER = "GIVE_UP_NEVER"
    GIVE_UP_UNAVAILABLE = "GIVE_UP_UNAVAILABLE"
    GIVE_UP_RATE_LIMITED_DEAD = "GIVE_UP_RATE_LIMITED_DEAD"
    GIVE_UP_AUDIO = "GIVE_UP_AUDIO"


class FailureAlertPolicy(StrEnum):
    """Whether a terminal transition may commit without its failure alert."""

    # Roll back the transition and propagate a failure to persist the alert.
    REQUIRED = "required"
    # Discard a failed alert insert but still persist the terminal transition.
    BEST_EFFORT = "best_effort"


@dataclass(frozen=True, slots=True)
class QueueRecord:
    """One row of the videos table as an immutable record."""

    video_id: str
    url: str
    channel_id: str
    channel_name: str
    title: str
    published: str | None
    enqueued_at: float
    attempts: int
    last_attempt_at: float | None
    next_attempt_at: float
    transcript_path: str | None
    audio_path: str | None
    terminal_state: TerminalState | None
    detail: str | None
    rate_limit_streak: int
    llm_attempts: int
    topic_id: str = "default"


@dataclass(frozen=True, slots=True)
class FailureAlert:
    """A pending alert with its video's display metadata."""

    video_id: str
    stage: str
    reason: str
    retrying: bool
    title: str
    channel_name: str
    url: str
    created_at: float
    current_terminal_state: str | None
    current_detail: str | None
    topic_id: str = "default"


@dataclass(frozen=True, slots=True)
class CircuitAlert:
    id: int
    topic_id: str
    reason: str
    blocked_until: float
    pending: int


@dataclass(frozen=True, slots=True)
class YouTubeCircuit:
    blocked_until: float
    failure_count: int
    reason: str | None
    last_failure_at: float | None
    last_success_at: float | None
    topic_id: str | None
    forbidden: dict[str, float]


class QueueStore:
    """SQLite-backed queue with WAL durability.

    Open, use, and close each instance on the same thread. SQLite enforces
    this affinity, so concurrent callers need a thread-confined adapter.
    """

    def __init__(self, path: Path) -> None:
        """Open or create the queue at ``path`` and ensure the schema exists."""
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._processing_fd: int | None = None
        self._closed = False
        self._conn = sqlite3.connect(str(path))
        try:
            self._initialize_schema()
        except BaseException:
            self._conn.close()
            raise

    def _initialize_schema(self) -> None:
        """Configure the connection and bring existing queue files up to date."""
        # Row access by column name keeps the row -> dataclass mapping readable
        # and avoids depending on column order.
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        for statement in _MIGRATIONS:
            try:
                self._conn.execute(statement)
            except sqlite3.OperationalError as exc:
                if not str(exc).startswith("duplicate column name:"):
                    raise
        columns = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(videos)")
        }
        if "topic_id" not in columns:
            self._conn.execute(
                "ALTER TABLE videos ADD COLUMN topic_id TEXT NOT NULL DEFAULT 'default'"
            )
        # Retrying failures used to be persisted as alert rows. They are now
        # deliberately silent, so remove historical rows on open: unsent ones
        # could still post, and sent or unsent both held the (video_id, stage)
        # key against a later terminal failure.
        self._conn.execute("DELETE FROM failure_alerts WHERE retrying = 1")
        self._conn.commit()

    def _ensure_open(self) -> None:
        """Raise RuntimeError when the store has already been closed."""
        if self._closed:
            raise RuntimeError("queue store is closed")

    def _row_to_record(self, row: sqlite3.Row) -> QueueRecord:
        """Build a QueueRecord from a videos row, coercing the terminal state."""
        state_value = row["terminal_state"]
        terminal_state: TerminalState | None = None
        if state_value is not None:
            try:
                terminal_state = TerminalState(state_value)
            except ValueError:
                # A value written by a newer version should not crash an older
                # worker; treat it as pending and carry on.
                logger.warning(
                    "unknown terminal_state %r for video %s; treating as pending",
                    state_value,
                    row["video_id"],
                )
        return QueueRecord(
            video_id=row["video_id"],
            url=row["url"],
            channel_id=row["channel_id"],
            channel_name=row["channel_name"],
            title=row["title"],
            published=row["published"],
            enqueued_at=row["enqueued_at"],
            attempts=row["attempts"],
            last_attempt_at=row["last_attempt_at"],
            next_attempt_at=row["next_attempt_at"],
            transcript_path=row["transcript_path"],
            audio_path=row["audio_path"],
            terminal_state=terminal_state,
            detail=row["detail"],
            # The column always exists: __init__ creates the table with it and
            # migrates older databases before any row is read.
            rate_limit_streak=int(row["rate_limit_streak"]),
            # Same guarantee as rate_limit_streak: the migration adds the column.
            llm_attempts=int(row["llm_attempts"]),
            topic_id=row["topic_id"],
        )

    def enqueue(
        self,
        entry: VideoEntry,
        *,
        now: float | None = None,
        delay_seconds: float = 0.0,
        topic_id: str = "default",
    ) -> bool:
        """Insert ``entry`` by video_id; return True on insert, False if seen.

        The first probe is due at ``now + delay_seconds``: ``enqueued_at`` is
        ``now`` and ``next_attempt_at`` is ``now + delay_seconds``. A positive
        delay debounces notifications (e.g. waiting for YouTube's pipeline to
        finish producing the video) without needing a separate timer. The
        worker applies its own pacing between probes, so the queue does not
        need to delay the first lookup. A duplicate video is ignored rather
        than updated, which keeps the original enqueue time, attempt count,
        and schedule intact.
        """
        return self.enqueue_many(
            ((entry, topic_id),), now=now, delay_seconds=delay_seconds
        )[0]

    def enqueue_many(
        self,
        entries: Iterable[tuple[VideoEntry, str]],
        *,
        now: float | None = None,
        delay_seconds: float = 0.0,
    ) -> list[bool]:
        """Insert a batch of ``(entry, topic_id)`` pairs in one transaction.

        All rows share enqueue and initial due times. Each result corresponds
        to an input in order: True for an insert, False for a previously seen
        video ID (including earlier inserts in this batch). An exception rolls
        back all inserts in the batch.
        """
        self._ensure_open()
        if now is None:
            now = time.time()
        due_at = now + delay_seconds
        with self._conn:
            return [
                self._insert_video(entry, topic_id, now, due_at)
                for entry, topic_id in entries
            ]

    def _insert_video(
        self, entry: VideoEntry, topic_id: str, now: float, due_at: float
    ) -> bool:
        """Insert one video if absent, without committing the transaction."""
        cursor = self._conn.execute(
            "INSERT INTO videos "
            "(video_id, url, channel_id, channel_name, title, published, "
            " enqueued_at, attempts, next_attempt_at, topic_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?) "
            "ON CONFLICT(video_id) DO NOTHING",
            (
                entry.video_id,
                entry.url,
                entry.channel_id,
                entry.channel_name,
                entry.title,
                entry.published,
                now,
                due_at,
                topic_id,
            ),
        )
        return cursor.rowcount > 0

    def read_circuit(self) -> YouTubeCircuit:
        self._ensure_open()
        row = self._conn.execute("SELECT * FROM youtube_circuit").fetchone()
        return YouTubeCircuit(
            row["blocked_until"], row["failure_count"], row["reason"],
            row["last_failure_at"], row["last_success_at"], row["topic_id"],
            json.loads(row["forbidden"]),
        )

    def save_forbidden(self, observations: dict[str, float]) -> None:
        self._ensure_open()
        with self._conn:
            self._conn.execute(
                "UPDATE youtube_circuit SET forbidden = ?", (json.dumps(observations),)
            )

    def open_circuit(
        self, *, blocked_until: float, failure_count: int, reason: str,
        now: float, topic_id: str | None,
    ) -> None:
        """Preserve the original alert route through failed recovery probes."""
        previous = self.read_circuit()
        if previous.failure_count:
            topic_id = previous.topic_id
        with self._conn:
            self._conn.execute(
                "UPDATE youtube_circuit SET blocked_until = ?, failure_count = ?, "
                "reason = ?, last_failure_at = ?, topic_id = ?, forbidden = '{}'",
                (blocked_until, failure_count, reason, now, topic_id),
            )
            if not previous.failure_count and topic_id is not None:
                self._queue_circuit_alert(blocked_until)

    def reset_circuit(self, *, now: float) -> None:
        """Record successful downloads without discarding recent isolated 403s."""
        self._ensure_open()
        with self._conn:
            self._queue_circuit_alert(0)
            self._conn.execute(
                "UPDATE youtube_circuit SET blocked_until = 0, failure_count = 0, "
                "reason = NULL, topic_id = NULL, last_success_at = ?", (now,)
            )

    def _queue_circuit_alert(self, deadline: float) -> None:
        """Snapshot the transition in the same transaction as the circuit change."""
        self._conn.execute(
            "INSERT INTO youtube_alerts (topic_id, reason, blocked_until, pending) "
            "SELECT topic_id, reason, ?, "
            "(SELECT COUNT(*) FROM videos WHERE terminal_state IS NULL) "
            "FROM youtube_circuit WHERE topic_id IS NOT NULL",
            (deadline,),
        )

    def next_circuit_alert(self, *, topic_ids: Collection[str]) -> CircuitAlert | None:
        self._ensure_open()
        if not topic_ids:
            return None
        placeholders = ",".join("?" for _ in topic_ids)
        row = self._conn.execute(
            f"SELECT * FROM youtube_alerts WHERE topic_id IN ({placeholders}) "
            "ORDER BY id LIMIT 1",
            tuple(topic_ids),
        ).fetchone()
        return CircuitAlert(**row) if row is not None else None

    def mark_circuit_alert_sent(self, alert_id: int) -> None:
        self._ensure_open()
        with self._conn:
            self._conn.execute("DELETE FROM youtube_alerts WHERE id = ?", (alert_id,))

    def start_processing(self) -> bool:
        """Take the scheduler lock without waiting and recover abandoned claims.

        Return False if any scheduler already owns this queue, including this
        store. Opening the queue and ordinary writes do not take this lock.
        """
        self._ensure_open()
        if self._processing_fd is not None:
            return False
        lock_path = self._path.with_name(self._path.name + ".processing.lock")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            with self._conn:
                self._conn.execute("UPDATE videos SET claimed = 0 WHERE claimed = 1")
            self._processing_fd = fd
            return True
        finally:
            if self._processing_fd is None:
                os.close(fd)

    def stop_processing(self) -> None:
        """Clear any undelivered claims and release scheduler ownership."""
        if self._processing_fd is not None:
            fd, self._processing_fd = self._processing_fd, None
            try:
                if not self._closed:
                    with self._conn:
                        self._conn.execute("UPDATE videos SET claimed = 0 WHERE claimed = 1")
            finally:
                # Never unlink the sidecar: all contenders lock the same inode.
                os.close(fd)

    def _ensure_processing(self) -> None:
        """Require an open store that owns the scheduler lock."""
        self._ensure_open()
        if self._processing_fd is None:
            raise RuntimeError("queue store does not have processing ownership")

    def claim_due(
        self,
        now: float,
        *,
        topic_ids: Collection[str] | None = None,
        cached_only: bool = False,
    ) -> QueueRecord | None:
        """Persist a claim on the earliest eligible pending row due by ``now``."""
        self._ensure_processing()
        query = self._first_pending_clause(
            due_by=now, topic_ids=topic_ids, cached_only=cached_only, unclaimed=True
        )
        if query is None:
            return None
        clause, params = query
        with self._conn:
            rows = self._conn.execute(
                "UPDATE videos SET claimed = 1 WHERE video_id = "
                f"(SELECT video_id {clause}) RETURNING *",
                params,
            ).fetchall()
            return self._row_to_record(rows[0]) if rows else None

    def next_processing_deadline(
        self, *, topic_ids: Collection[str] | None = None, cached_only: bool = False
    ) -> float | None:
        """Return the earliest eligible unclaimed deadline, due now or in the future."""
        self._ensure_processing()
        query = self._first_pending_clause(
            due_by=None, topic_ids=topic_ids, cached_only=cached_only, unclaimed=True
        )
        if query is None:
            return None
        clause, params = query
        row = self._conn.execute(f"SELECT next_attempt_at {clause}", params).fetchone()
        return row["next_attempt_at"] if row is not None else None

    def release_claim(self, video_id: str) -> None:
        """Clear the video's claim without changing its stage paths or schedule."""
        self._ensure_processing()
        with self._conn:
            self._conn.execute(
                "UPDATE videos SET claimed = 0 WHERE video_id = ? AND claimed = 1",
                (video_id,),
            )

    def next_due(
        self, now: float | None = None, *, topic_ids: Collection[str] | None = None,
        cached_only: bool = False,
    ) -> QueueRecord | None:
        """Return the oldest pending record due at or before ``now``, else None."""
        self._ensure_open()
        return self._select_pending(
            due_by=time.time() if now is None else now,
            topic_ids=topic_ids,
            cached_only=cached_only,
        )

    def next_pending(
        self, *, topic_ids: Collection[str] | None = None, cached_only: bool = False
    ) -> QueueRecord | None:
        """Return the earliest eligible pending record, even if not due yet."""
        self._ensure_open()
        return self._select_pending(
            due_by=None, topic_ids=topic_ids, cached_only=cached_only
        )

    def _select_pending(
        self,
        *,
        due_by: float | None,
        topic_ids: Collection[str] | None,
        cached_only: bool,
    ) -> QueueRecord | None:
        """Find the first eligible pending row, regardless of claim status."""
        query = self._first_pending_clause(
            due_by=due_by, topic_ids=topic_ids, cached_only=cached_only
        )
        if query is None:
            return None
        clause, params = query
        row = self._conn.execute(f"SELECT * {clause}", params).fetchone()
        return self._row_to_record(row) if row is not None else None

    @staticmethod
    def _first_pending_clause(
        *,
        due_by: float | None,
        topic_ids: Collection[str] | None,
        cached_only: bool,
        unclaimed: bool = False,
    ) -> tuple[str, list[object]] | None:
        """Build a query clause that selects the earliest eligible pending row."""
        if topic_ids is not None and not topic_ids:
            return None
        filters = ["terminal_state IS NULL"]
        if unclaimed:
            filters.append("claimed = 0")
        params: list[object] = []
        if due_by is not None:
            filters.append("next_attempt_at <= ?")
            params.append(due_by)
        if topic_ids is not None:
            placeholders = ",".join("?" for _ in topic_ids)
            filters.append(f"topic_id IN ({placeholders})")
            params.extend(topic_ids)
        if cached_only:
            filters.append("(audio_path IS NOT NULL OR transcript_path IS NOT NULL)")
        return (
            "FROM videos WHERE " + " AND ".join(filters) + " ORDER BY next_attempt_at LIMIT 1",
            params,
        )

    def mark_attempt(
        self,
        video_id: str,
        *,
        now: float | None = None,
        next_attempt_at: float | None = None,
        transcript_path: str | None = None,
        audio_path: str | None = None,
    ) -> None:
        """Record one probe and optionally reschedule or store the transcript.

        ``attempts`` is incremented and ``last_attempt_at`` is set to ``now`` on
        every call. ``next_attempt_at``, ``transcript_path``, and ``audio_path``
        are updated only when a value is provided, so a caller that only wants
        to count the attempt leaves the existing schedule and paths untouched.
        """
        self._ensure_open()
        if now is None:
            now = time.time()
        assignments = ["attempts = attempts + 1", "last_attempt_at = ?", "detail = NULL"]
        params: list[object] = [now]
        if next_attempt_at is not None:
            assignments.append("next_attempt_at = ?")
            params.append(next_attempt_at)
        if transcript_path is not None:
            assignments.append("transcript_path = ?")
            params.append(transcript_path)
        if audio_path is not None:
            assignments.append("audio_path = ?")
            params.append(audio_path)
        params.append(video_id)
        self._conn.execute(
            f"UPDATE videos SET {', '.join(assignments)} WHERE video_id = ?",
            params,
        )
        self._conn.commit()

    def mark_llm_attempt(self, video_id: str) -> None:
        """Count one takeaway LLM call for ``video_id``.

        This is separate from ``mark_attempt``: ``attempts`` counts download
        probes, while ``llm_attempts`` counts LLM calls, so a retried call does
        not touch the probe schedule.
        """
        self._ensure_open()
        self._conn.execute(
            "UPDATE videos SET llm_attempts = llm_attempts + 1 WHERE video_id = ?",
            (video_id,),
        )
        self._conn.commit()

    def reschedule(
        self,
        video_id: str,
        *,
        next_attempt_at: float | None = None,
        transcript_path: str | None = None,
        audio_path: str | None = None,
        rate_limit_streak: int | None = None,
        detail: str | None = None,
        now: float | None = None,
    ) -> None:
        """Update schedule, paths, or rate-limit streak in place.

        Every argument left as None is left unchanged on the row. This method
        never touches ``attempts`` or ``last_attempt_at``; those belong to
        ``mark_attempt`` and must be incremented exactly once per probe. Use
        ``reschedule`` in the worker's outcome branches so a single probe does
        not count as two attempts.

        ``now`` is accepted for symmetry with ``mark_attempt`` but is unused:
        this method only ever changes the columns named in the arguments.
        """
        self._ensure_open()
        assignments: list[str] = []
        params: list[object] = []
        if next_attempt_at is not None:
            assignments.append("next_attempt_at = ?")
            params.append(next_attempt_at)
        if transcript_path is not None:
            assignments.append("transcript_path = ?")
            params.append(transcript_path)
        if audio_path is not None:
            assignments.append("audio_path = ?")
            params.append(audio_path)
        if rate_limit_streak is not None:
            assignments.append("rate_limit_streak = ?")
            params.append(rate_limit_streak)
        if detail is not None:
            assignments.append("detail = ?")
            params.append(detail)
        if not assignments:
            # Nothing to change; skip the UPDATE and the commit entirely.
            return
        params.append(video_id)
        self._conn.execute(
            f"UPDATE videos SET {', '.join(assignments)} WHERE video_id = ?",
            params,
        )
        self._conn.commit()

    def clear_audio_path(self, video_id: str) -> None:
        """Null out a row's cached ``audio_path``.

        The worker calls this when it discovers that the path stored on a
        row no longer points at a file on disk (for example, the compressed
        audio was best-effort-deleted after a successful transcribe on a
        previous run, but the row kept the old path because the LLM step
        failed). Without this, every retry would skip download+compress and
        immediately fail transcribe on the missing file. The next successful
        reschedule will write a fresh path on top.
        """
        self._ensure_open()
        self._conn.execute(
            "UPDATE videos SET audio_path = NULL WHERE video_id = ?",
            (video_id,),
        )
        self._conn.commit()

    def mark_terminal(
        self,
        video_id: str,
        state: TerminalState,
        *,
        detail: str | None = None,
        failure_alert: tuple[str, str] | None = None,
        alert_policy: FailureAlertPolicy = FailureAlertPolicy.REQUIRED,
        now: float | None = None,
    ) -> None:
        """Resolve a pending video and optionally persist its failure alert.

        Missing and already-terminal videos are unchanged and create no alerts.
        If provided, the (stage, safe reason) alert uses ``now`` or the current
        time and preserves the first alert for the video and stage. A new alert
        is only visible after the terminal outcome commits with it.

        The default required policy rolls back the transition if the insert
        fails. Best effort rolls back the failed insert but still attempts to
        commit the transition. A state update or commit error propagates under
        either policy.
        """
        self._ensure_open()
        # Reuse the pending-only update if SQLite aborts the whole transaction.
        update = (
            "UPDATE videos SET terminal_state = ?, detail = ? "
            "WHERE video_id = ? AND terminal_state IS NULL"
        )
        params = (state.value, detail, video_id)
        with self._conn:
            updated = self._conn.execute(update, params)
            if updated.rowcount == 0 or failure_alert is None:
                return
            stage, reason = failure_alert
            created_at = time.time() if now is None else now
            if alert_policy is not FailureAlertPolicy.BEST_EFFORT:
                self._insert_failure_alert(video_id, stage, reason, False, created_at)
                return

            # A failed statement can leave partial writes (for example, an
            # AFTER INSERT trigger using RAISE(FAIL)). Undo just the outbox work.
            self._conn.execute("SAVEPOINT terminal_alert")
            try:
                self._insert_failure_alert(video_id, stage, reason, False, created_at)
            except Exception as exc:
                logger.warning(
                    "could not persist failure alert: video=%s stage=%s error=%s",
                    video_id,
                    stage,
                    type(exc).__name__,
                )
                if not self._conn.in_transaction:
                    # SQLite rolled back the whole transaction; only retry the
                    # guarded terminal update, never the optional alert.
                    self._conn.execute(update, params)
                    return
                self._conn.execute("ROLLBACK TO terminal_alert")
            self._conn.execute("RELEASE terminal_alert")

    def enqueue_failure_alert(
        self,
        video_id: str,
        stage: str,
        reason: str,
        retrying: bool,
        *,
        now: float | None = None,
    ) -> None:
        """Seed a standalone outbox row, e.g. for historical alert fixtures.

        Worker terminal failures must use ``mark_terminal`` instead.
        """
        self._ensure_open()
        with self._conn:
            self._insert_failure_alert(
                video_id, stage, reason, retrying, time.time() if now is None else now
            )

    def _insert_failure_alert(
        self, video_id: str, stage: str, reason: str, retrying: bool, now: float
    ) -> None:
        """Insert the alert within the caller's transaction."""
        self._conn.execute(
            "INSERT INTO failure_alerts "
            "(video_id, stage, reason, retrying, created_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(video_id, stage) DO NOTHING",
            (video_id, stage, reason, retrying, now),
        )

    def next_failure_alert(
        self, *, topic_ids: Collection[str] | None = None
    ) -> FailureAlert | None:
        """Return the oldest unsent alert and its video metadata."""
        self._ensure_open()
        if topic_ids is not None and not topic_ids:
            return None
        topic_filter = (
            ""
            if topic_ids is None
            else (" AND v.topic_id IN (" + ",".join("?" for _ in topic_ids) + ")")
        )
        row = self._conn.execute(
            "SELECT a.video_id, a.stage, a.reason, a.retrying, v.title, v.channel_name, v.url, "
            "a.created_at, v.terminal_state, v.detail, v.topic_id "
            "FROM failure_alerts a JOIN videos v ON v.video_id = a.video_id "
            "WHERE a.sent_at IS NULL"
            + topic_filter
            + " ORDER BY a.created_at, a.rowid LIMIT 1",
            tuple(topic_ids or ()),
        ).fetchone()
        if row is None:
            return None
        return FailureAlert(
            row["video_id"],
            row["stage"],
            row["reason"],
            bool(row["retrying"]),
            row["title"],
            row["channel_name"],
            row["url"],
            row["created_at"],
            row["terminal_state"],
            row["detail"],
            row["topic_id"],
        )

    def routing_counts(self) -> dict[str, tuple[int, int]]:
        """Return (pending videos, pending alerts) for each saved topic with backlog."""
        self._ensure_open()
        return _routing_counts(self._conn)

    def mark_failure_alert_sent(
        self, video_id: str, stage: str, *, now: float | None = None
    ) -> None:
        """Mark an alert sent only after Discord accepts it."""
        self._ensure_open()
        self._conn.execute(
            "UPDATE failure_alerts SET sent_at = ? WHERE video_id = ? AND stage = ?",
            (time.time() if now is None else now, video_id, stage),
        )
        self._conn.commit()

    def counts(self) -> dict[str, int]:
        """Return row counts grouped by state, always including ``pending``.

        Keys are ordered with ``pending`` first, then terminal states in their
        declaration order. Any value that is not a known TerminalState is
        appended afterward so an unknown state is visible rather than dropped.
        """
        self._ensure_open()
        rows = self._conn.execute(
            "SELECT terminal_state, COUNT(*) AS n FROM videos GROUP BY terminal_state"
        ).fetchall()
        pending = 0
        grouped: dict[str, int] = {}
        for row in rows:
            state = row["terminal_state"]
            if state is None:
                pending = row["n"]
            else:
                grouped[state] = row["n"]
        result: dict[str, int] = {"pending": pending}
        for state in TerminalState:
            if state.value in grouped:
                result[state.value] = grouped[state.value]
        for state, count in grouped.items():
            if state not in result:
                result[state] = count
        return result

    def close(self) -> None:
        """Close the connection and release scheduler ownership, if held."""
        if self._closed:
            return
        try:
            self.stop_processing()
        finally:
            self._conn.close()
            self._closed = True


def open_store(path: Path) -> QueueStore:
    """Open or create a QueueStore at ``path``."""
    return QueueStore(path)
