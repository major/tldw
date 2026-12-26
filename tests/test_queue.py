"""Tests for the tldw SQLite-backed transcript queue.

These tests drive a real QueueStore against a real SQLite file under tmp_path.
They pin the enqueue dedup rule, the ordering and filtering of pending lookups,
the attempt and terminal-state bookkeeping, the counts summary, and restart
durability. A raw sqlite3 reader helper is used where a value is only
reachable through a terminal row that next_due intentionally skips.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from helpers import make_video_entry, read_queue_row
from tldw.feed import VideoEntry
from tldw.queue import (
    QueueStore,
    TerminalState,
    inspect_routing_counts,
    open_store,
)


def test_circuit_migration_restart_and_recovery(tmp_path: Path) -> None:
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)
    store.enqueue(make_video_entry("pending"), now=1)
    original = store.next_due(now=2)
    store.close()
    db = sqlite3.connect(path)
    db.execute("DROP TABLE youtube_circuit")
    db.close()

    store = open_store(path)
    assert store.read_circuit().failure_count == 0
    store.open_circuit(
        blocked_until=901, failure_count=1, reason="HTTP 429", now=1, topic_id="news"
    )
    store.close()

    store = open_store(path)
    state = store.read_circuit()
    assert state.blocked_until == 901
    assert state.failure_count == 1
    assert state.reason == "HTTP 429"
    assert state.topic_id == "news"
    store.reset_circuit(now=902)
    store.close()

    store = open_store(path)
    recovered = store.read_circuit()
    assert recovered.blocked_until == recovered.failure_count == 0
    assert recovered.reason is None
    assert recovered.last_failure_at == 1
    assert recovered.last_success_at == 902
    assert store.next_due(now=902) == original
    store.close()


def test_routing_counts_match_offline_inspection(tmp_path: Path) -> None:
    """Count live outbox entries once on their own topics in both queue readers."""
    path = tmp_path / "queue.sqlite3"
    with closing(open_store(path)) as store:
        store.enqueue(make_video_entry("pending-one"), topic_id="news")
        store.enqueue(make_video_entry("pending-two"), topic_id="news")
        store.enqueue(make_video_entry("failed"), topic_id="news")
        store.mark_terminal(
            "failed", TerminalState.GIVE_UP_AUDIO, failure_alert=("download", "error")
        )
        store.enqueue_failure_alert("failed", "compress", "error", False)
        store.mark_failure_alert_sent("failed", "compress")
        store.enqueue_failure_alert("missing-video", "download", "error", False)

        store.open_circuit(
            blocked_until=901, failure_count=1, reason="HTTP 429", now=1, topic_id="news"
        )
        opening_alert = store.next_circuit_alert(topic_ids=["news"])
        assert opening_alert is not None
        store.mark_circuit_alert_sent(opening_alert.id)
        store.reset_circuit(now=902)
        store.open_circuit(
            blocked_until=1803,
            failure_count=1,
            reason="HTTP 429",
            now=903,
            topic_id="circuit-only",
        )
        runtime_counts = store.routing_counts()

    assert runtime_counts == {"news": (2, 2), "circuit-only": (0, 1)}
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert inspect_routing_counts(path) == runtime_counts
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_open_store_creates_db_file_when_missing(tmp_path: Path) -> None:
    """Opening a store at a nonexistent path creates the database file."""
    # Arrange
    path = tmp_path / "queue.sqlite3"

    # Act
    store = open_store(path)

    # Assert
    assert path.exists()
    store.close()


def test_open_store_creates_parent_directory(tmp_path: Path) -> None:
    """A path whose parent does not exist has the parent created for it."""
    # Arrange
    path = tmp_path / "nested" / "deeper" / "queue.sqlite3"

    # Act
    store = open_store(path)

    # Assert
    assert path.parent.is_dir()
    assert path.exists()
    store.close()


def test_open_store_sets_wal_journal_mode(tmp_path: Path) -> None:
    """The store enables WAL journaling for reader/writer concurrency."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)
    conn = sqlite3.connect(str(path))

    # Act
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()

    # Assert
    assert mode == "wal"
    store.close()


def test_enqueue_returns_true_then_false_for_duplicate(tmp_path: Path) -> None:
    """The same video enqueued twice inserts once."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    entry = make_video_entry()

    # Act
    first = store.enqueue(entry, now=100.0)
    second = store.enqueue(entry, now=200.0)

    # Assert
    assert first is True
    assert second is False
    store.close()


def test_enqueue_many_commits_ordered_results_with_shared_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Readers see only the full batch, and duplicate IDs keep their first route."""
    path = tmp_path / "queue.sqlite3"
    now = 100.0

    def clock() -> float:
        """Return a different time on each call so per-row timing cannot pass."""
        nonlocal now
        sampled = now
        now += 1
        return sampled

    monkeypatch.setattr(time, "time", clock)
    with closing(open_store(path)) as store, closing(sqlite3.connect(path)) as reader:
        store.enqueue(make_video_entry("existing"), now=20, topic_id="original")
        assert store.enqueue_many([], now=20) == []

        def entries() -> Iterator[tuple[VideoEntry, str]]:
            """Check that the first insert is still invisible during iteration."""
            yield make_video_entry("first"), "news"
            assert reader.execute("SELECT video_id FROM videos").fetchall() == [
                ("existing",)
            ]
            yield make_video_entry("existing"), "ignored"
            yield make_video_entry("first"), "ignored"
            yield make_video_entry("second"), "sports"

        assert store.enqueue_many(entries(), delay_seconds=30) == [
            True, False, False, True
        ]
        assert now == 101
        assert reader.execute(
            "SELECT video_id, topic_id, enqueued_at, next_attempt_at "
            "FROM videos ORDER BY video_id"
        ).fetchall() == [
            ("existing", "original", 20, 20),
            ("first", "news", 100, 130),
            ("second", "sports", 100, 130),
        ]


def test_enqueue_many_rolls_back_on_sql_error(tmp_path: Path) -> None:
    """An insert failure leaves existing rows untouched and commits no prefix."""
    path = tmp_path / "queue.sqlite3"
    with closing(open_store(path)) as store, closing(sqlite3.connect(path)) as writer:
        store.enqueue(make_video_entry("existing"), now=10)
        writer.execute("CREATE UNIQUE INDEX unique_topic ON videos(topic_id)")
        first = make_video_entry("first")
        with pytest.raises(sqlite3.IntegrityError, match=r"UNIQUE.*videos\.topic_id"):
            store.enqueue_many([(first, "news"), (make_video_entry("second"), "news")])

        assert store.counts() == {"pending": 1}
        assert store.enqueue(first, topic_id="news") is True
        assert writer.execute(
            "SELECT video_id FROM videos ORDER BY video_id"
        ).fetchall() == [("existing",), ("first",)]


def test_enqueue_many_rolls_back_on_iterable_error(tmp_path: Path) -> None:
    """An input iterable that raises cannot leave a partial batch behind."""

    def broken_entries() -> Iterator[tuple[VideoEntry, str]]:
        """Raise after the first value has reached SQLite."""
        yield make_video_entry("first"), "news"
        raise ValueError("cannot read another entry")

    with closing(open_store(tmp_path / "queue.sqlite3")) as store:
        with pytest.raises(ValueError, match="cannot read another entry"):
            store.enqueue_many(broken_entries())
        assert store.counts() == {"pending": 0}


def test_enqueue_persists_all_fields(tmp_path: Path) -> None:
    """A fresh record carries the entry fields and the initial queue values."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    entry = make_video_entry("abc123", published="2026-01-01T00:00:00+00:00")

    # Act
    store.enqueue(entry, now=100.0)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.video_id == "abc123"
    assert record.url == entry.url
    assert record.channel_id == entry.channel_id
    assert record.channel_name == entry.channel_name
    assert record.title == entry.title
    assert record.published == "2026-01-01T00:00:00+00:00"
    assert record.enqueued_at == 100.0
    assert record.attempts == 0
    assert record.last_attempt_at is None
    assert record.next_attempt_at == 100.0
    assert record.transcript_path is None
    assert record.audio_path is None
    assert record.terminal_state is None
    assert record.detail is None
    assert record.rate_limit_streak == 0
    store.close()


def test_enqueue_with_default_now_uses_time_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When now is omitted the enqueue timestamps come from time.time()."""
    # Arrange
    fixed = 1234.5
    monkeypatch.setattr(time, "time", lambda: fixed)
    store = open_store(tmp_path / "queue.sqlite3")

    # Act
    store.enqueue(make_video_entry())
    record = store.next_due()

    # Assert
    assert record is not None
    assert record.enqueued_at == fixed
    assert record.next_attempt_at == fixed
    store.close()


def test_next_due_returns_oldest_first(tmp_path: Path) -> None:
    """The record with the smallest next_attempt_at is returned first."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    for index, video_id in enumerate(["oldest", "middle", "newest"]):
        store.enqueue(make_video_entry(video_id), now=100.0 + index)

    # Act
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.video_id == "oldest"
    store.close()


def test_next_due_skips_future_records(tmp_path: Path) -> None:
    """A record scheduled in the future is not returned yet."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    now = time.time()
    store.enqueue(make_video_entry(), now=now + 999)

    # Act
    record = store.next_due(now=now)

    # Assert
    assert record is None
    store.close()


def test_next_due_skips_terminal_records(tmp_path: Path) -> None:
    """A record with a terminal state is never returned by next_due."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry("done"), now=100.0)
    store.enqueue(make_video_entry("pending"), now=101.0)
    store.mark_terminal("done", TerminalState.DONE)

    # Act
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.video_id == "pending"
    store.close()


def test_next_due_returns_none_when_empty(tmp_path: Path) -> None:
    """An empty queue yields None."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")

    # Act
    record = store.next_due()

    # Assert
    assert record is None
    store.close()


def test_next_pending_returns_earliest_future_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pending lookup finds the earliest next attempt before it becomes due."""
    now = 100.0
    monkeypatch.setattr(time, "time", lambda: now)
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry("later"), now=now, delay_seconds=30.0)
    store.enqueue(make_video_entry("earlier"), now=now, delay_seconds=20.0)

    record = store.next_pending()

    assert record is not None
    assert record.video_id == "earlier"
    assert record.next_attempt_at == 120.0
    assert store.next_due() is None
    assert store.next_due(now=120.0) == record
    store.close()


@pytest.mark.parametrize(
    ("audio_path", "transcript_path"),
    [("/cached.webm", None), (None, "/cached.vtt")],
    ids=["audio", "transcript"],
)
def test_next_pending_filters_by_topic_cache_and_state(
    tmp_path: Path, audio_path: str | None, transcript_path: str | None
) -> None:
    """Earlier rows that fail any filter cannot hide the first eligible row."""
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry("done"), now=100.0, topic_id="news")
    store.enqueue(make_video_entry("other-topic"), now=101.0, topic_id="other")
    store.enqueue(make_video_entry("uncached"), now=102.0, topic_id="news")
    store.enqueue(make_video_entry("eligible"), now=103.0, topic_id="news")
    for video_id in ("done", "other-topic", "eligible"):
        store.reschedule(video_id, audio_path=audio_path, transcript_path=transcript_path)
    store.mark_terminal("done", TerminalState.DONE)
    topic_ids = {"news", "sports"}

    record = store.next_pending(topic_ids=topic_ids, cached_only=True)

    assert record is not None
    assert record.video_id == "eligible"
    assert store.next_due(now=103.0, topic_ids=topic_ids, cached_only=True) == record
    store.close()


def test_next_pending_returns_none_for_empty_topic_set(tmp_path: Path) -> None:
    """An explicit empty topic set matches no rows even when the queue isn't empty."""
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)

    assert store.next_pending(topic_ids=set()) is None
    store.close()


def test_mark_attempt_bumps_attempts_and_sets_last_attempt_at(tmp_path: Path) -> None:
    """One mark_attempt increments the count and records the attempt time."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)

    # Act
    store.mark_attempt("dQw4w9WgXcQ", now=42.0)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.attempts == 1
    assert record.last_attempt_at == 42.0
    store.close()


def test_mark_llm_attempt_counts_llm_calls_without_touching_attempts(
    tmp_path: Path,
) -> None:
    """Each LLM call bumps llm_attempts and leaves the download probe count alone."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.mark_attempt("dQw4w9WgXcQ", now=100.0)

    # Act
    store.mark_llm_attempt("dQw4w9WgXcQ")
    store.mark_llm_attempt("dQw4w9WgXcQ")
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.llm_attempts == 2
    assert record.attempts == 1
    store.close()


def test_existing_database_gains_llm_attempts_column_defaulting_to_zero(
    tmp_path: Path,
) -> None:
    """A queue created before llm_attempts existed opens with the column at 0."""
    # Arrange: a videos table with the columns that predate llm_attempts.
    path = tmp_path / "queue.sqlite3"
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE videos ("
        " video_id TEXT PRIMARY KEY, url TEXT NOT NULL, channel_id TEXT NOT NULL,"
        " channel_name TEXT NOT NULL, title TEXT NOT NULL, published TEXT,"
        " enqueued_at REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,"
        " last_attempt_at REAL, next_attempt_at REAL NOT NULL,"
        " transcript_path TEXT, audio_path TEXT, terminal_state TEXT, detail TEXT,"
        " rate_limit_streak INTEGER NOT NULL DEFAULT 0,"
        " topic_id TEXT NOT NULL DEFAULT 'default')"
    )
    conn.execute(
        "INSERT INTO videos (video_id, url, channel_id, channel_name, title,"
        " enqueued_at, next_attempt_at) VALUES"
        " ('dQw4w9WgXcQ', 'https://example.test', 'chan', 'Chan', 'Title', 1, 1)"
    )
    conn.commit()
    conn.close()

    # Act
    store = open_store(path)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.llm_attempts == 0
    store.close()


def test_mark_attempt_with_default_now_uses_time_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting now makes last_attempt_at come from time.time()."""
    # Arrange
    fixed = 777.0
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    monkeypatch.setattr(time, "time", lambda: fixed)

    # Act
    store.mark_attempt("dQw4w9WgXcQ")
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.last_attempt_at == fixed
    store.close()


def test_mark_attempt_updates_next_attempt_at_when_provided(tmp_path: Path) -> None:
    """A provided next_attempt_at replaces the stored schedule."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)

    # Act
    store.mark_attempt("dQw4w9WgXcQ", now=120.0, next_attempt_at=500.0)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.next_attempt_at == 500.0
    store.close()


def test_mark_attempt_preserves_existing_next_attempt_at_when_not_provided(
    tmp_path: Path,
) -> None:
    """Omitting next_attempt_at leaves the existing schedule in place."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)

    # Act
    store.mark_attempt("dQw4w9WgXcQ", now=120.0, next_attempt_at=None)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.next_attempt_at == 100.0
    store.close()


def test_mark_attempt_sets_transcript_path_when_provided(tmp_path: Path) -> None:
    """A provided transcript_path is stored on the record."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)

    # Act
    store.mark_attempt(
        "dQw4w9WgXcQ", now=120.0, transcript_path="/tmp/abc123.vtt"
    )
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.transcript_path == "/tmp/abc123.vtt"
    store.close()


def test_mark_attempt_preserves_transcript_path_when_not_provided(
    tmp_path: Path,
) -> None:
    """Omitting transcript_path leaves an existing path in place."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.mark_attempt("dQw4w9WgXcQ", now=110.0, transcript_path="/tmp/abc123.vtt")

    # Act
    store.mark_attempt("dQw4w9WgXcQ", now=120.0, transcript_path=None)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.transcript_path == "/tmp/abc123.vtt"
    store.close()


def test_reschedule_updates_next_attempt_at_without_incrementing_attempts(
    tmp_path: Path,
) -> None:
    """reschedule changes the schedule but leaves attempts alone."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.mark_attempt("dQw4w9WgXcQ", now=110.0)
    store.mark_attempt("dQw4w9WgXcQ", now=120.0)

    # Act
    store.reschedule("dQw4w9WgXcQ", next_attempt_at=999.0)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.attempts == 2
    assert record.next_attempt_at == 999.0
    store.close()


def test_reschedule_updates_transcript_path_without_incrementing_attempts(
    tmp_path: Path,
) -> None:
    """reschedule stores a transcript path without touching attempts."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.mark_attempt("dQw4w9WgXcQ", now=110.0)

    # Act
    store.reschedule("dQw4w9WgXcQ", transcript_path="/tmp/abc123.vtt")
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.attempts == 1
    assert record.transcript_path == "/tmp/abc123.vtt"
    store.close()


def test_reschedule_updates_rate_limit_streak(tmp_path: Path) -> None:
    """reschedule bumps the streak without touching attempts."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.reschedule("dQw4w9WgXcQ", rate_limit_streak=3)

    # Act
    store.reschedule("dQw4w9WgXcQ", rate_limit_streak=4)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.rate_limit_streak == 4
    assert record.attempts == 0
    store.close()


def test_reschedule_partial_update_leaves_other_fields_unchanged(
    tmp_path: Path,
) -> None:
    """A reschedule that names one column leaves the others as they were."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.reschedule(
        "dQw4w9WgXcQ",
        next_attempt_at=200.0,
        transcript_path="/tmp/a.vtt",
        rate_limit_streak=2,
    )

    # Act
    store.reschedule("dQw4w9WgXcQ", next_attempt_at=300.0)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.next_attempt_at == 300.0
    assert record.transcript_path == "/tmp/a.vtt"
    assert record.rate_limit_streak == 2
    store.close()


def test_reschedule_with_no_args_is_a_noop(tmp_path: Path) -> None:
    """A reschedule with no arguments changes nothing at all."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.reschedule(
        "dQw4w9WgXcQ",
        next_attempt_at=200.0,
        transcript_path="/tmp/a.vtt",
        rate_limit_streak=2,
    )

    # Act
    store.reschedule("dQw4w9WgXcQ")
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.next_attempt_at == 200.0
    assert record.transcript_path == "/tmp/a.vtt"
    assert record.rate_limit_streak == 2
    assert record.attempts == 0
    assert record.last_attempt_at is None
    store.close()


def test_mark_terminal_excludes_from_next_due(tmp_path: Path) -> None:
    """A terminal record is skipped by next_due."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry("gone"), now=100.0)

    # Act
    store.mark_terminal("gone", TerminalState.GIVE_UP_UNAVAILABLE)
    record = store.next_due(now=1e12)

    # Assert
    assert record is None
    store.close()


def test_mark_terminal_stores_detail(tmp_path: Path) -> None:
    """The detail passed to mark_terminal survives a reopen."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)
    store.enqueue(make_video_entry(), now=100.0)

    # Act
    store.mark_terminal("dQw4w9WgXcQ", TerminalState.DONE, detail="posted to discord")
    store.close()
    reopened = open_store(path)
    row = read_queue_row(path, "dQw4w9WgXcQ")

    # Assert
    assert row["detail"] == "posted to discord"
    assert row["terminal_state"] == "DONE"
    reopened.close()


def test_counts_groups_by_state(tmp_path: Path) -> None:
    """Counts report pending and each terminal state separately."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    for index in range(5):
        store.enqueue(make_video_entry(f"vid{index}"), now=100.0 + index)
    store.mark_terminal("vid0", TerminalState.DONE)
    store.mark_terminal("vid1", TerminalState.DONE)
    store.mark_terminal("vid2", TerminalState.GIVE_UP_NEVER)

    # Act
    counts = store.counts()

    # Assert
    assert counts == {"pending": 2, "DONE": 2, "GIVE_UP_NEVER": 1}
    store.close()


def test_counts_includes_pending_key_even_when_zero(tmp_path: Path) -> None:
    """An empty store still reports a zero pending count."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")

    # Act
    counts = store.counts()

    # Assert
    assert counts == {"pending": 0}
    store.close()


def test_counts_includes_unknown_terminal_state(tmp_path: Path) -> None:
    """A state written by a newer version is reported rather than dropped."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "INSERT INTO videos "
            "(video_id, url, channel_id, channel_name, title, enqueued_at, "
            " attempts, next_attempt_at, terminal_state) "
            "VALUES ('future', 'u', 'c', 'n', 't', 1.0, 0, 1.0, 'FUTURE_STATE')"
        )
        conn.commit()
    finally:
        conn.close()

    # Act
    counts = store.counts()

    # Assert
    assert counts == {"pending": 0, "FUTURE_STATE": 1}
    store.close()


def test_store_survives_reopen(tmp_path: Path) -> None:
    """Queue contents and details persist across a close and reopen."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)
    store.enqueue(make_video_entry("kept"), now=100.0)
    store.enqueue(make_video_entry("done"), now=101.0)

    # Act
    store.mark_terminal("done", TerminalState.DONE, detail="finished")
    store.close()
    reopened = open_store(path)
    counts = reopened.counts()
    row = read_queue_row(path, "done")

    # Assert
    assert counts == {"pending": 1, "DONE": 1}
    assert row["detail"] == "finished"
    reopened.close()


def test_close_is_idempotent(tmp_path: Path) -> None:
    """Closing twice does not raise."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")

    # Act / Assert
    store.close()
    store.close()


async def test_store_enforces_connection_thread_affinity(tmp_path: Path) -> None:
    """A failed wrong-thread close must not mark the owning store closed."""
    with closing(open_store(tmp_path / "queue.sqlite3")) as store:
        with pytest.raises(sqlite3.ProgrammingError):
            await asyncio.to_thread(store.counts)
        with pytest.raises(sqlite3.ProgrammingError):
            await asyncio.to_thread(store.close)
        assert store.counts() == {"pending": 0}


def test_operations_after_close_raise_runtime_error(tmp_path: Path) -> None:
    """Every public operation rejects use after close."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.close()

    # Act / Assert
    with pytest.raises(RuntimeError):
        store.enqueue(make_video_entry("other"))
    with pytest.raises(RuntimeError):
        store.enqueue_many([])
    with pytest.raises(RuntimeError):
        store.next_due()
    with pytest.raises(RuntimeError):
        store.mark_attempt("dQw4w9WgXcQ")
    with pytest.raises(RuntimeError):
        store.mark_terminal("dQw4w9WgXcQ", TerminalState.DONE)
    with pytest.raises(RuntimeError):
        store.counts()


def test_open_store_returns_queue_store(tmp_path: Path) -> None:
    """open_store is the documented factory for QueueStore."""
    # Arrange
    path = tmp_path / "queue.sqlite3"

    # Act
    store = open_store(path)

    # Assert
    assert isinstance(store, QueueStore)
    store.close()


def test_open_store_closes_connection_if_schema_setup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after sqlite3.connect still releases the partial store's connection."""
    path = tmp_path / "corrupt.sqlite3"
    path.write_bytes(b"not a SQLite database")
    connect = sqlite3.connect
    connections: list[sqlite3.Connection] = []

    def capture_connection(database: str) -> sqlite3.Connection:
        """Keep the actual connection available to check explicit cleanup."""
        connection = connect(database)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", capture_connection)
    with pytest.raises(sqlite3.DatabaseError, match="not a database"):
        open_store(path)

    (connection,) = connections
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")


def test_enqueue_with_delay_pushes_next_attempt_at(tmp_path: Path) -> None:
    """A delay_seconds value pushes the first probe into the future."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)

    # Act
    store.enqueue(make_video_entry(), now=100.0, delay_seconds=300.0)
    before = store.next_due(now=399.0)
    due = store.next_due(now=400.0)
    row = read_queue_row(path, "dQw4w9WgXcQ")

    # Assert
    assert before is None
    assert due is not None
    assert due.video_id == "dQw4w9WgXcQ"
    assert row["next_attempt_at"] == 400.0
    store.close()


def test_enqueue_with_default_delay_is_immediate(tmp_path: Path) -> None:
    """Omitting delay_seconds leaves the first probe due immediately."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)

    # Act
    store.enqueue(make_video_entry(), now=100.0)
    due = store.next_due(now=100.0)
    row = read_queue_row(path, "dQw4w9WgXcQ")

    # Assert
    assert due is not None
    assert due.video_id == "dQw4w9WgXcQ"
    assert row["next_attempt_at"] == 100.0
    store.close()


def test_enqueue_duplicate_with_delay_preserves_original_schedule(
    tmp_path: Path,
) -> None:
    """An ignored duplicate must not push the original schedule."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    store = open_store(path)
    store.enqueue(make_video_entry(), now=100.0, delay_seconds=300.0)

    # Act
    second = store.enqueue(make_video_entry(), now=200.0, delay_seconds=600.0)
    row = read_queue_row(path, "dQw4w9WgXcQ")

    # Assert
    assert second is False
    assert row["enqueued_at"] == 100.0
    assert row["next_attempt_at"] == 400.0
    store.close()


def test_enqueue_with_zero_delay_equivalent_to_default(tmp_path: Path) -> None:
    """An explicit zero delay schedules the first probe the same as no delay."""
    # Arrange
    explicit_store = open_store(tmp_path / "explicit.sqlite3")
    default_store = open_store(tmp_path / "default.sqlite3")

    # Act
    explicit_store.enqueue(make_video_entry(), now=100.0, delay_seconds=0.0)
    default_store.enqueue(make_video_entry(), now=200.0)
    explicit_due = explicit_store.next_due(now=100.0)
    default_due = default_store.next_due(now=200.0)
    explicit_row = read_queue_row(tmp_path / "explicit.sqlite3", "dQw4w9WgXcQ")
    default_row = read_queue_row(tmp_path / "default.sqlite3", "dQw4w9WgXcQ")

    # Assert
    assert explicit_due is not None
    assert default_due is not None
    assert explicit_row["next_attempt_at"] == 100.0
    assert explicit_row["next_attempt_at"] == explicit_row["enqueued_at"]
    assert default_row["next_attempt_at"] == 200.0
    assert default_row["next_attempt_at"] == default_row["enqueued_at"]
    explicit_store.close()
    default_store.close()


def test_audio_path_defaults_to_none_on_new_record(tmp_path: Path) -> None:
    """A freshly enqueued record has no audio path yet."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")

    # Act
    store.enqueue(make_video_entry(), now=100.0)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.audio_path is None
    store.close()


def test_mark_attempt_sets_audio_path_when_provided(tmp_path: Path) -> None:
    """A provided audio_path is stored and the attempt still counts."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)

    # Act
    store.mark_attempt(
        "dQw4w9WgXcQ", now=120.0, audio_path="/data/audio/abc.webm"
    )
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.audio_path == "/data/audio/abc.webm"
    assert record.attempts == 1
    store.close()


def test_mark_attempt_preserves_audio_path_when_not_provided(
    tmp_path: Path,
) -> None:
    """Omitting audio_path leaves an existing path in place."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.mark_attempt("dQw4w9WgXcQ", now=110.0, audio_path="/data/audio/abc.webm")

    # Act
    store.mark_attempt("dQw4w9WgXcQ", now=120.0, audio_path=None)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.audio_path == "/data/audio/abc.webm"
    store.close()


def test_mark_attempt_bumps_attempts_when_setting_audio_path(
    tmp_path: Path,
) -> None:
    """Setting audio_path through mark_attempt still counts one attempt."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)

    # Act
    store.mark_attempt("dQw4w9WgXcQ", now=130.0, audio_path="/path")
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.attempts == 1
    assert record.last_attempt_at == 130.0
    store.close()


def test_reschedule_updates_audio_path_without_incrementing_attempts(
    tmp_path: Path,
) -> None:
    """reschedule stores an audio path without touching attempts or time."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.mark_attempt("dQw4w9WgXcQ", now=110.0)

    # Act
    store.reschedule("dQw4w9WgXcQ", audio_path="/data/audio/abc.webm")
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.attempts == 1
    assert record.audio_path == "/data/audio/abc.webm"
    assert record.last_attempt_at == 110.0
    store.close()


def test_reschedule_preserves_audio_path_when_not_provided(
    tmp_path: Path,
) -> None:
    """A reschedule without audio_path leaves the existing path alone."""
    # Arrange
    store = open_store(tmp_path / "queue.sqlite3")
    store.enqueue(make_video_entry(), now=100.0)
    store.reschedule("dQw4w9WgXcQ", audio_path="/x.webm")

    # Act
    store.reschedule("dQw4w9WgXcQ", next_attempt_at=999.0)
    record = store.next_due(now=1e12)

    # Assert
    assert record is not None
    assert record.audio_path == "/x.webm"
    assert record.next_attempt_at == 999.0
    store.close()


def test_open_store_migrates_old_db_to_add_audio_path(tmp_path: Path) -> None:
    """A database written before audio_path existed gains the column on open."""
    # Arrange
    path = tmp_path / "queue.sqlite3"
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE videos ("
            " video_id TEXT PRIMARY KEY,"
            " url TEXT NOT NULL,"
            " channel_id TEXT NOT NULL,"
            " channel_name TEXT NOT NULL,"
            " title TEXT NOT NULL,"
            " published TEXT,"
            " enqueued_at REAL NOT NULL,"
            " attempts INTEGER NOT NULL DEFAULT 0,"
            " last_attempt_at REAL,"
            " next_attempt_at REAL NOT NULL,"
            " transcript_path TEXT,"
            " terminal_state TEXT,"
            " detail TEXT,"
            " rate_limit_streak INTEGER NOT NULL DEFAULT 0"
            ")"
        )
        conn.execute(
            "INSERT INTO videos "
            "(video_id, url, channel_id, channel_name, title, enqueued_at, "
            " attempts, next_attempt_at) "
            "VALUES ('old', 'u', 'c', 'n', 't', 100.0, 0, 100.0)"
        )
        conn.commit()
    finally:
        conn.close()

    # Act
    store = open_store(path)
    columns_conn = sqlite3.connect(str(path))
    try:
        columns = [
            column[1]
            for column in columns_conn.execute("PRAGMA table_info(videos)").fetchall()
        ]
    finally:
        columns_conn.close()
    record = store.next_due(now=1e12)

    # Assert
    assert "audio_path" in columns
    assert record is not None
    assert record.audio_path is None
    store.close()
