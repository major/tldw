"""Exercise durable scheduler ownership and video claims against SQLite."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import pytest

from helpers import make_video_entry, read_queue_row
from tldw.queue import TerminalState, open_store


def test_exclusive_processing_owner_and_distinct_claims(tmp_path: Path) -> None:
    """Stores share one lock even through a symlink; one owner can claim two jobs."""
    path = tmp_path / "queue.sqlite3"
    lock_path = path.with_name(path.name + ".processing.lock")
    alias = tmp_path / "alias.sqlite3"
    alias.symlink_to(path)

    with closing(open_store(path)) as owner, closing(open_store(alias)) as writer:
        assert owner.start_processing() is True
        assert owner.start_processing() is False
        assert writer.start_processing() is False
        writer.stop_processing()
        lock_inode = lock_path.stat().st_ino

        assert writer.enqueue(make_video_entry("second"), now=11)
        assert writer.enqueue(make_video_entry("first"), now=10)
        first = owner.claim_due(11)
        assert first is not None and first.video_id == "first"
        assert writer.start_processing() is False
        second = owner.claim_due(11)
        assert second is not None and second.video_id == "second"
        assert owner.claim_due(11) is None
        assert owner.next_processing_deadline() is None
        assert writer.next_due(11) == writer.next_pending() == first

        owner.stop_processing()
        assert lock_path.stat().st_ino == lock_inode
        assert writer.start_processing() is True
        assert writer.claim_due(11) == first
        writer.close()
        assert lock_path.stat().st_ino == lock_inode
        assert owner.start_processing() is True


def test_claim_operations_require_processing_ownership(tmp_path: Path) -> None:
    """Claim, release, and deadline calls reject an open store without the lock."""
    with closing(open_store(tmp_path / "queue.sqlite3")) as store:
        assert store.start_processing() is True
        store.stop_processing()
        with pytest.raises(RuntimeError, match="processing ownership"):
            store.claim_due(1, topic_ids=set())
        with pytest.raises(RuntimeError, match="processing ownership"):
            store.next_processing_deadline(topic_ids=set())
        with pytest.raises(RuntimeError, match="processing ownership"):
            store.release_claim("video")


def test_claim_filters_and_deadline(tmp_path: Path) -> None:
    """Only unclaimed pending jobs with the requested routing/cache are eligible."""
    with closing(open_store(tmp_path / "queue.sqlite3")) as store:
        assert store.start_processing()
        store.enqueue(make_video_entry("done"), now=10, topic_id="news")
        store.enqueue(make_video_entry("other"), now=11, topic_id="other")
        store.enqueue(make_video_entry("uncached"), now=12, topic_id="news")
        store.enqueue(make_video_entry("audio"), now=13, topic_id="news")
        store.enqueue(make_video_entry("transcript"), now=30, topic_id="sports")
        for video_id in ("done", "other", "audio"):
            store.reschedule(video_id, audio_path=f"/{video_id}.webm")
        store.mark_terminal("done", TerminalState.DONE)
        store.reschedule("transcript", transcript_path="/transcript.vtt")

        assert store.claim_due(30, topic_ids=set()) is None
        assert store.next_processing_deadline(topic_ids=set()) is None
        assert store.next_processing_deadline() == 11
        assert store.next_processing_deadline(topic_ids={"news"}) == 12
        topics = {"news", "sports"}
        assert store.next_processing_deadline(topic_ids=topics, cached_only=True) == 13
        audio = store.claim_due(13, topic_ids=topics, cached_only=True)
        assert audio is not None and audio.video_id == "audio"
        assert store.next_processing_deadline(topic_ids=topics, cached_only=True) == 30
        assert store.claim_due(29, topic_ids=topics, cached_only=True) is None
        transcript = store.claim_due(30, topic_ids=topics, cached_only=True)
        assert transcript is not None and transcript.video_id == "transcript"
        assert store.next_processing_deadline(topic_ids=topics, cached_only=True) is None

        store.reschedule("audio", next_attempt_at=50, detail="retry requested")
        store.release_claim("audio")
        store.release_claim("audio")
        assert store.next_processing_deadline(topic_ids=topics, cached_only=True) == 50
        assert store.claim_due(49, topic_ids=topics, cached_only=True) is None
        retried = store.claim_due(50, topic_ids=topics, cached_only=True)
        assert retried == replace(audio, next_attempt_at=50, detail="retry requested")


def test_abrupt_exit_recovers_committed_claim_and_preserves_stage_paths(
    tmp_path: Path,
) -> None:
    """A new process can reclaim a crashed owner's job at the stored retry time."""
    path = tmp_path / "queue.sqlite3"
    with closing(open_store(path)) as store:
        store.enqueue(make_video_entry("cached"), now=10)
        store.mark_attempt("cached", now=12, audio_path="/cached.webm")
        store.mark_llm_attempt("cached")
        store.reschedule("cached", next_attempt_at=42, transcript_path="/cached.vtt")

    subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""\
                import os
                import sys
                from pathlib import Path
                from tldw.queue import open_store

                store = open_store(Path(sys.argv[1]))
                assert store.start_processing()
                record = store.claim_due(42)
                assert record is not None and record.video_id == 'cached'
                os._exit(0)
                """),
            str(path),
        ],
        check=True,
        timeout=10,
    )

    assert read_queue_row(path, "cached")["claimed"] == 1
    with closing(open_store(path)) as recovered:
        expected = recovered.next_pending()
        assert expected is not None
        assert recovered.start_processing()
        assert read_queue_row(path, "cached")["claimed"] == 0
        assert recovered.next_processing_deadline(cached_only=True) == 42
        assert recovered.claim_due(41) is None
        claim = recovered.claim_due(42)
        assert claim == expected
        assert claim.audio_path == "/cached.webm"
        assert claim.transcript_path == "/cached.vtt"
        assert claim.attempts == claim.llm_attempts == 1


def test_processing_start_failure_unlocks_queue(tmp_path: Path) -> None:
    """A failed recovery transaction leaves the claim intact and releases the lock."""
    path = tmp_path / "queue.sqlite3"
    with closing(open_store(path)) as first, closing(open_store(path)) as second:
        first.enqueue(make_video_entry("interrupted"), now=1)
        with closing(sqlite3.connect(path)) as db:
            # Simulate a committed claim left behind by a terminated worker.
            with db:
                db.execute("UPDATE videos SET claimed = 1 WHERE video_id = 'interrupted'")
            db.execute(
                "CREATE TRIGGER reject_reset BEFORE UPDATE OF claimed ON videos "
                "WHEN OLD.claimed = 1 AND NEW.claimed = 0 BEGIN "
                "SELECT RAISE(ABORT, 'reset failed'); END"
            )
            with pytest.raises(sqlite3.IntegrityError, match="reset failed"):
                first.start_processing()
            assert read_queue_row(path, "interrupted")["claimed"] == 1
            db.execute("DROP TRIGGER reject_reset")
        assert second.start_processing()
        assert second.claim_due(1) is not None


def test_existing_queue_migrates_and_reopens_with_claims(tmp_path: Path) -> None:
    """An old pending row becomes claimable and the same migration can run on reopen."""
    path = tmp_path / "queue.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE videos ("
            "video_id TEXT PRIMARY KEY, url TEXT NOT NULL, channel_id TEXT NOT NULL, "
            "channel_name TEXT NOT NULL, title TEXT NOT NULL, published TEXT, "
            "enqueued_at REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, "
            "last_attempt_at REAL, next_attempt_at REAL NOT NULL, transcript_path TEXT, "
            "audio_path TEXT, terminal_state TEXT, detail TEXT, "
            "rate_limit_streak INTEGER NOT NULL DEFAULT 0, "
            "llm_attempts INTEGER NOT NULL DEFAULT 0, "
            "topic_id TEXT NOT NULL DEFAULT 'default')"
        )
        db.execute(
            "INSERT INTO videos (video_id, url, channel_id, channel_name, title, "
            "enqueued_at, next_attempt_at, audio_path) "
            "VALUES ('old', 'u', 'c', 'n', 't', 1, 2, '/old.webm')"
        )

    with closing(open_store(path)) as initial:
        assert read_queue_row(path, "old")["claimed"] == 0
        assert initial.start_processing()
        claim = initial.claim_due(2, cached_only=True)
        assert claim is not None
        assert claim.audio_path == "/old.webm"

    with closing(open_store(path)) as reopened:
        assert reopened.start_processing()
        assert reopened.claim_due(2, cached_only=True) == claim
