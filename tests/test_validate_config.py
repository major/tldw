"""Offline configuration preflight tests."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw.queue import open_store


def test_missing_queue_is_not_created(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A requested missing database fails without creating it."""
    from tldw.validate_config import main

    # Arrange
    database = tmp_path / "missing.sqlite"
    monkeypatch.delenv("TLDW_TOPICS_FILE", raising=False)
    # Act and assert
    with pytest.raises(SystemExit) as exc:
        main(["--queue-file", str(database)])
    assert exc.value.code != 0
    assert not database.exists()


@pytest.mark.parametrize("has_failure_outbox", [False, True])
def test_legacy_queue_is_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    has_failure_outbox: bool,
) -> None:
    """Inspect pre-topic queues without migrations or counting old retrying alerts."""
    from tldw.validate_config import main

    # Arrange: neither fixture has topic IDs or a circuit outbox.
    database = tmp_path / "queue.sqlite"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            "CREATE TABLE videos (video_id TEXT PRIMARY KEY, url TEXT NOT NULL, "
            "channel_id TEXT NOT NULL, channel_name TEXT NOT NULL, title TEXT NOT NULL, "
            "published TEXT, enqueued_at REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, "
            "last_attempt_at REAL, next_attempt_at REAL NOT NULL, transcript_path TEXT, "
            "terminal_state TEXT, detail TEXT)"
        )
        db.executemany(
            "INSERT INTO videos (video_id, url, channel_id, channel_name, title, "
            "enqueued_at, next_attempt_at, terminal_state) "
            "VALUES (?, 'url', 'channel', 'name', 'title', 1, 1, ?)",
            [("pending", None), ("failed", "GIVE_UP_AUDIO")],
        )
        if has_failure_outbox:
            db.execute(
                "CREATE TABLE failure_alerts (video_id TEXT NOT NULL, stage TEXT NOT NULL, "
                "reason TEXT NOT NULL, retrying INTEGER NOT NULL, created_at REAL NOT NULL, "
                "sent_at REAL, PRIMARY KEY (video_id, stage))"
            )
            db.executemany(
                "INSERT INTO failure_alerts VALUES ('failed', ?, 'error', ?, 1, ?)",
                [("old-retry", 1, None), ("sent", 0, 2), ("unsent", 0, None)],
            )
    before = database.read_bytes()
    monkeypatch.delenv("TLDW_TOPICS_FILE", raising=False)

    # Act and assert: preflight must match startup, which can migrate its own copy.
    main(["--queue-file", str(database)])
    expected_alerts = int(has_failure_outbox)
    assert f"{1 + expected_alerts} backlog reference(s)" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {database.name: before}
    runtime_copy = tmp_path / "runtime.sqlite"
    runtime_copy.write_bytes(before)
    with closing(open_store(runtime_copy)) as store:
        assert store.routing_counts() == {"default": (1, expected_alerts)}


def test_missing_queue_schema_exits_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unrelated SQLite database fails with a safe schema error and no writes."""
    from tldw.validate_config import main

    database = tmp_path / "private-marker.sqlite"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE videos (video_id TEXT, private_marker TEXT)")
    before = database.read_bytes()
    monkeypatch.delenv("TLDW_TOPICS_FILE", raising=False)

    with pytest.raises(SystemExit) as exc:
        main(["--queue-file", str(database)])

    assert exc.value.code == 1
    assert capsys.readouterr().err == "Configuration error: queue: missing required videos schema\n"
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {database.name: before}


def test_compare_legacy_allows_csv_only_in_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Migration comparison permits CSV while normal YAML validation rejects it."""
    from tldw.validate_config import main

    # Arrange
    channel = "UCabcdefghijklmnopqrstuv"
    path = tmp_path / "topics.yml"
    path.write_text(
        f"version: 1\ntopics:\n  default:\n    channels: [{{channel_id: {channel}}}]\n    prompt: {{builtin: trading}}\n    discord: {{webhook_env: TLDW_DISCORD_WEBHOOK_URL}}\n"
    )
    monkeypatch.setenv("TLDW_TOPICS_FILE", str(path))
    monkeypatch.setenv("TLDW_CHANNEL_IDS", channel)
    monkeypatch.setenv("TLDW_DISCORD_WEBHOOK_URL", "secret-value")
    # Act and assert
    with pytest.raises(SystemExit):
        main([])
    main(["--compare-legacy"])


def test_blocked_disabled_backlog_is_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A disabled topic with backlog and no destination fails without secrets."""
    from tldw.validate_config import main

    # Arrange
    path = tmp_path / "topics.yml"
    path.write_text(
        "version: 1\ntopics:\n  default: {enabled: false, channels: [], prompt: {builtin: trading}, discord: {webhook_env: MISSING}}\n"
    )
    database = tmp_path / "queue.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE videos (video_id TEXT, terminal_state TEXT)")
        db.execute("CREATE TABLE failure_alerts (video_id TEXT, sent_at REAL)")
        db.execute("INSERT INTO videos VALUES ('one', 'DONE')")
        db.execute("INSERT INTO failure_alerts VALUES ('one', NULL)")
    monkeypatch.setenv("TLDW_TOPICS_FILE", str(path))
    monkeypatch.delenv("TLDW_CHANNEL_IDS", raising=False)
    monkeypatch.delenv("MISSING", raising=False)
    monkeypatch.setenv("TLDW_DISCORD_WEBHOOK_URL", "secret-value")
    # Act and assert
    with pytest.raises(SystemExit):
        main(["--queue-file", str(database)])
    error = capsys.readouterr().err
    assert "blocked" in error
    assert "secret-value" not in error


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        "channels: null",
        "channels: [{channel_id: 123}]",
        "channels: [{channel_id: private-source-marker}]",
        "channels: [private-source-marker",
        "? [private-source-marker]\n: []\n",
    ],
)
def test_malformed_legacy_file_exits_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    content: str,
) -> None:
    """Legacy YAML and channel validation failures omit raw values in preflight."""
    from tldw.validate_config import main

    # Arrange
    path = tmp_path / "channels.yaml"
    path.write_text(content)
    monkeypatch.setenv("TLDW_CHANNELS_FILE", str(path))
    monkeypatch.delenv("TLDW_TOPICS_FILE", raising=False)
    monkeypatch.delenv("TLDW_CHANNEL_IDS", raising=False)
    # Act and assert
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert "Configuration error" in error
    assert "Traceback" not in error and "123" not in error
    assert "private-source-marker" not in error


@pytest.mark.parametrize("case", ["missing", "disabled", "wal", "wal_via_symlink"])
def test_queue_topic_references_and_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """Check missing topics, disabled destinations, and WAL refusal without writes."""
    from tldw.validate_config import main

    # Arrange
    path = tmp_path / "topics.yml"
    path.write_text(
        "version: 1\ntopics:\n  default:\n    enabled: false\n    channels: []\n"
        "    prompt: {builtin: trading}\n    discord: {webhook_env: WEBHOOK}\n"
    )
    database = tmp_path / "queue.sqlite"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE videos (video_id TEXT, terminal_state TEXT, topic_id TEXT)")
        db.execute(
            "INSERT INTO videos VALUES ('one', NULL, ?)",
            ("absent" if case == "missing" else "default",),
        )
    if case.startswith("wal"):
        (tmp_path / "queue.sqlite-wal").write_bytes(b"sentinel")
    if case == "wal_via_symlink":
        alias = tmp_path / "alias.sqlite"
        alias.symlink_to(database)
        database = alias
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setenv("TLDW_TOPICS_FILE", str(path))
    monkeypatch.setenv("WEBHOOK", "secret-value")
    monkeypatch.delenv("TLDW_CHANNEL_IDS", raising=False)
    # Act and assert
    if case == "disabled":
        main(["--queue-file", str(database)])
    else:
        with pytest.raises(SystemExit):
            main(["--queue-file", str(database)])
        diagnostic = (
            "WAL exists" if case.startswith("wal") else "backlog references a missing topic"
        )
        assert diagnostic in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("terminal", [False, True])
def test_legacy_preflight_rejects_nondefault_backlog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    terminal: bool,
) -> None:
    """Unsetting YAML must report blocked videos and terminal-video alerts."""
    from tldw.validate_config import main

    # Arrange
    database = tmp_path / "queue.sqlite"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            "CREATE TABLE videos (video_id TEXT, terminal_state TEXT, topic_id TEXT)"
        )
        db.execute("CREATE TABLE failure_alerts (video_id TEXT, sent_at REAL)")
        db.execute(
            "INSERT INTO videos VALUES ('one', ?, 'legal')",
            ("DONE" if terminal else None,),
        )
        if terminal:
            db.execute("INSERT INTO failure_alerts VALUES ('one', NULL)")
    before = database.read_bytes()
    monkeypatch.delenv("TLDW_TOPICS_FILE", raising=False)

    # Act
    with pytest.raises(SystemExit) as error:
        main(["--queue-file", str(database)])

    # Assert
    assert error.value.code == 1
    assert "nondefault backlog requires topic configuration" in capsys.readouterr().err
    assert database.read_bytes() == before


def test_circuit_only_backlog_requires_saved_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A circuit alert with no videos blocks preflight until its topic can drain."""
    from tldw.validate_config import main

    database = tmp_path / "queue.sqlite"
    with closing(open_store(database)) as store:
        store.open_circuit(
            blocked_until=901, failure_count=1, reason="HTTP 429", now=1, topic_id="news"
        )
    topics = tmp_path / "topics.yml"
    topics.write_text(
        "version: 1\ntopics:\n"
        "  default: {enabled: false, channels: [], prompt: {builtin: trading}, "
        "discord: {webhook_env: WEBHOOK_DEFAULT}}\n"
        "  news: {enabled: false, channels: [], prompt: {builtin: trading}, "
        "discord: {webhook_env: WEBHOOK_NEWS}}\n"
    )
    monkeypatch.setenv("TLDW_TOPICS_FILE", str(topics))
    monkeypatch.delenv("TLDW_CHANNEL_IDS", raising=False)
    monkeypatch.delenv("WEBHOOK_NEWS", raising=False)

    with pytest.raises(SystemExit) as exc:
        main(["--queue-file", str(database)])
    assert exc.value.code == 1
    assert "backlog for topic news is blocked by a missing destination" in capsys.readouterr().err

    monkeypatch.setenv("WEBHOOK_NEWS", "https://example.test/news")
    main(["--queue-file", str(database)])
    assert "1 backlog reference(s)" in capsys.readouterr().out
