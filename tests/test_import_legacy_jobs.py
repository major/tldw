"""Exercise legacy imports with a real SQLite file and a mocked AWS client."""

import importlib
import sqlite3
from contextlib import closing
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from tldw.queue import open_store


@pytest.fixture
def database(tmp_path: Path) -> Path:
    """Create a queue with terminal history and private fields."""
    path = tmp_path / "legacy #?.sqlite"
    open_store(path).close()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            """INSERT INTO videos (
                video_id, url, channel_id, channel_name, title, published,
                enqueued_at, next_attempt_at, terminal_state, topic_id,
                transcript_path, audio_path, detail
            ) VALUES (
                'one', 'https://www.youtube.com/watch?v=one', 'channel', 'Channel',
                'Title', '2025-01-01', 1, 2, 'DONE', 'original',
                '/private/transcript', '/private/audio', 'https://private/webhook'
            )"""
        )
    return path


@pytest.fixture
def importer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the operator script from the scripts directory."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("import_legacy_jobs")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, importer: ModuleType) -> Mock:
    """Replace client creation so tests cannot contact AWS."""
    factory = Mock()
    monkeypatch.setattr(importer, "_client", factory)
    return factory


def test_dry_run_has_no_aws_side_effect(database: Path, client: Mock, importer: ModuleType, capsys):
    """Report eligible rows without constructing an AWS client."""
    assert importer.main(["--database", str(database), "--table", "jobs"]) == 0
    assert "eligible=1" in capsys.readouterr().out
    client.assert_not_called()


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE videos SET terminal_state = NULL",
        "UPDATE videos SET terminal_state = 'UNKNOWN'",
        "UPDATE videos SET video_id = ' '",
        "UPDATE videos SET video_id = NULL",
        "INSERT INTO failure_alerts VALUES ('one', 'download', 'private', 0, 1, NULL)",
    ],
)
def test_pending_or_unsent_fails_before_writes(
    database: Path, client: Mock, importer: ModuleType, sql: str
):
    """Reject an invalid snapshot before constructing the client."""
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(sql)

    assert importer.main(
        ["--database", str(database), "--table", "jobs", "--apply"]
    ) != 0
    client.assert_not_called()


def test_import_is_idempotent_and_preserves_fields(
    database: Path, client: Mock, importer: ModuleType
):
    """Use identical conditional updates across runs and only fill missing metadata."""
    args = ["--database", str(database), "--table", "jobs", "--apply"]
    assert importer.main(args) == 0
    assert importer.main(args) == 0

    first, second = client.return_value.update_item.call_args_list
    assert first == second
    update = first.kwargs
    assert update["TableName"] == "jobs"
    assert update["Key"] == {"video_id": {"S": "one"}}
    names = update["ExpressionAttributeNames"]
    values = update["ExpressionAttributeValues"]
    expression = update["UpdateExpression"].removeprefix("SET ")
    condition = update["ConditionExpression"]
    for field in ("topic_id", "channel_id", "channel_name", "title", "published", "url", "enqueued_at"):
        alias = next(alias for alias, name in names.items() if name == field)
        assert f"{alias} = if_not_exists({alias}," in expression
    assert "attribute_not_exists(video_id)" in condition
    assert "#status = :pending AND attempts = :zero" in condition
    assert "(#status = :legacy AND legacy_terminal_state = :terminal)" in condition
    assert "#status = :legacy, legacy_terminal_state = :terminal" in expression
    assert values[":pending"] == {"S": "pending"}
    assert values[":zero"] == {"N": "0"}
    assert values[":terminal"] == {"S": "DONE"}
    assert values[":legacy"] == {"S": "legacy_terminal"}
    assert {"S": "original"} in values.values()
    assert "private" not in repr(update)


def test_conflict_aborts_without_claiming_success(
    database: Path, client: Mock, importer: ModuleType, capsys
):
    """Stop at the first refused write and report counts without record details."""
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            """INSERT INTO videos (
                video_id, url, channel_id, channel_name, title,
                enqueued_at, next_attempt_at, terminal_state
            ) VALUES ('two', 'url', 'channel', 'Channel', 'Title', 1, 2, 'DONE')"""
        )
    client.return_value.update_item.side_effect = RuntimeError("private conflict")

    assert importer.main(
        ["--database", str(database), "--table", "jobs", "--apply"]
    ) != 0
    client.return_value.update_item.assert_called_once()
    output = capsys.readouterr()
    assert "applied=0" in output.out + output.err
    assert "private" not in output.out + output.err
