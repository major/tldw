"""Import drained SQLite terminal history before enabling the AWS worker."""

import argparse
import math
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

from tldw.queue import TerminalState

_METADATA = ("topic_id", "channel_id", "channel_name", "title", "published")
_TERMINAL = frozenset(TerminalState)


def _client() -> Any:
    """Create the DynamoDB client only on apply."""
    import boto3  # ty: ignore[import-not-found]

    return boto3.client("dynamodb")


def _snapshot(path: Path) -> tuple[list[sqlite3.Row], int]:
    """Check and read one consistent snapshot without changing the source."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """SELECT video_id, terminal_state, topic_id, channel_id, channel_name,
                      title, published, enqueued_at
               FROM videos ORDER BY video_id"""
        ).fetchall()
        unsent = db.execute(
            "SELECT COUNT(*) FROM failure_alerts WHERE sent_at IS NULL"
        ).fetchone()[0]
    return rows, unsent


def _valid(row: sqlite3.Row, seen: set[str]) -> bool:
    """Check terminal state, unique key, and serializable legacy metadata."""
    video_id = row["video_id"]
    if (
        not isinstance(video_id, str)
        or not video_id.strip()
        or len(video_id.encode()) > 2048
        or video_id in seen
    ):
        return False
    seen.add(video_id)
    enqueued_at = row["enqueued_at"]
    return (
        row["terminal_state"] in _TERMINAL
        and all(isinstance(row[field], str) for field in _METADATA if field != "published")
        and (row["published"] is None or isinstance(row["published"], str))
        and isinstance(enqueued_at, (int, float))
        and math.isfinite(enqueued_at)
    )


def _import_row(client: Any, table: str, row: sqlite3.Row) -> None:
    """Atomically stamp terminal history without overwriting existing metadata."""
    names = {"#status": "status"}
    values = {
        ":legacy": {"S": "legacy_terminal"},
        ":terminal": {"S": row["terminal_state"]},
        ":pending": {"S": "pending"},
        ":zero": {"N": "0"},
    }
    fields = ["#status = :legacy", "legacy_terminal_state = :terminal"]
    metadata = {field: {"S": row[field]} for field in _METADATA if row[field] is not None}
    metadata["enqueued_at"] = {"N": str(row["enqueued_at"])}
    # 🔒 Rebuild the public video URL rather than importing arbitrary old URLs.
    metadata["url"] = {"S": f"https://www.youtube.com/watch?v={quote(row['video_id'], safe='')}"}
    for field, value in metadata.items():
        alias, token = f"#{field}", f":{field}"
        names[alias], values[token] = field, value
        fields.append(f"{alias} = if_not_exists({alias}, {token})")
    client.update_item(
        TableName=table,
        Key={"video_id": {"S": row["video_id"]}},
        UpdateExpression="SET " + ", ".join(fields),
        ConditionExpression=(
            "attribute_not_exists(video_id) OR "
            "(#status = :pending AND attempts = :zero "
            "AND attribute_not_exists(legacy_terminal_state)) OR "
            "(#status = :legacy AND legacy_terminal_state = :terminal)"
        ),
        ExpressionAttributeNames=names,
        ExpressionAttributeValues=values,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the source, then report or apply the import."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--apply", action="store_true", help="write to DynamoDB")
    args = parser.parse_args(argv)
    try:
        rows, unsent = _snapshot(args.database)
    except (OSError, sqlite3.Error, ValueError):
        print("source_errors=1 applied=0")
        return 1
    seen: set[str] = set()
    invalid = sum(not _valid(row, seen) for row in rows)
    if invalid or unsent:
        print(f"invalid={invalid} unsent={unsent} applied=0")
        return 1
    applied = 0
    if args.apply and rows:
        try:
            client = _client()
            for row in rows:
                _import_row(client, args.table, row)
                applied += 1
        except Exception:
            print(f"eligible={len(rows)} applied={applied} errors=1")
            return 1
    print(f"eligible={len(rows)} applied={applied}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
