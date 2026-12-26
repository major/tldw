"""Tests for strict output layout compilation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import Any, cast

import pytest
from pydantic import ValidationError

from tldw.outputs import (
    BulletsSection,
    Layout,
    LayoutError,
    TakeawaysSection,
    TextSection,
    load_layout,
)
from tldw.takeaways import Takeaway, TakeawayBullet


def test_outputs_import_does_not_load_settings() -> None:
    """Importing output layouts in a fresh process does not load runtime settings."""
    source = Path(__file__).resolve().parents[1] / "src"
    probe = dedent("""\
        import sys
        from pathlib import Path
        import pytest_socket

        pytest_socket.disable_socket()
        source = Path(sys.argv[1])
        sys.path.insert(0, str(source))
        forbidden = ("tldw.config", "pydantic_settings")

        import tldw.outputs
        assert Path(tldw.outputs.__file__).resolve() == source / "tldw" / "outputs.py"
        loaded = {
            name for name in sys.modules for prefix in forbidden
            if name == prefix or name.startswith(prefix + ".")
        }
        assert not loaded, f"outputs import loaded settings: {sorted(loaded)}"
        """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(source)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def write_layout(tmp_path: Path, text: str) -> Path:
    """Write a temporary layout file for a loader test."""
    path = tmp_path / "layout.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_layout_builds_ordered_typed_sections(tmp_path: Path) -> None:
    path = write_layout(
        tmp_path,
        """
sections:
  - id: summary
    type: text
    title: Summary
    header: true
    required: true
    max_chars: 120
    instructions: Write a summary.
  - id: watch
    type: bullets
    title: Watch
    header: true
    plain: true
    max_items: 4
  - id: details
    type: bullets
    title: Details
    min_items: 1
    max_items: 3
  - id: items
    type: takeaways
    max_items: 3
    min_items: 2
""",
    )

    layout = load_layout(path)

    assert isinstance(layout, Layout)
    assert [type(section) for section in layout.sections] == [
        TextSection,
        BulletsSection,
        BulletsSection,
        TakeawaysSection,
    ]
    summary, watch, details, items = layout.sections
    assert isinstance(summary, TextSection)
    assert summary.header is True
    assert summary.required is True
    assert summary.max_chars == 120
    assert isinstance(watch, BulletsSection)
    assert watch.plain is True
    assert watch.min_items == 0
    assert watch.instructions == ""
    assert isinstance(details, BulletsSection)
    assert details.plain is False
    assert details.min_items == 1
    assert isinstance(items, TakeawaysSection)
    assert items.title is None
    assert items.max_items == 3
    assert items.min_items == 2


def test_response_model_schema_and_validation(tmp_path: Path) -> None:
    layout = load_layout(
        write_layout(
            tmp_path,
            """
sections:
  - id: note
    type: text
    title: Note
    max_chars: 5
    instructions: Short note.
  - id: must
    type: text
    title: Must
    required: true
    max_chars: 10
  - id: tags
    type: bullets
    title: Tags
    plain: true
    max_items: 2
  - id: typed
    type: bullets
    title: Typed
    max_items: 2
  - id: items
    type: takeaways
    max_items: 2
""",
        )
    )
    model = layout.response_model
    assert model is layout.response_model

    schema = model.model_json_schema()
    properties = schema["properties"]
    assert properties["note"]["description"] == "Short note."
    assert properties["note"]["maxLength"] == 5
    assert properties["must"]["minLength"] == 1
    assert "note" not in schema.get("required", [])
    assert "must" in schema["required"]
    assert properties["tags"]["items"]["maxLength"] == 150

    payload = {
        "note": "hello",
        "must": "keep",
        "tags": ["one", "two"],
        "typed": [{"text": "detail", "timestamp_seconds": 7}],
        "items": [
            {
                "title": "Item",
                "summary": "Summary",
                "bullets": [{"text": "Bullet", "timestamp_seconds": 3}],
            }
        ],
    }
    parsed = cast(Any, model.model_validate_json(json.dumps(payload)))
    assert parsed.note == "hello"
    assert parsed.tags == ["one", "two"]
    assert isinstance(parsed.typed[0], TakeawayBullet)
    assert parsed.typed[0].timestamp_seconds == 7
    assert isinstance(parsed.items[0], Takeaway)
    assert parsed.items[0].bullets[0].timestamp_seconds == 3

    missing = cast(Any, model.model_validate_json('{"must": "keep"}'))
    assert missing.note == ""
    assert missing.tags == []
    assert missing.typed == []
    assert missing.items == []
    empty_optional = cast(
        Any,
        model.model_validate_json(
            '{"must": "keep", "note": "", "tags": [], "typed": [], "items": []}'
        ),
    )
    assert empty_optional.model_dump() == missing.model_dump()


def test_response_model_rejects_invalid_content(tmp_path: Path) -> None:
    layout = load_layout(
        write_layout(
            tmp_path,
            """
sections:
  - id: note
    type: text
    title: Note
    max_chars: 5
  - id: tags
    type: bullets
    title: Tags
    plain: true
    max_items: 2
  - id: must
    type: bullets
    title: Must
    required: true
    max_items: 2
  - id: items
    type: takeaways
    max_items: 2
""",
        )
    )
    model = layout.response_model

    with pytest.raises(ValidationError):
        model.model_validate_json("{}")
    with pytest.raises(ValidationError):
        model.model_validate_json('{"must": ["ok"], "extra": true}')
    with pytest.raises(ValidationError):
        model.model_validate_json('{"must": []}')
    with pytest.raises(ValidationError):
        model.model_validate_json('{"must": ["ok"], "note": "too long"}')
    with pytest.raises(ValidationError):
        model.model_validate_json('{"must": ["ok"], "tags": ["a", "b", "c"]}')
    long_tag = json.dumps({"must": ["ok"], "tags": ["x" * 151]})
    with pytest.raises(ValidationError):
        model.model_validate_json(long_tag)
    with pytest.raises(ValidationError):
        model.model_validate_json('{"must": ["ok"], "items": [{}, {}, {}]}')


def test_response_model_rejects_entirely_empty_response(tmp_path: Path) -> None:
    layout = load_layout(
        write_layout(
            tmp_path,
            """
sections:
  - id: note
    type: text
    title: Note
    max_chars: 5
  - id: tags
    type: bullets
    title: Tags
    plain: true
    max_items: 2
""",
        )
    )
    model = layout.response_model

    for empty in ["{}", '{"note": ""}', '{"tags": []}']:
        with pytest.raises(ValidationError, match="response must not be empty"):
            model.model_validate_json(empty)
    assert model.model_validate_json('{"note": "ok"}').model_dump() == {
        "note": "ok",
        "tags": [],
    }


def test_required_text_rejects_blank(tmp_path: Path) -> None:
    layout = load_layout(
        write_layout(
            tmp_path,
            """
sections:
  - id: note
    type: text
    title: Note
    required: true
    max_chars: 10
""",
        )
    )

    with pytest.raises(ValidationError):
        layout.response_model.model_validate_json('{"note": "   "}')


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        ("sections: [sentinel-secret", "line 1, column 27: invalid YAML"),
        (
            "sections:\n  - sentinel-secret: 1\n    sentinel-secret: 2\n",
            "line 3: duplicate mapping key",
        ),
        ("sections:\n  - ? [sentinel-secret]\n    : 1\n", "line 2: invalid mapping key"),
        ("sections: []\n", "sections"),
        (
            "sections:\n"
            "  - id: note\n    type: text\n    title: T\n"
            "    max_chars: 10\n    extra: value\n",
            "extra_forbidden",
        ),
        (
            "sections:\n"
            "  - id: note\n    type: text\n    title: T\n"
            "    max_chars: 10\n"
            "  - id: note\n    type: text\n    title: T\n"
            "    max_chars: 10\n",
            "duplicate section id",
        ),
        (
            "sections:\n"
            "  - id: Bad-Id\n    type: text\n    title: T\n    max_chars: 10\n",
            "snake_case",
        ),
        (
            "sections:\n"
            "  - id: model_dump\n    type: text\n    title: T\n    max_chars: 10\n",
            "BaseModel",
        ),
        (
            "sections:\n"
            "  - id: note\n    type: text\n    title: '  '\n    max_chars: 10\n",
            "title",
        ),
        (
            "sections:\n"
            f"  - id: note\n    type: text\n    title: {'x' * 257}\n"
            "    max_chars: 10\n",
            "title",
        ),
        (
            "sections:\n"
            "  - id: note\n    type: text\n    title: T\n    max_chars: 0\n",
            "max_chars",
        ),
        (
            "sections:\n"
            "  - id: note\n    type: text\n    title: T\n    max_chars: 4097\n",
            "max_chars",
        ),
        (
            "sections:\n"
            "  - id: tags\n    type: bullets\n    title: T\n    max_items: 21\n",
            "max_items",
        ),
        (
            "sections:\n"
            "  - id: tags\n    type: bullets\n    title: T\n"
            "    min_items: 3\n    max_items: 2\n",
            "min_items",
        ),
        (
            "sections:\n"
            "  - id: items\n    type: takeaways\n    max_items: 10\n",
            "max_items",
        ),
        (
            "sections:\n"
            "  - id: first\n    type: text\n    title: T\n    max_chars: 10\n"
            "  - id: second\n    type: text\n    title: T\n"
            "    max_chars: 10\n    header: true\n",
            "header",
        ),
        (
            "sections:\n"
            "  - id: items\n    type: takeaways\n    max_items: 2\n"
            "    header: true\n",
            "header",
        ),
    ],
)
def test_invalid_layout_files_are_sanitized(
    tmp_path: Path, document: str, reason: str
) -> None:
    """Wrap YAML and schema errors with safe layout-specific locations."""
    path = write_layout(tmp_path, document)

    with pytest.raises(LayoutError) as exc:
        load_layout(path)

    message = str(exc.value)
    assert str(path) in message
    assert reason in message
    assert "sentinel-secret" not in message


def test_invalid_values_are_not_echoed(tmp_path: Path) -> None:
    path = write_layout(
        tmp_path,
        "sections:\n"
        "  - id: sentinel-secret\n    type: text\n    title: T\n"
        "    max_chars: 10\n"
        "    sentinel-secret: sentinel-secret\n",
    )

    with pytest.raises(LayoutError) as exc:
        load_layout(path)

    message = str(exc.value)
    assert str(path) in message
    assert "sections[0].id" in message
    assert "sentinel-secret" not in message


def test_missing_layout_file_reports_path(tmp_path: Path) -> None:
    path = tmp_path / "missing.yaml"

    with pytest.raises(LayoutError) as exc:
        load_layout(path)

    assert str(path) in str(exc.value)
    assert "document" in str(exc.value)


def test_embed_budget_boundary(tmp_path: Path) -> None:
    accepted = "sections:\n" + "".join(
        f"  - id: section_{index}\n    type: text\n    title: T\n"
        "    max_chars: 10\n"
        for index in range(9)
    )
    layout = load_layout(write_layout(tmp_path, accepted))
    assert len(layout.sections) == 9

    rejected = accepted + (
        "  - id: extra\n    type: text\n    title: T\n    max_chars: 10\n"
    )
    with pytest.raises(LayoutError, match="budget"):
        load_layout(write_layout(tmp_path, rejected))
