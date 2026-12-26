"""Exercise the worker's OpenCode backend without a live service."""

import json
import subprocess
import sys
from functools import partial
from pathlib import Path, PurePosixPath
from textwrap import dedent

import httpx2
import pytest
from pydantic import BaseModel, ValidationError

from helpers import make_takeaways
from tldw.config import Settings
from tldw.opencode import (
    InvalidOpenCodeReply,
    OpenCodeAnalyzer,
    OpenCodeUnavailableError,
    TRANSCRIPT_LINE_WIDTH,
    _transcript_file,
)
from tldw.outputs import Layout, default_layout
from tldw.worker import _default_analyze_factory

DENY_TOOLS = [{"action": "*", "resource": "*", "effect": "deny"}]
EXPECTED_MODEL = {"providerID": "openai", "id": "gpt-6.2-sol", "variant": "medium"}


def test_standalone_opencode_does_not_load_channel_prompts() -> None:
    """Construct the default analyzer in isolation without the prompt manifest."""
    source = Path(__file__).resolve().parents[1] / "src"
    probe = dedent("""\
        import sys
        import pytest_socket

        pytest_socket.disable_socket()
        sys.path.insert(0, sys.argv[1])
        from tldw.config import Settings
        from tldw.opencode import OpenCodeAnalyzer

        OpenCodeAnalyzer(Settings.model_construct(), system_prompt="Standalone guidance.")
        assert "tldw.prompts" not in sys.modules, "OpenCode loaded channel prompts"
        """)

    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(source)],
        cwd=source.parent,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def _custom_layout() -> Layout:
    """Build a non-default layout with optional, standalone, and takeaway lists."""
    return Layout.model_validate(
        {
            "sections": [
                {
                    "id": "verdict",
                    "type": "text",
                    "title": "Verdict",
                    "header": True,
                    "required": True,
                    "max_chars": 80,
                    "instructions": "State the verdict in one sentence.",
                },
                {
                    "id": "notes",
                    "type": "text",
                    "title": "Notes",
                    "max_chars": 80,
                    "instructions": "Add a short note when useful.",
                },
                {
                    "id": "details",
                    "type": "bullets",
                    "title": "Details",
                    "max_items": 3,
                    "instructions": "List supporting details.",
                },
                {
                    "id": "items",
                    "type": "takeaways",
                    "min_items": 1,
                    "max_items": 2,
                    "instructions": "Rank the takeaways most important first.",
                },
            ]
        }
    )


async def _analyze_with_layout(
    monkeypatch: pytest.MonkeyPatch,
    layout: Layout,
    reply: dict[str, object],
) -> tuple[BaseModel, str]:
    """Run one real HTTP analyzer flow and return its model and prompt text."""
    settings = Settings(
        opencode_url="https://opencode.example.test",
        opencode_password="test-token",
        takeaway_max_bullets=1,
    )
    directory = PurePosixPath("/home/major/tldw-agent")
    attachment_name = ""
    prompt_text = ""

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Simulate the session, upload, prompt, and completed read flow."""
        nonlocal attachment_name, prompt_text
        match request.method, request.url.path:
            case "POST", "/api/session":
                payload = json.loads(request.content)
                attachment_name = payload["permissions"][1]["resource"]
                return httpx2.Response(
                    200,
                    json={
                        "data": {
                            "id": "ses_custom",
                            "agent": "tldw-transcript",
                            "model": EXPECTED_MODEL,
                            "permissions": payload["permissions"],
                        }
                    },
                )
            case "POST", "/api/experimental/fs/write":
                assert request.url.params["path"] == attachment_name
                return httpx2.Response(
                    200,
                    json={"data": {"path": str(directory / attachment_name)}},
                )
            case "POST", "/api/session/ses_custom/prompt":
                prompt_text = json.loads(request.content)["text"]
                return httpx2.Response(200)
            case "GET", "/api/session/ses_custom/message":
                return httpx2.Response(
                    200,
                    json={
                        "data": [
                            {"type": "idle", "outcome": "succeeded"},
                            {
                                "type": "assistant",
                                "agent": "tldw-transcript",
                                "finish": "stop",
                                "content": [{
                                    "type": "text",
                                    "text": json.dumps(reply),
                                }],
                            },
                            {
                                "type": "assistant",
                                "agent": "tldw-transcript",
                                "finish": "tool-calls",
                                "content": [{
                                    "type": "tool",
                                    "name": "read",
                                    "state": {
                                        "status": "completed",
                                        "input": {"path": attachment_name},
                                    },
                                }],
                            },
                        ]
                    },
                )
            case _:
                pytest.fail(f"Unexpected request: {request.method} {request.url.path}")

    monkeypatch.setattr(
        httpx2,
        "AsyncClient",
        partial(httpx2.AsyncClient, transport=httpx2.MockTransport(respond)),
    )
    analyzer = OpenCodeAnalyzer(
        settings,
        system_prompt="Custom editorial guidance.",
        layout=layout,
    )
    result = await analyzer.analyze(
        "Transcript content", video_id="custom_video", title="Custom title"
    )
    return result, prompt_text


def test_transcript_file_wraps_long_audio_text():
    """Keep a single ASR paragraph readable as multiple physical lines."""
    transcript = "[0:00] " + "Market levels follow. " * 50

    header, *lines = _transcript_file(transcript).splitlines()

    assert header == f"Transcript: {len(lines)} lines of source text from line 2."
    assert len(lines) > 1
    assert max(map(len, lines)) <= TRANSCRIPT_LINE_WIDTH
    assert " ".join(lines) == transcript.rstrip()


@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "unexpected_permissions",
        "unexpected_model",
        "wrong_upload_path",
        "wrong_file",
        "no_read",
        "invalid_json",
        "unavailable",
    ],
)
async def test_worker_opencode_analysis(monkeypatch, outcome):
    """Use the topic prompt and validate both the session and its raw reply."""
    settings = Settings(
        opencode_url="https://opencode.example.test",
        opencode_password="test-token",
        llm_max_input_chars=10,
        takeaway_max_bullets=1,
    )
    takeaways = make_takeaways(bullet_count=2)
    requests = []
    directory = PurePosixPath("/home/major/tldw-agent")
    attachment_name = ""

    def respond(request):
        """Simulate OpenCode session creation, submission, and completion."""
        nonlocal attachment_name
        requests.append((request.method, request.url.path))
        assert request.headers["authorization"] == "Basic b3BlbmNvZGU6dGVzdC10b2tlbg=="
        match request.method, request.url.path:
            case "POST", "/api/session":
                payload = json.loads(request.content)
                assert payload["permissions"][0:1] == DENY_TOOLS
                assert len(payload["permissions"]) == 2
                permission = payload["permissions"][1]
                attachment_name = permission["resource"]
                assert permission == {
                    "action": "read", "resource": attachment_name, "effect": "allow",
                }
                assert attachment_name.startswith("transcript-")
                assert attachment_name.endswith(".txt")
                assert not any(char in attachment_name for char in "/*?[]")
                assert payload["model"] == EXPECTED_MODEL
                assert payload["location"] == {"directory": "/home/major/tldw-agent"}
                return httpx2.Response(
                    200,
                    json={
                        "data": {
                            "id": "ses_test",
                            "agent": "tldw-transcript",
                            "model": (
                                {**EXPECTED_MODEL, "variant": "high"}
                                if outcome == "unexpected_model"
                                else EXPECTED_MODEL
                            ),
                            "permissions": (
                                [] if outcome == "unexpected_permissions" else payload["permissions"]
                            ),
                        }
                    },
                )
            case "POST", "/api/experimental/fs/write":
                assert request.url.params["location[directory]"] == str(directory)
                assert request.url.params["path"] == attachment_name
                assert request.headers["content-type"] == "application/octet-stream"
                assert request.content.splitlines()[1:] == [b"0123456789"]
                saved_name = "other.txt" if outcome == "wrong_upload_path" else attachment_name
                return httpx2.Response(200, json={"data": {"path": str(directory / saved_name)}})
            case "POST", "/api/session/ses_test/prompt":
                payload = json.loads(request.content)
                text = payload["text"]
                assert "Cover the legal ruling" in text
                assert "Never invent details" in text
                assert "Exactly 3 takeaways" in text
                assert "Up to 4 concrete developments" in text
                assert '"bottom_line"' in text
                assert '"watch"' in text
                assert '"items"' in text
                assert "active trader" not in text
                assert '"timestamp_seconds"' in text
                assert "Example title" in text
                assert attachment_name in text
                assert "0123456789" not in text
                assert payload["files"] == [
                    {"uri": f"file://{directory / attachment_name}?start=1&end=1",
                     "name": "transcript.txt"},
                ]
                return httpx2.Response(200)
            case "GET", "/api/session/ses_test/message":
                if outcome == "unavailable":
                    return httpx2.Response(503)
                text = '{"items":[]}' if outcome == "invalid_json" else takeaways.model_dump_json()
                tool_message = {
                    "type": "assistant",
                    "agent": "tldw-transcript",
                    "finish": "tool-calls",
                    "content": [{
                        "type": "tool",
                        "name": "read",
                        "state": {
                            "status": "completed",
                            "input": {"path": "other.txt" if outcome == "wrong_file" else attachment_name},
                        },
                    }],
                }
                return httpx2.Response(
                    200,
                    json={
                        "data": [
                            {"type": "idle", "outcome": "succeeded"},
                            {
                                "type": "assistant",
                                "agent": "tldw-transcript",
                                "finish": "stop",
                                "content": [{"type": "text", "text": text}],
                            },
                            *([] if outcome == "no_read" else [tool_message]),
                        ]
                    },
                )
            case "POST", "/api/session/ses_test/interrupt" if outcome == "unavailable":
                return httpx2.Response(200)
            case _:
                pytest.fail(f"Unexpected request: {request.method} {request.url.path}")

    monkeypatch.setattr(
        httpx2,
        "AsyncClient",
        partial(httpx2.AsyncClient, transport=httpx2.MockTransport(respond)),
    )
    analyze = _default_analyze_factory(settings, system_prompt="Cover the legal ruling")

    if outcome in ("unexpected_permissions", "unexpected_model"):
        with pytest.raises(ValueError, match="agent, model, or permissions"):
            await analyze("0123456789cut", "test_video", "Example title")
        assert requests == [("POST", "/api/session")]
    elif outcome == "wrong_upload_path":
        with pytest.raises(ValueError, match="unexpected transcript file path"):
            await analyze("0123456789cut", "test_video", "Example title")
        assert requests == [
            ("POST", "/api/session"),
            ("POST", "/api/experimental/fs/write"),
        ]
    elif outcome == "invalid_json":
        with pytest.raises(InvalidOpenCodeReply, match="invalid takeaway JSON"):
            await analyze("0123456789cut", "test_video", "Example title")
    elif outcome in ("wrong_file", "no_read"):
        with pytest.raises(ValueError, match="transcript read"):
            await analyze("0123456789cut", "test_video", "Example title")
    elif outcome == "unavailable":
        with pytest.raises(OpenCodeUnavailableError, match="HTTP 503"):
            await analyze("0123456789cut", "test_video", "Example title")
        assert requests[-2:] == [
            ("GET", "/api/session/ses_test/message"),
            ("POST", "/api/session/ses_test/interrupt"),
        ]
    else:
        result = await analyze("0123456789cut", "test_video", "Example title")
        expected = takeaways.model_dump()
        for item in expected["items"]:
            item["bullets"] = item["bullets"][:1]
        assert result.model_dump() == expected


async def test_opencode_custom_layout_prompt_validation_and_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use custom layout instructions and schema, then cap only takeaway bullets."""
    layout = _custom_layout()
    reply: dict[str, object] = {
        "verdict": "Wait for confirmation.",
        "details": [
            {"text": "One", "timestamp_seconds": 1},
            {"text": "Two"},
            {"text": "Three"},
        ],
        "items": [
            {
                "title": "First",
                "summary": "Summary",
                "bullets": [{"text": "A"}, {"text": "B"}],
            },
            {
                "title": "Second",
                "summary": "Summary",
                "bullets": [{"text": "C"}, {"text": "D"}],
            },
        ],
    }

    result, prompt = await _analyze_with_layout(monkeypatch, layout, reply)

    assert "Custom editorial guidance." in prompt
    assert "Never invent details" in prompt
    assert "State the verdict in one sentence." in prompt
    assert "Add a short note when useful." in prompt
    assert "List supporting details." in prompt
    assert "Rank the takeaways most important first." in prompt
    assert '"bullets": [{"text": "Supporting detail"}]' in prompt
    assert '"verdict"' in prompt
    assert '"details"' in prompt
    assert '"notes"' in prompt
    assert '"items"' in prompt
    assert "Exactly 3 takeaways" not in prompt
    assert "Up to 4 concrete developments" not in prompt

    dumped = result.model_dump()
    assert dumped["verdict"] == "Wait for confirmation."
    assert dumped["notes"] == ""
    assert len(dumped["details"]) == 3
    assert [len(item["bullets"]) for item in dumped["items"]] == [1, 1]


async def test_opencode_wraps_string_bullets_without_losing_timestamps(monkeypatch):
    """Recover plain takeaway bullets before applying the per-item cap."""
    result, _ = await _analyze_with_layout(monkeypatch, _custom_layout(), {
        "verdict": "Wait.",
        "items": [
            {"title": "First", "summary": "One", "bullets": ["Price rose", "Extra"]},
            {"title": "Second", "summary": "Two", "bullets": [
                {"text": "Volume fell", "timestamp_seconds": 42}, "Extra",
            ]},
        ],
    })

    first, second = result.model_dump()["items"]
    assert first["bullets"] == [{"text": "Price rose", "timestamp_seconds": None}]
    assert second["bullets"] == [{"text": "Volume fell", "timestamp_seconds": 42}]


async def test_opencode_shortens_small_overflows_at_word_boundaries(monkeypatch):
    """A 155-character watch item and a long nested bullet still yield a summary."""
    reply = make_takeaways().model_dump()
    reply["watch"] = ["Risk " * 29 + "increases.", "x" * 150]
    reply["items"][0]["bullets"] = ["Risk " * 39 + "increases."]

    result, _ = await _analyze_with_layout(monkeypatch, default_layout(), reply)

    parsed = result.model_dump()
    assert parsed["watch"] == ["Risk " * 28 + "Risk…", "x" * 150]
    assert parsed["items"][0]["bullets"][0]["text"] == "Risk " * 38 + "Risk…"


@pytest.mark.parametrize("text", ["x" * 151, "Risk " * 34, "Small " + "x" * 150])
async def test_opencode_rejects_excessive_or_unbreakable_overflow(monkeypatch, text):
    """Avoid discarding a large part of a sentence to fit a field."""
    reply = make_takeaways().model_dump()
    reply["watch"] = [text]
    with pytest.raises(ValueError, match="invalid takeaway JSON"):
        await _analyze_with_layout(monkeypatch, default_layout(), reply)


async def test_opencode_logs_validation_metadata_without_reply_content(monkeypatch, caplog):
    """Identify bad fields without exposing generated keys or values."""
    reply = make_takeaways().model_dump()
    reply["watch"] = ["private" * 25]
    reply["items"][0]["bullets"] = [{"text": 42, "secret_key": "private"}]
    with pytest.raises(ValueError, match="invalid takeaway JSON"):
        await _analyze_with_layout(monkeypatch, default_layout(), reply)

    assert "video=custom_video" in caplog.text
    assert "watch.0 string_too_long length=175 limit=150" in caplog.text
    assert "items.0.bullets.0.text string_type" in caplog.text
    assert "private" not in caplog.text
    assert "secret_key" not in caplog.text


async def test_opencode_rejects_invalid_custom_layout_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate against the selected model and keep the error free of raw text."""
    layout = _custom_layout()
    sentinel = "sentinel invalid reply"

    with pytest.raises(InvalidOpenCodeReply) as exc:
        await _analyze_with_layout(monkeypatch, layout, {"notes": sentinel})

    assert str(exc.value) == "OpenCode returned invalid takeaway JSON"
    assert sentinel not in str(exc.value)


@pytest.mark.parametrize(
    ("url", "password", "error"),
    [
        ("http://opencode.example.test", "secret", "must be an HTTPS origin"),
        ("https://opencode.example.test", "", "OPENCODE_PASSWORD is required"),
    ],
)
def test_opencode_requires_https_and_password(url, password, error):
    """Reject invalid backend settings before any request."""
    with pytest.raises(ValidationError, match=error):
        Settings(opencode_url=url, opencode_password=password)
