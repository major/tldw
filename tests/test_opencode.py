"""Exercise the worker's OpenCode backend without a live service."""

import json
from functools import partial

import httpx2
import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelServerError

from helpers import make_takeaways
from tldw.config import Settings
from tldw.worker import _default_analyze_factory

DENY_TOOLS = [{"action": "*", "resource": "*", "effect": "deny"}]
EXPECTED_MODEL = {"providerID": "openai", "id": "gpt-6.2-sol", "variant": "medium"}


@pytest.mark.parametrize(
    "outcome",
    ["success", "unexpected_permissions", "unexpected_model", "invalid_json", "unavailable"],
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

    def respond(request):
        """Simulate OpenCode session creation, submission, and completion."""
        requests.append((request.method, request.url.path))
        assert request.headers["authorization"] == "Basic b3BlbmNvZGU6dGVzdC10b2tlbg=="
        match request.method, request.url.path:
            case "POST", "/api/session":
                payload = json.loads(request.content)
                assert payload["permissions"] == DENY_TOOLS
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
                            "permissions": [] if outcome == "unexpected_permissions" else DENY_TOOLS,
                        }
                    },
                )
            case "POST", "/api/session/ses_test/prompt":
                text = json.loads(request.content)["text"]
                assert "Cover the legal ruling" in text
                assert '"timestamp_seconds"' in text
                assert text.endswith('{"title":"Example title","transcript":"0123456789"}')
                return httpx2.Response(200)
            case "GET", "/api/session/ses_test/message":
                if outcome == "unavailable":
                    return httpx2.Response(503)
                text = '{"items":[]}' if outcome == "invalid_json" else takeaways.model_dump_json()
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
    elif outcome == "invalid_json":
        with pytest.raises(ValueError, match="invalid takeaway JSON"):
            await analyze("0123456789cut", "test_video", "Example title")
    elif outcome == "unavailable":
        with pytest.raises(ModelServerError, match="HTTP 503"):
            await analyze("0123456789cut", "test_video", "Example title")
        assert requests[-2:] == [
            ("GET", "/api/session/ses_test/message"),
            ("POST", "/api/session/ses_test/interrupt"),
        ]
    else:
        result = await analyze("0123456789cut", "test_video", "Example title")
        assert result.bottom_line == takeaways.bottom_line
        assert result.watch == takeaways.watch
        assert [item.bullets for item in result.items] == [
            item.bullets[:1] for item in takeaways.items
        ]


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
