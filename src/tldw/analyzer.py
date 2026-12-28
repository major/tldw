"""Generate one validated transcript briefing through the OpenAI Responses API."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

import httpx2
from pydantic import BaseModel, ValidationError

from tldw.config import Settings
from tldw.llm import (
    SHARED_INSTRUCTIONS,
    cap_bullets,
    format_layout,
    limit_transcript,
    log_invalid_reply,
    validate_reply,
)
from tldw.outputs import Layout, default_layout

if TYPE_CHECKING:
    from openai.types.responses import Response

logger = logging.getLogger(__name__)

_QUOTA_ERRORS = (
    "insufficient_quota",
    "billing_hard_limit_reached",
    "credit_balance_exhausted",
)
_INVALID_REPLY = "OpenAI returned invalid takeaway JSON"


class AnalysisError(ValueError):
    """A permanent summary failure with a message safe for Discord."""


class AnalysisUnavailableError(Exception):
    """A summary failure the worker can retry."""


class InvalidAnalysisReply(AnalysisUnavailableError):
    """An invalid or incomplete reply that cannot be delivered."""


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapt a Pydantic layout schema for Structured Outputs without mutating it."""
    strict = {key: value for key, value in schema.items() if key != "default"}
    if schema.get("type") == "object":
        properties = {}
        required = schema.get("required", ())
        for name, field in schema.get("properties", {}).items():
            property_schema = _strict_schema(field)
            if name not in required:
                variants = property_schema.get("anyOf", [])
                null = {"type": "null"}
                if null not in variants:
                    property_schema = {"anyOf": [property_schema, null]}
            properties[name] = property_schema
        strict.update(properties=properties, required=list(properties), additionalProperties=False)
    if "$defs" in schema:
        strict["$defs"] = {name: _strict_schema(node) for name, node in schema["$defs"].items()}
    if "items" in schema:
        strict["items"] = _strict_schema(schema["items"])
    if "anyOf" in schema:
        strict["anyOf"] = [_strict_schema(node) for node in schema["anyOf"]]
    return strict


def _completed_reply(response: Response) -> str:
    """Accept only completed assistant text; reject refusals and partial output."""
    from openai.types.responses import Response, ResponseOutputMessage

    if not isinstance(response, Response):
        raise InvalidAnalysisReply(_INVALID_REPLY)

    code = getattr(response.error, "code", None)
    if code in _QUOTA_ERRORS:
        raise AnalysisError("OpenAI summary quota exhausted")
    if code in ("server_error", "rate_limit_exceeded"):
        raise AnalysisUnavailableError("OpenAI could not complete the summary")
    if response.error is not None:
        raise AnalysisError("OpenAI rejected the summary")
    if getattr(response.incomplete_details, "reason", None) == "content_filter":
        raise AnalysisError("OpenAI refused to summarize the transcript")
    if response.status != "completed":
        raise InvalidAnalysisReply("OpenAI did not complete the summary")
    if not isinstance(response.output, list):
        raise InvalidAnalysisReply(_INVALID_REPLY)

    texts = []
    for item in response.output:
        if not isinstance(item, ResponseOutputMessage):
            continue
        if not isinstance(item.content, list):
            raise InvalidAnalysisReply(_INVALID_REPLY)
        for content in item.content:
            if getattr(content, "type", None) == "refusal":
                raise AnalysisError("OpenAI refused to summarize the transcript")
            text = getattr(content, "text", None)
            if getattr(content, "type", None) != "output_text" or not isinstance(text, str):
                raise InvalidAnalysisReply(_INVALID_REPLY)
            texts.append(text)
        if item.status != "completed":
            raise InvalidAnalysisReply("OpenAI did not complete the summary")
    return "".join(texts)


class OpenAIAnalyzer:
    """Turn an untrusted video title and transcript into a layout response."""

    def __init__(
        self, settings: Settings, *, system_prompt: str, layout: Layout | None = None
    ) -> None:
        """Prepare the trusted instructions and the selected layout's wire schema."""
        self._settings = settings
        self._layout = layout if layout is not None else default_layout()
        self._schema = _strict_schema(self._layout.response_model.model_json_schema())
        self._instructions = (
            f"{SHARED_INSTRUCTIONS}\n\n{system_prompt}\n\n"
            f"Output sections:\n{format_layout(self._layout)}"
        )

    async def analyze(self, transcript: str, *, video_id: str, title: str) -> BaseModel:
        """Make one request and return validated, capped takeaways."""
        # Keep the SDK off startup and digest-only paths.
        import openai

        settings = self._settings
        if not settings.llm_model or not settings.openai_api_key:
            raise AnalysisError("OpenAI summary model and API key are required")
        transcript = limit_transcript(
            transcript, video_id=video_id, max_chars=settings.llm_max_input_chars
        )
        source = json.dumps({"title": title, "transcript": transcript}, ensure_ascii=False)
        try:
            base_url = httpx2.URL(settings.openai_base_url)
            if base_url.scheme not in ("http", "https") or not base_url.host:
                raise AnalysisError("OpenAI summary base URL is invalid")
            async with asyncio.timeout(settings.llm_timeout_seconds):
                async with openai.AsyncOpenAI(
                    api_key=settings.openai_api_key,
                    base_url=base_url,
                    timeout=settings.llm_request_timeout_seconds,
                    max_retries=0,
                ) as client:
                    response = await client.responses.create(
                        model=settings.llm_model,
                        reasoning={"effort": settings.llm_reasoning_effort},
                        instructions=self._instructions,
                        input=source,
                        text={"format": {
                            "type": "json_schema",
                            "name": "tldw_briefing",
                            "strict": True,
                            "schema": self._schema,
                        }},
                        store=False,
                    )
        except httpx2.InvalidURL:
            raise AnalysisError("OpenAI summary base URL is invalid") from None
        except (TimeoutError, openai.APITimeoutError):
            raise AnalysisUnavailableError("OpenAI summary request timed out") from None
        except openai.APIConnectionError:
            raise AnalysisUnavailableError("OpenAI summary connection failed") from None
        except openai.APIStatusError as exc:
            status = exc.status_code
            if exc.code in _QUOTA_ERRORS or exc.type in _QUOTA_ERRORS:
                raise AnalysisError("OpenAI summary quota exhausted") from None
            message = f"OpenAI summary request returned HTTP {status}"
            if status in (408, 429) or status >= 500:
                raise AnalysisUnavailableError(message) from None
            raise AnalysisError(message) from None
        except (json.JSONDecodeError, UnicodeDecodeError, openai.APIResponseValidationError):
            raise InvalidAnalysisReply(_INVALID_REPLY) from None
        except openai.APIError:
            raise AnalysisError("OpenAI summary request failed") from None

        reply = _completed_reply(response)
        usage = response.usage
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        if isinstance(input_tokens, int) and isinstance(output_tokens, int):
            logger.info(
                "OpenAI summary usage: video=%s input_tokens=%d output_tokens=%d",
                video_id, input_tokens, output_tokens,
            )
        try:
            result = validate_reply(reply, self._layout)
        except ValidationError as exc:
            log_invalid_reply(exc, video_id=video_id)
            raise InvalidAnalysisReply(_INVALID_REPLY) from None
        return cap_bullets(result, settings.takeaway_max_bullets, layout=self._layout)
