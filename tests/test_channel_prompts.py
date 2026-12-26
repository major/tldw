"""Exercise channel prompts through startup, analysis, and offline preflight."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel

from helpers import make_settings, make_takeaways, make_video_entry
from tldw import worker
from tldw.app import create_app
from tldw.config import Settings
from tldw.outputs import Layout, default_layout
from tldw.prompts import PromptsConfigError, load_channel_prompts, trading_prompt
from tldw.queue import open_store
from tldw.validate_config import main

CHANNEL = "UC_ywfvIR2JrnMuZt33y7QYQ"
OTHER = "UCvJZEG5x-DVYZKTz--pS39w"


@pytest.mark.parametrize("use_topics", [False, True], ids=["legacy", "topics"])
async def test_worker_applies_channel_prompt_to_matching_cached_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_topics: bool
) -> None:
    """Use the queued channel prompt and layout, with exact default fallback."""
    manifest = tmp_path / "prompts.yaml"
    guidance = "Explain the relative chart evidence."
    (tmp_path / "chart.md").write_text(guidance)
    (tmp_path / "verdict.yaml").write_text(
        "sections:\n"
        "  - id: verdict\n"
        "    type: text\n"
        "    title: Verdict\n"
        "    header: true\n"
        "    required: true\n"
        "    max_chars: 100\n"
        "    instructions: State the verdict in one sentence.\n"
    )
    manifest.write_text(
        "channels:\n"
        f"  {CHANNEL}:\n"
        "    prompt: chart.md\n"
        "    output: verdict.yaml\n"
    )
    monkeypatch.setenv("TLDW_PROMPTS_FILE", str(manifest))
    destination = "https://example.test/discord"
    base = "Use the subject prompt for the saved topic." if use_topics else trading_prompt()
    topics_file = None
    if use_topics:
        monkeypatch.setenv("TEST_WEBHOOK", destination)
        (tmp_path / "subject.md").write_text(base)
        topics_file = tmp_path / "topics.yaml"
        # The matching channel is no longer subscribed in this topic.
        topics_file.write_text(
            "version: 1\ntopics:\n  default:\n"
            f"    channels: [{{channel_id: {OTHER}}}]\n"
            "    prompt: {file: subject.md}\n"
            "    discord: {webhook_env: TEST_WEBHOOK}\n"
        )
    settings = make_settings(
        tmp_path,
        topics_file=topics_file,
        callback_url=None,
        discord_webhook_url=destination,
        openai_api_key="test-key",
        opencode_url="https://opencode.example.test",
        opencode_password="test-password",
        audio_dir=tmp_path / "audio",
    )
    transcript = tmp_path / "cached.txt"
    transcript.write_text("Example chart discussion.")
    store = open_store(settings.queue_file)
    try:
        for video, channel in [("matched", CHANNEL), ("unmatched", OTHER)]:
            store.enqueue(make_video_entry(video, channel_id=channel))
            store.reschedule(video, transcript_path=str(transcript))
    finally:
        store.close()
    seen: dict[str, tuple[str, Layout]] = {}
    deliveries: list[tuple[str, Any]] = []
    delivered = asyncio.Event()

    class Analyzer:
        """Capture the prompt and layout, and validate a response for each."""

        def __init__(
            self,
            _settings: Settings,
            *,
            system_prompt: str,
            layout: Layout | None = None,
        ) -> None:
            """Keep the selected prompt and layout for this analysis."""
            self.prompt = system_prompt
            self.layout = layout

        async def analyze(self, _text: str, *, video_id: str, title: str) -> BaseModel:
            """Validate a layout-specific response and capture selection."""
            assert self.layout is not None
            if "verdict" in self.layout.response_model.model_fields:
                payload: dict[str, object] = {
                    "verdict": f"Custom verdict for {video_id}."
                }
            else:
                payload = make_takeaways(
                    bottom_line=f"Default bottom line for {video_id}."
                ).model_dump()
            response = self.layout.response_model.model_validate(payload)
            seen[video_id] = (self.prompt, self.layout)
            return response

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Capture both deliveries without contacting Discord."""
        deliveries.append((str(request.url), json.loads(request.content)))
        if len(deliveries) == 2:
            delivered.set()
        return httpx2.Response(204)

    monkeypatch.setattr(worker, "OpenCodeAnalyzer", Analyzer)
    monkeypatch.setattr(worker, "DEFAULT_RECORD_PACING", 0)
    app = create_app(settings, transport=httpx2.MockTransport(respond))

    async with app.router.lifespan_context(app):
        await asyncio.wait_for(delivered.wait(), timeout=2)

    assert seen["unmatched"][0] == base
    assert seen["matched"][0].startswith(f"{base}\n\n")
    assert guidance in seen["matched"][0]
    assert [section.id for section in seen["matched"][1].sections] == ["verdict"]
    assert [section.id for section in seen["unmatched"][1].sections] == [
        "bottom_line",
        "watch",
        "items",
    ]
    assert len(deliveries) == 2
    assert all(url.startswith(destination) for url, _ in deliveries)
    bodies: dict[str, Any] = {
        body["embeds"][0]["url"].rsplit("=", 1)[-1]: body
        for _, body in deliveries
    }
    matched_embeds = bodies["matched"]["embeds"]
    unmatched_embeds = bodies["unmatched"]["embeds"]
    assert len(matched_embeds) == 1
    assert len(unmatched_embeds) == 4
    assert "Custom verdict for matched." in matched_embeds[0]["description"]
    assert "Default bottom line for unmatched." in unmatched_embeds[0]["description"]
    matched_body = json.dumps(matched_embeds)
    unmatched_body = json.dumps(unmatched_embeds)
    assert "Custom verdict for matched." not in unmatched_body
    assert "Default bottom line for unmatched." not in matched_body
    assert "State the verdict in one sentence." not in matched_body
    assert "State the verdict in one sentence." not in unmatched_body
    assert guidance not in matched_body


def test_channel_manifest_resolves_prompt_and_layout_mappings(tmp_path: Path) -> None:
    """Resolve string shorthand and prompt/output mappings with local layouts."""
    (tmp_path / "custom.yaml").write_text(
        "sections:\n"
        "  - id: verdict\n"
        "    type: text\n"
        "    title: Verdict\n"
        "    instructions: Summarize.\n"
        "    max_chars: 100\n"
        "    header: true\n"
        "    required: true\n"
    )
    guidance = "Explain the relative chart evidence."
    (tmp_path / "guide.md").write_text(guidance)
    third = "UCabcdefghijklmnopqrstuv"
    manifest = tmp_path / "prompts.yaml"
    manifest.write_text(
        "channels:\n"
        f"  {CHANNEL}: guide.md\n"
        f"  {OTHER}: {{output: custom.yaml}}\n"
        f"  {third}: {{prompt: guide.md, output: custom.yaml}}\n"
    )

    resolved = load_channel_prompts(manifest)

    def schema_properties(channel_id: str) -> set[str]:
        """Return the property names for this channel's generated schema."""
        layout = resolved[channel_id].layout
        return set(layout.response_model.model_json_schema()["properties"])

    assert set(resolved) == {CHANNEL, OTHER, third}
    assert resolved[CHANNEL].prompt == guidance
    assert resolved[CHANNEL].layout is default_layout()
    assert schema_properties(CHANNEL) == {"bottom_line", "watch", "items"}
    assert resolved[OTHER].prompt is None
    assert schema_properties(OTHER) == {"verdict"}
    assert resolved[third].prompt == guidance
    assert schema_properties(third) == {"verdict"}


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        (f"channels:\n  {CHANNEL}: blank.md\n", "prompt is blank"),
        (f"channels:\n  {CHANNEL}: missing.md\n", "cannot read prompt"),
        (f"channels:\n  {CHANNEL}: /absolute.md\n", "expected relative path"),
        ("channels:\n  sentinel-secret: blank.md\n", "channels: invalid channel ID"),
        (
            'channels:\n  "UCsentinel-secret0000000\\n": blank.md\n',
            "channels: invalid channel ID",
        ),
        (
            "channels:\n  sentinel-secret: a.md\n  sentinel-secret: b.md\n",
            "line 3: duplicate mapping key",
        ),
        ("channels:\n  ? [sentinel-secret]\n  : a.md\n", "line 2: invalid mapping key"),
        (f"channels:\n  {CHANNEL}: {{}}\n", "expected prompt or output"),
        (f"channels:\n  {CHANNEL}: {{extra: blank.md}}\n", "unknown key"),
        (f"channels:\n  {CHANNEL}: []\n", "expected relative path or mapping"),
        (f"channels:\n  {CHANNEL}: {{prompt: blank.md}}\n", "prompt is blank"),
        (f"channels:\n  {CHANNEL}: {{prompt: missing.md}}\n", "cannot read prompt"),
        (
            f"channels:\n  {CHANNEL}: {{prompt: /absolute.md}}\n",
            "expected relative path",
        ),
        (
            f"channels:\n  {CHANNEL}: {{output: /absolute.yaml}}\n",
            "expected relative path",
        ),
        (f"channels:\n  {CHANNEL}: {{output: ''}}\n", "expected relative path"),
        (f"channels:\n  {CHANNEL}: {{output: null}}\n", "expected relative path"),
        (
            f"channels:\n  {CHANNEL}: {{prompt: blank.md, output: 3}}\n",
            "expected relative path",
        ),
    ],
)
async def test_invalid_channel_manifest_rejected_before_startup_and_in_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    document: str,
    reason: str,
) -> None:
    """Report bad configuration without starting the queue or contacting services."""
    manifest = tmp_path / "prompts.yaml"
    manifest.write_text(document)
    (tmp_path / "blank.md").write_text(" \n")
    monkeypatch.setenv("TLDW_PROMPTS_FILE", str(manifest))
    settings = make_settings(tmp_path, callback_url=None)
    app = create_app(settings)

    with pytest.raises(PromptsConfigError, match=reason) as startup_error:
        async with app.router.lifespan_context(app):
            pytest.fail("Startup should reject the invalid prompt configuration")
    with pytest.raises(SystemExit) as error:
        main([])

    assert not settings.queue_file.exists()
    assert error.value.code == 1
    for message in (str(startup_error.value), capsys.readouterr().err):
        assert str(manifest) in message
        assert reason in message
        assert "sentinel-secret" not in message


async def test_bad_channel_output_rejected_before_startup_and_in_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report a referenced output layout failure before startup and preflight."""
    manifest = tmp_path / "prompts.yaml"
    manifest.write_text(f"channels:\n  {CHANNEL}: {{output: bad.yaml}}\n")
    (tmp_path / "bad.yaml").write_text("sections: [\n")
    monkeypatch.setenv("TLDW_PROMPTS_FILE", str(manifest))
    settings = make_settings(tmp_path, callback_url=None)
    app = create_app(settings)

    with pytest.raises(
        PromptsConfigError, match=f"channels\\.{CHANNEL}\\.output"
    ):
        async with app.router.lifespan_context(app):
            pytest.fail("Startup should reject the invalid output layout")
    with pytest.raises(SystemExit) as error:
        main([])

    assert not settings.queue_file.exists()
    assert error.value.code == 1
    assert f"channels.{CHANNEL}.output" in capsys.readouterr().err


async def test_bad_default_output_rejected_even_with_empty_channels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validate the default layout with no channels before startup and preflight."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/trading.md").write_text("Trading guidance.")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs/default.yaml").write_text("sections: [sentinel-secret\n")
    manifest = tmp_path / "prompts.yaml"
    manifest.write_text("channels: {}\n")
    monkeypatch.setenv("TLDW_PROMPTS_FILE", str(manifest))
    trading_prompt.cache_clear()
    default_layout.cache_clear()
    try:
        settings = make_settings(tmp_path, callback_url=None)
        app = create_app(settings)

        with pytest.raises(PromptsConfigError) as startup_error:
            async with app.router.lifespan_context(app):
                pytest.fail("Startup should reject the invalid default layout")
        with pytest.raises(SystemExit) as error:
            main([])

        assert not settings.queue_file.exists()
        assert error.value.code == 1
        for message in (str(startup_error.value), capsys.readouterr().err):
            assert "outputs/default.yaml" in message
            assert "invalid YAML" in message
            assert "sentinel-secret" not in message
    finally:
        trading_prompt.cache_clear()
        default_layout.cache_clear()
