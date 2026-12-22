"""Exercise channel prompts through startup, analysis, and offline preflight."""

import asyncio
from pathlib import Path

import httpx2
import pytest

from helpers import make_settings, make_takeaways, make_video_entry
from tldw import worker
from tldw.app import create_app
from tldw.config import Settings
from tldw.prompts import trading_prompt
from tldw.queue import open_store
from tldw.takeaways import Takeaways
from tldw.validate_config import main

CHANNEL = "UC_ywfvIR2JrnMuZt33y7QYQ"
OTHER = "UCvJZEG5x-DVYZKTz--pS39w"


@pytest.mark.parametrize("use_topics", [False, True], ids=["legacy", "topics"])
async def test_worker_applies_channel_prompt_to_matching_cached_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_topics: bool
) -> None:
    """Use the queued channel and subject, with exact fallback for other channels."""
    manifest = tmp_path / "prompts.yaml"
    manifest.write_text(f"channels:\n  {CHANNEL}: chart.md\n")
    guidance = "Explain the relative chart evidence."
    (tmp_path / "chart.md").write_text(guidance)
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
    seen: dict[str, str] = {}
    delivered = asyncio.Event()

    class Analyzer:
        """Capture the briefing instructions selected by the worker."""

        def __init__(self, _settings: Settings, *, system_prompt: str) -> None:
            """Keep the selected prompt for this analysis."""
            self.prompt = system_prompt

        async def analyze(self, _text: str, *, video_id: str, title: str) -> Takeaways:
            """Capture the prompt and return a valid result."""
            seen[video_id] = self.prompt
            return make_takeaways()

    def respond(_request: httpx2.Request) -> httpx2.Response:
        """Complete both deliveries without contacting Discord."""
        if len(seen) == 2:
            delivered.set()
        return httpx2.Response(204)

    monkeypatch.setattr(worker, "OpenCodeAnalyzer", Analyzer)
    monkeypatch.setattr(worker, "DEFAULT_RECORD_PACING", 0)
    app = create_app(settings, transport=httpx2.MockTransport(respond))

    async with app.router.lifespan_context(app):
        await asyncio.wait_for(delivered.wait(), timeout=2)

    assert seen["unmatched"] == base
    assert seen["matched"].startswith(f"{base}\n\n")
    assert guidance in seen["matched"]


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        (f"channels:\n  {CHANNEL}: blank.md\n", "prompt is blank"),
        (f"channels:\n  {CHANNEL}: missing.md\n", "cannot read prompt"),
        (f"channels:\n  {CHANNEL}: /absolute.md\n", "expected relative path"),
        ("channels:\n  invalid-id: blank.md\n", "invalid channel ID"),
        (f"channels:\n  {CHANNEL}: a.md\n  {CHANNEL}: b.md\n", "duplicate mapping key"),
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

    with pytest.raises(ValueError, match=reason):
        async with app.router.lifespan_context(app):
            pytest.fail("Startup should reject the invalid prompt configuration")
    with pytest.raises(SystemExit) as error:
        main([])

    assert not settings.queue_file.exists()
    assert error.value.code == 1
    assert reason in capsys.readouterr().err
