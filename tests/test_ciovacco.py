"""Behavior tests for the Ciovacco channel output layout."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from tldw.discord import build_takeaway_embeds
from tldw.llm import cap_bullets
from tldw.outputs import Layout
from tldw.prompts import load_channel_prompts

_CHANNEL = "UC_ywfvIR2JrnMuZt33y7QYQ"
_CHANNEL_NAME = "CiovaccoCapital"
_VIDEO_ID = "dQw4w9WgXcQ"
_VIDEO_URL = f"https://www.youtube.com/watch?v={_VIDEO_ID}"
_VIDEO_TITLE = "SPYG vs SPY"
_SECTION_IDS = [
    "bottom_line", "relative_performance", "bullish_evidence",
    "bearish_evidence", "historical_context", "what_would_change_his_view",
]
_TICKERS = ["SPYG", "QQQ", "IWM", "DIA", "MDY", "RSP", "VTI", "VOO",
            "IJH", "IJR", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP"]


def _layout() -> Layout:
    """Load the real manifest and return the Ciovacco channel layout."""
    return load_channel_prompts(Path("prompts.yaml"))[_CHANNEL].layout


def _embeds(response: BaseModel, layout: Layout) -> list[dict[str, Any]]:
    """Build embeds with stable test video metadata."""
    return build_takeaway_embeds(response, layout=layout, video_id=_VIDEO_ID,
        video_url=_VIDEO_URL, video_title=_VIDEO_TITLE, channel_name=_CHANNEL_NAME)


def test_all_sections_render_in_order_with_timestamps_and_no_legacy_output() -> None:
    """Render every manifest section in order with timestamps and no legacy fields."""
    layout = _layout()
    assert list(layout.response_model.model_fields) == _SECTION_IDS
    payload: dict[str, object] = {
        "bottom_line": "Near-term weakness with the long-term trend intact.",
        "relative_performance": [
            {"text": "SPYG vs SPY: relative weakness over one month.", "timestamp_seconds": 65},
            {"text": "IWM vs SPY: small caps lag this year.", "timestamp_seconds": 190},
        ],
        "bullish_evidence": [{"text": "Advance-decline line holds.", "timestamp_seconds": 305}],
        "bearish_evidence": [{"text": "Relative strength is flat.", "timestamp_seconds": 420}],
        "historical_context": "Current breadth resembles prior pauses.",
        "what_would_change_his_view": [
            {"text": "SPYG outperforms SPY again.", "timestamp_seconds": 515},
        ],
    }

    response = layout.response_model.model_validate(payload)
    embeds = _embeds(response, layout)

    assert [embed["title"] for embed in embeds] == [
        f"{_CHANNEL_NAME}: {_VIDEO_TITLE}", "📈 Relative performance",
        "🟢 Bullish evidence", "🔴 Bearish evidence",
        "🕰️ Historical context", "👀 What would change his view",
    ]
    relative = embeds[1]["description"]
    assert f"[1:05](https://youtu.be/{_VIDEO_ID}?t=65) SPYG vs SPY:" in relative
    assert f"[3:10](https://youtu.be/{_VIDEO_ID}?t=190) IWM vs SPY:" in relative
    assert f"[8:35](https://youtu.be/{_VIDEO_ID}?t=515) SPYG outperforms SPY again." in embeds[5]["description"]
    assert all(embed["description"] for embed in embeds)
    assert [embed.get("footer") for embed in embeds] == [None] * 5 + [{"text": _CHANNEL_NAME}]
    assert "**Watch**" not in embeds[0]["description"]


def test_bottom_line_only_skips_optional_sections_with_footer() -> None:
    """Render only the header embed with the footer when optionals are omitted."""
    layout = _layout()
    response = layout.response_model.model_validate({"bottom_line": "Long-term trend intact."})

    embeds = _embeds(response, layout)

    assert len(embeds) == 1
    assert embeds[0]["description"] == "**Bottom line:** Long-term trend intact."
    assert embeds[0]["footer"] == {"text": _CHANNEL_NAME}


def test_relative_performance_keeps_15_pairs_and_rejects_16() -> None:
    """Let 15 distinct pair bullets survive cap_bullets and rendering, but reject 16."""
    layout = _layout()
    pairs = [{"text": f"{ticker} vs SPY: relative move over one month.",
              "timestamp_seconds": i * 15} for i, ticker in enumerate(_TICKERS)]
    payload: dict[str, object] = {
        "bottom_line": "Near-term risk is rising while the long-term trend holds.",
        "relative_performance": pairs[:15],
    }

    response = layout.response_model.model_validate(payload)
    embeds = _embeds(cap_bullets(response, 1, layout), layout)
    description = embeds[1]["description"]

    assert len(description.splitlines()) == 15
    assert all(f"{ticker} vs SPY:" in description for ticker in _TICKERS[:15])
    assert f"https://youtu.be/{_VIDEO_ID}?t=210" in description
    with pytest.raises(ValidationError):
        layout.response_model.model_validate({**payload, "relative_performance": pairs})
