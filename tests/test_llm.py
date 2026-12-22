"""Tests for shared takeaway helpers and schema exports."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tldw.llm import DEFAULT_FORMAT, SHARED_INSTRUCTIONS
from tldw.prompts import trading_prompt
from tldw.takeaways import (
    BULLET_MAX_CHARS,
    MAX_WATCH_ITEMS,
    Takeaway,
    TakeawayBullet,
    Takeaways,
)


def _takeaway(index: int = 0, *, bullet_count: int = 1) -> Takeaway:
    """Build one valid Takeaway with the given number of bullets."""
    return Takeaway(
        title=f"Takeaway {index}",
        summary=f"Summary {index}",
        bullets=[
            TakeawayBullet(text=f"Bullet {index}-{n}", timestamp_seconds=index + n)
            for n in range(bullet_count)
        ],
    )


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def test_llm_reexports_takeaway_contract() -> None:
    """The old and new paths expose the same schema classes and constraints."""
    # Arrange
    import tldw.llm as llm
    import tldw.takeaways as takeaways

    classes = ("TakeawayBullet", "Takeaway", "Takeaways")
    constraints = (
        "TITLE_MAX_CHARS", "SUMMARY_MAX_CHARS", "BULLET_MAX_CHARS", "MAX_BULLETS",
        "BOTTOM_LINE_MAX_CHARS", "WATCH_ITEM_MAX_CHARS", "MAX_WATCH_ITEMS",
    )

    # Act and assert
    for name in classes:
        assert getattr(llm, name) is getattr(takeaways, name)
    for name in constraints:
        assert getattr(llm, name) == getattr(takeaways, name)


@pytest.mark.parametrize("count", [2, 4])
def test_takeaways_rejects_two_or_four_items(count: int) -> None:
    """Takeaways requires exactly three items."""
    items = [_takeaway(i) for i in range(count)]
    with pytest.raises(ValidationError):
        Takeaways(bottom_line="Bottom line", items=items)


def test_takeaway_requires_at_least_one_bullet() -> None:
    """A takeaway with no bullets fails validation."""
    with pytest.raises(ValidationError):
        Takeaway(title="t", summary="s", bullets=[])


def test_takeaway_bullet_timestamp_must_be_non_negative() -> None:
    """A negative bullet timestamp fails validation."""
    with pytest.raises(ValidationError):
        TakeawayBullet(text="b", timestamp_seconds=-1)


def test_takeaway_bullet_rejects_text_over_max_chars() -> None:
    """A bullet longer than BULLET_MAX_CHARS fails validation."""
    with pytest.raises(ValidationError):
        TakeawayBullet(text="x" * (BULLET_MAX_CHARS + 1))


def test_takeaways_rejects_more_than_max_watch_items() -> None:
    """A watch list longer than MAX_WATCH_ITEMS fails validation."""
    watch = [f"SPY {i}" for i in range(MAX_WATCH_ITEMS + 1)]
    with pytest.raises(ValidationError):
        Takeaways(
            bottom_line="Bottom line",
            watch=watch,
            items=[_takeaway(i) for i in range(3)],
        )


def test_takeaway_bullet_timestamp_seconds_defaults_to_none() -> None:
    """A bullet without a timestamp is valid and defaults the field to None."""
    bullet = TakeawayBullet(text="x")

    assert bullet.timestamp_seconds is None


def test_system_prompt_mentions_optional_timestamps() -> None:
    """The prompt tells the model it may omit timestamp_seconds."""
    assert "timestamp_seconds" in SHARED_INSTRUCTIONS
    assert "US English" in SHARED_INSTRUCTIONS


@pytest.mark.parametrize(
    "rule",
    [
        "bottom_line",
        "watch",
    ],
)
def test_system_prompt_contains_briefing_rule(rule: str) -> None:
    """The prompt asks for the briefing header and watch conditions."""
    assert rule in DEFAULT_FORMAT
    assert "If X, then Y" in trading_prompt()


def test_system_prompt_drops_ungrounded_fact_rule() -> None:
    """The old rule that blanked audio-only output is gone from the prompt."""
    assert "Omit anything you cannot ground" not in SHARED_INSTRUCTIONS
