"""Tests for shared takeaway helpers and schema exports."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from helpers import make_takeaways
from tldw.llm import (
    BULLET_MAX_CHARS,
    MAX_WATCH_ITEMS,
    SYSTEM_PROMPT,
    Cue,
    Takeaway,
    TakeawayBullet,
    Takeaways,
    snap_timestamps,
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


# ---------------------------------------------------------------------------
# snap_timestamps
# ---------------------------------------------------------------------------


def _all_bullet_timestamps(takeaways: Takeaways) -> list[int | None]:
    """Return every bullet timestamp across all items, in item then bullet order."""
    return [
        bullet.timestamp_seconds
        for item in takeaways.items
        for bullet in item.bullets
    ]


class TestSnapTimestamps:
    """Snapping LLM-returned timestamps to real cue starts."""

    def test_snap_to_exact_match(self) -> None:
        """A bullet whose timestamp exactly matches a cue start is unchanged."""
        takeaways = make_takeaways(bullet_times=[[60], [60], [60]])
        cues = [
            Cue(start=0.0, text="a"),
            Cue(start=60.0, text="b"),
            Cue(start=120.0, text="c"),
        ]

        result = snap_timestamps(takeaways, cues)

        assert _all_bullet_timestamps(result) == [60, 60, 60]

    def test_snap_to_nearest(self) -> None:
        """A bullet between two cues snaps to the nearer one."""
        takeaways = make_takeaways(bullet_times=[[75], [75], [75]])
        cues = [
            Cue(start=0.0, text="a"),
            Cue(start=60.0, text="b"),
            Cue(start=120.0, text="c"),
        ]

        result = snap_timestamps(takeaways, cues)

        assert _all_bullet_timestamps(result) == [60, 60, 60]

    def test_snap_below_first_cue(self) -> None:
        """A bullet before all cues snaps to the first cue."""
        takeaways = make_takeaways(bullet_times=[[10], [10], [10]])
        cues = [Cue(start=60.0, text="a"), Cue(start=120.0, text="b")]

        # The 50s drift is over the default 30s limit, so raise the limit to
        # isolate the "no cue before this timestamp" boundary behavior.
        result = snap_timestamps(takeaways, cues, max_drift_seconds=1000)

        assert _all_bullet_timestamps(result) == [60, 60, 60]

    def test_snap_above_last_cue(self) -> None:
        """A bullet after all cues snaps to the last cue."""
        takeaways = make_takeaways(bullet_times=[[999], [999], [999]])
        cues = [Cue(start=0.0, text="a"), Cue(start=60.0, text="b")]

        # The 939s drift is over the default 30s limit, so raise the limit to
        # isolate the "no cue after this timestamp" boundary behavior.
        result = snap_timestamps(takeaways, cues, max_drift_seconds=1000)

        assert _all_bullet_timestamps(result) == [60, 60, 60]

    def test_kept_when_drift_exceeds_threshold(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A bullet far from any cue is kept as-is and logs a WARNING."""
        takeaways = make_takeaways(bullet_times=[[999], [999], [999]])
        cues = [
            Cue(start=0.0, text="a"),
            Cue(start=60.0, text="b"),
            Cue(start=120.0, text="c"),
        ]

        with caplog.at_level(logging.WARNING):
            result = snap_timestamps(takeaways, cues)

        assert _all_bullet_timestamps(result) == [999, 999, 999]
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    def test_empty_cues_returns_unchanged(self) -> None:
        """Empty cues list returns the takeaways unchanged."""
        takeaways = make_takeaways(bullet_times=[[10], [20], [30]])

        result = snap_timestamps(takeaways, [])

        assert result is takeaways

    def test_multiple_takeaways_all_processed(self) -> None:
        """All takeaways and all bullets are processed; structure preserved."""
        takeaways = make_takeaways(
            bullet_count=2, bullet_times=[[10, 70], [15, 75], [20, 80]]
        )
        cues = [
            Cue(start=0.0, text="a"),
            Cue(start=60.0, text="b"),
            Cue(start=120.0, text="c"),
        ]

        result = snap_timestamps(takeaways, cues)

        assert _all_bullet_timestamps(result) == [0, 60, 0, 60, 0, 60]
        assert [item.title for item in result.items] == [
            "Takeaway 0",
            "Takeaway 1",
            "Takeaway 2",
        ]
        assert [item.summary for item in result.items] == [
            "Summary 0",
            "Summary 1",
            "Summary 2",
        ]
        assert len(result.items) == 3
        assert all(len(item.bullets) == 2 for item in result.items)


# ---------------------------------------------------------------------------
# Optional timestamps (audio backend)
# ---------------------------------------------------------------------------


def test_takeaway_bullet_timestamp_seconds_defaults_to_none() -> None:
    """A bullet without a timestamp is valid and defaults the field to None."""
    bullet = TakeawayBullet(text="x")

    assert bullet.timestamp_seconds is None


def test_takeaway_bullet_rejects_negative_timestamp_when_set() -> None:
    """The ge=0 constraint still applies when a timestamp is provided."""
    with pytest.raises(ValidationError):
        TakeawayBullet(text="x", timestamp_seconds=-1)


def test_snap_timestamps_preserves_none_values() -> None:
    """Bullets with no timestamp pass through snap_timestamps unchanged."""
    takeaways = make_takeaways(bullet_text="Bullet {i}")
    cues = [Cue(start=0.0, text="a"), Cue(start=60.0, text="b")]

    result = snap_timestamps(takeaways, cues)

    assert result == takeaways
    assert all(
        bullet.timestamp_seconds is None
        for item in result.items
        for bullet in item.bullets
    )


def test_system_prompt_mentions_optional_timestamps() -> None:
    """The prompt tells the model it may omit timestamp_seconds."""
    assert "timestamp_seconds" in SYSTEM_PROMPT


@pytest.mark.parametrize(
    "rule",
    [
        "bottom_line",
        "watch",
        "US English",
        "If X, then Y",
    ],
)
def test_system_prompt_contains_briefing_rule(rule: str) -> None:
    """The prompt asks for the briefing header, watch conditions, and US English."""
    assert rule in SYSTEM_PROMPT


def test_system_prompt_drops_ungrounded_fact_rule() -> None:
    """The old rule that blanked audio-only output is gone from the prompt."""
    assert "Omit anything you cannot ground" not in SYSTEM_PROMPT
