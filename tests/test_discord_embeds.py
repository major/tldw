"""Tests for the Discord briefing embed builders.

The builders are pure: they turn a ``Takeaways`` model into embed dicts. Tests
build the model with ``make_takeaways`` or ``Takeaways.model_validate`` so no
fixture files are needed. No test touches the network.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
from helpers import make_takeaways

from tldw import discord as discord_module
from tldw.discord import (
    _format_bullet,
    build_header_embed,
    build_takeaway_embed,
    build_takeaway_embeds,
)
from tldw.outputs import (
    BulletsSection,
    Layout,
    TakeawaysSection,
    TextSection,
)
from tldw.takeaways import Takeaway, TakeawayBullet, Takeaways

_VIDEO_ID = "dQw4w9WgXcQ"
_VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
_VIDEO_TITLE = "Video title"
_CHANNEL = "Test Channel"
_DEFAULT_COLOR = 0x5865F2
_DISCORD_LIMIT = 6000

# The embed tests build takeaways with "Title {i}" titles, "Short summary"
# summaries, and fixed timestamps. These constants keep the callsites readable.
_EMBED_TITLE = "Title {i}"
_EMBED_SUMMARY = "Short summary"
_TIMES_2: list[list[int | None]] = [[0, 15], [60, 75], [120, 135]]
_TIMES_3: list[list[int | None]] = [[0, 15, 30], [60, 75, 90], [120, 135, 150]]


def test_standalone_discord_does_not_load_prompt_manifest_or_analysis() -> None:
    """Render the default layout without loading channel prompts or analysis."""
    # Arrange: use a clean interpreter to isolate standalone rendering.
    source = Path(__file__).resolve().parents[1] / "src"
    probe = dedent("""\
        import sys
        from pathlib import Path
        import pytest_socket

        pytest_socket.disable_socket()
        source = Path(sys.argv[1])
        sys.path.insert(0, str(source))
        forbidden = ("tldw.prompts", "tldw.llm", "tldw.analyzer", "openai")

        import tldw.discord
        from tldw.takeaways import Takeaways

        assert Path(tldw.discord.__file__).resolve() == source / "tldw" / "discord.py"
        item = {"title": "Example", "summary": "Summary", "bullets": [{"text": "Detail"}]}
        briefing = Takeaways.model_validate({"bottom_line": "Standalone.", "items": [item] * 3})
        embeds = tldw.discord.build_takeaway_embeds(
            briefing,
            video_id="video_id",
            video_url="https://www.youtube.com/watch?v=video_id",
            video_title="Example video",
            channel_name="Example channel",
        )
        assert len(embeds) == 4
        assert embeds[0]["description"] == "**Bottom line:** Standalone."
        assert not any(
            name == prefix or name.startswith(prefix + ".")
            for name in sys.modules for prefix in forbidden
        ), "Discord loaded channel prompts, analysis, or transcription"
        """)

    # Act
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(source)],
        cwd=source.parent,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    # Assert
    assert result.returncode == 0, result.stdout + result.stderr


def _briefing(
    *,
    bullet_count: int = 2,
    summary: str = _EMBED_SUMMARY,
    bullet_text: str | None = None,
    bottom_line: str = "Bottom line",
    watch: tuple[str, ...] = (),
) -> Takeaways:
    """Build a three-takeaway briefing with the shared test templates."""
    return make_takeaways(
        bullet_count=bullet_count,
        title_template=_EMBED_TITLE,
        summary_template=summary,
        bullet_text=bullet_text,
        bullet_times=_TIMES_3 if bullet_count == 3 else _TIMES_2,
        bottom_line=bottom_line,
        watch=watch,
    )


def _build_all(
    takeaways: Takeaways,
    *,
    video_title: str = _VIDEO_TITLE,
    channel_name: str = _CHANNEL,
) -> list[dict]:
    """Build the full four-embed briefing with the shared test video and channel."""
    return build_takeaway_embeds(
        takeaways,
        video_id=_VIDEO_ID,
        video_url=_VIDEO_URL,
        video_title=video_title,
        channel_name=channel_name,
    )


def _build_header(
    takeaways: Takeaways,
    *,
    video_title: str = _VIDEO_TITLE,
    channel_name: str = _CHANNEL,
) -> dict:
    """Build the header embed with the shared test video URL."""
    return build_header_embed(
        takeaways,
        video_url=_VIDEO_URL,
        video_title=video_title,
        channel_name=channel_name,
    )


def _embed(takeaways: Takeaways | None = None, *, index: int = 1) -> dict:
    """Build one takeaway embed from the first takeaway of the given model."""
    model = takeaways if takeaways is not None else _briefing()
    return build_takeaway_embed(
        model.items[0],
        video_id=_VIDEO_ID,
        index=index,
    )


def _bullet_lines(embed: dict) -> list[str]:
    """Return the bullet lines of an embed description."""
    return [line for line in embed["description"].split("\n") if line.startswith("- ")]


def _bullet_counts(embeds: list[dict]) -> list[int]:
    """Return the bullet count of each takeaway embed, skipping the header."""
    return [len(_bullet_lines(embed)) for embed in embeds[1:]]


def _total_chars(embeds: list[dict]) -> int:
    """Sum title, description, and footer text over all embeds, as Discord does."""
    return sum(
        len(embed.get("title", ""))
        + len(embed["description"])
        + len(embed.get("footer", {}).get("text", ""))
        for embed in embeds
    )


def _build_custom(layout: Layout, payload: dict) -> list[dict]:
    """Validate payload against a custom layout and build its embeds."""
    model = layout.response_model.model_validate_json(json.dumps(payload))
    return build_takeaway_embeds(
        model,
        layout=layout,
        video_id=_VIDEO_ID,
        video_url=_VIDEO_URL,
        video_title=_VIDEO_TITLE,
        channel_name=_CHANNEL,
    )


def _worst_case_takeaways() -> Takeaways:
    """Build a briefing at every schema cap, the longest text the model may return."""
    bullet = {"text": "b" * 200, "timestamp_seconds": 36000}
    item = {"title": "T" * 120, "summary": "s" * 400, "bullets": [bullet] * 5}
    return Takeaways.model_validate(
        {
            "bottom_line": "x" * 300,
            "watch": ["w" * 150] * 4,
            "items": [item, item, item],
        }
    )


# ---------------------------------------------------------------------------
# build_header_embed
# ---------------------------------------------------------------------------


def test_build_header_embed_has_expected_keys() -> None:
    """The header carries title, url, description, and color, and no footer."""
    embed = _build_header(_briefing())

    assert set(embed) == {"title", "url", "description", "color"}


def test_build_header_embed_title_names_channel_and_video() -> None:
    """The header title is ``{channel}: {video title}``."""
    embed = _build_header(_briefing())

    assert embed["title"] == f"{_CHANNEL}: {_VIDEO_TITLE}"


def test_build_header_embed_url_is_video_url() -> None:
    """The header url is the video url, making the title clickable."""
    embed = _build_header(_briefing())

    assert embed["url"] == _VIDEO_URL


def test_build_header_embed_default_color() -> None:
    """The default header color is Discord blurple."""
    embed = _build_header(_briefing())

    assert embed["color"] == _DEFAULT_COLOR


def test_build_header_embed_without_watch_shows_only_bottom_line() -> None:
    """With no watch items the description is just the bottom line."""
    takeaways = _briefing(bottom_line="Stocks rally", watch=())

    embed = _build_header(takeaways)

    assert embed["description"] == "**Bottom line:** Stocks rally"


def test_build_header_embed_lists_watch_items() -> None:
    """Watch items follow the bottom line as a bulleted list under a heading."""
    takeaways = _briefing(
        bottom_line="Stocks rally",
        watch=("SPY holds 500", "CPI prints Tuesday"),
    )

    embed = _build_header(takeaways)

    assert embed["description"] == (
        "**Bottom line:** Stocks rally\n\n**Watch**\n- SPY holds 500\n- CPI prints Tuesday"
    )


def test_build_header_embed_truncates_oversized_title() -> None:
    """A header title over 256 chars is cut to 256 with an ellipsis."""
    embed = _build_header(
        _briefing(), channel_name="A" * 200, video_title="T" * 100
    )

    assert len(embed["title"]) == 256
    assert embed["title"].endswith("...")


# ---------------------------------------------------------------------------
# build_takeaway_embed
# ---------------------------------------------------------------------------


def test_build_takeaway_embed_has_expected_keys() -> None:
    """A takeaway embed carries title, description, and color, and no url or footer."""
    embed = _embed()

    assert set(embed) == {"title", "description", "color"}


def test_build_takeaway_embeds_only_header_has_url() -> None:
    """Only the header links to the video, so Discord does not merge the embeds.

    Regression: Discord merges embeds in one message that share a ``url``
    and shows only the first embed's text, which hid all three takeaways.
    """
    # Arrange
    takeaways = _briefing()

    # Act
    embeds = _build_all(takeaways)

    # Assert
    assert embeds[0]["url"] == _VIDEO_URL
    assert all("url" not in embed for embed in embeds[1:])


def test_build_takeaway_embed_default_color() -> None:
    """The default embed color is Discord blurple."""
    embed = _embed()

    assert embed["color"] == _DEFAULT_COLOR


@pytest.mark.parametrize("index", [1, 2, 3])
def test_build_takeaway_embed_title_is_numbered(index: int) -> None:
    """The title carries the 1-based position and no channel prefix."""
    embed = _embed(index=index)

    assert embed["title"] == f"{index}. Title 0"


def test_build_takeaway_embed_description_starts_with_summary() -> None:
    """The description opens with the takeaway summary."""
    embed = _embed(_briefing(summary="A crisp summary"))

    assert embed["description"].startswith("A crisp summary")


def test_build_takeaway_embed_has_one_bullet_line_per_bullet() -> None:
    """Every bullet becomes one markdown bullet line."""
    embed = _embed(_briefing(bullet_count=2))

    assert len(_bullet_lines(embed)) == 2


def test_build_takeaway_embed_bullet_links_match_deep_link_shape() -> None:
    """Each bullet links to the video at the bullet's timestamp."""
    embed = _embed(_briefing(bullet_count=3))

    links = re.findall(r"\((https://youtu\.be/[^)]+)\)", embed["description"])
    assert len(links) == 3
    pattern = re.compile(rf"^https://youtu\.be/{_VIDEO_ID}\?t=\d+$")
    assert all(pattern.match(link) for link in links)


def test_build_takeaway_embed_truncates_oversized_description() -> None:
    """A description over 4096 chars is truncated to 4096 with an ellipsis.

    The schema caps summaries at 400 chars, so ``model_construct`` skips
    validation to build the over-cap input the builder must still handle.
    """
    takeaway = Takeaway.model_construct(
        title="Long",
        summary="x" * 5000,
        bullets=[TakeawayBullet(text="One")],
    )

    embed = build_takeaway_embed(
        takeaway, video_id=_VIDEO_ID, index=1
    )

    description = embed["description"]
    assert len(description) == 4096
    assert description.endswith("...")


def test_build_takeaway_embed_truncates_oversized_title() -> None:
    """A title over 256 chars is cut to 256 with an ellipsis.

    The schema caps titles at 120 chars, so ``model_construct`` skips
    validation to build the over-cap input the builder must still handle.
    """
    takeaway = Takeaway.model_construct(
        title="T" * 300,
        summary="Short",
        bullets=[TakeawayBullet(text="One")],
    )

    embed = build_takeaway_embed(
        takeaway, video_id=_VIDEO_ID, index=1
    )

    assert len(embed["title"]) == 256
    assert embed["title"].endswith("...")


# ---------------------------------------------------------------------------
# build_takeaway_embeds: shape
# ---------------------------------------------------------------------------


def test_build_takeaway_embeds_returns_header_then_three_takeaways() -> None:
    """The briefing is four embeds: the header, then the three takeaways."""
    embeds = _build_all(_briefing())

    assert len(embeds) == 4
    assert embeds[0]["title"] == f"{_CHANNEL}: {_VIDEO_TITLE}"
    assert [embed["title"] for embed in embeds[1:]] == [
        "1. Title 0",
        "2. Title 1",
        "3. Title 2",
    ]


def test_build_takeaway_embeds_puts_footer_only_on_last_embed() -> None:
    """The channel name is the footer of the last embed and nowhere else."""
    embeds = _build_all(_briefing())

    footers = [embed.get("footer") for embed in embeds]
    assert footers == [None, None, None, {"text": _CHANNEL}]


# ---------------------------------------------------------------------------
# build_takeaway_embeds: budget
# ---------------------------------------------------------------------------


def test_build_takeaway_embeds_worst_case_fits_message_limit() -> None:
    """A briefing at every schema cap still fits Discord's 6000 char total.

    The raw input is about 6500 chars, so this also covers trimming. Every
    takeaway keeps at least one bullet.
    """
    embeds = _build_all(
        _worst_case_takeaways(),
        video_title="V" * 200,
        channel_name="C" * 50,
    )

    assert _total_chars(embeds) <= _DISCORD_LIMIT
    assert all(count >= 1 for count in _bullet_counts(embeds))


def test_build_takeaway_embeds_does_not_trim_or_warn_when_under_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A briefing that already fits keeps every bullet and logs nothing."""
    caplog.set_level(logging.WARNING, logger="tldw.discord")

    embeds = _build_all(_briefing(bullet_count=3))

    assert _bullet_counts(embeds) == [3, 3, 3]
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_build_takeaway_embeds_drops_bullets_before_truncating(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Over budget by one char, exactly one bullet is dropped and no text is cut.

    The first takeaway ties for the most bullets, so it loses the bullet.
    """
    # Arrange
    caplog.set_level(logging.WARNING, logger="tldw.discord")
    takeaways = _briefing(bullet_count=3, bullet_text="Point {i}-{n}")
    full = _total_chars(_build_all(takeaways))
    monkeypatch.setattr(discord_module, "DISCORD_MESSAGE_MAX_CHARS", full - 1)

    # Act
    embeds = _build_all(takeaways)

    # Assert
    assert _total_chars(embeds) <= full - 1
    assert _bullet_counts(embeds) == [2, 3, 3]
    assert not any(embed["description"].endswith("...") for embed in embeds)
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_build_takeaway_embeds_truncates_only_after_bullets_are_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one bullet each, the longest description is cut to fit the limit.

    Only one description is cut, and the titles are untouched. The cut runs from
    the end of the text, so it can reach the bullet line of the cut embed.
    """
    # Arrange
    takeaways = _briefing(bullet_count=1, summary="S" * 400)
    full = _total_chars(_build_all(takeaways))
    limit = full - 100
    monkeypatch.setattr(discord_module, "DISCORD_MESSAGE_MAX_CHARS", limit)

    # Act
    embeds = _build_all(takeaways)

    # Assert
    assert _total_chars(embeds) == limit
    truncated = [embed for embed in embeds if embed["description"].endswith("...")]
    assert len(truncated) == 1
    assert [embed["title"] for embed in embeds[1:]] == [
        "1. Title 0",
        "2. Title 1",
        "3. Title 2",
    ]


# ---------------------------------------------------------------------------
# Optional timestamps (audio backend)
# ---------------------------------------------------------------------------


def test_format_bullet_renders_plain_text_when_timestamp_is_none() -> None:
    """A bullet without a timestamp renders as a plain markdown line."""
    bullet = TakeawayBullet(text="Hello world", timestamp_seconds=None)

    assert _format_bullet(bullet, video_id="abc") == "- Hello world"


def test_format_bullet_renders_deep_link_when_timestamp_is_set() -> None:
    """A bullet with a timestamp renders as a deep-linked markdown line."""
    bullet = TakeawayBullet(text="Hi", timestamp_seconds=42)

    assert (
        _format_bullet(bullet, video_id="abc")
        == "- [0:42](https://youtu.be/abc?t=42) Hi"
    )


def test_build_takeaway_embed_works_with_none_timestamps() -> None:
    """An audio-backend takeaway renders plain bullets with no deep links."""
    takeaway = Takeaway(
        title="Audio takeaway",
        summary="Short summary",
        bullets=[TakeawayBullet(text=f"Point {n}") for n in range(3)],
    )

    embed = build_takeaway_embed(
        takeaway, video_id=_VIDEO_ID, index=1
    )

    assert _bullet_lines(embed) == ["- Point 0", "- Point 1", "- Point 2"]
    assert "youtu.be" not in embed["description"]


# ---------------------------------------------------------------------------
# Custom layouts
# ---------------------------------------------------------------------------


def test_build_takeaway_embeds_custom_layout_omits_empty_and_keeps_order() -> None:
    """Populated sections render in layout order with their titles and lists."""
    layout = Layout(
        sections=[
            TextSection(
                id="verdict",
                type="text",
                title="Verdict",
                header=True,
                required=True,
                max_chars=100,
            ),
            BulletsSection(
                id="levels",
                type="bullets",
                title="Levels",
                header=True,
                max_items=3,
            ),
            TextSection(id="note", type="text", title="Note", max_chars=100),
            BulletsSection(
                id="plain_list",
                type="bullets",
                title="Plain list",
                plain=True,
                max_items=3,
            ),
            TakeawaysSection(id="items", type="takeaways", max_items=2),
            TextSection(id="footnote", type="text", title="Footnote", max_chars=100),
        ]
    )
    payload = {
        "verdict": "Stay cautious",
        "levels": [
            {"text": "Support holds", "timestamp_seconds": 65},
            {"text": "Resistance breaks", "timestamp_seconds": 150},
        ],
        "plain_list": ["Alpha", "Beta"],
        "items": [
            {
                "title": "First",
                "summary": "First summary",
                "bullets": [
                    {"text": "First point", "timestamp_seconds": 10}
                ],
            },
            {
                "title": "Second",
                "summary": "Second summary",
                "bullets": [{"text": "Second point"}],
            },
        ],
        "footnote": "Closing note",
    }

    embeds = _build_custom(layout, payload)

    assert [embed["title"] for embed in embeds] == [
        f"{_CHANNEL}: {_VIDEO_TITLE}",
        "Plain list",
        "1. First",
        "2. Second",
        "Footnote",
    ]
    assert embeds[0]["url"] == _VIDEO_URL
    assert all("url" not in embed for embed in embeds[1:])
    assert embeds[0]["description"] == (
        "**Verdict:** Stay cautious\n\n"
        f"**Levels**\n- [1:05](https://youtu.be/{_VIDEO_ID}?t=65) Support holds\n"
        f"- [2:30](https://youtu.be/{_VIDEO_ID}?t=150) Resistance breaks"
    )
    assert embeds[1]["description"] == "- Alpha\n- Beta"
    assert embeds[2]["description"] == (
        "First summary\n\n"
        f"- [0:10](https://youtu.be/{_VIDEO_ID}?t=10) First point"
    )
    assert embeds[3]["description"] == "Second summary\n\n- Second point"
    assert embeds[4]["description"] == "Closing note"
    assert all("Note" != embed.get("title") for embed in embeds)
    assert [embed.get("footer") for embed in embeds] == [
        None,
        None,
        None,
        None,
        {"text": _CHANNEL},
    ]
    assert all(embed.get("description") for embed in embeds)


def test_build_takeaway_embeds_first_embed_keeps_video_link_when_header_empty() -> None:
    """The video title and link stay first even when header sections are omitted."""
    layout = Layout(
        sections=[
            TextSection(
                id="note", type="text", title="Note", header=True, max_chars=100
            ),
            BulletsSection(
                id="points", type="bullets", title="Points", plain=True, max_items=3
            ),
        ]
    )

    embeds = _build_custom(layout, {"points": ["One"]})

    assert len(embeds) == 2
    assert embeds[0]["title"] == f"{_CHANNEL}: {_VIDEO_TITLE}"
    assert embeds[0]["url"] == _VIDEO_URL
    assert "description" not in embeds[0]
    assert embeds[1]["title"] == "Points"
    assert embeds[1]["description"] == "- One"
    assert embeds[1]["footer"] == {"text": _CHANNEL}


def test_build_takeaway_embeds_long_header_preserves_brackets_and_drops_partial_link() -> None:
    """Header fallback trimming keeps ordinary brackets and removes only a cut link."""
    layout = Layout(
        sections=[
            TextSection(
                id="summary",
                type="text",
                title="Summary",
                header=True,
                required=True,
                max_chars=4096,
            ),
            BulletsSection(
                id="levels",
                type="bullets",
                title="Levels",
                header=True,
                max_items=1,
            ),
        ]
    )
    summary = "x" * 4050 + " [example]"
    payload = {
        "summary": summary,
        "levels": [{"text": "Point", "timestamp_seconds": 60}],
    }

    embeds = _build_custom(layout, payload)

    description = embeds[0]["description"]
    assert description == f"**Summary:** {summary}\n\n**Levels**..."
    assert "[example]" in description
    assert "- [" not in description


def test_build_takeaway_embeds_drops_trailing_bullets_for_embed_limit() -> None:
    """A long bullet list loses whole trailing bullets before it can exceed 4096."""
    layout = Layout(
        sections=[
            TextSection(
                id="summary",
                type="text",
                title="Summary",
                header=True,
                required=True,
                max_chars=100,
            ),
            BulletsSection(id="points", type="bullets", title="Points", max_items=20),
        ]
    )
    points = [
        {"text": f"point-{index:02d}-" + "x" * 190, "timestamp_seconds": index * 10}
        for index in range(20)
    ]

    embeds = _build_custom(layout, {"summary": "Brief", "points": points})

    assert len(embeds) == 2
    description = embeds[1]["description"]
    assert len(description) <= 4096
    assert "..." not in description
    lines = _bullet_lines(embeds[1])
    assert 1 <= len(lines) < 20
    assert all(line.endswith("x" * 190) for line in lines)
    links = re.findall(r"\((https://youtu\.be/[^)]+)\)", description)
    assert len(links) == len(lines)
    assert all(
        re.fullmatch(rf"https://youtu\.be/{_VIDEO_ID}\?t=\d+", link)
        for link in links
    )
    assert all(f"point-{index:02d}-" in description for index in range(len(lines)))
    assert _total_chars(embeds) <= _DISCORD_LIMIT


def test_build_takeaway_embeds_trims_trailing_bullets_for_message_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Custom long lists lose whole trailing bullets to fit Discord's 6000 total."""
    caplog.set_level(logging.WARNING, logger="tldw.discord")
    layout = Layout(
        sections=[
            TextSection(
                id="summary",
                type="text",
                title="Summary",
                header=True,
                required=True,
                max_chars=100,
            ),
            BulletsSection(id="first", type="bullets", title="First", max_items=20),
            BulletsSection(id="second", type="bullets", title="Second", max_items=20),
        ]
    )
    first = [
        {"text": f"a{index:02d}-" + "y" * 196, "timestamp_seconds": index * 10}
        for index in range(20)
    ]
    second = [
        {"text": f"b{index:02d}-" + "z" * 196, "timestamp_seconds": index * 10}
        for index in range(20)
    ]

    embeds = _build_custom(layout, {"summary": "Brief", "first": first, "second": second})

    assert len(embeds) == 3
    assert [embed["title"] for embed in embeds] == [
        f"{_CHANNEL}: {_VIDEO_TITLE}",
        "First",
        "Second",
    ]
    assert _total_chars(embeds) <= _DISCORD_LIMIT
    assert all(len(embed["description"]) <= 4096 for embed in embeds)
    first_lines = _bullet_lines(embeds[1])
    second_lines = _bullet_lines(embeds[2])
    assert 1 <= len(second_lines) < len(first_lines) < 20
    assert all(line.endswith("y" * 196) for line in first_lines)
    assert all(line.endswith("z" * 196) for line in second_lines)
    assert "..." not in embeds[1]["description"]
    assert "..." not in embeds[2]["description"]
    assert embeds[2]["footer"] == {"text": _CHANNEL}
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_build_takeaway_embeds_caps_embeds_at_discord_limit() -> None:
    """More than ten embeds are capped while keeping order and the last footer."""
    layout = Layout(
        sections=[
            TextSection(
                id="summary",
                type="text",
                title="Summary",
                header=True,
                max_chars=100,
            ),
            TakeawaysSection(id="items", type="takeaways", max_items=9),
        ]
    )
    items = [
        Takeaway(
            title=f"Item {index}",
            summary="Summary",
            bullets=[TakeawayBullet(text="Point", timestamp_seconds=0)],
        )
        for index in range(12)
    ]
    model = layout.response_model.model_construct(summary="Brief", items=items)

    embeds = build_takeaway_embeds(
        model,
        layout=layout,
        video_id=_VIDEO_ID,
        video_url=_VIDEO_URL,
        video_title=_VIDEO_TITLE,
        channel_name=_CHANNEL,
    )

    assert len(embeds) == 10
    assert embeds[0]["title"] == f"{_CHANNEL}: {_VIDEO_TITLE}"
    assert [embed["title"] for embed in embeds[1:]] == [
        f"{index}. Item {index - 1}" for index in range(1, 10)
    ]
    assert embeds[-1]["footer"] == {"text": _CHANNEL}
    assert all("url" not in embed for embed in embeds[1:])
