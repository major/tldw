"""Load optional channel briefing guidance from local Markdown files."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

import yaml

from tldw.outputs import Layout, LayoutError, load_layout
from tldw.yaml_support import UniqueKeyLoader, YamlMappingError
from tldw.youtube import CHANNEL_ID_RE


class PromptsConfigError(ValueError):
    """A safe, operator-facing error in the channel prompt manifest."""


@dataclass(frozen=True, slots=True)
class ChannelBriefing:
    """A resolved channel prompt and output layout."""

    prompt: str | None
    layout: Layout


@cache
def trading_prompt() -> str:
    """Load the built-in trading guidance once per process."""
    path = Path("prompts/trading.md")
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise PromptsConfigError(f"{path}: cannot read prompt") from None
    if not text:
        raise PromptsConfigError(f"{path}: prompt is blank")
    return text


@cache
def default_layout() -> Layout:
    """Load the built-in output layout once per process."""
    path = Path("outputs/default.yaml")
    try:
        return load_layout(path)
    except LayoutError as exc:
        raise PromptsConfigError(f"{path}: {exc}") from None
    except (OSError, UnicodeError):
        raise PromptsConfigError(f"{path}: cannot read layout") from None


def _relative_path(value: object, location: str) -> str:
    """Return a nonblank relative path string or raise a config error."""
    if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
        raise PromptsConfigError(f"{location}: expected relative path")
    return value


def load_channel_prompts(path: Path) -> Mapping[str, ChannelBriefing]:
    """Return a startup snapshot keyed by YouTube channel ID."""
    trading_prompt()
    default = default_layout()
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    except YamlMappingError as exc:
        raise PromptsConfigError(f"{path}: line {exc.line}: {exc}") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f"line {mark.line + 1}, column {mark.column + 1}" if mark else "document"
        raise PromptsConfigError(f"{path}: invalid YAML at {location}") from None
    except (OSError, UnicodeError):
        raise PromptsConfigError(f"{path}: cannot read prompts manifest") from None

    if not isinstance(document, dict) or set(document) != {"channels"}:
        raise PromptsConfigError(f"{path}: expected a channels mapping")
    channels = document["channels"]
    if not isinstance(channels, dict):
        raise PromptsConfigError(f"{path}: expected a channels mapping")

    briefings: dict[str, ChannelBriefing] = {}
    for channel_id, entry in channels.items():
        if not isinstance(channel_id, str) or not CHANNEL_ID_RE.fullmatch(channel_id):
            raise PromptsConfigError(f"{path}: channels: invalid channel ID")
        location = f"{path}: channels.{channel_id}"
        prompt_location = location
        prompt_file: str | None
        output_file: str | None
        if isinstance(entry, str):
            prompt_file = _relative_path(entry, location)
            output_file = None
        elif isinstance(entry, dict):
            if not entry:
                raise PromptsConfigError(f"{location}: expected prompt or output")
            if any(key not in {"prompt", "output"} for key in entry):
                raise PromptsConfigError(f"{location}: unknown key")
            prompt_location = f"{location}.prompt"
            prompt_file = (
                _relative_path(entry["prompt"], prompt_location)
                if "prompt" in entry
                else None
            )
            output_file = (
                _relative_path(entry["output"], f"{location}.output")
                if "output" in entry
                else None
            )
        else:
            raise PromptsConfigError(f"{location}: expected relative path or mapping")

        prompt: str | None = None
        if prompt_file is not None:
            try:
                prompt = (path.parent / prompt_file).read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                raise PromptsConfigError(
                    f"{prompt_location}: cannot read prompt"
                ) from None
            if not prompt.strip():
                raise PromptsConfigError(f"{prompt_location}: prompt is blank")

        layout = default
        if output_file is not None:
            try:
                layout = load_layout(path.parent / output_file)
            except LayoutError as exc:
                raise PromptsConfigError(f"{location}.output: {exc}") from None
            except (OSError, UnicodeError):
                raise PromptsConfigError(
                    f"{location}.output: cannot read layout"
                ) from None
        briefings[channel_id] = ChannelBriefing(prompt=prompt, layout=layout)
    return MappingProxyType(briefings)
