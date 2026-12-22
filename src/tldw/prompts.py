"""Load optional channel briefing guidance from local Markdown files."""

from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import MappingProxyType

import yaml

from tldw.config import UniqueKeyLoader, YamlMappingError, _CHANNEL_ID_RE


class PromptsConfigError(ValueError):
    """A safe, operator-facing error in the channel prompt manifest."""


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


def load_channel_prompts(path: Path) -> Mapping[str, str]:
    """Return a startup snapshot keyed by YouTube channel ID."""
    trading_prompt()
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    except YamlMappingError as exc:
        raise PromptsConfigError(f"{path}: {exc}") from None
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

    prompts: dict[str, str] = {}
    for channel_id, filename in channels.items():
        if not isinstance(channel_id, str) or not _CHANNEL_ID_RE.fullmatch(channel_id):
            raise PromptsConfigError(f"{path}: channels: invalid channel ID")
        location = f"{path}: channels.{channel_id}"
        if (
            not isinstance(filename, str)
            or not filename.strip()
            or Path(filename).is_absolute()
        ):
            raise PromptsConfigError(f"{location}: expected relative path")
        try:
            prompt = (path.parent / filename).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            raise PromptsConfigError(f"{location}: cannot read prompt") from None
        if not prompt.strip():
            raise PromptsConfigError(f"{location}: prompt is blank")
        prompts[channel_id] = prompt
    return MappingProxyType(prompts)
