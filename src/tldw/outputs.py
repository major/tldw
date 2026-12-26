"""Compile strict YAML output layouts into Pydantic response models."""

from __future__ import annotations

import re
from functools import cache, cached_property
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    create_model,
    field_validator,
    model_validator,
)

from tldw.takeaways import WATCH_ITEM_MAX_CHARS, Takeaway, TakeawayBullet
from tldw.yaml_support import UniqueKeyLoader, YamlMappingError

__all__ = [
    "BulletsSection",
    "Layout",
    "LayoutError",
    "TakeawaysSection",
    "TextSection",
    "default_layout",
    "load_layout",
]

_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
_RESERVED_MODEL_NAMES = frozenset(
    name for name in dir(BaseModel) if not name.startswith("_")
)
_TITLE_MAX_CHARS = 256
_SECTION_TAGS = frozenset({"text", "bullets", "takeaways"})
_KNOWN_FIELDS = frozenset(
    {
        "sections",
        "id",
        "type",
        "title",
        "instructions",
        "required",
        "header",
        "max_chars",
        "max_items",
        "min_items",
        "plain",
    }
)


class LayoutError(ValueError):
    """A safe, operator-facing error in a layout document."""


class _LocatedError(ValueError):
    """Carry a safe location through a Pydantic model validator."""

    def __init__(self, location: str, message: str) -> None:
        self.location = location
        self.message = message
        super().__init__(message)


class _Strict(BaseModel):
    """Base for strict layout configuration records."""

    model_config = ConfigDict(extra="forbid", strict=True)


def _check_title(value: str) -> str:
    if not value.strip():
        raise ValueError("title must not be blank")
    return value


class _SectionBase(_Strict):
    """Shared section fields."""

    id: str
    instructions: str = ""
    required: bool = False
    header: bool = False

    @field_validator("id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        """Require a safe snake_case identifier that does not shadow Pydantic."""
        if not _ID_RE.fullmatch(value):
            raise ValueError("id must be lowercase snake_case")
        if value in _RESERVED_MODEL_NAMES:
            raise ValueError("id conflicts with a BaseModel attribute")
        return value


class TextSection(_SectionBase):
    """A text output section."""

    type: Literal["text"]
    title: str = Field(max_length=_TITLE_MAX_CHARS)
    max_chars: int = Field(ge=1, le=4096)

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        return _check_title(value)


class BulletsSection(_SectionBase):
    """A bullet list output section."""

    type: Literal["bullets"]
    title: str = Field(max_length=_TITLE_MAX_CHARS)
    plain: bool = False
    max_items: int = Field(ge=1, le=20)
    min_items: int = Field(default=0, ge=0)

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        return _check_title(value)

    @model_validator(mode="after")
    def valid_item_bounds(self) -> BulletsSection:
        if self.min_items > self.max_items:
            raise ValueError("min_items must not exceed max_items")
        return self


class TakeawaysSection(_SectionBase):
    """A structured takeaway list output section."""

    type: Literal["takeaways"]
    title: str | None = Field(default=None, max_length=_TITLE_MAX_CHARS)
    max_items: int = Field(ge=1, le=9)
    min_items: int = Field(default=0, ge=0)

    @field_validator("title")
    @classmethod
    def optional_nonblank_title(cls, value: str | None) -> str | None:
        if value is not None:
            return _check_title(value)
        return value

    @field_validator("header")
    @classmethod
    def no_header(cls, value: bool) -> bool:
        if value:
            raise ValueError("takeaways cannot use header")
        return value

    @model_validator(mode="after")
    def valid_item_bounds(self) -> TakeawaysSection:
        if self.min_items > self.max_items:
            raise ValueError("min_items must not exceed max_items")
        return self


Section = Annotated[
    TextSection | BulletsSection | TakeawaysSection,
    Field(discriminator="type"),
]


class Layout(BaseModel):
    """A validated output layout in section order."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    sections: list[Section] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_layout(self) -> Layout:
        """Check cross-section invariants and the Discord embed budget."""
        seen: set[str] = set()
        in_header = True
        budget = 1
        for index, section in enumerate(self.sections):
            base = f"sections[{index}]"
            if section.id in seen:
                raise _LocatedError(f"{base}.id", "duplicate section id")
            seen.add(section.id)
            if section.header:
                if not in_header:
                    raise _LocatedError(
                        f"{base}.header",
                        "header sections must be contiguous at start",
                    )
            else:
                in_header = False
            if isinstance(section, TakeawaysSection):
                budget += section.max_items
            elif not section.header:
                budget += 1
        if budget > 10:
            raise _LocatedError("sections", "embed budget exceeded")
        return self

    @cached_property
    def response_model(self) -> type[BaseModel]:
        """Build the cached strict Pydantic model for layout responses."""
        fields: dict[str, Any] = {}
        for section in self.sections:
            description = section.instructions
            annotation: Any
            if isinstance(section, TextSection):
                if section.required:
                    annotation = Annotated[
                        str, AfterValidator(_require_nonblank)
                    ]
                    field_info = Field(
                        min_length=1,
                        max_length=section.max_chars,
                        description=description,
                    )
                else:
                    annotation = str
                    field_info = Field(
                        default="",
                        max_length=section.max_chars,
                        description=description,
                    )
            elif isinstance(section, (BulletsSection, TakeawaysSection)):
                if isinstance(section, BulletsSection):
                    annotation = (
                        list[_WatchItem]
                        if section.plain
                        else list[TakeawayBullet]
                    )
                else:
                    annotation = list[Takeaway]
                minimum = (
                    max(1, section.min_items)
                    if section.required
                    else section.min_items
                )
                if section.required:
                    field_info = Field(
                        min_length=minimum,
                        max_length=section.max_items,
                        description=description,
                    )
                else:
                    field_info = Field(
                        default_factory=list,
                        min_length=minimum,
                        max_length=section.max_items,
                        description=description,
                    )
            fields[section.id] = (annotation, field_info)
        return create_model(
            "LayoutResponse",
            __base__=_ResponseBase,
            **fields,
        )


_WatchItem = Annotated[
    str, Field(min_length=1, max_length=WATCH_ITEM_MAX_CHARS)
]


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _is_empty(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return False


class _ResponseBase(BaseModel):
    """Strict base model shared by generated layout response models."""

    model_config = ConfigDict(extra="forbid", strict=True)

    @model_validator(mode="after")
    def _not_empty(self) -> _ResponseBase:
        if all(_is_empty(value) for value in self.__dict__.values()):
            raise ValueError("response must not be empty")
        return self


def _format_location(location: tuple[Any, ...] | list[Any]) -> str:
    result = ""
    for part in location:
        if isinstance(part, int):
            result += f"[{part}]"
        else:
            if isinstance(part, str) and part in _SECTION_TAGS:
                continue
            name = (
                part
                if isinstance(part, str) and part in _KNOWN_FIELDS
                else "<key>"
            )
            result = f"{result}.{name}" if result else name
    return result or "document"


def _format_validation_error(exc: ValidationError) -> str:
    details: list[str] = []
    for error in exc.errors():
        location = _format_location(error.get("loc", ()))
        kind = str(error.get("type", "invalid"))
        message = ""
        if kind == "value_error":
            cause = error.get("ctx", {}).get("error")
            if isinstance(cause, _LocatedError):
                location = cause.location
                message = cause.message
            elif cause is not None:
                message = str(cause)
        if message:
            details.append(f"{location}: {message}")
        else:
            details.append(f"{location}: {kind}")
    return "; ".join(details) or "document: invalid layout"


@cache
def default_layout() -> Layout:
    """Load the validated built-in briefing layout once per process."""
    return load_layout(Path("outputs/default.yaml"))


def load_layout(path: Path) -> Layout:
    """Read and validate a YAML output layout file."""
    try:
        raw = yaml.load(
            path.read_text(encoding="utf-8"),
            Loader=UniqueKeyLoader,
        )
    except (OSError, UnicodeError):
        raise LayoutError(f"{path}: document: cannot read layout") from None
    except YamlMappingError as exc:
        raise LayoutError(f"{path}: line {exc.line}: {exc}") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = (
            f"line {mark.line + 1}, column {mark.column + 1}"
            if mark is not None
            else "document"
        )
        raise LayoutError(f"{path}: {location}: invalid YAML") from None
    try:
        return Layout.model_validate(raw)
    except ValidationError as exc:
        details = _format_validation_error(exc)
        raise LayoutError(f"{path}: {details}") from None
