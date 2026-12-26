"""JSON request and result contract shared by the download parent and child."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, TypeAdapter


class DownloadRequest(BaseModel):
    """Parameters for one child download, including its staging directory."""

    url: str
    dest_dir: Path
    cookies_file: Path | None
    include_live: bool


class ProbeState(StrEnum):
    """Outcome of one download, from the worker's point of view.

    READY means the download succeeded. UNAVAILABLE is permanent, and
    SKIPPED_LIVE is a normal terminal skip. Other outcomes are retryable.
    """

    READY = "READY"  # media file written
    TIMEOUT = "TIMEOUT"  # total download deadline expired
    NOT_READY = "NOT_READY"  # no media; either pending or never (worker decides)
    UNAVAILABLE = "UNAVAILABLE"  # permanent download failure
    RATE_LIMITED = "RATE_LIMITED"  # HTTP 429; transient
    FORBIDDEN = "FORBIDDEN"  # HTTP 403 or bare Forbidden
    AUTH_REQUIRED = "AUTH_REQUIRED"  # YouTube bot confirmation challenge
    SKIPPED_LIVE = "SKIPPED_LIVE"  # excluded by content policy


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """The state of one audio download plus an optional path and detail."""

    state: ProbeState
    path: str | None
    detail: str | None


# Encode the result on child stdout and validate it in the parent.
RESULT = TypeAdapter(DownloadResult)
