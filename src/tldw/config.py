"""Configuration for the tldw PubSubHubbub subscriber.

Settings are read from environment variables in the TLDW_ namespace. The
channel list has two sources: the TLDW_CHANNEL_IDS environment variable and the
YAML file named by TLDW_CHANNELS_FILE. The environment variable wins when it
holds at least one non-blank id; otherwise the file is used. When neither
source yields ids the resolver returns an empty list and logs a warning so the
service can still start and an operator can fix the input.

Every channel id is validated against the YouTube channel id shape: "UC"
followed by 22 characters from [A-Za-z0-9_-]. Invalid ids raise ValueError
listing all of the offenders at once so the operator can fix them in one pass.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["Settings", "resolve_channel_ids"]

logger = logging.getLogger(__name__)

# YouTube channel ids are "UC" followed by 22 characters from [A-Za-z0-9_-].
_CHANNEL_ID_RE = re.compile(r"^UC[A-Za-z0-9_-]{22}$")

# OpenAI's /v1/audio/transcriptions endpoint accepts this exact set of input
# containers. Rejecting unknown values at startup prevents a typo (e.g. "ogg" or
# "opus") from turning into a 400 on the first video. Sourced from the OpenAI
# Speech-to-Text guide; the union covers both the docs and the SDK docstring.
_OPENAI_AUDIO_FORMATS: frozenset[str] = frozenset(
    {"mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm"}
)


class YamlMappingError(ValueError):
    """A YAML mapping contains an invalid or repeated key."""


class UniqueKeyLoader(yaml.SafeLoader):
    """Load YAML without silently overwriting keys."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        """Construct a mapping with a useful line number for invalid keys."""
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in result
            except TypeError:
                raise YamlMappingError(
                    f"line {key_node.start_mark.line + 1}: invalid mapping key"
                ) from None
            if duplicate:
                raise YamlMappingError(
                    f"line {key_node.start_mark.line + 1}: duplicate mapping key"
                )
            result[key] = self.construct_object(value_node, deep=deep)
        return result


class Settings(BaseSettings):
    """Runtime settings loaded from the TLDW_ environment namespace.

    Environment names:
        TLDW_CALLBACK_URL: URL the hub calls to deliver notifications.
        TLDW_CHANNELS_FILE: path to the YAML channel list.
        TLDW_CHANNEL_IDS: comma-separated channel ids that override the file.
        TLDW_PROMPTS_FILE: override the repository channel manifest (prompts.yaml).
        TLDW_HUB_SECRET: HMAC secret for signed hub deliveries.
        TLDW_DISCORD_WEBHOOK_URL: webhook URL for transcript-to-Discord delivery.
        TLDW_QUEUE_FILE: path to the SQLite queue database.
        TLDW_TRANSCRIPT_DIR: directory where the audio pipeline caches its `.txt` transcripts.
        TLDW_TRANSCRIPT_LINES: how many transcript lines to send per message.
        TLDW_POLL_BASE_SECONDS: first retry delay for the worker, in seconds.
        TLDW_POLL_CAP_SECONDS: maximum retry delay for the worker, in seconds.
        TLDW_GIVEUP_SECONDS: stop retrying a video after this many seconds.
        TLDW_YOUTUBE_RATE_LIMIT_COOLDOWN_SECONDS: pause downloads after HTTP 429.
        TLDW_YOUTUBE_AUTH_COOLDOWN_SECONDS: pause downloads after a bot challenge.
        TLDW_YOUTUBE_FORBIDDEN_COOLDOWN_SECONDS: retry delay and shared pause for HTTP 403.
        TLDW_YOUTUBE_MAX_COOLDOWN_SECONDS: cap on pauses after failed recovery probes.
        TLDW_YTDLP_COOKIES_FILE: optional Netscape-format cookies file.
        TLDW_OPENAI_API_KEY: API key for audio transcription.
        TLDW_OPENAI_BASE_URL: base URL for the audio transcription API.
        TLDW_OPENCODE_URL: optional HTTPS origin for the OpenCode takeaway backend.
        TLDW_OPENCODE_PASSWORD: server password, required when OpenCode is enabled.
        TLDW_OPENCODE_DIRECTORY: absolute path to the agent workspace on the server.
        TLDW_LLM_TIMEOUT_SECONDS: overall budget for one takeaway call.
        TLDW_LLM_REQUEST_TIMEOUT_SECONDS: timeout for each HTTP request in a takeaway call.
        TLDW_LLM_MAX_INPUT_CHARS: hard cap on transcript characters sent to the LLM.
        TLDW_TAKEAWAY_MAX_BULLETS: max bullets kept per takeaway item.
        TLDW_AUDIO_DOWNLOAD_DELAY_SECONDS: delay before the first audio download.
        TLDW_AUDIO_DIR: directory for raw audio downloads and compressed artifacts.
        TLDW_AUDIO_FORMAT: output container for ffmpeg; must be in OpenAI's accepted set.
        TLDW_AUDIO_BITRATE: target bitrate for ffmpeg Opus encoding.
        TLDW_DOWNLOAD_TIMEOUT_SECONDS: wall-clock deadline for one yt-dlp invocation.
        TLDW_FFMPEG_TIMEOUT_SECONDS: per-call ffmpeg timeout.
        TLDW_TRANSCRIBE_MODEL: OpenAI speech-to-text model name.
        TLDW_TRANSCRIBE_LANGS: JSON list of ISO-639-1 language hints for transcription.
        TLDW_TRANSCRIBE_TIMEOUT_SECONDS: per-call transcription timeout.
        TLDW_INCLUDE_SHORTS: when true, deliver YouTube Shorts too. Default false.
    """

    model_config = SettingsConfigDict(
        env_prefix="TLDW_",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    callback_url: str | None = None
    # pydantic-settings does not apply env_prefix to a field alias, so the two
    # aliased fields carry the full TLDW_ names to match the documented env
    # vars. populate_by_name lets callers still pass the Python field names.
    channel_ids_file: Path = Field(
        default=Path("channels.yaml"), alias="TLDW_CHANNELS_FILE"
    )
    channel_ids_env_override: str | None = Field(
        default=None, alias="TLDW_CHANNEL_IDS"
    )
    topics_file: Path | None = None
    prompts_file: Path = Path("prompts.yaml")
    hub_secret: str | None = None

    # Discord webhook delivery.
    discord_webhook_url: str | None = None
    discord_alert_user_id: str | None = Field(default=None, pattern=r"^[0-9]{17,20}$")

    # Queue storage.
    queue_file: Path = Path("queue.sqlite3")

    # Transcript download directory.
    transcript_dir: Path = Path("transcripts")

    # How many lines of the transcript to send to Discord.
    transcript_lines: int = 10

    # Worker pacing.
    poll_base_seconds: float = 600.0  # 10 minutes
    poll_cap_seconds: float = 3600.0  # 1 hour
    # ge=0 rejects a negative window at startup instead of silently never
    # giving up. Pydantic raises a clear ValidationError naming the field.
    giveup_seconds: float = Field(default=172800.0, ge=0)  # 48 hours

    youtube_rate_limit_cooldown_seconds: float = Field(default=900, gt=0, allow_inf_nan=False)
    youtube_auth_cooldown_seconds: float = Field(default=3600, gt=0, allow_inf_nan=False)
    youtube_forbidden_cooldown_seconds: float = Field(default=1800, gt=0, allow_inf_nan=False)
    youtube_max_cooldown_seconds: float = Field(default=21600, gt=0, allow_inf_nan=False)

    # Optional yt-dlp cookies (Netscape format) for reliability.
    ytdlp_cookies_file: Path | None = None

    # OpenAI audio transcription connection settings.
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    # OpenCode summaries are optional. With no URL, send a plain digest.
    opencode_url: str | None = None
    opencode_password: SecretStr | None = None
    opencode_directory: str = "/home/major/tldw-agent"
    llm_timeout_seconds: float = 600.0
    llm_request_timeout_seconds: float = Field(default=240.0, gt=0)
    # Hard cap on transcript characters sent to the LLM. Longer transcripts are
    # truncated with a warning rather than rejected, so one long video cannot
    # fail the whole run.
    llm_max_input_chars: int = 300_000
    # Per-takeaway bullet cap, applied by the analyzer after validation.
    takeaway_max_bullets: int = 5

    # Audio pipeline settings. The 5 minute default debounces notifications and
    # gives YouTube's ASR pipeline time to finish producing the video.
    audio_download_delay_seconds: float = Field(default=300.0, ge=0)
    audio_dir: Path = Path("audio")
    audio_format: str = "webm"
    audio_bitrate: str = "32k"
    download_timeout_seconds: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    ffmpeg_timeout_seconds: float = Field(default=900.0, gt=0)

    # OpenAI speech-to-text. ``gpt-transcribe`` is the current model; the
    # ``gpt-4o-transcribe`` family is deprecated and shuts down 2027-02-26.
    #
    # The ASR language is hardcoded to ``en`` in ``transcribe.py`` - no
    # setting here can change that. ``transcribe_keywords`` carries the
    # optional deployment-side vocabulary hint forwarded as the
    # ``keywords`` request field (per OpenAI's transcription docs).
    transcribe_model: str = "gpt-transcribe"
    transcribe_keywords: list[str] = Field(default_factory=list)
    transcribe_timeout_seconds: float = Field(default=600.0, gt=0)

    # Shorts filter. When false (the default), notify drops every entry whose
    # URL points at a YouTube Short so the digest only covers full-length
    # videos. Set TLDW_INCLUDE_SHORTS=true to keep them.
    include_shorts: bool = False
    include_live: bool = False

    @field_validator("audio_format")
    @classmethod
    def _validate_audio_format(cls, value: str) -> str:
        """Reject containers that OpenAI's transcription endpoint will not accept.

        Failing fast at startup is much better than failing the first video with
        a mysterious 400 from the API. The accepted set is documented at
        developers.openai.com/api/docs/guides/speech-to-text.
        """
        if value not in _OPENAI_AUDIO_FORMATS:
            choices = ", ".join(sorted(_OPENAI_AUDIO_FORMATS))
            raise ValueError(
                f"audio_format {value!r} is not supported by OpenAI; "
                f"choose one of: {choices}"
            )
        return value

    @field_validator("discord_webhook_url", mode="before")
    @classmethod
    def _normalize_webhook_url(cls, value: str | None) -> str | None:
        """Treat a blank webhook URL the same as an unset one.

        The shipped compose and k8s manifests set TLDW_DISCORD_WEBHOOK_URL to an
        empty string. Without this, an empty string is a valid ``str``, so the
        ``is None`` guards elsewhere would let the worker start and burn the
        YouTube request budget against a relative URL. mode="before" runs on the
        raw env value, so both env reads and direct construction normalize.
        """
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def _normalize_openai_api_key(cls, value: str | None) -> str | None:
        """Treat a blank OpenAI API key the same as an unset one.

        ``.env.example`` ships ``TLDW_OPENAI_API_KEY=`` so a copied file has
        an empty string. An empty string is a valid ``str`` but is falsy, and
        the feature switch is "no key". Normalizing to ``None`` keeps that
        contract honest for both env reads and direct construction.
        """
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("opencode_url", mode="before")
    @classmethod
    def _validate_opencode_url(cls, value: str | None) -> str | None:
        """Accept a blank setting or a credential-free HTTPS origin."""
        if value is None or not value.strip():
            return None
        url = urlsplit(value.strip())
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("opencode_url must be an HTTPS origin")
        return url.geturl().rstrip("/")

    @model_validator(mode="after")
    def _validate_youtube_cooldowns(self) -> Settings:
        """Keep every initial pause within the recovery cap."""
        if self.youtube_max_cooldown_seconds < max(
            self.youtube_rate_limit_cooldown_seconds,
            self.youtube_auth_cooldown_seconds,
            self.youtube_forbidden_cooldown_seconds,
        ):
            raise ValueError(
                "TLDW_YOUTUBE_MAX_COOLDOWN_SECONDS must be at least as long as "
                "each initial YouTube cooldown"
            )
        return self

    @model_validator(mode="after")
    def _validate_opencode_settings(self) -> Settings:
        """Require a password and an absolute server path when OpenCode is enabled."""
        if self.opencode_url:
            if not self.opencode_password:
                raise ValueError("TLDW_OPENCODE_PASSWORD is required with TLDW_OPENCODE_URL")
            if not self.opencode_directory.startswith("/"):
                raise ValueError("TLDW_OPENCODE_DIRECTORY must be an absolute server path")
        return self

    @field_validator("include_shorts", "include_live", mode="before")
    @classmethod
    def _normalize_content_filter_bool(cls, value: object) -> object:
        """Treat a blank content filter setting as the default false.

        Pydantic rejects an empty string with a ValidationError, which would
        break operators who leave the line commented out or trailing in
        ``.env``. An empty value matches the documented default, so it is
        normalized to ``False`` before the bool parser runs.
        """
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return False
        return value


def _validate_channel_ids(channel_ids: list[str]) -> list[str]:
    """Return the channel ids unchanged, or raise ValueError for invalid ones.

    The error lists every invalid id at once so a single run reveals all of the
    fixes needed instead of failing one id at a time.
    """
    invalid = [cid for cid in channel_ids if not _CHANNEL_ID_RE.match(cid)]
    if invalid:
        raise ValueError("invalid YouTube channel id(s): " + ", ".join(invalid))
    return channel_ids


def resolve_channel_ids(settings: Settings) -> list[str]:
    """Resolve and validate the channel ids from the env override or the file.

    Precedence: when TLDW_CHANNEL_IDS holds at least one non-blank id it is
    used and the file is ignored. Whitespace around each comma-separated id is
    trimmed and blank entries are dropped. Otherwise the YAML file named by
    TLDW_CHANNELS_FILE is read: it must contain a "channels" list of mappings
    with string "channel_id" values. When the file is missing a warning
    naming the path is logged and an empty list is returned.

    Raises:
        ValueError: when the YAML or its schema is invalid, or a resolved id
            does not match the YouTube channel id shape. The message lists
            every invalid id.
    """
    env_value = settings.channel_ids_env_override
    if env_value is not None:
        candidates = [part.strip() for part in env_value.split(",")]
        candidates = [part for part in candidates if part]
        if candidates:
            return _validate_channel_ids(candidates)

    if settings.channel_ids_file.exists():
        try:
            raw = yaml.safe_load(settings.channel_ids_file.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            raise ValueError("invalid channel YAML") from None
        if not isinstance(raw, dict) or not isinstance(raw.get("channels"), list):
            raise ValueError("channel YAML must contain a channels list")
        file_ids = []
        for channel in raw["channels"]:
            if not isinstance(channel, dict) or not isinstance(
                channel.get("channel_id"), str
            ):
                raise ValueError("each channel must contain a string channel_id")
            file_ids.append(channel["channel_id"])
        return _validate_channel_ids(file_ids)

    logger.warning(
        "channel id file %s does not exist and TLDW_CHANNEL_IDS is not set",
        settings.channel_ids_file,
    )
    return []
