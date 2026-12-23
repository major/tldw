"""Shared YouTube access policy for the single serial downloader."""

from tldw.audio import ProbeState
from tldw.config import Settings
from tldw.queue import QueueStore

_FORBIDDEN_WINDOW = 600
_FORBIDDEN_THRESHOLD = 3


def blocked(store: QueueStore, now: float) -> bool:
    # At the deadline the next real download is the sole recovery probe.
    return now < store.read_circuit().blocked_until


def access_failure(
    store: QueueStore,
    state: ProbeState,
    video_id: str,
    *,
    topic_id: str | None,
    now: float,
    settings: Settings,
) -> float | None:
    """Return the shared retry deadline, or None for an isolated 403."""
    previous = store.read_circuit()
    if state is ProbeState.FORBIDDEN:
        if not previous.failure_count:
            recent = {
                key: seen for key, seen in previous.forbidden.items()
                if now - seen <= _FORBIDDEN_WINDOW
            }
            recent[video_id] = now
            if len(recent) < _FORBIDDEN_THRESHOLD:
                store.save_forbidden(recent)
                return None
        delay = settings.youtube_forbidden_cooldown_seconds
        reason = "HTTP 403"
    elif state is ProbeState.AUTH_REQUIRED:
        delay = settings.youtube_auth_cooldown_seconds
        reason = "YouTube requested bot confirmation"
    elif state is ProbeState.RATE_LIMITED:
        delay = settings.youtube_rate_limit_cooldown_seconds
        reason = "HTTP 429"
    else:
        raise ValueError(f"Not a YouTube access failure: {state}")

    if previous.last_failure_at is not None and previous.failure_count:
        prior_delay = previous.blocked_until - previous.last_failure_at
        delay = min(settings.youtube_max_cooldown_seconds, max(delay, 2 * prior_delay))
    deadline = now + delay
    store.open_circuit(
        blocked_until=deadline, failure_count=previous.failure_count + 1,
        reason=reason, now=now, topic_id=topic_id,
    )
    return deadline
