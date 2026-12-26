"""Validate legacy or topic configuration without starting the service."""

from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import ValidationError

from tldw.config import Settings, resolve_channel_ids
from tldw.prompts import PromptsConfigError, load_channel_prompts
from tldw.queue import QueueInspectionError, inspect_routing_counts
from tldw.topics import TopicConfigError, TopicRegistry, load_topics


def _check_queue(path: Path, registry: TopicRegistry | None) -> int:
    """Check that each topic with backlog can route, and return the reference total."""
    counts = inspect_routing_counts(path)
    if registry is None and any(topic_id != "default" for topic_id in counts):
        raise TopicConfigError("queue: nondefault backlog requires topic configuration")
    if registry is not None:
        for topic_id in counts:
            if topic_id not in registry.topics:
                raise TopicConfigError("queue: backlog references a missing topic")
            if not registry.topics[topic_id].webhook_url:
                raise TopicConfigError(
                    f"queue: backlog for topic {topic_id} is blocked by a missing destination"
                )
    return sum(pending + alerts for pending, alerts in counts.values())


def main(argv: list[str] | None = None) -> None:
    """Run an offline preflight; comparison mode permits legacy CSV temporarily."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate configuration offline. --compare-legacy is a migration preflight "
            "and permits the legacy CSV alongside YAML."
        )
    )
    parser.add_argument("--compare-legacy", action="store_true")
    parser.add_argument("--queue-file", type=Path)
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        load_channel_prompts(settings.prompts_file)
        registry = None
        if settings.topics_file is None:
            sources = resolve_channel_ids(settings)
            topic_count = 1
        else:
            if (
                not args.compare_legacy
                and settings.channel_ids_env_override
                and any(part.strip() for part in settings.channel_ids_env_override.split(","))
            ):
                raise TopicConfigError("TLDW_CHANNEL_IDS conflicts with TLDW_TOPICS_FILE")
            registry = load_topics(settings.topics_file)
            sources = list(registry.channel_ids)
            topic_count = len(registry.topics)
            if args.compare_legacy:
                from tldw.prompts import trading_prompt

                default = registry.topics["default"]
                if (
                    set(resolve_channel_ids(settings)) != set(sources)
                    or default.system_prompt != trading_prompt()
                    or default._builtin != "trading"
                    or default.webhook_env != "TLDW_DISCORD_WEBHOOK_URL"
                    or any(t.enabled for key, t in registry.topics.items() if key != "default")
                ):
                    raise TopicConfigError(
                        "legacy comparison does not match default trading configuration"
                    )
        references = _check_queue(args.queue_file, registry) if args.queue_file else 0
        print(
            f"Valid configuration: {topic_count} topic(s), {len(sources)} source(s), "
            f"{references} backlog reference(s)"
        )
    except TopicConfigError, ValueError, OSError, ValidationError:
        # Legacy and settings exceptions can include raw values; do not print them.
        import sys

        exc = sys.exception()
        message = (
            str(exc)
            if isinstance(exc, (TopicConfigError, PromptsConfigError, QueueInspectionError))
            else "invalid configuration or unreadable file"
        )
        parser.exit(1, f"Configuration error: {message}\n")
