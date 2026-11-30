"""Run one transcript worker tick inside an ECS task."""

import asyncio
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import boto3
import httpx2

from tldw.aws_artifacts import ArtifactCache
from tldw.aws_jobs import DynamoJobs
from tldw.aws_lock import WorkerLock
from tldw.config import Settings
from tldw.discord import send as discord_send
from tldw.discord import send_embeds as discord_send_embeds
from tldw.worker import transcript_loop


def _required_env(name: str) -> str:
    """Return a required nonblank environment value."""
    if not (value := os.environ.get(name, "").strip()):
        raise ValueError(f"{name} is required")
    return value


def _task_arn(url: str) -> str:
    """Resolve task identity without AWS credentials or metadata fallbacks."""
    message = "Could not read ECS task ARN from task metadata"
    try:
        response = httpx2.get(url, timeout=5, trust_env=False)
        response.raise_for_status()
        arn = response.json()["TaskARN"]
    except httpx2.HTTPError, httpx2.InvalidURL, ValueError, KeyError, TypeError:
        raise RuntimeError(message) from None
    if not isinstance(arn, str) or not arn.strip():
        raise RuntimeError(message)
    return arn


async def run(
    settings: Settings, *, client_factory: Callable[[str], Any] = boto3.client
) -> None:
    """Validate configuration, acquire ownership, and run one default-topic tick."""
    if settings.discord_alert_user_id is not None:
        raise ValueError(
            "TLDW_DISCORD_ALERT_USER_ID is not supported by the AWS worker"
        )
    if not all(
        value and value.strip()
        for value in (
            settings.discord_webhook_url,
            settings.openai_api_key,
            settings.openai_base_url,
            settings.openai_model,
            settings.transcribe_model,
        )
    ):
        raise ValueError(
            "AWS worker requires Discord, transcription, and LLM configuration"
        )
    table = _required_env("AWS_JOBS_TABLE")
    bucket = _required_env("AWS_ARTIFACT_BUCKET")
    cluster = _required_env("AWS_WORKER_CLUSTER")
    canary = os.environ.get("TLDW_CANARY_VIDEO_ID")
    if canary is not None and not re.fullmatch(r"[A-Za-z0-9_-]{11}", canary):
        raise ValueError("TLDW_CANARY_VIDEO_ID must be a YouTube video ID")
    metadata = _required_env("ECS_CONTAINER_METADATA_URI_V4")
    task_arn = _task_arn(f"{metadata.rstrip('/')}/task")
    lock = WorkerLock(
        table,
        cluster,
        task_arn,
        uuid4().hex,
        client_factory("dynamodb"),
        client_factory("ecs"),
    )
    with TemporaryDirectory(prefix="tldw-worker-") as scratch:
        if not lock.acquire():
            return
        try:
            root = Path(scratch)
            settings = settings.model_copy(
                update={
                    "audio_dir": root / "audio",
                    "transcript_dir": root / "transcripts",
                }
            )
            store = DynamoJobs(
                lock,
                ArtifactCache(client_factory("s3"), bucket, root / "cache"),
                giveup_seconds=settings.giveup_seconds,
                canary_video_id=canary,
            )
            intent_video_id = None

            def before_post() -> None:
                """Set intent once, then fence each subsequent HTTP attempt."""
                nonlocal intent_video_id
                video_id = store.selected_video_id
                if video_id is None:
                    raise RuntimeError("No job selected for Discord delivery")
                if intent_video_id is None:
                    store.mark_send_intent(video_id)
                    intent_video_id = video_id
                elif video_id == intent_video_id:
                    store.check_send_intent(video_id)
                else:
                    raise RuntimeError("Discord delivery job changed within tick")

            async def send(*args: Any, **kwargs: Any) -> None:
                """Persist intent before posting any text chunks."""
                await discord_send(*args, **kwargs, before_post=before_post)

            async def send_embeds(*args: Any, **kwargs: Any) -> None:
                """Persist intent before posting any embed batches."""
                await discord_send_embeds(*args, **kwargs, before_post=before_post)

            async with httpx2.AsyncClient() as client:
                await transcript_loop(
                    settings,
                    store,
                    client,
                    once=True,
                    send=send,
                    send_embeds=send_embeds,
                )
            store.check_delivery_outcome()
        finally:
            lock.release()


def main() -> None:
    """Run with environment settings and the default AWS credential provider chain."""
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(Settings()))


if __name__ == "__main__":
    main()
