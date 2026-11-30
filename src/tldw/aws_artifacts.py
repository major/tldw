"""Store durable worker artifacts and restore disposable local copies."""

import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

from botocore.exceptions import ClientError

from tldw.config import _OPENAI_AUDIO_FORMATS

ArtifactKind = Literal["audio", "transcript"]


def _artifact_key(video_id: str, kind: ArtifactKind, extension: str) -> str:
    """Build the only valid key for this video, kind, and extension."""
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) is None:
        raise ValueError("Invalid YouTube video ID")
    if kind == "transcript" and extension == "txt":
        return f"transcripts/{video_id}.txt"
    if kind == "audio" and extension in _OPENAI_AUDIO_FORMATS:
        return f"audio/{video_id}.{extension}"
    raise ValueError("Invalid artifact kind or extension")


class ArtifactCache:
    """Transfer artifacts through an injected S3 client and private scratch directory."""

    def __init__(self, s3: Any, bucket: str, directory: Path) -> None:
        """Keep the client, bucket, and resolved scratch root."""
        self._s3 = s3
        self._bucket = bucket
        self._directory = directory.resolve()

    def save(self, video_id: str, kind: ArtifactKind, local_path: str | Path) -> str:
        """Upload a local artifact and return its key only after success."""
        source = Path(local_path)
        key = _artifact_key(video_id, kind, source.suffix.removeprefix("."))
        self._s3.upload_file(str(source), self._bucket, key)
        return key

    def restore(self, video_id: str, kind: ArtifactKind, key: str) -> Path:
        """Download a matching checkpoint and publish it atomically in scratch."""
        extension = key.rpartition(".")[2]
        if key != _artifact_key(video_id, kind, extension):
            raise ValueError("Artifact key does not match the expected video and kind")

        directory = self._directory / video_id
        if directory.is_symlink() or directory.resolve() != directory:
            raise ValueError("Artifact directory must stay within private scratch")
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.mkdir(mode=0o700, exist_ok=True)
        destination = directory / f"{video_id}.{extension}"
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            staging = Path(temporary.name)
        try:
            try:
                self._s3.download_file(self._bucket, key, str(staging))
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code in {"403", "AccessDenied"} or status == 403:
                    try:
                        missing = self._is_missing(key)
                    except ClientError as listing_error:
                        # 🔒 A listing error's 404 must not clear an object checkpoint.
                        raise exc from listing_error
                    if missing:
                        raise ClientError(
                            {"Error": {"Code": "NoSuchKey", "Message": key}},
                            exc.operation_name,
                        ) from exc
                raise
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
        return destination

    def _is_missing(self, key: str) -> bool:
        """Check the exact validated key with a single scoped listing."""
        page = self._s3.list_objects_v2(Bucket=self._bucket, Prefix=key, MaxKeys=1)
        contents = page.get("Contents", [])
        if contents:
            # 🔍 In a general-purpose bucket the exact prefix sorts before any suffix.
            first_key = contents[0].get("Key")
            return (
                isinstance(first_key, str)
                and first_key.startswith(key)
                and first_key != key
            )
        return page.get("IsTruncated") is False
