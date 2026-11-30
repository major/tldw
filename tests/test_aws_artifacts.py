"""Exercise artifact transfers without network access."""

from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber


VIDEO = "AbCdeF012-_"


class FakeS3:
    """Store test objects and simulate errors during transfers."""

    def __init__(self) -> None:
        """Start with no objects or transfer failures."""
        self.objects: dict[tuple[str, str], bytes] = {}
        self.fail = False

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        """Save bytes or fail before recording the object."""
        if self.fail:
            raise OSError("upload failed")
        self.objects[bucket, key] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        """Write bytes, leaving a partial file on failure."""
        if self.fail:
            Path(filename).write_bytes(b"partial")
            raise OSError("download failed")
        Path(filename).write_bytes(self.objects[bucket, key])


def test_transcript_roundtrip_across_directories(tmp_path: Path) -> None:
    """Restore a checkpoint without access to the original transcript."""
    from tldw.aws_artifacts import ArtifactCache

    s3 = FakeS3()
    source = tmp_path / "source.txt"
    source.write_text("transcript")
    key = ArtifactCache(s3, "bucket", tmp_path / "first").save(
        VIDEO, "transcript", source
    )
    source.unlink()

    scratch = tmp_path / "second"
    restored = ArtifactCache(s3, "bucket", scratch).restore(VIDEO, "transcript", key)

    assert key == f"transcripts/{VIDEO}.txt"
    assert restored.parent == scratch / VIDEO
    assert restored.read_text() == "transcript"


@pytest.mark.parametrize("extension", ["mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm"])
def test_audio_roundtrip(tmp_path: Path, extension: str) -> None:
    """Preserve the supported audio extension and bytes."""
    from tldw.aws_artifacts import ArtifactCache

    source = tmp_path / f"source.{extension}"
    source.write_bytes(b"\x00audio")
    cache = ArtifactCache(FakeS3(), "bucket", tmp_path / "scratch")

    key = cache.save(VIDEO, "audio", str(source))
    restored = cache.restore(VIDEO, "audio", key)

    assert key == f"audio/{VIDEO}.{extension}"
    assert restored.suffix == f".{extension}"
    assert restored.read_bytes() == b"\x00audio"


def test_unsafe_identity_or_key(tmp_path: Path) -> None:
    """Reject unsafe names before transfer and reject scratch escapes."""
    from tldw.aws_artifacts import ArtifactCache

    scratch = tmp_path / "scratch"
    s3 = FakeS3()
    cache = ArtifactCache(s3, "bucket", scratch)
    source = tmp_path / "source.opus"
    source.write_bytes(b"audio")

    for video_id in ("../" + VIDEO, VIDEO[:-1], "é" + VIDEO[1:]):
        with pytest.raises(ValueError):
            cache.save(video_id, "audio", source.with_suffix(".mp3"))
        with pytest.raises(ValueError):
            cache.restore(video_id, "audio", f"audio/{video_id}.mp3")
    for kind in ("audio", "transcript"):
        with pytest.raises(ValueError):
            cache.save(VIDEO, kind, source)
    for key in (
        "audio/ZbCdeF012-_.mp3",
        f"audio/{VIDEO}.opus",
        f"audio/{VIDEO}.mp3/../outside",
        f"transcripts/{VIDEO}.txt",
    ):
        with pytest.raises(ValueError):
            cache.restore(VIDEO, "audio", key)
    assert not s3.objects

    outside = tmp_path / "outside"
    outside.mkdir()
    scratch.mkdir(exist_ok=True)
    (scratch / VIDEO).symlink_to(outside, target_is_directory=True)
    key = f"audio/{VIDEO}.mp3"
    s3.objects["bucket", key] = b"audio"
    with pytest.raises(ValueError):
        cache.restore(VIDEO, "audio", key)
    assert not list(outside.iterdir())


def test_failed_transfer_no_checkpoint(tmp_path: Path) -> None:
    """Propagate transfer errors without publishing keys or partial files."""
    from tldw.aws_artifacts import ArtifactCache

    scratch = tmp_path / "scratch"
    s3 = FakeS3()
    cache = ArtifactCache(s3, "bucket", scratch)
    source = tmp_path / "source.txt"
    source.write_text("transcript")
    s3.fail = True

    with pytest.raises(OSError, match="upload failed"):
        cache.save(VIDEO, "transcript", source)
    assert not s3.objects

    key = f"transcripts/{VIDEO}.txt"
    with pytest.raises(OSError, match="download failed"):
        cache.restore(VIDEO, "transcript", key)
    assert not [entry for entry in scratch.rglob("*") if entry.is_file()]


@pytest.mark.parametrize(
    "operation,code,status,listed_suffix,truncated,list_error,expected",
    [
        ("head_object", "403", 403, "", False, None, "403"),
        ("head_object", "403", 403, None, False, None, "NoSuchKey"),
        ("get_object", "AccessDenied", 403, ".bak", True, None, "NoSuchKey"),
        ("head_object", "403", 403, None, True, None, "403"),
        ("head_object", "403", 403, None, False, "AccessDenied", "403"),
        ("head_object", "403", 403, None, False, "NotFound", "403"),
        ("head_object", "503", 503, None, False, None, "503"),
    ],
    ids=[
        "existing",
        "missing",
        "suffix-only",
        "truncated-empty",
        "list-denied",
        "list-not-found",
        "transient",
    ],
)
def test_restore_confirms_absence_after_access_denial(
    tmp_path: Path,
    operation: str,
    code: str,
    status: int,
    listed_suffix: str | None,
    truncated: bool,
    list_error: str | None,
    expected: str,
) -> None:
    """Only discard a checkpoint when a scoped listing proves it is missing."""
    from tldw.aws_artifacts import ArtifactCache

    s3 = boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    key = f"audio/{VIDEO}.mp3"
    object_params = {"Bucket": "bucket", "Key": key}
    list_params = {"Bucket": "bucket", "Prefix": key, "MaxKeys": 1}
    with Stubber(s3) as stub:
        if operation == "get_object":
            stub.add_response("head_object", {"ContentLength": 1}, object_params)
        stub.add_client_error(
            operation,
            service_error_code=code,
            http_status_code=status,
            expected_params=object_params,
        )
        if list_error:
            stub.add_client_error(
                "list_objects_v2",
                service_error_code=list_error,
                http_status_code=404 if list_error == "NotFound" else 403,
                expected_params=list_params,
            )
        elif status == 403:
            response: dict[str, object] = {"IsTruncated": truncated}
            if listed_suffix is not None:
                response["Contents"] = [{"Key": key + listed_suffix}]
            stub.add_response("list_objects_v2", response, list_params)

        with pytest.raises(ClientError) as error:
            ArtifactCache(s3, "bucket", tmp_path).restore(VIDEO, "audio", key)

        assert error.value.response["Error"]["Code"] == expected
        if list_error:
            cause = error.value.__cause__
            assert isinstance(cause, ClientError)
            assert cause.response["Error"]["Code"] == list_error
        stub.assert_no_pending_responses()
        assert not list((tmp_path / VIDEO).iterdir())
