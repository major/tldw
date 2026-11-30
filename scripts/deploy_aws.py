"""Publish the Lambda bundle and update the existing production intake stack."""

import hashlib
import io
import os
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile, ZipInfo

REGION = "us-east-1"
STACK = "tldw-intake"
BOOTSTRAP_STACK = "tldw-bootstrap"
SOURCES = {
    "callback.py": "infra/aws/intake/callback.py",
    "capture.py": "infra/aws/intake/capture.py",
    "renewal.py": "infra/aws/intake/renewal.py",
    "tldw/feed.py": "src/tldw/feed.py",
    "websub_request.py": "infra/aws/intake/websub_request.py",
}
LIVE_KEYS = ("CaptureEnabled", "ChannelIds", "ManagedChannelIds", "RenewalScheduleState")
IDENTITY_KEYS = ("QueueUrl", "HubSecretArn", "PendingIntentsTableName", "CallbackUrl", "JobsTableName")
NO_UPDATES = "No updates are to be performed."


class DeploymentError(RuntimeError):
    """A deployment prerequisite or safety check failed."""


def build_bundle(root: Path) -> bytes:
    """Build a sorted ZIP with fixed metadata and no compression variability."""
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, source in sorted(SOURCES.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (root / source).read_bytes())
    return buffer.getvalue()


def _error_fields(error: Exception) -> dict[str, str]:
    """Read the AWS client error envelope without exposing its values in logs."""
    return getattr(error, "response", {}).get("Error", {})


def publish_bundle(s3: Any, bucket: str, bundle: bytes) -> tuple[str, str]:
    """Reuse the current version or conditionally publish a new object."""
    key = f"intake/{hashlib.sha256(bundle).hexdigest()}/bundle.zip"
    try:
        result = s3.head_object(Bucket=bucket, Key=key)
    except Exception as error:
        if _error_fields(error).get("Code") not in {"404", "NotFound", "NoSuchKey"}:
            raise
        try:
            result = s3.put_object(Bucket=bucket, Key=key, Body=bundle, IfNoneMatch="*")
        except Exception as upload_error:
            if _error_fields(upload_error).get("Code") not in {"412", "PreconditionFailed"}:
                raise
            # 🔒 Another writer published this content first. Never overwrite it.
            result = s3.head_object(Bucket=bucket, Key=key)
    version = result.get("VersionId")
    if not version or version == "null":
        raise DeploymentError("The artifact does not have a non-null S3 version.")
    return key, version


def _outputs(stack: dict[str, Any]) -> dict[str, str]:
    """Index output values without logging them."""
    return {entry["OutputKey"]: entry["OutputValue"] for entry in stack.get("Outputs", [])}


def _identities(stack: dict[str, Any]) -> dict[str, str]:
    """Require a snapshot of every protected physical identity."""
    outputs = _outputs(stack)
    missing = [key for key in IDENTITY_KEYS if not outputs.get(key)]
    if missing:
        raise DeploymentError(f"Missing physical identity outputs: {', '.join(missing)}.")
    return {key: outputs[key] for key in IDENTITY_KEYS}


def _require_role(role: str) -> None:
    """Require an explicit executor instead of falling back to the caller."""
    if not role.strip():
        raise DeploymentError("Set AWS_CFN_EXECUTION_ROLE_ARN to the CloudFormation executor ARN.")


def _read_stack(cfn: Any, name: str) -> dict[str, Any]:
    """Read only the specified existing stack."""
    stacks = cfn.describe_stacks(StackName=name)["Stacks"]
    if len(stacks) != 1:
        raise DeploymentError(f"Expected one existing stack named {name}.")
    return stacks[0]


def update_stack(cfn: Any, template: str, bucket: str, key: str, version: str, role: str) -> None:
    """Update code and template while retaining administrator-managed parameters."""
    _require_role(role)
    current = _read_stack(cfn, STACK)
    parameters = {item["ParameterKey"]: item["ParameterValue"] for item in current["Parameters"]}
    if parameters.get("CodeBucket") != bucket:
        raise DeploymentError("The existing CodeBucket does not match bootstrap ArtifactBucketName.")
    missing = [name for name in LIVE_KEYS if name not in parameters]
    if missing:
        raise DeploymentError(f"Missing administrator-managed parameters: {', '.join(missing)}.")
    before = _identities(current)
    try:
        cfn.update_stack(
            StackName=STACK,
            TemplateBody=template,
            RoleARN=role,
            Capabilities=["CAPABILITY_IAM"],
            Parameters=[
                {"ParameterKey": name, "UsePreviousValue": True} for name in LIVE_KEYS
            ] + [
                {"ParameterKey": name, "ParameterValue": value}
                for name, value in {"CodeBucket": bucket, "CodeKey": key, "CodeVersion": version}.items()
            ],
        )
    except Exception as error:
        fields = _error_fields(error)
        if fields.get("Code") != "ValidationError" or fields.get("Message") != NO_UPDATES:
            raise
        print(NO_UPDATES)
        return
    cfn.get_waiter("stack_update_complete").wait(StackName=STACK)
    after = _identities(_read_stack(cfn, STACK))
    changed = [name for name in IDENTITY_KEYS if before[name] != after[name]]
    if changed:
        raise DeploymentError(f"Protected physical identities changed: {', '.join(changed)}.")
    print(f"Update complete: {STACK}")


def main() -> int:
    """Deploy using OIDC credentials and avoid logging AWS response bodies."""
    import boto3  # ty: ignore[import-not-found]
    from botocore.exceptions import BotoCoreError, ClientError  # ty: ignore[import-not-found]

    root = Path(__file__).resolve().parents[1]
    role = os.environ.get("AWS_CFN_EXECUTION_ROLE_ARN", "")
    try:
        _require_role(role)
        template = (root / "infra/aws/intake.yaml").read_text(encoding="utf-8")
        bundle = build_bundle(root)
        cfn = boto3.client("cloudformation", region_name=REGION)
        bucket = _outputs(_read_stack(cfn, BOOTSTRAP_STACK)).get("ArtifactBucketName")
        if not bucket:
            raise DeploymentError("Bootstrap stack is missing the ArtifactBucketName output.")
        key, version = publish_bundle(boto3.client("s3", region_name=REGION), bucket, bundle)
        print(f"Deploying {key} to {STACK} in {REGION}")
        update_stack(cfn, template, bucket, key, version, role)
    except DeploymentError as error:
        print(f"Deployment failed: {error}", file=sys.stderr)
        return 1
    except (BotoCoreError, ClientError, OSError) as error:
        print(f"Deployment failed: {type(error).__name__}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
