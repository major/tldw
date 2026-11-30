"""Copy an exact GHCR worker image and update the existing CloudFormation stack."""

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

STACK = "tldw-worker"
INTAKE_STACK = "tldw-intake"
REGION = "us-east-1"
IMAGE_PARAMETER = "WorkerImageDigest"
DISPATCH_PARAMETERS = {
    "DispatchBucket": "CodeBucket",
    "DispatchKey": "CodeKey",
    "DispatchVersion": "CodeVersion",
}
NO_UPDATES = "No updates are to be performed."


class DeploymentError(RuntimeError):
    """A release prerequisite did not hold."""


def _require_digest(digest: str) -> None:
    """Accept only a full lowercase SHA-256 digest."""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise DeploymentError("Expected a full SHA-256 image digest.")


def _error_fields(error: Exception) -> dict[str, str]:
    """Extract an AWS error envelope without printing it."""
    return getattr(error, "response", {}).get("Error", {})


def _skopeo(*args: str) -> str:
    """Run Skopeo against explicit registry references."""
    return subprocess.run(["skopeo", *args], check=True, capture_output=True, text=True).stdout


def _amd64_digest(source: str, digest: str, revision: str, run: Callable[..., str]) -> str:
    """Resolve a single Linux amd64 image and verify its OCI revision label."""
    manifest = json.loads(run("inspect", "--raw", f"{source}@{digest}"))
    if "manifests" in manifest:
        matches = [
            entry["digest"] for entry in manifest["manifests"]
            if entry.get("platform", {}).get("os") == "linux"
            and entry.get("platform", {}).get("architecture") == "amd64"
        ]
        if len(matches) != 1:
            raise DeploymentError("Expected exactly one Linux amd64 source image.")
        digest = matches[0]
        _require_digest(digest)
    config = json.loads(run("inspect", "--config", f"{source}@{digest}"))
    labels = config.get("config", {}).get("Labels") or {}
    if (
        config.get("os") != "linux"
        or config.get("architecture") != "amd64"
        or labels.get("org.opencontainers.image.revision") != revision
    ):
        raise DeploymentError("Source image platform or OCI revision does not match this release.")
    return digest


def _published_digest(ecr: Any, tag: str) -> str | None:
    """Look up the digest ECR reports for this specific tag."""
    try:
        details = ecr.describe_images(repositoryName=STACK, imageIds=[{"imageTag": tag}])["imageDetails"]
    except Exception as error:
        if _error_fields(error).get("Code") != "ImageNotFoundException":
            raise
        return None
    if len(details) != 1:
        raise DeploymentError("Expected one ECR image for the release tag.")
    digest = details[0]["imageDigest"]
    _require_digest(digest)
    return digest


def publish_image(
    ecr: Any, registry: str, repository: str, digest: str, revision: str,
    run: Callable[..., str] = _skopeo,
) -> str:
    """Copy the pinned image once and return the independently queried ECR digest."""
    _require_digest(digest)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise DeploymentError("Expected a full git commit SHA.")
    source = f"docker://ghcr.io/{repository.lower()}"
    leaf = _amd64_digest(source, digest, revision, run)
    tag = f"{revision}-{digest.removeprefix('sha256:')}"
    published = _published_digest(ecr, tag)
    if published is None:
        run("copy", "--preserve-digests", f"{source}@{leaf}", f"docker://{registry}/{STACK}:{tag}")
        published = _published_digest(ecr, tag)
    # 🔒 The published manifest must match the selected leaf, not the source index.
    if published != leaf:
        raise DeploymentError("The ECR release tag does not identify the verified source image.")
    return published


def _read_parameters(cfn: Any, stack: str) -> dict[str, str]:
    """Read release parameters from exactly one named existing stack."""
    stacks = cfn.describe_stacks(StackName=stack)["Stacks"]
    if len(stacks) != 1:
        raise DeploymentError(f"Expected one existing stack named {stack}.")
    return {entry["ParameterKey"]: entry["ParameterValue"] for entry in stacks[0].get("Parameters", [])}


def _release_parameters(cfn: Any, template: str, role: str) -> tuple[list[str], dict[str, str]]:
    """Check migration prerequisites and read the pinned intake bundle."""
    if not role.strip():
        raise DeploymentError("Set AWS_WORKER_CFN_ROLE_ARN to the CloudFormation executor ARN.")
    keys = list(yaml.load(template, Loader=yaml.BaseLoader).get("Parameters", {}))
    missing = sorted({IMAGE_PARAMETER, *DISPATCH_PARAMETERS}.difference(keys))
    if missing:
        raise DeploymentError(f"Missing template release parameters: {', '.join(missing)}.")
    live = _read_parameters(cfn, STACK)
    missing = sorted(set(keys) - live.keys())
    if missing:
        raise DeploymentError(f"Missing existing stack parameters: {', '.join(missing)}.")
    intake = _read_parameters(cfn, INTAKE_STACK)
    dispatch = {name: intake.get(source, "") for name, source in DISPATCH_PARAMETERS.items()}
    version = dispatch["DispatchVersion"]
    # 🔒 The migrated worker bucket is pinned by the administrator and the executor IAM policy.
    if (
        not dispatch["DispatchBucket"]
        or dispatch["DispatchBucket"] != live["DispatchBucket"]
        or not re.fullmatch(r"intake/[0-9a-f]{64}/bundle\.zip", dispatch["DispatchKey"])
        or not version.strip()
        or version.strip() == "null"
    ):
        raise DeploymentError("The intake stack does not reference a valid dispatcher bundle.")
    return keys, dispatch


def update_stack(cfn: Any, template: str, digest: str, role: str) -> None:
    """Update the existing worker using its prior admin-managed parameters."""
    _require_digest(digest)
    keys, dispatch = _release_parameters(cfn, template, role)
    _submit_update(cfn, template, digest, role, keys, dispatch)


def _submit_update(
    cfn: Any, template: str, digest: str, role: str, keys: list[str], dispatch: dict[str, str],
) -> None:
    """Submit the checked dispatcher artifact and worker digest, then await completion."""
    _require_digest(digest)
    replacements = {IMAGE_PARAMETER: digest, **dispatch}
    try:
        cfn.update_stack(
            StackName=STACK,
            TemplateBody=template,
            RoleARN=role,
            Capabilities=["CAPABILITY_IAM"],
            Parameters=[
                {"ParameterKey": key, "ParameterValue": replacements[key]} if key in replacements
                else {"ParameterKey": key, "UsePreviousValue": True}
                for key in keys
            ],
        )
    except Exception as error:
        fields = _error_fields(error)
        if fields.get("Code") != "ValidationError" or fields.get("Message") != NO_UPDATES:
            raise
        print(NO_UPDATES)
        return
    cfn.get_waiter("stack_update_complete").wait(StackName=STACK)
    print(f"Update complete: {STACK}")


def main() -> int:
    """Run the worker release with the runner's OIDC and registry credentials."""
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    root = Path(__file__).resolve().parents[1]
    try:
        template = (root / "infra/aws/worker.yaml").read_text(encoding="utf-8")
        role = os.environ.get("AWS_WORKER_CFN_ROLE_ARN", "")
        cfn = boto3.client("cloudformation", region_name=REGION)
        keys, dispatch = _release_parameters(cfn, template, role)
        digest = publish_image(
            boto3.client("ecr", region_name=REGION), os.environ["ECR_REGISTRY"],
            os.environ["GITHUB_REPOSITORY"], os.environ["SOURCE_DIGEST"], os.environ["GITHUB_SHA"],
        )
        print(f"Deploying {STACK}@{digest} in {REGION}")
        _submit_update(cfn, template, digest, role, keys, dispatch)
    except DeploymentError as error:
        print(f"Deployment failed: {error}", file=sys.stderr)
        return 1
    except (BotoCoreError, ClientError, OSError, subprocess.CalledProcessError, ValueError, KeyError, yaml.YAMLError) as error:
        print(f"Deployment failed: {type(error).__name__}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
