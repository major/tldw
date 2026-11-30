"""Exercise the production worker release without registry or AWS access."""

import importlib
import json
from pathlib import Path
from unittest.mock import Mock, call

import pytest

DIGEST = "sha256:" + "a" * 64
LEAF = "sha256:" + "b" * 64
REVISION = "c" * 40
ROLE = "arn:aws:iam::123456789012:role/worker-cfn"
BUCKET = "tldw-bootstrap-artifacts"
KEY = "intake/" + "d" * 64 + "/bundle.zip"
VERSION = "new-version"
TEMPLATE = """Parameters:
  VpcId: {Type: String}
  WorkerImageDigest: {Type: String}
  DispatchBucket: {Type: String}
  DispatchKey: {Type: String}
  DispatchVersion: {Type: String}
  DispatchScheduleState: {Type: String}
"""


@pytest.fixture
def deploy_worker(monkeypatch):
    """Load the repository deployment script without starting deployment."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("deploy_worker")


def existing_stack(*, bucket=BUCKET, key=KEY, version=VERSION):
    """Return the migrated worker and the intake stack's pinned release."""
    cfn = Mock()
    worker = [
        {"ParameterKey": "VpcId", "ParameterValue": "vpc-live"},
        {"ParameterKey": "WorkerImageDigest", "ParameterValue": DIGEST},
        {"ParameterKey": "DispatchBucket", "ParameterValue": BUCKET},
        {"ParameterKey": "DispatchKey", "ParameterValue": "old-key"},
        {"ParameterKey": "DispatchVersion", "ParameterValue": "old-version"},
        {"ParameterKey": "DispatchScheduleState", "ParameterValue": "ENABLED"},
    ]
    intake = [
        {"ParameterKey": name, "ParameterValue": value}
        for name, value in {"CodeBucket": bucket, "CodeKey": key, "CodeVersion": version}.items()
        if value is not None
    ]
    stacks = {"tldw-worker": worker, "tldw-intake": intake}
    cfn.describe_stacks.side_effect = lambda *, StackName: {"Stacks": [{"Parameters": stacks[StackName]}]}
    return cfn, worker


@pytest.mark.parametrize(("digest", "role", "missing"), [
    ("latest", ROLE, None),
    (DIGEST, "", None),
    (DIGEST, ROLE, "VpcId"),
    (DIGEST, ROLE, "WorkerImageDigest"),
])
def test_digest_and_preconditions(deploy_worker, digest, role, missing):
    """Invalid inputs or absent template parameters must prevent any update."""
    cfn, worker = existing_stack()
    if missing:
        worker[:] = [item for item in worker if item["ParameterKey"] != missing]

    with pytest.raises(deploy_worker.DeploymentError):
        deploy_worker.update_stack(cfn, TEMPLATE, digest, role)

    cfn.update_stack.assert_not_called()
    cfn.create_stack.assert_not_called()
    if not missing:
        cfn.describe_stacks.assert_not_called()


@pytest.mark.parametrize("invalid", [
    {"bucket": "unexpected-bucket"},
    {"bucket": None},
    {"key": "intake/latest/bundle.zip"},
    {"key": None},
    {"version": "null"},
    {"version": ""},
    {"version": None},
])
def test_reject_invalid_dispatch_artifact(deploy_worker, invalid, capsys):
    """Reject unusable intake coordinates before submitting any update."""
    cfn, _ = existing_stack(**invalid)

    with pytest.raises(deploy_worker.DeploymentError) as error:
        deploy_worker.update_stack(cfn, TEMPLATE, LEAF, ROLE)

    cfn.update_stack.assert_not_called()
    cfn.get_waiter.assert_not_called()
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert "unexpected-bucket" not in str(error.value)


def test_releases_current_intake_bundle_preserves_schedule(deploy_worker):
    """Release the pinned intake bundle and digest without changing the schedule."""
    cfn, _ = existing_stack()

    deploy_worker.update_stack(cfn, TEMPLATE, LEAF, ROLE)

    assert cfn.describe_stacks.call_args_list == [
        call(StackName="tldw-worker"), call(StackName="tldw-intake"),
    ]
    cfn.update_stack.assert_called_once_with(
        StackName="tldw-worker", TemplateBody=TEMPLATE, RoleARN=ROLE,
        Capabilities=["CAPABILITY_IAM"],
        Parameters=[
            {"ParameterKey": "VpcId", "UsePreviousValue": True},
            {"ParameterKey": "WorkerImageDigest", "ParameterValue": LEAF},
            {"ParameterKey": "DispatchBucket", "ParameterValue": BUCKET},
            {"ParameterKey": "DispatchKey", "ParameterValue": KEY},
            {"ParameterKey": "DispatchVersion", "ParameterValue": VERSION},
            {"ParameterKey": "DispatchScheduleState", "UsePreviousValue": True},
        ],
    )
    cfn.get_waiter.assert_called_once_with("stack_update_complete")
    cfn.get_waiter.return_value.wait.assert_called_once_with(StackName="tldw-worker")


@pytest.mark.parametrize(("code", "message", "ignored"), [
    ("ValidationError", "No updates are to be performed.", True),
    ("ValidationError", "No updates are to be performed. Other error.", False),
    ("AccessDenied", "No updates are to be performed.", False),
    (None, None, False),
])
def test_empty_and_failed_update(deploy_worker, code, message, ignored):
    """Suppress only the exact update response and propagate waiter failures."""
    cfn, _ = existing_stack()
    error = RuntimeError("AWS failure")
    if code:
        vars(error)["response"] = {"Error": {"Code": code, "Message": message}}
        cfn.update_stack.side_effect = error
    else:
        cfn.get_waiter.return_value.wait.side_effect = error

    if ignored:
        deploy_worker.update_stack(cfn, TEMPLATE, LEAF, ROLE)
    else:
        with pytest.raises(RuntimeError) as raised:
            deploy_worker.update_stack(cfn, TEMPLATE, LEAF, ROLE)
        assert raised.value is error

    if code:
        cfn.get_waiter.assert_not_called()


@pytest.mark.parametrize("scenario", ["publish", "retry", "wrong-revision", "wrong-retry"])
def test_exact_artifact_retry(deploy_worker, scenario):
    """Publish the selected leaf and only reuse an immutable tag for that leaf."""
    ecr = Mock()
    lookup = {"imageDetails": [{"imageDigest": LEAF}]}
    missing = RuntimeError("missing")
    vars(missing)["response"] = {"Error": {"Code": "ImageNotFoundException"}}
    if scenario == "publish":
        ecr.describe_images.side_effect = [missing, lookup]
    elif scenario == "wrong-retry":
        ecr.describe_images.return_value = {"imageDetails": [{"imageDigest": DIGEST}]}
    else:
        ecr.describe_images.return_value = lookup
    registry = "123456789012.dkr.ecr.us-east-1.amazonaws.com"
    run = Mock(side_effect=[
        json.dumps({"manifests": [
            {"digest": LEAF, "platform": {"os": "linux", "architecture": "amd64"}},
        ]}),
        json.dumps({"os": "linux", "architecture": "amd64", "config": {"Labels": {
            "org.opencontainers.image.revision": "wrong" if scenario == "wrong-revision" else REVISION,
        }}}),
        "",
    ])
    tag = f"{REVISION}-{DIGEST.removeprefix('sha256:')}"
    source = "docker://ghcr.io/major/tldw"

    if scenario.startswith("wrong"):
        with pytest.raises(deploy_worker.DeploymentError):
            deploy_worker.publish_image(ecr, registry, "major/tldw", DIGEST, REVISION, run)
    else:
        assert deploy_worker.publish_image(ecr, registry, "major/tldw", DIGEST, REVISION, run) == LEAF

    assert run.call_args_list[0].args == ("inspect", "--raw", f"{source}@{DIGEST}")
    assert run.call_args_list[1].args == ("inspect", "--config", f"{source}@{LEAF}")
    if scenario == "publish":
        run.assert_called_with("copy", "--preserve-digests", f"{source}@{LEAF}",
                               f"docker://{registry}/tldw-worker:{tag}")
        assert ecr.describe_images.call_count == 2
    else:
        assert run.call_count == 2
    if scenario == "wrong-revision":
        ecr.describe_images.assert_not_called()
    else:
        ecr.describe_images.assert_called_with(repositoryName="tldw-worker", imageIds=[{"imageTag": tag}])
