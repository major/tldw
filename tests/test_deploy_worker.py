"""Exercise the production worker release without registry or AWS access."""

import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

DIGEST = "sha256:" + "a" * 64
LEAF = "sha256:" + "b" * 64
REVISION = "c" * 40
ROLE = "arn:aws:iam::123456789012:role/worker-cfn"
TEMPLATE = "Parameters:\n  VpcId: {Type: String}\n  WorkerImageDigest: {Type: String}\n"


@pytest.fixture
def deploy_worker(monkeypatch):
    """Load the repository deployment script without starting deployment."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("deploy_worker")


def existing_stack():
    """Return a client with an existing worker stack and a live VPC parameter."""
    cfn = Mock()
    cfn.describe_stacks.return_value = {"Stacks": [{"Parameters": [
        {"ParameterKey": "VpcId", "ParameterValue": "vpc-live"},
        {"ParameterKey": "WorkerImageDigest", "ParameterValue": DIGEST},
    ]}]}
    return cfn


@pytest.mark.parametrize(("digest", "role", "missing"), [
    ("latest", ROLE, None),
    (DIGEST, "", None),
    (DIGEST, ROLE, "VpcId"),
    (DIGEST, ROLE, "WorkerImageDigest"),
])
def test_digest_and_preconditions(deploy_worker, digest, role, missing):
    """Invalid inputs or absent template parameters must prevent any update."""
    cfn = existing_stack()
    if missing:
        cfn.describe_stacks.return_value["Stacks"][0]["Parameters"] = [
            item for item in cfn.describe_stacks.return_value["Stacks"][0]["Parameters"]
            if item["ParameterKey"] != missing
        ]

    with pytest.raises(deploy_worker.DeploymentError):
        deploy_worker.update_stack(cfn, TEMPLATE, digest, role)

    cfn.update_stack.assert_not_called()
    cfn.create_stack.assert_not_called()
    if not missing:
        cfn.describe_stacks.assert_not_called()


def test_preserves_params(deploy_worker):
    """Submit the checked-in template with only the published digest changed."""
    cfn = existing_stack()

    deploy_worker.update_stack(cfn, TEMPLATE, LEAF, ROLE)

    cfn.update_stack.assert_called_once_with(
        StackName="tldw-worker", TemplateBody=TEMPLATE, RoleARN=ROLE,
        Capabilities=["CAPABILITY_IAM"],
        Parameters=[
            {"ParameterKey": "VpcId", "UsePreviousValue": True},
            {"ParameterKey": "WorkerImageDigest", "ParameterValue": LEAF},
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
    cfn = existing_stack()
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
