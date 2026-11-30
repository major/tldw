"""Verify AWS deployment decisions without contacting AWS."""

import hashlib
import importlib
import io
from pathlib import Path
from unittest.mock import Mock, call
from zipfile import ZipFile

import pytest


@pytest.fixture
def deploy(monkeypatch):
    """Load the repository deployment script without starting deployment."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("deploy_aws")


def test_deterministic_bundle(deploy, tmp_path):
    """Package only the specified files, independent of source metadata."""
    expected = {}
    for source in (
        "infra/aws/intake/callback.py",
        "infra/aws/intake/capture.py",
        "infra/aws/intake/renewal.py",
        "infra/aws/intake/websub_request.py",
        "infra/aws/worker/dispatch.py",
        "src/tldw/feed.py",
    ):
        path = tmp_path / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        expected[source.removeprefix("src/") if source.startswith("src/") else path.name] = (
            source.encode()
        )
    (tmp_path / "infra/aws/intake/extra.py").touch()

    bundle = deploy.build_bundle(tmp_path)
    (tmp_path / "infra/aws/intake/callback.py").chmod(0o700)

    assert bundle == deploy.build_bundle(tmp_path)
    with ZipFile(io.BytesIO(bundle)) as archive:
        assert archive.namelist() == sorted(expected)
        assert {name: archive.read(name) for name in archive.namelist()} == expected


LIVE_KEYS = ["CaptureEnabled", "ChannelIds", "ManagedChannelIds", "RenewalScheduleState"]
IDENTITY_KEYS = ["QueueUrl", "HubSecretArn", "PendingIntentsTableName", "CallbackUrl", "JobsTableName"]
ROLE = "arn:aws:iam::123456789012:role/executor"


class S3Error(Exception):
    """Expose the error code returned by an S3 client."""

    def __init__(self, code, message=""):
        """Set up the public client error response."""
        self.response = {"Error": {"Code": code, "Message": message}}


@pytest.mark.parametrize(
    ("upload", "head", "expected"),
    [
        ({"VersionId": "new"}, None, "new"),
        ({"VersionId": "null"}, None, None),
        ({}, None, None),
        (S3Error("PreconditionFailed"), {"VersionId": "existing"}, "existing"),
        (S3Error("412"), {"VersionId": "existing"}, "existing"),
        (S3Error("412"), {"VersionId": "null"}, None),
        (S3Error("412"), {}, None),
        (S3Error("412"), S3Error("403"), None),
        (S3Error("403"), None, None),
        (S3Error("409"), None, None),
    ],
)
def test_artifact_version_selection(deploy, upload, head, expected):
    """Publish without ListBucket and read existing versions only after a 412."""
    s3 = Mock()
    for operation, response in (
        (s3.put_object, upload),
        (s3.head_object, S3Error("403") if head is None else head),
    ):
        if isinstance(response, Exception):
            operation.side_effect = response
        else:
            operation.return_value = response
    bundle = b"bundle"
    key = f"intake/{hashlib.sha256(bundle).hexdigest()}/bundle.zip"

    if expected is None:
        error = head if head is not None else upload
        with pytest.raises(S3Error if isinstance(error, S3Error) else deploy.DeploymentError) as exc:
            deploy.publish_bundle(s3, "bucket", bundle)
        if isinstance(error, S3Error):
            assert exc.value is error
    else:
        assert deploy.publish_bundle(s3, "bucket", bundle) == (key, expected)

    calls = [call.put_object(Bucket="bucket", Key=key, Body=bundle, IfNoneMatch="*")]
    if head is not None:
        calls.append(call.head_object(Bucket="bucket", Key=key))
    assert s3.mock_calls == calls


def stack(bucket="bucket", missing_param=None, missing_output=None, changed_output=None):
    """Return existing parameters and protected physical identities."""
    return {"Stacks": [{
        "Parameters": [
            {"ParameterKey": key, "ParameterValue": "admin-configured"}
            for key in LIVE_KEYS if key != missing_param
        ] + [{"ParameterKey": "CodeBucket", "ParameterValue": bucket}],
        "Outputs": [
            {"OutputKey": key, "OutputValue": "changed" if key == changed_output else key}
            for key in IDENTITY_KEYS if key != missing_output
        ],
    }]}


@pytest.mark.parametrize("issue", ["role", "bucket", "missing-stack", "parameter", "output"])
def test_update_preflight(deploy, issue):
    """Fail without updating or creating a stack when prerequisites are missing."""
    cfn = Mock()
    cfn.describe_stacks.return_value = stack(
        bucket="other" if issue == "bucket" else "bucket",
        missing_param="CaptureEnabled" if issue == "parameter" else None,
        missing_output="JobsTableName" if issue == "output" else None,
    )
    if issue == "missing-stack":
        cfn.describe_stacks.side_effect = S3Error("ValidationError", "Stack does not exist")

    with pytest.raises((deploy.DeploymentError, S3Error)):
        deploy.update_stack(cfn, "template", "bucket", "key", "version", "" if issue == "role" else ROLE)

    cfn.update_stack.assert_not_called()
    cfn.create_stack.assert_not_called()
    cfn.create_change_set.assert_not_called()


@pytest.mark.parametrize("outcome", [
    "noop", "near-noop", "wrong-code", "rollback", "updated", *IDENTITY_KEYS,
])
def test_update_outcomes(deploy, outcome, capsys):
    """Preserve live values and require a completed update with stable identities."""
    cfn = Mock()
    cfn.describe_stacks.side_effect = [
        stack(), stack(changed_output=outcome)
    ]
    if outcome in {"noop", "near-noop", "wrong-code"}:
        cfn.update_stack.side_effect = S3Error(
            "AccessDenied" if outcome == "wrong-code" else "ValidationError",
            "No updates are to be performed." + (" extra" if outcome == "near-noop" else ""),
        )
    waiter = Mock()
    cfn.get_waiter.side_effect = {"stack_update_complete": waiter}.__getitem__
    if outcome == "rollback":
        waiter.wait.side_effect = deploy.DeploymentError("Rollback")

    def update():
        """Invoke the update with an explicit executor."""
        deploy.update_stack(cfn, "template", "bucket", "key", "version", ROLE)

    if outcome in {"noop", "updated"}:
        update()
    else:
        with pytest.raises((deploy.DeploymentError, S3Error)):
            update()

    request = cfn.update_stack.call_args.kwargs
    parameters = {param["ParameterKey"]: param for param in request.pop("Parameters")}
    assert request == {
        "StackName": "tldw-intake", "TemplateBody": "template", "RoleARN": ROLE,
        "Capabilities": ["CAPABILITY_IAM"],
    }
    assert parameters == {
        **{key: {"ParameterKey": key, "UsePreviousValue": True} for key in LIVE_KEYS},
        **{
            key: {"ParameterKey": key, "ParameterValue": value}
            for key, value in {"CodeBucket": "bucket", "CodeKey": "key", "CodeVersion": "version"}.items()
        },
    }
    cfn.create_change_set.assert_not_called()
    cfn.execute_change_set.assert_not_called()
    if outcome in {"rollback", "updated", *IDENTITY_KEYS}:
        waiter.wait.assert_called_once_with(StackName="tldw-intake")
    else:
        waiter.wait.assert_not_called()
    output = capsys.readouterr().out
    assert ("Update complete" in output) == (outcome == "updated")
    assert ("No updates are to be performed." in output) == (outcome == "noop")
