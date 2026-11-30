# AWS production intake runbook

Production intake is the existing `tldw-intake` CloudFormation stack in `us-east-1`. The public callback handles WebSub verification and puts signed YouTube notifications on SQS. A private scheduled Lambda renews managed subscriptions using verified lease state. Capture consumes SQS records and stores deduplicated jobs in DynamoDB, keyed by `video_id`, with no TTL. The intake stack does not process jobs or send to Discord. The [dedicated AWS worker stack](aws-worker.md) provides the optional Fargate worker. Reconcile captured jobs against legacy processing and delivery records before enabling any sender.

## Admin setup

1. Use a private AWS admin session, not GitHub Actions. Create or update `tldw-bootstrap` from the [bootstrap template](../infra/aws/bootstrap.yaml) for the versioned artifact bucket. Ensure the account has a GitHub Actions OIDC provider.
2. Create or update `tldw-deploy-access` from `infra/aws/deploy-access.yaml`. Use the live intake stack's `HubSecretArn`, the bootstrap stack's `ArtifactBucketName`, and the exact live Lambda runtime role ARNs for `CallbackRoleArn`, `RenewalRoleArn`, and `CaptureRoleArn`. Do not substitute wildcard ARNs or pass the secret value.
   - For `IntakeQueueArn`, use the live intake stack's `QueueUrl` output in `aws sqs get-queue-attributes --region us-east-1 --queue-url "$QUEUE_URL" --attribute-names QueueArn --query 'Attributes.QueueArn' --output text`. Pass the returned ARN, not the queue URL or a wildcard.
   - For `RenewalSchedulerRoleArn`, look up the physical role name for the live intake stack's `RenewalSchedulerRole` logical resource. Run `aws iam get-role --role-name "$RENEWAL_SCHEDULER_ROLE_NAME" --query 'Role.Arn' --output text` and pass the exact returned ARN, not a wildcard.
3. In the GitHub `production` environment, set the variables `AWS_DEPLOY_ROLE_ARN` and `AWS_CFN_EXECUTION_ROLE_ARN` from the access stack outputs `DeployRoleArn` and `ExecutionRoleArn`, respectively. Allow deployments only from the `main` branch and allow no tags. OIDC supplies short-lived credentials; do not store AWS access keys in GitHub.
4. Apply `infra/aws/intake-stack-policy.json` administratively to `tldw-intake`. It denies replacement and deletion of live logical IDs: `IntakeQueue`, `HubSecret`, `PendingIntents`, `CallbackFunction`, `CallbackFunctionUrl`, `Jobs`, and `CaptureDeadLetterQueue`. Preserve these IDs in the [intake template](../infra/aws/intake.yaml).

## Deploy and roll back

- The [workflow](../.github/workflows/main.yml) validates pull requests and merge-queue builds without production AWS credentials. After checks pass on `main`, the production job builds a deterministic ZIP containing only `callback.py`, `renewal.py`, `websub_request.py`, `capture.py`, and `tldw/feed.py` (no `tldw/__init__.py`). It publishes a versioned S3 artifact and pins the stack to its bucket, key, and object version, not an unversioned `latest` pointer.
- The CI intake deployment updates only the existing `tldw-intake` stack in `us-east-1` for approved code and configuration changes. Preserve the live `ChannelIds`, `ManagedChannelIds`, `RenewalScheduleState`, and `CaptureEnabled` values rather than resetting them to defaults. Handle IAM or resource expansion as a separate admin change. The CloudFormation execution role passed on an approved update stays associated with the stack; omitting the role on a later update does not restore admin permissions. For admin work requiring more access, explicitly choose an approved execution role.
- Record the deployed bucket, key, and object version. If a release regresses, merge a revert PR that restores the previous code or configuration and pins the previous known-good artifact in the approved stack update. Verify the resulting stack status and artifact version. A code rollback does not undo captured jobs.

## Monitor and recover

- Confirm an operational subscription to the SNS topic exposed as `RenewalAlarmTopicArn`; alarms do not reach operators without a confirmed subscriber. Monitor renewal errors and missing invocations, intake queue age, and messages in the capture dead-letter queue (DLQ).
- The intake queue and standard DLQ each retain messages for 14 days. Moving a message to the DLQ does not reset its original enqueue time, so investigate promptly. A whole malformed SQS record, including the batch of entries it contains, can reach the DLQ. Inspect the record and capture logs, fix the cause, then redrive recoverable records before expiry.
