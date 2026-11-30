# AWS worker rollout runbook

The dedicated `tldw-worker` CloudFormation stack in `us-east-1` uses the jobs table from [production intake](aws-production.md). The initial release processes only the `default` topic and does not support Discord failure alerts. A Fargate task runs one worker tick, processes at most one eligible job, and exits. There is no always-on task or NAT gateway in this setup. For a manual run, use public subnets with an internet route, assign a public IP to the task, and use the stack's `SecurityGroupId` for HTTPS egress.

## Admin setup

1. In a private AWS admin session, ensure the GitHub Actions OIDC provider exists and apply the [bootstrap template](../infra/aws/bootstrap.yaml) for the private `tldw-worker` ECR repository. Seed the repository with a verified Linux amd64 image for the initial stack creation. The `EnableGitHubPublisher` bootstrap parameter defaults to `false`; routine releases use the separate worker deploy role below.
2. Create or update `tldw-worker` with the [worker template](../infra/aws/worker.yaml). Pass exact resource identifiers:

   | Parameter | Value |
   | --- | --- |
   | `VpcId` | VPC for the task subnets and worker security group |
   | `WorkerImageDigest` | Full `sha256:` digest of the Linux amd64 image in ECR |
   | `UseWorkerTask` | `false` by default. Set to `true` only for the approved worker runtime setup after history reconciliation. This provisions the worker task definition, roles, and artifact bucket; it does not launch a task. |
   | `JobsTableArn` | Exact DynamoDB ARN for the intake stack's `JobsTableName` output |
   | `DiscordWebhookSecretArn` | Exact Secrets Manager ARN for the default-topic Discord webhook |
   | `OpenAIKeySecretArn` | Exact Secrets Manager ARN for the OpenAI API key |

   Look up secret ARNs using Secrets Manager metadata. Do not retrieve or print secret values during setup or verification, or put them in task overrides, logs, or GitHub variables. The `WorkerExecutionRole` pulls the image, writes logs, and reads only the two scoped secret ARNs for ECS injection. `WorkerRole` is the application task role for the jobs table, task status in the worker cluster, and the worker artifact prefixes. The network canary uses the separate `ExecutionRole` for image pulls and logs, with no Discord or OpenAI secrets.
3. Once both task definitions exist, apply the [worker release access template](../infra/aws/worker-deploy-access.yaml) in the admin session:

   | Parameter | Value |
   | --- | --- |
   | `CanaryExecutionRoleArn` | `executionRoleArn` of the task definition at `CanaryTaskDefinitionArn` |
   | `WorkerExecutionRoleArn` | `WorkerExecutionRoleArn` output of the worker stack |
   | `WorkerTaskRoleArn` | `WorkerRoleArn` output of the worker stack |
   | `CanaryTaskDefinitionFamily` | Network canary task definition family, without revision |
   | `WorkerTaskDefinitionFamily` | Worker task definition family, without revision |
   | `WorkerClusterArn` | `ClusterArn` output of the worker stack |

   Set `AWS_WORKER_DEPLOY_ROLE_ARN` to `DeployRoleArn` and `AWS_WORKER_CFN_ROLE_ARN` to `ExecutionRoleArn` from the access stack outputs in the GitHub `production` environment. Allow deployments only from `main` and allow no tags. The OIDC deploy role publishes to ECR and updates the existing worker stack through the CloudFormation execution role. That execution role manages task definition releases and passes the scoped ECS roles; it is not a task role. Keep initial provisioning and IAM changes in the admin session.

## Import k3s history before enabling any sender

Drain legacy work and stop the k3s sender. Take a consistent snapshot of its SQLite queue (`/data/queue.sqlite3` in the [deployment](../k8s/deployment.yaml)) and reconcile capture against legacy terminal history and Discord delivery records. Set `JOBS_TABLE` to the live intake `JobsTableName` and `SQLITE_SNAPSHOT` to the snapshot path. From the repository root, dry-run the [importer](../scripts/import_legacy_jobs.py):

```sh
AWS_DEFAULT_REGION=us-east-1 uv run python scripts/import_legacy_jobs.py \
  --database "$SQLITE_SNAPSHOT" --table "$JOBS_TABLE"
```

The dry run validates local history without writing to DynamoDB. Resolve invalid rows, pending work, or unsent legacy failure alerts before proceeding. Only before enabling any sender, rerun the same command with `--apply` using AWS credentials scoped to the target table. Confirm the applied count and inspect representative `legacy_terminal` rows in DynamoDB. If the apply reports an error, some rows may already have been written. Keep sending disabled and reconcile the partial import before continuing.

## Release and targeted canary

1. The [GitHub workflow](../.github/workflows/main.yml) deploys on pushes to `main` after its prerequisites pass. The [release script](../scripts/deploy_worker.py) checks the source image's Linux amd64 platform and OCI revision against the release commit, copies the exact manifest to ECR, and independently checks the ECR digest. It updates `WorkerImageDigest` on the existing stack and preserves the other parameter values. It does not run the worker.
2. Record the release commit and verify the ECR digest against the successful release, the live stack's `WorkerImageDigest`, and the image pinned in the selected `WorkerTaskDefinitionArn` revision. Confirm the image's `org.opencontainers.image.revision` matches that commit. The `network-canary` task at `CanaryTaskDefinitionArn` runs `yt-dlp --version` by default; for a YouTube connectivity check, override only its command with `yt-dlp` arguments for one public video. This does not verify worker processing or delivery.
3. Keep unattended scheduling off pending a successful targeted worker canary. With the history import verified and the legacy sender stopped, choose a captured, due `default` job that is still pending with no legacy terminal marker or send intent. Launch one Fargate task in `ClusterArn` using the verified `WorkerTaskDefinitionArn` and the `worker` container environment override `TLDW_CANARY_VIDEO_ID=<11-character YouTube video ID>`. The override limits selection to that video; it does not make an ineligible job runnable. This is a real sending task, not a dry run.
4. Check that ECS reports the task `STOPPED`, the worker container exited with code `0`, and its `imageDigest` matches the verified release. Read the target DynamoDB row and confirm `status=terminal` and `terminal_state=DONE`, and verify that the expected summary reached the intended Discord channel. A clean exit alone is not success: a task can exit without selecting a job. Record the task ARN, video ID, job outcome, and delivery evidence without recording any secret values.

The worker stores audio under `audio/<video_id>.<extension>` and transcripts under `transcripts/<video_id>.txt` in `WorkerArtifactBucketName`, separate from the bootstrap artifact bucket. The jobs table holds checkpoint keys; task-local scratch is temporary.

## Investigate and roll back

- The worker records `send_intent` before posting to Discord. An intent without a confirmed `DONE` can mean no delivery, partial delivery, or completed delivery. Manually read the relevant Discord messages before deciding how to reconcile. Never blindly reopen a terminal job, clear intent, or replay a send.
- The jobs table lock row is keyed by `video_id=!worker_lock`. A stale lock may be replaced only if ECS confirms that the exact recorded task ARN is `STOPPED` in the worker cluster and both the recorded task ARN and `owner` still match when replacing the lock. Do not clear a running lock. Missing, unknown, or unconfirmed owner status requires investigation, not takeover.
- If a rollout regresses, keep unattended scheduling off and do not launch more tasks. Inspect existing task and job state before any recovery. Roll back the release to the previous verified digest and task definition configuration through an approved stack update; verify the resulting stack status and digest. Preserve the worker artifact bucket and intake jobs table. Do not delete or recreate them to roll back, and do not use `UseWorkerTask=false` as an image rollback: it removes runtime resources from the stack even though the bucket is retained. Rolling back code does not undo job state or Discord messages.
- When CloudFormation replaces the network canary or worker task definition, it retains the old revision for rollback. Deleting the stack also retains these task definitions. Retaining a revision does not launch a task or incur Fargate charges. Fargate charges apply only when tasks run. Cleanup is an explicit administrator action: deregister an unused revision by its exact task definition ARN only after confirming that no running tasks use it and the dispatcher does not reference it.
