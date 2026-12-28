# tldw

**T**oo **L**ong; **D**idn't **W**atch. A PubSubHubbub subscriber for YouTube channels that queues new videos, transcribes audio, and delivers summaries to Discord. :bell: :tv:

## Why :thinking:

YouTube still exposes a WebSub-style push endpoint for channel uploads. Polling the RSS feed works, but it is wasteful at idle and laggy when busy. Subscribing is one POST per channel, then notifications stream in. `tldw` does the subscribe, the verify handshake, and the renewal so you do not have to read the spec. :sparkles:

## Install :package:

```bash
git clone <repo-url> tldw
cd tldw
uv sync --all-extras --dev
```

`uv` reads `uv.lock` so the install is deterministic. Python 3.15 is required. :lock:

## Configure :gear:

`channels.yaml` in the project root is the default list:

```yaml
channels:
  - channel_id: UC_ywfvIR2JrnMuZt33y7QYQ
    name: Example channel
  - channel_id: UCvJZEG5x-DVYZKTz--pS39w
```

Each entry requires a string `channel_id`; `name` is optional metadata.

A channel id is the `UC...` value you find on the channel's YouTube page or in the URL of any of its videos. Two ways to override:

| Method | Behavior |
| --- | --- |
| Edit `channels.yaml` | Used when no env override is set |
| `TLDW_CHANNEL_IDS="UC_xxx,UC_zzz"` (CSV) | Replaces the file when non-empty |

Environment variables (all read from the `TLDW_` namespace):

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `TLDW_CALLBACK_URL` | Yes (for subscribes) | unset | Public URL the hub will POST notifications to |
| `TLDW_CHANNELS_FILE` | No | `channels.yaml` | Path to the YAML channel list |
| `TLDW_CHANNEL_IDS` | No | unset | CSV override for the channel list |
| `TLDW_TOPICS_FILE` | No | unset | Opt in to topics YAML; conflicts with a nonempty channel CSV |
| `TLDW_PROMPTS_FILE` | No | `prompts.yaml` | Optional override path for the YAML mapping of YouTube channel IDs to summary prompt files |
| `TLDW_HUB_SECRET` | No | unset | HMAC secret for signing deliveries. When set, every incoming notification must carry a matching `X-Hub-Signature: sha1=...` header |
| `TLDW_DISCORD_WEBHOOK_URL` | No | unset | Legacy Discord destination and default topic destination in the example; without a usable destination the worker does not run |
| `TLDW_DISCORD_ALERT_USER_ID` | No | unset | Discord user snowflake (17 to 20 digits) to mention for video pipeline failures |
| `TLDW_QUEUE_FILE` | No | `queue.sqlite3` | Path to the SQLite queue database. Persist this directory in container deployments |
| `TLDW_TRANSCRIPT_DIR` | No | `transcripts` | Directory where the audio pipeline caches its `.txt` transcripts |
| `TLDW_TRANSCRIPT_LINES` | No | `10` | How many transcript lines to include in each Discord message |
| `TLDW_POLL_BASE_SECONDS` | No | `600` | First retry delay in seconds |
| `TLDW_POLL_CAP_SECONDS` | No | `3600` | Maximum poll backoff delay in seconds |
| `TLDW_GIVEUP_SECONDS` | No | `172800` | Stop retrying a video after this many seconds |
| `TLDW_YOUTUBE_RATE_LIMIT_COOLDOWN_SECONDS` | No | `900` | Initial download pause after HTTP 429 |
| `TLDW_YOUTUBE_AUTH_COOLDOWN_SECONDS` | No | `3600` | Initial download pause after a bot challenge |
| `TLDW_YOUTUBE_FORBIDDEN_COOLDOWN_SECONDS` | No | `1800` | Retry delay for isolated HTTP 403 errors and initial pause for widespread 403s |
| `TLDW_YOUTUBE_MAX_COOLDOWN_SECONDS` | No | `21600` | Maximum pause after failed recovery probes |
| `TLDW_YTDLP_COOKIES_FILE` | No | unset | Optional path to a Netscape-format cookies file. Improves reliability when YouTube applies bot checks |
| `TLDW_OPENAI_API_KEY` | Yes (for worker) | unset | Shared API key for transcription and optional summary generation; the worker exits without it |
| `TLDW_OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | Base URL for audio transcription and summary generation |
| `TLDW_LLM_MODEL` | No | unset | Responses API model for takeaways, e.g. `gpt-6.2-sol`. Blank or unset sends a plain transcript digest |
| `TLDW_LLM_REASONING_EFFORT` | No | `medium` | Reasoning effort supported by the configured summary model |
| `TLDW_LLM_TIMEOUT_SECONDS` | No | `600.0` | Overall budget for one takeaway call |
| `TLDW_LLM_REQUEST_TIMEOUT_SECONDS` | No | `240.0` | HTTP timeout for the Responses API request. Must be greater than 0 |
| `TLDW_LLM_MAX_INPUT_CHARS` | No | `300000` | Hard cap on transcript characters sent to the model. Longer transcripts are truncated with a warning |
| `TLDW_TAKEAWAY_MAX_BULLETS` | No | `5` | Maximum bullets kept per takeaway |
| `TLDW_AUDIO_DOWNLOAD_DELAY_SECONDS` | No | `300` | Delay before the first audio download. Debounces notifications and gives YouTube's pipeline time to finish producing the video |
| `TLDW_AUDIO_DIR` | No | `audio` | Directory for raw audio downloads and compressed artifacts. May be ephemeral: the worker re-downloads on crash before the transcript is cached |
| `TLDW_AUDIO_FORMAT` | No | `webm` | Output container for ffmpeg. Must be in OpenAI's accepted set: `mp3`, `mp4`, `mpeg`, `mpga`, `m4a`, `wav`, or `webm`. Use `webm` for the smallest files (Opus codec) |
| `TLDW_AUDIO_BITRATE` | No | `32k` | Target bitrate for ffmpeg Opus encoding. `32k` is enough for speech and keeps a 1-hour video under 15 MB, well under OpenAI's 25 MB upload limit |
| `TLDW_DOWNLOAD_TIMEOUT_SECONDS` | No | `600` | Total seconds allowed for one yt-dlp attempt, including extraction and retries |
| `TLDW_FFMPEG_TIMEOUT_SECONDS` | No | `900` | Per-call ffmpeg timeout, in seconds |
| `TLDW_TRANSCRIBE_MODEL` | No | `gpt-transcribe` | OpenAI speech-to-text model. `gpt-transcribe` is the current recommended model; the `gpt-4o-transcribe` family is deprecated and shuts down 2027-02-26 |
| `TLDW_TRANSCRIBE_LANGS` | No | `["en"]` | JSON list of ISO-639-1 language hints to pass to the transcription API |
| `TLDW_TRANSCRIBE_TIMEOUT_SECONDS` | No | `600` | Total transcription timeout, including preparation and all requests, in seconds |
| `TLDW_INCLUDE_SHORTS` | No | `false` | When `true`, YouTube Shorts are delivered alongside full-length videos. Shorts URLs (`/shorts/<id>`) are filtered out by default so the digest focuses on long-form uploads |
| `TLDW_INCLUDE_LIVE` | No | `false` | By default, upcoming, current, recently ended, and replayed live events are skipped using metadata before audio download, not filtered from the feed. Set `true` to restore the original behavior for new pending videos. Terminal records are not revived, and older cached or overdue records are not retroactively filtered |

For private channels, use a separate file via `TLDW_CHANNELS_FILE` or use the `TLDW_CHANNEL_IDS` CSV override. Do not commit private channel lists. :file_folder:

**Migration:** `TLDW_CHANNELS_FILE` now expects YAML with `channels` entries as shown above, rather than the old `channel_ids` list. Convert custom files to the new schema. The CSV override still works. Rebuild container images to include the updated default list.

For opt-in topic routing and a safe migration, see [Topics YAML](docs/topics.md).

### What happens when no webhook is configured

In legacy mode, when `TLDW_DISCORD_WEBHOOK_URL` is unset, the lifespan does not start the transcript worker. Videos are still enqueued, but nothing is downloaded or sent. Configure the destination and restart to drain the persistent queue. In topic mode, enabled topics require destinations at startup. If no configured topic has a usable destination, the worker is skipped and existing queued work remains stored. When all topics are disabled, new notifications are dropped rather than queued.

Set `TLDW_DISCORD_ALERT_USER_ID` to opt in to operational failure alerts in the same channel as summaries, using the same webhook. The SQLite queue persists the first terminal failure per video and stage, including across restarts. On upgrade, it removes old retry alerts (sent or unsent) so they do not block future terminal alerts. Existing terminal videos are not backfilled. Retrying failures, including timeouts, transient download errors, and retryable transcription errors, remain in worker logs only and stay silent in Discord until the video stops retrying and reaches a terminal failure such as the 48 hour give-up, an unavailable video, a permanent transcription error, or an exhausted analysis retry budget. Queued video alerts show the failure time and the video's current status. For a shared YouTube outage, the worker sends one pause alert and one recovery alert, both to the topic that triggered the original pause. Extending the pause does not send another alert.

A separate background task checks the alert queue at startup and every five seconds when idle. It can deliver alerts while a video is downloading, transcribing, or waiting for a summary. Delivery is at least once, so a crash after Discord accepts an alert can rarely cause a duplicate. A Discord outage cannot be reported to Discord until it recovers. Startup configuration failures, including a missing OpenAI API key, do not generate alerts, but they do not prevent delivery of existing alerts if a webhook is configured. Unset the ID to disable alert creation and delivery without disabling summaries.

### Persistent storage

Keep `TLDW_QUEUE_FILE` (and its parent directory), `TLDW_TRANSCRIPT_DIR`, and `TLDW_AUDIO_DIR` on persistent storage: a named volume in Compose or a PersistentVolumeClaim in Kubernetes. The container defaults place all three under `/data`. An `emptyDir` or a container-local path loses the queue or checkpoints when the pod is rescheduled. Because the PubSubHubbub hub does not redeliver a notification after a 200 response, a lost queue means those videos are silently dropped.

### Worker concurrency and recovery

The worker claims at most four videos at once; the rest stay in SQLite. YouTube downloads and recovery probes stay serial, with at least five seconds between the end of one probe and the start of the next. ffmpeg compression handles one video at a time. Transcription, summary generation, and Discord each handle at most two videos at a time, with one delivery at a time per webhook, including any Discord 429 retry. A later video can be delivered before an earlier one.

A lock file beside the queue prevents two local schedulers from processing the same database. Don't remove it while the service is running. After a restart, the worker reclaims interrupted jobs and uses their last committed checkpoint: the compressed audio or the transcript. If Discord accepted a digest just before an interruption, a retry can post it again.

### Download deadlines and shutdown

yt-dlp uses a 30-second socket timeout and up to three download retries. `TLDW_DOWNLOAD_TIMEOUT_SECONDS` limits the whole attempt, not each request. The separate ffmpeg compression step has its own timeout.

On timeout, the worker discards partial media, records `download_timeout` and moves on to other due videos. The video retries from the time of failure with exponential backoff (`TLDW_POLL_BASE_SECONDS` up to `TLDW_POLL_CAP_SECONDS`). A timeout alone does not pause other downloads.

On either timeout or shutdown, the worker sends `SIGTERM` to the download process group, allows up to three seconds for cleanup, then sends `SIGKILL` if necessary and waits for the child to exit. Kubernetes allows 30 seconds for the whole pod to shut down; it need not wait for the full download deadline.

### YouTube download pauses

The worker pauses new YouTube downloads **across all topics** after HTTP 429 (15 minutes by default), a `Sign in to confirm you're not a bot` challenge (one hour), or HTTP 403 on three distinct videos within ten minutes (30 minutes). SQLite preserves the pause across restarts. Transcription, analysis, and delivery continue when the required files are cached.

After the pause, the worker tries one eligible download. Success resumes downloads. Another shared failure doubles the pause up to the configured maximum (six hours by default). All four cooldown settings must be positive seconds, and the maximum must be at least as long as each initial pause.

Deferred downloads do not count as attempts. Repeated HTTP 429 responses no longer cause the worker to give up on a video, but the overall retry window (`TLDW_GIVEUP_SECONDS`, 48 hours from enqueue by default) continues to run during a pause.

A generic “video unavailable” message or missing format triggers normal retry backoff. Explicitly private or removed videos are terminal. The worker does not automatically retry older `GIVE_UP_UNAVAILABLE` records because some may be genuinely unavailable.

### Cookies for bot-checked egress IPs :cookie:

If bot challenges persist or `yt-dlp` repeatedly logs `ERROR: Did not get any data blocks`, check that the worker can read a current cookies file from a browser session signed in to YouTube. Export cookies in Netscape format with an extension such as "Get cookies.txt LOCALLY" (Firefox) or "cookies.txt" (Chrome), then save the file somewhere the worker can read, for example `/data/youtube-cookies.txt`, and point `TLDW_YTDLP_COOKIES_FILE` at it.

The shipped `compose.yml` already mounts the `tldw-data` volume at `/data`. Drop the cookies file at `/data/youtube-cookies.txt` and set `TLDW_YTDLP_COOKIES_FILE=/data/youtube-cookies.txt` in the environment, and the worker picks it up on the next start.

In Kubernetes, mount the file from a `Secret` (or a `ConfigMap` if you do not mind the file being readable in etcd):

```yaml
volumes:
  - name: youtube-cookies
    secret:
      secretName: youtube-cookies
containers:
  - name: tldw
    env:
      - name: TLDW_YTDLP_COOKIES_FILE
        value: /etc/secrets/youtube-cookies/cookies.txt
    volumeMounts:
      - name: youtube-cookies
        mountPath: /etc/secrets/youtube-cookies
        readOnly: true
```

YouTube session cookies expire, typically after a few weeks of inactivity. When they go stale the original symptom comes back, so refresh the file from the browser and restart the pod.

An isolated HTTP 403 or `Forbidden` retries after `TLDW_YOUTUBE_FORBIDDEN_COOLDOWN_SECONDS` (30 minutes by default), independently of poll backoff. Repeated failures on the same video alone do not pause other downloads.

Search worker logs for `yt-dlp HTTP 403:` to see whether the failure happened before the media download (`stage=extract`) or after yt-dlp selected a format and began the download stage (`stage=download`). When available, the log includes the format ID, extension, protocol, and selected media hostname, not the full media URL or request headers.

### LLM video takeaways

The worker sends audio to OpenAI for transcription and requires `TLDW_OPENAI_API_KEY`. Set `TLDW_LLM_MODEL` to send transcripts to the OpenAI Responses API and render the selected output layout as one Discord message. The default layout posts a briefing header plus three takeaway embeds. Each takeaway has a short title, a summary, and bullet points that may link back to supported timestamps in the video. With no summary model set, Discord receives a plain digest with the first `TLDW_TRANSCRIPT_LINES` lines of the transcript.

Compressed audio is split without re-encoding when needed, with a size-aware interval of at most 20 minutes and a one-second boundary tolerance per chunk. Each chunk has a 24 MB safety cap. The source is limited to 128 chunks worth of bytes and 2,560 minutes. All chunks are validated before any request, including a duration metadata sanity check against the source; this does not prove the audio can be decoded. At most 128 generated chunks are accepted, but this is not a hard limit on files generated by ffmpeg. Normalized inputs and the total timeout (600 seconds by default) constrain preparation. Chunks are sent serially under that same timeout. Local validation failures stop retries, while tool and I/O failures retry. There is no chunk checkpoint, so a worker retry repeats earlier requests and may repeat billing. The original compressed audio is kept on failure. Failure reasons use fixed, sanitized descriptions; provider text is not included.

The worker accepts plain strings as takeaway bullet text. If a field exceeds its character limit by at most 10%, the worker can shorten it at a word boundary and add an ellipsis. It must retain at least 90% of the field's character budget and pass the selected layout's validation.

Invalid or incomplete summary replies, timeouts, connection errors, HTTP 429 rate limits, and 5xx responses get up to 3 LLM attempts per video. The worker retries silently using the cached transcript. The backoff starts at `TLDW_POLL_BASE_SECONDS` and doubles up to `TLDW_POLL_CAP_SECONDS`. Retries use no YouTube download budget. Authentication, configuration, exhausted quota, and content refusals are permanent failures.

A permanent error, or a transient error on the third attempt, produces one failure notice. With `TLDW_DISCORD_ALERT_USER_ID` set, the worker queues a single analysis alert that mentions the user. If Discord is unavailable, the worker retries alert delivery without repeating analysis. Otherwise, when alerts are disabled, the worker posts a plain `⚠️ Summary failed` notice. The video is marked done with detail `llm_error` once the alert is queued or the plain notice is sent.

#### Configure OpenAI takeaways

Set `TLDW_LLM_MODEL=gpt-6.2-sol` and supply `TLDW_OPENAI_API_KEY` through your
deployment's secret configuration. A custom `TLDW_OPENAI_BASE_URL` must support
both audio transcription and Responses with strict Structured Outputs for the
selected model. Reasoning effort defaults to `medium`.

Each analysis attempt sends one request containing the video title, transcript,
trusted briefing instructions, and a schema for the selected layout. The worker
validates the resulting JSON before sending it to Discord. Requests set
`store=false`; OpenAI's [API data retention policies][openai-data] still apply.

**Migrating from OpenCode:** Remove `TLDW_OPENCODE_URL`, `TLDW_OPENCODE_PASSWORD`,
and `TLDW_OPENCODE_DIRECTORY`, and set `TLDW_LLM_MODEL` to keep summaries enabled.
The old settings are ignored. Before enabling summaries in production, compare
the new briefings with the previous output on representative transcripts,
including long videos, Ciovacco, and sources with few concrete details. Check
claim accuracy, numbers, conditions, attribution, and output layout.

[openai-data]: https://developers.openai.com/api/docs/guides/your-data/

#### Channel-specific prompts and layouts

The default [`prompts.yaml`](prompts.yaml) manifest is loaded automatically from
the repository root, or `/opt/app-root/src/prompts.yaml` in the container image.
It maps channel `UC_ywfvIR2JrnMuZt33y7QYQ` to the
[CiovaccoCapital prompt](prompts/ciovacco.md) and
[Ciovacco layout](outputs/ciovacco.yaml). The prompt prioritizes Chris's market
view, spoken evidence, and conditions that would change his view. The layout
includes up to 15 distinct spoken instrument comparisons and optional evidence
sections, using only what Chris says without inferring from chart images. Set
`TLDW_PROMPTS_FILE` to use a different manifest path.

Each `channels` entry maps a stable YouTube channel ID to either a prompt file
shorthand or a mapping with `prompt`, `output`, or both. The string shorthand
sets only the prompt. All paths must be relative to the manifest.

```yaml
channels:
  UC_ywfvIR2JrnMuZt33y7QYQ:
    prompt: prompts/ciovacco.md
    output: outputs/ciovacco.yaml
  UCvJZEG5x-DVYZKTz--pS39w: prompts/example.md
  UCabcdefghijklmnopqrstuv:
    output: outputs/compact.yaml
```

A prompt file must be UTF-8 and nonblank. It adds content priorities to the
existing trading or topic prompt for matching queued videos; channels without a
prompt get their usual prompt. An output layout YAML overrides the default
layout for that channel; channels without `output` use
[`outputs/default.yaml`](outputs/default.yaml). This applies to either the
legacy subscription list or topic routing. The manifest and referenced files
are loaded at startup. Restart after editing. Run `tldw-validate-config` offline
to check the manifest and referenced files. In a container, commit the manifest,
prompt files, and output layouts and rebuild the image instead of mounting
configuration. To disable all channel prompt and layout add-ons, point
`TLDW_PROMPTS_FILE` at a manifest with an empty `channels` mapping.

A layout is strict YAML with one required top-level key, `sections`, containing
at least one section:

```yaml
sections:
  - id: summary
    type: text
    title: Summary
    header: true
    required: true
    max_chars: 300
  - id: watch
    type: bullets
    title: Watch
    header: true
    plain: true
    max_items: 4
  - id: items
    type: takeaways
    min_items: 1
    max_items: 3
```

- Each section needs a unique lowercase `snake_case` `id` and a `type` of
  `text`, `bullets`, or `takeaways`. Unknown fields and duplicate keys are
  rejected.
- `text` sections require a nonblank `title` and `max_chars` from 1 to 4096.
- `bullets` sections require a nonblank `title` and use `min_items` and
  `max_items`, with `max_items` from 1 to 20. `plain: true` produces plain
  strings up to 150 characters without timestamps. The default `plain: false`
  produces typed items with `text` up to 200 characters and an optional
  nonnegative `timestamp_seconds` for YouTube deep links.
- `takeaways` sections use `min_items` and `max_items`, with `max_items` from 1
  to 9. Each item has a title, a summary, and 1 to 5 typed bullets. These
  sections cannot use `header: true`.
- `min_items` defaults to 0 and must not exceed `max_items`. Mark a section
  `required: true` to require it in the model response; for list sections this
  also raises the effective minimum to at least 1.
- `header: true` sections must be contiguous at the start of the layout and
  share the first embed. Each non-header `text` or `bullets` section uses one
  embed, and each takeaway item uses one embed. The layout must fit Discord's
  limits of 10 embeds and 6000 characters total across embed titles,
  descriptions, and footers.
- Optional sections may be omitted and are not rendered when empty, but the
  response must include content in at least one section. `instructions` text is
  passed to the model as the field description; the briefing still uses only
  the video title and transcript, with no external sources.

## Run :rocket:

```bash
uv run tldw                 # starts the server on 0.0.0.0:8000
# or:
uv run python -m tldw
```

Startup waits for the initial hub subscription batch to finish. Startup and renewal each send up to four subscription requests at a time, and a failed request is logged without stopping the other channels. On shutdown the lifespan cancels the renewal task and closes the shared HTTP client. :arrows_counterclockwise:

### Human-readable logs :mag:

Application and Uvicorn logs use one JSON object per line on stdout, with
`time` (UTC), `level`, `msg`, and `logger` fields. Log-call extras appear as
top-level fields, and tracebacks stay inside the JSON record. Use `hl -F`
to format the logs for reading:

```bash
uv run tldw | hl -F
tail -f tldw.log | hl -F
```

## Run with container :whale:

A multi-stage `Containerfile` and `compose.yml` ship with the repo. They pin
the official `python:3.15` (full Debian-based image, not the `-slim`
variant), install the locked runtime dependencies plus `ffmpeg` for
`yt-dlp` postprocessing, and run as a non-root user. The default
`channels.yaml` is baked into the image; override the channel list with
`TLDW_CHANNEL_IDS` at runtime. :package:

```bash
# Build and start the container in the background
make container-build
make container-up

# Tail human-readable logs
podman logs -f tldw | hl -F

# Stop the container
make container-down
```

The container publishes port `8000`. `TLDW_CALLBACK_URL` is still required for
the app to issue subscriptions. Put it (and any other `TLDW_*` overrides) in a
local `.env` file and compose will load it for you. :lock:

## Deployment

Persistent storage is mandatory. Mount `/data` on storage that survives a reschedule so the queue, compressed audio, and transcripts are available to the replacement pod.

Keep the replica count at exactly one. Work can overlap within a pod, but YouTube probes must share one queue and cooldown. The scheduler lock protects a local SQLite file; it does not coordinate different databases or make SQLite over a network filesystem safe. Scale CPU and memory, not replicas.

Supply `TLDW_DISCORD_WEBHOOK_URL` from a Secret in production, not a plain environment variable, so the webhook URL is not exposed in the pod spec or container logs.

The deployment artifacts:

| File | Purpose |
| --- | --- |
| `.env.example` | Complete list of `TLDW_*` variables with comments. Copy to `.env`. |
| `compose.yml` | Single service plus the `tldw-data` named volume mounted at `/data`. |
| `k8s/deployment.yaml` | Deployment with the transcript env vars and the `/data` volume mount. |
| `k8s/pvc.yaml` | PersistentVolumeClaim named `tldw-data` for the queue and transcripts. |

## Tunnel for local development :globe_with_meridians:

The Google hub needs a public URL it can reach. Localhost is not enough. Pick one:

```bash
# Quick: free URL changes on every restart
ngrok http 8000
# Stable: free with a named tunnel, persistent hostname
cloudflared tunnel --url http://localhost:8000
```

Copy the public URL, including the path, and set:

```bash
export TLDW_CALLBACK_URL="https://your-tunnel.example/pubsub/callback"
uv run tldw
```

Restart `tldw` after the tunnel URL changes. The subscription is bound to the callback URL, so a new URL orphans the previous subscription and the renewal task will quietly subscribe again with the new one. :warning:

## Verify a subscription :mag:

YouTube's hub exposes a debug page that shows whether a subscription is verified and when its lease ends:

```
https://pubsubhubbub.appspot.com/subscription-details?hub.callback=<callback-url>&hub.topic=https://www.youtube.com/xml/feeds/videos.xml?channel_id=<channel-id>
```

URL-encode the values. A verified subscription shows `State: verified` and a `Lease seconds: ~432000` line. :white_check_mark:

## How it works :electric_plug:

```
+-------------+      POST /subscribe       +----------------------+
| tldw startup| -------------------------> | pubsubhubbub.appspot |
+-------------+                            +----------------------+
                                                |
                                                | async verification
                                                v
                                       +----------------------+
                                       | GET /pubsub/callback |
                                       | echo hub.challenge   |
                                       +----------------------+
                                                |
                                                | later, on new upload
                                                v
+-------------+   POST /pubsub/callback    +----------------------+
| tldw prints | <------------------------ | hub delivers Atom XML |
| one line    |    X-Hub-Signature: sha1= | (sometimes) |
+-------------+                            +----------------------+

The renewal loop re-POSTs /subscribe every lease * 0.8 seconds (default 4 days)
so the lease never lapses.
```

Five-second version:

1. Lifespan startup resolves the channel list and POSTs a `subscribe` form to `pubsubhubbub.appspot.com/subscribe` for each id.
2. The hub GETs `/pubsub/callback?hub.mode=subscribe&hub.challenge=...`. We echo the challenge as `text/plain`. If we return anything else (404, 410), the hub refuses the subscription.
3. When a creator publishes a video the hub POSTs the Atom feed to the same URL. If `TLDW_HUB_SECRET` is set we verify the `X-Hub-Signature` HMAC; on mismatch we return 403 and log a warning. Otherwise we parse the feed with stdlib `xml.etree.ElementTree` and `print()` one `[YouTube] <channel>: <title> (<url>)` line per entry.
4. Malformed XML is logged at WARNING and answered 200 so the hub does not retry forever.
5. A background renewal task re-subscribes every `lease_seconds * 0.8` seconds (about 4 days for the default lease) so notifications keep flowing. :repeat:

## Development :wrench:

```bash
make check         # ty + pytest with branch coverage (the CI gate)
make test          # pytest only
make typecheck     # ty
make install       # uv sync --locked --all-extras --dev
```

All test work happens through `make check`. The suite covers feed parsing, the renderer, the hub client, config resolution, the verify/notify handlers, the lifespan, and the renewal loop. Tests use `httpx2.MockTransport` for the outbound POST and `fastapi.testclient.TestClient` for the inbound HTTP surface, so they run with `--disable-socket` and never touch the network. :test_tube:

Project layout:

```
src/tldw/
  __init__.py       # re-exports tldw.cli.main
  __main__.py       # python -m tldw entry
  app.py            # FastAPI factory, GET verify, POST notify, lifespan, renewal loop
  audio.py          # yt-dlp audio-only download + ffmpeg compress
  download_runner.py # single-attempt yt-dlp child process
  downloader.py     # download deadlines and process-group cleanup
  cli.py            # CLI entry point that hands the app to uvicorn
  config.py         # Settings (pydantic-settings) + resolve_channel_ids()
  feed.py           # parse_atom(body) -> list[VideoEntry]
  hub.py            # subscribe(), build_subscribe_form(), topic_url()
  renderer.py       # format_video_line(entry) -> str
  transcribe.py     # OpenAI speech-to-text client
  yaml_support.py   # safe YAML loader that rejects duplicate or unhashable mapping keys
  youtube.py        # channel-ID pattern, deep links, and timestamps

tests/
  conftest.py             # shared fixtures (captured Atom payload)
  test_app.py             # GET verify, POST notify + HMAC matrix, lifespan + renewal
  test_cli.py             # CLI + python -m tldw (well, lives in test_tldw.py)
  test_config.py          # Settings + resolve_channel_ids env/file/validation matrix
  test_feed.py            # parse_atom matrix
  test_harness.py         # guards the --allow-unix-socket pytest setting
  test_hub.py             # topic_url, build_subscribe_form, subscribe via MockTransport
  test_renderer.py        # format_video_line matrix
  test_tldw.py            # CLI + module re-exports

channels.yaml       # default channel list
```

Channel prompts, topics, and output layouts share the strict YAML loader, but
validate their own schemas and report errors with their own file and field
context. Loading a layout does not import runtime settings. The legacy channel
catalog, channel prompts, and topics share `tldw.youtube.CHANNEL_ID_RE` without
changing how they apply it: legacy resolution uses `match`, prompt keys use
`fullmatch`, and topic fields use Pydantic's string pattern validation.

## Out of scope :no_entry_sign:

What `tldw` does not do (yet):

- Persist lease state across restarts (in-memory only).
- A polling fallback for missed pushes. The Google hub can occasionally drop deliveries; if that bites you, poll the RSS feed in a separate process.
- Production hardening: no metrics, no health endpoint, no secrets manager, no deploy story.
- Docker image, systemd unit, or any other packaging. Run `uv run tldw` under your favorite supervisor.

Add these when the missing pieces start to matter, not before. :seedling:
