# Mind annotation console

This is the complete owned loopback annotation application. Training-loop controls
request work only through the explicitly authorized separate bounded executor.
It combines a workstation Flask controller and durable queue, an authorized CPU
SSH storage/validation worker, and the bundled HTML/CSS/JavaScript interface. No
records, actual state, cache, labels, provider outputs, models or credentials are
shipped. Model-reviewed labels are silver, not independently adjudicated human gold.

## Configuration and explicit user operation

No command below was run for source review. Console dependencies are separate from
the GPU training environment. Their hash-locked metadata and original notices are listed in the
[license index](../../console/licenses/INDEX.md) and [provenance](../../console/dependency-provenance.json). Supply an authorized Python environment, SSH config,
worker host yourself; setup is not performed at checkout.

The existing strict example path families must agree across the controller,
worker and backup helpers: `/private/decision-data/` for candidate banks, cache and
snapshots; `/private/decision-runs/` for isolated code/runs and the worker Python;
`/private/models/` for caller-supplied original models. These are reserved examples,
not existing host paths. If configuring a different deployment, change the matching
allowlists consistently rather than weakening the path, parent or symlink guards.
The host example is `authorized-gpu`. Owned/local console tasks use local hashed snapshots.
Keep credentials on the controller workstation, outside this source and worker.

Configure the standard API protocol, endpoint, model and prices using the
[API integration guide](standard-api.zh-CN.md). HTTPS is the default; explicit
10.0.0.0/16 direct endpoints also support HTTP and nonempty placeholder credentials.
The default `https://gateway.example.invalid/v1` is an unusable example endpoint.

Example entrypoint, for a separately authorized user operation:

```sh
MIND_API_ENDPOINT=https://gateway.example.invalid/v1 python scripts/mind_console.py \
  --state /private/controller-state \
  --ssh-config /private/operator/ssh_config \
  --host authorized-gpu \
  --remote-python /private/decision-runs/runtime/.venv/bin/python \
  --port 18765
```

The service binds only `127.0.0.1`, trusts localhost hosts, disables debug/reloader,
and enforces a same-origin POST/control token. `--read-key` prompts without echo;
the UI can also set and clear the key. The key remains in process memory, is never
sent to the SSH worker or saved in queue metadata, and can be changed only after
active work has paused and finished its current request. Do not expose this server
through a public bind, proxy or tunnel without a separate security review.

`--observed-run /private/observed-run` optionally reads existing aggregate status,
training and summary files for display. The option neither starts training nor
ships any observed run. Its file contents and real-data/runtime accuracy are outside
this source candidate's acceptance.

## Complete task and queue flow

- Supply a frozen candidate bank produced by the owned preparation/cohort tools.
  Preserve manifest/checksum identity, prior-group exclusion, time/group splits and
  the existing review queue format. Source, labels and generated artifacts stay private.
- Choose the fixed Mind policy or a versioned custom JSON task. Task id, version,
  kind, instructions, schema and source content participate in identity/cache keys.
  Requests are stateless; another record's conversation is never inherited.
- Set split quotas, budget, worker count, token/context and call limits, cache TTL/
  capacity and backup frequency. Fixed Mind exports retain the existing minimum
  quota and tokenizer/evidence admission assertions; small fictional checks are a
  separate JSON mode, never evidence of training-data quality.
- Freeze and back up source/input material before paid calls. The worker validates
  source/code/tokenizer identity, checksum and document-group/split isolation. It
  retains rejected records, reasons and every denominator, not just accepted labels.
- Inspect the live queue, progress, counts, metrics, provider-cache tokens, accepted
  quotas, spent amount and worst-case reservations. Model output is distinct from
  gold and a custom JSON result is explicitly non-trainable.
- Pause, resume or cancel with the existing controls. A restart moves unfinished
  work to paused. Unknown paid-call outcomes keep their cost reservations and require
  an explicit retry decision; a cache hit does not authorize silent rebilling.
- Immutable input, checkpoint and final snapshots stay on the authorized local
  worker. They retain checksums, exact quotas, source boundaries and failure
  evidence. Local completion does not claim a verified cloud receipt.
- Inspect completed history and JSON/Mind exports separately. Read-only status and
  annotation controls do not start training, change a frozen test set or turn silver
  review into human adjudication. Separate loop controls require an explicitly
  started, authorized executor.

Cache controls expose stats, expiry/capacity pruning and explicit clear by namespace.
Active work must pause before cache administration. UI source keeps complete forms,
presets, native validation, history, live refresh and cancellation/retry controls.

## Implemented routes

`GET /` and `GET /api/state` expose the controller UI/state. POST routes are
`/api/credential`, `/api/credential/clear`, `/api/jobs`,
`/api/jobs/<id>/<action>` and `/api/cache/<action>`. State-changing requests require
the control token; browser requests use the existing same-origin JSON path. Do not
log request bodies, source text, provider response bodies or credentials.

The following routes were already implemented in the migrated upstream source:

| Method and route | Request and result | Owner and boundary |
| --- | --- | --- |
| `POST /api/jobs/<id>/quality` | JSON `{}` returns the CPU worker's quality report; unknown job is 404. The job must be complete, paused, failed or cancelled. | The local controller owns the selected job; this does not run model inference. |
| `POST /api/training-loop/<action>` | `action` is `pause`, `resume` or `cancel`; JSON `{}` returns `{"requested": "<action>"}`. | Writes a request for the current separately authorized loop executor; it does not start one. |

Both use the same existing Origin and control-token checks as every POST route.
Form submissions redirect to `/`; JSON requests receive JSON. Existing method/path
names remain unchanged. Current job state describes `storage_policy=local_only`
and `local_checkpoints`, not a verified cloud-backup receipt. These loopback
operator routes do not grant remote, tenant or production deployment access.

## Limits and review status

OpenAI and Anthropic annotation and critique have been exercised with fictional
records, both streaming and non-streaming. Queue validation used the real CPU
worker logic with temporary local fixture storage; it does not validate SSH
deployment, a real candidate bank, human quality or production operation.
The custom-schema guard checks both `$ref` and `$dynamicRef` as local
fragments and uses an explicit offline jschon catalog. Arbitrary custom schemas
still require their own validation. The catalog boundary is independent of Python
assertions and is not removed by `-O`. The separate task/type/path/budget contract
assertions require normal Python execution; this application does not support
optimized `-O` execution. No actual user data or hostile-schema reproduction
was used. GitHub publication remains paused; old training-baseline
CI does not validate this console.

## Latest source and storage policy

The source includes indexed graph/paper schemas, strict JSON decoding, one bounded
repair before independent critique, adaptive backpressure, cache revalidation and
local checkpoints. Cached and fresh custom JSON validation both use the explicit
offline jschon catalog. Knowledge-graph and raw-cleaning adapters are described in
[knowledge-graph.md](knowledge-graph.md) and [training-loop.md](../training/local-loop.md).

`--drive` is rejected with an explicit CLI error. Remove this former argument;
owned/local tasks never start a Drive/rclone upload or wait for cloud receipts.
The legacy standalone backup tools remain source for separately authorized uses;
the console does not invoke them. The existing HTTP routes and Origin/CSRF controls
are retained; graph quality, response mode and loop controls are additive.
Optional collection/benchmark requirements are separate source declarations; their
installation, external model/data terms and runtime acceptance remain unverified.

Standard OpenAI Chat Completions and Anthropic Messages configuration, streaming,
explicit prices and the direct LAN placeholder rule are described in the
[API integration guide](standard-api.zh-CN.md). Provider credentials have no
vendor-specific prefix requirement; short placeholders are restricted to the
explicit 10.0.0.0/16 direct endpoint.
