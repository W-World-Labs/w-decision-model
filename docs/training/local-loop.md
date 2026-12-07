# Bounded local workflow source

`scripts/mind_loop.py` coordinates an explicitly invoked local workflow. The
controller's read-only state and annotation controls do not start that executor.
Starting a loop requires a separately authorized host, model, data, budgets and
runtime. No executor is installed or started by checking out this repository.

The default `--model-profile main` selects `Qwen/Qwen4-35B-A3B` and currently
stops before SSH or GPU work until full-checkpoint Qwen4 training, recovery and reload are
qualified on the upgraded native stack. Use `--model-profile test` explicitly for `Qwen/Qwen3.5-4B`.
`--base`, `--source-manifest` and `--source-description` accept caller-owned local
checkpoint/provenance paths on the authorized worker. Defaults are the profile's
`/private/models/Qwen/<model-name>` directory and
`/private/decision-runs/runtime/<model-name>-verified.json` / `<model-name>-source.json`.
The same profile and base are passed to cohort preparation and every training
phase, and recorded in the frozen plan. Use a fresh run directory when changing
models. Existing frozen runs must use their original source and environment.
See the root README for the source compatibility findings and remaining GPU checks.

The implementation separates raw-source acquisition and normalization, extraction
and annotation, frozen train/dev/calibration/test cohorts, original-model baseline,
bounded training, independent evaluation and local snapshots. Source parsers,
model extraction and reference labels have separate evidence tiers. Automatic
labels and repair results retain their failures and are not independent gold.

Versioned workflow files define budgets, quotas, retry limits, admission and
promotion gates. They are configuration specifications rather than observed
quality or performance claims. Optional acquisition adapters require independent
verification of provider, model, data and reference-engine permissions before use.

Pause and cancel requests preserve completed records, unknown-call reservations,
source/split identities and local state. Owned/local tasks use only local files
and hashed snapshots. They do not launch rclone/Drive, wait for cloud receipts,
or remove existing legacy archives. The console's former `--drive` argument fails
explicitly; remove it from local startup commands.

This update has only static source, syntax, privacy and boundary review. It does
not establish SSH/provider compatibility, model quality, GPU acceptance, a real
dataset's rights, deployment activation or complete training-loop acceptance.

Supply the authorized device UUID through `MIND_GPU_UUID` before explicitly
invoking the loop or governance evaluator. It is validated and compared with the
observed device; no operational GPU identity is embedded in the source. The loop
forwards this explicit selection to its remote scheduler and keeps the same
frozen-plan identity check.
