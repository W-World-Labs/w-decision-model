# Authorized Colab training

Prefer G4/L4 for the 4B test recipe, with an explicit T4 fallback when unavailable. Keep Qwen4
as the configured main model, with its compatibility blocker intact. This task
uses Qwen/Qwen3.5-4B and the existing Clef decision, conditional span pointer and
generation objectives. Source checks are not GPU or quality acceptance.
`--model-profile test-9b` explicitly selects the official Qwen3.5-9B candidate;
use a separate work directory, source manifests, dataset admission and checkpoints.
The default test model and generated notebook remain 4B.

## Research integrated

- [Clef](https://huggingface.co/Cloudflare/clef): retain the existing joint
  decision head. [GLiNER2.5](https://huggingface.co/fastino/gliner2.5-base-v1) and
  [NuExtract3](https://huggingface.co/numind/NuExtract3) support the evidence-span,
  missing-value and explicit-schema approach. Their weights/heads are not copied
  into this model; they remain candidates for independently measured comparisons.
- [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and
  [DataTrove](https://github.com/huggingface/datatrove): the existing FineWeb
  collector now samples equal bounded windows across up to eight deterministically
  selected shards, keeps a seeded hash reservoir, then rejects near duplicates
  globally before annotation. For this 5,000-document bank an inverted index with
  exact Jaccard on hashed five-word shingles (threshold 0.85) avoids adding a
  MinHash framework. Original text, source revision/row, domain split, domain caps
  and exclusion records are retained. The sample remains English and is not a
  representative sample of the entire web; lexical similarity is not semantic
  equivalence or complete same-event clustering. Rebuild a bank explicitly; old
  frozen inputs are not silently changed.
- [Distilabel](https://github.com/argilla-io/distilabel) and
  [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions):
  retain teacher/reviewer provenance and silver-label status. Existing soft-label
  experiments do not establish independent truth. Human gold is not fabricated.
- [GLiDE](https://huggingface.co/papers/2611.26509): multi-teacher probability
  distillation is a later measured experiment. Its bidirectional attention changes
  are not applied to a backbone that also trains a causal generation objective.
- [Unsloth's Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
  favors BF16 LoRA and warns of unusually large 4-bit quantization differences.
  The 9B candidate therefore starts with a BF16 memory/gradient probe. Its reported
  22 GB footprint describes Unsloth's implementation, not this three-objective
  trainer. NF4 remains an explicit capacity experiment, not evidence of equivalent quality.
- The existing native adapter already follows the useful parts of
  [Unsloth's LoRA guidance](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide):
  frozen base weights, attention/MLP adapters with rank/alpha 16, batch 1 with
  accumulation, and activation checkpointing. Generation projects logits for the
  response window and masks prompt/padding loss. Save optimizer, scheduler and RNG state for recovery;
  adapter weights alone are insufficient. Keep the separate decision and pointer
  objectives and grouped splits. These methods do not add an Unsloth dependency
  or establish its advertised performance in this implementation.

## Execution

Upload the reviewed source archive to `/content/w-decision-model` using the
connected runtime file API. Do not upload a Git credential helper, tokens, private
queues or unrelated data. Run the generated `mind_4b_colab.ipynb`, or:

```sh
python scripts/setup_mind.py --model-profile test --venv /content/mind-env
/content/mind-env/bin/python scripts/run_mind_colab.py \
  --work /content/w-decision-private --synthetic-diagnostic \
  --steps 60 --max-minutes 30 --load-in-4bit
```

For an existing reviewed dataset replace `--synthetic-diagnostic` with `--data`.
The runner freezes the official model revision, records all source checksums,
uses batch 1 / accumulation 4 / gradient checkpointing, checks two steps first,
then compares original and trained outputs and verifies saved-adapter reload.
Synthetic diagnostics are 384 training examples and 8 per held-out split; they
are not real-data training or independent semantic evaluation. A successful 4B
run never establishes Qwen4 compatibility. A fresh source checkout executes none
of these steps automatically.

The hardware check runs before model downloads. On T4, `--load-in-4bit` quantizes
the verified original checkpoint to NF4 at load time. The native Transformers/PEFT
adapter loads nonquantized parameters and bitsandbytes computation in FP32.
The trainer verifies this activation recipe and disables
FP16 autocast to avoid gated-delta overflow. Gradient checkpointing is required.
For a native-BF16 GPU omit the flag to use the original BF16 recipe.
The runner accepts `--model-profile` (default `test`); `main` still fails before
downloading until its full-checkpoint qualification is complete. L4 availability
does not establish Qwen4 memory fit: packed MoE experts are not covered by this
bitsandbytes path, so the Qwen4 loader rejects NF4. See the root README for the
CPU n-gram placement and full-checkpoint memory requirements. These are
distinct recorded recipes; neither source checks nor allocation establish GPU
memory fit, finite gradients, model quality or saved-adapter reload.

Keep the trainer's 80 C stop condition. If a Colab T4 reaches it, inspect
`nvidia-smi --query-gpu=power.limit,power.min_limit,power.max_limit,temperature.gpu --format=csv`.
For a device advertising a 60–70 W range, `nvidia-smi -pl 60` reduces its power
limit without changing the temperature guard. Verify the limit again after model
loading, record it with the private run, and use a fresh output name for a retry.
If that is insufficient and the device supports clock locking, a lower graphics
clock such as `nvidia-smi -lgc 600,600` can reduce heat further. Verify the applied
clock and repeat the probe; leave the temperature stop unchanged.
The two-step probe must complete before the longer run; a thermal stop is a failed
probe even when its first gradients are finite. Probe stops retain diagnostics
without saving adapter weights.

## Liveness and recovery

The current official [Colab CLI session documentation](https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md)
records removal of its keep-alive daemon on 2026-09-25. Active kernel execution
maintains activity; the CLI refreshes expiring proxy tokens. Keep the training
subprocess synchronous inside a notebook/kernel cell. Detached `nohup` jobs or
fake clicks do not establish reliable execution. The [Colab FAQ](https://research.google.com/colaboratory/faq.html)
still imposes variable availability and runtime lifetimes; Pro+ continuous
execution up to 24 hours depends on sufficient compute units, not a guarantee.

For the connected Colab execute API, preserve the session and execution UUID.
After DEADLINE_EXCEEDED or UNAVAILABLE, repeat the identical call to reattach;
do not start a second training process. Refresh the runtime proxy token before
HTTP transfers expire. Inspect actual step/loss progress rather than treating a
connected browser as proof of training.

For the official CLI, use `colab exec --timeout 0` so a quiet model download or
compilation does not hit its default 30-second no-output timeout. On macOS,
`caffeinate -i colab exec -s SESSION --timeout 0 -f launch.py` prevents idle sleep
only while that command runs. This is client reliability, not a guarantee against
server reclamation. Do not use `colab run` without `--keep` for a session intended
to remain available: that command otherwise tears the runtime down on completion.
The [mighty-colab comparison](https://github.com/danbarua/mighty-colab/blob/main/docs/job/chronology.md)
recorded three-hour CPU runs with and without heartbeat pings, explicitly without
GPU validation. Neither that evidence nor browser click scripts establishes
indefinite GPU retention. Save completed work instead of reserving an idle GPU.

Every ten steps the runner saves adapter/decision/pointer weights, optimizer,
scheduler, RNG state, Trainer step, sample-rotation counters and a SHA-256 inventory.
A time-limit stop requests a checkpoint too. Retrieve **the entire checkpoint**,
data, frozen source, model source manifests, original baseline predictions and
run identity to authorized storage outside the VM as each checkpoint completes.
This entrypoint does not itself upload to Drive/Hugging Face or guarantee storage
survival after VM reclamation. Downloading is a separate controller operation.

Restore the same work paths/environment and use a new output directory:

```sh
/content/mind-env/bin/python scripts/run_mind_colab.py \
  --work /content/w-decision-private --synthetic-diagnostic \
  --steps 60 --max-minutes 30 --load-in-4bit --output-name resumed \
  --resume-checkpoint /content/w-decision-private/train/checkpoints/checkpoint-20 \
  --baseline-run /content/w-decision-private/train
```

Keep the original total-step target: this example resumes toward 60, not another
60. Integrity, data/source identity, recipe, code, GPU and original baseline must
match. A changed recipe is a new experiment. Runtime resume and final reload need
GPU evidence before they can be reported as validated.
