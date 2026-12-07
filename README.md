# W Decision Model — Mind

Mind is an experimental decision and structured extraction training application.
This distribution preserves the implemented Python pipelines: shared LoRA training
with decision, generation and conditional start/end/null pointer heads; grouped
data preparation and quarantine; model-reviewed annotations; calibration and
scoring; saved-model verification; deterministic governance and Tetris diagnostics.

Maintained scripts, source checks, notebooks and extraction protocols are indexed
in [the repository guide](docs/README.md). Historical notebooks live under
`notebooks/legacy/`. Private research inputs are excluded. It contains no weights, adapters, corpora,
news records, teacher outputs, benchmark item snapshots, production inventories,
credentials or private Git history. Historical experiment results are not shipped
and are not acceptance claims.

See [standard API annotation](docs/annotation/standard-api.zh-CN.md) for OpenAI /
Anthropic endpoints, model selection, streaming and explicit local pricing.

## Implementation

- scripts/train_mind.py, mind_pointer.py and mind_data.py implement the joint
  decision/pointer/generation feasibility pipeline and exact synthetic spans.
- mind_myworld.py, prepare_myworld.py, clean_myworld.py, audit_myworld.py,
  prepare_mind_myworld.py and review_myworld.py retain the owned extraction,
  source-manifest, review and grouped-split adapters. Supply your own authorized
  records; model-reviewed silver is not independently adjudicated gold.
- prepare_mind_cohort.py freezes cohort ranks, excludes previously used groups,
  preserves source/registry hashes and enforces exact split and target coverage.
- mind_api.py, mind_api_remote.py and mind_console.py provide the complete bounded
  annotation queue, CPU SSH storage/validation worker and loopback browser console.
  They retain stateless requests, schema/content-aware caching, budget and call
  reservations, explicit uncertain-result retry, pause/resume/cancel, immutable
  input/progress/final backups and separately identified JSON/Mind exports. See
  [the console guide](docs/annotation/console.md) and [中文指南](docs/annotation/console.zh-CN.md).
- The governance trainer, prompt selection, diagnostic generator, calibrator and
  scorer retain separate train/dev/calibration/test roles and failure denominators.
- The Tetris preparation, state transitions, rendering, training and verification
  tools retain their existing assertions. They include no external game artwork.
- Backup tools retain immutable snapshots, restricted output paths, hash/size
  verification and workstation-side relay. Paths and hosts are user-supplied
  placeholders, not an inventory of running infrastructure.
- The remaining pilot, teacher and benchmark adapters are historical experiments.
  They are not a complete public benchmark implementation or a production model.

The pointer is a small FP32 conditional head over the causal backbone. A
four-layer span encoder, upper bidirectional attention, cache branching,
cross-question coupling and one-prefill extraction are not implemented here.

## License and external dependencies

The owned application source is MIT; see LICENSE. The vendored original Clef
schema head (`scripts/clef_schema.py`) remains Apache-2.0 with its unmodified
license and provenance in `third-party/clef/`. The training adapter uses native
Transformers/PEFT; the former Unsloth/Zoo implementation path is removed.

THIRD_PARTY_NOTICES.md records software, model and data boundaries. Console
validation uses MIT jschon and Apache-2.0 rfc3986 with an explicit offline catalog;
PDF/HTML adapters use permissive pdfminer.six and markdownify. Original dependency
notices remain under `console/`. These terms are not relabeled MIT. Model weights,
corpora, teacher outputs, certificate data and GPU runtime components have their
own terms. The installed Hugging Face stack also includes tqdm (MIT/MPL-2.0);
this source distribution is not a claim that every runtime dependency is permissive. The CC0 notice in mind_data.py covers only its fictional generator.

Use a fresh training environment. Old Unsloth adapters cannot be resumed by the
new backend: retrain, then verify finite gradients, complete checkpoint recovery
and saved-model reload. Existing historical metrics do not validate this backend.

Separately authorized integration checks exercised Qwen3.5-4B on a T4 with
NF4 weights and FP32 computation: finite gradients, time-limit checkpoint
recovery, and identical saved-model decision/pointer predictions and generated
text. Standard OpenAI and Anthropic annotation calls passed with fictional
inputs in streaming and nonstreaming modes, using the actual queue and worker
through a local transport fixture. That check does not qualify SSH deployment.
These bounded checks establish integration behavior, not real-data model quality.

## Explicit local use

### Model selection and compatibility (2026-12-08)

The maintained Mind entrypoints share `scripts/mind_models.py`:

| Profile | Official base | Default local checkpoint | Current training status |
| --- | --- | --- | --- |
| `main` (default) | `Qwen/Qwen4-35B-A3B` | `/private/models/Qwen/Qwen4-35B-A3B` | Dependency upgrade implemented; full-checkpoint GPU qualification pending |
| `test` | `Qwen/Qwen3.5-4B` | `/private/models/Qwen/Qwen3.5-4B` | T4 NF4/FP32 synthetic integration verified; real-data quality unqualified |
| `test-9b` | `Qwen/Qwen3.5-9B` | `/private/models/Qwen/Qwen3.5-9B` | L4 BF16 synthetic integration verified; real-data quality unqualified |

`--base` overrides the local directory, not the selected model. The trainer checks
the checkpoint architecture and dimensions before importing the GPU stack, and
retains the existing per-file SHA-256 verification. Preparation and loop execution
use the same selection; frozen plans, run identities and model cards record it.
There is no automatic fallback from main to test and no cross-model adapter reuse.

Run this read-only check without installing any training packages:

    python3 scripts/mind_models.py --model-profile main
    python3 scripts/mind_models.py --model-profile test
    python3 scripts/mind_models.py --model-profile test-9b

The main check exits 2 until full-checkpoint training, recovery and reload are
qualified. Setup and training stop before installation, allocation or run creation.
The candidate stack pins Transformers 5.27.0, PEFT 0.22.0, Accelerate 1.16.0,
bitsandbytes 0.50.2 and Datasets 5.2.0 with PyTorch 2.8.0. Datasets is upgraded
alongside Transformers to support the new Hugging Face Hub dependency range.
Native PyTorch operators are selected explicitly: offline loading must not attempt
to download unpinned Hub kernels. Qwen4 uses eager expert execution because the
automatic MoE selector needs CUDA device properties absent from PyTorch 2.8.

- [Transformers 5.27](https://github.com/huggingface/transformers/releases/tag/v5.27.0)
  includes native `qwen4_moe` and Qwen4 offload fixes. The adapter uses the official
  [fast compatibility tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/README-tokenizer.md)
  under `tokenizer-compat/` for exact character offsets. Annotation admission,
  dataset identity and training use that same tokenizer. It is not token-identical
  to the reference Python tokenizer for all control-token inputs. No model-repository
  Python code is executed. Rebuild tokenizer-dependent datasets and baselines.
- Native image/video preprocessing configurations are assembled with the compatible
  Transformers processor. Generation uses the official compatibility chat template;
  `enable_thinking=False` selects reasoning off. Clef retains its own decision
  encoding. Video equivalence to the reference processor is not qualified.
- The original [checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  stores about 113.6 GB of BF16 weights, including the large n-gram table and MTP.
  Active parameter count is not resident memory. The Qwen4 candidate places the
  frozen n-gram lookup on CPU and the backbone on a single GPU; it does not stage
  the whole table to GPU on each forward. The native BF16 structure has about
  41 GB of n-gram weights and
  71 GB of remaining parameters, including 64.4 GB of packed experts. An 80 GB
  class accelerator is the starting point, with additional host memory for loading
  and conversion; actual training headroom still needs full-checkpoint measurement.
- Current bitsandbytes replaces linear modules, not Qwen4's packed expert tensors.
  The Qwen4 loader therefore rejects `--load-in-4bit`. Attention and shared-MLP
  linear modules receive LoRA; routed experts and routers remain frozen. A 24 GB
  L4 is not a qualified full-model training target for this recipe.
- The upgraded stack passed a two-step Qwen3.5-4B T4 NF4/FP32 regression,
  including original/trained dev/test evaluation, complete-checkpoint recovery from
  step 1 to 2, and exact saved-adapter predictions and generated text on eight test
  records after both initial training and recovery. These are synthetic integration checks.
- The explicit Qwen3.5-9B candidate passed the same two-step L4 BF16 LoRA
  training, full-checkpoint recovery from step 1 to 2, dev/test evaluation and
  exact saved-adapter decision/pointer predictions and generated text on eight
  test records after both runs. This used short synthetic records, batch 1,
  accumulation 4 and gradient checkpointing; longer contexts and real-data
  quality remain unqualified. It does not replace either configured model.
- A reduced random Qwen4 architecture passed CPU integration, T4 FP32 and L4 BF16
  mixed-device checks: the n-gram table remained on CPU, all three objectives had
  finite nonzero gradients, training resumed from step 1 to 2, and saved-adapter
  decision/pointer tensors and generated tokens reloaded identically. A synthetic
  image forward was finite. This checks integration paths, not the official 35B
  weights, full-size GPU memory fit or model quality. The main gate
  remains closed pending full-checkpoint acceptance.

The local notebook is now `notebooks/mind_4b_local.ipynb`, generated with
`python3 scripts/build_notebook.py --mind`; it explicitly selects the test model.
Other notebooks and `train.py`/`train_pilot.py` retain their historical experiment
recipes and are not the maintained main-model entrypoint.

No setup, download or training command runs when this source is checked out.
Mind's maintained setup entrypoint installs into an explicit isolated environment:

    python3 scripts/setup_mind.py --model-profile test --venv /private/decision-env
    /private/decision-env/bin/python scripts/mind_data.py --output /private/decision-data/synthetic

Provide an existing licensed original checkpoint and its per-file source manifest.
The Mind trainer verifies size/SHA-256 and uses local_files_only=True:

    /private/decision-env/bin/python scripts/train_mind.py --model-profile test --base /private/models/Qwen/Qwen3.5-4B --source-manifest /private/models/source-manifest.json --data /private/decision-data/synthetic --output /private/decision-runs/new-run --steps 120 --batch 4 --accumulation 2 --max-minutes 20

Run only on hardware you control and have authorized. The bounded pilot limits,
precision choices, split isolation, source-only pointer input, null handling,
baseline comparison and reload checks are preserved. Synthetic diagnostics do not
establish performance on real news or business data.

For explicitly authorized cloud work, `notebooks/mind_4b_colab.ipynb` invokes
`run_mind_colab.py` and the same maintained Mind trainer. Prefer G4/L4; the
explicit T4 pilot uses `--load-in-4bit` with upstream FP32 activation protection.
Generate it with `python3 scripts/build_notebook.py --mind-colab`.
It freezes the official 4B model revision and checksums, verifies two optimizer
steps, then runs a bounded pilot. Default synthetic data only validate engineering.
Pure FP16 activations can overflow in Qwen3.5's gated-delta layers. The T4 path
requires gradient checkpointing and verifies FP32 computation. Other hardware,
recipes and datasets still require their own memory and stability checks.
See [Colab execution, recovery and research integration](docs/training/colab.md).
Source checks never allocate compute or download models/data. Legacy setup_colab.py and the
historical notebooks remain historical recipes, not the maintained Mind runner.

Some explicitly invoked legacy dataset/teacher entrypoints fetch public packages,
models or datasets. Inspect their pinned sources and applicable terms before
running them. No such command is executed by source CI. Optional Decision Index
adapters require an independently supplied, appropriately licensed kit; the kit,
its benchmark items and results are not included.

Backup placeholders use /private/decision-runs/ and /private/decision-data/.
Configure your own isolated paths, SSH configuration, host and storage remote.
Keep provider credentials and source records outside this repository.

## Verification scope

Source checks cover file boundaries, Python/notebook syntax and the existing
synthetic CPU checks. Standard API transport and annotation queue validation uses
fictional inputs against an explicitly authorized provider, with the real CPU
worker logic in a temporary local storage fixture. SSH deployment, real-data
admission, independent human quality and production deployment need their own
runtime evidence. Private run receipts and generated labels stay outside Git.

Custom schemas use a offline jschon catalog and local-only reference keywords.
That I/O boundary is independent of assertions. Keep assertions enabled for the
remaining task, path, identity and budget checks; `-O` is unsupported.

## Local source verification and release

`PUBLIC_FILES.txt` defines the complete public application. The public repository
starts from a reviewed source snapshot with no private parent commits. Internal
workflows, research attachments, operational records and runtime configuration
are excluded; notebooks have no saved outputs. See [publication boundaries](docs/publication.md).

Run `python3 scripts/check-source.py` and `python3 -m compileall -q scripts` for
the allowlist, file types/sizes, Unicode collisions and Python/notebook syntax.
With Python 3.12 on Linux, create an isolated environment and install only the
hash-pinned `requirements/ci.txt` dependency, then run
`scripts/check_governance_benchmark.py`, `scripts/check_myworld.py` and
`scripts/check_tetris.py`. These are synthetic CPU checks; they do not install
the GPU stack, fetch records or invoke a provider.

`scripts/package-release.py` packages exactly the committed allowlisted files,
checks every byte and executable mode, and writes `SOURCE.json`, `SHA256SUMS`
and `release-manifest.json`. Supply `SOURCE_SHA` equal to the checkout commit,
`SOURCE_REPOSITORY=W-World-Labs/w-decision-model` and `SOURCE_REF=refs/heads/main`.
There is no automatically enabled GitHub workflow. Model quality, data permissions
and production deployment require separate evidence.

## Updated local extraction workflow

The current source also contains indexed knowledge-graph/paper extraction, strict
JSON object parsing, source-only evidence validation and bounded repair/critique;
raw-corpus collection/cleaning adapters; and a separately invoked local-loop
executor. These preserve frozen source/split identities and keep automatic labels
separate from independent gold. See the console guides for source-level boundaries.
No private execution results, current corpus inventories or operational host paths
are included. Framework dimensions and configured gates are specifications, not
measured model capabilities.

Owned/local console work now uses local snapshots only. Legacy `--drive` console
arguments fail explicitly and must be removed; no Drive upload or cloud receipt is
performed by that workflow. Existing standalone backup tools remain available only
for separately authorized operations. This source update preserves the locked
console dependency hashes/licenses and does not authorize model/data acquisition,
provider calls or training. Optional benchmark/cleaning requirements must be
installed explicitly; source CI does not execute those workflows. Fictional
PDF/HTML parser smoke checks do not qualify a complete external benchmark.
