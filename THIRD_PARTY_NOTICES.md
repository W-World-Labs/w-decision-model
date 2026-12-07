# Sources, licenses and distribution boundary

This archive contains owned MIT application source, the attributed Apache-2.0 Clef
source, and original license texts. Installed packages, model files, benchmark
items, corpora and run outputs are excluded.
All software/model/data terms remain separate.

| Dependency or reference | Exact public source used by the implementation | Terms and boundary |
| --- | --- | --- |
| Original Clef schema head | https://huggingface.co/Cloudflare/clef/tree/1292a46133f65be78d4951dd4b99e1cd333c83d4 | Apache-2.0. The unmodified `joint_schema_model.py` is bundled as `scripts/clef_schema.py`; original license, exact source revision and hashes are retained under third-party/clef/. No Clef weights are included. |
| Owned training adapter | scripts/mind_decision.py | MIT. Native Transformers/PEFT adapter; no Unsloth/Zoo imports, copied wrapper implementation or checkpoint compatibility path. Old artifacts require retraining. |
| Console Flask 3.1.3 / jschon 0.11.1 / rfc3986 2.0.0 | requirements/console.txt and console/dependency-provenance.json | BSD-3-Clause / MIT / Apache-2.0. Exact pins and official artifact hashes. Original runtime dependency notices are retained under console/licenses/. The jschon catalog loads bundled metaschemas before caller input and then explicitly denies all further retrieval. |
| Console runtime closure | console/licenses/INDEX.md | 12 conditional Python packages, 13 original notice files. Werkzeug debug icons retain their separate CC-BY attribution notice. No dependency code is bundled. The removed jsonschema/referencing/rpds path and its native MPL dependencies are no longer installed. |
| PyTorch / torchvision | requirements/training.txt | BSD-style upstream terms. Optional GPU drivers, CUDA libraries and compiled dependencies retain their own terms; no binary stack is redistributed by this source archive. |
| Transformers / Tokenizers / Datasets / Hugging Face Hub / PEFT / Accelerate / Safetensors | requirements/training.txt | Apache-2.0 library code. Actual resolved transitive environments are recorded per private run; direct pins are not a universal GPU binary license audit. |
| bitsandbytes | requirements/training.txt | MIT. NF4 loading; T4 computation uses FP32. No library binaries are bundled. |
| pdfminer.six / markdownify / pypdf / trafilatura | requirements/cleaning.txt and requirements/benchmarks.txt | MIT / MIT / BSD-3-Clause / Apache-2.0 respectively. Replace the removed AGPL PyMuPDF family and GPL html2text implementation paths. No third-party parser source is bundled. |
| NumPy / PyArrow / Pillow | Existing data/diagnostic imports; CI locks Pillow wheel hashes | BSD-3-Clause / Apache-2.0 / MIT-CMU with separately licensed bundled components. No wheels or codecs are redistributed. |
| tqdm progress reporting | https://github.com/tqdm/tqdm/blob/v4.70.1/LICENCE | MIT and MPL-2.0 contributions. Installed transitively by the Hugging Face stack; not vendored or relicensed by this project. Its file-level source/notice obligations remain separate from owned MIT application files. |
| TLS certificate data | certifi, when pulled in by benchmark/training HTTP dependencies | The CA certificate bundle is Mozilla MPL-2.0 data; this does not relicense owned source or restore a removed copyleft implementation. Its notice remains applicable in the installed environment. |
| StartLux teacher adapter | https://github.com/StartLuxLabs/StartLux-Decision/tree/83fe6c7d61a687a6e17f118b4f7d8f429f5d3a01 | Optional historical setup/distillation adapter only. No engine or teacher weights are bundled. The script records teacher model revision 32e7d35d74db615c4a059181efbf21c5421f3561 and CC-BY-NC-4.0; obtain and follow the actual model terms independently. |
| Decision Index adapter | Caller-supplied --kit in prepare_pilot.py | Kit, benchmark items and scoring implementation are not distributed. The owned adapter is not the official complete suite or a Decision Index score. Supply an appropriately licensed kit and inputs. |
| Qwen original checkpoints | Caller-supplied original model path and per-file source/checksum manifest | No weights, adapters, model card snapshot or tokenizer are included. Verify the exact supplied model's terms and provenance; code licensing does not license a model. |
| External corpora | Explicit legacy preparation/download entrypoints list public source IDs, revisions and URLs | BANKING77, CLINC150, HellaSwag, ANLI, WinoGrande, typed-decisions, FineWeb, CCI, synthetic PII, SOTAB, Re-DocRED and other source records are not bundled. Their individual data rights, attribution, noncommercial limits and upstream-source rights must be reviewed before use or redistribution; this application grants none. |
| MyWorld records and teacher annotations | Caller-owned input manifests to the owned adapters | No raw records, database, accepted labels, silver outputs, business snapshots or private storage references are included. Code availability is not permission to publish or train on those inputs. |
| Mind synthetic diagnostic | scripts/mind_data.py | Generated fictional text and exact spans are declared CC0-1.0 by that generator only. This does not cover real news, source records or third-party examples. |
| Conditional pointer implementation | scripts/mind_pointer.py | Owned small PyTorch implementation informed by a user-provided design. The original design archive and any third-party code/weights from it are not redistributed. |
| SSH and rclone relay | Existing caller-controlled operator tools | External tools and storage services retain their own terms. The source contains no operator credentials or installed tools. |

The owned application is MIT. Third-party source, dependencies and outputs keep
their own terms. Do not remove upstream attribution when redistributing an
installed stack, combine noncommercial model/data terms into a commercial grant,
or describe source-only verification as GPU training or production acceptance.
