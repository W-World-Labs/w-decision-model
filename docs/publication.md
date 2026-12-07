# Public source boundary

This repository publishes the complete owned Mind application under
MIT, with the separately attributed Apache-2.0 Clef source. `PUBLIC_FILES.txt` is the exact public file list, including training,
data preparation, annotation, console, evaluation, notebooks and required notices.
Model weights, training records and external data rights are separate.

The initial public commit has no private parents. Maintenance branches, internal
CI configuration, research attachments and private tags are not mirrored. Later
public updates must use only the existing public history as ancestry; never merge
or push a private development branch to the public remote.

Before publishing:

1. Review every allowlisted file and its diff, preserving third-party attribution.
   Replace operator names, email addresses, private endpoints and deployment paths
   with caller-supplied configuration or explicit example values.
2. Verify the allowlist, Python/notebook syntax and existing CPU synthetic checks.
   Notebook outputs and execution counts must be empty.
3. Scan the exact public tree and its complete reachable history for secrets;
   separately review commit identities, URLs and contact information. A secret
   scanner alone does not identify every kind of private information.
4. Push only the reviewed public branch, then read back the remote commit, complete
   tree, file modes and visibility. Do not push private tags, all refs or a mirror.

Do not commit real records, labels, provider responses, queues, caches, source
inventories, run logs, metrics, models, adapters, checkpoints, environment files,
tokens or private runtime receipts. Keep them outside the repository. `.gitignore`
reduces accidental additions; the explicit file allowlist remains authoritative.

Examples use fictional inputs and operator-supplied paths. API credentials remain
in controller memory and never enter the worker snapshot, source or public history.
Public source verification does not establish real-data quality or production
readiness. No GitHub automation is enabled by this publication.
