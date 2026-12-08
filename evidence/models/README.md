# Model inspection history

[Download model BOMs](boms/2026-12-08-meta-access/README.md) · [Latest model-by-model report](runs/2026-12-08-meta-access/README.md) · [Interactive explorer](https://deepbom.org/evaluate/models/) · [Machine-readable history](index.json) · [Independent consumer checks](consumer-checks/) · [Reproduction guide](../../docs/MODEL_ARTIFACT_EVIDENCE.md)

**3 archived snapshots · 79 distinct model repositories.** The latest snapshot contains 79 models from 19 publishers. Snapshots can revisit the same models; their model counts must not be added together.

Each snapshot includes a readable result table, changes from its predecessor, exact source revisions, analyzer provenance, downloadable evidence and SHA-256 checksums. Existing snapshot directories are retained unchanged; updates receive a new ID. The validation commands check the recorded files and reject changes to earlier snapshots when compared with a Git baseline.

A successful check covers only the stated artifact scope. Structure inspection does not validate weight values, and none of these results establishes runtime performance, model quality or publisher endorsement.

| Snapshot | Records through (UTC) | Models | Whole file | Structure | Selected artifacts | Input limits | Access restricted | Changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Approved Meta model inspection update](runs/2026-12-08-meta-access/README.md) | 2026-12-08T04:32:17.597Z | 79 | 22 | 53 | 2 | 1 | 1 | 3 |
| [Approved-access follow-up: five additional models inspected](runs/2026-12-08-approved-models/README.md) | 2026-12-08T03:53:38.615Z | 79 | 22 | 50 | 2 | 1 | 4 | 5 |
| [Initial official-model inspection](runs/2026-12-08-initial/README.md) | 2026-12-08T03:14:35.426Z | 79 | 22 | 45 | 2 | 1 | 9 | 79 |

## Add another result

After inspecting pinned artifacts and reviewing the receipts, commit the result files locally and run:

```sh
node scripts/model-evidence-history.mjs record \
  --input corpus/major-model-evidence-2026-12-08 \
  --id YYYY-MM-DD-descriptive-name \
  --title "Descriptive inspection update" \
  --source-commit FULL_PUBLIC_COMMIT_SHA
node scripts/model-evidence-history.mjs check
```

Push the result commit and the new archive commit together. The source commit must contain the exact input files. The recorder verifies that binding, copies the evidence, creates the report and appends the history index. It refuses to overwrite an existing snapshot. Keep download credentials and original model weights outside the repository.
