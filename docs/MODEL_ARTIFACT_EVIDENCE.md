# Official model artifact evidence

The [public evidence explorer](https://deepbom.org/evaluate/models/) records a finite selection of 79 official repositories as observed on 2026-12-08. It distinguishes complete-file payload checks, bounded structure inspection, selected CLI artifacts, input limits and restricted access. It does not establish model quality or runtime performance.

The published receipts retain their original producer versions and source hashes. The public inspection scripts used for the initial corpus are retained at `channels-v2.6.4`; subsequent harness changes do not rewrite those receipts.

## Reproduce the public selection

Install the repository's Node dependencies, Python 3 and NumPy. The exact commits and files are in `corpus/major-model-evidence-2026-12-08.manifest.json`. Allow approximately 20 GiB for selected complete files and supplemental graph artifacts, plus working space. The structure pass uses bounded ranges for much larger repositories.

```sh
node scripts/run-major-model-evidence.mjs --full --max-full-gib 16
python3 scripts/verify-major-model-numerics.py
node scripts/run-major-model-graph-evidence.mjs
node scripts/build-major-model-evidence.mjs
node scripts/check-major-model-evidence.mjs
```

The supplemental graph runner records intentional input-limit failures and exits nonzero when one occurs. Inspect `graph-evidence.json` before proceeding; a failed artifact must never be relabeled as a successful full-model inspection. The publication check accepts explicitly classified input limits and rejects unexpected failures.

## Inspect approved gated repositories

Use an account already authorized by each publisher. Configure `HF_TOKEN` in the environment or sign in with `hf auth login`; credentials are read only when `--include-approved-gated` is supplied. Tokens are not written to receipts or URLs, and authentication is stripped when a download redirects to another origin.

For artifact inspection, use a fine-grained token with read access to the required gated repositories. A successful login does not grant publisher approval: visit each model page with the same account to request access. HTTP 401/403 responses are retained as `access_restricted`, including metadata downloads, and are not retried as transient failures. Restricted or failed receipts are rechecked on the next invocation, so a later approval can be detected.

```sh
node scripts/run-major-model-evidence.mjs \
  --only-gated --include-approved-gated \
  --work-dir .local-validation/major-model-evidence-20261208/approved-gated \
  --max-full-gib 0
```

This writes a separate structure-only result. It does not alter the original public corpus, accept a publisher's terms, or grant access. Rejected credentials and missing repository approval remain access restrictions. Review new source identities and actual inspection results before publishing an updated corpus.

After reviewing all follow-up receipts, merge them into the same pinned selection:

```sh
node scripts/build-major-model-evidence.mjs \
  --approved-gated .local-validation/major-model-evidence-20261208/approved-gated/evidence.json
node scripts/check-major-model-evidence.mjs
```

The merged download retains the initial producer identity, each additional run's producer and method, and the previous restricted receipts. Each model receipt references its actual producer digest. An approved structure inspection does not become a whole-file hash or payload-value check. The current publication includes five newly accessible repositories (29 tensor files, 11,993 tensors); four Meta repositories remain access-restricted at inspection time.

## Download and import

The explorer provides summary JSON, compressed full receipts and manifests, SHA-256 checksums, and a ZIP containing 21 separate CycloneDX 1.7 / SPDX 2.3 / SPDX 3.0.1 artifact BOMs. Unzip and import the JSON for the standard version supported by the consumer. These artifact BOMs do not by themselves describe a complete product. No model weights are redistributed.
