# Official model artifact evidence

[Model BOM downloads](../evidence/models/boms/2026-12-08-meta-access/README.md) · [Accumulated inspection history](../evidence/models/README.md)

The [public evidence explorer](https://deepbom.org/evaluate/models/) records a finite selection of 79 official repositories as observed on 2026-12-08. It distinguishes complete-file payload checks, bounded structure inspection, selected CLI artifacts, input limits and restricted access. It does not establish model quality or runtime performance.

The published receipts retain their original producer versions and source hashes. The public inspection scripts used for the initial corpus are retained at `channels-v2.6.4`; subsequent harness changes do not rewrite those receipts.

## Full payload inspection

The new [full payload workflow](FULL_PAYLOAD_INSPECTION.md) removes the survey size cutoff, preserves architecture-independent structure and unfiltered quantization declarations, and records resumable complete-file scans. Original receipts below remain historical.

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

The merged download retains the initial producer identity, each additional run's producer and method, and the previous restricted receipts. Each model receipt references its actual producer digest. An approved structure inspection does not become a whole-file hash or payload-value check. The latest recheck includes eight accessible gated repositories (135 tensor files, 14,389 tensors). Llama 4 Scout, Llama 4 Maverick and Llama Prompt Guard 2 became accessible in the third snapshot, adding 106 tensor files and 2,396 serialized tensors. Llama-3.2-1B-Instruct still returned HTTP 403. Earlier snapshots preserve the original restriction results.

## Download and import

[Use the evidence in your own BOM](MODEL_BOM_REUSE.md) for pinned links, hash verification, standard reference examples and the current product-merge boundary.

The explorer provides summary JSON, compressed full receipts and manifests, SHA-256 checksums, and a ZIP containing 21 separate CycloneDX 1.7 / SPDX 2.3 / SPDX 3.0.1 artifact BOMs. Unzip and import the JSON for the standard version supported by the consumer. These artifact BOMs do not by themselves describe a complete product. No model weights are redistributed.

## Archive a published result and provide model BOMs

The GitHub history retains each published snapshot in its own directory. It includes a readable table for every model, status changes, the complete receipts and pinned input files. The initial release and approved-access follow-up are separately preserved. Revisited models are not added together as new model counts.

First commit the reviewed result files locally. Then record that exact commit and generate the model downloads:

```sh
node scripts/model-evidence-history.mjs record \
  --input corpus/major-model-evidence-2026-12-08 \
  --id YYYY-MM-DD-descriptive-name \
  --title "Descriptive inspection update" \
  --source-commit FULL_PUBLIC_COMMIT_SHA
node scripts/model-evidence-boms.mjs build
node scripts/model-evidence-history.mjs check --verify-source-commits true
node scripts/model-evidence-boms.mjs check
```

Commit the new directories, updated index and generated overview, then push both commits together so CI sees a complete archive. The recorder refuses to overwrite a snapshot. The GitHub workflow compares previous archives with the base commit, verifies source-commit bindings, checks the latest snapshot against the current corpus, and validates every model BOM and downloadable ZIP. This verifies the published evidence without downloading models or requiring Hugging Face credentials.

Every named model has a CycloneDX 1.7, SPDX 2.3 and SPDX 3.0.1 **file-inventory BOM**. Model pages and `catalog.json` expose raw download URLs and SHA-256 checksums; the ZIP includes all model documents and their individual evidence. For a fixed Git commit URL, use GitHub's Copy permalink and replace `main` in raw URLs with that commit. The snapshot paths are retained unchanged by the history check.

The inventory includes declared repository files and the precise checks performed on each file. Only verified complete-file digests enter native standard checksum fields. Upstream digests and header-only hashes remain labeled evidence. Model-level hashes, supplier authenticity, license conclusions, training provenance and runtime dependencies are not invented. Files not inspected retain `not_inspected`; restricted or input-limit models have explicitly labeled declaration-only inventories. SPDX 3.0.1 uses Core, Software and SimpleLicensing rather than claiming an AI profile with missing mandatory publisher declarations.

The [independent consumer receipt](../evidence/models/consumer-checks/2026-12-08-meta-access.json) records official CycloneDX CLI 0.33.1 validation and JSON conversion for all 79 model BOMs. Model identity, components, verified hashes, properties and relationships survived the roundtrip. SPDX documents are checked against their pinned official schemas and local semantic constraints; compatibility with every downstream consumer is not claimed.

The [Model evidence and BOMs workflow](https://github.com/JunHwan-Kwon/deepbom/actions/workflows/model-evidence.yml) runs these checks on relevant pushes and pull requests. It can also be started manually; its [definition](../.github/workflows/model-evidence.yml) is versioned with the evidence.
