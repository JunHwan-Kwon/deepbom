# Producer-bound export references

`current-reference.json` selects the current regression set and records the actual
analyzer metadata, source state, rulepack, WASM SHA-256 and every document digest.
Its `producer.json` and documents are stored together in a content-addressed
`mobilenet-v2-quant-<sha256>/` directory. The checker compares every complete
canonical document and validates the companion-reference hash closure.

Regenerate explicitly after building the engine and its metadata:

```sh
node scripts/write-build-metadata.mjs
node scripts/generate-cyclonedx-17-example.mjs
node scripts/check-export-contract-documents.mjs
```

Regeneration atomically rotates the current index and retains only the current
regression set, the original historical fixture, and any set pinned by
`config/model-page-inspections.v1.json`. `scripts/reference-example-retention.mjs`
validates the retired bytes before removing them from the working tree. The
public source allowlist is updated at the same time.

`archived-sets.json` records file SHA-256 values and recovery locations. Entries
with `kind: git` can be recovered from their recorded commit and path using
`git archive <commit> <path>`. This does not rewrite Git history: existing clones
retain their history size; new shallow clones avoid fetching those historical
payloads. For uncommitted generated sets, a verified gzip recovery bundle is
written to `.local-validation/reference-archives/`. Such bundles are local and
are explicitly marked unpublished; they are not advertised as release assets.
Release maintainers can upload selected bundles separately when archival
availability is needed. Generation does not upload anything.

A dirty-source set is marked `development_reference_not_released`. A passing
development regression is not a clean-release qualification or publication.
Formal release generation still requires the release pipeline's clean-source gate.

`mobilenet-v2-quant/` is the historical example. Its eight JSON files are preserved
byte-for-byte by `historical-reference.json`; their recorded producer is never
injected into the current engine's output. Use the current index for current
regression results, and the historical set only with its recorded context.

A commit that stores generated references changes Git context. The checker may
reuse a golden set across commit/dirty-state changes only when WASM, complete
source-content identity, rulepack, versions and all other producer metadata are
identical. Actual-run assertions use the current producer; the complete golden
comparison uses the recorded metadata as an explicit test input. The archived
files are never relabeled, and a changed engine or rulepack requires rotation.
