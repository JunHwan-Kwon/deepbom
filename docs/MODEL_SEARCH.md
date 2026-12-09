# DEEPBOM Model Search

[Search](https://deepbom.org/search/) compares a private local tensor inventory or a public model against a pinned catalog. [Usage and method](https://deepbom.org/guides/model-search/).

The first catalog, `2026-12-09-v1`, includes 49 models from 15 established publisher namespaces: 547,395 named tensors and 397,613 payload digests. This is a finite curated sample, not a global model census. The web feature has its own versioned method and snapshot; the inspection engine remains 2.6.8.

## Evidence and scores

- **Template structure:** multiset Dice similarity of normalized name templates and exact shapes. Block indices become `#`; explicit aliases live in `tensorCoordinate` in `web/lib/model-search.js`.
- **Position structure:** the same calculation with block indices retained.
- **Shape-only:** omits names; weaker evidence of similarity.
- **Storage:** additionally requires the same dtype. Unknown dtype cannot establish a match.
- **Payload:** one-to-one aligned tensors with the same dtype and shape can compare supplied SHA-256 digests. Equality means identical serialized bytes under the supplied evidence. It does not authenticate imported JSON, establish ancestry or measure numerical proximity. Known constant tensors are excluded in separate counts.
- **Declared lineage:** a publisher's `base_model`/`base_model_relation` from a pinned Hub observation. It is displayed separately from undirected similarity and is not independently verified training provenance.

For N and M tensors with K multiset matches, similarity = `100 * 2K / (N + M)`. Coverage is separately `100 * K/N` and `100 * K/M`. Element-weighted values use BigInt shape cardinalities, including scales and buffers. Percentages are truncated to four decimal places in the JSON and rounded for the display. Unknown shapes or missing names are excluded and counted; no first-N sampling occurs.

**Structure spread** is the user's requested model-impact measure, scoped to the catalog. For each other publisher namespace, take the maximum template similarity; similarities below 80% contribute zero. Average across all other publisher namespaces, including those contributing zero. Values range from 0 to 100. A single-publisher catalog is unranked. Models within the same publisher cannot inflate its score. Equal scores share a rank. Publisher namespaces are not independently verified organizations. This describes recurrence, not originality, scientific influence or adoption. Downloads, likes and declared descendants do not contribute.

Matching architecture names are publisher declarations and do not affect scores. Tensor names do not supply executable graph edges. Renaming, fused tensors, different layouts, packing and incomplete shard selections can understate related structure. Fine-tunes can have the same shape inventory but entirely different weights.

## Private inputs

The Search worker reads SafeTensors/GGUF headers locally. Multi-shard SafeTensors requires the index and all selected shards; it uses the existing package-closure validator. No model bytes, names, tensor records or search terms are uploaded. Network requests retrieve fixed public assets. Downloads are browser-created blobs; clearing the query releases its worker reference.

Other inputs: DEEPBOM analysis JSON, Artifact IR storage inventory, Search profile JSON/JSON.gz, and DEEPBOM Extended CycloneDX 1.7 / SPDX 2.3 / SPDX 3.0.1 BOMs. For ONNX/TFLite/other formats, use Workspace then export Artifact IR. Standard BOMs lack the required tensor inventory. Imported summaries are recomputed from rows; imported assertions and digests remain unverified by Search. Inputs are bounded to 128 MiB decoded JSON, 1,000,000 tensor records and 64 shape dimensions. The direct file route reads headers only and does not compute payload or whole-file digests.

## Files and programmatic use

- `/search/data/catalog.json`: method, snapshot, compressed/decoded index SHA-256 and sizes, counts, producer and source hashes.
- `/search/data/index-<snapshot>.json.gz`: model signatures, ranking, policy, source links and profile records.
- `/search/data/profiles/<model-id>-<content-digest-prefix>.json.gz`: every indexed tensor's original name, normalized coordinate, shape, dtype, exact element count and available payload digest, plus source receipt bindings.
- Browser download `deepbom-search-profile.json`: the selected query inventory.
- Browser download `deepbom-search-comparison.json`: all comparison rows, module scores, coverage, payload evidence and identities; method and public catalog snapshot included.

Gzip files carry independent compressed and decoded hashes. Validate both. Public tensors join payload receipts by revision, artifact path, header digest, tensor name, dtype and shape; upstream-declared file hashes are not substituted for measured tensor digests. Profiles contain no raw weights. Model payload scans can be incomplete; scope records completed/planned files and missing hashes remain unavailable.

```js
import {validateSearchProfile, compareSearchProfiles} from './web/lib/model-search.js';
const query = validateSearchProfile(queryDocument);
const candidate = validateSearchProfile(candidateDocument);
const comparison = compareSearchProfiles(query, candidate);
// comparison.structure: symmetric Dice and two directional coverages
// comparison.positions: index-preserving alignment
// comparison.modules / comparison.rows: complete correspondence
// comparison.payload: digest agreement and its measurement coverage
```

Reproduction from the repository:

```sh
node scripts/check-model-search.mjs
node scripts/build-model-search.mjs --check
```

Refreshing the source observation is an explicit operation, not a live browser fetch:

```sh
python scripts/refresh-model-search-metadata.py --output evidence/search/hub-NEW-SNAPSHOT.json.gz
# Review selection and pinned source changes in config/model-search.v1.json.
# Use a new snapshot ID, then build and review the generated catalog.
node scripts/build-model-search.mjs
```

The collector uses anonymous requests, never a cached HF token. Source response bytes, observation time and SHA-256 are retained. Index selection requires `private=false`, `gated=false`, an exact revision and an allowed publisher-declared license. Initial license declarations are limited to Apache-2.0/MIT. This is conservative catalog selection, not an assertion of legal clearance. Underlying model use remains subject to its publisher's terms. No weights, executable source or model-card prose is distributed in the Search profiles.

Profile filenames include their content digest. The builder rejects modifications to tracked snapshot indexes or profiles; choose a new snapshot and retain earlier evidence. CI rebuilds from the frozen receipts and verifies byte equality. Browser checks exercise public queries, local input privacy, comparison, downloads, mobile layout and failure recovery. Metadata counters are observations only; see the [Hub download definition](https://huggingface.co/docs/hub/models-download-stats) and [base-model declaration definition](https://huggingface.co/docs/hub/model-cards#specifying-a-base-model).
