# Model Search

DEEPBOM connects three separate observations: serialized graph similarity, full-value weight comparison, and an explicitly pinned publisher declaration. [Open Search](https://deepbom.org/search/). Model files selected in the browser stay local.

## Search inputs and answers

The Workspace entry accepts a model name, a 64-digit SHA-256, a public Hugging Face URL, or explicit filters such as `int8 <5mb depthwise`, `tflite 224x224`, and `onnx fp32 apache-2.0`. The `int8` filter includes signed INT8 and unsigned UINT8 storage; `uint8` selects unsigned storage. Storage filters match recorded tensor types and do not assert an entirely integer compute path. A local file uses the same input surface. Hub URLs open a file picker; they do not automatically download a repository.

Filters require recorded evidence. Storage filters mean that a dtype is present, not that every layer executes in that dtype. Dimensions match recorded input axes. Size bounds use exact sizes bound to sample hashes; unknown sizes are excluded and counted as unassessed. Device delegation and scale granularity are not indexed. License labels report the publisher's declaration, not an inferred obligation from a similar model. Multi-file profiles explicitly report combined inventories.

Detailed comparisons show the same neighborhood features and rarity weights used by the selected search score. Segment selection highlights occurrences in both graphs; repeated features are counted with multiset minima and are not uniquely aligned operators. The contribution table and downloadable feature records account for the score. Strict operator alignment remains available in a separate disclosure.

Recorded design differences show kernel, stride and activation observations independently of the selected retrieval metric. Expanding a neighborhood lists its recorded variants and operator IDs. Input/output boundaries are named explicitly. Counts grouped by output resolution are operator counts, not inferred block or stage repetitions.

Task filters accept `classifier`, `image classification`, and `detector` aliases. A published `classification` declaration is normalized to `image-classification` only when the profile records an image-shaped input. With no task declaration, one image input and one output vector can suggest image classification; the result is marked **inferred**, retains its shape evidence, and can also describe an embedding model. Ambiguous shapes stay unassessed. Use `declared-task:image-classification` (or the homepage declaration-only filter) to exclude these estimates. Original task declarations and BOM metadata are unchanged.

## Interactive model atlas

Architecture evidence is derived at build time from the existing hash-pinned profiles. A separate digest-bound asset records kernel sizes, strided convolutions, output code ranges, quantization operators, tensor-name roles and unequal same-prefix Q/K matrix row counts. Each feature preserves its evidence basis, counting unit, member models and up to three example locations. The asset binds the index digest and every profile digest; stale data fails the deployment gate. It downloads no model weights. Shape/name evidence does not establish attention head counts, execution behavior or weight equality.

Model cards and Inside model expose these features as selectable cards. The shaded portion shows catalog prevalence, not confidence. Shared evidence on a neighboring model lists recorded features in both inspected scopes independently of the retrieval score. Selecting a feature rotates to that same point in the sphere and shows locations, counts and connected models. Missing features mean no matching record in the inspected scope, not absence from the complete architecture. Background ribbons with the same style are drawn together; every connection remains represented. Projected feature dots are separated for picking, and their paths use the same positions.

The relationship-strength slider filters scored lines; candidate lists remain available below the threshold. It applies to the metric named above it: whole-model compute-skeleton or tensor-name/shape overlap, selected-pattern coverage, or Jaccard co-occurrence of evidence across indexed models. These percentages describe different questions and are never combined into a confidence or ancestry score. Zero overlap and unavailable evidence are counted separately. Publisher declarations, receipts and membership links are categorical and remain visible at every threshold. The default is 5%. A selected model draws its first six eligible neighbors; hovering or focusing another candidate traces its connection. Dragging previews immediately; releasing commits one history entry. The threshold is included in shared URLs and restored by Back/Forward.

Before selection, ribbons connect files through recorded shared features. Each concept pairs members around the ring to keep the scene legible, while opening that concept lists all members, without assigning similarity scores to shared storage types. Luminous points trace these paths. The preview follows the front-facing recorded feature as the globe turns, with entry points to member models and related features. The presentation never changes selection, focus, URL or browser history. Choosing a model pauses it; hovering or focusing the caption freezes its action target. Pause motion and reduced-motion preferences stop the presentation.

Every model remains on the outer holder. Drag the holder around the globe to rotate it independently; the marker previews a model and provides an entry point. Dragging the globe exposes recorded features. Either gesture releases a pinned selection, and Back restores the selection and both rotation angles. Blank-space click also releases selection. The first model selection shows its closest recorded relationships; an evidence lens adds typed intermediate routes. Selecting an evidence feature takes the shortest rotation to the front and pauses; Resume motion and keyboard controls remain available. Motion also stops outside the viewport, in a hidden tab, and under reduced-motion preferences. Position and depth are navigation coordinates, not learned embeddings or similarity distances. Colors identify groups; dotted retrieval lines use recorded scores. Line style and the selected evidence label distinguish retrieval, declarations and recorded weight comparisons.

Drag a model into the globe to inspect its parts; drag an internal pattern toward the holder to find models sharing it. The release hint identifies the action before the drop. Ordinary wheel scrolling remains page scrolling; Shift + wheel rotates the globe or holder under the pointer. Rotation controls, model selection and evidence buttons provide keyboard and touch alternatives. These gestures navigate evidence; they do not change scores or file contents.

Storage summaries count distinct serialized constants for graph profiles, including bias and shape constants, and named tensor records for tensor-only profiles. They exclude activation tensors. Multiple selected files are disclosed and may include quantization variants. Logical payload bytes use exact shape and scalar-width arithmetic, not file size or runtime memory; unknown shapes, conflicting metadata and unsupported packed encodings remain unavailable. Selecting a storage-format node finds models recording that dtype; Inside model offers the selected artifact’s tensor inventory. No model weights are downloaded for this view.

Catalog filters, model exploration, lineage and internal groups share one retained sphere. Every indexed model remains on the outer holder at a fixed position; filters dim nonmatches. Only the accompanying list is paginated. A native selector provides access to every model on small screens. Model, structure and storage selections update the same scene. Related-model buttons continue exploration; explicit Compare buttons open a detailed comparison.

The map separates publisher parent declarations, file-bound weight-comparison receipts, and structural retrieval. Declarations can name a repository absent from the catalog and do not pin its parent revision. Recorded comparisons are attached only when both artifact hashes match. Neighbor labels show the same versioned skeleton or tensor score as detailed Search. Line width and color strength increase continuously with that score; link hue identifies the evidence type, while model colors identify catalog groups. Shared links retain the selected metric.

The worker precomputes model–evidence membership and evidence co-occurrence across the snapshot. Internal coordinates combine typed hubs, member-model centroids and deterministic spacing. Faint links connect evidence nodes that occur in the same models; counts and Jaccard overlap describe that incidence, not computational adjacency. Exact search-feature coordinates are also computed across the snapshot and reused when opening internal groups.

The Lineage lens highlights immediate publisher-declared bases and derivatives on the same sphere. The inspector links declaration sources and lists unindexed parents without inventing a file identity. Following an indexed base keeps this lens active. Declarations remain separate from numerical conformance and similarity.

Inside a model, graph profiles show kernel/stride inventories and exact two-hop skeleton patterns. Convolution, matrix and pooling patterns appear first, with all remaining patterns available through pagination. Node colors group operator types; labels and the inspector give occurrence counts. Selecting a pattern retains neighboring parts rather than replacing the model with a separate diagram. Shared-pattern percentages describe occurrence coverage, not whole-model similarity. Tensor cards include recorded child names, storage types and stored-value counts. Patterns overlap and are not inferred named architecture blocks. Tensor-only profiles retain original numbered layer/module namespaces for containment, while shared-feature lookup uses Search's normalized names and shapes. Thus language, vision and auxiliary branches remain separate even when normalization gives some of their tensors the same search template. Matching a group's features somewhere in another model does not prove a complete corresponding module or equal weights.

Back and Forward follow the exploration history and restore the camera. Breadcrumbs return to a model or the catalog. URLs preserve the selected model, evidence lens, group page, component or storage type. Arrow keys navigate nodes, Enter explores and Escape goes back. Narrow screens provide native equivalent node buttons and an explicit View evidence control; selecting a node does not automatically move the page away from the sphere. Selecting a component finds other indexed models containing its features, with occurrence counts or matched tensor-record counts. The worker reuses the checked catalog and lazily loads profiles; the map does not download model weights or send private files to a service.

## What is compared

| Evidence | Measurement | Boundary |
| --- | --- | --- |
| Raw graph | Two-hop operator neighborhoods, input/output ports, attributes, dimensions and dtype | Neighborhood overlap is not graph isomorphism. Nested graphs and local function bodies are not expanded. |
| Width-independent compute skeleton | Versioned radius 0–2 neighborhoods retaining ports and spatial design; widths, storage types, rank annotations, parameter ports and activation wrappers omitted; Conv defaults normalized | Retrieval only. Method versions must match. Separate from strict graph alignment and numerical lineage verification. |
| Operator-family graph | Explicit ONNX/TFLite operator aliases and port-labelled neighborhoods at radii 0, 1 and 2; dimensions, ranks, dtype and attributes omitted | Coarse candidate retrieval, labelled separately from exact descriptors. |
| Tensor inventory | Name-template and exact-shape multiset Dice; directional coverage | Available for SafeTensors and GGUF files without an executable graph. |
| Weight values | Every supported paired value; cosine, relative L2, RMSE, maximum error and equality counts | Zero norms and nonfinite values have explicit unavailable/partial status. No ancestry threshold. |
| Conversion | Exact affine nearest-even/half-step checks, FP16/BF16 rounding and optional ONNX Conv-BN folding | Converter hypothesis and coverage are part of the receipt. QAT, AdaRound, fine-tuning and distillation are not tested as ordinary affine derivation. |
| Declaration | Retained source bytes/hash, relation, exact parent/child revisions, paths and artifact SHA-256 | A self digest does not authenticate a publisher. Numerical agreement does not uniquely establish the historical parent. |

The strict serialized score requires exact descriptors within two hops and can be zero for a valid quantization conversion. Compute retrieval removes boundary adapters and activation wrappers that converters can fuse, and normalizes supported QOperator forms. A normalization ledger records omissions. Kernel, stride, dilation and grouping differences remain visible; missing metadata does not establish equivalent functions.

Graph correspondence starts from unique neighborhoods and extends through matching ports. It never pairs zero-valued weights by nearest value. Repeated unresolved branches remain unpaired. Regions identify serialized operator positions; the UI does not invent backbone/head names or say that equal weights were frozen during training.

The compute-skeleton view retains a transformation ledger. Version 4 canonicalizes the two input ports of standard Add/Mul and source-normalized QLinearAdd/QLinearMul for retrieval; subtraction, division, custom operators and raw graph ports remain ordered. This removes serialization-order differences without treating different convolution padding as equivalent. It removes Q/DQ/Identity adapters and collapses eligible inference Conv-BN patterns for retrieval. Actual Conv-BN parameter folding is checked by the separate numerical verifier. Reshape and Transpose remain visible. Raw observations are downloadable. TFLite option coverage is partial, so it cannot receive an exact serialized-main-graph claim.

## Ranking and coverage

For N query features, M candidate features and K shared multiset occurrences, raw similarity is `100 * 2K / (N + M)`. Directional coverage is `100 * K/N` and `100 * K/M`. These distinguish partial inclusion from symmetric similarity.

Graph search additionally weights each neighborhood by `1 + log((D + 1)/(df + 1))`, where D is the number of indexed graphs and df is the number containing that neighborhood. Weighted shared occurrence mass uses the same Dice formula. The snapshot and denominator are retained. Graph candidates are ranked before tensor-only candidates, and their score labels identify the different methods. Tensor names and model-card architecture labels do not substitute for graph edges.

Structure spread remains the separately labelled finite-catalog publisher-balanced tensor recurrence measure. Publisher namespaces are not verified independent organizations. The following are reported separately, without an arbitrary combined impact factor:

- Publisher-declared child repositories.
- Individually retained numerically consistent artifact pairs; identical child bytes count once.
- Structural recurrence with its catalog denominator.
- Observed deployment formats at the same repository revision.

No transitive ancestry edges are invented. Download counters are observations, not unique users or scientific impact.

## Local files and receipts

Search accepts ONNX and TFLite (complete file parsing, at most 512 MiB per browser input), SafeTensors/GGUF headers, a complete indexed SafeTensors shard selection, analysis JSON, Artifact IR and Extended BOM. Standard-only BOMs omit the detailed inventory. Local JSON is an unverified assertion; supplied scores are recomputed and imported lineage claims are not promoted to local verification.

The paired-file tool reads actual values from ONNX, TFLite, SafeTensors and GGUF. Large SafeTensors/GGUF tensors use bounded decoding windows instead of loading complete Float64 arrays. Supported GGUF blocks are decoded using the existing pinned decoder. A distance between reconstructed values is available even when a block-specific conversion bound is unavailable. No universal INT8 half-step rule is applied to GGUF.

Exact row/column permutations are reported for bounded tensors with unique channel values. Duplicate channels remain ambiguous. This is a tensor observation; consistent permutation of consumers, normalization, residual branches and outputs is not established. It is not an adversarially robust provenance detector.

```sh
deepbom lineage reference.onnx candidate.onnx --json -o receipt.json
deepbom lineage before.safetensors after.safetensors --lineage-method fine_tune --json -o observations.json
deepbom lineage reference.onnx candidate.int8.onnx --fold-batchnorm --lineage-declaration declaration.json --output-format cyclonedx --bom-variant extended -o model.cdx.json
```

Use local MCP `deepbom_lineage` for paired-file observations. `deepbom_export_bom` can attach the same evidence. See [weight-lineage input contracts](WEIGHT_LINEAGE.md).

## Reproduce and accumulate

```sh
node scripts/check-model-search.mjs
node scripts/check-model-search-graph.mjs
node scripts/check-lineage-search-evidence.mjs
node scripts/build-model-search.mjs --check
python scripts/refresh-search-index.py --process
node scripts/finalize-search-snapshot.mjs YYYY-MM-DD-unique-id
node scripts/build-model-search.mjs
```

The refresh policy fixes allowed repositories, public license declarations, formats, per-file bytes, total run bytes, jobs and retry attempts. Hub requests are anonymous and never read cached credentials. New exact revisions are queued; completed revisions at the same assessment version are skipped. Metadata bytes, hashes, events and derived profiles are immutable. Failures remain in the queue with retry/review status. Raw downloaded weights are temporary and removed after processing. Failed or inaccessible entries do not become public Search rows.

Source aliases are grouped by identical artifact SHA-256. Profiles retain their source URLs, exact revisions, license declarations and scope. Model files and model-card prose are not redistributed in the Search index. Original model terms still apply to underlying model use. Public graph files with external weights are explicitly structure-only observations.

Scheduled refresh runs collect evidence into a separate cumulative branch. Publishing a new website snapshot remains a checked release step. Method changes require a new assessment revision and snapshot, not overwriting old records. Memory, file-size and static-asset budgets are explicit; exhausting one leaves reviewable incomplete work rather than inventing evidence.

## Arithmetic contracts and public comparisons

The default `nearest_even` requires both the exact binary-rational half-step bound and nearest-even code conformance. `nearest_even_fp32` is an explicitly different contract: round the quotient to binary32, then round to the nearest even integer code and apply the stated clipping range. Exact half-step exceedances are still reported, but do not determine that second contract. No tolerance is fitted to the candidate. A match under one contract can fail the other; converter-internal precision is not necessarily preserved in the final artifact.

QLinearConv INT32 bias uses the input-scale × weight-scale contract. Its derivation is retained. Unique Gemm `transB=1`, `alpha=1` parameters can be transposed for MatMul comparison, and Constant tensor attributes can be compared with materialized initializers. The receipt distinguishes kernel weights, bias and other initializers. Unmatched graph constants remain visible.

Public ONNX Model Zoo ResNet50 and MobileNetV2 pairs have separate strict and FP32 receipts linked from Search. All 107 kernel tensors are paired, with every value inspected; some exact arithmetic contracts have residual code differences. These are observations about a stated converter hypothesis, not accusations of an incorrect model or false publisher declaration. Replay the pinned files with:

```sh
node scripts/verify-public-conversion-pairs.mjs --cache-dir /path/to/pinned-files --output-dir /path/to/new-receipts
python scripts/check-public-lineage-numpy.py --cache-dir /path/to/pinned-files --index /path/to/new-receipts/index.json
```

The independent checker requires NumPy and ONNX; it parses files without running the models. Input locations and hashes are in `config/model-search-pairs.v1.json`.

## Labelled control receipts

`--lineage-controls controls.json` (SDK `lineageControls`, Python/MCP `lineage_controls`) accepts up to 16 controls. Each receipt must bind the same reference artifact and arithmetic hypothesis. Per-tensor ranks require identical shapes, dtypes, transformation and numeric contracts. Duplicated artifacts and the query candidate itself are rejected.

```json
{"schema":"deepbom.lineage_controls.v1","controls":[{"known_unrelated":true,"label_source":"Describe the independent reference label here","receipt":{"schema":"deepbom.weight_lineage.v1","...":"complete receipt from the control comparison"}}]}
```

Replace the schematic receipt with a complete validated receipt. Control receipts and labels are imported assertions; they are not re-executed or authenticated. The output is a descriptive empirical rank, never an ancestry probability or p-value. The browser exposes the same optional input alongside declaration and tensor mapping files.

The v3 catalog uses `deepbom.operator_family_neighborhoods.v2` for candidate retrieval. Each operator contributes one feature at each radius 0, 1 and 2; Dice and directional coverage use these feature counts. This preserves a coarse signal when conversion changes a two-hop neighborhood. Missing intermediate ranks do not become negative evidence in this coarse view. Raw graph scores and exact correspondence still retain the original descriptor requirements. Previous profiles and the v2 catalog remain immutable.

The coarse retrieval view additionally omits known unary activations, constant parameter ports and Constant nodes, and normalizes documented Microsoft QLinear compute ports and Gemm to MatMul. Every omission is recorded in `family_normalization`; raw graph correspondence still displays activations, attributes and dimensions. This score retrieves candidates and cannot certify architecture equivalence.

## Search presentation and cross-format retrieval (2026-12-11)

The v6 snapshot uses `deepbom.operator_family_neighborhoods.v3`. ONNX Conv is classified as depthwise for coarse retrieval only when the declared group equals its input channels, weight input channels per group equals one, and output channels are a multiple of group. Missing shapes and ordinary grouped Conv do not satisfy this check. Raw descriptors and strict operator correspondence are unchanged.

The catalog defaults to model name. A selected comparison metric drives both result ordering and the comparison heading. Format-normalized graph retrieval, serialized graph, width-independent compute skeleton, and tensor names/shapes remain separate metrics. For graph-based retrieval, graph-bearing candidates precede tensor-only candidates; selecting the tensor metric compares all candidates on that same basis. The chosen score never changes the archived conversion receipts.

Tensor-name alignment is secondary and initially collapsed. Unpaired rows mean no name/shape correspondence was established, not that the computation lacks those tensors. Downloads retain every row. Recorded weight results require both exact artifact SHA-256 values to match a stored pair. Each arithmetic hypothesis retains its own status, parameter coverage and receipt link; the interface does not select a favorable hypothesis to declare ancestry.

Workspace's **Compare with a reference** action transfers the selected File to a same-origin Search window using an origin-, window- and nonce-bound message. The candidate stays in memory; this action stores neither the file nor its name in a URL, browser storage or an upload. The user supplies the reference file.


## Relationship map and comparison handoff

The map groups files by their comparison role. It omits empty stages and shows **Your file** only for a local input. Publisher declarations, undirected structure similarity, and numerical comparisons have separate line styles and keyboard-accessible edge selectors. Large stage columns group more than 20 artifacts by publisher. Parent repository declarations retain unspecified revisions and hashes; they are not silently bound to a catalog file.

Selecting an arithmetic edge displays every archived hypothesis, paired-tensor counts, compared values, unassessed candidate tensors, and unmatched reference tensors. Mixed outcomes remain visible. The CLI status mapping is explicitly distinguished from a recorded process exit code; the archived pair catalog does not record process exits. Receipt downloads retain their original identities. The `2026-12-11-evidence-map-v7` index adds coverage and candidate weight dtypes from existing validated receipts, without downloading models or replacing earlier snapshots.

Workspace uses one composer for text search and local files. Attachments can be added or removed in place; two standalone files expose reference and deployment roles. Analyze opens the shared comparison tool below the composer in a same-origin frame, without a new tab. Files are transferred only in memory, with origin, source-window and nonce checks. Changing the files removes the previous comparison. Browser regression checks cover the transfer and local-only file handling. `node scripts/check-model-relationships.mjs` checks exact-file binding, mixed results, unknown coverage and declaration boundaries.

### Detailed receipts and local input drift

The initial detailed receipt selects agreement when available. Otherwise it
prioritizes assessed scope and then fewer differing records. This display choice
does not select a producer history or change an acceptance policy. HTML and print
reviews retain the complete tested-procedure table and identify the detailed
receipt being exported.

After a two-file comparison, **Compare input drift locally** runs a separate
four-run WASM experiment on supported TFLite or ONNX files. The user confirms
matching preprocessing, input coordinates and output ordering. The first version
requires one input/output, matching shapes, complete input scales, and compatible
input grids. A named dynamic ONNX batch dimension can be explicitly bound to one;
that binding appears before execution and in the record. The same real-valued
probe is checked at FLOAT32 precision across both files. Arbitrary layout
conversion, external ONNX weight packages and integer token inputs require an
explicit runtime binding and are not silently synthesized.

Output changes retain stored-code and dequantized units where complete scales
are available. Top-1 is reported for single score vectors, with tied maxima
identified. Scores are not called probabilities without a semantic contract.
The side-by-side result, ratio and paired record describe these synthetic inputs,
not task accuracy or a calibrated acceptance threshold. A zero reference drift
has no finite ratio. Completed paired results are included separately in HTML/PDF
reviews; raw model bytes and outputs are never uploaded.


### Quantizer-aware probes and linked variants

Paired seeded probes use the intersection of complete, input-adjacent scalar
INT8/UINT8 reconstruction ranges, with a change of at least the largest scale.
Only value-preserving paths to QuantizeLinear qualify. These are representable
bounds, not evidence of preprocessing or training-data bounds. Without recorded
input quantizers the generic synthetic range remains explicit. Internal code
changes are predicted from the recorded affine contract; unchanged codes suppress
the drift ratio. Baseline Top-1 disagreement and ties precede the ratio. The
receipt retains the range, seed, step, quantizer pointers and protocol version.

The globe starts at 5% retrieval overlap. Hovering or focusing a model previews
its eligible connections without changing selection or history; clicking opens
its evidence. Leaving the model restores the selected view. Absolute/Relative
above the slider changes line styling, not scores or filtering. The selected model's first six eligible
neighbors connect directly; hovering or focusing a list row traces its connection.
Choosing an evidence lens restores its typed intermediate routes. All models stay
on the ring, including those below the threshold. Zero is preserved explicitly in
shared URLs. These thresholds do not apply to categorical lineage declarations.

**Compare in Search** preserves a local query while adding the selected public
profile. From Workspace, the same origin/window/nonce-bound transfer carries the
file in memory. Public profile comparison does not download reference weights.
Weight arithmetic requires the full reference file and an explicit procedure;
structural similarity alone never selects a fine-tuning history.

Precision variants retain distinct file hashes, names and static page URLs.
The repository page links its variants. Archived paired receipts remain bound to
both file hashes, even when a procedure disagrees or leaves tensors unassessed.
Replay the added arithmetic cases with
`node scripts/verify-public-conversion-pairs.mjs --manifest config/model-search-linked-pairs.v1.json --cache-dir PATH --output-dir NEW_DIRECTORY`;
the manifest names and hashes every local input. Source weights are not included
in the public evidence distribution.

The entry accepts one local file for inspection or two for inspection and comparison. Two-file input shows explicit reference/deployment roles and a swap control before execution. The files move only into the same-origin inline comparison in memory; the comparison inspects both and tests applicable procedures. Shards and external-data bundles remain package inputs.

The sphere's Absolute / Relative control changes only line width and tone: a fixed 0–100 scale or the strongest scored connection in the active view. Displayed scores and the absolute threshold do not change. The mode is retained in the URL.

Selection provenance: `publishers` and `declared_licenses` filter the original corpus. Additions are explicit entries in the hash-bound `graph_records` or `header_records` manifests. Their repository, revision, artifact identity, source path, profile digest and license observation must match the selected record. This admission concerns derived metadata, not redistribution of model weights; an absent license declaration stays `NOASSERTION`.
