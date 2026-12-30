# DEEPBOM

Check what changed between a reference model and its deployment file, with evidence you can review and export.

DEEPBOM is a local static analyzer for deployed AI model artifacts. It audits
serialized graph, tensor, quantization, memory, compatibility, and ML-BOM
evidence without uploading model bytes.

It is a multi-format artifact-evidence producer, an external-interface contract
verifier, and a bounded BOM-to-artifact reconciliation tool. It is not an
official reference implementation, a complete BOM validator, or a regulatory
compliance verifier.

The public source distribution covers TFLite, ONNX, GGUF, SafeTensors, Core ML,
and bounded ExecuTorch artifacts. Findings distinguish observed and derived
artifact facts from predicted compatibility, imported runtime evidence, and
values that cannot be assessed statically.

## Compare a reference and deployment file

[Open the local comparison](https://deepbom.org/search/?mode=compare#lineage),
choose both files and name the conversion procedure. The review combines file
identity, recorded structural differences, quantization ranges, weight
correspondence and unresolved scope. Download the review document for printing,
or retain the complete receipt and CycloneDX/SPDX evidence.

A numerical match is assessed separately from a release policy. The comparison
does not run inference or establish regulatory acceptance.

## Documentation and project

[Model Search](https://deepbom.org/search/) ·
[Quickstart](https://deepbom.org/guides/quickstart/) ·
[Inspection reference](https://deepbom.org/guides/inspectors/) ·
[Receipts and BOM downloads](https://deepbom.org/guides/receipts/) ·
[Project maintenance](https://deepbom.org/guides/project/)

The inspection reference is generated from executable format contracts and links
to source/check entry points. See [contribution guidance](CONTRIBUTING.md) and the
[maintainer procedure](docs/PROJECT_MAINTENANCE.md) for correctness reports,
validation and delivery. Published checks retain their actual scope and producer.

## Search public model structures

[DEEPBOM Search](https://deepbom.org/search/) compares local or public tensor
structures against a versioned public catalog. Inspect block-level
matches, available weight-digest agreement and publisher-declared relationships.
The structure-spread ranking measures recurrence within this pinned catalog;
it does not infer training ancestry. Private files stay in your browser.
[Method, selection and downloads](docs/MODEL_SEARCH.md).

## Model BOM downloads and inspection history

[![Model evidence and BOMs](https://github.com/JunHwan-Kwon/deepbom/actions/workflows/model-evidence.yml/badge.svg)](https://github.com/JunHwan-Kwon/deepbom/actions/workflows/model-evidence.yml)

**[Browse current model evidence and BOM downloads](https://deepbom.org/evaluate/models/)** — select an artifact revision and inspection checkpoint, then choose CycloneDX 1.7, SPDX 2.3 or SPDX 3.0.1 with Standard or Extended contents. The current [inspection index](web/evaluate/models/inspection-progress.json) records the displayed selection; counts and completion status are not maintained separately in this README.

Whole-file, structure-only and selected-artifact checks remain distinct. Each
immutable snapshot retains its original coverage and source identities. An older
BOM does not automatically include a newer full-payload receipt. GitHub Actions
checks recorded evidence, hashes, schemas and history without rerunning remote
model inspections.

[Read and reuse receipts](https://deepbom.org/guides/receipts/) ·
[Standard / Extended contract](docs/BOM_VARIANTS.md) ·
[Inspection history](evidence/models/README.md) ·
[Reproduce or add a snapshot](docs/MODEL_ARTIFACT_EVIDENCE.md)

## Evidence IR

[DEEPBOM Evidence IR](docs/evidence-ir/README.md) is the common representation
family: Artifact IR, Model IR, optional Weight IR, Activation IR, Training IR,
Snapshot IR and Provenance IR. The draft specification includes a generated schema catalog,
[compatibility checks](docs/evidence-ir/CONFORMANCE.md) and
[public maintenance rules](docs/evidence-ir/GOVERNANCE.md).

Search [input → IR → output mappings](https://deepbom.org/guides/evidence-ir/compatibility/)
or inspect the same [versioned catalog on GitHub](docs/evidence-ir/compatibility/README.md).
It is a DEEPBOM-maintained specification, not an endorsed external standard.
The artifact metadata route retains `deepbom.provenance_ir.v1` and its
`provenance_ir` selector. The additive [Snapshot workflow](docs/evidence-ir/SNAPSHOT_WORKFLOW.md)
uses typed `deepbom.provenance_ir.v2` references for native states, dataset releases
and configurations. Existing document hashes are preserved; retired names remain
unsupported. See the [migration rules](docs/evidence-ir/MIGRATION.md).

For model-change reviews, use the [synthetic two-population example](examples/evidence-workflow/README.md)
and [browser evidence review](https://deepbom.org/reports/evidence/). Web, CLI,
Node/Python SDK and local MCP use the same checks. External measurements remain
external evidence; criteria satisfaction does not establish clinical suitability.

## Quick start

For export pipelines, experiment tracking and release checks, see the new
[Node/TypeScript and Python SDK contract](docs/SDK_CONTRACT.md) and
[three executable integration examples](examples/integrations/README.md).
The supported SDK begins with DEEPBOM 2.1.0; earlier npm 2.0.0 packages do not
include this entry point. Install it with `npm install deepbom@2.10.0`.

Run the published CLI without cloning the repository (Node.js 20 or newer):

```bash
npx deepbom audit "https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/web/samples/gpu_partition_probe.onnx#sha256=82a2feef00eb6ab03d82f2b30cd17f4d826e2d8307cb059eccd6a0f3120059b2"
```

The pinned expected values and independent verifier are in
[`examples/expected-output`](examples/expected-output/README.md). Source builds
require Rust and, for the Python channel, Python 3.9 or newer; maintainer setup
is documented separately below.

## Assistant integration

Install the repository-local Agent Skill after previewing the managed files:

```bash
npx -y deepbom@2.10.0 integrate codex
npx -y deepbom@2.10.0 integrate codex --apply
npx -y deepbom@2.10.0 integrate claude-code
npx -y deepbom@2.10.0 integrate claude-code --apply
```

The Skill lets a local agent select a contract-compatible analyzer for a
supported deployment-artifact question. It does not create or call a hosted
analysis server. See [the agent setup guide](https://deepbom.org/for-agents/),
the [machine-readable capability contract](https://deepbom.org/agent-capabilities.json),
and the [independent engine/Agent/evidence version policy](docs/AGENT_CONTRACT_VERSIONING.md).

The installed Skill first checks `DEEPBOM_BIN`, its package-bundled analyzer,
and a `deepbom` already on `PATH`. It accepts a runtime only after the declared
`deepbom.agent_contract.v2` and evidence contract match and its self-test binds
the exact observed engine version. The verifier does not contact npm unless
`--allow-download` is explicitly supplied. This keeps a blocked registry lookup
from being mistaken for a failed artifact analysis.

For persistent tool-call access, run the same local analyzer as an MCP server
over stdio:

```bash
npx -y deepbom@2.10.0 mcp
```

It exposes `deepbom_capabilities`, `deepbom_audit`, `deepbom_diff`, and
`deepbom_explain_rule` without uploading artifact bytes or using a hosted
analysis endpoint. Audit calls default to a bounded human summary; detailed
formats and large-model scan depth are explicit. Local paths are restricted to
the launch directory unless `DEEPBOM_MCP_ALLOWED_ROOTS` is configured.
Agent-facing usage guidance is in [the DEEPBOM skill](skills/deepbom/SKILL.md).
Claude Desktop users can instead install the version-matched
`deepbom-2.10.0.mcpb` asset from the corresponding GitHub Release. The bundle
contains the same CLI and WASM bytes as the npm channel and asks the user to
select the only local directory it may read.

For a single attachment in ChatGPT, connect the separately bounded Streamable
HTTP endpoint at `https://deepbom.org/mcp`. Its browser component performs the
analysis in the ChatGPT sandbox and returns a bounded, hash-bound result; the
DEEPBOM service does not fetch or retain model bytes. This path is ready for
developer-mode review, while public ChatGPT discovery remains subject to
OpenAI review. See [the ChatGPT integration guide](https://deepbom.org/chatgpt/).
Use the local CLI or stdio MCP for confidential or large artifacts, package and
sidecar closure, complete exports, and repeated automation.

For private testing on a Claude host that supports remote MCP Apps, add the
separate `https://deepbom.org/mcp/claude` connector. It opens an explicit file
picker inside the MCP App; it does not automatically read Claude attachments.
The selected bytes remain in the browser sandbox while a bounded result is
returned to the conversation. Public Claude discovery remains subject to
Anthropic review. See [the Claude integration guide](https://deepbom.org/claude/)
and use the local MCPB or CLI when derived model facts must also remain local.

The repository root is also a portable Agent Plugins package: `plugin.json`
identifies the Skill and `mcp.json` declares the bounded ChatGPT attachment
endpoint. The compatibility manifest under `.codex-plugin/` carries the same
identity for clients that have not moved to the portable format. These files
prepare installation and review; they do not imply a public directory listing
or platform approval.

Account-owned ChatGPT, Claude, Codex, and search-indexing steps are kept in the
[agent distribution operations checklist](docs/AGENT_DISTRIBUTION_OPERATIONS.md).

For Claude attachments, [download the model-evidence Skill](https://deepbom.org/claude/#conversation).
Its hash-locked installer and procedure guidance are also served by the remote
connector through Skills over MCP. Personal ZIP uploads need replacement when
updated; compatible connector hosts retrieve the current manifest on demand.
Try: “Compare these FP32 and INT8 ONNX files”, “Make a CycloneDX AI BOM for this
TFLite model”, or “What changed between these two model files?” Attachments run
in Anthropic's conversation workspace; use Desktop/CLI for files that must stay
on your computer.

For code-first model development, start with the [Python candidate loop](docs/MODEL_DEVELOPMENT_WORKFLOW.md).
It uses the shipped native APIs and distinguishes trainable-model workflows
from the browser Structure IDE's source-bound graph proposals.

The published npm, Python, and Cargo channels share the same analysis implementation.
Native engines and Python wheels cover Windows, macOS, and Linux on x64 and ARM64.
pip automatically installs the pinned runtime dependency; no separate Node installation is needed. The common DEEPBOM wheel is about 4 MiB. First installation also downloads the runtime, which later DEEPBOM updates reuse in the same environment. [Verified GitHub wheels](https://github.com/JunHwan-Kwon/deepbom/releases/tag/channels-v2.10.0) are an optional fallback. The Claude Skill bundles the npm engine for network-free execution with an existing Node.js 20+ runtime.

```bash
npx deepbom@2.10.0 audit model.onnx --format cyclonedx
npx deepbom@2.10.0 audit model.onnx --format sarif --output deepbom.sarif --gate defects
deepbom capabilities --compact
deepbom self-test
deepbom audit model.onnx --list-sections --compact
deepbom audit model.onnx --section quantization,memory --compact
deepbom explain-rule onnx.conv.output-shape
python -m pip install deepbom==2.10.0
deepbom audit model.gguf --compact
deepbom verify model.tflite --contract production-interface.json
deepbom verify model.onnx --bom supplied.cdx.json --render markdown
deepbom contract capture model.onnx -o baseline.interface-contract.json
deepbom diff baseline.gguf candidate.gguf --tensors --render markdown
deepbom capabilities --format agent-text
deepbom explore model.tflite
deepbom placement model.tflite --profiles xnnpack_cpu,tflite_coreml_delegate,litert_qualcomm_qnn
deepbom graph model.onnx --format json --output artifact-graph.json
deepbom audit model.onnx --section model_ir --compact
deepbom visualize model.onnx --view all --orientation portrait -o model-views.zip
deepbom model-summary model.onnx --format table
deepbom model-summary model.gguf --level storage --format markdown
deepbom audit model.onnx --conversion-receipt conversion-receipt.json --format cyclonedx
```

The default is a terminal-sized evidence summary. `--json` and `--compact`
expose complete format evidence; `--format envelope` provides the canonical
cross-format contract; CycloneDX 1.7, SPDX 2.3 / 3.0.1 and OASIS SARIF 2.1.0 are standard
projections. `--policy-output` records a hash-bound gate result when `--fail-on`
is selected. `--review-policy` adds identity-scoped, expiring exceptions and
keeps execution, coverage, and finding-policy states independent. See
[`docs/CLI_AUTOMATION.md`](docs/CLI_AUTOMATION.md). The complete
option inventory is generated from the executable in
[`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md).

CycloneDX 1.7 consumers should read the analyzed model from
`metadata.component` and additional inventory members from `components[]`.
DEEPBOM does not duplicate the BOM root into the additional-components array.

The graph JSON output includes the evidence-preserving
`deepbom.artifact_ir.v2` ledger and a deterministic `deepbom.graph_ir.v1`
visualization compatibility projection. Serialized graph, storage topology,
architecture grouping, scoped quantization, static placement, and imported
runtime evidence remain separate. Method `2.2.0` also preserves an optional,
output-bound conversion receipt without promoting declared converter execution
to observed evidence. It materializes exactly decoded
TFLite subgraphs, ONNX nested graphs/local functions, and ExecuTorch primary
plans without flattening conditional scopes. Runtime-node fusion is reconciled
only from artifact-bound subject references or primary native op indices;
names are never guessed. `graph_ir.v1` remains primary-scope-only for legacy
consumers. The v2 JSON Schema is published at
[`docs/schemas/deepbom-artifact-ir-v2.schema.json`](docs/schemas/deepbom-artifact-ir-v2.schema.json)
and at `https://deepbom.org/schemas/deepbom-artifact-ir-v2.schema.json`.
The conversion receipt schema is published at
[`docs/schemas/deepbom-conversion-receipt-v1.schema.json`](docs/schemas/deepbom-conversion-receipt-v1.schema.json).

The additive preview `deepbom.model_ir.v1` projects those frozen artifact facts
into a format-neutral program, logical-value, storage, binding, quantization,
architecture, and static/runtime evidence vocabulary. It preserves source,
dependency, deterministic display, and observed runtime order as different
fields. `visualize` consumes only this IR and creates deterministic monochrome
ISO A4 SVG pages, 300-DPI black-and-white PNG derivatives, caption sidecars,
and a Word insertion manifest. These are traceable engineering documents, not
standard-conformance or regulatory-approval determinations. See
[`docs/MODEL_IR_V1.md`](docs/MODEL_IR_V1.md).

`model-summary` is the shared Keras-summary-like projection for every supported
adapter. It emits operation rows when a serialized program exists, storage rows
for graphless weight containers, and an explicit identity-only result for safe
envelopes. It never relabels serialized constants as trainable parameters or a
deterministic display order as observed runtime. JSON consumers can use
`deepbom.model_summary.v1`, published in
[`docs/schemas/deepbom-model-summary-v1.schema.json`](docs/schemas/deepbom-model-summary-v1.schema.json).

Public BOM exports support CycloneDX 1.7, SPDX 2.3 (`--output-format spdx`)
and SPDX 3.0.1 JSON-LD (`--output-format spdx-3.0.1`). Each carries the complete
artifact evidence envelope. SPDX declared licenses preserve observed expressions
or original text; license conclusions remain unknown. SPDX 3.0.1 uses Core,
Software and SimpleLicensing; AI packages require an explicit, complete source-labelled
release/supplier declaration. See the [version and field matrix](https://deepbom.org/guides/evidence-ir/standards/).

The field matrix inventories every property declaration in the pinned CycloneDX 1.7
and SPDX 2.3 JSON schemas and expands SPDX 3.0.1 class inheritance. It includes
1,900 fields, including unimplemented fields and fields requiring external evidence.
Each row links its official specification, required/conditional rules, actual output
paths, and executed examples. SPDX 3.0.1 cardinalities are also checked against
55 official class tables. Select a standard and version, filter by support status,
or download the complete version as JSON. The matrix does not claim universal
conformance or support for every legal value.

Run `npm run generate:standard-fields` to regenerate the offline catalog, and
`npm run check:standard-fields` to check coverage, source pins and export examples.
A production build rejects stale generated catalog data.

GGUF and SafeTensors metadata, ONNX training/device/scoped declarations and bounded
HDF5 root/group/dataset attributes are retained without treating declarations as
verified history. Training graph declarations do not change inference MAC counts.

`verify` compares the serialized external tensor ABI with a supplied,
artifact-bound production declaration. `diff` uses the canonical deterministic
multi-target TFLite deployment-delta ledger, and `explore` exposes the existing
WASM redesign Pareto search without claiming trained-model accuracy. A strict
custom TFLite target can be bound with `--target-profile profile.json`; the CLI
records both the source-file SHA-256 and the resolved Rust profile SHA-256.
Accelerator evidence is separate from that CPU cost profile. Source-pinned
TFLite Core ML and LiteRT Qualcomm QNN profiles, Core ML MLComputePlan, Edge TPU
and Qualcomm compiler reports, TensorRT parser/engine evidence, and NVIDIA host
profiles use a shared staged binding without promoting static or compiled
evidence to observed execution. `placement` compares any available profiles
over one conserved graph ledger without inventing backend priority.

The Cargo launcher downloads only the engine matching its exact package version
and platform from the corresponding immutable GitHub Release. It validates the
release matrix, byte lengths, and SHA-256 digests before caching or execution.

## Develop from source

Install Node.js 20 or newer, then use the committed lockfile:

```console
ONNXRUNTIME_NODE_INSTALL=skip npm ci
npm test
npm run build:web
npm run serve:dist
```

The local workbench opens at http://localhost:8788. The build uses the included
public WASM core and runs without hosted credentials or private source files.
Rebuilding the core with `npm run build:wasm` additionally requires Rust and
wasm-pack. Hosted account services and optional private modules are separate.

`npm test` runs the same CLI, JavaScript SDK, local MCP and format contract
checks as public PR CI. `npm test -- --list` lists the checks.
Use `npm run check:formats` for additional browser format checks and
`npm run check:rust` for Rust changes. See
[CONTRIBUTING.md](CONTRIBUTING.md) for focused checks and release integrity.

To build installation channels, use `npm run build:channels`, then
`npm run check:public-package-boundary` and
`npm run check:channels -- --no-build`. Channel checks require their
documented platform and packaging tools.

The hosted workbench is available at [deepbom.org](https://deepbom.org/).

## Evidence scope

### Format maturity

Accepted extensions do not imply equal analytical depth. TFLite and ONNX have
stable executable-graph contracts. GGUF and SafeTensors have stable container,
storage, and architecture contracts but do not serialize an executable graph.
Core ML and ExecuTorch analysis remains preview and fixture-bounded. The exact
parser, graph, quantization, and placement status for every format is available
from `deepbom capabilities --compact` under `public_product_contracts`.

| Format | Public static evidence |
| --- | --- |
| TFLite | FlatBuffer graph and tensor contracts, quantization arithmetic, weight integrity, memory projections, accumulator proofs, redesign candidates, and source-bounded delegation predictions |
| ONNX | Protobuf graph, initializer and external-data contracts, symbolic shape inference, operation cost, Q/DQ and affine quantization, and provider-compatible evidence envelopes |
| GGUF | Container and tensor-directory integrity, quantization encoding inventory, architecture metadata, and bounded LLM memory scenarios |
| SafeTensors | Tensor-directory and sharding integrity, configuration-bound architecture contracts, AWQ/GPTQ/HQQ/compressed-tensors/bitsandbytes NF4/FP4 metadata, and bounded LLM memory scenarios |
| Core ML | NeuralNetwork and ML Program serialized graphs, tensor/weight encodings, deployment floor, and imported compute-plan evidence boundaries |
| ExecuTorch | Bounded ET12/FT01 plans, source-bound portable calls and processed payload identities, plus optional selected-build/backend/operator/binary attestation; execution remains external |
| GraphDef / SavedModel | Bounded serialized nodes, data/control dependencies, selected-MetaGraph SignatureDef tensor contracts, raw/typed Const payloads, CRC32C-checked dense TensorBundle variables, and hash-bound package membership; no graph execution |
| Keras / PT2 | Bounded declarative config/JSON dependency graphs without object construction, pickle loading, lowering, native code, or runtime-order claims |
| HDF5 / Keras weights | Bounded group/dataset/link inventory and supported numeric dataset values, including compressed and big-endian data; external/soft links and executable graphs remain unclaimed |
| PyTorch checkpoint | Safe-envelope, archive, storage-member, and pickle-risk inventory; no object construction or executable-model claim |

Static compatibility does not establish observed execution-provider assignment,
device latency, task accuracy, clinical validity, or release readiness. Runtime
claims require an identity-bound runtime capture.

The detailed format and accelerator boundary is maintained in
[`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md). Bugs can be reported without
sharing model bytes using
[`docs/MODEL_FREE_BUG_REPORTING.md`](docs/MODEL_FREE_BUG_REPORTING.md).

## Distribution boundary

This repository is generated from an exact reviewed allowlist. Private
rulepack generators, hosted-service infrastructure, and unreleased research
modules are not included. The enforceable boundary and export verification
method are documented in
[`docs/PUBLIC_PRIVATE_BOUNDARY.md`](docs/PUBLIC_PRIVATE_BOUNDARY.md).

## License and citation

The public source and release-channel packages are licensed under the Apache
License 2.0. Third-party model artifacts retain their declared licenses.

Please cite:

> Kwon, J. (2026). DEEPBOM: Browser-Native Static Analysis of On-Device Neural
> Network Deployment Artifacts [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.21834508

## Optional metadata and OMOP connections

After inspecting a model, create a model-bound input with `deepbom audit model.onnx --metadata-template omop -o metadata.json`. Fill the selected OMOP 5.4/5.5 `CDM_SOURCE` row and institution/release identifiers, then use `--metadata metadata.json --evidence-files ./evidence --section provenance_ir --json`. A generic template connects non-OMOP datasets, cohorts, code, runs and reports through the same IR.

The Web **Metadata** workspace provides import, record creation, an interactive relationship diagram and JSON/CycloneDX downloads. Local MCP `deepbom_audit` accepts `metadata_template`, `metadata` and `evidence_files`; ChatGPT/Claude widgets share only explicitly requested counts and digests. Connections remain declarations: file hashes and reference consistency do not authenticate lineage or clinical suitability. See the [OMOP guide](https://deepbom.org/guides/omop-metadata/) and [common IR contract](https://github.com/JunHwan-Kwon/deepbom/blob/main/docs/PROVENANCE_IR.md).
