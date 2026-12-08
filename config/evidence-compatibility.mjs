// Descriptive crosswalk only. Calculations and capability decisions stay in their owners.
import { EVIDENCE_IR_LAYERS, PROVENANCE_INPUT_SCHEMA } from "../web/lib/evidence-ir.js";
import { PUBLIC_PRODUCT_CONTRACTS } from "../web/lib/public-product-contracts.js";
import { AUDIT_OUTPUT_CONTRACTS } from "../web/lib/audit-output-contracts.js";

export const CATALOG_VERSION = "0.58.14";
const native = {
  tflite: ["TFLite", "Model / SubGraph / Tensor / Buffer", "src/lib.rs", "scripts/check-artifact-ir.mjs"],
  onnx: ["ONNX", "ModelProto.graph / NodeProto / ValueInfoProto / TensorProto", "web/onnx.js", "scripts/check-model-ir-source-contracts.mjs"],
  gguf: ["GGUF", "Header / metadata key-values / tensor directory / GGML blocks", "web/lib/metadata-model-adapters.js", "scripts/check-artifact-ir.mjs"],
  safetensors: ["SafeTensors", "JSON header / dtype / shape / data_offsets / shard index", "web/lib/metadata-model-adapters.js", "scripts/check-metadata-model-adapters.mjs"],
  coreml: ["Core ML", "Model description / NeuralNetwork / ML Program / package manifest", "web/lib/coreml-metadata-adapter.js", "scripts/check-model-ir-source-contracts.mjs"],
  executorch: ["ExecuTorch", "ET12 plans / EValues / instructions / segments / FT01", "web/executorch.js", "scripts/check-model-ir-source-contracts.mjs"],
  graphdef: ["TensorFlow GraphDef", "GraphDef.node / inputs / Placeholder / Const", "web/lib/metadata-model-adapters.js", "scripts/check-metadata-model-adapters.mjs"],
  savedmodel: ["TensorFlow SavedModel", "Selected MetaGraph / functions / signatures / bounded TensorBundle variables", "web/lib/safe-source-artifacts.js", "scripts/check-tensorflow-checkpoint.py"],
  hdf5: ["HDF5", "Bounded object, link and fixed numeric dataset inventory", "web/lib/hdf5-source.js", "scripts/check-hdf5-source.py"],
  keras: ["Keras archive", "config.json / Sequential order / keras_history", "web/lib/metadata-model-adapters.js", "scripts/check-metadata-model-adapters.mjs"],
  pt2: ["PyTorch PT2", "First models/*.json ExportedProgram dependencies", "web/lib/metadata-model-adapters.js", "scripts/check-metadata-model-adapters.mjs"],
  pytorch_checkpoint: ["PyTorch checkpoint", "Archive members / pickle opcode inventory", "web/lib/metadata-model-adapters.js", "scripts/check-metadata-model-adapters.mjs"],
};
const node = (id, kind, name, contract, boundary, json_schema = null) => ({ id, kind, name, contract, boundary, json_schema });
const field = (source, target) => ({ source, target });
const rows = [];
const map = (id, from, to, status, fields, owner, checks, boundary) => rows.push({ id, from, to, status, fields, implementation: owner, checks, boundary });
const nodes = EVIDENCE_IR_LAYERS.map(l => ({ ...node(l.id, "ir", l.name, l.schema, l.optional ? "Optional; source-bound evidence only." : "Availability of individual fields depends on the serialized artifact.", l.json_schema), digest_field: l.digest_field }));

for (const maturity of PUBLIC_PRODUCT_CONTRACTS.format_maturity) {
  const [name, contract, owner, check] = native[maturity.format] || [];
  if (!name) throw Error(`Missing compatibility crosswalk for ${maturity.format}`);
  const id = `input-${maturity.format}`;
  nodes.push({ ...node(id, "input", name, contract, maturity.interpretation_boundary), maturity });
  const fields = [field("complete artifact bytes / verified package members", "/artifact"), field("format facts exposed by the adapter", "/completeness")];
  if (!["hdf5", "pytorch_checkpoint"].includes(maturity.format)) fields.push(field(contract, "/logical_inventory"));
  if (["tflite", "onnx", "gguf", "safetensors", "coreml", "executorch"].includes(maturity.format)) fields.push(field("serialized storage objects / exact byte ranges when available", "/storage_topology"), field("serialized encodings and quantization declarations", "/quantization_contracts"));
  if (maturity.serialized_graph !== "not_applicable") fields.push(field("decoded serialized dependencies within the adapter's scope", "/graph"));
  map(`${maturity.format}-artifact`, id, "artifact", maturity.overall === "preview" ? "preview" : "conditional", fields, [owner, "web/lib/artifact-ir.js"], [check], maturity.interpretation_boundary);
  if (["tflite", "onnx", "gguf", "safetensors", "coreml", "executorch"].includes(maturity.format)) {
    map(`${maturity.format}-weight`, id, "weight", "conditional", [field("supported numeric payloads + Model IR storage bindings", "/tensors"), field("decoder availability / value budget / unlinked payloads", "/coverage")], ["web/lib/numerical-ir/weight-sources.js", "web/lib/weight-ir.js"], ["scripts/check-numerical-ir.mjs"], "Explicit opt-in. Model IR and exact source bytes are required. Unsupported encodings, missing external data and exhausted budgets remain not_assessed; integer codes are not automatically dequantized.");
  }
}

nodes.push(
  node("input-activation", "input", "Activation capture", "deepbom.activation_capture.v1", "Imported run, probe, inputs and captures; no execution or attestation by the static importer.", "https://deepbom.org/schemas/deepbom-numerical-ir-v1.schema.json#/$defs/activation_capture"),
  node("input-provenance", "input", "Metadata & lineage", PROVENANCE_INPUT_SCHEMA, "Declared entities and relationships plus separately supplied files.", "https://deepbom.org/schemas/deepbom-provenance-ir-v1.schema.json#/$defs/generic_input"),
  node("input-omop", "input", "OMOP metadata", "deepbom.omop_metadata_input.v1", "DEEPBOM profile for CDM_SOURCE 5.4 / 5.5 and declared research records. No patient rows or new OMOP vocabulary.", "https://deepbom.org/schemas/deepbom-provenance-ir-v1.schema.json#/$defs/omop_input"),
  node("input-files", "input", "Supporting files & BOM references", "Provided files + declared BOM identifiers", "Local file hashes and selected BOM references can be checked. Declared URLs are not fetched."),
  node("input-runtime", "input", "Runtime placement evidence", "Format-specific imported runtime evidence", "Runtime observations and anticipated Core ML plans retain their original evidence class."),
  node("input-conversion", "input", "Conversion receipt", "deepbom.conversion_receipt.v1", "Source/target artifact identities and declared conversion process; not proof the process occurred."),
  node("analysis", "context", "Analysis & finding ledgers", "Format-specific analysis + normalized findings", "Supplementary analysis context. Some exports consume this alongside IR; not every output is an IR-only projection."),
  node("output-structure-project", "output", "Structure IDE project", "deepbom.structure_project.v1", "Source-bound editing commands and project digest. Not observed evidence, weights or a trainable model."),
);
map("model-structure-project", "model", "output-structure-project", "conditional", [field("/model_ir_sha256", "source_model_ir_sha256"), field("/artifact", "source_artifact_sha256"), field("/program", "commands targeting exact subjects and ports")], ["web/lib/model-structure.js", "web/lib/model-structure-editor.js", "web/lib/structure-wire-routing.js", "web/lib/explorer-redesign.js"], ["scripts/check-model-structure.mjs", "scripts/check-model-structure-viewer.mjs"], "Serialized operation graphs only. Visual and bounded Mermaid edits share transactional commands and Model IR link checks, including template additions and native layer copies with retained state references. Native changed/dependent shapes and costs are invalidated; template-only inference uses common arithmetic. Orthogonal wire routing and path highlighting are display geometry only and preserve exact tensor/port bindings. Project replay requires the original source identity. The source-block navigation resolves only original primary TFLite operators; source scenarios never include arbitrary IDE draft edits. No native model export or runtime equivalence claim.");
map("artifact-model", "artifact", "model", "implemented", [field("/graph", "/program"), field("/storage_topology", "/tensors_and_storage"), field("/quantization_contracts", "/quantization"), field("/overlays", "/static_runtime"), field("/overlays", "/observed_runtime"), field("/artifact_ir_sha256", "/source_contract"), field("/completeness", "/loss_ledger")], ["web/lib/model-ir.js", "web/lib/model-ir/internal/program.js"], ["scripts/check-model-ir.mjs", "scripts/check-model-ir-source-contracts.mjs"], "Validated projection with a hash-bound native-fact ledger. Native-only facts remain in the source; missing graphs stay not_serialized. Static estimates and observed runtime are separate.");
nodes.push(node("model-source-hierarchy", "context", "Model source hierarchy", "deepbom.model_hierarchy.v1", "Versioned Model IR projection, not a new Evidence IR family member. Exporter annotations are not runtime or native object evidence.", "https://deepbom.org/schemas/deepbom-model-hierarchy-v1.schema.json#/$defs/hierarchy"));
nodes.push(node("output-hierarchy-view", "output", "Source hierarchy view and query", "deepbom.model_hierarchy_view.v1 / deepbom.model_hierarchy_query.v1", "Shared source-bound rows, exact port edge membership, bounded group pages and selected SVG/HTML/CSV/JSON exports.", "https://deepbom.org/schemas/deepbom-model-hierarchy-v1.schema.json"));
map("model-source-hierarchy", "model", "model-source-hierarchy", "conditional", [field("/program", "operation membership, port boundaries and value contracts")], ["web/lib/model-hierarchy.js", "web/lib/model-program-boundary.js", "web/lib/model-summary.js", "web/lib/artifact-ir-context.js", "src/portable_graph.rs", "src/portable_contracts.rs", "web/lib/portable-contracts.js"], ["scripts/check-model-hierarchy.mjs"], "Port topology is canonical. New structural partition rule 1.1.0 bounds connected groups to 50 operations and does not emit head/tail catch-alls. Missing source annotations use labelled structural fallback; invalid/unmapped metadata remains explicit. Stored parameters do not establish trainability.");
map("onnx-source-annotations", "input-onnx", "model-source-hierarchy", "conditional", [field("NodeProto.metadata_props", "allow-listed source scopes/classes with metadata digest")], ["web/onnx.js", "web/lib/model-source-metadata.js"], ["scripts/check-model-hierarchy.mjs"], "Primary graph metadata only; function and nested scope nodes retain explicit unavailable annotations. Bounded string grammar, no Python evaluation. Paths do not prove execution, folding or source equivalence.");
map("hierarchy-view-query", "model-source-hierarchy", "output-hierarchy-view", "conditional", [field("groups, assignments, port edges and common summary metrics", "selected rows, boundary bundles, conservation ledger, paged groups")], ["web/lib/model-hierarchy.js", "web/lib/model-hierarchy-view.js", "web/lib/model-ir-visualization.js", "web/lib/graph-export.js", "web/lib/evidence-query.js", "bin/deepbom.mjs", "bin/deepbom-mcp.mjs"], ["scripts/check-model-hierarchy.mjs", "scripts/check-model-hierarchy-browser.mjs", "scripts/check-mcp-server.mjs"], "Default Web/CLI graph presentation, human summaries and document overview/detail pages use the same source-bound hierarchy view. Machine-readable operation/storage summaries retain their v1 contract. Local MCP queries use the common hierarchy. Hosted operator queries expose source paths inside existing bounded details; local-only tools are not added to the reviewed hosted contract. Read-only grouping does not mutate Redesign candidates.");
map("model-weight-binding", "model", "weight", "implemented", [field("/tensors_and_storage", "/tensors"), field("/weight_bindings", "/tensors"), field("/model_ir_sha256", "/source")], ["web/lib/weight-ir.js"], ["scripts/check-numerical-ir.mjs"], "Bindings identify serialized storage usage, not trainable parameters. Statistics also require the original payload decoder.");
map("capture-activation", "input-activation", "activation", "conditional", [field("run", "/run"), field("inputs", "/inputs"), field("captures with Model IR value references", "/tensors"), field("requested_value_refs / missing", "/coverage")], ["web/lib/activation-ir.js"], ["scripts/check-numerical-ir.mjs"], "Source identity, run configuration, tensor contracts and counts are checked; execution provenance is not attested. Captured inputs are retained separately from run metadata.");
map("model-activation-binding", "model", "activation", "implemented", [field("/model_ir_sha256", "/source"), field("/program", "/requested_value_refs")], ["web/lib/activation-ir.js"], ["scripts/check-numerical-ir.mjs"], "Requested value references and entry region must resolve to the same model. A static graph does not produce activation values.");
map("metadata-provenance", "input-provenance", "provenance", "conditional", [field("nodes", "/nodes"), field("relationships", "/relationships"), field("original input", "/input_document"), field("declared fields including unmapped fields", "/field_ledger")], ["web/lib/provenance-ir.js", "web/lib/provenance/contracts.js"], ["scripts/check-provenance.mjs"], "Declarations remain DECLARED_UNVERIFIED. Reference consistency is checked; metadata truth and publisher authenticity are not established.");
map("omop-provenance", "input-omop", "provenance", "conditional", [field("CDM_SOURCE / instance_id / release identity", "/nodes"), field("CDM version and source-field coverage", "/profile"), field("cohort / feature / ETL / vocabulary / quality references", "/relationships"), field("mapped and unsupported declared fields", "/field_ledger")], ["web/lib/provenance/omop.js", "web/lib/provenance-ir.js"], ["scripts/check-provenance.mjs"], "OMOP retains clinical meaning. External records are referenced, not copied into clinical tables. Unrecognized fields remain visible; FAIR or OMOP conformance is not certified.");
map("files-provenance", "input-files", "provenance", "conditional", [field("provided file bytes", "/observations"), field("expected SHA-256 / BOM serialNumber, version, bom-ref or SPDX identifiers", "/checks")], ["web/lib/provenance/files.js", "web/lib/provenance/bom-reference.js"], ["scripts/check-provenance.mjs"], "Only supplied-file consistency and supported reference selectors are checked. External BOM truth, software inventory completeness and URL ownership are not verified.");
map("model-provenance-binding", "model", "provenance", "implemented", [field("/artifact", "/source"), field("/model_ir_sha256", "/source")], ["web/lib/provenance-ir.js"], ["scripts/check-provenance.mjs"], "Primary model identity is fixed. Metadata cannot rewrite the artifact or Model IR digest.");
map("runtime-artifact", "input-runtime", "artifact", "conditional", [field("identity-bound provider/device/operation rows", "/overlays")], ["web/lib/artifact-ir/internal/overlays.js"], ["scripts/check-artifact-ir.mjs"], "Coverage depends on the runtime importer and operation mapping. An anticipated compute plan is not observed execution; source eligibility is not actual placement.");
map("conversion-artifact", "input-conversion", "artifact", "conditional", [field("source / target / process / file identity", "/lineage_evidence")], ["web/lib/conversion-receipt.js"], ["scripts/check-artifact-ir.mjs"], "A matching receipt binds a declaration; it does not authenticate the converter or establish numerical equivalence.");

for (const layer of EVIDENCE_IR_LAYERS) {
  const id = `output-${layer.id}`;
  nodes.push(node(id, "output", `${layer.name} JSON`, layer.schema, "Complete member document when materialized; structural and semantic validation remain required.", layer.json_schema));
  map(`${layer.id}-json`, layer.id, id, "implemented", [field("(whole document)", "(whole document)")], [`web/lib/${layer.id === "artifact" ? "artifact-ir" : `${layer.id}-ir`}.js`], ["scripts/check-evidence-ir-family.mjs"], "Preserves the member schema and digest. The family schema selects one member, not a bundle. Optional members are not generated unless requested and supplied.");
}
const auditNames = { summary: "Audit summary", envelope: "Evidence envelope", json: "Full analysis JSON", "json-compact": "Compact analysis JSON", cyclonedx: "CycloneDX", sarif: "SARIF", spdx: "SPDX 2.3", "spdx-3.0.1": "SPDX 3.0.1" };
nodes.push(node("output-conversation-query", "output", "Conversation weight query and plot", "deepbom.evidence_query_result.v1 / SVG", "Bounded query rows and full selected-feature plots share the numerical validators; a digest alone does not validate the recorded calculations."));
map("weight-conversation-query", "weight", "output-conversation-query", "conditional", [field("/source", "artifact identity"), field("/tensors", "validated advanced weight rows / selected plot"), field("/coverage", "inventory and page denominators")], ["web/lib/evidence-query.js", "web/lib/weight-query-visual.js", "web/lib/weight-analysis.js", "web/lib/numerical-ir/weight-math.js"], ["scripts/check-evidence-query.mjs", "scripts/check-weight-analysis.mjs"], "The advanced analysis and original Model IR are required. Validate numerical conservation, references and spectrum summaries before projecting or drawing. The returned page is not the full inventory; no execution or optimization gain is inferred.");
for (const [id, contract] of Object.entries(AUDIT_OUTPUT_CONTRACTS)) nodes.push(node(`output-${id}`, "output", auditNames[id] || id, contract.schema || contract.derived_from || (id === "spdx" || id === "spdx-3.0.1" ? `SPDX-${contract.spec_version}` : id === "cyclonedx" ? `CycloneDX ${contract.spec_version}` : id === "sarif" ? `SARIF ${contract.version}` : contract.stability), "CLI audit output contract; projections differ in completeness."));
nodes.push(
  node("output-numerical-details", "output", "Numerical detail", "deepbom.numerical_details.v1", "Derived distribution bounds, capture coverage and same-model run comparison; not a new IR layer or evidence of task quality.", "https://deepbom.org/schemas/deepbom-numerical-details-v1.schema.json"),
  node("output-model-summary", "output", "Model summary", "deepbom.model_summary.v1", "Operation, block or storage table / Markdown / JSON."),
  node("output-visualization", "output", "Model visualization", "deepbom.model_ir_visualization_manifest.v1", "Deterministic SVG / derivative PNG / caption and document bundle."),
  node("output-tea", "output", "TEA exchange", "Transparency Exchange API", "Proposed external discovery and delivery adapter; not implemented."),
);
map("weight-numerical-details", "weight", "output-numerical-details", "conditional", [field("/tensors", "/weights"), field("/weight_ir_sha256", "/weight_ir_sha256")], ["web/lib/numerical-details.js", "web/lib/numerical-ir/distribution.js", "src/portable_distribution.rs"], ["scripts/check-numerical-details.mjs"], "Exact sign and zero counts where the histogram is available; nearest-rank percentile bounds only. No interpolation into false point estimates.");
map("activation-numerical-details", "activation", "output-numerical-details", "conditional", [field("/inputs", "/activation/tensors"), field("/tensors", "/activation/tensors"), field("/coverage", "/activation/coverage"), field("/run", "/activation/run"), field("/activation_ir_sha256", "/activation_ir_sha256")], ["web/lib/numerical-details.js", "web/lib/numerical-ir/distribution.js", "src/portable_distribution.rs"], ["scripts/check-numerical-details.mjs", "scripts/check-numerical-ir-browser.mjs"], "Captured, missing, unmapped and unrequested values remain distinct. Reference comparison requires the same Model IR and uses exact value references. Distribution change is not a causal or quality conclusion.");
map("model-numerical-details", "model", "output-numerical-details", "conditional", [field("/program", "/activation/flow"), field("/model_ir_sha256", "/source/model_ir_sha256")], ["web/lib/numerical-details.js"], ["scripts/check-numerical-details.mjs"], "Serialized operation ports link to captured values. This is capture coverage on the graph, not an observed runtime execution schedule.");
for (const id of ["json", "json-compact", "envelope", "summary", "cyclonedx", "sarif"]) map(`analysis-${id}`, "analysis", `output-${id}`, "implemented", [field("artifact identity / native analysis / findings / coverage", "export-specific identity, evidence and finding fields")], [id === "cyclonedx" ? "web/lib/public-cyclonedx-export.js" : id === "envelope" ? "web/lib/artifact-evidence-envelope.js" : "bin/deepbom-automation.mjs"], ["scripts/check-cli-automation.mjs"], "Consumes analysis context. Projection is not an invertible conversion and is not proof that every Evidence IR field is exported. SARIF findings retain defect/caution/evidence-gap classification.");
map("artifact-envelope", "artifact", "output-envelope", "conditional", [field("/graph", "graph"), field("/artifact", "identity")], ["web/lib/artifact-evidence-envelope.js"], ["scripts/check-artifact-ir-consumers.mjs"], "Canonical context supplies graph selectors; envelope also consumes analysis findings and format capabilities. Envelope schema is independent of IR schemas.");
map("provenance-cyclonedx", "provenance", "output-cyclonedx", "conditional", [field("/nodes", "components / metadata.component.modelCard.modelParameters.datasets"), field("/relationships", "formulation.workflows / deepbom:provenance:relationships"), field("/field_ledger", "deepbom:provenance:fieldLedger"), field("/checks", "deepbom:provenance:checks"), field("/provenance_ir_sha256", "deepbom:provenance:irSha256")], ["web/lib/provenance/cyclonedx.js"], ["scripts/check-provenance.mjs"], "Requires an identity-matching CycloneDX 1.7 base. Only resolved, kind-compatible relations enter standard references; remaining meaning stays in namespaced properties. No new standard fields.");
map("envelope-spdx", "output-envelope", "output-spdx", "implemented", [field("identity / external_files", "packages[].checksums / relationships"), field("complete envelope", "annotations[].comment.evidence_envelope"), field("observed metadata.license", "licenseDeclared / hasExtractedLicensingInfos")], ["web/lib/spdx-artifact-export.js", "web/lib/spdx-license-declaration.js"], ["scripts/check-spdx-artifact-export.mjs", "scripts/check-artifact-metadata-preservation.mjs"], "SPDX 2.3 file-purpose packages. Full envelope preservation; declared licenses are not legal conclusions. Available in web, widget, CLI and SDKs.");
map("envelope-spdx-3.0.1", "output-envelope", "output-spdx-3.0.1", "implemented", [field("identity / external_files", "software_Package / software_File / verifiedUsing / Relationship"), field("complete envelope", "Annotation.statement.evidence_envelope"), field("observed metadata.license", "hasDeclaredLicense / LicenseExpression / SimpleLicensingText"), field("explicit complete AI package declaration", "conditional ai_AIPackage")], ["web/lib/spdx-30-artifact-export.js", "web/lib/spdx-license-declaration.js"], ["scripts/check-spdx-30-artifact-export.mjs", "scripts/check-spdx-30-semantics.py", "scripts/check-artifact-metadata-preservation.mjs"], "Pinned SPDX 3.0.1 JSON-LD, Core/Software/SimpleLicensing. AI requires release time, typed supplier, download location and package version; missing values are never invented.");
for (const [format, source, target, owners] of [
  ["onnx", "ModelProto/GraphProto metadata, TrainingInfoProto, device configuration and scoped node/function declarations", "metadata.metadata_properties / format_extensions.onnx.serialized_declarations", ["web/onnx.js", "web/lib/onnx-serialized-declarations.js"]],
  ["gguf", "all typed GGUF metadata key/value entries within the header limit", "metadata.metadata_properties", ["web/lib/metadata-model-adapters.js"]],
  ["safetensors", "SafeTensors.__metadata__ string entries", "metadata.metadata_properties", ["web/lib/metadata-model-adapters.js"]],
  ["hdf5", "root/group/dataset attributes", "format_extensions.hdf5_objects.attributes", ["web/lib/hdf5-source.js", "web/lib/hdf5-attributes.js"]],
  ["keras", "selected weight member root/group/dataset attributes", "format_extensions.hdf5_objects.attributes / member_path", ["web/lib/hdf5-source.js", "web/lib/hdf5-attributes.js", "web/lib/safe-source-artifacts.js"]],
]) map(`${format}-serialized-metadata-envelope`, `input-${format}`, "output-envelope", "conditional", [field(source, target)], [...owners,"web/lib/artifact-evidence-envelope.js"], ["scripts/check-artifact-metadata-preservation.mjs", ...(format === "hdf5" || format === "keras" ? ["scripts/check-hdf5-attributes.py"] : [])], "Serialized declarations only. Training graphs are separate from inference cost. Bounded HDF5 datatype/value coverage and omitted values remain explicit.");
map("model-summary", "model", "output-model-summary", "conditional", [field("/program", "rows / deterministic display order"), field("/tensors_and_storage", "storage totals"), field("/program", "entry-region operation MAC totals"), field("/weight_bindings", "bound storage totals")], ["web/lib/model-summary.js","web/lib/portable-contracts.js","src/portable_contracts.rs"], ["scripts/check-model-ir.mjs","scripts/check-portable-contracts.mjs"], "Storage rows are used where no executable graph is serialized. Display order is not an execution schedule; unassessed counts do not become zero.");
map("model-visualization", "model", "output-visualization", "conditional", [field("/program", "architecture and block views"), field("/architecture", "structural groups"), field("/static_runtime", "static-runtime view"), field("/observed_runtime", "observed-runtime view"), field("/model_ir_sha256", "manifest source identity")], ["web/lib/model-ir-visualization.js"], ["scripts/check-model-ir-visualization.mjs"], "Requested views retain explicit unavailable states when evidence is absent. Visual groups are not framework layers or runtime fusion; PNG is a derivative of the canonical SVG.");
map("provenance-tea", "provenance", "output-tea", "proposed", [], ["docs/evidence-ir/TEA_REVIEW.md"], [], "Future delivery of a complete exported document. TEA artifact-file checksum, IR canonical digest and model checksum must remain different identities. No TEA endpoint or client exists in this integration.");

// Native documents are distinct contracts; the artifact-only members above stay unchanged.
const nativeSchema = key => `https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/${key}`;
nodes.push(node("input-native-model", "input", "Local PyTorch / TensorFlow model", "deepbom.native_evidence_input.v1", "Explicit trusted local framework execution. Not accepted by remote static MCP.",nativeSchema("input")));
for (const [id,key,name,contract] of [
  ["native-snapshot","snapshot","Model State Snapshot","deepbom.model_state_snapshot.v1"],
  ["native-model","model","Model IR · native state","deepbom.model_ir.v2"],
  ["native-weight","weight","Weight IR · native state","deepbom.weight_ir.v2"],
  ["native-activation","activation","Activation IR · native state","deepbom.activation_ir.v2"],
  ["training","training","Training IR","deepbom.training_ir.v1"],
]) nodes.push(node(id,id==="native-snapshot"?"context":"ir",name,contract,"Experimental CPU-qualified native adapter contract; exact source binding, no training or quality attestation.",nativeSchema(key)));
nodes.push(node("input-training", "input", "Training observations", "deepbom.training_input.v1", "Explicit PyTorch optimizer hooks, eager GradientTape host observations, Keras callbacks or logger imports.",nativeSchema("training_input")), node("output-deepboard", "output", "DeepBoard and logger projections", "Native evidence exports", "Local read-only evidence viewer; explicit MLflow, TensorBoard and W&B exports."));
const nativeOwner=["src/portable_contracts.rs","web/lib/portable-contracts.js","src/portable_numerics.rs","src/portable_spectrum.rs","src/portable_weight.rs","src/portable_distribution.rs","src/portable_affine.rs","src/portable_pruning.rs","web/lib/numerical-wasm.js","web/lib/native-evidence.js","channels/python/src/deepbom/_native/adapters.py", "channels/python/src/deepbom/_native/core.py", "web/lib/tensor-numerical-integrity.js", "web/lib/numerical-ir/statistics.js", "web/lib/numerical-ir/weight-math.js", "web/lib/weight-analysis.js"], nativeChecks=["scripts/check-native-evidence.mjs","scripts/check-native-training.py"];
map("native-state-snapshot","input-native-model","native-snapshot","preview",[field("copied definition and named state","/tensors")],nativeOwner,nativeChecks,"No fabricated artifact hash; model bytes are optional packaging of a particular state.");
map("snapshot-native-model","native-snapshot","native-model","preview",[field("/definition","/program"),field("/tensors","/storage")],nativeOwner,nativeChecks,"Native module containment is not a measured call graph.");
map("native-state-weight","input-native-model","native-weight","preview",[field("actual copied dense tensor values","/tensors")],nativeOwner,nativeChecks,"Uses the shared scalar/statistics/distribution/matrix engine; unavailable evidence stays explicit.");
map("native-capture-activation","input-training","native-activation","preview",[field("explicit invocation context and captured values","/context"),field("native subject-bound tensors","/tensors")],nativeOwner,nativeChecks,"Caller-declared before-forward state; input identity and runtime observations are not independently attested.");
map("observations-training","input-training","training","preview",[field("ordered immutable event chunks","/chunks"),field("explicit lifecycle","/lifecycle")],["web/lib/native-evidence.js","channels/python/src/deepbom/training/collector.py"],nativeChecks,"Closure is not training completion; optimizer return does not prove a weight update.");
for(const id of ["native-model","native-weight","native-activation","training"]) map(`${id}-deepboard`,id,"output-deepboard","preview",[field("(whole document)","validated read-only projection")],["channels/python/src/deepbom/training/viewer.py","channels/python/src/deepbom/training/board.js","channels/python/src/deepbom/training/integrations.py"],["scripts/check-native-training.py","scripts/check-training-board.mjs"],"No model loading in the viewer; explicit exports contain evidence, not original model state. W&B cloud delivery is not qualified by offline tests.");

nodes.push(node("output-optimization-report","output","Native optimization report","deepbom.optimization_report.v1","Read-only report projection; native module hierarchy, not a complete execution graph.","https://deepbom.org/schemas/deepbom-optimization-report-v1.schema.json"));
nodes.push(node("output-optimization-diff","output","Optimization report diff","deepbom.optimization_diff.v1","Supporting projection, not another IR layer. Canonical field changes from bound Before/After records.","https://deepbom.org/schemas/deepbom-optimization-diff-v1.schema.json"));
const reportChecks=["scripts/check-optimization-report.mjs","scripts/check-optimization-report.py","scripts/check-report-diff-browser.mjs"];
map("native-model-optimization-report","native-model","output-optimization-report","preview",[field("/program","/baseline /candidate nodes and relationships")],["web/lib/native-optimization-report.js","web/lib/native-evidence.js","web/onnx.js","src/portable_cost.rs","src/portable_integer.rs","src/portable_einsum.rs","src/portable_contracts.rs","channels/python/src/deepbom/optimization/report.py","channels/python/src/deepbom/_report_fonts.py"],reportChecks,"Uses before/after native bundles, saved rule receipts and optional shape observations. MACs are mapped contraction subtotals, not latency.");
map("native-state-optimization-report","native-snapshot","output-optimization-report","preview",[field("/tensors","/baseline /candidate storage and exact state counts")],["web/lib/native-optimization-report.js","web/lib/native-evidence.js"],reportChecks,"Shared state and trainable counts; snapshot identities are not standalone artifact file hashes.");
map("optimization-report-diff","output-optimization-report","output-optimization-diff","preview",[field("/comparison /baseline /candidate /changes","/entries /fields /rules")],["web/lib/native-optimization-diff.js","src/portable_contracts.rs","web/lib/portable-contracts.js","channels/python/src/deepbom/optimization/_report_diff.py","channels/python/src/deepbom/optimization/report.py","channels/python/src/deepbom/_report_fonts.py"],reportChecks,"Same common verdicts and field changes feed HTML/PDF. No inferred renames, numerical recomputation or remote Python execution.");
nodes.push(node("output-optimization-report-access","output","Saved optimization report access","deepbom.optimization_report_query.v1 / deepbom.optimization_report_export.v1","Web and local CLI/MCP only; hosted remote tools unchanged.","https://deepbom.org/schemas/deepbom-optimization-report-access-v1.schema.json"));
nodes.push(node("output-development-analysis","output","Development inspection, correspondence and bounded queries","deepbom.native_inspection.v1 / deepbom.analysis_facts.v1 / deepbom.optimization_report_query.v2 / deepbom.transformation_correspondence.v1 / deepbom.mapped_model_comparison.v1","Optional supporting projections. Explicit many-to-many identity correspondence is separate from equivalence. No new IR family or hosted execution capability.","https://deepbom.org/schemas/deepbom-development-analysis-v1.schema.json"));
map("development-analysis","output-optimization-report","output-development-analysis","preview",[field("validated native/artifact Model IR and report","bound query facts, conditions, validation and explicit correspondence")],["web/lib/analysis-facts.js","web/lib/native-inspection.js","web/lib/transformation-correspondence.js","web/lib/optimization-report-access.js","channels/python/src/deepbom/inspection.py"],["scripts/check-development-analysis.mjs","scripts/check-native-monitor-inspection.py"],"Uses existing Model/Snapshot/Weight/Activation/Training contracts and common calculation owners; unknown values remain unknown. Correspondence documents require both source and target Model IR and preserve unresolved dependencies.");
map("optimization-report-access","output-optimization-report","output-optimization-report-access","preview",[field("validated report JSON + canonical report digest","paged subject evidence / complete file resource")],["web/lib/optimization-report-access.js","web/lib/optimization-report-validator.js","web/lib/optimization-report-html.js","web/lib/optimization-report-page.js","web/workers/optimization-report-worker.js","bin/optimization-report.mjs","bin/deepbom-mcp.mjs","channels/python/src/deepbom/optimization/render.py"],["scripts/generate-optimization-report-validator.mjs","scripts/check-optimization-report-channels.mjs","scripts/check-mcp-server.mjs"],"Common schema/digest/quantity and tensor-correspondence checks; no model execution. Distribution claims cannot be independently recomputed without their source statistics. Browser PDF is print-to-PDF; local PDF requires matching Python report extra. MCP files are embedded resources subject to host and size limits.");

// Explorer is a consumer projection of the same numerical evidence, not a new IR.
nodes.push(node("weight-analysis", "context", "Advanced weight analysis", "deepbom.weight_analysis.v1", "Budgeted computations linked to Weight IR and Model IR; a supporting analysis document.", "https://deepbom.org/schemas/deepbom-weight-analysis-v1.schema.json"));
map("weight-advanced-analysis", "weight", "weight-analysis", "conditional", [field("/tensors", "/tensors"), field("/source", "/source"), field("/weight_ir_sha256", "/weight_ir_sha256")],
  ["web/lib/weight-analysis.js", "web/lib/numerical-ir/weight-contracts.js", "web/lib/numerical-ir/weight-math.js", "src/portable_weight.rs", "src/portable_affine.rs", "src/portable_pruning.rs"], ["scripts/check-weight-analysis.mjs"],
  "Requires the same source payload and Model IR bindings; unsupported decoding, axes and exhausted budgets remain explicit. This does not execute the model.");
nodes.push(node("output-operator-weight-view", "output", "Explorer weight evidence", "Model/Weight IR consumer projection", "Primary-region operation selection by Model IR binding; no independent histogram or rank computation."));
for (const [from, source] of [["model", "/program /weight_bindings"], ["weight", "/tensors /source /weight_ir_sha256"], ["weight-analysis", "/tensors /source /weight_analysis_sha256"]]) {
  map(`${from}-operator-weight-view`, from, "output-operator-weight-view", "conditional", source.split(" ").map(path => field(path, "operation-bound evidence cards")),
    ["web/lib/operator-weight-evidence.js", "web/lib/weight-hist.js", "web/lib/app-graph-workspace.js", "web/workers/static-audit-worker.js"],
    ["scripts/check-operator-weight-evidence.mjs", "scripts/check-operator-weight-browser.mjs", "scripts/check-artifact-ir-consumers.mjs"],
    "Original bytes are hash checked. Stored-code distributions and dequantized advanced features retain separate representations and explicit budgets. No inferred trainability or measured performance; the legacy WASM histogram path is retired.");
}

// Additive Snapshot/workflow contracts; historical member schemas are unchanged.
const workflowSchema="https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json";
for(const [id,kind,name,contract,definition] of [
  ["snapshot-ir","ir","Snapshot IR","deepbom.snapshot_ir.v1","snapshot"],
  ["typed-provenance","ir","Typed Provenance IR","deepbom.provenance_ir.v2","provenance"],
  ["workflow-request","input","Evidence workflow request","deepbom.evidence_workflow_request.v1","request"],
  ["input-omop-snapshot","input","OMOP dataset snapshot connection","deepbom.omop_snapshot_input.v1","omop_input"],
  ["input-state-manifest","input","Dataset or configuration manifest","deepbom.dataset_release_input.v1 / deepbom.configuration_input.v1","manifest"],
  ["workflow-result","output","Evidence workflow result","deepbom.evidence_workflow_result.v1","result"],
  ["evaluation-protocol","context","Evaluation protocol","deepbom.evaluation_protocol.v1","protocol"],
  ["evaluation-record","context","External evaluation record","deepbom.evaluation_record.v1","evaluation"],
  ["change-review","context","Model change review","deepbom.change_review.v1","review"],
  ["deployment-context","context","Deployment declarations","deepbom.deployment_context.v1","deployment"],
])nodes.push(node(id,kind,name,contract,"Typed subject and exact scope; document identity is not authenticity or clinical approval.",workflowSchema+"#/$defs/"+definition));
const workflowChecks=["scripts/check-evidence-workflow.mjs","scripts/check-evidence-workflow-channels.mjs"];
nodes.push(node("input-quality-observation","input","Explicit prediction / target samples","Native dense tensor transport","Explicit sample identities and metric options; no automatic patient aggregation."));
nodes.push(node("metric-configuration","context","Metric calculation configuration","deepbom.metric_configuration.v1 / deepbom.metric_configuration.v2","v1 identifies the external TorchMetrics adapter; v2 identifies the built-in WASM method and asset digest.","https://deepbom.org/schemas/deepbom-development-analysis-v1.schema.json"));
map("builtin-quality-metric","input-quality-observation","metric-configuration","preview",[field("prediction, target, sample IDs and options","configuration identity and measured observation")],["src/portable_metrics.rs","web/lib/builtin-metrics.js","web/lib/metric-evidence.js","channels/python/src/deepbom/metrics.py"],["scripts/check-builtin-metrics.py"],"Built-in CPU SSIM and Generalized Dice. Explicit per-sample means, missing policy and distinct binary64 method; no task-quality inference from static artifacts.");
map("quality-observation-evaluation","metric-configuration","evaluation-record","preview",[field("observation plus explicit protocol/model/data/run references","validated Evaluation Record")],["channels/python/src/deepbom/metrics.py","web/lib/evidence-context.js","web/lib/evidence-workflow.js"],["scripts/check-builtin-metrics.py","scripts/check-automatic-integrations.py"],"Preserves Evaluation v1 externally_reported import meaning. Validator verifies the record binding and does not rerun the metric.");
nodes.push(node("training-analysis-bindings","context","Managed analysis result bindings","deepbom.analysis_bindings.v1","Supporting completion index. Training history is immutable; late results are separately bound, not inserted after its terminal event."));
map("managed-training-analysis","training","training-analysis-bindings","preview",[field("/run_id","/run_id"),field("/segment_id","/segment_id")],["channels/python/src/deepbom/_ownership.py","channels/python/src/deepbom/training/_persistence.py","channels/python/src/deepbom/training/recovery.py","channels/python/src/deepbom/training/session.py","channels/python/src/deepbom/training/managed.py","channels/python/src/deepbom/jobs.py","channels/python/src/deepbom/_process.py","channels/python/src/deepbom/_process_exec.py","channels/python/src/deepbom/_native/session.py","web/lib/training-analysis-bindings.js"],["scripts/check-managed-analysis.py","scripts/check-training-recovery.py"],"Monitor owns the Linux CPU process lifetime and admission. Synchronous record_snapshot still returns a completed snapshot identity. Explicit recovery validates persisted Training intents and immutable same-producer requests, preserving late evidence without resuming training. Queue reservation is not a total RSS guarantee.");
map("managed-analysis-projection","training-analysis-bindings","output-deepboard","preview",[field("validated completion index and evidence objects","DeepBoard selection and explicit tracker artifact exports")],["web/lib/training-analysis-bindings.js","channels/python/src/deepbom/training/integrations.py","channels/python/src/deepbom/training/board.js"],["scripts/check-managed-analysis.py","scripts/check-training-board-scale.py"],"Completed result references are validated against their snapshot and run. No late-event rewrite or implicit external upload.");
for(const [from,to,owner] of [
  ["native-snapshot","snapshot-ir","web/lib/snapshot-ir.js"],
  ["workflow-request","snapshot-ir","web/lib/snapshot-ir.js"],
  ["input-state-manifest","snapshot-ir","web/lib/snapshot-ir.js"],
  ["snapshot-ir","typed-provenance","web/lib/provenance-v2.js"],
  ["input-omop-snapshot","typed-provenance","web/lib/evidence-workflow-omop.js"],
  ["workflow-request","evaluation-protocol","web/lib/evaluation-evidence.js"],
  ["workflow-request","evaluation-record","web/lib/evaluation-evidence.js"],
  ["evaluation-protocol","change-review","web/lib/change-review.js"],
  ["evaluation-record","change-review","web/lib/change-review.js"],
  ["workflow-request","deployment-context","web/lib/deployment-evidence.js"],
  ...["snapshot-ir","typed-provenance","change-review","deployment-context","training","native-model","native-weight","native-activation"].map(from=>[from,"workflow-result","web/lib/evidence-workflow.js"]),
])map(`${from}-${to}`,from,to,"conditional",[field(({"snapshot-ir":"/contents","typed-provenance":"/input","training":"/chunks","native-model":"/program","native-weight":"/tensors","native-activation":"/tensors"})[from]||"typed source references and supplied documents",({"snapshot-ir":"/contents","typed-provenance":"/input"})[to]||"validated common evidence context / operation result")],[owner,"web/lib/evidence-context.js"],workflowChecks,"Source records and bytes are distinct. Missing references stay unresolved; supplied contradictions fail. Recorded measurements are not recomputed from patient data. Original native snapshot digests are preserved.");
map("workflow-channels","workflow-request","workflow-result","conditional",[field("request + explicit local files","same core result and paginated checks")],["bin/evidence-workflow.mjs","bin/deepbom-mcp.mjs","sdk/index.mjs","channels/python/src/deepbom/api.py","web/lib/evidence-workflow-worker.js","web/lib/evidence-workflow-page.js","web/lib/evidence-workflow-report.js"],workflowChecks,"Web/CLI/SDK/local MCP share the engine. Hosted ChatGPT/Claude provide continuation guidance; remote tools do not run arbitrary evaluation requests or fetch local files.");
map("workflow-standard-projection","workflow-result","output-cyclonedx","conditional",[field("serialized evidence result","CycloneDX file identity + explicit loss ledger")],["web/lib/evidence-standard-projection.js"],workflowChecks,"Companion document inventory only. Snapshot/evaluation semantics remain in the source JSON; does not introduce regulatory or clinical assertions into CycloneDX.");
map("workflow-spdx-projection","workflow-result","output-spdx","conditional",[field("serialized evidence result","SPDX FILE-purpose package + explicit loss ledger")],["web/lib/evidence-standard-projection.js","web/lib/spdx-artifact-export.js"],workflowChecks,"Companion evidence-file inventory. Extract the wrapper's document for standards consumers; retain the original source JSON.");
nodes.push(node("output-evidence-report","output","Evidence review HTML / PDF","deepbom.evidence_report_view.v1","Renders validated common checks; HTML/PDF do not recalculate criteria."));
map("workflow-report","workflow-result","output-evidence-report","conditional",[field("validated checks / exact deltas / source documents","monochrome report")],["web/lib/evidence-workflow-report.js","channels/python/src/deepbom/evidence_render.py","channels/python/src/deepbom/_report_fonts.py"],workflowChecks,"HTML in Web and CLI; browser print or matching Python report extra for PDF.");
map("workflow-loggers","workflow-result","output-deepboard","conditional",[field("whole result / already-calculated values","MLflow/W&B artifact / TensorBoard scalar projection")],["channels/python/src/deepbom/evidence.py"],["scripts/check-evidence-workflow-python.py"],"Complete source JSON retained. Explicit MLflow run or W&B run required; TensorBoard step zero means one review, not training time. No cloud W&B qualification is implied.");

// Do not mutate shared owner/check arrays used by several mapping definitions.
for (const row of rows) {
  if (row.implementation.some(path => ["web/lib/native-evidence.js", "web/lib/evidence-context.js"].includes(path))) {
    row.implementation = [...new Set([...row.implementation, "web/lib/evidence-identity.js", "src/portable_evidence.rs", "src/portable_identity.rs", "src/portable_native.rs", "src/portable_workflow.rs", "src/portable_decimal.rs", "web/lib/report-utils.js", "web/lib/exact-rational.js", "src/portable_contracts.rs"])];
    row.checks = [...new Set([...row.checks, "scripts/check-portable-shapes.mjs", "scripts/check-portable-evidence.mjs", "scripts/check-wasm-owner-migration.mjs", "scripts/check-python-common-identity.py"])];
  }
}

// Decoder/algorithm owners are source-pinned alongside their host adapters.
for (const row of rows) {
  if (["onnx-artifact", "coreml-artifact", "graphdef-artifact", "savedmodel-artifact"].includes(row.id)) {
    row.implementation.push("src/portable_protobuf.rs", "web/lib/portable-protobuf.js");
  }
  if (["onnx-artifact", "coreml-artifact", "executorch-artifact"].includes(row.id)) {
    row.implementation.push("web/lib/guarded-integer-expression.js", "src/portable_integer.rs");
  }
  if (row.id === "onnx-artifact") {
    row.implementation.push("src/portable_onnx_type.rs", "src/portable_cost.rs", "src/portable_einsum.rs", "src/portable_contracts.rs", "src/portable_graph.rs", "src/portable_shape.rs", "web/lib/onnx-type-proto.js", "web/lib/onnx-shape-inference.js", "web/lib/onnx-dimension-expression.js", "web/lib/portable-contracts.js");
    row.checks.push("scripts/check-portable-contracts.mjs", "scripts/check-portable-shapes.mjs", "scripts/check-onnx-operation-cost.mjs", "scripts/check-onnx-invalid-cost-propagation.mjs");
    row.implementation.push("src/portable_onnx_node.rs");
  }
}

export function compatibilityDefinition() {
  return {
    schema: "deepbom.evidence_compatibility_catalog.v1", catalog_version: CATALOG_VERSION, status: "draft",
    baseline: "Canonical Provenance IR; current Evidence IR members only. Retired identifiers are not aliases.",
    scope: "Core input-to-IR crosswalk and principal evidence exports. Field groups are navigation aids, not an exhaustive native-format field inventory or a claim of round-trip equivalence. Auxiliary CLI commands and runtime-specific profile fields are outside this catalog.",
    validation_boundary: "Implementation and regression-check references are traceability links, not test execution receipts or external certification. Artifact-specific coverage is reported in the resulting IR.",
    version_policy: "Catalog, member schema, calculation method and engine versions are independent. Preserve snapshots; update the catalog version whenever its pinned definitions change.",
    nodes, mappings: rows,
  };
}

// Portable metric/type/member semantics are shared across every Artifact/Model IR path.
for (const row of rows) {
  if (row.to === "artifact" || row.to === "model" || row.id === "capture-activation") {
    row.implementation.push("src/portable_ir.rs");
    row.checks.push("scripts/check-wasm-ir-semantics.mjs");
  }
  if (row.id === "coreml-artifact") row.implementation.push("src/portable_coreml.rs");
}

// Family admission and ONNX numerical semantics have one portable owner.
for (const row of rows) {
  if (row.to === "artifact") row.implementation.push("src/portable_artifact_validation.rs");
  if (row.to === "model") row.implementation.push("src/portable_model_validation.rs");
  if (row.id === "onnx-artifact") {
    row.implementation.push("src/portable_onnx_semantics.rs", "src/portable_onnx_ml.rs", "src/portable_onnx_ml_tree.rs", "src/portable_onnx_tfidf.rs");
    row.checks.push("scripts/check-wasm-onnx-semantics.mjs");
  }
}

// Artifact calculations must preserve exact moments and incomplete cost scopes.
for (const row of rows) {
  if (["onnx-artifact", "gguf-artifact", "safetensors-artifact"].includes(row.id)) {
    row.checks = [...new Set([...row.checks, "scripts/check-artifact-calculation-boundaries.mjs"])];
    const owners = row.id === "onnx-artifact"
      ? ["web/lib/onnx-operation-cost.js", "web/lib/onnx-runtime-shape-binding.js", "web/lib/dynamic-shape-cost.js"]
      : ["web/lib/tensor-numerical-integrity.js", "web/lib/numerical-ir/exact-moments.js"];
    row.implementation = [...new Set([...row.implementation, ...owners])];
  }
}

// Explicitly qualified de facto producer/runtime contracts; no name-only support.
for (const row of rows) {
  if (row.id === "onnx-artifact") {
    row.implementation.push("src/portable_onnx_ort.rs", "web/lib/onnx-extended-shape-inference.js", "web/lib/report-conformance-onnx.js");
    row.checks.push("scripts/check-onnx-contrib-cost.mjs");
  }
  if (row.id === "safetensors-artifact") {
    row.implementation.push("web/lib/bitsandbytes-quantization-contract.js", "web/lib/safetensors-quantization-contract.js", "web/lib/report-conformance-serialized-containers.js");
    row.checks.push("scripts/check-bitsandbytes-quantization.mjs");
  }
  row.implementation = [...new Set(row.implementation)];
  row.checks = [...new Set(row.checks)];
}

// Native declarations are identity-bound additions, not inferred artifact facts.
nodes.push(node('input-bom-declaration','input','BOM declaration input','deepbom.bom_input.v1','Version-specific native fields plus artifact SHA-256, optional artifact-set SHA-256 and source.','https://deepbom.org/schemas/deepbom-bom-input-v1.schema.json'));
for(const output of ['cyclonedx','spdx','spdx-3.0.1'])map(`bom-input-${output}`,'input-bom-declaration',`output-${output}`,'conditional',[field('subject / document / source','native standard fields + DECLARED_UNVERIFIED import receipt')],['web/lib/bom-input.js','web/lib/bom-input-semantics.js'],['scripts/check-bom-input.mjs'],'Workspace, CLI and SDK standalone BOM exports. Official schema and bounded reference/cardinality checks; existing observations and identities cannot be overwritten. Imported claims are not independently verified.');

// Merge existing product inventories without inferring runtime dependencies.
nodes.push(node('input-product-bom','input','Product CycloneDX BOM','CycloneDX JSON 1.4 / 1.5 / 1.6 / 1.7','Caller-supplied inventory and claims; shape/reference checks do not establish truth.'));
map('product-bom-integration','input-product-bom','output-cyclonedx','conditional',[field('existing inventory + analyzed model BOM','components[] + remapped references + source BOM preservation'),field('explicit relationship selection','optional declared product dependency')],['web/lib/bom-integration.js'],['scripts/check-bom-integration.mjs','scripts/check-bom-integration-mcp.mjs'],'Web, CLI, SDK and MCP. Output CycloneDX 1.7; preserve source model JSON and mirror model-card extension properties for consumer compatibility. Signed inputs, duplicate model hashes and conflicting declarations fail closed. No automatic server upload.');

for(const target of ['output-cyclonedx','output-spdx','output-spdx-3.0.1'])map(`analysis-bom-variants-${target}`,'analysis',target,'implemented',[field('native artifact inventory and declarations','Standard: native fields only'),field('complete unfiltered analysis JSON and source evidence','Extended: lossless gzip+base64 blocks in standard-permitted properties or annotations')],['web/lib/bom-variants.js','scripts/model-evidence-variants.mjs','scripts/model-evidence-full.mjs'],['scripts/check-bom-variants.mjs'],'Both variants retain the selected native standard. Extended preserves all produced JSON fields; unperformed inspections remain unassessed. Published collection recovery verifies original receipt hashes. No model weights or invented AI-profile declarations.');
