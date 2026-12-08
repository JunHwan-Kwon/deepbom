// Names describe a serialized namespace, not an executable graph.
export function serializedStructureEvidence(config, tensors = []) {
  const groups = new Map(), dtypes = new Map(), identities = new Set(), issues = [];
  let elements = 0n, bytes = 0n;
  for (const tensor of tensors) {
    const name = String(tensor.name ?? ""), shard = tensor.shard_path ?? null;
    const identity = JSON.stringify([shard, name]);
    if (identities.has(identity)) issues.push({ code: "duplicate_tensor_identity", name, shard_path: shard });
    identities.add(identity);
    const shapeValid = Array.isArray(tensor.shape) && tensor.shape.every(n => Number.isSafeInteger(n) && n >= 0);
    const sizeValid = Number.isSafeInteger(tensor.byte_length) && tensor.byte_length >= 0;
    if (!shapeValid || !sizeValid) issues.push({ code: "invalid_tensor_shape_or_byte_length", name, shard_path: shard });
    const count = shapeValid ? tensor.shape.reduce((n, d) => n * BigInt(d), 1n) : 0n;
    const size = sizeValid ? BigInt(tensor.byte_length) : 0n;
    elements += count; bytes += size;
    const prefix = name.includes(".") ? name.slice(0, name.lastIndexOf(".")) : "";
    const key = JSON.stringify([shard, prefix]);
    if (!groups.has(key)) groups.set(key, { shard_path: shard, name_prefix: prefix, tensor_count: 0, elements: 0n, bytes: 0n });
    const group = groups.get(key); group.tensor_count++; group.elements += count; group.bytes += size;
    const dtype = String(tensor.dtype ?? "unknown");
    if (!dtypes.has(dtype)) dtypes.set(dtype, { dtype, tensor_count: 0, elements: 0n, bytes: 0n });
    const dt = dtypes.get(dtype); dt.tensor_count++; dt.elements += count; dt.bytes += size;
  }
  const finish = ({ elements, bytes, ...row }) => ({ ...row, serialized_elements_decimal: String(elements), storage_bytes_decimal: String(bytes) });
  return {
    schema: "deepbom.serialized_structure_observation.v1",
    status: issues.length ? "observed_with_issues" : "observed",
    evidence_class: "OBSERVED/DERIVED_FROM_SERIALIZED_TENSORS",
    tensor_count: tensors.length,
    serialized_elements_decimal: String(elements), storage_bytes_decimal: String(bytes),
    dtype_inventory: [...dtypes.values()].map(finish).sort((a, b) => a.dtype.localeCompare(b.dtype)),
    name_groups: [...groups.values()].map(finish),
    configuration: config == null ? null : structuredClone(config),
    configuration_evidence_class: "DECLARED_UNVERIFIED", issues,
    tensor_record_binding: "Every input tensor retains its name, shard_path, dtype, shape and byte range in analysis.tensors. Name groups do not infer operators or connectivity.",
    boundary: "All supplied tensors and configuration fields are observed independently of the architecture registry. Stored elements are not necessarily trainable parameters. Execution order, operator semantics and compute costs require a graph or a source-bound architecture rule.",
  };
}

export function quantizationObservation(config, tensors = [], sidecars = {}) {
  const declarations = [];
  function visit(value, pointer, source) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return;
    for (const [key, child] of Object.entries(value)) {
      const escaped = key.replaceAll("~", "~0").replaceAll("/", "~1");
      const at = `${pointer}/${escaped}`;
      if (["quantization_config", "quant_config", "quantize_config", "compression_config"].includes(key)) {
        declarations.push({ path: `${source}#${at}`, value: structuredClone(child), evidence_class: "DECLARED_UNVERIFIED" });
      } else if (child && typeof child === "object" && !Array.isArray(child)) visit(child, at, source);
    }
  }
  visit(config, "", "config.json");
  for (const [key, sidecar] of Object.entries(sidecars)) {
    if (["quant_config", "quantize_config", "quantization_config"].includes(key) && sidecar?.document != null) {
      declarations.push({ path: sidecar.path || `${key}.json`, value: structuredClone(sidecar.document), evidence_class: "DECLARED_UNVERIFIED" });
    }
  }
  const candidates = tensors.filter(t => /(?:scale|zero|qweight|qzeros|g_idx|quant|amax|absmax|blocks)/i.test(t.name || ""))
    .map(t => ({ name: t.name, shard_path: t.shard_path ?? null, dtype: t.dtype, shape: [...t.shape], byte_length: t.byte_length,
      evidence_class: "OBSERVED_NAME_PATTERN_CANDIDATE", semantic_role_verified: false }));
  return {
    schema: "deepbom.quantization_observation.v1", status: "recorded",
    raw_declarations: declarations, declaration_count: declarations.length, candidate_tensors: candidates,
    observed_dtypes: [...new Set(tensors.map(t => t.dtype))].sort(),
    boundary: "Declarations are preserved without field filtering, including unknown methods and nested configurations. Candidate names do not establish scale ownership, packing or dequantization semantics. Complete tensor descriptors remain in analysis.tensors.",
  };
}
