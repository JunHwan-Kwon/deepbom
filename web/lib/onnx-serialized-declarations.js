import { sha256BytesHex } from './sha256-sync.js';

// Preserve parsed declarations without embedding weight payloads in BOMs. Byte
// arrays are bound by length and hash; decoded scalars retain exact special values.
export function serializeOnnxDeclaration(value) {
  if (value instanceof Uint8Array) return { representation: 'serialized_bytes_sha256', byte_length: value.byteLength, sha256: sha256BytesHex(value) };
  if (typeof value === 'bigint') return { representation: 'integer_decimal', value: value.toString() };
  if (typeof value === 'number' && (!Number.isFinite(value) || Object.is(value, -0))) return { representation: 'float_text', value: Object.is(value, -0) ? '-0' : String(value) };
  if (value instanceof Map) return [...value].map(([name, declaration]) => ({name, declaration:serializeOnnxDeclaration(declaration)}));
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return Array.from(value, serializeOnnxDeclaration);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, serializeOnnxDeclaration(item)]));
  return value;
}

export function buildOnnxSerializedDeclarations(model, scopes) {
  const declarations = [];
  for (const {scope, graph} of scopes) {
    if (graph.docString || graph.metadataProps?.length) declarations.push({scope, kind:'graph', name:graph.name, doc_string:graph.docString, metadata_properties:graph.metadataProps});
    graph.nodes.forEach((node, index) => {
      if (node.docString || node.metadataProps.length || node.deviceConfigurations?.length) declarations.push({scope:`${scope}/node:${index}`, kind:'node', name:node.name, doc_string:node.docString, metadata_properties:node.metadataProps, device_configurations:node.deviceConfigurations});
    });
  }
  model.functions.forEach((fn, index) => {
    const scope = `function:${index}`;
    if (fn.docString || fn.metadataProps.length) declarations.push({scope, kind:'function', name:fn.name, domain:fn.domain, overload:fn.overload, doc_string:fn.docString, metadata_properties:fn.metadataProps});
    fn.nodes.forEach((node, index) => {
      if (node.docString || node.metadataProps.length || node.deviceConfigurations?.length) declarations.push({scope:`${scope}/node:${index}`, kind:'node', name:node.name, doc_string:node.docString, metadata_properties:node.metadataProps, device_configurations:node.deviceConfigurations});
    });
  });
  return serializeOnnxDeclaration({
    schema:'deepbom.onnx_serialized_declarations.v1', evidence_class:'OBSERVED',
    status:'assessed', scopes:declarations,
    training_info:model.trainingInfo.map((info,index) => ({scope:`ModelProto.training_info[${index}]`, ...info})),
    device_configurations:model.deviceConfigurations,
    boundary:'Serialized graph, documentation, metadata, bindings and device declarations. Training graphs are excluded from inference MAC totals. Training execution, data provenance and actual device placement are not established. Tensor byte payloads are represented by their exact byte length and SHA-256, not copied into this declaration inventory.',
  });
}
