import {parseStrictJson} from './strict-json.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
import {validateBomSemantics} from './bom-input-semantics.js';
import {CDX_REFERENCE_GRAMMAR as grammar} from './bom-validators/cdx-references.js';

export const BOM_MERGE_LIMIT = 8 * 1024 * 1024;
export const BOM_MERGE_OUTPUT_LIMIT = 32 * 1024 * 1024;
export const BOM_MERGE_VERSIONS = ['1.4', '1.5', '1.6', '1.7'];
const SOURCE_PROPERTY = 'deepbom:integration:sourceBom';
const RECEIPT_PROPERTY = 'deepbom:integration:receipt';
const validators = {
  '1.4': () => import('./bom-validators/cyclonedx-1.4.js'),
  '1.5': () => import('./bom-validators/cyclonedx-1.5.js'),
  '1.6': () => import('./bom-validators/cyclonedx-1.6.js'),
  '1.7': () => import('./bom-validators/cyclonedx-1.7.js'),
};
const fail = message => { throw new Error('BOM integration: ' + message); };
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const bytes = value => new TextEncoder().encode(value).length;
const digest = value => sha256TextHex(canonicalJson(value));

function bounded(value, limit) {
  let nodes = 0;
  const seen = new Set();
  function visit(v, depth) {
    if (++nodes > 250000 || depth > 64) fail('JSON exceeds the node/depth limit');
    if (typeof v === 'number' && (!Number.isFinite(v) || (Number.isInteger(v) && !Number.isSafeInteger(v)))) fail('unsafe JSON number');
    if (['undefined', 'function', 'symbol', 'bigint'].includes(typeof v)) fail('only JSON values are accepted');
    if (!v || typeof v !== 'object') return;
    if (seen.has(v)) fail('cyclic JSON');
    seen.add(v);
    for (const [key, child] of Object.entries(v)) {
      if (['__proto__', 'prototype', 'constructor'].includes(key)) fail('reserved JSON key');
      visit(child, depth + 1);
    }
    seen.delete(v);
  }
  visit(value, 0);
  if (bytes(JSON.stringify(value)) > limit) fail('document exceeds the ' + limit / 1048576 + ' MiB limit');
}
function walk(value, visit) {
  if (!value || typeof value !== 'object') return;
  if (Array.isArray(value)) { value.forEach(v => walk(v, visit)); return; }
  visit(value);
  Object.values(value).forEach(v => walk(v, visit));
}
async function validate(document, limit = BOM_MERGE_LIMIT) {
  bounded(document, limit);
  if (!object(document) || document.bomFormat !== 'CycloneDX' || !validators[document.specVersion]) fail('use CycloneDX JSON 1.4, 1.5, 1.6 or 1.7');
  const {default: check} = await validators[document.specVersion]();
  if (!check(document)) fail('official ' + document.specVersion + ' schema: ' + JSON.stringify(check.errors?.slice(0, 4)).slice(0, 1800));
  validateBomSemantics(document, 'cyclonedx-' + document.specVersion);
  return document;
}
export async function parseIntegrationBom(source) {
  if (typeof source === 'string') {
    if (bytes(source) > BOM_MERGE_LIMIT) fail('input exceeds 8 MiB');
    source = parseStrictJson(source, 'CycloneDX BOM');
  }
  await validate(source);
  return structuredClone(source);
}
function unsigned(document) {
  walk(document, node => {
    if (Object.hasOwn(node, 'signature')) fail('signed BOMs cannot be modified; supply an unsigned copy and sign the merged result separately');
  });
}
function references(value, rule, replace, parent, key, depth = 0) {
  if (!rule || depth > 128) return;
  if (rule.link && typeof value === 'string') parent[key] = replace(value);
  if (rule.ref) references(value, grammar.definitions[rule.ref], replace, parent, key, depth + 1);
  if (rule.items && Array.isArray(value)) value.forEach((v, i) => references(v, rule.items, replace, value, i, depth + 1));
  if (object(value)) for (const [name, child] of Object.entries(rule.properties || {})) {
    if (Object.hasOwn(value, name)) references(value[name], child, replace, value, name, depth + 1);
  }
  for (const branch of rule.branches || []) references(value, branch, replace, parent, key, depth + 1);
}
function namespace(document, prefix, occupied) {
  const mapping = new Map();
  walk(document, node => {
    const old = node['bom-ref'];
    if (!old) return;
    let next = prefix + ':' + sha256TextHex(old);
    while (occupied.has(next)) next += ':next';
    occupied.add(next); mapping.set(old, next);
  });
  references(document, grammar.root, ref => mapping.get(ref) || ref);
  walk(document, node => {
    if (node['bom-ref']) node['bom-ref'] = mapping.get(node['bom-ref']);
    if (Array.isArray(node.dependencies)) for (const dep of node.dependencies) {
      if (dep.ref) dep.ref = mapping.get(dep.ref) || dep.ref;
      for (const key of ['dependsOn', 'provides']) if (dep[key]) dep[key] = dep[key].map(ref => mapping.get(ref) || ref);
    }
  });
  return Object.fromEntries(mapping);
}
function append(target, source, pointer) {
  if (target === undefined) return structuredClone(source);
  if (Array.isArray(target) && Array.isArray(source)) {
    const known = new Set(target.map(canonicalJson));
    for (const row of source) if (!known.has(canonicalJson(row))) { target.push(row); known.add(canonicalJson(row)); }
    return target;
  }
  if (object(target) && object(source)) {
    for (const [key, value] of Object.entries(source)) target[key] = append(target[key], value, pointer + '/' + key);
    return target;
  }
  if (canonicalJson(target) !== canonicalJson(source)) fail('conflicting document declarations at ' + pointer);
  return target;
}
function toolsObject(tools) {
  if (!Array.isArray(tools)) return tools || {};
  return {components: tools.map(tool => ({
    type: 'application', name: tool.name || 'Unspecified BOM tool',
    ...(tool.version ? {version: tool.version} : {}),
    ...(tool.vendor ? {manufacturer: {name: tool.vendor}} : {}),
    ...(tool.hashes ? {hashes: tool.hashes} : {}),
    ...(tool.externalReferences ? {externalReferences: tool.externalReferences} : {}),
    properties: [{name: 'deepbom:integration:originalTool', value: canonicalJson(tool)}],
  }))};
}
function uuid(value) {
  const hex = digest(value);
  return 'urn:uuid:' + hex.slice(0, 8) + '-' + hex.slice(8, 12) + '-4' + hex.slice(13, 16) + '-8' + hex.slice(17, 20) + '-' + hex.slice(20, 32);
}

// Both documents are evidence supplied by the caller. A merge verifies shape and
// identity conservation, not the truth or producer authenticity of either BOM.
export async function mergeModelBom(baseSource, modelSource, {relationship = 'inventory', generatedAt = new Date().toISOString()} = {}) {
  if (!['inventory', 'dependency'].includes(relationship)) fail('relationship must be inventory or dependency');
  if (!Number.isFinite(Date.parse(generatedAt))) fail('invalid generation timestamp');
  const base = await parseIntegrationBom(baseSource), model = await parseIntegrationBom(modelSource);
  unsigned(base); unsigned(model);
  const subject = model.metadata?.component;
  if (subject?.type !== 'machine-learning-model' || !subject['bom-ref']) fail('model BOM requires a machine-learning-model metadata.component with bom-ref');
  const hashes = (subject.hashes || []).filter(h => h.alg === 'SHA-256');
  if (hashes.length !== 1 || !/^[a-fA-F0-9]{64}$/.test(hashes[0].content)) fail('model component requires exactly one SHA-256');
  const artifactSha256 = hashes[0].content.toLowerCase();
  walk(base, row => {
    if (row.type && row.hashes?.some(h => h.alg === 'SHA-256' && h.content.toLowerCase() === artifactSha256)) fail('this model SHA-256 is already in the product BOM; no duplicate was added');
  });
  if (relationship === 'dependency' && !base.metadata?.component?.['bom-ref']) fail('a declared dependency requires the product metadata.component bom-ref');
  const baseHash = digest(base), modelHash = digest(model), originalModel = canonicalJson(model);
  const occupied = new Set();
  walk(base, node => { if (node['bom-ref']) occupied.add(node['bom-ref']); });
  const mapping = namespace(model, 'urn:deepbom:merged:' + modelHash, occupied);
  const root = model.metadata.component, modelRef = root['bom-ref'];
  root.properties = append(root.properties, model.properties || [], '/model/properties');
  root.properties = append(root.properties, root.modelCard?.properties || [], '/model/modelCard/properties');
  root.properties.push({name: SOURCE_PROPERTY, value: originalModel});
  if (model.externalReferences) root.externalReferences = append(root.externalReferences, model.externalReferences, '/model/externalReferences');
  const receipt = {
    schema: 'deepbom.bom_merge_receipt.v1', generated_at: new Date(generatedAt).toISOString(),
    base_canonical_sha256: baseHash, model_canonical_sha256: modelHash,
    artifact_sha256: artifactSha256, model_bom_ref: modelRef, relationship,
    input_versions: {base: base.specVersion, model: model.specVersion}, output_version: '1.7',
    remapped_model_refs: mapping,
    original_base_headers: Object.fromEntries(['$schema', 'specVersion', 'serialNumber', 'version'].filter(k => Object.hasOwn(base, k)).map(k => [k, base[k]])),
    original_base_metadata: Object.fromEntries(['timestamp', 'tools'].filter(k => Object.hasOwn(base.metadata || {}, k)).map(k => [k, structuredClone(base.metadata[k])])),
    source_bom_property: SOURCE_PROPERTY,
    mirrored_model_card_property_count: root.modelCard?.properties?.length || 0,
    evidence_boundary: 'Existing product evidence is retained. Model inclusion and an optional dependency are caller declarations, not inferred execution or provenance. The complete source model BOM is preserved as JSON in the model component property; consumers may not display extensions. No external URL was fetched.',
  };
  base.components = [...(base.components || []), root, ...(model.components || [])];
  for (const key of ['services', 'dependencies', 'compositions', 'vulnerabilities', 'annotations', 'formulation', 'declarations', 'definitions', 'citations']) {
    if (model[key] !== undefined) base[key] = append(base[key], model[key], '/' + key);
  }
  base.metadata ||= {};
  if (model.metadata.tools) base.metadata.tools = append(toolsObject(base.metadata.tools), toolsObject(model.metadata.tools), '/metadata/tools');
  if (model.metadata.authors) base.metadata.authors = append(base.metadata.authors, model.metadata.authors, '/metadata/authors');
  base.metadata.timestamp = receipt.generated_at;
  if (relationship === 'dependency') {
    base.dependencies ||= [];
    const productRef = base.metadata.component['bom-ref'];
    let dep = base.dependencies.find(d => d.ref === productRef);
    if (!dep) { dep = {ref: productRef, dependsOn: []}; base.dependencies.push(dep); }
    dep.dependsOn = [...new Set([...(dep.dependsOn || []), modelRef])];
  }
  (base.properties ||= []).push({name: RECEIPT_PROPERTY, value: canonicalJson(receipt)});
  base.$schema = 'http://cyclonedx.org/schema/bom-1.7.schema.json';
  base.specVersion = '1.7'; base.version = 1;
  delete base.serialNumber;
  base.serialNumber = uuid(base);
  await validate(base, BOM_MERGE_OUTPUT_LIMIT);
  return {document: base, receipt, model: JSON.parse(originalModel)};
}

export function integrationFiles(result) {
  return {
    'product.cdx.json': JSON.stringify(result.document, null, 2) + '\n',
    'model-original.cdx.json': JSON.stringify(result.model, null, 2) + '\n',
    'merge-receipt.json': JSON.stringify(result.receipt, null, 2) + '\n',
  };
}
