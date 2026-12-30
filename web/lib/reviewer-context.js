// Organization declarations remain detached from analyzer observations and receipts.
export const CONTEXT_SCHEMA = 'deepbom.review_declarations.v2';
const SHA256 = /^[a-f0-9]{64}$/;
const object = value => value && typeof value === 'object' && !Array.isArray(value);
function fields(value, allowed, label) {
  if (!object(value) || Object.keys(value).some(key => !allowed.includes(key))) throw Error(`Unknown or invalid ${label} field.`);
}
function bounded(value, label, required = false) {
  if (typeof value !== 'string' || value.length > 4096 || (required && !value.trim())) throw Error(`${label} requires bounded${required ? ' nonempty' : ''} text.`);
  return value;
}
export function validateArtifactContexts(contexts, identities) {
  if (!Array.isArray(contexts) || contexts.length > 64) throw Error('Use at most 64 artifact context declarations.');
  const seen = new Set();
  return contexts.map(context => {
    fields(context, ['artifact_sha256', 'product', 'module', 'module_purpose', 'mdai', 'source_reference', 'runtimes'], 'artifact context');
    if (!SHA256.test(context.artifact_sha256 || '') || !identities.has(context.artifact_sha256)) throw Error('Every context must bind a full SHA-256 present in the supplied evidence.');
    if (seen.has(context.artifact_sha256)) throw Error('Duplicate artifact context; merge declarations explicitly.');
    seen.add(context.artifact_sha256);
    const out = {artifact_sha256:context.artifact_sha256};
    for (const key of ['product', 'module', 'module_purpose', 'source_reference']) out[key] = bounded(context[key] ?? '', key);
    out.mdai = context.mdai ?? 'not_declared';
    if (!['medical', 'non_medical', 'not_declared'].includes(out.module_purpose) && out.module_purpose !== '') throw Error('Module purpose must be medical, non_medical or not_declared.');
    if (!['yes', 'no', 'not_declared'].includes(out.mdai)) throw Error('MDAI is an organization declaration: yes, no or not_declared.');
    if (!out.source_reference.trim()) throw Error('Artifact context requires a source reference for the organization declaration.');
    if (!Array.isArray(context.runtimes ?? []) || (context.runtimes ?? []).length > 32) throw Error('Use at most 32 declared runtimes per artifact.');
    const runtimeIds = new Set();
    out.runtimes = (context.runtimes ?? []).map(runtime => {
      fields(runtime, ['name', 'version', 'purl', 'source_reference'], 'runtime');
      const item = {name:bounded(runtime.name, 'Runtime name', true), version:bounded(runtime.version ?? '', 'Runtime version'), purl:bounded(runtime.purl ?? '', 'Runtime purl'), source_reference:bounded(runtime.source_reference, 'Runtime source reference', true)};
      if (item.purl && !/^pkg:[a-z][a-z0-9.+-]*\/[^\s?#]+(?:\?[^\s#]+)?(?:#[^\s]+)?$/.test(item.purl)) throw Error('Runtime purl must be a package URL.');
      const key = JSON.stringify([item.name,item.version,item.purl]);
      if (runtimeIds.has(key)) throw Error('Duplicate declared runtime.');
      runtimeIds.add(key); return item;
    });
    return out;
  });
}
export function artifactContext(record, sha256) {
  return record.declarations.values.artifact_contexts?.find(item => item.artifact_sha256 === sha256) ?? null;
}
