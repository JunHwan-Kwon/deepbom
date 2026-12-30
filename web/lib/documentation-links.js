// Stable public help destinations. No artifact, prompt or session data is encoded.
export const WORKFLOW_DOCUMENTATION = Object.freeze({
  'review-record':'/receipts/',
  audit:'/guides/cli/#audit', layers:'/guides/reference/model-ir/', findings:'/guides/reference/conformance/',
  quantization:'/guides/reference/calculations/#terms', placement:'/guides/cli/#targets',
  fusion:'/guides/reference/model-ir/#order', visualization:'/guides/cli/#visualize',
  weights:'/guides/numerical-evidence/', pruning:'/guides/numerical-evidence/#explore-pruning-interactively',
  compare:'/guides/compare-model-artifacts/', redesign:'/guides/reference/model-ir/',
  exports:'/guides/reference/exports/', verify:'/guides/cli/#compare',
  provenance:'/guides/reference/provenance/', activation:'/guides/numerical-evidence/#record-actual-activations',
  runtime:'/guides/cli/#targets', batch:'/guides/cli/#automation', integrations:'/guides/reference/sdk/',
});
export function workflowDocumentationUrl(id) {
  if (!Object.hasOwn(WORKFLOW_DOCUMENTATION,id)) throw new Error('Unknown workflow documentation.');
  return `https://deepbom.org${WORKFLOW_DOCUMENTATION[id]}`;
}
