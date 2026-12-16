// One score definition for retrieval, result cards and the comparison heading.
export function searchScore(comparison, basis = 'family') {
  const graph = comparison?.graph_similarity;
  const choices = {
    family: [graph?.operator_family_graph, 'Format-normalized graph', true],
    raw: [graph, 'Strict serialized neighborhoods', true],
    skeleton: [graph?.width_independent, 'Width-independent compute skeleton', true],
    tensor: [comparison?.structure, 'Tensor names + shapes', false],
  };
  let [metric, label, weighted] = choices[basis] || choices.family;
  if (basis === 'family' && !graph) [metric, label, weighted] = choices.tensor;
  const measured = weighted ? metric?.rarity_weighted_similarity ?? metric?.similarity : metric?.similarity;
  const missing = !metric || metric.status === 'not_assessed'
    || metric.query_nodes === 0 || metric.candidate_nodes === 0
    || metric.query_tensors === 0 || metric.candidate_tensors === 0;
  const value = !missing && Number.isFinite(measured) ? measured : null;
  const tensor = basis === 'tensor' || (basis === 'family' && !graph);
  const matched = tensor ? metric?.matched_tensors : metric?.matched_nodes;
  const reason = metric?.reason === 'compute_neighborhood_method_mismatch' ? 'Not assessed: compute fingerprint versions differ; reload the current catalog.' : value == null ? (tensor ? 'Not assessed: a comparable tensor inventory is unavailable.' : 'Not assessed: graph features for this comparison are unavailable.')
    : value === 0 ? (tensor ? 'No shared tensor names and shapes.' : 'No shared exact neighborhoods under this metric.')
    : Number.isFinite(matched) ? `${matched} matching ${tensor ? 'tensor name/shape records' : 'graph features'}.` : 'Assessed using the stated comparison features.';
  return {value, metric, label, weighted, reason,
    comparable: basis === 'tensor' || !graph ? 'tensor' : 'graph'};
}

export function pairReceipts(models, query, candidate) {
  const a = query?.artifact_sha256, b = candidate?.artifact_sha256;
  if (!/^[a-f0-9]{64}$/.test(a || '') || !/^[a-f0-9]{64}$/.test(b || '')) return [];
  const rows = new Map();
  for (const model of models) for (const pair of model?.pair_evidence || []) {
    const p = pair.parent?.artifact_sha256, c = pair.child?.artifact_sha256;
    if ((p === a && c === b) || (p === b && c === a)) rows.set(pair.receipt_sha256, pair);
  }
  return [...rows.values()];
}

export const HYPOTHESIS_LABELS = Object.freeze({
  nearest_even: 'Exact quotient · nearest even',
  nearest_even_fp32: 'FP32 arithmetic · nearest even',
  symmetric_int8_range: 'Reference-range scale · symmetric INT8',
});

// Do not present alphabetically tied zero scores as a similarity ranking.
export function comparisonListState(comparisons, basis) {
  const scores=comparisons.map(c=>searchScore(c,basis).value);
  const assessed=scores.filter(v=>v!=null).length;
  return {state:!scores.length?'empty':!assessed?'not_assessed':scores.some(v=>v>0)?'ranked':'no_overlap',
    assessed,not_assessed:scores.length-assessed};
}
