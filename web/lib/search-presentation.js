// One score definition for retrieval, result cards and the comparison heading.
export function searchScore(comparison, basis = 'family') {
  const graph = comparison?.graph_similarity;
  const choices = {
    family: [graph?.operator_family_graph, 'Format-normalized graph', true],
    raw: [graph, 'Serialized graph', true],
    skeleton: [graph?.width_independent, 'Width-independent compute skeleton', false],
    tensor: [comparison?.structure, 'Tensor names + shapes', false],
  };
  let [metric, label, weighted] = choices[basis] || choices.family;
  if (basis === 'family' && !graph) [metric, label, weighted] = choices.tensor;
  const value = weighted ? metric?.rarity_weighted_similarity ?? metric?.similarity : metric?.similarity;
  return {value: Number.isFinite(value) ? value : null, metric, label, weighted,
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
