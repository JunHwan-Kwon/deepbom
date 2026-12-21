// Display groups preserve exact hash variants; opposing differences never cancel.
export function groupFeatureRows(rows) {
  const groups = new Map();
  for (const row of rows) {
    const key = JSON.stringify([row.radius, row.label]);
    if (!groups.has(key)) groups.set(key, {label:row.label, radius:row.radius, rows:[], keys:[], query:0, candidate:0, matched:0, score_points:0, query_excess:0, candidate_excess:0});
    const g = groups.get(key), delta = row.query.length - row.candidate.length;
    g.rows.push(row); g.keys.push(row.key);
    g.query += row.query.length; g.candidate += row.candidate.length;
    g.matched += row.matched; g.score_points += row.score_points;
    g.query_excess += Math.max(0, delta); g.candidate_excess += Math.max(0, -delta);
  }
  return [...groups.values()].sort((a,b) => (b.query_excess+b.candidate_excess)-(a.query_excess+a.candidate_excess) || a.label.localeCompare(b.label));
}
export function featureDifferenceSummary(groups, radius) {
  const changed = groups.filter(g => g.query_excess || g.candidate_excess);
  if (!changed.length) return `All radius-${radius} neighborhood pattern counts agree.`;
  const both=changed.some(g=>g.query_excess)&&changed.some(g=>g.candidate_excess);
  return `${changed.length} neighborhood labels differ${both?' on both sides':''}. Expand a row to compare kernels, strides, activations and operator locations. Neighborhoods overlap, so their counts are not block counts.`;
}
