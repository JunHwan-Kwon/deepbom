// Shared by browser agents and hosted MCP Apps. Never infer a verdict from a label.
export function lineageReasons(receipt) {
  const counts = new Map();
  for (const row of receipt.tensors || []) if (row.reason) counts.set(row.reason, (counts.get(row.reason) || 0) + 1);
  return [...counts].sort(([a], [b]) => a.localeCompare(b)).map(([reason, count]) => ({ reason, count }));
}
export function buildLineageChatSummary({ receipt, policy, summary, procedures = [] }) {
  return { schema: 'deepbom.lineage_chat_summary.v1', receipt_sha256: receipt.receipt_sha256,
    baseline_sha256: receipt.baseline.sha256, candidate_sha256: receipt.candidate.sha256,
    method: receipt.hypothesis.method, procedures, status: receipt.status, arithmetic: summary.arithmetic,
    values: summary.values, numerical: summary.numerical, coverage: summary.coverage,
    tensor_reasons: lineageReasons(receipt),
    policy: policy ? { id: policy.policy.id, decision: policy.decision, reasons: policy.reasons, result_sha256: policy.result_sha256 } : null,
    boundary: receipt.interpretation_boundary };
}
