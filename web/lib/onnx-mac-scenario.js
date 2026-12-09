import { evaluateDynamicIntegerFormula, deriveTfliteBatchOneProjection } from './dynamic-shape-cost.js';
import { evaluateOnnxDimensionExpression } from './onnx-dimension-expression.js';

export function deriveBatchOneProjection(analysis) {
  return analysis?.format === 'onnx' ? deriveOnnxBatchOneProjection(analysis) : deriveTfliteBatchOneProjection(analysis);
}

export function deriveOnnxBatchOneProjection(analysis) {
  // Dynamic non-contraction tensors (for example NonZero) do not make an
  // already complete MAC total conditional on an input-shape assumption.
  if (analysis?.total_macs != null || analysis?.mac_assessment?.status === 'assessed') return { status: 'not_applicable' };
  const contract = analysis?.dynamic_shape_cost_contract;
  const absent = reason => ({ status: 'requires_explicit_shape_binding', evidence_class: 'NOT_ASSESSED', reason });
  if (!contract || contract.status === 'not_applicable_static_shapes') return { status: 'not_applicable' };
  const inputs = analysis.inputs || [];
  const dynamicInputs = inputs.filter(t => t.shape?.some(d => !Number.isSafeInteger(d) || d < 0));
  if (!dynamicInputs.length) return absent('No dynamic graph-input leading dimension was identified.');
  if (dynamicInputs.some(t => t.shape.length < 2 || t.shape.slice(1).some(d => !Number.isSafeInteger(d) || d < 0))) {
    return absent('Spatial, sequence, or feature dimensions need an explicit input shape; they are not set to 1.');
  }
  if (!contract.total_macs_formula || contract.total_macs_unresolved_op_count > 0) {
    return absent('The complete graph MAC formula is unresolved; retain the assessed subtotal and per-operator reasons.');
  }
  const symbols = contract.symbols || [], assignments = {}, named = {}, bindings = [];
  for (const input of dynamicInputs) {
    const symbol = symbols.find(s => s.occurrences?.some(o => o.tensor_index === input.index && o.axis === 0));
    if (!symbol || !['onnx_dim_param', 'onnx_anonymous_dimension'].includes(symbol.source)) return absent('Input leading dimension has no independent symbol binding.');
    // Reusing the same symbol on a feature/spatial input axis would also fix
    // that axis. Never present that as a batch-only scenario.
    if (symbol.occurrences?.some(o => inputs.some(t => t.index === o.tensor_index) && o.axis !== 0)) return absent('The input batch symbol is also a non-batch input dimension.');
    assignments[symbol.symbol_id] = 1;
    if (symbol.declared_name) named[symbol.declared_name] = 1;
    bindings.push({ input_name: input.name, tensor_index: input.index, axis: 0, symbol_id: symbol.symbol_id, value: 1 });
  }
  for (const symbol of symbols) {
    if (symbol.expression_ir) {
      const value = evaluateOnnxDimensionExpression(symbol.expression_ir, named);
      if (value != null) assignments[symbol.symbol_id] = String(value);
    }
    const assigned = assignments[symbol.symbol_id];
    if (assigned != null && (symbol.bounds_status === 'artifact_contract_bounds_conflict'
      || (symbol.lower_bound != null && assigned < symbol.lower_bound)
      || (symbol.upper_bound != null && assigned > symbol.upper_bound))) return absent('The N=1 scenario conflicts with serialized dimension bounds.');
  }
  const macs = evaluateDynamicIntegerFormula(contract.total_macs_formula, assignments);
  if (macs == null) return absent('The MAC formula requires internal runtime values or additional shape bindings.');
  const ops = macs * 2n;
  const mirror = v => v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : null;
  return {
    status: 'assumption_bound_batch_one', evidence_class: 'ASSUMPTION_BOUND', batch_size: 1,
    assumption: 'Every dynamic leading graph-input dimension is set to 1. All serialized spatial and feature dimensions are retained.',
    input_shapes: inputs.map(t => ({ name: t.name, shape: t.shape.map((d, i) => i === 0 && d < 0 ? 1 : d) })),
    bindings, symbol_assignments: assignments, internal_symbol_count: symbols.length,
    non_batch_dynamic_axis_count: 0,
    projected_total_macs: mirror(macs), projected_total_macs_decimal: String(macs),
    projected_total_ops: mirror(ops), projected_total_ops_decimal: String(ops),
    macs_formula: contract.total_macs_formula,
    interpretation_boundary: 'Exact evaluation of the complete nominal tensor-contraction MAC formula under the stated input-shape assumption. Ops is 2*MACs and excludes non-contraction work. This is not an observed runtime shape, latency measurement, or unconditional artifact total.',
  };
}
