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

export function deriveOnnxInputShapeProjection(analysis, requested) {
  if(!requested || typeof requested!=='object' || Array.isArray(requested) || !Object.keys(requested).length)throw Error('At least one named input shape is required.');
  const inputs=analysis.inputs||[],contract=analysis.dynamic_shape_cost_contract||{},assignments={},named={},bindings=[];
  for(const [name,shape] of Object.entries(requested)){
    const input=inputs.find(t=>t.name===name);
    if(!input||!Array.isArray(shape)||shape.length!==input.shape.length||shape.some(d=>!Number.isSafeInteger(d)||d<1))throw Error('Invalid input shape: '+name);
    for(let axis=0;axis<shape.length;axis++){
      const declared=input.shape[axis],value=shape[axis];
      if(Number.isSafeInteger(declared)&&declared>=0){if(declared!==value)throw Error('Input shape conflicts with serialized dimension: '+name+'['+axis+']');continue;}
      const symbol=(contract.symbols||[]).find(s=>s.occurrences?.some(o=>o.tensor_index===input.index&&o.axis===axis));
      if(!symbol||!['onnx_dim_param','onnx_anonymous_dimension'].includes(symbol.source))throw Error('Input dimension has no independent bindable symbol: '+name);
      if(assignments[symbol.symbol_id]!=null&&assignments[symbol.symbol_id]!==value)throw Error('Conflicting repeated input symbol.');
      assignments[symbol.symbol_id]=value;if(symbol.declared_name)named[symbol.declared_name]=value;
      bindings.push({input_name:name,axis,symbol_id:symbol.symbol_id,value});
    }
  }
  for(const symbol of contract.symbols||[]){
    if(symbol.expression_ir){const value=evaluateOnnxDimensionExpression(symbol.expression_ir,named);if(value!=null)assignments[symbol.symbol_id]=String(value);}
    const value=assignments[symbol.symbol_id];
    if(value!=null&&(symbol.bounds_status==='artifact_contract_bounds_conflict'||symbol.lower_bound!=null&&BigInt(value)<BigInt(symbol.lower_bound)||symbol.upper_bound!=null&&BigInt(value)>BigInt(symbol.upper_bound)))throw Error('Input shape violates serialized bounds.');
  }
  const exactStatic=typeof analysis.total_macs_decimal==='string'&&/^(0|[1-9][0-9]*)$/.test(analysis.total_macs_decimal)?BigInt(analysis.total_macs_decimal):Number.isSafeInteger(analysis.total_macs)&&analysis.total_macs>=0?BigInt(analysis.total_macs):null;
  const macs=exactStatic??(contract.total_macs_unresolved_op_count>0?null:contract.total_macs_formula?evaluateDynamicIntegerFormula(contract.total_macs_formula,assignments):null);
  return {status:macs==null?'requires_additional_evidence':'assumption_bound_input_shapes',evidence_class:'ASSUMPTION_BOUND',input_shapes:inputs.map(t=>({name:t.name,shape:requested[t.name]||t.shape})),
    bindings,symbol_assignments:assignments,projected_total_macs_decimal:macs==null?null:String(macs),projected_total_macs:macs!=null&&macs<=BigInt(Number.MAX_SAFE_INTEGER)?Number(macs):null,
    macs_formula:contract.total_macs_formula||null,unresolved_op_count:contract.total_macs_unresolved_op_count||0,
    interpretation_boundary:'User-declared input dimensions, not observed runtime shapes. Unknown internal operations and dimensions are not assigned invented values.'};
}
