// Shared presentation for CLI and browser. This projection never changes a
// receipt's comparison verdict or turns numerical agreement into approval.
const decimal = value => typeof value === 'string' && /^(0|[1-9][0-9]*)$/.test(value);
const metric = (row, key) => decimal(row[key]) ? BigInt(row[key]) : 0n;

export const isObservationProcedure = method => ['qat','adaround','fine_tune','distillation'].includes(method);

// Linear-interpolated tensor quantiles; every eligible tensor has equal weight.
export function tensorObservationSummary(rows) {
 const stats=values=>{const a=values.filter(Number.isFinite).sort((a,b)=>a-b);if(!a.length)return null;const q=p=>{const i=(a.length-1)*p,j=Math.floor(i);return a[j]+(a[Math.ceil(i)]-a[j])*(i-j);};return {count:a.length,min:a[0],p10:q(.1),median:q(.5),p90:q(.9),max:a.at(-1)};};
 return {cosine:stats(rows.map(r=>r.numerical_similarity?.cosine)),maximum_error_steps:stats(rows.map(r=>r.maximum_error_steps)),scope:'Equal weight per tensor with a finite observation; quantiles use linear interpolation. Step errors are per-tensor maxima, not per-value error quantiles.'};
}
export function summarizeWeightLineage(receipt) {
  const rows = receipt.tensors;
  let total = 0n, assessed = 0n, agreed = 0n, unknownShapes = 0;
  let clipped = 0n, residuals = 0n, nonfinite = 0n, cautionRows = 0, unassessedDomain = 0, domainExceedances = 0n, saturationContradictions = 0n;
  for (const row of rows) {
    if (Array.isArray(row.shape) && row.shape.every(n => Number.isSafeInteger(n) && n >= 0)) {
      total += row.shape.reduce((n, d) => n * BigInt(d), 1n);
    } else unknownShapes++;
    const n = metric(row, 'compared_value_count');
    if (['match', 'out_of_bound'].includes(row.status)) assessed += n;
    if (row.status === 'match') agreed += n;
    if(row.numerical_domain?.dtype==='INT32'){domainExceedances+=metric(row.numerical_domain,'precast_out_of_range');saturationContradictions+=metric(row.numerical_domain,'saturation_contradictions');}
    if(row.gguf_contract)unassessedDomain++;
    clipped += metric(row, 'saturated_reference_count');
    residuals += metric(row, 'half_step_exceeded_count');
    nonfinite += metric(row, 'nonfinite_count');
    if (row.quantization?.contract_cautions?.length) cautionRows++;
  }
  const c = receipt.coverage;
  const percentage = !unknownShapes && total > 0n
    ? Number(assessed * 10000n / total) / 100 : null;
  const arithmetic = isObservationProcedure(receipt.hypothesis?.method) ? 'Numerical observations only; no conversion verdict' : c.out_of_bound ? 'Differences under the selected procedure'
    : c.unmatched || c.not_assessed ? 'Some candidate tensors remain unverified'
      : assessed > 0n ? 'Compared values match the selected procedure' : 'No values assessed';
  const review = domainExceedances > 0n || saturationContradictions > 0n || clipped > 0n || residuals > 0n || nonfinite > 0n || cautionRows > 0;
  const scopeComplete = !unknownShapes && total > 0n && assessed === total
    && !c.unmatched && !c.not_assessed && !c.unmatched_baseline.length && !c.other_tensor_scopes.length;
  return {
    arithmetic,
    observations: tensorObservationSummary(rows),
    values: {candidate: unknownShapes ? null : String(total), assessed: String(assessed),
      observed: c.compared_values, agreed: String(agreed), assessed_percent: percentage,
      unknown_shape_tensors: unknownShapes,
      scope: 'Candidate records in this receipt; quantization controls and other tensor scopes are listed separately.'},
    numerical: {status: review ? 'review_required' : unassessedDomain ? 'not_assessed' : assessed > 0n ? 'no_recorded_exception' : 'not_assessed',
      int32_out_of_range:String(domainExceedances),saturation_contradictions:String(saturationContradictions),unassessed_domain_tensors: unassessedDomain, clipped_values: String(clipped), half_step_exceedances: String(residuals),
      nonfinite_values: String(nonfinite), schema_caution_tensors: cautionRows,
      interpretation: 'These are observations under the selected procedure. Release acceptance requires a separate policy.'},
    coverage: {complete: scopeComplete, candidate_unmatched: c.unmatched,
      candidate_not_assessed: c.not_assessed, reference_unmatched: c.unmatched_baseline.length,
      other_scopes: c.other_tensor_scopes.length},
    next_action: c.out_of_bound ? 'Review differing tensors and the stated conversion settings.'
      : review ? 'Review range exceedances, clipping, residual bounds and schema cautions before applying a release policy.'
        : !scopeComplete ? 'Review unmatched and unassessed tensors before treating the comparison as complete.'
          : 'Download the receipt or BOM to retain the computation and inspection scope.'
  };
}
