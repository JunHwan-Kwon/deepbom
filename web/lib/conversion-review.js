import {changeSummaryMarkup} from './comparison-changes.js';
import {driftOutputText,top1Text,pairedDriftContext,pairedDriftRatioText} from './drift-output.js';
// A presentation projection of the same receipt used by CLI, MCP and BOM export.
// Graph observations never change its numerical verdict or consumer decision.
import {summarizeWeightLineage,isObservationProcedure} from './weight-lineage-summary.js';
import {graphFromAnalysis} from './model-search-graph.js';
import {graphObservations, observedGraphDifferences, summarizeOutputRanges} from './search-graph-observations.js';
import {methodLabel} from './lineage-profiles.js';
import {procedureLabel,procedureHeadline,trainingNameHints} from './comparison-procedures.js';
import {operatorFamily,OPERATOR_FAMILIES} from './operator-family.js';

function structure(analysis) {
  let graph;
  try {graph = graphFromAnalysis(analysis);} catch {return {nodes:[],scope:'Graph projection could not be assessed; numerical findings are retained.',counts:[]};}
  if (!graph) return {nodes: [], scope: 'No serialized execution graph available.', counts: []};
  const observations = graphObservations(graph);
  const nodes = graph.nodes.map(n => ({id:n.id, op:n.op, ...observations.get(n.id)}));
  const counts = new Map();
  for (const n of nodes) counts.set(n.op, (counts.get(n.op) || 0) + 1);
  return {nodes, scope:graph.scope, counts:[...counts].sort((a,b) => b[1]-a[1] || a[0].localeCompare(b[0]))};
}

function parameterRanges(tensors){
  const counts={zero:0,signed:0,other:0,unavailable:0};
  for(const row of tensors){
    const q=row.quantization;
    if(!q||!Array.isArray(q.range)||!q.scales?.length||!q.zero_points?.length){counts.unavailable++;continue;}
    const kinds=q.scales.map((scale,i)=>{const zero=q.zero_points.length===1?q.zero_points[0]:q.zero_points[i];
      const lo=scale*(q.range[0]-zero),hi=scale*(q.range[1]-zero);
      return Number.isFinite(lo)&&Number.isFinite(hi)&&lo<hi?(lo===0?'zero':lo<0&&hi>0?'signed':'other'):'unavailable';});
    counts[kinds.every(k=>k===kinds[0])?kinds[0]:'other']++;
  }
  return counts;
}

export function buildConversionReview({receipt, policy=null, baselineAnalysis, candidateAnalysis}) {
  const reference=structure(baselineAnalysis), deployment=structure(candidateAnalysis);
  const summary=summarizeWeightLineage(receipt), coverage=receipt.coverage;
  const ranges = side => [...new Set(side.nodes.map(n=>n.op))].map(op=>({op,...summarizeOutputRanges(side.nodes,op)}))
    .filter(r=>r.ranges.length).map(({op,counts})=>({op,...counts}));
  return {schema:'deepbom.conversion_review.v1', receipt_sha256:receipt.receipt_sha256,
    files:{reference:receipt.baseline,deployment:receipt.candidate},
    name_hints:trainingNameHints(candidateAnalysis), procedure:procedureLabel(receipt.hypothesis.method), calculation:structuredClone(receipt.hypothesis), summary, coverage,
    policy:policy ? {...policy.policy,decision:policy.decision,reasons:policy.reasons,result_sha256:policy.result_sha256} : null,
    structure:{available:!!reference.nodes.length && !!deployment.nodes.length,
      reference:{count:reference.nodes.length,composition:reference.counts,scope:reference.scope},
      deployment:{count:deployment.nodes.length,composition:deployment.counts,scope:deployment.scope},
      differences:observedGraphDifferences({query:reference.nodes,candidate:deployment.nodes}).filter(d=>d.field!=='output code range')},
    ranges:{reference:ranges(reference),deployment:ranges(deployment),parameters:parameterRanges(receipt.tensors)},
    limitations:['Structural observations describe recorded operators and attributes, not execution equivalence.',
      'Output code ranges describe representable values; they do not establish an activation function.',
      'The static comparison does not assess task accuracy, runtime behavior or regulatory acceptance.']};
}
const escape = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number=value=>/^[0-9]+$/.test(String(value))?BigInt(value).toLocaleString('en-US'):escape(value??'Unknown');
const inventory=rows=>rows.length?rows.slice(0,6).map(([value,count])=>`${escape(value)} ×${number(count)}`).join('; ')+(rows.length>6?`; +${rows.length-6} further values (full receipt retains details)`:''):'Not recorded';
function composition(side,label){
  if(!side.count)return `<p>${label}: no serialized graph.</p>`;
  return `<div class="review-composition"><strong>${label} · ${number(side.count)} operators</strong><div class="review-glyph" role="img" aria-label="${escape(label+' operator composition: '+side.composition.map(([op,n])=>op+' '+n).join(', '))}">${side.composition.map(([op,n])=>`<span data-op-family="${operatorFamily(op)}" style="flex-grow:${n}" title="${escape(op)} ×${n}"></span>`).join('')}</div><p>${inventory(side.composition.slice(0,5))}${side.composition.length>5?`; ${side.composition.length-5} other operator types`:''}</p></div>`;
}
function rangeText(rows){
  return rows.length?rows.map(r=>`${escape(r.op)}: ${number(r.zero)} zero lower bound · ${number(r.signed)} signed · ${number(r.other)} other${r.missing?` · ${r.missing} not recorded`:''}`).join('<br>'):'Output code ranges are not available in this graph projection. See tensor quantization in the full receipt.';
}
const policyDecision = decision => ({ACCEPT:'Policy conditions satisfied',REJECT:'Policy conditions not satisfied',HOLD:'Policy decision pending'}[decision]||decision);
function observationMarkup(review){
 const o=review.summary.observations;if(!o)return '';
 const fmt=n=>Number(n).toLocaleString('en-US',{maximumSignificantDigits:5}),c=o.cosine,e=o.maximum_error_steps,h=review.name_hints;
 return `<aside class="review-observations" aria-label="Magnitude and context of recorded differences"><h4>Observed weight differences</h4>${c?`<p>Tensor cosine: median <strong>${fmt(c.median)}</strong> · lower 10% ${fmt(c.p10)} · minimum ${fmt(c.min)} (${c.count} tensors).</p>`:''}${e?`<p>Maximum error per tensor: median <strong>${fmt(e.median)} quantization steps</strong> · upper 10% ${fmt(e.p90)} · maximum ${fmt(e.max)} (${e.count} tensors). The 0.5-step nearest-even residual bound assumes matching affine parameters and unclipped values; it is not a QAT acceptance bound.</p>`:''}${h?.fake_quant||h?.fold?`<p>Name hints: ${h.fake_quant} FakeQuant; ${h.fold} Fold. These suggest a training/conversion path worth checking with the producer; names do not prove that path.</p>`:''}<p>${escape(o.scope)} High cosine alone does not establish identical training weights or historical ancestry.</p></aside>`;
}
export function conversionReviewMarkup(review,{compact=false}={}) {
  const r=review,s=r.summary,c=r.coverage,d=r.structure.differences,limit=compact?4:d.length;
  return `<div class="conversion-review"><div class="review-stats" aria-label="Comparison totals"><div><strong>${number(c.matched)}</strong><span>candidate records match</span></div><div><strong>${number(c.out_of_bound)}</strong><span>differ under this procedure</span></div><div><strong>${number(c.unmatched+c.not_assessed+c.unmatched_baseline.length)}</strong><span>unresolved records across both files</span></div></div>
  <p>Unresolved records are ${number(c.unmatched+c.not_assessed)} candidate records and ${number(c.unmatched_baseline.length)} reference records; see scope details below. They are not evidence of a defective model.</p><section><h4>1. Files and calculation</h4><p>${escape(r.procedure)}.${r.calculation.fold_batchnorm?' Enabled parameter folding for supported Conv, BatchNorm and channel Mul/Add patterns.':''}${r.calculation.bias_method?' Bias procedure: '+escape(methodLabel(r.calculation.bias_method))+'.':''} ${r.files.reference.sha256===r.files.deployment.sha256?'The two files have identical SHA-256 digests.':'The two files have different SHA-256 digests.'}</p><dl class="review-identities">${Object.entries(r.files).map(([role,file])=>`<dt>${role==='reference'?'Reference':'Deployment'} · ${escape(file.filename||file.name||file.format||'selected file')}</dt><dd>${escape(file.sha256)}</dd>`).join('')}</dl></section>
  <section><h4>2. Recorded structure and quantization</h4><ul class="review-legend">${[...new Set([...r.structure.reference.composition,...r.structure.deployment.composition].map(([op])=>operatorFamily(op)))].map(f=>`<li data-op-family="${f}">${OPERATOR_FAMILIES[f]}</li>`).join('')}</ul>${composition(r.structure.reference,'Reference')}${composition(r.structure.deployment,'Deployment')}
  ${!r.structure.available?'<p>Structural comparison is unavailable for these files.</p>':d.length?`<table><thead><tr><th>Observation</th><th>Reference</th><th>Deployment</th></tr></thead><tbody>${d.slice(0,limit).map(row=>`<tr><th>${escape(row.op)} · ${escape(row.field)}</th><td data-label="Reference">${inventory(row.query)}</td><td data-label="Deployment">${inventory(row.candidate)}</td></tr>`).join('')}</tbody></table>${d.length>limit?`<p>${d.length-limit} further attribute groups are shown in the interactive review.</p>`:''}`:'<p>No differences in the recorded attribute inventories. This does not establish graph equivalence.</p>'}
  <p><strong>Deployment parameter ranges:</strong> ${number(r.ranges.parameters.zero)} tensors with zero lower bounds; ${number(r.ranges.parameters.signed)} signed; ${number(r.ranges.parameters.other)} other or mixed; ${number(r.ranges.parameters.unavailable)} without an affine range in this receipt.</p><details><summary>Output quantization ranges</summary>${!r.ranges.reference.length&&!r.ranges.deployment.length?`<p>${rangeText([])}</p>`:`<p><strong>Reference:</strong> ${rangeText(r.ranges.reference)}</p><p><strong>Deployment:</strong> ${rangeText(r.ranges.deployment)}</p>`}${r.ranges.reference.length||r.ranges.deployment.length?'<p>Fused activation NONE means that field is unset; activation constraints may be represented elsewhere.</p>':''}</details></section>
  <section><h4>3. Weight correspondence and decision</h4>${observationMarkup(r)}<p>${number(s.values.assessed)} / ${number(s.values.candidate)} candidate values assessed. ${escape(s.arithmetic)}.</p><p>${r.policy?`${escape(r.policy.label)}: <strong>${escape(policyDecision(r.policy.decision))}</strong>${r.policy.reasons.length?' — '+r.policy.reasons.map(x=>escape(x.replaceAll('_',' '))).join('; '):''}`:'No acceptance policy selected. This document records evidence, not release approval.'}</p><p>Numerical conditions: ${escape(s.numerical.status.replaceAll('_',' '))}. ${number(s.numerical.int32_out_of_range)} INT32 range exceedances; ${number(s.numerical.saturation_contradictions)} saturation contradictions.</p></section>
  <section><h4>4. Scope to review</h4><p>${number(c.unmatched_baseline.length)} unmatched reference tensors; ${number(c.other_tensor_scopes.length)} other tensor scopes. Quantization control tensors are counted separately in the receipt.</p><p>${escape(s.next_action)}</p></section>
  <p class="review-boundary">${r.limitations.map(escape).join(' ')}</p>${r.policy?`<p class="review-receipt">Policy ${escape(r.policy.id)} v${escape(r.policy.version)} · SHA-256: ${escape(r.policy.sha256)}</p>`:''}<p class="review-receipt">Receipt SHA-256: ${escape(r.receipt_sha256)}</p></div>`;
}
export function procedureResultsMarkup(context){
 if(!context)return '';
 const rows=context.outcomes;
 return `<section class="procedure-results" aria-label="Results for every tested procedure"><h3>${escape(procedureHeadline(rows))}</h3>${context.example?`<p><strong>Reproducible teaching example:</strong> ${escape(context.example.title)}. ${escape(context.example.description)} ${escape(context.example.origin)}</p>`:''}
 <p>${context.mode==='storage_planned'?'The procedures were chosen from parsed storage before numerical comparison.':'This run tested the manually selected procedure only.'} ${context.mode==='storage_planned'?escape(context.plan.reason):''}</p>
 ${context.warning?`<p class="procedure-warning">${escape(context.warning)}</p>`:''}
 <table><thead><tr><th>Procedure</th><th>Candidate records</th><th>Inspection gaps</th><th>Policy</th></tr></thead><tbody>${rows.map(r=>`<tr data-outcome="${escape(r.outcome)}"><th>${escape(r.label)}</th><td data-label="Candidate records">${r.outcome==='agreement'?'All assessed candidate records agree':r.outcome==='differences'?'Differences under this procedure':r.outcome==='observations'?'Observations only; no conversion verdict':'Incomplete comparison'}<br>${number(r.matched)} match · ${number(r.different)} differ · ${number(r.unassessed)} unassessed</td><td data-label="Inspection gaps">${number(r.reference_gaps)} reference records · ${number(r.other_scopes)} other scopes</td><td data-label="Policy">${r.policy?escape(r.policy.label)+': '+escape(policyDecision(r.policy.decision)):'Not requested'}</td></tr>`).join('')}</tbody></table>
 <p>The initial detailed receipt favors agreement; otherwise it favors assessed scope, then fewer differing records. You can inspect every procedure. Agreement applies to the named calculation and compared scope. A difference rejects that hypothesis, not the model as a whole. Policy outcomes apply separately to each receipt.</p></section>`;
}
function pairedDriftMarkup(runtime) {
 if(!runtime)return '';
 return `<section><h4>5. Optional paired input drift</h4><p>Four local WASM runs. ${escape(runtime.input_binding.confirmation)} Input binding precision: ${escape(runtime.input_binding.precision)}.</p>
 ${pairedDriftContext(runtime).map(text=>`<p>${escape(text)}</p>`).join('')}<p>${escape(runtime.interpretation)}</p>
 ${['reference','deployment'].map(role=>`<p><strong>${role==='reference'?'Reference':'Deployment'}:</strong> ${escape(driftOutputText(runtime[role].outputs[0]))}. ${escape(top1Text(runtime[role].outputs[0].top1))}</p>`).join('')}
 <p>Output drift ratio for this probe only: ${escape(pairedDriftRatioText(runtime))}.</p>
 <p>Named batch bindings: ${escape(JSON.stringify(runtime.input_binding.dimension_bindings))}. Runtime record generated ${escape(runtime.generated_at)}. Full inputs, output units and file hashes are in the downloadable paired drift record.</p></section>`;
}
export function conversionReviewDocument(review,{context=null,runtime=null}={}){
  const c=review.coverage;
  const resultContext=context||{mode:'manual',outcomes:[{
    label:review.procedure,outcome:isObservationProcedure(review.calculation.method)?'observations':c.out_of_bound?'differences':c.matched>0 && BigInt(review.summary.values.assessed)>0n && !c.unmatched && !c.not_assessed?'agreement':'incomplete',
    matched:c.matched,different:c.out_of_bound,unassessed:c.unmatched+c.not_assessed,
    reference_gaps:c.unmatched_baseline.length,other_scopes:c.other_tensor_scopes.length,policy:review.policy,
  }]};
  return `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Model change review — DEEPBOM</title><style>body{font:16px/1.55 system-ui,sans-serif;color:#172722;max-width:1100px;margin:24px auto;padding:0 20px}h1{font-size:24px}h4{margin:12px 0 5px}p{margin:6px 0}table{border-collapse:collapse;width:100%;font-size:11px}td,th{border-bottom:1px solid #ccd5d1;padding:5px;text-align:left;overflow-wrap:anywhere}.review-stats{display:flex;gap:30px}.review-stats strong{font-size:22px;display:block}.review-identities{font-size:10px;overflow-wrap:anywhere}.review-identities dd{margin:0 0 5px;font-family:monospace}.review-glyph{display:flex;height:12px;gap:1px}.review-glyph span{background:var(--op-color,#8b8070);flex-basis:0}[data-op-family=convolution]{--op-color:#2762ad}[data-op-family=matrix]{--op-color:#7956a6}[data-op-family=elementwise]{--op-color:#b45a26}[data-op-family=reduction]{--op-color:#157680}[data-op-family=adapter]{--op-color:#676773}[data-op-family=other]{--op-color:#8b8070}.review-legend{list-style:none;display:flex;flex-wrap:wrap;gap:5px 12px;padding:0;font-size:9px}.review-legend li::before{content:"";display:inline-block;width:8px;height:8px;margin-right:4px;background:var(--op-color)}.review-composition{font-size:11px;margin:8px 0}.review-boundary,.review-receipt{font-size:10px;overflow-wrap:anywhere;color:#485750}@media print{@page{size:letter;margin:12mm}body{margin:0;padding:0;font-size:10px}h1{font-size:18px}h4{margin-top:8px}.review-identities{font-size:8px}.review-receipt,.review-boundary{font-size:8px}section,tr{break-inside:avoid}}</style><h1>Model change review</h1><p>DEEPBOM · Technical evidence for change review</p><p>Document ID: DB-REVIEW-${escape(review.receipt_sha256.slice(0,16))}</p><p>Reviewer: __________________ · Approval record / date: __________________</p><p><strong>Establishes:</strong> file identities, recorded structures and numerical observations under named procedures.<br><strong>Does not establish:</strong> producer history, clinical performance or release approval.</p>${context?`<p>Generated ${escape(context.created_at)} · Analyzer ${escape(context.analyzer_version)} · Review schema ${escape(review.schema)}</p><p class="review-receipt">Build ${escape(context.build_commit)} (${escape(context.source_state||'not recorded')}) · Bundle SHA-256 ${escape(context.bundle_sha256)}</p><p class="review-receipt">Rulepack SHA-256 ${escape(context.rulepack_sha256||'Not recorded')}</p><p><strong>Detailed receipt below:</strong> ${escape(review.procedure)}. The displayed receipt is a view into the comparison, not selection of a producer recipe.</p>`:''}${changeSummaryMarkup(context?.changes,context?.allowed_change)}${procedureResultsMarkup(resultContext)}${conversionReviewMarkup(review,{compact:true})}${pairedDriftMarkup(runtime)}</html>`;
}
