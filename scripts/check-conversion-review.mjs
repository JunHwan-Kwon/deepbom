import assert from 'node:assert/strict';
import {buildConversionReview,conversionReviewDocument} from '../web/lib/conversion-review.js';
import {summarizeWeightLineage} from '../web/lib/weight-lineage-summary.js';
const receipt={receipt_sha256:'r'.repeat(64),baseline:{filename:'<img src=x onerror=alert(1)>',sha256:'a'.repeat(64)},candidate:{filename:'candidate.onnx',sha256:'b'.repeat(64)},hypothesis:{method:'nearest_even_fp32'},
 tensors:[{shape:[2],status:'match',compared_value_count:'2',quantization:{scales:[.1],zero_points:[0],range:[0,255]}}],
 coverage:{matched:1,out_of_bound:0,unmatched:0,not_assessed:0,compared_values:'2',unmatched_baseline:['unpaired'],other_tensor_scopes:[]}};
const graph={format:'onnx',tensors:[{index:0,name:'x',shape:[1,3,32,32]},{index:1,name:'w',shape:[16,3,3,3],is_initializer:true},{index:2,name:'y',shape:[1,16,30,30]}],
 inputs:[{name:'x'}],outputs:[{name:'y'}],ops:[{index:0,name:'Conv',inputs:[0,1],input_names:['x','w'],outputs:[2],output_names:['y'],onnx_attributes:[{name:'kernel_shape',int_values:[3,3]}]}]};
const changed=structuredClone(graph);changed.ops[0].onnx_attributes[0].int_values=[5,5];
const before=JSON.stringify(receipt);
const report=buildConversionReview({receipt,baselineAnalysis:graph,candidateAnalysis:changed});
assert.equal(JSON.stringify(receipt),before);
assert.deepEqual(report.summary,summarizeWeightLineage(receipt));
assert.equal(report.structure.differences.find(d=>d.field==='kernel').candidate[0][0],'5 × 5');
assert.equal(report.ranges.parameters.zero,1);
assert.equal(report.summary.coverage.complete,false,'a match must not close reference gaps');
const html=conversionReviewDocument(report);assert(!html.includes('<img src=x'));assert(html.includes('&lt;img'));assert(html.includes('No acceptance policy selected'));assert(html.includes('1 unmatched reference tensors'));
const weightOnly=buildConversionReview({receipt,baselineAnalysis:{},candidateAnalysis:{}});assert.equal(weightOnly.structure.available,false);assert.equal(weightOnly.structure.differences.length,0);
const policy={policy:{label:'Full reference'},decision:'HOLD',reasons:['reference_gap']};
assert.equal(buildConversionReview({receipt,policy,baselineAnalysis:graph,candidateAnalysis:graph}).policy.decision,'HOLD');
assert(!conversionReviewDocument(report).includes('<script'));
const folded=structuredClone(receipt);folded.hypothesis.fold_batchnorm=true;
assert.match(conversionReviewDocument(buildConversionReview({receipt:folded,baselineAnalysis:graph,candidateAnalysis:graph})),/Enabled parameter folding/);
const versioned={...policy,policy:{...policy.policy,id:'full_reference',version:'1',sha256:'c'.repeat(64)}};
assert.match(conversionReviewDocument(buildConversionReview({receipt,policy:versioned,baselineAnalysis:graph,candidateAnalysis:graph})),/Policy full_reference v1/);
const exceedance=structuredClone(receipt);exceedance.tensors[0].numerical_domain={dtype:'INT32',precast_out_of_range:'1',saturation_contradictions:'0'};
assert.equal(summarizeWeightLineage(exceedance).numerical.status,'review_required','a reproduced INT32 exceedance must remain visible without another caution');
console.log('Conversion review: exact receipt projection, real attribute differences, range accounting, unassessed scope, policy separation and escaped exports passed.');

const {comparisonProcedurePlan,procedureWarning,procedureBlocked,procedureOutcome,procedureHeadline}=await import('../web/lib/comparison-procedures.js');
const onnx={format:'onnx',tensors:[{dtype:'FLOAT32'}]},int8={format:'onnx',tensors:[{dtype:'INT8'}]};
const plan=comparisonProcedurePlan(onnx,int8);assert.deepEqual(plan.methods,['nearest_even','nearest_even_fp32','symmetric_int8_range']);
assert.equal(procedureWarning(plan,'nearest_even'),'','Exact quotient is applicable to affine INT8, not FP16-only');
assert.match(procedureWarning(plan,'gguf_scalar_reference'),/requires two GGUF/);assert(procedureBlocked(plan,'gguf_scalar_reference'));assert(!procedureBlocked(plan,'nearest_even'));
assert.deepEqual(comparisonProcedurePlan(onnx,{format:'onnx',tensors:[{dtype:'FLOAT16'}]}).methods,['nearest_even']);
const gguf={format:'gguf',tensors:[{dtype:'Q4_0'}]};assert.equal(comparisonProcedurePlan(gguf,gguf).methods.length,2);
assert.match(procedureWarning(comparisonProcedurePlan(gguf,gguf),'nearest_even'),/does not test/);
assert.deepEqual(comparisonProcedurePlan(onnx,gguf).methods,['unspecified']);
const fp8={format:'safetensors',tensors:[{name:'w',dtype:'F8_E4M3',shape:[256,128]},{name:'w_scale',dtype:'BF16',shape:[256,1]}]};
const bf16={format:'safetensors',tensors:[{name:'w',dtype:'BF16',shape:[256,128]}]};assert.equal(comparisonProcedurePlan(bf16,fp8).methods.length,4);assert.deepEqual(comparisonProcedurePlan(onnx,fp8).methods,['unspecified']);
const block=structuredClone(fp8);block.tensors[1]={name:'w_scale_inv',dtype:'BF16',shape:[2,1]};assert.deepEqual(comparisonProcedurePlan(bf16,block).methods,['fp8_e4m3fn_block128_reciprocal']);
block.tensors[1].dtype='F32';assert.deepEqual(comparisonProcedurePlan(bf16,block).methods,['unspecified']);
const out=procedureOutcome(receipt);assert.equal(out.outcome,'agreement');assert.equal(out.reference_gaps,1);
const partial=structuredClone(receipt);partial.coverage.not_assessed=1;assert.equal(procedureOutcome(partial).outcome,'incomplete');
const emptyReceipt=structuredClone(receipt);emptyReceipt.tensors=[];emptyReceipt.coverage.matched=0;assert.equal(procedureOutcome(emptyReceipt).outcome,'incomplete');
const differing=structuredClone(receipt);differing.coverage.out_of_bound=1;assert.equal(procedureOutcome(differing).outcome,'differences');
assert.match(procedureHeadline([procedureOutcome(differing),out]),/agree under/);assert.match(procedureHeadline([procedureOutcome(differing)]),/No tested procedure/);
const context={created_at:'2026-12-22T00:00:00.000Z',analyzer_version:'2.9.2',build_commit:'a'.repeat(40),bundle_sha256:'b'.repeat(64),mode:'storage_planned',plan,outcomes:[procedureOutcome(differing),out],warning:'<script>bad</script>'};
const doc=conversionReviewDocument(report,{context});assert(doc.includes(context.created_at));assert(doc.includes('Analyzer 2.9.2'));assert(doc.includes('before numerical comparison'));assert(!doc.includes('<script>bad'));assert(doc.includes('Differences under this procedure'));assert(doc.includes('All assessed candidate records agree'));
console.log('Procedure planning: INT8/FP16/GGUF/FP8 scale applicability, incomplete/empty comparisons, policy separation and report context passed.');

const {preferredProcedureIndex}=await import('../web/lib/comparison-procedures.js');
const difference={...out,outcome:'differences',different:4};
assert.equal(preferredProcedureIndex([difference,{...out,method:'symmetric_int8_range'}]),1);
assert.equal(preferredProcedureIndex([difference,{...difference,different:2}]),1);
assert.equal(preferredProcedureIndex([{...out,outcome:'incomplete',compared_values:'0',unassessed:20},difference]),1);
assert.equal(preferredProcedureIndex([{...difference,unassessed:19,different:1},difference]),1);
assert.equal(preferredProcedureIndex([out,out]),0);
assert.equal(preferredProcedureIndex([]),-1);
assert(doc.indexOf('Results for every tested procedure')<doc.indexOf('1. Files and calculation'));
console.log('Default receipt: agreement, inspection scope, discrepancy count and stable ties; exported procedure table precedes detail.');

// Presentation must not turn name hints or high cosine into producer history.
const {comparisonPreflight,trainingNameHints}=await import('../web/lib/comparison-procedures.js');
const hinted={format:'tflite',tensors:[{name:'layer/FakeQuantWithMinMaxVars',dtype:'UINT8'},{name:'layer/Fold/bias',dtype:'INT32'}]};
assert.deepEqual(trainingNameHints(hinted),{fake_quant:1,fold:1});
assert(comparisonProcedurePlan({format:'tflite'},hinted).methods.includes('qat'));
assert(!comparisonProcedurePlan({format:'tflite'},hinted).methods.includes('symmetric_int8_range'));
assert(comparisonPreflight({inputs:[{shape:[1,1,28,28]}]},{inputs:[{shape:['N',3,224,224]}]}).warnings.some(w=>w.includes('shapes differ')));
assert(!comparisonPreflight({inputs:[{shape:[1,3,224,224]}]},{inputs:[{shape:['N',3,224,224]}]}).warnings.length);
const observationReceipt={...receipt,hypothesis:{method:'qat'},tensors:[{shape:[2],status:'not_assessed',compared_value_count:'2',maximum_error_steps:50,numerical_similarity:{cosine:.99}}]};
assert.equal(procedureOutcome(observationReceipt).outcome,'observations');
assert.match(summarizeWeightLineage(observationReceipt).arithmetic,/observations only/);
const stats=summarizeWeightLineage({...receipt,tensors:[{maximum_error_steps:0,numerical_similarity:{cosine:0}},{maximum_error_steps:100,numerical_similarity:{cosine:1}},{maximum_error_steps:null,numerical_similarity:{cosine:null}}]}).observations;
assert.equal(stats.cosine.median,.5);assert.equal(stats.cosine.count,2);assert.equal(stats.maximum_error_steps.p90,90);
console.log('Observed distributions, QAT-only semantics, name hints and symbolic-axis interface warnings passed.');

assert.match(conversionReviewDocument(buildConversionReview({receipt:observationReceipt,baselineAnalysis:graph,candidateAnalysis:graph})),/Observations only; no conversion verdict/);
assert.match(conversionReviewDocument(buildConversionReview({receipt,policy:{...versioned,decision:'ACCEPT'},baselineAnalysis:graph,candidateAnalysis:graph})),/Policy conditions satisfied/);
