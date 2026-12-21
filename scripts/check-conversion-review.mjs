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
