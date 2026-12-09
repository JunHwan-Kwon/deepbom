import assert from 'node:assert/strict';
import Ajv from 'ajv';
import {readFileSync} from 'node:fs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {analyzeOnnxModel} from '../web/onnx.js';
import {verifyWeightLineage,validateWeightLineage,fp16Risk} from '../web/lib/weight-lineage.js';
import {model,node,nodeWithIntegerAttributes,tensor,valueInfo,float32,message,bytesField,stringField,varintField,varint} from './onnx-proto-fixture.mjs';
const root='.local-validation/weight-lineage';
mkdirSync(root,{recursive:true});
function fixture({layers=121,changed=-1,perAxis=false,omitZero=false,rename=false,values=null,quantized=null}={}){
 const baseNodes=[],candidateNodes=[],baseWeights=[],candidateWeights=[];
 for(let i=0;i<layers;i++){
  const w='layer'+i+'.weight',q=(rename?'renamed'+i:w)+'_quantized',s=w+'_scale',z=w+'_zero_point',out='v'+(i+1),input='v'+i;
  const fp=values||Array.from({length:16},(_,j)=>(j-8)/8),scales=perAxis?[.125,.25,.5,1]:[.125];
  const qs=quantized||fp.map((x,j)=>((v)=>{const f=Math.floor(v),r=v-f;return f+Number(r>.5||r===.5&&f%2!==0);})(x/scales[perAxis?j%4:0]));
  const codes=Uint8Array.from(qs,(x,j)=>x+(i===changed&&j===3?2:0));
  baseWeights.push(tensor(w,1,[4,4],float32(fp)));
  candidateWeights.push(tensor(q,3,[4,4],codes),tensor(s,1,perAxis?[4]:[],float32(scales)));
  if(!omitZero)candidateWeights.push(tensor(z,3,perAxis?[4]:[],new Uint8Array(scales.length)));
  candidateNodes.push(nodeWithIntegerAttributes('DequantizeLinear','dq'+i,[q,s,...(omitZero?[]:[z])],[w+'_dequantized'],{axis:1}));
  baseNodes.push(node('MatMul','matmul'+i,[input,w],[out]));
  candidateNodes.push(node('MatMul','matmul'+i,[input,w+'_dequantized'],[out]));
 }
 return [model(baseNodes,baseWeights,[valueInfo('v0',1,[1,4])],[valueInfo('v'+layers,1,[1,4])],13),
  model(candidateNodes,candidateWeights,[valueInfo('v0',1,[1,4])],[valueInfo('v'+layers,1,[1,4])],13)];
}
async function verify(pair,options={}){
 const [a,b]=pair;return validateWeightLineage(await verifyWeightLineage({baselineSource:a,candidateSource:b,
  baselineAnalysis:analyzeOnnxModel(a,'fp32.onnx'),candidateAnalysis:analyzeOnnxModel(b,'int8.onnx'),...options}));
}
// A quantization parameter may also be a real model parameter: never hide
// its numeric changes by classifying the initializer as auxiliary.
const sharedParameter=b=>model([nodeWithIntegerAttributes('QuantizeLinear','quant',['x','shared','zp'],['q'],{axis:1}),node('Conv','conv',['x','w','shared'],['y'])],
 [tensor('w',1,[1,1,1,1],float32([1])),tensor('shared',1,[1],float32([b])),tensor('zp',3,[1],new Uint8Array([0]))],
 [valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2]),valueInfo('q',3,[1,1,2,2])],13);
const shared=await verify([sharedParameter(1),sharedParameter(2)]);
assert.equal(shared.status,'mismatch');assert.equal(shared.coverage.out_of_bound,1);
assert.equal(shared.tensors.find(t=>t.candidate==='shared').different_value_count,'1');
assert(!shared.coverage.excluded_quantization_parameters.candidate.includes('shared'));
const pair=fixture(),started=performance.now(),good=await verify(pair);
const schemaCheck=new Ajv({strict:false}).compile(JSON.parse(readFileSync('docs/schemas/deepbom-weight-lineage-v1.schema.json')));assert(schemaCheck(good),JSON.stringify(schemaCheck.errors));
assert.equal(good.status,'consistent');assert.equal(good.coverage.matched,121);assert.equal(good.coverage.compared_values,'1936');
const bad=await verify(fixture({changed:63}));assert.equal(bad.status,'mismatch');assert.equal(bad.coverage.out_of_bound,1);
assert.equal(bad.tensors.find(t=>t.status==='out_of_bound').baseline,'layer63.weight');
assert.equal(bad.tensors[63].half_step_exceeded_count,'1');
assert.equal((await verify(fixture({layers:1,rename:true}))).status,'consistent','operator/port mapping survives initializer renames');
assert.equal((await verify(fixture({layers:1,omitZero:true}))).status,'consistent','omitted zero point is the dtype zero');
const axis=await verify(fixture({layers:1,perAxis:true}));assert.equal(axis.coverage.matched,1,'per-axis scales follow the last dimension');
for(const method of ['qat','adaround','unspecified']){
 const r=await verify(pair,{method});assert.equal(r.status,'incomplete');assert.equal(r.coverage.not_assessed,121);
 assert.equal(r.tensors[0].reason,'half_step_not_a_valid_derivation_test_for_'+method);
}
// Exact ties-to-even rejects an odd lattice point even at exactly half a step.
const ties=Array(16).fill(.0625);
assert.equal((await verify(fixture({layers:1,values:ties,quantized:Array(16).fill(0)}))).status,'consistent');
const odd=await verify(fixture({layers:1,values:ties,quantized:Array(16).fill(1)}));
assert.equal(odd.status,'mismatch');assert.equal(odd.tensors[0].half_step_exceeded_count,'0');assert.equal(odd.tensors[0].rounding_mismatch_count,'16');
const saturation=await verify(fixture({layers:1,values:Array(16).fill(100),quantized:Array(16).fill(127)}));
assert.equal(saturation.status,'mismatch');assert.equal(saturation.tensors[0].saturated_reference_count,'16');assert.equal(saturation.tensors[0].rounding_mismatch_count,'0');
const risk=fp16Risk([65504,65519,65520,-65520,0,2**-25,2**-24,2**-14-2**-25,NaN,Infinity]);
assert.equal(risk.overflow_to_infinity_count,2);assert.equal(risk.underflow_to_zero_count,1);
assert.equal(risk.rounded_subnormal_count,1);assert.equal(risk.nonfinite_count,2);
// Conv+BN: factor=2, folded weight=.5, folded bias=0.
const bn=message([node('BatchNormalization','bn',['c','gamma','beta','mean','variance'],['y']),
 bytesField(5,message([stringField(1,'epsilon'),message([varint(21),float32([0])]),varintField(20,1)]))]);
const before=model([node('Conv','conv',['x','w','bias'],['c']),bn],
 [tensor('w',1,[1,1,1,1],float32([.25])),tensor('bias',1,[1],float32([.5])),
 ...[['gamma',2],['beta',1],['mean',1],['variance',1]].map(([n,v])=>tensor(n,1,[1],float32([v])))],
 [valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13);
const after=model([node('DequantizeLinear','dq',['w_quantized','scale','zero'],['wdq']),node('Conv','conv',['x','wdq','bias'],['y'])],
 [tensor('w_quantized',3,[1,1,1,1],new Uint8Array([4])),tensor('scale',1,[],float32([.125])),tensor('zero',3,[],new Uint8Array([0])),tensor('bias',1,[1],float32([0]))],
 [valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13);
const folded=await verify([before,after],{foldBatchNorm:true});assert.equal(folded.status,'consistent');assert.equal(folded.coverage.folded_baseline_parameters.length,4);
assert.equal((await verify([before,after])).status,'mismatch');
// A Conv without serialized bias acquires a bias when BatchNorm is folded.
const noBias=model([node('Conv','conv',['x','w'],['c']),bn],
 [tensor('w',1,[1,1,1,1],float32([.25])),...[['gamma',2],['beta',2],['mean',1],['variance',1]].map(([n,v])=>tensor(n,1,[1],float32([v])))],
 [valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13);
const virtual=await verify([noBias,after],{foldBatchNorm:true});assert.equal(virtual.status,'consistent');assert(virtual.tensors.some(t=>t.matching_basis==='derived_zero_conv_bias_after_batchnorm_fold'));
// Missing/nonfinite weights and duplicate tensor identities cannot pass.
const nanPair=fixture({layers:1,values:Array(16).fill(NaN),quantized:Array(16).fill(0)});
assert.equal((await verify(nanPair)).status,'incomplete');
await assert.rejects(verify(pair,{mapping:[{baseline:'layer0.weight',candidate:'layer0.weight_quantized'},{baseline:'layer0.weight',candidate:'layer1.weight_quantized'}]}),/mapping/);
const empty=model([],[],[],[],13);assert.equal((await verify([empty,empty])).status,'incomplete');
for(const [name,bytes] of [['fp32',pair[0]],['int8',pair[1]],['tampered',fixture({changed:63})[1]]])writeFileSync(root+'/'+name+'.onnx',bytes);
writeFileSync(root+'/receipt.json',JSON.stringify(good,null,2)+'\n');
console.log(JSON.stringify({status:'passed',layers:121,one_tensor_mutation_detected:true,checks:['per_axis','omitted_zero','renamed_weight','QAT/AdaRound_boundary','ties_even','saturation','fp16_thresholds','conv_bn_fold'],elapsed_ms:Math.round(performance.now()-started)}));
