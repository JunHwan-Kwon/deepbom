import {exactAxisPermutation} from '../web/lib/weight-permutation.js';
import assert from 'node:assert/strict';
import {weightSimilarity,roundFloatingValue,weightRegions} from '../web/lib/weight-similarity.js';
import {verifyWeightLineage,validateWeightLineage} from '../web/lib/weight-lineage.js';
import {bindLineageDeclaration,modelReach} from '../web/lib/lineage-declaration.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {analyzeOnnxModel} from '../web/onnx.js';
import {readMetadataModelFile} from '../web/lib/metadata-model-adapters.js';
import {model,node,tensor,valueInfo,float32} from './onnx-proto-fixture.mjs';
const stats=weightSimilarity([1,2,3],[2,4,6]);assert(Math.abs(stats.cosine-1)<1e-14);assert.equal(stats.relative_l2,1);
assert.equal(weightSimilarity([0,0],[0,0]).cosine,null);assert.equal(weightSimilarity([1,NaN],[1,2]).cosine,null);
assert(Math.abs(weightSimilarity([1e308,-1e308],[1e308,-1e308]).cosine-1)<1e-14);assert(Math.abs(weightSimilarity([1e-300,-1e-300],[1e-300,-1e-300]).cosine-1)<1e-14);
assert.equal(roundFloatingValue(1+2**-11),1);assert.equal(roundFloatingValue(1+3*2**-11),1+2**-9);assert.equal(roundFloatingValue(65520),Infinity);assert(Object.is(roundFloatingValue(-(2**-26)),-0));
const make=(dtype,raw)=>model([node('MatMul','m',['x','w'],['y'])],[tensor('w',dtype,[2,2],raw)],[valueInfo('x',dtype,[1,2])],[valueInfo('y',dtype,[1,2])],13);
const a=make(1,float32([1,1+2**-11,2,-2])),b=make(10,new Uint8Array([0,60,0,60,0,64,0,192]));
const verify=async(x,y,options={})=>validateWeightLineage(await verifyWeightLineage({baselineSource:x,candidateSource:y,baselineAnalysis:analyzeOnnxModel(x,'a.onnx'),candidateAnalysis:analyzeOnnxModel(y,'b.onnx'),...options}));
const r=await verify(a,b);assert.equal(r.status,'consistent');assert.equal(r.tensors[0].floating_conversion.destination,'FLOAT16');assert.equal(r.tensors[0].numerical_similarity.value_count,'4');assert.equal(r.weight_regions.regions[0].observed,'changed_values');
const changed=make(1,float32([2,3,4,5]));const ft=await verify(a,changed,{method:'fine_tune'});assert.equal(ft.status,'incomplete');assert.equal(ft.tensors[0].numerical_similarity.observed,'changed_values');
const raw=JSON.stringify({sha:'2'.repeat(40),cardData:{base_model:'publisher/base'}}),declaration={schema:'deepbom.lineage_declaration.v1',relation:'converted',parent:{repository:'publisher/base',revision:'1'.repeat(40),path:'a.onnx',artifact_sha256:r.baseline.sha256},child:{repository:'publisher/child',revision:'2'.repeat(40),path:'b.onnx',artifact_sha256:r.candidate.sha256},source:{url:'https://huggingface.co/api/models/publisher/child',sha256:sha256TextHex(raw),raw_text:raw}};
assert.equal(bindLineageDeclaration(declaration,r).status,'consistent_under_conversion_hypothesis');assert.throws(()=>bindLineageDeclaration({...declaration,child:{...declaration.child,artifact_sha256:'f'.repeat(64)}},r),/compared files/);
const bound=await verify(a,b,{declaration});assert(bound.declaration);assert.equal(bound.receipt_sha256.length,64);
const fine=bindLineageDeclaration({...declaration,relation:'fine_tune'},r);assert.equal(fine.status,'not_assessed_as_conversion');
function safe(values){const raw=Buffer.from(float32(values)),header=Buffer.from(JSON.stringify({w:{dtype:'F32',shape:[2,2],data_offsets:[0,raw.length]}})),prefix=Buffer.alloc(8);prefix.writeBigUInt64LE(BigInt(header.length));return Buffer.concat([prefix,header,raw]);}
const sa=safe([1,2,3,4]),sb=safe([1,2,3,5]),aa=(await readMetadataModelFile(new File([sa],'a.safetensors'),'safetensors',{scanMode:'structure'})).analysis,bb=(await readMetadataModelFile(new File([sb],'b.safetensors'),'safetensors',{scanMode:'structure'})).analysis;
const sr=validateWeightLineage(await verifyWeightLineage({baselineSource:sa,candidateSource:sb,baselineAnalysis:aa,candidateAnalysis:bb}));assert.equal(sr.status,'mismatch');assert.equal(sr.tensors[0].different_value_count,'1');
console.log(JSON.stringify({status:'passed',checks:['stable full-value cosine','zero/nonfinite boundaries','IEEE ties-even','FP16 conversion','fine-tuning observation','source and revision binding','declaration endpoint substitution rejection','SafeTensors actual values']}));

assert.equal(exactAxisPermutation([1,2,3,4],[3,4,1,2],[2,2]).status,'exact_axis_permutation');
assert.equal(exactAxisPermutation([0,0,0,0],[0,0,0,0],[2,2]).status,'ambiguous');
assert.equal(exactAxisPermutation([1,2,3,4],[2,1,4,3],[2,2],1).status,'exact_axis_permutation');
// The last values live beyond the first decoding window: never sample a prefix.
const length=1_048_580,largeA=new Float32Array(length).fill(1),largeB=new Float32Array(largeA);largeB[length-1]=2;
function largeSafe(values){const raw=Buffer.from(values.buffer),header=Buffer.from(JSON.stringify({w:{dtype:'F32',shape:[length],data_offsets:[0,raw.length]}})),prefix=Buffer.alloc(8);prefix.writeBigUInt64LE(BigInt(header.length));return Buffer.concat([prefix,header,raw]);}
const la=largeSafe(largeA),lb=largeSafe(largeB),lap=(await readMetadataModelFile(new File([la],'la.safetensors'),'safetensors',{scanMode:'structure'})).analysis,lbp=(await readMetadataModelFile(new File([lb],'lb.safetensors'),'safetensors',{scanMode:'structure'})).analysis;
const streamed=validateWeightLineage(await verifyWeightLineage({baselineSource:la,candidateSource:lb,baselineAnalysis:lap,candidateAnalysis:lbp}));
assert.equal(streamed.status,'mismatch');assert.equal(streamed.tensors[0].different_value_count,'1');assert.equal(streamed.coverage.compared_values,String(length));assert.equal(streamed.tensors[0].examples[0].index,length-1);
assert(Math.abs(streamed.tensors[0].numerical_similarity.relative_l2-1/Math.sqrt(length))<1e-12);
console.log(JSON.stringify({streaming:'passed',values:length,last_value_mutation_detected:true,permutation:'exact rows and columns; duplicate zero channels remain ambiguous'}));

// A real serialized FP32 quotient can round onto an integer tie. The strict
// half-step contract and an explicitly selected FP32 code contract differ.
const qdq=(x,s,q)=>[
 model([node('MatMul','mm',['x','w'],['y'])],[tensor('w',1,[1,1],float32([x]))],[valueInfo('x',1,[1,1])],[valueInfo('y',1,[1,1])],13),
 model([node('DequantizeLinear','dq',['w_quantized','s','z'],['wd']),node('MatMul','mm',['x','wd'],['y'])],[tensor('w_quantized',3,[1,1],Uint8Array.from([q])),tensor('s',1,[],float32([s])),tensor('z',3,[],Uint8Array.of(0))],[valueInfo('x',1,[1,1])],[valueInfo('y',1,[1,1])],13)
];
const qp=qdq(.05997810512781143,.0006414770614355803,94);
assert.equal((await verify(...qp)).status,'mismatch');
const fq=await verify(...qp,{method:'nearest_even_fp32'});assert.equal(fq.status,'consistent');assert.equal(fq.tensors[0].half_step_exceeded_count,'1');assert.equal(fq.tensors[0].rounding_mismatch_count,'0');
assert.equal((await verify(...qdq(.05997810512781143,.0006414770614355803,96),{method:'nearest_even_fp32'})).status,'mismatch');
const {nodeWithIntegerAttributes,int32,bytesField,message,stringField,varintField}=await import('./onnx-proto-fixture.mjs');
const gemm=model([nodeWithIntegerAttributes('Gemm','dense',['x','w'],['y'],{transB:1})],[tensor('w',1,[2,3],float32([1,2,3,4,5,6]))],[valueInfo('x',1,[1,3])],[valueInfo('y',1,[1,2])],13);
const mm=model([node('MatMul','dense',['x','w'],['y'])],[tensor('w',1,[3,2],float32([1,4,2,5,3,6]))],[valueInfo('x',1,[1,3])],[valueInfo('y',1,[1,2])],13);
const tr=await verify(gemm,mm);assert.equal(tr.status,'consistent');assert.equal(tr.tensors[0].transformation.kind,'gemm_transB_to_matmul');
const cv=model([node('Conv','c',['x','w','b'],['y'])],[tensor('w',1,[1,1,1,1],float32([1])),tensor('b',1,[1],float32([.125]))],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13);
const qc=model([node('QLinearConv','c_quant',['x','xs','xz','w_quantized','ws','wz','ys','yz','b_quantized'],['y'])],[tensor('w_quantized',3,[1,1,1,1],Uint8Array.of(2)),tensor('b_quantized',6,[1],int32([1])),...['xs','ws','ys'].map((n,i)=>tensor(n,1,[],float32([i===0?.25:.5]))),...['xz','wz','yz'].map(n=>tensor(n,3,[],Uint8Array.of(0)))],[valueInfo('x',3,[1,1,2,2])],[valueInfo('y',3,[1,1,2,2])],13);
const br=await verify(cv,qc);assert.equal(br.status,'consistent');assert.equal(br.parameter_coverage.bias.matched,1);assert.equal(br.tensors.find(t=>t.parameter_role==='bias').quantization.derivation[0].formula,'input_scale * weight_scale');
const constNode=message([node('Constant','constant',[],['w']),bytesField(5,message([stringField(1,'value'),bytesField(5,tensor('',1,[2,2],float32([1,2,3,4]))),varintField(20,4)]))]);
const cn=model([constNode,node('MatMul','m',['x','w'],['y'])],[],[valueInfo('x',1,[1,2])],[valueInfo('y',1,[1,2])],13);
assert.equal((await verify(cn,make(1,float32([1,2,3,4])))).status,'consistent');
console.log('FP32 quotient, Gemm transpose, derived INT32 bias and Constant promotion passed.');

const control=await verify(a,make(1,float32([-1,-2,-3,-4])),{method:'fine_tune'});
const controlled=await verify(a,changed,{method:'fine_tune',controls:{schema:'deepbom.lineage_controls.v1',controls:[{known_unrelated:true,label_source:'Synthetic independently assigned fixture',receipt:control}]}});
assert.equal(controlled.control_comparison.tensors[0].control_count,1);assert.equal(controlled.control_comparison.tensors[0].empirical_rank,1);
await assert.rejects(verify(a,changed,{method:'fine_tune',controls:{schema:'deepbom.lineage_controls.v1',controls:[{known_unrelated:true,label_source:'fixture',receipt:ft}]}}),/identity/);
console.log('Labelled controls: common reference binding and candidate substitution checks passed.');

// INT32 bias: schema-default zero is per scale, and singleton shape cautions
// must not discard an otherwise unambiguous decoded affine mapping.
const biasBase=model([node('Conv','c',['x','w','b'],['y'])],[tensor('w',1,[2,1,1,1],float32([1,2])),tensor('b',1,[2],float32([.125,.5]))],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,2,2,2])],13);
function biasDq({omit=false,singleton=false,badZero=false}={}) {
 const scale=singleton?[.125]:[.125,.25];
 return model([nodeWithIntegerAttributes('DequantizeLinear','bias_dq',['b_quantized','bs',...(omit?[]:['bz'])],['b'],{axis:0}),node('Conv','c',['x','w','b'],['y'])],[tensor('w',1,[2,1,1,1],float32([1,2])),tensor('b_quantized',6,[2],int32(singleton?[1,4]:[1,2])),tensor('bs',1,[scale.length],float32(scale)),...(omit?[]:[tensor('bz',6,singleton?[]:[2],int32(singleton?[badZero?1:0]:[0,0]))])],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,2,2,2])],13);
}
for(const options of [{omit:true},{singleton:true}]){
 const receipt=await verify(biasBase,biasDq(options));assert.equal(receipt.status,'consistent');assert.equal(receipt.parameter_coverage.bias.matched,1);
 if(options.singleton)assert.equal(receipt.tensors.find(t=>t.parameter_role==='bias').quantization.contract_cautions[0].schema_status,'fail');
}
assert.equal((await verify(biasBase,biasDq({singleton:true,badZero:true}))).parameter_coverage.bias.not_assessed,1);
console.log('INT32 DQ bias: omitted per-axis zero, singleton schema caution, and invalid nonzero rejection passed.');

// Actual MobileNet boundary values: FP32 scale serialization changes the
// intermediate quotient, but a fixed reference-range recipe predicts codes.
const rangeMax=.04469623044133186,rangeValue=-.02727525867521763,rangeScale=Math.fround(rangeMax/127);
const rangeBase=model([node('MatMul','m',['x','w'],['y'])],[tensor('w',1,[2,1],float32([rangeMax,rangeValue]))],[valueInfo('x',1,[1,2])],[valueInfo('y',1,[1,1])],13);
function rangeCandidate(last=-77,scale=rangeScale){return model([node('DequantizeLinear','dq',['w_quantized','s','z'],['wd']),node('MatMul','m',['x','wd'],['y'])],[tensor('w_quantized',3,[2,1],Uint8Array.from([127,last])),tensor('s',1,[],float32([scale])),tensor('z',3,[],Uint8Array.of(0))],[valueInfo('x',1,[1,2])],[valueInfo('y',1,[1,1])],13);}
const fixedRange=await verify(rangeBase,rangeCandidate(),{method:'symmetric_int8_range'});assert.equal(fixedRange.status,'consistent');assert.equal(fixedRange.tensors[0].range_scale_contract.serialized_scale_check,'all reconstructed scales round exactly to the serialized binary32 values');
const fp32Range=await verify(rangeBase,rangeCandidate(),{method:'nearest_even_fp32'});assert.equal(fp32Range.status,'mismatch');assert.equal(fp32Range.tensors[0].arithmetic_diagnostics.find(d=>d.method==='symmetric_int8_range').status,'match');
assert.equal((await verify(rangeBase,rangeCandidate(-75),{method:'symmetric_int8_range'})).status,'mismatch','Two-code mutation remains detected.');
assert.equal((await verify(rangeBase,rangeCandidate(-77,rangeScale*1.001),{method:'symmetric_int8_range'})).tensors[0].reason,'reference_range_scale_does_not_round_to_serialized_scale');
console.log('Reference-derived pre-serialization scale, whole-tensor arithmetic diagnostics, scale tamper and two-code mutation checks passed.');

const qgBase=model([nodeWithIntegerAttributes('Gemm','dense',['x','w','b'],['y'],{transB:1})],[tensor('w',1,[2,2],float32([.5,1,1.5,2])),tensor('b',1,[2],float32([.125,.25]))],[valueInfo('x',1,[1,2])],[valueInfo('y',1,[1,2])],13);
function qgCandidate({mutate=false,opset=1}={}){
 const bytes=model([nodeWithIntegerAttributes('QGemm','dense_quant',['x','as','az','w_quantized','ws','wz','b_quantized','ys','yz'],['y'],{transB:1},'com.microsoft')],[tensor('w_quantized',3,[2,2],Uint8Array.from([1,2,3,4])),tensor('b_quantized',6,[2],int32([mutate?3:1,2])),tensor('as',1,[],float32([.25])),tensor('ws',1,[2],float32([.5,.5])),tensor('az',3,[],Uint8Array.of(0)),tensor('wz',3,[2],Uint8Array.of(0,0)),tensor('ys',1,[],float32([.5])),tensor('yz',3,[],Uint8Array.of(0))],[valueInfo('x',3,[1,2])],[valueInfo('y',3,[1,2])],13);
 return message([bytes,bytesField(8,message([stringField(1,'com.microsoft'),varintField(2,opset)]))]);
}
const qgr=await verify(qgBase,qgCandidate(),{method:'nearest_even_fp32'});assert.equal(qgr.status,'consistent');assert.equal(qgr.parameter_coverage.weight.matched,1);assert.equal(qgr.parameter_coverage.bias.matched,1);
assert.equal((await verify(qgBase,qgCandidate({mutate:true}))).parameter_coverage.bias.out_of_bound,1);
assert.notEqual((await verify(qgBase,qgCandidate({opset:2}))).status,'consistent');
console.log('QGemm opset-1 per-column weights and INT32 bias; mutation and unsupported-opset exclusions passed.');

const mixedBase=model([node('Conv','c',['x','w','b'],['y'])],[tensor('w',1,[1,1,1,1],float32([1])),tensor('b',1,[1],float32([-.13102759420871735]))],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13);
const mixedCandidate=model([node('DequantizeLinear','dq',['b_quantized','bs','bz'],['b']),node('Conv','c',['x','w','b'],['y'])],[tensor('w',1,[1,1,1,1],float32([1])),tensor('b_quantized',6,[1],int32([-13837])),tensor('bs',1,[],float32([9.469022188568488e-6])),tensor('bz',6,[],int32([0]))],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13);
assert.equal((await verify(mixedBase,mixedCandidate,{method:'nearest_even_fp32'})).status,'mismatch');
const mixed=await verify(mixedBase,mixedCandidate,{method:'nearest_even_fp32',biasMethod:'nearest_even'});assert.equal(mixed.status,'consistent');assert.equal(mixed.hypothesis.bias_method,'nearest_even');
await assert.rejects(verify(mixedBase,mixedCandidate,{method:'qat',biasMethod:'nearest_even'}),/Bias arithmetic/);
console.log('Explicit weight/bias arithmetic separation and QAT exclusion passed.');

const {StreamingWeightSimilarity}=await import('../web/lib/weight-similarity.js');
for(const [a,b,expected]of [
 [[1e-308,1e-308,1e-308,1e-308],[2,0,0,0],1e308],
 [[1e308,-1e308],[-1e308,1e308],2],
 [[1e-300,-1e-300],[2e-300,-2e-300],1],
]){
 const stream=new StreamingWeightSimilarity();a.forEach((x,i)=>stream.add(x,b[i]));
 for(const metrics of [weightSimilarity(a,b),stream.finish()]){
  assert(metrics.relative_l2!==null);assert(Math.abs(metrics.relative_l2/expected-1)<1e-14);
  assert.equal(metrics.relative_l2_unavailable_reason,null);
 }
}
for(const [a,b]of [[[],[]],[[NaN],[NaN]]]){
 const stream=new StreamingWeightSimilarity();a.forEach((x,i)=>stream.add(x,b[i]));
 for(const metrics of [weightSimilarity(a,b),stream.finish()]){assert.equal(metrics.maximum_absolute_error,null);assert.equal(metrics.observed,'not_assessed');}
}
// Deterministic mixed scales and signs: streamed and two-pass metrics must agree.
let seed=283;const next=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32;};
const va=Array.from({length:20000},()=>Math.sign(next()-.5)*2**Math.floor(next()*100-50));
const vb=va.map(x=>x*(.5+next()));const stream=new StreamingWeightSimilarity();va.forEach((x,i)=>stream.add(x,vb[i]));
const batch=weightSimilarity(va,vb),incremental=stream.finish();
for(const metric of ['cosine','relative_l2','rmse','maximum_absolute_error'])assert(Math.abs(batch[metric]-incremental[metric])<=1e-12*Math.max(1,Math.abs(batch[metric])),metric);
console.log('Finite extreme relative distances, unassessed empty/nonfinite metrics and streaming equivalence passed.');

function doubleModel(value){const bytes=new Uint8Array(8);new DataView(bytes.buffer).setFloat64(0,value,true);return model([node('MatMul','m',['x','w'],['y'])],[tensor('w',11,[1,1],bytes)],[valueInfo('x',11,[1,1])],[valueInfo('y',11,[1,1])],13);}
const extreme=await verify(doubleModel(1e308),doubleModel(-1e308));
assert.equal(extreme.status,'mismatch');assert.equal(extreme.tensors[0].numerical_similarity.relative_l2,2);
assert.equal(extreme.tensors[0].maximum_absolute_error,null);
assert.equal(extreme.tensors[0].examples[0].absolute_error,null);
assert.deepEqual(extreme.tensors[0].examples[0].outside_binary64_range,['absolute_error']);
console.log('Finite FLOAT64 values with unrepresentable absolute difference retain a valid mismatch receipt.');

// A tiny changed coordinate must not vanish when its square underflows after
// normalization by an unrelated large coordinate. The distance still fits.
for(const tiny of [1e-200,1e-300]){
 const a=[1,0],b=[1,tiny],stream=new StreamingWeightSimilarity();a.forEach((x,i)=>stream.add(x,b[i]));
 for(const metric of [weightSimilarity(a,b),stream.finish()]){
  assert.equal(metric.observed,'changed_values');assert.equal(metric.relative_l2,tiny);
  assert(Math.abs(metric.rmse/(tiny/Math.SQRT2)-1)<1e-14);
 }
}
console.log('Representable tiny distances remain nonzero in batch and streamed metrics.');
