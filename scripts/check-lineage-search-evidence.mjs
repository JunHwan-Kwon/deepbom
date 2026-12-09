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
