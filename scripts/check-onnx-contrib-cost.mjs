import assert from 'node:assert/strict';
import { analyzeOnnxModel, estimateOnnxMacs } from '../web/onnx.js';
import { buildOnnxRuntimeShapeBinding } from '../web/lib/onnx-runtime-shape-binding.js';
import { getArtifactIrContext } from '../web/lib/artifact-ir-context.js';
import { createHash } from 'node:crypto';
import * as f from './onnx-proto-fixture.mjs';
import { buildMlBomDocument } from '../web/lib/report-mlbom.js';
import { buildEngineeringBundleArtifactFiles } from '../web/lib/report-evidence.js';
let checked=0;
function artifact(op, attrs, x, b, scales, {domain='com.microsoft',version=1,extra=[],y,scaleType=1,bType=2,scaleValues,extraAttrs={},outputs=true}={}) {
  const init=[f.tensor('b',bType,b,new Uint8Array(b.reduce((a,v)=>a*v,1)*(bType===1?4:1)))];
  const inputs=['x','b'];
  if(scales){inputs.push('s');init.push(f.tensor('s',scaleType,scales,scaleType===1?f.float32(scaleValues||Array(scales.reduce((a,v)=>a*v,1)).fill(1)):new Uint8Array(scales.reduce((a,v)=>a*v,1))));}
  for(const row of extra){inputs.push(row?.name||'');if(row)init.push(f.tensor(row.name,row.type,row.shape,row.raw));}
  const n=f.nodeWithIntegerAttributes(op,'subject',inputs,['y'],{...attrs,...extraAttrs},domain);
  const raw=f.message([f.model([n],init,[f.valueInfo('x',1,x)],outputs?[f.valueInfo('y',1,y)]:[f.valueInfoWithoutShape('y',1)],21),...(version==null?[]:[f.bytesField(8,f.message([f.stringField(1,domain),f.varintField(2,version)]))])]);
  const analysis=analyzeOnnxModel(raw,'contrib.onnx');checked++;
  return {analysis,raw,op:analysis.ops[0]};
}
function yes(r,expected){assert.equal(r.op.macs_status,'assessed',r.op.macs_reason);assert.equal(r.op.macs_decimal,String(expected));assert.equal(r.analysis.total_macs,Number(expected));}
function no(r){assert.equal(r.op.macs_status,'not_assessed',r.op.macs_reason);assert.equal(r.analysis.total_macs,null);}
// Independent multiplication count enumerates terms, not the production formula.
for(const m of [0,1,3])for(const k of [1,17,32,33])for(const n of [1,3])for(const bits of [2,3,4,8]) {
  let expected=0;for(let i=0;i<m;i++)for(let j=0;j<n;j++)for(let z=0;z<k;z++)expected++;
  const groups=Math.ceil(k/16),r=artifact('MatMulNBits',{K:k,N:n,block_size:16,bits},[m,k],[n,groups,2*bits],[n,groups],{y:[m,n]});
  yes(r,expected);assert.equal(r.op.onnx_contrib_packing.padding_bits_decimal,String(n*(groups*16-k)*bits));
}
for(const k of [1,17,33])for(const n of [1,3])for(const transB of [0,1])for(const quant_type of [0,1]) {
  const inner=transB?k:n,out=transB?n:k,r=artifact('MatMulBnb4',{K:k,N:n,block_size:32,quant_type,transB},[2,inner],[Math.ceil(k*n/2)],[Math.ceil(k*n/32)],{y:[2,out]});
  yes(r,2*k*n);assert.equal(r.op.onnx_contrib_packing.padding_bits_decimal,String(k*n%2*4));
}
for(const transA of [0,1])for(const transB of [0,1])for(const transBatchA of [0,1])for(const transBatchB of [0,1]) {
  // Start with logical A=[2,3,4], B=[2,4,5], independently invert the declared permutations.
  function source(batch,m,k,t,tb){const s=t?[batch,k,m]:[batch,m,k];return tb?[s[1],s[0],s[2]]:s;}
  const r=artifact('FusedMatMul',{transA,transB,transBatchA,transBatchB},source(2,3,4,transA,transBatchA),source(2,4,5,transB,transBatchB),null,{bType:1,y:[2,3,5]});
  yes(r,120);
}
const valid=()=>artifact('MatMulNBits',{K:17,N:3,block_size:16,bits:4},[2,17],[3,2,8],[3,2],{y:[2,3]});
for(const options of [{domain:'example.org'},{version:2},{version:null},{scaleType:2},{bType:1},{y:[2,4]},{extraAttrs:{unknown_layout:1}},{scaleValues:[1,1,-1,1,1,1]}])
 no(artifact('MatMulNBits',{K:17,N:3,block_size:16,bits:4},[2,17],[3,2,8],[3,2],{y:[2,3],...options}));
for(const [b,s] of [[[3,2,7],[3,2]],[[3,2,8],[6]],[[3,2,8],[3,1]]])no(artifact('MatMulNBits',{K:17,N:3,block_size:16,bits:4},[2,17],b,s,{y:[2,3]}));
for(const block_size of [0,15,24])no(artifact('MatMulNBits',{K:17,N:3,block_size,bits:4},[2,17],[3,2,8],[3,2],{y:[2,3]}));
for(const shape of [[3,1],[3,2]]){
 const r=artifact('MatMulNBits',{K:17,N:3,block_size:16,bits:4},[2,17],[3,2,8],[3,2],{y:[2,3],extra:[{name:'z',type:2,shape,raw:new Uint8Array(shape.reduce((a,b)=>a*b,1))}]});
 if(shape[1]===1)yes(r,102);else no(r);
}
for(const value of [0,2]){
 const r=artifact('MatMulNBits',{K:17,N:3,block_size:16,bits:4},[2,17],[3,2,8],[3,2],{y:[2,3],extra:[null,{name:'g',type:6,shape:[17],raw:f.int32(Array(17).fill(value))}]});
 if(value===0)yes(r,102);else no(r);
}
// Domain/function collision cannot inherit an ORT implementation's meaning.
const tensor=(shape,dtype='FLOAT32')=>({shape,dtype,shapeDeclared:true,valueKind:'tensor'});
const direct={opType:'FusedMatMul',domain:'com.microsoft',inputs:['x','b'],outputs:['y'],attributes:new Map()};
const map=new Map([['x',tensor([2,3])],['b',tensor([3,4])],['y',tensor([2,4])]]);
assert.equal(estimateOnnxMacs(direct,map,{importedOpset:1,modelLocalFunction:true}).status,'not_assessed');
// Unknown shape is closed only by bound observations, retaining the opset and typed attrs.
const {analysis,raw}=valid();analysis.model_sha256=createHash('sha256').update(raw).digest('hex');
for(const t of analysis.tensors)if(['x','y'].includes(t.name)){t.shape[0]=-1;t.type_proto=null;}
analysis.ops[0].macs=null;analysis.ops[0].macs_decimal=null;analysis.ops[0].macs_status='not_assessed';
const bound=buildOnnxRuntimeShapeBinding(analysis,{backend:'wasm',input_contracts:[{input_name:'x',executed_shape:[2,17]}],output_contracts:[{output_name:'y',executed_shape:[2,3]}]});
assert.equal(bound.runtime_bound_complete_macs_decimal,'102',JSON.stringify(bound.remaining_mac_residuals));
const grouped=artifact('MatMulNBits',{K:17,N:3,block_size:16,bits:4},[2,17],[3,2,8],[3,2],{y:[2,3],extra:[null,{name:'g',type:6,shape:[17],raw:f.int32(Array(17).fill(0))}]}).analysis;
for(const t of grouped.tensors)if(['x','y'].includes(t.name)){t.shape[0]=-1;t.type_proto=null;}
grouped.ops[0].macs=null;grouped.ops[0].macs_decimal=null;grouped.ops[0].macs_status='not_assessed';
const groupedRuntime=buildOnnxRuntimeShapeBinding(grouped,{backend:'wasm',input_contracts:[{input_name:'x',executed_shape:[2,17]}],output_contracts:[{output_name:'y',executed_shape:[2,3]}]});
assert.equal(groupedRuntime.runtime_bound_complete_macs_decimal,'102');
grouped.ops[0].onnx_overload='private';
assert.equal(buildOnnxRuntimeShapeBinding(grouped,{backend:'wasm',input_contracts:[{input_name:'x',executed_shape:[2,17]}],output_contracts:[{output_name:'y',executed_shape:[2,3]}]}).runtime_bound_complete_macs_decimal,null);
const complete=valid();complete.analysis.model_sha256=createHash('sha256').update(complete.raw).digest('hex');
const ir=getArtifactIrContext(complete.analysis,{sha256:complete.analysis.model_sha256,size:complete.raw.length,filename:'contrib.onnx',format:'onnx'});
assert(ir.artifact_ir);assert.equal(complete.analysis.mac_assessment.status,'assessed');
const bundle = a => buildEngineeringBundleArtifactFiles(a, {
  reportContext:{identity:{filename:a.filename,format:'onnx'}}, rawEvidenceContext:{identity:{filename:a.filename,format:'onnx'}},
  mlBomDocument:buildMlBomDocument(a,{hash:a.model_sha256||''}) });
assert(bundle(complete.analysis).some(f=>f.name==='engineering_evidence.json'));
const tampered=structuredClone(complete.analysis);tampered.ops[0].onnx_contrib_packing.padding_bits_decimal='0';
assert.throws(()=>bundle(tampered),/CF-DOMAIN-001/);
console.log(`ONNX contrib cost: ${checked} serialized artifacts; pinned domain/opset, transposes, block padding, NF4/FP4 storage, malformed companions, runtime closure and IR passed.`);
