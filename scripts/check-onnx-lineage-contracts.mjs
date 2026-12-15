import assert from 'node:assert/strict';
import Ajv from 'ajv';
import {readFileSync} from 'node:fs';
import {analyzeOnnxModel} from '../web/onnx.js';
import {verifyWeightLineage,validateWeightLineage} from '../web/lib/weight-lineage.js';
import {model,node,nodeWithIntegerAttributes,tensor,valueInfo,float32} from './onnx-proto-fixture.mjs';
const schema=new Ajv({strict:false}).compile(JSON.parse(readFileSync('docs/schemas/deepbom-weight-lineage-v1.schema.json')));
let cases=0;
async function verify([a,b]){const r=validateWeightLineage(await verifyWeightLineage({baselineSource:a,candidateSource:b,baselineAnalysis:analyzeOnnxModel(a,'a.onnx'),candidateAnalysis:analyzeOnnxModel(b,'b.onnx'),method:'nearest_even_fp32'}));assert(schema(r),JSON.stringify(schema.errors));cases++;return r;}
function dynamic({perColumn=false,mutation=false,wrongScaleSource=false,cast=1,negativeScale=false,sharedScale=false,malformedScale=false}={}){
 const scales=perColumn?[.125,.25,.5]:[.125],codes=[1,2,3,4,5,6],values=codes.map((v,i)=>v*scales[perColumn?i%3:0]);
 const baseNodes=[node('MatMul','matmul',['x','w'],['y'])],baseWeights=[tensor('w',1,[2,3],float32(values))];
 const qNodes=[node('DynamicQuantizeLinear','q',['x'],['xq','xs','xz']),node('MatMulInteger','matmul_quant',['xq','w_quantized','xz','w_zero'],['yi']),nodeWithIntegerAttributes('Cast','cast',['yi'],['yf'],{to:cast}),node('Mul','scales',[wrongScaleSource?'other_scale':'xs','w_scale'],['product']),node('Mul','rescale',['yf','product'],['y'])];
 const qWeights=[tensor('w_quantized',3,[2,3],new Uint8Array(codes.map((x,i)=>x+(mutation&&i===2?2:0)))),tensor('w_scale',1,malformedScale?[2]:perColumn?[3]:[],float32(malformedScale?[.125,.25]:negativeScale?scales.map(v=>-v):scales)),tensor('w_zero',3,perColumn?[3]:[],new Uint8Array(scales.length))];
 if(wrongScaleSource)qWeights.push(tensor('other_scale',1,[],float32([1])));
 if(sharedScale){baseWeights.push(tensor('w_scale',1,perColumn?[3]:[],float32(scales.map(v=>v/2))));baseNodes.push(node('Identity','expose',['w_scale'],['exposed']));qNodes.push(node('Identity','expose',['w_scale'],['exposed']));}
 const inputs=[valueInfo('x',1,[1,2])],outputs=[valueInfo('y',1,[1,3])];if(sharedScale)outputs.push(valueInfo('exposed',1,perColumn?[3]:[]));
 return [model(baseNodes,baseWeights,inputs,outputs,14),model(qNodes,qWeights,inputs,outputs,14)];
}
for(const perColumn of [false,true]){const r=await verify(dynamic({perColumn}));assert.equal(r.status,'consistent');assert.equal(r.coverage.compared_values,'6');assert.deepEqual(r.coverage.excluded_quantization_parameters.candidate,['w_scale','w_zero']);assert.equal(r.tensors[0].quantization.axis,perColumn?1:null);}
const mutation=await verify(dynamic({perColumn:true,mutation:true}));assert.equal(mutation.status,'mismatch');assert.equal(mutation.tensors.find(t=>t.candidate==='w_quantized').rounding_mismatch_count,'1');
for(const options of [{wrongScaleSource:true},{cast:11},{negativeScale:true},{malformedScale:true}]){const r=await verify(dynamic(options));assert.notEqual(r.status,'consistent');assert.equal(r.tensors.find(t=>t.candidate==='w_quantized').status,'not_assessed');}
const shared=await verify(dynamic({sharedScale:true}));assert.equal(shared.status,'mismatch');assert(!shared.coverage.excluded_quantization_parameters.candidate.includes('w_scale'));
function gather({mutation=false,axisScale=false,extraUse=false}={}){
 const f=[.125,.25,.375,.5,.625,.75],q=[1,2,3,4,5,6];if(mutation)q[4]+=2;
 const nodes=[node('Gather','g',['embed_quantized','ids'],['gq']),nodeWithIntegerAttributes('DequantizeLinear','dq',['gq','scale','zero'],['y'],{axis:1})];if(extraUse)nodes.push(node('Identity','unexpected',['gq'],['also']));
 const inputs=[valueInfo('ids',7,[1])],outputs=[valueInfo('y',1,[1,3])];
 return [model([node('Gather','g',['embed','ids'],['y'])],[tensor('embed',1,[2,3],float32(f))],inputs,outputs,14),model(nodes,[tensor('embed_quantized',3,[2,3],new Uint8Array(q)),tensor('scale',1,axisScale?[3]:[],float32(axisScale?[.125,.125,.125]:[.125])),tensor('zero',3,axisScale?[3]:[],new Uint8Array(axisScale?3:1))],inputs,outputs,14)];
}
assert.equal((await verify(gather())).status,'consistent');assert.equal((await verify(gather({mutation:true}))).status,'mismatch');
for(const options of [{axisScale:true},{extraUse:true}])assert.equal((await verify(gather(options))).tensors.find(t=>t.candidate==='embed_quantized').status,'not_assessed');
function integer(value,dtype=7){const raw=new Uint8Array(8),view=new DataView(raw.buffer);if(dtype===7)view.setBigInt64(0,value,true);else view.setBigUint64(0,value,true);return model([node('Identity','id',['integer'],['y'])],[tensor('integer',dtype,[1],raw)],[],[valueInfo('y',dtype,[1])],14);}
for(const [dtype,n] of [[7,9007199254740993n],[7,-9223372036854775808n],[13,18446744073709551615n]]){
 assert.equal((await verify([integer(n,dtype),integer(n,dtype)])).status,'consistent');
 const changed=n===-9223372036854775808n?n+1n:n-1n;const r=await verify([integer(n,dtype),integer(changed,dtype)]);assert.equal(r.status,'mismatch');assert.equal(r.tensors[0].different_value_count,'1');assert.equal(r.tensors[0].maximum_absolute_error_decimal,'1');
}
console.log(JSON.stringify({status:'passed',cases,checks:['dynamic scalar and per-column scale paths','weight mutation','wrong activation-scale ownership','wrong Cast dtype','nonpositive and malformed scale','shared control remains checked','Gather embedding and mutation','ambiguous and per-axis Gather fail closed','INT64/UINT64 equality and one-unit changes beyond binary64 range']}));
