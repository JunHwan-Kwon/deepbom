import assert from 'node:assert/strict';
import Ajv from 'ajv';
import {readFileSync} from 'node:fs';
import {analyzeOnnxModel} from '../web/onnx.js';
import {verifyWeightLineage,validateWeightLineage} from '../web/lib/weight-lineage.js';
import {model,node,nodeWithIntegerAttributes,tensor,valueInfo,float32,bytesField,stringField,varintField,message} from './onnx-proto-fixture.mjs';
const schema=new Ajv({strict:false}).compile(JSON.parse(readFileSync('docs/schemas/deepbom-weight-lineage-v1.schema.json')));
let cases=0;
const f=(n,shape,v)=>tensor(n,1,shape,float32(v));
const int64=v=>{const b=new Uint8Array(v.length*8),d=new DataView(b.buffer);v.forEach((x,i)=>d.setBigInt64(i*8,BigInt(x),true));return b;};
async function check(a,b,options={}){const r=validateWeightLineage(await verifyWeightLineage({baselineSource:a,candidateSource:b,baselineAnalysis:analyzeOnnxModel(a,'reference.onnx'),candidateAnalysis:analyzeOnnxModel(b,'candidate.onnx'),method:'nearest_even_fp32',foldBatchNorm:true,...options}));assert(schema(r),JSON.stringify(schema.errors));cases++;return r;}
function convPair({chain='add',mutation='',branch=false,badBroadcast=false,training=false,retained=false}={}){
 const shape=[1,2,2,2],ins=[valueInfo('x',1,shape)],outs=[valueInfo('y',1,shape)],w=[1,2],bias=[3,4],scale=[2,3];
 const nodes=[node('Conv','conv',['x','w'],['c'])],weights=[f('w',[2,1,1,1],w)],groups=2;
 // Conv group attribute is immaterial to parameter arithmetic; valid group=2 fixtures.
 nodes[0]=nodeWithIntegerAttributes('Conv','conv',['x','w'],['c'],{group:groups});
 let source='c',expectedW=[...w],expectedB=[0,0];
 if(chain==='bn' || chain==='bn_mul_add'){
  weights.push(f('g',[2],[1,1]),f('beta',[2],[0,0]),f('mean',[2],[0,0]),f('var',[2],[1,1]));
  nodes.push(nodeWithIntegerAttributes('BatchNormalization','bn',[source,'g','beta','mean','var'],['bnout'],{training_mode:training?1:0}));source='bnout';
  const factor=Math.fround(1/Math.fround(Math.sqrt(Math.fround(1+Math.fround(1e-5)))));expectedW=expectedW.map(x=>Math.fround(x*factor));
 }
 if(chain==='bn_mul_add'){
  weights.push(f('mul',[1,2,1,1],scale));nodes.push(node('Mul','mul',[source,'mul'],['scaled']));source='scaled';expectedW=expectedW.map((x,i)=>Math.fround(x*scale[i]));
 }
 if(chain.includes('add')){
  weights.push(f('add',badBroadcast?[2]:[1,2,1,1],bias));nodes.push(node('Add','add',[source,'add'],['y']));expectedB=bias;
 }else nodes[nodes.length-1]=nodeWithIntegerAttributes('BatchNormalization','bn',['c','g','beta','mean','var'],['y'],{training_mode:training?1:0});
 if(branch){nodes.push(node('Identity','branch',['c'],['also']));outs.push(valueInfo('also',1,shape));}
 if(retained)return [model(nodes,weights,ins,outs,14),model(nodes,weights,ins,outs,14)];
 if(mutation==='weight')expectedW[1]=Math.fround(expectedW[1]+.25);if(mutation==='bias')expectedB[1]+=1;
 const candidate=model([nodeWithIntegerAttributes('Conv','conv_quant',['x','fused_w','fused_b'],['y'],{group:groups})],[f('fused_w',[2,1,1,1],expectedW),f('fused_b',[2],expectedB)],ins,[valueInfo('y',1,shape)],14);
 return [model(nodes,weights,ins,outs,14),candidate];
}
for(const chain of ['add','bn','bn_mul_add']){
 assert.equal((await check(...convPair({chain}))).status,'consistent');
 for(const mutation of ['weight','bias'])assert.equal((await check(...convPair({chain,mutation}))).status,'mismatch');
}
for(const options of [{branch:true},{badBroadcast:true},{chain:'bn',training:true}])assert.notEqual((await check(...convPair(options))).status,'consistent');
for(const chain of ['add','bn','bn_mul_add'])assert.equal((await check(...convPair({retained:true,chain}))).status,'consistent');
function layoutPair({mutation=false,badShape=false}={}){
 const ins=[valueInfo('x',1,[1,2])],out=[valueInfo('y',1,[1,2])];
 const a=model([node('Reshape','reshape',['w','shape'],['reshaped']),node('MatMul','mul',['x','reshaped'],['y'])],[f('w',[4],[1,2,3,4]),tensor('shape',7,[2],int64(badShape?[3,2]:[2,2]))],ins,out,14);
 const b=model([node('MatMul','mul_quant',['x','other'],['y'])],[f('other',[2,2],[1,2,3,mutation?5:4])],ins,out,14);return [a,b];
}
assert.equal((await check(...layoutPair())).status,'consistent');assert.equal((await check(...layoutPair({mutation:true}))).status,'mismatch');assert.notEqual((await check(...layoutPair({badShape:true}))).status,'consistent');
function sliceNode(name,output){const attrs={starts:[0n],ends:[9223372036854775807n],axes:[0n]};return message([...['x'].map(v=>stringField(1,v)),stringField(2,output),stringField(3,name),stringField(4,'Slice'),...Object.entries(attrs).map(([key,v])=>bytesField(5,message([stringField(1,key),...v.map(x=>varintField(8,x)),varintField(20,7)])))]);}
function slicePair(mutation=false){const ins=[valueInfo('x',1,[2])],out=[valueInfo('y',1,[2]),valueInfo('z',1,[2])];return [model([sliceNode('a','y'),sliceNode('b','z')],[],ins,out,9),model([node('Slice','a',['x','starts','ends','axes'],['y']),node('Slice','b',['x','starts','ends','axes'],['z'])],[tensor('starts',7,[1],int64([0])),tensor('ends',7,[1],int64([9223372036854775807n-(mutation?1n:0n)])),tensor('axes',7,[1],int64([0]))],ins,out,14)];}
assert.equal((await check(...slicePair())).status,'consistent');const sliced=await check(...slicePair(true));assert.equal(sliced.status,'mismatch');assert.equal(sliced.tensors.find(t=>t.candidate==='ends').maximum_absolute_error_decimal,'1');
// A shared initializer cannot choose one of two different folded Conv paths.
const sharedInput=[valueInfo('x',1,[1,1,1,1])],sharedOutput=[valueInfo('y',1,[1,1,1,1]),valueInfo('z',1,[1,1,1,1])];
const sharedRef=model([node('Conv','first',['x','w'],['a']),node('Add','add_a',['a','add_a'],['y']),node('Conv','second',['x','w'],['b']),node('Add','add_b',['b','add_b'],['z'])],[f('w',[1,1,1,1],[2]),f('add_a',[1,1,1,1],[3]),f('add_b',[1,1,1,1],[5])],sharedInput,sharedOutput,14);
const sharedCandidate=model([node('Conv','first_quant',['x','fused_w','bias_a'],['y']),node('Conv','second_quant',['x','fused_w','bias_b'],['z'])],[f('fused_w',[1,1,1,1],[2]),f('bias_a',[1],[3]),f('bias_b',[1],[5])],sharedInput,sharedOutput,14);
assert.notEqual((await check(sharedRef,sharedCandidate)).status,'consistent','shared Conv weights require explicit separate correspondence');
console.log(JSON.stringify({status:'passed',cases,checks:['renamed Conv/BN/Mul/Add and folded zero bias','weight and bias mutations','branch and invalid broadcast fail closed','training BatchNorm excluded','retained transforms','constant reshape and invalid shapes','shared Slice attributes preserve INT64_MAX and one-unit mutation']}));
