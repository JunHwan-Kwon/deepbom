import assert from 'node:assert/strict';
import {analyzeOnnxModel} from '../web/onnx.js';
import {buildOnnxRuntimeShapeBinding} from '../web/lib/onnx-runtime-shape-binding.js';
import * as f from './onnx-proto-fixture.mjs';
const attrs = values => Object.entries(values).map(([name,value]) => f.bytesField(5,f.message([
 f.stringField(1,name),f.varintField(20,Array.isArray(value)?7:typeof value==='string'?3:2),
 ...(Array.isArray(value)?value.map(v=>f.varintField(8,BigInt.asUintN(64,BigInt(v)))):[typeof value==='string'?f.stringField(4,value):f.varintField(3,BigInt.asUintN(64,BigInt(value)))])
])));
const node=(op,name,inputs,outputs,a={})=>f.message([f.node(op,name,inputs,outputs),...attrs(a)]);
const valueInfo=(name,shape)=>f.message([f.stringField(1,name),f.bytesField(2,f.bytesField(1,f.message([f.varintField(1,1),f.bytesField(2,f.message(shape.map(d=>f.bytesField(1,typeof d==='string'?f.stringField(2,d):f.varintField(1,d)))))])))]);
function model(a={}, {pool=false,opset=18,dynamic=false}={}) {
 const batch=dynamic?'batch':1;
 const nodes=[node(pool?'MaxPool':'Conv','first',pool?['x']:['x','w'],['y'],a),node('Conv','second',['y','u'],['z'])];
 const c=pool?2:4;
 return f.model(nodes,[f.tensor('w',1,[4,2,3],f.float32(Array(24).fill(1))),f.tensor('u',1,[4,c,1],f.float32(Array(4*c).fill(1)))],[valueInfo('x',[batch,2,5])],[valueInfo('y',[batch,c,3]),valueInfo('z',[batch,4,3])],opset);
}
const invalid=[{strides:0},{strides:[0]},{strides:[]},{strides:[1,1]},{dilations:[0]},{dilations:[]},{pads:[-1,0]},{pads:[0]},{kernel_shape:[2]},{kernel_shape:[]},{auto_pad:'INVALID'},{auto_pad:'SAME_UPPER',pads:[0,0]},{group:'1'},{fictional:1}];
let checked=0;
function blocked(bytes,label) {
 const a=analyzeOnnxModel(bytes,'invalid.onnx');
 assert.equal(a.total_macs,null,label+' complete total');
 for(const op of a.ops)if(op.name==='Conv')assert.equal(op.macs,null,label+' per-op');
 assert(a.tensors.find(t=>t.name==='y').contract_status==='invalid',label+' source output');
 assert(a.tensors.find(t=>t.name==='z').contract_status==='invalid',label+' downstream output');
 a.model_sha256='a'.repeat(64);
 const bound=buildOnnxRuntimeShapeBinding(a,{});assert.equal(bound.runtime_bound_complete_macs_decimal,null,label+' runtime binding');
 assert.equal(a.dynamic_shape_cost_contract.total_macs_formula ?? null,null,label+' symbolic resurrection');
 checked++;
}
for(const a of invalid)blocked(model(a),JSON.stringify(a));
blocked(model({}, {opset:0}),'invalid opset');
for(const a of [{strides:[0]},{strides:0},{kernel_shape:[2]}])blocked(model(a,{dynamic:true}),'symbolic '+JSON.stringify(a));
for(const a of [{strides:[0]},{dilations:[0]},{pads:[0]},{strides:0}])blocked(model({kernel_shape:[3],...a},{pool:true}),'pool '+JSON.stringify(a));
for(const a of [{},{strides:[1]},{dilations:[1]},{kernel_shape:[3]},{pads:[0,0]},{auto_pad:'VALID'}]) {
 const result=analyzeOnnxModel(model(a),'valid.onnx');assert.equal(result.total_macs,120);checked++;
}
const mm=f.model([node('MatMul','bad',['x','w','x'],['y'])],[],[f.valueInfo('x',1,[2,3]),f.valueInfo('w',1,[3,4])],[f.valueInfo('y',1,[2,4])],18);
assert.equal(analyzeOnnxModel(mm,'extra-input.onnx').total_macs,null);checked++;
console.log(`ONNX invalid cost propagation: ${checked} serialized-model cases; schemas, spatial attributes, downstream nodes, runtime binding and valid controls passed.`);
