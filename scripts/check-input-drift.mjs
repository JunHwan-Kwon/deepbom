import assert from 'node:assert/strict';
import {compareOutputArrays, timingVarianceSummary} from '../web/lib/research.js';
import { driftInputPair, imageInputLayout, inputDriftAvailability, outputDriftObservation, runInputDrift } from '../web/lib/input-drift.js';
import { capabilitiesForUser, moduleAccessStatesFor } from '../web/lib/auth-labels.js';
const f32 = {name:'image', dtype:'FLOAT32', shape:[1,8,8,3]};
const caps = capabilitiesForUser(null);
assert.equal(caps.perturbation,true); assert.equal(caps.deepbom,false); assert.equal(caps.runtime_basin,false);
assert.equal(moduleAccessStatesFor(caps).runtime_basin.locked,false);
assert.equal(moduleAccessStatesFor({},null).perturbation.locked,false);
assert.equal(moduleAccessStatesFor({},null).runtime_basin.locked,false);
for (const format of ['gguf','safetensors','coreml','executorch','hdf5','unknown']) assert.equal(inputDriftAvailability({format,inputs:[f32]}).ready,false);
assert.equal(inputDriftAvailability({format:'tflite',inputs:[f32]},false).ready,false);
for (const input of [{...f32,dtype:'INT32'}, {...f32,shape:[-1,8,8,3]}, {...f32,shape:[1,1e9]}, {...f32,dtype:'UINT8'}]) assert.equal(inputDriftAvailability({format:'tflite',inputs:[input]}).ready,false);
assert.equal(imageInputLayout(f32),'NHWC'); assert.equal(imageInputLayout({...f32,shape:[1,3,8,8]}),'NCHW'); assert.equal(imageInputLayout({...f32,shape:[1,48000]}),null);
for (const dtype of ['FLOAT32','UINT8','INT8']) {
 const pair=driftInputPair({...f32,dtype,zero_point_sample:[0],scale_sample:[0.1]});
 assert(pair.contract.changed_values>0); assert.equal(pair.baseline[0],0);
 assert.equal(pair.contract.clipped_coordinates,dtype==='UINT8'?96:0);
 assert.deepEqual(pair.changed,driftInputPair({...f32,dtype,zero_point_sample:[0],scale_sample:[0.1]}).changed);
}
assert(driftInputPair({...f32,shape:[1,100000]}).contract.changed_values<=2048);
assert.deepEqual(outputDriftObservation([0,0],[3,4]),{count:2,rms:5/Math.sqrt(2),max_abs:4,mean_abs:3.5,baseline_rms:0,relative_rms:null});
assert.throws(()=>outputDriftObservation([],[])); assert.throws(()=>outputDriftObservation([1],[1,2])); assert.throws(()=>outputDriftObservation([NaN],[1])); assert.throws(()=>outputDriftObservation([0],[Infinity]));
let disposed=0, modelDeleted=0, runs=0;
const signal = new AbortController();
const model={getInputDetails:()=>[{dtype:'float32',shape:f32.shape}],getOutputDetails:()=>[{dtype:'float32',name:'out',shape:[2]}],delete(){modelDeleted++},async run(){runs++;return [{type:{layout:{dimensions:[2]}},data:async()=>new Float32Array(runs===1?[1,2]:[2,4]),delete(){disposed++}}]}};
const runtime={ensure:async()=>{},loadCore:async()=>({Tensor:{fromTypedArray:()=>({delete(){disposed++}})},loadAndCompile:async()=>model})};
const args={analysis:{format:'tflite',inputs:[f32]},modelBytes:new Uint8Array([1]),runtime,sha256Hex:async()=> 'a'.repeat(64),signal:signal.signal};
const result=await runInputDrift(args);
assert.equal(runs,2);assert.equal(disposed,4);assert.equal(modelDeleted,1);assert.equal(result.outputs.length,1);assert.equal(result.outputs[0].relative_rms,1);assert(!JSON.stringify(result).includes('severity'));
signal.abort();await assert.rejects(runInputDrift(args),{name:'AbortError'});assert.equal(runs,2);
model.getInputDetails=()=>[{dtype:'float32',shape:[1,4]}];await assert.rejects(runInputDrift({...args,signal:undefined}),/contracts differ/);assert.equal(modelDeleted,2);
console.log('Input drift boundaries, determinism, cleanup and abort passed.');

assert.throws(()=>compareOutputArrays([[1,2]],[[1]]),/lengths/);
assert.throws(()=>compareOutputArrays([[1]],[[1],[2]]),/counts/);
assert.throws(()=>compareOutputArrays([[NaN]],[[0]]),/Non-finite/);
assert.equal(compareOutputArrays([[1,2]],[[1,2]]).rms,0);
assert.equal(timingVarianceSummary(10,100).status.tone,'info');

for (const name of ['READ_VARIABLE','UNIDIRECTIONAL_SEQUENCE_LSTM','RANDOM_UNIFORM']) assert.equal(inputDriftAvailability({format:'tflite',inputs:[f32],ops:[{name}]}).ready,false);
assert.equal(driftInputPair({dtype:'UINT8',shape:[1],scale_sample:[0.1],zero_point_sample:[255]}).contract.changed_values,0);

const {outputRealValues,outputTop1,driftOutputText}=await import('../web/lib/drift-output.js');
const output={dtype:'UINT8',scale_sample:[0.25],zero_point_sample:[128],quant_scales:1};
assert.deepEqual([...outputRealValues([128,132],output,[1,2]).values],[0,1]);
const perAxis={dtype:'INT8',scale_sample:[0.1,0.5],zero_point_sample:[0,1],quant_scales:2,quant_zero_points:2,quantized_dimension:1};
assert.deepEqual([...outputRealValues([10,3,20,5],perAxis,[2,2]).values],[1,1,2,2]);
assert.equal(outputRealValues([1,2],{...perAxis,quant_scales:10},[1,2]),null,'truncated samples cannot decode a tensor');
assert.equal(outputRealValues([1,2],{...perAxis,quantized_dimension:4},[1,2]),null);
assert.equal(outputRealValues([1],{...output,scale_sample:[0]},[1]),null);
assert.equal(outputTop1([1,3],[4,2],[1,2]).changed,true);
assert.equal(outputTop1([3,3],[4,2],[1,2]).changed,null);
assert.equal(outputTop1([1,2,3,4],[4,3,2,1],[1,2,2,1]),null,'spatial output is not a class vector');
assert.match(driftOutputText({rms:2.05,unit:'stored output code',real:{rms:.2,unit:'dequantized output value'}}),/dequantized/);
assert.equal(inputDriftAvailability({format:'onnx',inputs:[f32]}).ready,true);
assert.equal(inputDriftAvailability({format:'onnx',inputs:[f32],tensors:[{external_data:[{key:'location',value:'w.bin'}]}]}).ready,false);
const {sharedDriftInputs,pairedDriftAvailability,runPairedInputDrift}=await import('../web/lib/paired-input-drift.js');
const ref={format:'tflite',inputs:[{dtype:'FLOAT32',shape:[1,4],name:'x'}],outputs:[{dtype:'FLOAT32',shape:[1,2],name:'out'}]};
const dep=structuredClone(ref);dep.inputs[0]={...ref.inputs[0],dtype:'UINT8',scale_sample:[.125],zero_point_sample:[128]};
const shared=sharedDriftInputs(ref,dep,'zero');
assert.deepEqual([...shared.reference[0].changed],[.125,-.125,.125,-.125]);
assert.deepEqual([...shared.deployment[0].changed],[129,127,129,127]);
const incompatible=structuredClone(ref);incompatible.inputs[0]={...dep.inputs[0],scale_sample:[.3]};
assert.throws(()=>sharedDriftInputs(incompatible,dep),/grids/);
assert.equal(pairedDriftAvailability(ref,{...dep,outputs:[]}).ready,false);
await assert.rejects(runPairedInputDrift({confirmed:false}),/Confirm/);
let pairedLoads=0,pairedDisposals=0;
const fakeRuntime={ensure:async()=>{},loadCore:async()=>({Tensor:{fromTypedArray:(data)=>({data,delete(){}})},loadAndCompile:async()=>{
 const side=pairedLoads++;return {getInputDetails:()=>[{dtype:side?'uint8':'float32',shape:[1,4]}],getOutputDetails:()=>[{name:'out',dtype:'float32',shape:[1,2]}],delete(){pairedDisposals++;},async run(inputs){const n=side?(inputs[0].data[0]-128)*.125:inputs[0].data[0];return [{data:async()=>Float32Array.from([1+n,2-n]),type:{layout:{dimensions:[1,2]}},delete(){}}];}};
}})};
const paired=await runPairedInputDrift({reference:{analysis:ref,modelBytes:new Uint8Array([1])},deployment:{analysis:dep,modelBytes:new Uint8Array([2])},runtime:fakeRuntime,sha256Hex:async()=> 'a'.repeat(64),confirmed:true});
assert.equal(paired.reference.input_source,'synthetic_seeded_baseline');assert.deepEqual(sharedDriftInputs(ref,dep).reference[0].baseline,sharedDriftInputs(ref,dep).reference[0].baseline);assert.equal(paired.reference.inputs[0].quantization_steps.length,0);assert.equal(paired.deployment.inputs[0].quantization_steps[0].step_to_scale,1);assert.equal(paired.drift_ratio,1);assert.equal(paired.output_difference.changed_input.rms,0);assert.equal(pairedDisposals,2);
console.log('Output units, Top-1 ties and paired runtime passed.');

const {bindDriftBatchOne}=await import('../web/lib/paired-input-drift.js');
const dynamic=structuredClone(ref);dynamic.format='onnx';
for(const t of [...dynamic.inputs,...dynamic.outputs]){t.shape[0]=-1;t.type_proto={shapeDimensions:[{parameter:'batch'}]};}
const bound=bindDriftBatchOne(dynamic);assert.equal(bound.inputs[0].shape[0],1);assert.equal(bound.outputs[0].shape[0],1);assert.equal(dynamic.inputs[0].shape[0],-1);
assert.equal(bound.inputs[0].shape_binding.parameter,'batch');
const unknown=structuredClone(dynamic);delete unknown.inputs[0].type_proto;assert.equal(bindDriftBatchOne(unknown).inputs[0].shape[0],-1);

const {inputDriftRuntimeContract}=await import('../web/lib/input-drift.js');
for(const external of [{external_data:[{key:'location',value:'weights.bin'}]},{data_location:'EXTERNAL'},{external_data_location:'weights.bin'}]) {
 const raw={...ref,format:'onnx',ops:[],tensors:[{...external,values:[123]}]};
 const contract=inputDriftRuntimeContract(raw);
 assert.equal(inputDriftAvailability(contract).ready,false);
 assert.match(inputDriftAvailability(contract).reason,/External ONNX/);
 assert(!('values' in contract.tensors[0]),'Runtime contract excludes tensor payloads');
}
assert.equal(inputDriftAvailability(inputDriftRuntimeContract({...ref,ops:[{name:'LSTM'}]})).ready,false);
console.log('Runtime exclusions preserved.');

const {pairedDriftContext}=await import('../web/lib/drift-output.js');
const internal=structuredClone(ref);internal.inputs[0].input_domain_quantizers=[{op_name:'QuantizeLinear',op_index:0,division_dtype:'FLOAT32',dtype:'UINT8',quantization:{status:'complete',scales:[.02],zero_points:[114],scale_count:1}}];
const probe=sharedDriftInputs(ref,internal,'zero').deployment[0];assert.equal(probe.contract.quantization_steps[0].step_to_scale,1);assert.equal(probe.contract.quantization_steps[0].zero_point,114);
const tied={...paired,baseline_top1:outputTop1([2,1],[3,3],[1,2])};assert.match(pairedDriftContext(tied)[0],/no unique Top-1/);assert.match(pairedDriftContext({...tied,baseline_top1:outputTop1([2,1],[1,2],[1,2])})[0],/already differs/);
assert.throws(()=>sharedDriftInputs(ref,dep,'unknown'),/baseline/);

const mnist=structuredClone(internal);Object.assign(mnist.inputs[0].input_domain_quantizers[0].quantization,{scales:[1],zero_points:[0]});
const mnistProbe=sharedDriftInputs(ref,mnist);
assert.deepEqual(mnistProbe.reference[0].contract.baseline.requested_real_range,[0,255]);
assert.equal(mnistProbe.deployment[0].contract.quantization_steps[0].step_to_scale,1);
assert(mnistProbe.deployment[0].contract.quantization_steps[0].changed_code_coordinates>0);
assert(mnistProbe.reference[0].baseline.some(v=>v>1));
assert.deepEqual([...mnistProbe.reference[0].changed],[...mnistProbe.deployment[0].changed]);
const {quantizedProbeEffects,sharedProbeDomain,probeValidity}=await import('../web/lib/drift-input-domain.js');
const substep=quantizedProbeEffects(mnist.inputs[0],{baseline:[0,0],changed:[.01,-.01]},.01);
assert.equal(substep[0].changed_code_coordinates,0);
assert.equal(probeValidity([{contract:{quantization_steps:[]}}],[{contract:{quantization_steps:substep}}]),'unchanged_quantized_input');
assert.match(pairedDriftContext({...paired,input_probe_status:'unchanged_quantized_input'})[0],/unchanged/);
const missing=structuredClone(mnist.inputs[0]);missing.input_domain_quantizers[0].dtype='UNKNOWN';
assert.throws(()=>sharedProbeDomain([missing]),/complete scalar/);
const signed=structuredClone(mnist.inputs[0]);signed.input_domain_quantizers[0].dtype='INT8';
assert.deepEqual(sharedProbeDomain([mnist.inputs[0],signed]).realRange,[0,127]);
const disjoint=structuredClone(signed);disjoint.input_domain_quantizers[0].quantization.zero_points=[127];
assert.throws(()=>sharedProbeDomain([mnist.inputs[0],disjoint]),/common representable/);
console.log('Paired input range, quantizer step, ineffective probe and incomplete domain boundaries passed.');

// A one-step-wide shared interval must never generate probes outside that interval.
for(const scale of [32,64,255]){
 const narrow=structuredClone(mnist);Object.assign(narrow.inputs[0].input_domain_quantizers[0].quantization,{scales:[scale],zero_points:[254]});
 const pair=sharedDriftInputs(mnist,narrow).reference[0];
 assert(pair.baseline.every(v=>v>=0&&v<=scale));assert(pair.changed.every(v=>v>=0&&v<=scale));
 assert(pair.baseline.every((v,i)=>Math.abs(pair.changed[i]-v)===scale));
 assert(pair.contract.baseline.boundary_adjusted_coordinates>0);
}
const boundaryPair=driftInputPair({dtype:'UINT8',shape:[1,4],scale_sample:[1],zero_point_sample:[0]},true,'seeded',{realRange:[0,255],realStep:255});
assert(boundaryPair.baseline.every((v,i)=>Math.abs(boundaryPair.changed[i]-v)===255));
assert.throws(()=>driftInputPair(dep.inputs[0],true,'seeded',{realRange:[0,.01],realStep:.01}),/storage grid/);
console.log('Narrow shared intervals retain both probes, disclose baseline adjustment and reject impossible storage steps.');

const {driftDimensions,bindDriftDimensions}=await import('../web/lib/drift-dimensions.js');
const symbolic={inputs:[{name:'features',dtype:'FLOAT32',shape:[-1,-1,-1],type_proto:{shapeDimensions:['batch','features','frames'].map(parameter=>({parameter}))}}],outputs:[{name:'out',shape:[-1,1500,384],type_proto:{shapeDimensions:[{parameter:'batch'}]}}]};
const binding=[['batch',1],['features',80],['frames',3000]].map(([parameter,value])=>({parameter,value}));
const resolved=bindDriftDimensions(symbolic,binding);assert.deepEqual(resolved.inputs[0].shape,[1,80,3000]);assert.deepEqual(resolved.outputs[0].shape,[1,1500,384]);assert.equal(driftDimensions(resolved).length,0);assert.equal(driftDimensions(symbolic).length,3);assert.equal(resolved.inputs[0].dimension_bindings.length,3);
assert.throws(()=>bindDriftDimensions(symbolic,[{parameter:'frames',value:0}]),/positive/);assert.throws(()=>bindDriftDimensions(symbolic,[{parameter:'frames',value:1.5}]),/whole/);
assert.equal(bindDriftDimensions(resolved,[{parameter:'frames',value:2}]).inputs[0].shape[2],3000,'Fixed contracts cannot be overwritten');

{
// ONNX QuantizeLinear: only the recorded FLOAT32 division can use this predictor.
const otherPrecision=structuredClone(mnist.inputs[0]);
otherPrecision.input_domain_quantizers[0].division_dtype='FLOAT16';
assert.equal(quantizedProbeEffects(otherPrecision,{baseline:[.49],changed:[.51]},.02)[0].changed_code_coordinates,null);
const {createOnnxInputDomainReader}=await import('../web/lib/onnx-input-domain.js');
const binding={op_index:0,op_name:'QuantizeLinear',role:'quantized_output',status:'pass',tensor_dtype:'UINT8',scale_tensor_dtype:'FLOAT16',scale_values:[1],zero_point_values:[0],scale_count:1,zero_point_count:1};
const op={index:0,name:'QuantizeLinear',standard_domain:true,input_names:['x'],output_names:['y'],onnx_attributes:[]};
const read=()=>createOnnxInputDomainReader({format:'onnx',ops:[op],onnx_quantization_binding:{bindings:[binding]}})({name:'x',dtype:'FLOAT32'})[0];
assert.equal(read().division_dtype,'FLOAT16');
op.onnx_attributes=[{name:'precision',int_value:1}];assert.equal(read().division_dtype,'FLOAT32');
op.onnx_attributes=[{name:'precision',int_value:10}];assert.equal(read().division_dtype,'UNSUPPORTED');
}

// The FLOAT32 runtime rounds the input before division, even when its source was dequantized.
{
 const scale=Math.fround(.1), input=structuredClone(mnist.inputs[0]);
 input.input_domain_quantizers[0].quantization.scales=[scale];
 assert.equal(quantizedProbeEffects(input,{baseline:[6.5*scale],changed:[6.4*scale]},.1*scale)[0].changed_code_coordinates,1);
}

// Successive assumptions must retain earlier bindings when validating runtime metadata.
const staged=bindDriftDimensions(bindDriftDimensions(symbolic,binding.slice(0,1)),binding.slice(1));
assert.deepEqual(staged.inputs[0].dimension_bindings.map(b=>b.axis),[0,1,2]);
assert.deepEqual(symbolic.inputs[0].shape,[-1,-1,-1]);
model.getInputDetails=()=>[{dtype:'float32',shape:['batch','features','frames']}];
await runInputDrift({...args,signal:undefined,analysis:{...staged,format:'onnx'},runtime:{...runtime,onnx:true}});
const empty={format:'onnx',inputs:[{name:'empty',dtype:'FLOAT32',shape:[0]}]};
assert.equal(driftDimensions(empty).length,0);
assert.equal(bindDriftDimensions(empty,[{name:'empty',axis:0,value:4}]).inputs[0].shape[0],0);
assert.match(inputDriftAvailability(empty).reason,/zero-length/);
console.log('Incremental dimension bindings survive execution; fixed empty dimensions remain immutable.');
