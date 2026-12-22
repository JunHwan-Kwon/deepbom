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
for (const format of ['onnx','gguf','safetensors','coreml','executorch','hdf5','unknown']) assert.equal(inputDriftAvailability({format,inputs:[f32]}).ready,false);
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
console.log('Public input drift contract passed: anonymous access, format/shape/quantization boundaries, deterministic perturbation, output units, finite data, cleanup and abort.');

assert.throws(()=>compareOutputArrays([[1,2]],[[1]]),/lengths/);
assert.throws(()=>compareOutputArrays([[1]],[[1],[2]]),/counts/);
assert.throws(()=>compareOutputArrays([[NaN]],[[0]]),/Non-finite/);
assert.equal(compareOutputArrays([[1,2]],[[1,2]]).rms,0);
assert.equal(timingVarianceSummary(10,100).status.tone,'info');

for (const name of ['READ_VARIABLE','UNIDIRECTIONAL_SEQUENCE_LSTM','RANDOM_UNIFORM']) assert.equal(inputDriftAvailability({format:'tflite',inputs:[f32],ops:[{name}]}).ready,false);
assert.equal(driftInputPair({dtype:'UINT8',shape:[1],scale_sample:[0.1],zero_point_sample:[255]}).contract.changed_values,0);
