import assert from "node:assert/strict";
import { STATIC_AUDIT_OPERATION as OP } from "../web/lib/static-audit-worker-protocol.js";
import { createTfliteWorkerRpc } from "../web/lib/tflite-worker-rpc.js";
const bytes=new Uint8Array([1,2,3]),calls=[];
const rpc=createTfliteWorkerRpc({run(operation,payload){calls.push({operation,payload});return Promise.resolve({operation,payload});}}, {
  resolveTarget:id=>`resolved:${id}`,getCurrentModel:()=>({bytes,filename:"current.tflite"}),
});
const base=[bytes,"explicit.tflite","a55"];
const cases=[
  ["analyzeForTarget",base,"TFLITE_ANALYZE"],
  ["projectRedesign",[...base,{edits:[]}],"TFLITE_REDESIGN_PROJECT"],
  ["exploreRedesignPareto",[...base,{limit:4}],"TFLITE_REDESIGN_PARETO"],
  ["inputInfluence",[bytes,base[1],7,"a55"],"TFLITE_INPUT_INFLUENCE",{opIndex:7}],
  ["outputInfluence",[bytes,base[1],8,"a55"],"TFLITE_OUTPUT_INFLUENCE",{opIndex:8}],
  ["runtimeCalibration",[...base,2.5],"TFLITE_RUNTIME_CALIBRATION",{measuredMs:2.5}],
  ["modelTomography",base,"TFLITE_MODEL_TOMOGRAPHY"],
  ["layerLandscape",[bytes,12,1,2,9,.4],"TFLITE_LAYER_LANDSCAPE",{filename:"current.tflite",opIndex:12,gridSize:9,radius:.4}],
  ["run",[OP.TFLITE_DEPLOYMENT_DELTA,{baselineBytes:new Uint8Array([4,5,6]),baselineFilename:"baseline.tflite",targetIdsJson:'["android_mid_a55","rpi4_a72"]'}],"TFLITE_DEPLOYMENT_DELTA",{filename:"current.tflite",targetIdsJson:'["android_mid_a55","rpi4_a72"]'}],
];
assert.equal(rpc.weightHistogram,undefined);
for(const [i,[method,args,operation,extra]] of cases.entries()){
  await rpc[method](...args);
  assert.equal(calls[i].operation,OP[operation]);
  for(const [key,value] of Object.entries({...i<7?{filename:base[1],targetId:"resolved:a55"}:{},...extra}))assert.equal(calls[i].payload[key],value,`${method}.${key}`);
}
assert.equal(calls.length,cases.length);
console.log(`TFLite RPC: ${calls.length} passed.`);
