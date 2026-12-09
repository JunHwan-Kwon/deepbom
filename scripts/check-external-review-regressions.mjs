import assert from 'node:assert/strict';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { model, node, tensor, valueInfo, float32 } from './onnx-proto-fixture.mjs';
import { analyzeOnnxModel } from '../web/onnx.js';
import { buildFindingsRegister } from '../web/lib/report-findings.js';
import { initSync, runtime_guard, analyze_tflite_for_target } from '../pkg/tflite_wasm_audit.js';

const scratch = '.local-validation/external-review-regressions';
await mkdir(scratch, { recursive: true });
function matmul(a, b, as, bs) {
  const product = (s) => s.reduce((n, x) => n * x, 1);
  return model([node('QLinearMatMul', 'matrix', ['a','as','az','b','bs','bz','ys','yz'], ['y'])], [
    tensor('as',1,as,float32(Array(product(as)).fill(0.25))), tensor('az',2,as,new Uint8Array(product(as))),
    tensor('b',2,b,new Uint8Array(product(b))),
    tensor('bs',1,bs,float32(Array(product(bs)).fill(0.5))), tensor('bz',2,bs,new Uint8Array(product(bs))),
    tensor('ys',1,[],float32([0.5])), tensor('yz',2,[],new Uint8Array([0])),
  ], [valueInfo('a',2,a)], [valueInfo('y',2,[...a.slice(0,-1),b.at(-1)])], 13);
}
for (const [name,a,b,as,bs,valid] of [
  ['scalar',[2,3],[3,4],[],[],true],
  ['per-column',[2,3],[3,4],[],[4],true],
  ['per-row',[2,3],[3,4],[2],[],true],
  ['rows-and-columns',[2,3],[3,4],[2],[4],true],
  ['batched',[2,2,3],[2,3,4],[2,2,1],[2,1,4],true],
  ['wrong-axis',[2,3],[3,4],[],[3],false],
  ['wrong-batch',[2,2,3],[2,3,4],[1,2,1],[2,1,4],false],
  ['flattened-batch',[2,2,3],[2,3,4],[4],[8],false],
]) {
  const analysis = analyzeOnnxModel(matmul(a,b,as,bs),`${name}.onnx`);
  const failures = analysis.onnx_quantization_binding.bindings.filter(x=>x.status==='fail');
  assert.equal(failures.length===0,valid,`${name}: ${JSON.stringify(failures)}`);
}
function qdq(scale) {
  return model([node('QuantizeLinear','q',['x','s','z'],['y'])],
    [tensor('s',1,[1],float32([scale])), tensor('z',2,[],new Uint8Array([0]))],
    [valueInfo('x',1,[1,3])],[valueInfo('y',2,[1,3])],13);
}
for (const [scale, kind] of [[0.25,'caution'],[-0.25,'artifact_defect']]) {
  const analysis=analyzeOnnxModel(qdq(scale),'singleton.onnx');
  assert.equal(analysis.onnx_quantization_binding.bindings[0].status,'fail', 'Normative violation must remain visible');
  assert.equal(buildFindingsRegister(analysis).find(x=>x.finding_id==='EA-QNT-0105').finding_kind,kind);
}
initSync({module: await readFile('pkg/tflite_wasm_audit_bg.wasm')});
const bytes=await readFile('web/samples/mobilenet_v1_025_224_float.tflite');
const originalNow=Date.now;
try {
  for (const instant of ['2000-01-01','2027-02-01','2050-01-01','2100-01-01']) {
    Date.now=()=>Date.parse(instant);
    assert.equal(runtime_guard(),0,instant);
    assert.ok(analyze_tflite_for_target(bytes,'model.tflite','android_mid_a55').ops.length>0,instant);
  }
} finally { Date.now=originalNow; }
function cli(args, extra={}) {
  const r=spawnSync(process.execPath,args,{encoding:'utf8',maxBuffer:32*1024*1024,timeout:60000,...extra});
  assert.equal(r.error,undefined,r.error?.message);
  return r;
}
const bomPath=`${scratch}/model.cdx.json`;
let r=cli(['bin/deepbom.mjs','audit','web/samples/mobilenet_v1_025_224_float.tflite','--output-format','cyclonedx','-o',bomPath]);
assert.equal(r.status,0,r.stderr);
const bom=JSON.parse(await readFile(bomPath,'utf8'));
const properties=bom.metadata.component.properties;
assert.ok(Number(properties.find(x=>x.name==='deepbom:conformance:violationCount')?.value)>0);
assert.ok(Number(properties.find(x=>x.name==='deepbom:finding:highSeverityCount')?.value)>0);
for (const [field,value] of [['conformance:status','pass'],['conformance:violationCount','0'],['conformance:profile','forged_profile'],['finding:highSeverityCount','0']]) {
  const forged=structuredClone(bom);
  forged.metadata.component.properties.find(x=>x.name===`deepbom:${field}`).value=value;
  const file=`${scratch}/forged-${field}.json`;
  await writeFile(file,JSON.stringify(forged));
  r=cli(['bin/deepbom.mjs','verify','web/samples/mobilenet_v1_025_224_float.tflite','--bom',file,'--compact']);
  assert.equal(r.status,2,`${field}: ${r.stderr}`);
  assert.equal(JSON.parse(r.stdout).gate_result,'block');
}
await writeFile(`${scratch}/clock.mjs`,"Date.now=()=>Date.parse('2100-01-01');\n");
r=cli(['--import',`${process.cwd()}/${scratch}/clock.mjs`,'bin/deepbom.mjs','verify','web/samples/mobilenet_v1_025_224_float.tflite','--bom',bomPath,'--compact']);
assert.equal(r.status,0,r.stderr);
const verify=JSON.parse(r.stdout);
assert.equal(verify.gate_result,'pass');
assert.ok(verify.comparisons.filter(x=>x.field.includes('conformance:')).every(x=>x.status==='match'));
console.log('External-review regressions passed: matrix quantization, singleton caution, negative-scale defect, future/past audit and verify, conformance tamper rejection.');
const { compareInterfaceContracts } = await import('../web/lib/interface-contract.js');
const hash='a'.repeat(64), contractHash='b'.repeat(64);
const observed={parameter_id:'input:0',direction:'input',ordinal:0,dtype:'INT8',interface_contract_sha256:contractHash,
  quantization:{status:'complete',scales:[1/128],zero_points:[0]}};
const ledger={subject:{sha256:hash},parameters:[observed]};
const declaration={artifact_sha256:hash,implementation_sha256:'c'.repeat(64),parameters:[{direction:'input',ordinal:0,
  interface_contract_sha256:contractHash,input_domain:{stage:'post_preprocessing',unit:'normalized',minimum:-1,maximum:1,allowed_clipping:1/128}}]};
assert.equal(compareInterfaceContracts(ledger,declaration,hash).gate_result,'pass');
const mismatched=structuredClone(declaration);mismatched.parameters[0].input_domain.minimum=-1024;mismatched.parameters[0].input_domain.maximum=1024;
const rangeMismatch=compareInterfaceContracts(ledger,mismatched,hash);
assert.equal(rangeMismatch.gate_result,'block');assert.equal(rangeMismatch.input_domain_checks[0].status,'mismatch');
const unassessable=structuredClone(ledger);unassessable.parameters[0].dtype='FLOAT32';
assert.equal(compareInterfaceContracts(unassessable,declaration,hash).gate_result,'pending');
const invalid=structuredClone(declaration);invalid.parameters[0].input_domain.stage='raw_image';
assert.equal(compareInterfaceContracts(ledger,invalid,hash).status,'invalid_declaration');
console.log('Declared input-domain regressions passed: matching range, 1024x clipping, missing affine evidence and invalid stage.');
await import('./check-onnx-input-domain-and-mac.mjs');

// Preserve the existing golden envelope when adding conditional MAC fields.
await import('./check-expected-output.mjs');
