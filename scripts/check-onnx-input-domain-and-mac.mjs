import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { analyzeOnnxModel } from '../web/onnx.js';
import { buildInterfaceQuantizationContractLedger } from '../web/lib/quantization-contract-summary.js';
import { compareInterfaceContracts } from '../web/lib/interface-contract.js';
import { deriveOnnxBatchOneProjection } from '../web/lib/onnx-mac-scenario.js';
import { model, node, tensor, valueInfo, float32, message, bytesField, stringField, varintField } from './onnx-proto-fixture.mjs';
const fixtureBytes = new WeakMap();

function qdq(scale, { transparent = false, altered = false, branch = false, perAxis = false, omitZero = false } = {}) {
  const nodes = [], initializers = [];
  if (transparent) nodes.push(node('Identity', 'layout', ['x'], ['layout']));
  if (altered) nodes.push(node('Relu', 'preprocessing', ['x'], ['layout']));
  for (let i = 0; i < (branch ? 2 : 1); i++) {
    const s = i ? scale / 1024 : scale;
    const values = perAxis ? [s, s / 1024, s] : [s];
    initializers.push(tensor(`s${i}`, 1, perAxis ? [3] : [], float32(values)));
    if (!omitZero) initializers.push(tensor(`z${i}`, 3, perAxis ? [3] : [], new Uint8Array(values.length)));
    const params = [`s${i}`, ...(!omitZero ? [`z${i}`] : [])];
    nodes.push(node('QuantizeLinear', `q${i}`, [transparent || altered ? 'layout' : 'x', ...params], [`q${i}`]));
    nodes.push(node('DequantizeLinear', `dq${i}`, [`q${i}`, ...params], [`y${i}`]));
  }
  const bytes = model(nodes, initializers, [valueInfo('x', 1, [1, 3])], [valueInfo('y0', 1, [1, 3])], 13);
  const analysis = analyzeOnnxModel(bytes, 'qdq.onnx');
  fixtureBytes.set(analysis, bytes);
  return analysis;
}
function checkDomain(a, min = -1, max = 1, clipping = 1/128) {
  const ledger = buildInterfaceQuantizationContractLedger(a), hash = 'a'.repeat(64);
  const parameters = ledger.parameters.map(p => ({ direction: p.direction, ordinal: p.ordinal, interface_contract_sha256: p.interface_contract_sha256,
    ...(p.direction === 'input' ? { input_domain: { stage: 'post_preprocessing', unit: 'normalized', minimum: min, maximum: max, allowed_clipping: clipping } } : {}) }));
  return { ledger, result: compareInterfaceContracts(ledger, { artifact_sha256: hash, implementation_sha256: 'b'.repeat(64), parameters }, hash) };
}
const good = checkDomain(qdq(1/128));
assert.equal(good.ledger.parameters[0].dtype, 'FLOAT32');
assert.equal(good.ledger.parameters[0].quantization.status, 'not_quantized');
assert.equal(good.result.gate_result, 'pass');
const bad = checkDomain(qdq(1/131072));
assert.equal(bad.result.gate_result, 'block');
assert.ok(bad.result.input_domain_checks[0].maximum_clipping > 0.99);
assert.equal(checkDomain(qdq(1/128, { transparent: true })).result.gate_result, 'pass');
assert.deepEqual(checkDomain(qdq(1/128, { transparent: true })).result.input_domain_checks[0].quantizer_checks[0].value_preserving_path, [0, 1]);
assert.equal(checkDomain(qdq(1/128, { altered: true })).result.gate_result, 'pending');
assert.equal(checkDomain(qdq(1/128, { branch: true })).result.gate_result, 'block');
assert.equal(checkDomain(qdq(1/128, { perAxis: true })).result.gate_result, 'block');
assert.equal(checkDomain(qdq(-1/128)).result.gate_result, 'pending');
assert.equal(checkDomain(qdq(1/255, { omitZero: true }), 0, 1).result.gate_result, 'pass');
const incomplete = qdq(1/128);
incomplete.onnx_quantization_binding.bindings[0].scale_count = 2;
assert.equal(checkDomain(incomplete).result.gate_result, 'pending');

function symbolicValue(name, dimensions) {
  return message([stringField(1, name), bytesField(2, message([bytesField(1, message([
    varintField(1, 1), bytesField(2, message(dimensions.map(d => bytesField(1, message([typeof d === 'string' ? stringField(2, d) : varintField(1, d)]))))),
  ]))]))]);
}
function matmul(input, output) {
  return analyzeOnnxModel(model([node('MatMul', 'mm', ['x', 'w'], ['y'])],
    [tensor('w', 1, [3, 4], float32(Array(12).fill(1)))], [symbolicValue('x', input)], [symbolicValue('y', output)], 13), 'dynamic.onnx');
}
const dynamic = matmul(['N', 3], ['N', 4]);
assert.equal(dynamic.total_macs, null, 'An assumed shape must never overwrite the unconditional total.');
const projection = dynamic.mac_assessment.batch_one_projection;
assert.equal(projection.status, 'assumption_bound_batch_one');
assert.equal(projection.projected_total_macs_decimal, '12', '2x3 @ 3x4 has 12 MACs per row; N=1 is 12.');
assert.deepEqual(projection.input_shapes, [{ name: 'x', shape: [1, 3] }]);
assert.equal(projection.macs_formula.expression, '12*D0');
assert.doesNotThrow(() => JSON.stringify(projection));
const fixed = matmul([2, 3], [2, 4]);
assert.equal(fixed.total_macs, 24);
assert.equal(fixed.mac_assessment.batch_one_projection, undefined);
const dynamicNonCompute = analyzeOnnxModel(readFileSync('web/samples/gpu_partition_probe.onnx'), 'probe.onnx');
assert.equal(dynamicNonCompute.total_macs, 6912);
assert.equal(deriveOnnxBatchOneProjection(dynamicNonCompute).status, 'not_applicable');
assert.equal(dynamicNonCompute.mac_assessment.batch_one_projection, undefined);
const huge = structuredClone(dynamic);
huge.dynamic_shape_cost_contract.total_macs_formula.terms[0].coefficient_decimal = String(2n**70n);
const hugeProjection = deriveOnnxBatchOneProjection(huge);
assert.equal(hugeProjection.projected_total_macs, null);
assert.equal(hugeProjection.projected_total_macs_decimal, String(2n**70n));
assert.equal(matmul(['N', 'K'], ['N', 4]).mac_assessment.batch_one_projection.status, 'requires_explicit_shape_binding');
const conv = analyzeOnnxModel(model([node('Conv','conv',['x','w'],['y'])], [tensor('w',1,[2,3,3,3],float32(Array(54).fill(1)))],
  [symbolicValue('x',['N',3,8,8])],[symbolicValue('y',['N',2,6,6])],13),'dynamic-conv.onnx');
assert.equal(conv.mac_assessment.batch_one_projection.projected_total_macs_decimal, String(1*2*6*6*3*3*3));
const unresolved = structuredClone(dynamic);
unresolved.dynamic_shape_cost_contract.total_macs_unresolved_op_count = 1;
assert.equal(deriveOnnxBatchOneProjection(unresolved).status, 'requires_explicit_shape_binding');
const internal = structuredClone(dynamic);
internal.dynamic_shape_cost_contract.total_macs_formula.terms[0].factors.push({ symbol_id: 'unknown', exponent: 1 });
assert.equal(deriveOnnxBatchOneProjection(internal).status, 'requires_explicit_shape_binding');
const scratch = '.local-validation/onnx-domain-cli-regression';
mkdirSync(scratch, { recursive: true });
for (const [label, scale, exitCode] of [['calibrated', 1/128, 0], ['clipped', 1/131072, 2]]) {
  const a = qdq(scale), bytes = fixtureBytes.get(a);
  const { createHash } = await import('node:crypto');
  const hash = createHash('sha256').update(bytes).digest('hex');
  const ledger = buildInterfaceQuantizationContractLedger(a);
  const declaration = { schema: 'deepbom.production_interface_contract.v1', artifact_sha256: hash,
    implementation_sha256: 'b'.repeat(64), parameters: ledger.parameters.map(p => ({
      direction: p.direction, ordinal: p.ordinal, interface_contract_sha256: p.interface_contract_sha256,
      ...(p.direction === 'input' ? { input_domain: { stage: 'post_preprocessing', unit: 'normalized', minimum: -1, maximum: 1, allowed_clipping: 1/128 } } : {}),
    })) };
  writeFileSync(`${scratch}/${label}.onnx`, bytes);
  writeFileSync(`${scratch}/${label}.json`, JSON.stringify(declaration));
  const run = spawnSync(process.execPath, ['bin/deepbom.mjs', 'verify', `${scratch}/${label}.onnx`, '--contract', `${scratch}/${label}.json`, '--compact'],
    { encoding: 'utf8', timeout: 60000, maxBuffer: 8*1024*1024 });
  assert.equal(run.status, exitCode, run.stderr);
  const result = JSON.parse(run.stdout);
  assert.equal(result.comparison.input_domain_checks[0].status, exitCode === 0 ? 'match' : 'mismatch');
}
console.log('ONNX input-domain and MAC regressions passed: QDQ, default zero point, per-axis, branches, value-preserving paths, invalid/incomplete evidence; exact conditional Conv/MatMul counts and unknown-dimension exclusions.');

// The fixture helper has an explicit default; remove it to exercise an absent policy.
const endpointAnalysis=qdq(2048/255), endpointLedger=buildInterfaceQuantizationContractLedger(endpointAnalysis);
const endpointDeclaration={artifact_sha256:'a'.repeat(64),implementation_sha256:'b'.repeat(64),parameters:endpointLedger.parameters.map(p=>({direction:p.direction,ordinal:p.ordinal,interface_contract_sha256:p.interface_contract_sha256,...(p.direction==='input'?{input_domain:{stage:'post_preprocessing',unit:'intensity',minimum:-1024,maximum:1024}}:{})}))};
let endpointResult=compareInterfaceContracts(endpointLedger,endpointDeclaration,'a'.repeat(64));
assert.equal(endpointResult.gate_result,'pass');assert.equal(endpointResult.input_domain_checks[0].status,'resolution_warning');
assert(endpointResult.input_domain_checks[0].maximum_clipping<5);
endpointDeclaration.parameters[0].input_domain.allowed_clipping=0;
assert.equal(compareInterfaceContracts(endpointLedger,endpointDeclaration,'a'.repeat(64)).gate_result,'block','Explicit zero tolerance is strict.');
delete endpointDeclaration.parameters[0].input_domain.allowed_clipping;
const brokenLedger=buildInterfaceQuantizationContractLedger(qdq(2/255));
endpointDeclaration.parameters=endpointDeclaration.parameters.map((p,i)=>({...p,interface_contract_sha256:brokenLedger.parameters[i].interface_contract_sha256}));
const broken=compareInterfaceContracts(brokenLedger,endpointDeclaration,'a'.repeat(64));assert.equal(broken.gate_result,'block');assert(broken.input_domain_checks[0].maximum_clipping>1022);
console.log('Input range losses up to one quantization step warn; 1024x range loss blocks; explicit clipping policy remains strict.');

const resolution=checkDomain(qdq(8.031168),-1024,1024,0);
assert.equal(resolution.result.gate_result,'block','Caller zero tolerance is never silently relaxed.');
const explicitBeyond=checkDomain(qdq(2048/255),-1037,1024,0);
assert.equal(explicitBeyond.result.gate_result,'block');
