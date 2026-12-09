import assert from 'node:assert/strict';
import * as sdk from '../sdk/index.mjs';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {analyzeOnnxModel} from '../web/onnx.js';
import {validateWeightLineage,verifyWeightLineage} from '../web/lib/weight-lineage.js';
import {validateStandardBom} from '../web/lib/bom-input.js';
import {embeddedEvidence,decodeEvidenceBlock} from '../web/lib/bom-variants.js';
import {getArtifactIrContext} from '../web/lib/artifact-ir-context.js';
import {sha256BytesHex,sha256TextHex} from '../web/lib/sha256-sync.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {deriveOnnxInputShapeProjection} from '../web/lib/onnx-mac-scenario.js';
import {model,node,nodeWithIntegerAttributes,tensor,valueInfo,float32,message,bytesField,stringField,varintField} from './onnx-proto-fixture.mjs';
const dir='.local-validation/weight-lineage';mkdirSync(dir,{recursive:true});
if(!readFileSync(dir+'/fp32.onnx'))throw Error('Run check-weight-lineage.mjs first.');
const run=(args,expected=0)=>{const r=spawnSync(process.execPath,['bin/deepbom.mjs',...args],{encoding:'utf8',maxBuffer:32*1024*1024,timeout:90000});assert.equal(r.status,expected,r.stderr||r.stdout.slice(0,1000));return r.stdout;};
const baseline=dir+'/fp32.onnx',candidate=dir+'/int8.onnx',tampered=dir+'/tampered.onnx';
for(const [format,standard] of [['cyclonedx','cyclonedx-1.7'],['spdx','spdx-2.3'],['spdx-3.0.1','spdx-3.0.1']]){
 const bom=JSON.parse(run(['lineage',baseline,candidate,'--output-format',format]));
 validateStandardBom(bom,standard);
 const blocks=embeddedEvidence(bom).blocks,value=await decodeEvidenceBlock(blocks[0]);
 const receipt=value.analysis.weight_lineage;validateWeightLineage(receipt);
 assert.equal(receipt.coverage.matched,121);assert.equal(receipt.candidate.sha256,sha256BytesHex(readFileSync(candidate)));
 const standardBom=JSON.parse(run(['lineage',baseline,candidate,'--output-format',format,'--bom-variant','standard']));
 validateStandardBom(standardBom,standard);assert.throws(()=>embeddedEvidence(standardBom));
}
const bad=JSON.parse(run(['lineage',baseline,tampered,'--json'],2));assert.equal(bad.coverage.out_of_bound,1);
const qat=JSON.parse(run(['lineage',baseline,candidate,'--lineage-method','qat','--json'],3));assert.equal(qat.status,'incomplete');
const legacy=JSON.parse(run(['audit',candidate,'--weight-baseline',baseline,'--json']));assert.equal(legacy.weight_lineage.status,'consistent');assert.equal(legacy.weight_analysis,undefined,'fast baseline path must not run SVD');
const diff=JSON.parse(run(['diff',baseline,tampered,'--json']));assert.equal(diff.weight_lineage.coverage.out_of_bound,1);
const good=JSON.parse(readFileSync(dir+'/receipt.json'));
const forged=structuredClone(good);forged.tensors[0].half_step_exceeded_count='1';const {receipt_sha256,...body}=forged;forged.receipt_sha256=sha256TextHex(canonicalJson(body));assert.throws(()=>validateWeightLineage(forged),/contradictory/);
// Policy accepts numeric parameter changes but catches metadata and shape constants.
const tiny=(weights=[1,2,3,4],meta=false)=>message([model([node('MatMul','mm',['x','w'],['y'])],[tensor('w',1,[2,2],float32(weights))],[valueInfo('x',1,[1,2])],[valueInfo('y',1,[1,2])],13),...(meta?[stringField(6,'changed metadata')]:[])]);
writeFileSync(dir+'/policy-base.onnx',tiny());writeFileSync(dir+'/policy-weights.onnx',tiny([1,2,3,5]));writeFileSync(dir+'/policy-meta.onnx',tiny([1,2,3,4],true));
writeFileSync(dir+'/policy.json',JSON.stringify({schema:'deepbom.change_policy.v1',profile:'weights_only',mode:'enforce'}));
const policyArgs=['diff',dir+'/policy-base.onnx'];
const approved=JSON.parse(run([...policyArgs,dir+'/policy-weights.onnx','--change-policy',dir+'/policy.json','--json']));
assert.equal(approved.change_policy.status,'pass');
const blocked=JSON.parse(run([...policyArgs,dir+'/policy-meta.onnx','--change-policy',dir+'/policy.json','--json'],2));assert.equal(blocked.change_policy.status,'block');
writeFileSync(dir+'/policy.json',JSON.stringify({schema:'deepbom.change_policy.v1',profile:'preserve_interface_and_structure',mode:'enforce',require_lineage_consistency:true}));
assert.equal(JSON.parse(run([...policyArgs,dir+'/policy-weights.onnx','--change-policy',dir+'/policy.json','--json'],2)).change_policy.status,'block');
// Exact explicit shapes and repeated-symbol conflicts.
const symbolic=(name,shape)=>message([stringField(1,name),bytesField(2,message([bytesField(1,message([varintField(1,1),bytesField(2,message(shape.map(d=>bytesField(1,message([typeof d==='string'?stringField(2,d):varintField(1,d)])))))]))]))]);
const dynamic=model([node('MatMul','mm',['x','w'],['y'])],[tensor('w',1,[2,2],float32([1,2,3,4]))],[symbolic('x',['N',2])],[symbolic('y',['N',2])],13);
const analysis=analyzeOnnxModel(dynamic,'dynamic.onnx');
assert.equal(deriveOnnxInputShapeProjection(analysis,{x:[3,2]}).projected_total_macs_decimal,'12');
assert.throws(()=>deriveOnnxInputShapeProjection(analysis,{x:[1,3]}),/conflicts/);assert.throws(()=>deriveOnnxInputShapeProjection(analysis,{nope:[1,2]}),/Invalid/);
assert.equal(deriveOnnxInputShapeProjection({inputs:[{name:'x',shape:[1]}],total_macs:9007199254740992,total_macs_decimal:'9007199254740993'},{x:[1]}).projected_total_macs_decimal,'9007199254740993');
assert.equal(deriveOnnxInputShapeProjection({inputs:[{name:'x',shape:[1]}],total_macs:9007199254740992},{x:[1]}).status,'requires_additional_evidence');
writeFileSync(dir+'/dynamic.onnx',dynamic);assert(run(['audit',dir+'/dynamic.onnx','--input-shape','x=3,2','--summary']).includes('12 MACs'));
// Concat and Add scale disparity is an observation, never an accuracy finding.
for(const op of ['Add','Concat']){
 const bytes=model([node('DequantizeLinear','a',['x','s1','z'],['a']),node('DequantizeLinear','b',['x','s2','z'],['b']),nodeWithIntegerAttributes(op,'merge',['a','b'],['c'],op==='Concat'?{axis:0}:{}),node('QuantizeLinear','out',['c','s2','z'],['y'])],
  [tensor('s1',1,[],float32([.001])),tensor('s2',1,[],float32([1])),tensor('z',3,[],new Uint8Array([0]))],[valueInfo('x',3,[1,2])],[valueInfo('y',3,op==='Add'?[1,2]:[2,2])],13);
 const a=analyzeOnnxModel(bytes,'merge.onnx'),row=a.onnx_quantization_merges.operators[0];
 assert.equal(row.observation,'coarser_output_quantization_step');assert(row.branch_step_ratio>999);assert.equal(row.output_quantizers[0].coarser_than_any_input,true);
}
const riskBytes=model([node('Identity','identity',['w'],['y'])],[tensor('w',1,[4],float32([65520,2**-26,2**-24,1]))],[],[valueInfo('y',1,[4])],13);
writeFileSync(dir+'/fp16-risk.onnx',riskBytes);
const risk=JSON.parse(run(['audit',dir+'/fp16-risk.onnx','--fp16-risk','--json'])).fp16_conversion_risk;
assert.equal(risk.tensors[0].overflow_to_infinity_count,1);assert.equal(risk.tensors[0].underflow_to_zero_count,1);assert.equal(risk.tensors[0].rounded_subnormal_count,1);
assert.equal((await sdk.lineage(baseline,candidate)).status,'consistent');
await assert.rejects(sdk.lineage(baseline,tampered),e=>e instanceof sdk.DeepBomPolicyBlocked&&e.document?.coverage.out_of_bound===1);
await assert.rejects(sdk.lineage(baseline,candidate,{lineageMethod:'qat'}),e=>e instanceof sdk.DeepBomIncompleteBinding&&e.document?.status==='incomplete');
assert.equal((await sdk.audit(candidate,{output:'analysis',lineageBaseline:baseline})).weight_lineage.status,'consistent');
assert.equal((await sdk.audit(dir+'/dynamic.onnx',{output:'analysis',inputShapes:{x:[3,2]}})).mac_assessment.input_shape_projection.projected_total_macs_decimal,'12');
validateStandardBom(await sdk.lineage(baseline,candidate,{output:'cyclonedx',bomVariant:'standard'}),'cyclonedx-1.7');
console.log('Weight lineage integration passed: three official BOM schemas and preserved receipts, standard projection, CLI gates, fast baseline, semantic diff, allowed-change policy, explicit shapes, merge precision observations and FP16 range risks.');
