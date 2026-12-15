import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {lineage as sdkLineage} from '../sdk/index.mjs';
import {validateLineagePolicyResult} from '../web/lib/lineage-policy.js';
import {decodeEvidenceBlock,embeddedEvidence} from '../web/lib/bom-variants.js';
import {validateStandardBom} from '../web/lib/bom-input.js';
const a='.local-validation/weight-lineage/fp32.onnx',b='.local-validation/weight-lineage/int8.onnx';
const run=(args,code=0)=>{const r=spawnSync(process.execPath,['bin/deepbom.mjs',...args],{encoding:'utf8',maxBuffer:24*1024*1024,timeout:90000});assert.equal(r.status,code,r.stderr);return JSON.parse(r.stdout);};
const common=['--lineage-policy','candidate_parameters','--json'];
const r=run(['lineage',a,b,...common]);assert.equal(r.schema,'deepbom.lineage_assessment.v1');assert.equal(r.policy.decision,'ACCEPT');validateLineagePolicyResult(r.receipt,r.policy);
const sdk=await sdkLineage(a,b,{lineagePolicy:'candidate_parameters'});assert.equal(sdk.policy.result_sha256,r.policy.result_sha256);
const audit=run(['audit',b,'--lineage-baseline',a,...common]);validateLineagePolicyResult(audit.weight_lineage,audit.weight_lineage_policy);
const diff=run(['diff',a,b,...common]);validateLineagePolicyResult(diff.weight_lineage,diff.weight_lineage_policy);
for(const [format,standard]of[['cyclonedx','cyclonedx-1.7'],['spdx','spdx-2.3'],['spdx-3.0.1','spdx-3.0.1']]){
 const bom=run(['lineage',a,b,'--lineage-policy','candidate_parameters','--output-format',format]);validateStandardBom(bom,standard);const decoded=await decodeEvidenceBlock(embeddedEvidence(bom).blocks[0]);validateLineagePolicyResult(decoded.analysis.weight_lineage,decoded.analysis.weight_lineage_policy);assert.equal(decoded.analysis.weight_lineage_policy.result_sha256,r.policy.result_sha256);
}
const bad=run(['lineage',a,'.local-validation/weight-lineage/tampered.onnx',...common],2);assert.equal(bad.policy.decision,'REJECT');
const held=run(['lineage',a,b,'--lineage-method','qat',...common],3);assert.equal(held.policy.decision,'HOLD');
console.log('Policy integration passed: CLI lineage/audit/diff, Node SDK, three official BOM schemas and decision-preserving round trips, REJECT and HOLD exit codes.');
