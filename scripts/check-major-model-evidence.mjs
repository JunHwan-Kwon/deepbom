import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {spawnSync} from 'node:child_process';
import {sha256} from './major-model-evidence-lib.mjs';
import {assertCycloneDx17} from './cyclonedx-17-schema.mjs';
import {assertSpdx23} from './spdx-23-schema.mjs';
import {assertSpdx30} from './spdx-30-schema.mjs';
const dir='corpus/major-model-evidence-2026-12-08';
const checksums=JSON.parse(await readFile(`${dir}/checksums.json`,'utf8'));
for(const item of checksums.files)assert.equal(sha256(await readFile(`${dir}/${item.file}`)),item.sha256,item.file);
const summary=JSON.parse(await readFile(`${dir}/summary.json`,'utf8'));
const evidence=JSON.parse(gunzipSync(await readFile(`${dir}/evidence.json.gz`),{maxOutputLength:16*1024**2}));
const inputs=JSON.parse(gunzipSync(await readFile(`${dir}/manifest.json.gz`),{maxOutputLength:16*1024**2}));
assert.equal(evidence.manifest_sha256,sha256(await readFile(`${dir}.manifest.json`)));
assert.equal(inputs.models.models.length,79);assert.equal(summary.models.length,79);assert.equal(evidence.rows.length,79);
assert.equal(summary.publishers,19);assert.equal(new Set(evidence.rows.map(r=>r.repository)).size,79);
assert.equal(Object.values(summary.status_counts).reduce((a,b)=>a+b,0),79);
assert.equal(evidence.summary.files,evidence.rows.reduce((n,r)=>n+r.files.length,0));
assert.equal(summary.tensor_files,evidence.summary.files);
assert.equal(evidence.summary.tensors,evidence.rows.reduce((n,r)=>n+(r.tensor_count||0),0));
assert.equal(summary.serialized_tensors,evidence.summary.tensors);
const runs=[evidence,...(evidence.additional_inspection_runs||[])];
for(const run of runs){
 assert.equal(sha256(Buffer.from(JSON.stringify(run.producer))),run.producer_sha256);
 assert.equal(run.manifest_sha256,evidence.manifest_sha256);
}
for(const run of evidence.additional_inspection_runs||[]){
 assert.match(run.source_evidence_sha256,/^[a-f0-9]{64}$/);
 assert.equal(run.rows.length,inputs.models.models.filter(m=>m.gated).length);
 assert.equal(new Set(run.rows.map(r=>r.repository)).size,run.rows.length);
 for(const row of run.rows){
  assert.equal(row.approved_access_requested,true);
  assert.equal(row.producer_sha256,run.producer_sha256);
  assert(['structure_verified','access_restricted'].includes(row.status));
  assert.deepEqual(evidence.rows.find(r=>r.repository===row.repository),row);
  const previous=evidence.previous_access_receipts.find(r=>r.repository===row.repository);
  assert.equal(previous?.status,'access_restricted');assert.equal(previous.revision,row.revision);
  assert.equal(previous.files.length,0);
 }
}
for(const row of evidence.rows){
 const original=inputs.models.models.find(m=>m.repository===row.repository);
 assert(runs.some(run=>run.producer_sha256===row.producer_sha256),'Missing row producer');
 assert.equal(row.revision,original.revision);assert.match(row.revision,/^[a-f0-9]{40}$/);
 assert.equal(row.model_execution,false);assert.equal(row.performance_or_accuracy_measured,false);
 assert.notEqual(row.status,'failed',`${row.repository}: ${row.error}`);
 if(row.status==='access_restricted'){assert.equal(row.files.length,0);assert(original.gated);}
 for(const file of row.files){
  assert.equal(file.total_macs,null);assert.equal(file.structure_repeat_count,2);
  assert.match(file.header_sha256,/^[a-f0-9]{64}$/);
  if(file.format==='safetensors')assert.equal(file.independent_integer_oracle,'passed');
  if(row.status==='structure_verified'){
   assert.equal(file.verified_file_sha256,null);assert.equal(file.numerical_integrity.status,'not_assessed_structure_only');
  }else if(row.status==='full_file_verified'){
   assert.equal(file.verified_file_sha256,file.upstream_sha256);
   const independent=evidence.independent_payload_numerics.rows.find(r=>r.repository===row.repository&&r.path===file.path);
   assert.equal(independent?.status,'passed');assert.equal(independent.sha256,file.verified_file_sha256);
   assert.equal(independent.independent_value_count,file.numerical_integrity.decoded_value_count);
   assert.equal(independent.independent_nonfinite_count,file.numerical_integrity.nonfinite_value_count);
  }
 }
}
const artifacts=evidence.supplemental_graph_evidence.rows;
assert.equal(artifacts.length,inputs.supplemental_artifacts.artifacts.length);
for(const row of artifacts){
 assert.equal(row.model_execution,false);
 assert(['artifact_analyzed','input_limit'].includes(row.assessment_status),`${row.repository}: ${row.error}`);
 const summaryRow=summary.models.find(r=>r.repository===row.repository);
 if(row.assessment_status==='input_limit')assert(summaryRow.graph_limits.some(line=>line.includes(row.file.path)));
}
const archive=spawnSync('python3',['-c',`import zipfile,json,sys
with zipfile.ZipFile(sys.argv[1])as z:
 assert sum(x.file_size for x in z.infolist()) <= 32*1024**2
 assert max(x.file_size for x in z.infolist()) <= 8*1024**2
 assert z.testzip() is None
 print(json.dumps({n:z.read(n).decode()for n in z.namelist()if n.endswith('.json')}))`,`${dir}/bom-examples.zip`],{encoding:'utf8',maxBuffer:64*1024**2});
assert.equal(archive.status,0,archive.stderr);
const docs=JSON.parse(archive.stdout),passed=artifacts.filter(r=>r.status==='artifact_analyzed');
assert.equal(Object.keys(docs).length,passed.length*3);
for(const row of passed){
 const id=sha256(Buffer.from(row.repository+'/'+row.file.path)).slice(0,16);
 for(const [standard,validation]of Object.entries(row.bom_validation)){
  const bytes=docs[`${row.repository.replace('/','--')}/${id}.${standard}.json`];assert(bytes);
  assert.equal(sha256(Buffer.from(bytes)),validation.sha256);
  ({'cyclonedx-1.7':assertCycloneDx17,'spdx-2.3':assertSpdx23,'spdx-3.0.1':assertSpdx30})[standard](JSON.parse(bytes));
 }
}
console.log(`Official model evidence: ${summary.models.length} pinned models, ${evidence.summary.files} tensor files, ${evidence.independent_payload_numerics.file_count} independent payload checks and ${Object.keys(docs).length} validated BOM examples; access restrictions and input limits retained.`);
