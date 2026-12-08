import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {gzipSync,gunzipSync} from 'node:zlib';
import {spawnSync} from 'node:child_process';
import {sha256} from './major-model-evidence-lib.mjs';
import {assertCycloneDx17} from './cyclonedx-17-schema.mjs';
import {assertSpdx23} from './spdx-23-schema.mjs';
import {assertSpdx30} from './spdx-30-schema.mjs';
const args=process.argv.slice(2);
const root=args[0]&&!args[0].startsWith('--')?args.shift():'.local-validation/major-model-evidence-20261208';
if(args.length&&!(args.length===2&&args[0]==='--approved-gated'&&args[1]))throw Error('Expected optional --approved-gated evidence.json');
const approvedPath=args[1];
const output='corpus/major-model-evidence-2026-12-08';
const read=async name=>JSON.parse(await readFile(`${root}/${name}`,'utf8'));
const evidence=await read('evidence.json'),graphs=await read('graph-evidence.json'),numerics=await read('independent-numerics.json');
const manifestBytes=await readFile(`${output}.manifest.json`),manifest=JSON.parse(manifestBytes);
const graphManifest=JSON.parse(await readFile('corpus/major-model-graphs-2026-12-08.manifest.json','utf8'));
if(sha256(manifestBytes)!==evidence.manifest_sha256)throw Error('Input manifest changed after inspection');
if(evidence.rows.length!==manifest.models.length||new Set(evidence.rows.map(r=>r.repository)).size!==manifest.models.length)throw Error('Incomplete or duplicate model receipts');
if(graphs.rows.length!==graphManifest.artifacts.length)throw Error('Incomplete supplemental receipts');
const previousAccessReceipts=[],additionalInspectionRuns=[];
if(approvedPath){
 const bytes=await readFile(approvedPath),approved=JSON.parse(bytes);
 const gated=manifest.models.filter(m=>m.gated);
 if(approved.schema!=='deepbom.major_model_evidence.v1'||approved.manifest_sha256!==evidence.manifest_sha256)throw Error('Approved inspection manifest mismatch');
 if(sha256(Buffer.from(JSON.stringify(approved.producer)))!==approved.producer_sha256)throw Error('Approved inspection producer mismatch');
 if(approved.rows.length!==gated.length||new Set(approved.rows.map(r=>r.repository)).size!==gated.length)throw Error('Incomplete or duplicate approved inspection');
 for(const row of approved.rows){
  const source=gated.find(m=>m.repository===row.repository),index=evidence.rows.findIndex(r=>r.repository===row.repository);
  if(!source||source.revision!==row.revision||index<0||evidence.rows[index].status!=='access_restricted')throw Error('Approved inspection must replace matching restricted receipts');
  if(!row.approved_access_requested||row.producer_sha256!==approved.producer_sha256||!['structure_verified','access_restricted'].includes(row.status)||row.requested_full||row.model_execution!==false||row.performance_or_accuracy_measured!==false)throw Error('Invalid approved structure inspection');
  if(row.status==='access_restricted'&&row.files.length)throw Error('Restricted receipt contains inspected files');
  if(row.status==='structure_verified'&&!row.files.length)throw Error('Structure receipt contains no inspected files');
  previousAccessReceipts.push(evidence.rows[index]);evidence.rows[index]=row;
 }
 additionalInspectionRuns.push({...approved,source_evidence_sha256:sha256(bytes)});
 evidence.summary={...evidence.summary,status_counts:Object.fromEntries([...new Set(evidence.rows.map(r=>r.status))].map(status=>[status,evidence.rows.filter(r=>r.status===status).length])),files:evidence.rows.reduce((n,r)=>n+r.files.length,0),tensors:evidence.rows.reduce((n,r)=>n+(r.tensor_count||0),0)};
}
const files=evidence.rows.flatMap(r=>r.files.map(f=>({...f,repository:r.repository})));
const full=files.filter(f=>f.verified_file_sha256&&f.format==='safetensors');
if(numerics.rows.length!==full.length)throw Error('Missing independent numeric comparison');
for(const file of full){
 const row=numerics.rows.find(r=>r.repository===file.repository&&r.path===file.path&&r.sha256===file.verified_file_sha256);
 if(!row||row.status!=='passed')throw Error(`Independent numerical check did not pass: ${file.repository}/${file.path}`);
}
for(const row of evidence.rows){
 const source=manifest.models.find(m=>m.repository===row.repository);
 if(source?.revision!==row.revision||row.status==='running')throw Error('Invalid source binding');
}
const classifiedGraphs=graphs.rows.map(row=>({...row,assessment_status:row.status==='failed'&&/exceed.*(?:limit|bytes)/i.test(row.error||'')?'input_limit':row.status}));
const models=evidence.rows.map(row=>{
 const extra=classifiedGraphs.filter(g=>g.repository===row.repository),passed=extra.filter(g=>g.status==='artifact_analyzed');
 let status=row.status;
 if(status==='no_selected_inspectable_weights'){
  if(passed.length)status='selected_artifacts_verified';
  else if(extra.some(g=>g.assessment_status==='input_limit'))status='input_limit';
 }
 return {repository:row.repository,revision:row.revision,task:row.task,status,
  selected_file_count:row.files.length,tensor_count:row.tensor_count??null,
  graph_artifacts:extra.length,graph_artifacts_analyzed:passed.length,
  formats:[...new Set([...row.files.map(f=>f.format),...passed.map(g=>g.format)])].sort(),
  architecture_status:row.architecture?.status??null,shard_index_status:row.shard_index_status??null,
  installed_bundle_index_limit_exceeded:row.installed_bundle_index_limit_exceeded,
  error:row.error?.split('\n')[0]??null,
  graph_limits:extra.filter(g=>g.status!=='artifact_analyzed').map(g=>`${g.file.path}: ${g.assessment_status}. ${g.error?.trim()||''}`),
  selected_artifacts:passed.map(g=>({path:g.file.path,format:g.format,sha256:g.verified_file_sha256}))};
});
const counts=rows=>Object.fromEntries([...new Set(rows.map(r=>r.status))].map(status=>[status,rows.filter(r=>r.status===status).length]));
const summary={schema:'deepbom.major_model_evidence_summary.v1',observed_date:manifest.observed_date,publishers:evidence.summary.publishers,
 status_counts:counts(models),tensor_files:files.length,serialized_tensors:evidence.summary.tensors,
 supplemental_artifacts:graphs.rows.length,supplemental_status_counts:counts(classifiedGraphs.map(g=>({status:g.assessment_status}))),
 independent_numeric_status_counts:numerics.status_counts,models};
const complete={...evidence,...(additionalInspectionRuns.length?{additional_inspection_runs:additionalInspectionRuns,previous_access_receipts:previousAccessReceipts}:{}),supplemental_graph_evidence:{...graphs,rows:classifiedGraphs},independent_payload_numerics:numerics,
 publication:{observed_date:manifest.observed_date,summary_status_counts:summary.status_counts,
  interpretation:'Only the named files and checks are covered. Header-only upstream digests are declarations; complete downloads are independently hashed. No model execution, training, performance, quality, safety or publisher-authenticity verification.',
  source_channel:'Source checkout: row producer digests resolve to the initial producer or additional_inspection_runs. Follow-up runs retain their own analyzer version, method and timestamps; previous restricted receipts remain in previous_access_receipts. Release numbers do not retroactively change those identities.'}};
await mkdir(output,{recursive:true});
await writeFile(`${output}/summary.json`,JSON.stringify(summary,null,2)+'\n');
await writeFile(`${output}/evidence.json.gz`,gzipSync(Buffer.from(JSON.stringify(complete)+'\n'),{level:9}));
await writeFile(`${output}/manifest.json.gz`,gzipSync(Buffer.from(JSON.stringify({models:manifest,supplemental_artifacts:graphManifest})+'\n'),{level:9}));
const entries=[];
for(const row of graphs.rows.filter(r=>r.status==='artifact_analyzed')){
 const id=sha256(Buffer.from(row.repository+'/'+row.file.path)).slice(0,16);
 for(const [standard,validation]of Object.entries(row.bom_validation)){
  const bytes=gunzipSync(await readFile(`${root}/graph-results/${id}.${standard}.json.gz`));
  if(sha256(bytes)!==validation.sha256)throw Error('BOM receipt hash mismatch');
  ({'cyclonedx-1.7':assertCycloneDx17,'spdx-2.3':assertSpdx23,'spdx-3.0.1':assertSpdx30})[standard](JSON.parse(bytes));
  entries.push({path:`${row.repository.replace('/','--')}/${id}.${standard}.json`,content:bytes.toString()});
 }
}
entries.push({path:'README.txt',content:'DEEPBOM model artifact BOM examples — 2026-12-08\n\nEach JSON is a separate, schema-validated artifact BOM. The directory identifies the official source repository; the accompanying evidence receipts identify the exact file and commit. Import a CycloneDX 1.7 or SPDX 2.3 / 3.0.1 JSON only into a consumer supporting that version. These are artifact-level examples, not complete product BOMs or attestations. No model weights are included.\n\nThe analyzer was a source checkout whose exact version and source hashes are retained in evidence.json.gz. Schema validity does not verify training provenance, quality, safety, publisher authenticity or full standard field coverage.\n'});
const zip=spawnSync('python3',['-c',`import json,sys,zipfile
with zipfile.ZipFile(sys.argv[1],'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for row in json.load(sys.stdin):
  info=zipfile.ZipInfo(row['path'],(2026,12,8,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16
  z.writestr(info,row['content'])`,`${output}/bom-examples.zip`],{input:JSON.stringify(entries),encoding:'utf8',maxBuffer:1024**2});
if(zip.status!==0)throw Error(zip.stderr||'BOM ZIP creation failed');
const hashes=[];
for(const name of ['summary.json','evidence.json.gz','manifest.json.gz','bom-examples.zip'])hashes.push({file:name,sha256:sha256(await readFile(`${output}/${name}`))});
await writeFile(`${output}/checksums.json`,JSON.stringify({schema:'deepbom.evidence_downloads.v1',files:hashes},null,2)+'\n');
console.log(JSON.stringify({...summary,models:summary.models.length,bom_examples:entries.length-1}));
