import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir,readdir,stat} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import path from 'node:path';

const root='evidence/models',indexPath=`${root}/index.json`;
const names=['summary.json','evidence.json.gz','manifest.json.gz','bom-examples.zip','checksums.json'];
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const json=bytes=>JSON.parse(bytes.toString());
const encode=value=>JSON.stringify(value,null,2)+'\n';
const text=value=>String(value??'—').replaceAll('|','\\|').replace(/[\r\n]/g,' ');
const scopes={full_file_verified:'Whole file + payload',structure_verified:'Structure only',selected_artifacts_verified:'Selected CLI artifacts',access_restricted:'Access restricted',input_limit:'Input limit',failed:'Failed',no_selected_inspectable_weights:'Not inspected'};
const args=process.argv.slice(2),command=args.shift(),options={};
while(args.length){const key=args.shift(),value=args.shift();assert(/^--[a-z-]+$/.test(key)&&value&&!value.startsWith('--'),`Invalid option ${key}`);assert(!Object.hasOwn(options,key),'Duplicate option');options[key]=value;}
const allowed=command==='record'?['--input','--id','--title','--source-commit','--source-path']:command==='check'?['--base','--verify-source-commits']:[];
assert(['record','check'].includes(command),'Use record or check');
for(const key of Object.keys(options))assert(allowed.includes(key),`Unknown option ${key}`);

async function loadIndex(){try{return json(await readFile(indexPath));}catch(error){if(error.code!=='ENOENT')throw error;return {schema:'deepbom.model_evidence_history.v1',latest:null,runs:[]};}}
async function loadSnapshot(directory){
 const files=Object.fromEntries(await Promise.all(names.map(async name=>[name,await readFile(path.join(directory,name))])));
 assert(Object.values(files).reduce((n,b)=>n+b.length,0)<=64*1024**2,'Snapshot exceeds 64 MiB');
 const sums=json(files['checksums.json']);assert.equal(sums.schema,'deepbom.evidence_downloads.v1');
 assert.deepEqual(sums.files.map(f=>f.file).sort(),names.filter(n=>n!=='checksums.json').sort());
 for(const row of sums.files)assert.equal(hash(files[row.file]),row.sha256,`${directory}/${row.file}`);
 const summary=json(files['summary.json']),evidence=json(gunzipSync(files['evidence.json.gz'],{maxOutputLength:32*1024**2}));
 const inputs=json(gunzipSync(files['manifest.json.gz'],{maxOutputLength:16*1024**2}));
 assert.equal(summary.schema,'deepbom.major_model_evidence_summary.v1');assert.equal(evidence.schema,'deepbom.major_model_evidence.v1');
 assert(summary.models.length>0);assert.equal(new Set(summary.models.map(m=>m.repository)).size,summary.models.length);
 assert.equal(summary.models.length,evidence.rows.length);assert.equal(summary.models.length,inputs.models.models.length);
 const counts={};for(const row of summary.models){assert(scopes[row.status],`Unknown status ${row.status}`);counts[row.status]=(counts[row.status]||0)+1;const source=inputs.models.models.find(m=>m.repository===row.repository);assert(source&&source.revision===row.revision);}
 assert.deepEqual(counts,summary.status_counts);
 assert.equal(summary.tensor_files,evidence.rows.reduce((n,r)=>n+r.files.length,0));
 assert.equal(summary.serialized_tensors,evidence.rows.reduce((n,r)=>n+(r.tensor_count||0),0));
 for(const run of [evidence,...(evidence.additional_inspection_runs||[])])assert.equal(hash(Buffer.from(JSON.stringify(run.producer))),run.producer_sha256);
 const times=[evidence.generated_at,evidence.supplemental_graph_evidence?.generated_at,...(evidence.additional_inspection_runs||[]).map(r=>r.generated_at)];
 const recordedThrough=new Date(Math.max(...times.filter(Boolean).map(t=>{assert(Number.isFinite(Date.parse(t)));return Date.parse(t);}))).toISOString();
 return {files,summary,evidence,recordedThrough};
}
function gitBytes(commit,file){assert(/^[a-f0-9]{40}$/.test(commit),'Expected full source commit SHA');assert(/^[a-zA-Z0-9_./-]+$/.test(file)&&!file.split('/').includes('..'),'Invalid source path');return execFileSync('git',['show',`${commit}:${file}`],{maxBuffer:64*1024**2,stdio:['ignore','pipe','pipe']});}
function sourceCheck(meta,snapshot){for(const name of names)assert.equal(hash(gitBytes(meta.source_commit,`${meta.source_path}/${name}`)),hash(snapshot.files[name]),`Source commit mismatch: ${name}`);}
function modelChanges(previous,current){
 const prior=new Map((previous?.models||[]).map(m=>[m.repository,m]));const changes=[];
 for(const row of current.models){const old=prior.get(row.repository);if(!old||old.revision!==row.revision||old.status!==row.status||old.selected_file_count!==row.selected_file_count||old.tensor_count!==row.tensor_count)changes.push({repository:row.repository,previous_revision:old?.revision??null,revision:row.revision,previous_status:old?.status??null,status:row.status});prior.delete(row.repository);}
 for(const old of prior.values())changes.push({repository:old.repository,previous_revision:old.revision,revision:null,previous_status:old.status,status:'removed'});
 return changes;
}
// Keep version 1 rendering stable: archived reports are immutable.
function report(meta,snapshot){
 assert.equal(meta.report_version,1,'Unsupported report version');
 const s=snapshot.summary,c=s.status_counts,versions=[...new Set([snapshot.evidence,...(snapshot.evidence.additional_inspection_runs||[])].map(r=>r.producer.version))];
 const lines=[`# ${text(meta.title)}`,'',`Selection observed: **${s.observed_date}**. Inspection records through **${meta.recorded_through}**. Analyzer versions: **${versions.join(', ')}**.`,'',`[All recorded snapshots](../../README.md) · [Pinned source commit](https://github.com/JunHwan-Kwon/deepbom/commit/${meta.source_commit})`,'',`This snapshot covers **${s.models.length} repositories from ${s.publishers} publishers**. It records ${c.full_file_verified||0} whole-file checks, ${c.structure_verified||0} structure-only checks, ${c.selected_artifacts_verified||0} selected-artifact checks, ${c.input_limit||0} input limits and ${c.access_restricted||0} access restrictions.`,'',`**${s.tensor_files.toLocaleString('en-US')} tensor files / ${s.serialized_tensors.toLocaleString('en-US')} serialized tensors**. Supplemental CLI artifacts: ${s.supplemental_artifacts}. Independent payload checks: ${snapshot.evidence.independent_payload_numerics?.file_count||0}. These counts describe files and stored tensors, not verified active or trainable parameters.`,'','## Scope and limits','', '- Structure checks cover tensor headers, shape/dtype cardinality, byte offsets and shard-index bindings. SafeTensors calculations are compared with a separate integer implementation.', '- Whole-file checks additionally verify file SHA-256 and scan payload values; the independent numerical checks cover the recorded complete SafeTensors files.', '- Structure-only results do not validate full payload hashes or weight values. Unknown architecture projections, failed inputs and access restrictions remain visible.', '- No model execution, accuracy, latency, training provenance, safety, clinical validity or publisher endorsement is established. Model weights and credentials are not included.','','## Downloads','', '[Summary JSON](summary.json) · [Complete receipts](evidence.json.gz) · [Pinned inputs](manifest.json.gz) · [Example BOMs](bom-examples.zip) · [SHA-256 checksums](checksums.json) · [Snapshot metadata](run.json)','', 'The ZIP contains separate artifact BOM examples for CycloneDX 1.7, SPDX 2.3 and SPDX 3.0.1. Schema validation is separate from field completeness and provenance verification. Each receipt retains its actual analyzer source hashes.','','## Changes from the previous snapshot',''];
 if(meta.previous_id){lines.push(`[Previous snapshot](../${meta.previous_id}/README.md). ${meta.changes.length} model entries changed; unchanged models are carried forward, not counted as new inspections.`,'','| Model | Previous scope | Current scope |','| --- | --- | --- |');for(const row of meta.changes)lines.push(`| ${text(row.repository)} | ${text(scopes[row.previous_status]||row.previous_status||'New')} | ${text(scopes[row.status]||row.status)} |`);}else lines.push('Initial published selection. Subsequent snapshots preserve this record.');
 lines.push('','## Model results','','| Official model and pinned revision | Check scope | Tensor files | Serialized tensors | Architecture projection | Limits |','| --- | --- | ---: | ---: | --- | --- |');
 for(const row of [...s.models].sort((a,b)=>a.repository.localeCompare(b.repository))){const limits=[row.error,...(row.graph_limits||[]),row.installed_bundle_index_limit_exceeded?'Index exceeds installed bundle limit':null].filter(Boolean).join('; ');lines.push(`| [${text(row.repository)}](https://huggingface.co/${row.repository}/tree/${row.revision}) | ${scopes[row.status]} | ${row.selected_file_count} | ${row.tensor_count===null?'—':row.tensor_count.toLocaleString('en-US')} | ${text(row.architecture_status||'Not assessed')} | ${text(limits||'See scope above')} |`);}
 return lines.join('\n')+'\n';
}
function overview(index,snapshots){
 const last=index.runs.at(-1),latest=snapshots.at(-1)?.summary;
 if(!last)return '# Model inspection history\n\nNo published snapshots yet.\n';
 const unique=new Set(snapshots.flatMap(s=>s.summary.models.map(m=>m.repository))).size;
 return ['# Model inspection history','',`[Download model BOMs](boms/${last.id}/README.md) · [Latest model-by-model report](runs/${last.id}/README.md) · [Interactive explorer](https://deepbom.org/evaluate/models/) · [Machine-readable history](index.json) · [Independent consumer checks](consumer-checks/) · [Reproduction guide](../../docs/MODEL_ARTIFACT_EVIDENCE.md)`,'',`**${index.runs.length} archived snapshots · ${unique} distinct model repositories.** The latest snapshot contains ${latest.models.length} models from ${latest.publishers} publishers. Snapshots can revisit the same models; their model counts must not be added together.`,'','Each snapshot includes a readable result table, changes from its predecessor, exact source revisions, analyzer provenance, downloadable evidence and SHA-256 checksums. Existing snapshot directories are retained unchanged; updates receive a new ID. The validation commands check the recorded files and reject changes to earlier snapshots when compared with a Git baseline.','', 'A successful check covers only the stated artifact scope. Structure inspection does not validate weight values, and none of these results establishes runtime performance, model quality or publisher endorsement.','','| Snapshot | Records through (UTC) | Models | Whole file | Structure | Selected artifacts | Input limits | Access restricted | Changes |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',...index.runs.toReversed().map(r=>`| [${text(r.title)}](runs/${r.id}/README.md) | ${r.recorded_through} | ${r.models} | ${r.status_counts.full_file_verified||0} | ${r.status_counts.structure_verified||0} | ${r.status_counts.selected_artifacts_verified||0} | ${r.status_counts.input_limit||0} | ${r.status_counts.access_restricted||0} | ${r.changed_models} |`),'','## Add another result','', 'After inspecting pinned artifacts and reviewing the receipts, commit the result files locally and run:','','```sh','node scripts/model-evidence-history.mjs record \\','  --input corpus/major-model-evidence-2026-12-08 \\','  --id YYYY-MM-DD-descriptive-name \\','  --title "Descriptive inspection update" \\','  --source-commit FULL_PUBLIC_COMMIT_SHA','node scripts/model-evidence-history.mjs check','```','', 'Push the result commit and the new archive commit together. The source commit must contain the exact input files. The recorder verifies that binding, copies the evidence, creates the report and appends the history index. It refuses to overwrite an existing snapshot. Keep download credentials and original model weights outside the repository.',''].join('\n');
}

const index=await loadIndex();assert.equal(index.schema,'deepbom.model_evidence_history.v1');
if(command==='record'){
 for(const key of ['--input','--id','--title','--source-commit'])assert(options[key],`Missing ${key}`);
 const id=options['--id'];assert(/^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]{0,80}$/.test(id),'Invalid snapshot ID');
 assert(!index.runs.some(r=>r.id===id),'Snapshot ID already recorded; use a new ID');
 const directory=`${root}/runs/${id}`;try{await stat(directory);throw Error('Snapshot directory already exists');}catch(error){if(error.code!=='ENOENT')throw error;}
 const snapshot=await loadSnapshot(options['--input']);
 const previous=index.latest?await loadSnapshot(`${root}/runs/${index.latest}`):null;
 const meta={schema:'deepbom.model_evidence_snapshot.v1',report_version:1,id,title:options['--title'],previous_id:index.latest,observed_date:snapshot.summary.observed_date,recorded_through:snapshot.recordedThrough,source_commit:options['--source-commit'],source_path:options['--source-path']||options['--input'],changes:modelChanges(previous?.summary,snapshot.summary),files:names.map(file=>({file,sha256:hash(snapshot.files[file]),bytes:snapshot.files[file].length}))};
 sourceCheck(meta,snapshot);
 await mkdir(directory,{recursive:true});for(const name of names)await writeFile(`${directory}/${name}`,snapshot.files[name]);
 await writeFile(`${directory}/run.json`,encode(meta));await writeFile(`${directory}/README.md`,report(meta,snapshot));
 index.runs.push({id,title:meta.title,observed_date:meta.observed_date,recorded_through:meta.recorded_through,source_commit:meta.source_commit,models:snapshot.summary.models.length,publishers:snapshot.summary.publishers,status_counts:snapshot.summary.status_counts,changed_models:meta.changes.length,metadata_sha256:hash(Buffer.from(encode(meta)))});index.latest=id;
 await writeFile(indexPath,encode(index));
 await writeFile(`${root}/README.md`,overview(index,await Promise.all(index.runs.map(r=>loadSnapshot(`${root}/runs/${r.id}`)))));
 console.log(`Archived ${id}: ${meta.changes.length} changed model entries; existing snapshots retained.`);
}else{
 assert(index.runs.length>0,'Missing recorded snapshots');assert.equal(index.latest,index.runs.at(-1).id);
 assert.equal(new Set(index.runs.map(r=>r.id)).size,index.runs.length);
 assert.deepEqual((await readdir(`${root}/runs`)).sort(),index.runs.map(r=>r.id).sort());
 const snapshots=[];
 for(const [i,row]of index.runs.entries()){
  assert(/^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]{0,80}$/.test(row.id));
  const dir=`${root}/runs/${row.id}`,bytes=await readFile(`${dir}/run.json`),meta=json(bytes),snapshot=await loadSnapshot(dir);
  assert.equal(meta.schema,'deepbom.model_evidence_snapshot.v1');assert.equal(hash(bytes),row.metadata_sha256);
  assert.equal(meta.id,row.id);assert.equal(meta.previous_id,index.runs[i-1]?.id??null);
  assert.equal(meta.recorded_through,snapshot.recordedThrough);assert.equal(meta.recorded_through,row.recorded_through);
  assert.equal(meta.title,row.title);assert.equal(meta.source_commit,row.source_commit);assert(/^[a-f0-9]{40}$/.test(meta.source_commit));
  assert.equal(row.models,snapshot.summary.models.length);assert.equal(row.publishers,snapshot.summary.publishers);assert.deepEqual(row.status_counts,snapshot.summary.status_counts);
  assert.deepEqual(meta.changes,modelChanges(snapshots.at(-1)?.summary,snapshot.summary));assert.equal(row.changed_models,meta.changes.length);
  assert.deepEqual(meta.files,names.map(file=>({file,sha256:hash(snapshot.files[file]),bytes:snapshot.files[file].length})));
  assert.deepEqual((await readdir(dir)).sort(),[...names,'run.json','README.md'].sort());
  assert.equal(await readFile(`${dir}/README.md`,'utf8'),report(meta,snapshot));
  if(options['--verify-source-commits']==='true')sourceCheck(meta,snapshot);
  snapshots.push(snapshot);
 }
 assert.equal(await readFile(`${root}/README.md`,'utf8'),overview(index,snapshots));
 const latestMeta=json(await readFile(`${root}/runs/${index.latest}/run.json`));
 const current=await loadSnapshot(latestMeta.source_path);
 for(const name of names)assert.equal(hash(current.files[name]),hash(snapshots.at(-1).files[name]),`Current evidence has no matching latest snapshot: ${name}`);
 for(const file of await readdir(`${root}/consumer-checks`)){
  assert(/^[a-z0-9-]+\.json$/.test(file));
  const bytes=await readFile(`${root}/consumer-checks/${file}`);assert(bytes.length<1024**2,'Consumer receipt exceeds 1 MiB');
  const receipt=json(bytes);
  assert.equal(receipt.schema,'deepbom.model_bom_consumer_check.v1');
  assert(index.runs.some(r=>r.id===receipt.snapshot_id));
  const catalog=json(await readFile(`${root}/boms/${receipt.snapshot_id}/catalog.json`));
  assert.equal(receipt.models.length,catalog.models.length);assert.equal(new Set(receipt.models.map(r=>r.repository)).size,receipt.models.length);
  assert.match(receipt.tool.sha256,/^[a-f0-9]{64}$/);
  for(const row of receipt.models){
   const model=catalog.models.find(r=>r.repository===row.repository);assert(model);
   assert.equal(row.bom_sha256,model.downloads['cyclonedx-1.7'].sha256);
   assert.equal(row.validation,'passed');assert.equal(row.roundtrip_identity_hashes_properties_relationships,'preserved');
  }
 }
 const base=options['--base'];
 if(base&&base!=='0'.repeat(40)){
  assert(/^[a-f0-9]{40}$/.test(base),'Invalid baseline commit');execFileSync('git',['cat-file','-e',`${base}^{commit}`]);
  const tracked=execFileSync('git',['ls-tree','-r','--name-only',base,'--',root],{encoding:'utf8'}).trim().split('\n').filter(Boolean);
  if(tracked.includes(indexPath)){
   const previous=json(gitBytes(base,indexPath));assert.deepEqual(index.runs.slice(0,previous.runs.length),previous.runs,'History records must be append-only');
   for(const file of tracked.filter(f=>f.startsWith(`${root}/runs/`)||f.startsWith(`${root}/boms/`)||f.startsWith(`${root}/consumer-checks/`)))assert.equal(hash(await readFile(file)),hash(gitBytes(base,file)),`Archived record changed: ${file}`);
  }
 }
 console.log(`Model history verified: ${index.runs.length} immutable snapshots; source hashes, model changes, readable reports and latest evidence agree.`);
}
