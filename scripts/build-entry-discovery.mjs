import {publishLibraryBom} from './library-bom-metadata.mjs';
import {publishedInspections,inspectionSummary} from './model-page-evidence.mjs';
import {modelPagePath} from '../web/lib/model-presentation.js';
import {inspectionFactsLoader,storageTypes} from './entry-inspection-facts.mjs';
import {declaredTask} from '../web/lib/model-query.js';
import {graphInterfaces,taskEvidenceForGraph} from '../web/lib/model-task.js';
import {PUBLIC_SAMPLE_MODELS} from '../web/lib/sample-models.js';
import {readFile,writeFile,mkdir,stat} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {DOCUMENTATION_PAGES} from '../web/guides/docs-catalog.js';
const json=async p=>JSON.parse(await readFile(p,'utf8'));
const catalog=await json('web/search/data/catalog.json');
const index=JSON.parse(gunzipSync(await readFile(`web/search/data/${catalog.index.file}`)));
const taskClarifications=await json('corpus/model-task-clarifications.json');
const inspection=await json('web/evaluate/models/inspection-progress.json');
const variants=await json('evidence/models/variants/2026-12-08-full-analysis/catalog.json');
const key=m=>`${m.repository}@${m.revision}`;
const downloads=new Map(variants.models.map(m=>[key(m),m.downloads.standard['cyclonedx-1.7'].url]));
const raw='https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/';
const evidence=m=>`/search/?q=${encodeURIComponent(m.repository)}&revision=${encodeURIComponent(m.revision)}`;
// File bytes are sourced from immutable manifests, never tensor payload sums.
const sizesByHash=new Map(),inventories=new Map(),sizeSources=[],taskEvidence=new Map(),declarations=new Map();
const sourceId=source=>{let id=sizeSources.indexOf(source);if(id<0){id=sizeSources.length;sizeSources.push(source);}return id;};
function recordInventory(model,files,source){const id=key(model),rows=inventories.get(id)||[];rows.push({files,source});inventories.set(id,rows);}
function recordSize(file,source){const hash=file.sha256||file.upstream_sha256,bytes=file.size_bytes;if(!/^[a-f0-9]{64}$/.test(hash||'')||!Number.isSafeInteger(bytes)||bytes<0)return;if(sizesByHash.has(hash)&&sizesByHash.get(hash).bytes!==bytes)throw Error('Conflicting file size for '+hash);sizesByHash.set(hash,{bytes,source});}
for(const source of ['corpus/major-model-evidence-2026-12-08.manifest.json','corpus/major-model-graphs-2026-12-08.manifest.json','corpus/public-multiformat-corpus.v1.json','corpus/public-tflite-corpus.v1.json']){
 const manifest=await json(source);
 for(const item of manifest.models||manifest.artifacts||[]){const files=item.files||[item.file||item];for(const file of files)recordSize(file,source);if(item.repository&&item.revision){recordInventory(item,files,source);if(!declarations.has(key(item)))declarations.set(key(item),{...item,manifest_source:source});}}
}
for(const model of index.models){
 const descriptor=model.evidence?.source_descriptor;if(descriptor?.size_bytes)recordSize({sha256:model.artifact_sha256,size_bytes:descriptor.size_bytes},descriptor.source_manifest||model.source_url);
 const declarations=[];taskEvidence.set(model.id,declarations);
 if(model.task)declarations.push({task:model.task,field:model.evidence?.source_descriptor?.task_field||'pipeline_tag',source:model.evidence?.source_descriptor?.task_source?.url||model.hub?.source_url||model.source_url});
 const digest=model.hub?.source_sha256;if(!/^[a-f0-9]{64}$/.test(digest||''))continue;
 const source=`evidence/search/incremental/observations/${digest}.json`;let raw;try{raw=await readFile(source);}catch(e){if(e.code==='ENOENT')continue;throw e;}
 if(createHash('sha256').update(raw).digest('hex')!==digest)throw Error('Hub observation digest mismatch');
 const doc=JSON.parse(raw);if(doc.id!==model.repository||doc.sha!==model.revision)continue;
 for(const [field,tags]of [['pipeline_tag',[doc.pipeline_tag]],['cardData.tags',doc.cardData?.tags],['tags',doc.tags]])for(const tag of Array.isArray(tags)?tags:[]){const task=declaredTask(tag);if(task&&!declarations.some(d=>d.task===task))declarations.push({task,field,source});}
 const files=(doc.siblings||[]).map(f=>({path:f.rfilename,size_bytes:f.size,sha256:f.lfs?.sha256}));for(const file of files)recordSize(file,source);recordInventory(model,files,source);
}
for(const sample of PUBLIC_SAMPLE_MODELS)recordSize({sha256:sample.sha256,size_bytes:sample.byteLength},'web/lib/sample-models.js');
for(const d of taskClarifications.declarations){if(!taskEvidence.has(d.id))throw Error('Unknown task identity: '+d.id);taskEvidence.set(d.id,[{task:d.task,field:d.field,source:d.source}]);}
function selectedFileSize(model,profile){
 const direct=sizesByHash.get(model.artifact_sha256||profile.identity.artifact_sha256);if(direct&&profile.scope.selected_files?.length===1)return direct;
 const selected=profile.scope.selected_files||[];if(!selected.length||new Set(selected).size!==selected.length)return null;
 for(const inventory of inventories.get(key(model))||[]){
  const files=selected.map(path=>inventory.files.find(f=>f.path===path));if(files.some(f=>!f||!Number.isSafeInteger(f.size_bytes)||f.size_bytes<0))continue;
  const bytes=files.reduce((sum,f)=>sum+f.size_bytes,0);if(Number.isSafeInteger(bytes))return {bytes,source:inventory.source};
 }
 return null;
}
const models=index.models.map(m=>({id:m.id,title:m.repository,revision:m.revision,format:m.format||'weights',kind:'model',description:m.task||'Public model artifact',structure:`/search/#model=${encodeURIComponent(m.id)}`,bom:m.evidence.public_bom||(m.format&&m.evidence.bom_directory?`${raw}${m.evidence.bom_directory}/cyclonedx-1.7.standard.json`:downloads.get(key(m))||null),evidence: m.evidence.public_observation|| (m.evidence.observation_path?raw+m.evidence.observation_path:inspection.models.some(row=>key(row)===key(m))?evidence(m):`/search/#model=${encodeURIComponent(m.id)}`)}));
// Build compact answer facts from the same pinned profiles, without reading weights.
for(const [position,m]of index.models.entries()){
 const row=models[position],profile=JSON.parse(gunzipSync(await readFile('web/search/data/'+m.profile.file))),graph=profile.graph;
 const dtypes=m.summary.dtypes,storage=storageTypes(dtypes);
 const interfaces=graphInterfaces(graph),inputs=interfaces.inputs.map(({shape,dtype})=>({shape,dtype})),outputs=interfaces.outputs.map(({shape,dtype})=>({shape,dtype}));
 const operators=graph?Object.entries(graph.nodes.reduce((o,n)=>(o[n.op]=(o[n.op]||0)+1,o),{})).sort((a,b)=>b[1]-a[1]):null;
 const patterns=graph?[]:null;
 if(graph){
  if(graph.nodes.some(n=>/DEPTHWISE|Depthwise/.test(n.op)||n.op==='Conv'&&n.attributes?.some?.(a=>a.name==='group'&&a.int_value>1&&a.int_value===n.inputs[0]?.shape?.[1]&&n.inputs[1]?.shape?.[1]===1)))patterns.push('depthwise');
  if(graph.nodes.some(n=>n.op==='QuantizeLinear')&&graph.nodes.some(n=>n.op==='DequantizeLinear'))patterns.push('qdq');
  if(graph.nodes.some(n=>n.op==='CUSTOM'||n.domain&&!['ai.onnx','','com.microsoft'].includes(n.domain)))patterns.push('custom-op');
 }
 const formats=[...new Set((profile.scope.selected_files||[]).map(file=>file.split('.').at(-1)).filter(f=>['gguf','safetensors','onnx','tflite'].includes(f)))];if(!m.format&&formats.length===1)row.format=formats[0];
 row.artifact_sha256=m.artifact_sha256||profile.identity.artifact_sha256||null;row.license=m.license==='NOASSERTION'?null:m.license;row.artifact_file=profile.scope.selected_files?.length===1?profile.scope.selected_files[0]:null;row.source=m.source_url;
 const size=selectedFileSize(m,profile);
 row.facts={declared_tasks:[...new Set((taskEvidence.get(m.id)||[]).map(d=>d.task))],task_evidence:taskEvidence.get(m.id)||[],file_count:profile.scope.selected_files?.length??null,dtypes,storage,operator_count:graph?.nodes.length??null,tensor_count:m.summary.tensor_count,elements:m.summary.elements,inputs,operators,patterns,bytes:size?.bytes??null,bytes_source:size?sourceId(size.source):null,declared_architecture:m.summary.declared_architecture};
 row.facts.outputs=outputs;
 row.facts.dtype_inventory=Object.entries(profile.tensors.reduce((counts,t)=>(counts[t.dtype]=(counts[t.dtype]||0)+1,counts),{}));
 row.facts.tasks=taskEvidenceForGraph(graph,taskEvidence.get(m.id)||[]).map(t=>({...t,...(t.basis==='inferred'||t.normalization?{profile:m.profile.file}:{} )}));
 if(row.evidence===row.structure)row.evidence=null;
}
const seen=new Set(index.models.map(key));
const loadInspectionFacts=await inspectionFactsLoader();
for(const m of inspection.models)if(!seen.has(key(m))){
 const row={id:key(m),title:m.repository,revision:m.revision,kind:'model',format:'weights',description:'Recorded model inspection',structure:null,bom:downloads.get(key(m))||null,evidence:evidence(m)};
 const observed=await loadInspectionFacts(m),declared=declarations.get(key(m));
 row.license=declared?.license_declaration||null;row.source=declared?.source||null;
 const task=declared?.task?[{task:declared.task,field:'task',source:declared.manifest_source}]:[];
 row.description=declared?.task||'Recorded weight inventory';
 if(observed){
  const profile={identity:{},scope:{selected_files:observed.files}},size=selectedFileSize(m,profile);
  const formats=[...new Set(observed.files.map(f=>f.split('.').at(-1)))];if(formats.length===1)row.format=formats[0];
  const {files,...facts}=observed;
  row.facts={...facts,storage:storageTypes(observed.dtypes),declared_tasks:task.map(t=>t.task),task_evidence:task,tasks:taskEvidenceForGraph(null,task),
   file_count:files.length,bytes:size?.bytes??null,bytes_source:size?sourceId(size.source):null,operator_count:null,inputs:[],outputs:[],operators:null,patterns:null};
 }else row.facts={declared_tasks:task.map(t=>t.task),task_evidence:task,tasks:taskEvidenceForGraph(null,task),file_count:null,bytes:null,storage:null,dtypes:null,tensor_count:null,operator_count:null,inputs:[],outputs:[],operators:null,patterns:null};
 models.push(row);
}
// Reuse an existing BOM only when its receipt binds the exact artifact bytes.
const published=await publishedInspections(process.cwd());
for(const row of models){const saved=inspectionSummary(published,row);if(saved){row.bom ||= saved.bom;row.evidence ||= saved.href;}}
const groups=new Map();for(const row of models){if(!groups.has(row.title))groups.set(row.title,[]);groups.get(row.title).push(row);}
const paths=new Set();for(const rows of groups.values()){
 rows.sort((a,b)=>(b.facts?.bytes??0)-(a.facts?.bytes??0)||a.id.localeCompare(b.id));
 for(const [i,row]of rows.entries()){
  row.href=modelPagePath(row.title)+(i?'files/'+encodeURIComponent(row.id)+'/':'');
  if(rows.length>1)row.variant=row.artifact_file||row.revision;
  if(paths.has(row.href))throw Error('Duplicate model page: '+row.href);paths.add(row.href);
 }
}
for(const row of models)await publishLibraryBom(row,{check:process.argv.includes('--check')});
const document={schema:'deepbom.entry_discovery.v1',size_sources:sizeSources,search_snapshot:catalog.snapshot,search_artifacts:index.models.length,inspection_snapshot:inspection.captured_at,inspection_models:inspection.models.length,entries:[...models,...DOCUMENTATION_PAGES.map(m=>({id:m.path,title:m.title,kind:'guide',description:m.description,keywords:m.keywords,href:m.path}))]};
await mkdir('web/data',{recursive:true});
const output='web/data/discovery.json',bytes=JSON.stringify(document)+'\n';
if(process.argv.includes('--check')){if(await readFile(output,'utf8')!==bytes)throw Error('Run node scripts/build-entry-discovery.mjs to refresh the public entry index.');}
else await writeFile(output,bytes);
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
const rows=inspection.models.slice(0,6).map(m=>`<tr><td><a href="${esc(modelPagePath(m.repository))}">${esc(m.repository)}</a><small>Revision ${esc(m.revision.slice(0,12))}</small></td><td>${m.payload_status==='complete'?'Whole-file checks':m.listed_status==='structure_verified'?'Structure checks':'Selected artifact checks'}</td><td>${m.completed_files??0}/${m.planned_files??0} selected weight files scanned</td><td><a href="${esc(evidence(m))}">Inspection details</a>${downloads.has(key(m))?` · <a href="${esc(downloads.get(key(m)))}">CycloneDX Standard BOM</a>`:''}</td></tr>`).join('\n');
const path='web/evaluate/models/index.html',html=await readFile(path,'utf8');
const next=html.replace(/<tbody id="modelRows">[\s\S]*?<\/tbody>/,`<tbody id="modelRows">${rows}</tbody>`);
if(process.argv.includes('--check')){if(html!==next)throw Error('Recorded model fallback rows are stale.');}else await writeFile(path,next);
console.log(`Entry discovery: ${models.length} artifact/inspection entries, ${DOCUMENTATION_PAGES.length} guides; no model downloads.`);

for (const [file,id,copy] of [
 ['web/index.html','atlasScope',`${index.models.length} comparison profiles in this map · ${models.length} recorded artifact inspections in the full library. Repositories may include several files.`],
 ['web/search/index.html','catalogScope',`${models.length} model records in one library: ${index.models.length} comparison profiles (${catalog.snapshot}) and ${inspection.models.length} recorded model inspections (captured ${inspection.captured_at.slice(0,10)}), merged by repository and revision. A profile is not a complete payload check.`],
 ['web/evaluate/models/index.html','inspectionSnapshot',`Latest inspection list: ${inspection.captured_at.slice(0,10)} · ${inspection.models.length} named models. The downloadable baseline is dated 2026-12-08. “Current” refers to this recorded list, not a live scan.`],
]) {
 const before=await readFile(file,'utf8'),after=before.replace(new RegExp(`(<p id="${id}"[^>]*>)[\\s\\S]*?</p>`),(_m,open)=>`${open}${esc(copy)}</p>`);
 if(before===after&&!before.includes(esc(copy)))throw Error(`Missing ${id} placeholder`);
 if(process.argv.includes('--check')){if(before!==after)throw Error(`${file} scope description is stale.`);}else await writeFile(file,after);
}

const standards=['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'],contents=['standard','extended'],directories={};
for(const directory of [...new Set(inspection.models.map(m=>m.bom_directory).filter(Boolean))]) {
  if(!/^evidence\/models\/[a-zA-Z0-9_./-]+$/.test(directory)||directory.split('/').includes('..'))throw Error('Invalid BOM directory');
  directories[directory]=await Promise.all(contents.map(kind=>Promise.all(standards.map(async standard=>{
    const file=await stat(`${directory}/${standard}.${kind}.json`);if(!file.isFile())throw Error('Missing BOM file');return file.size;
  }))));
}
const sizesPath='web/data/bom-sizes.json',sizes=JSON.stringify({schema:'deepbom.bom_download_sizes.v1',standards,contents,directories})+'\n';
if(process.argv.includes('--check')){if(await readFile(sizesPath,'utf8')!==sizes)throw Error('Recorded BOM byte sizes are stale.');}else await writeFile(sizesPath,sizes);

const example=models.find(m=>m.title==='google/tflite-mobilenet-v2-int8'),homePath='web/index.html',home=await readFile(homePath,'utf8');
const preview=`<strong>Recorded example: MobileNet V2 UINT8</strong><p>${example.facts.operator_count} serialized operators · ${(example.facts.bytes/1048576).toFixed(2)} MiB · input ${example.facts.inputs.map(t=>t.shape.join(' × ')).join(', ')} · declared ${example.license}</p><a href="${esc(example.href)}">Inspect this public artifact</a><p>For your file: inspect findings and deployment assumptions, compare structures, and download a BOM.</p>`;
const nextHome=home.replace(/(<div id="entryPreview">)[\s\S]*?<\/div>/,(_m,open)=>open+preview+'</div>');
if(process.argv.includes('--check')){if(home!==nextHome)throw Error('Home example preview is stale.');}else await writeFile(homePath,nextHome);
