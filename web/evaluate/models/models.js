import {modelPagePath} from '/web/lib/model-presentation.js';
import {matchesModelQuery} from '/web/lib/model-query.js';
const status=document.getElementById('evidenceStatus'),body=document.getElementById('modelRows');
const search=document.getElementById('modelSearch'),filter=document.getElementById('modelFilter');
const names={full_file_verified:'Whole-file checks',structure_verified:'Structure checks',selected_artifacts_verified:'Selected artifacts',access_restricted:'Access required',no_selected_inspectable_weights:'No selected weight format',failed:'Needs investigation',input_limit:'Input limit'};
const node=(tag,text,cls)=>{const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;};
const standard=document.getElementById('bomStandard'),variantChoice=document.getElementById('bomVariant');
let evidence,variants,inspection,bomSizes,requestedRevision='';
const byteLabel=n=>Number.isSafeInteger(n)&&n>=0?`${(n/(n>=1000000?1000000:1000)).toFixed(1)} ${n>=1000000?'MB':'KB'}`:'Size unavailable';
function readLocation(){
 const params=new URL(location.href).searchParams;
 search.value=params.get('q')||'';filter.value=params.get('inspection')||'';
 standard.value=['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'].includes(params.get('standard'))?params.get('standard'):'cyclonedx-1.7';
 variantChoice.value=params.get('variant')==='extended'?'extended':'standard';requestedRevision=params.get('revision')||'';
}
function locationFor(repository=null,revision=null){
 const url=new URL(location.href);url.search='';url.hash='';
 const q=repository||search.value.trim();if(q)url.searchParams.set('q',q);
 if(filter.value&&!repository)url.searchParams.set('inspection',filter.value);
 if(revision||requestedRevision)url.searchParams.set('revision',revision||requestedRevision);
 url.searchParams.set('standard',standard.value);url.searchParams.set('variant',variantChoice.value);return url;
}
function update(){history.replaceState(null,'',locationFor());render();}
function downloadsFor(row,variant){
 const area=node('div',undefined,'model-downloads'),download=node('button','Download BOM'),copy=node('button','Copy model link'),message=node('p');
 message.setAttribute('role','status');download.type=copy.type='button';
 const chosenStandard=standard.value,chosenVariant=variantChoice.value;
 const downloadRecord=variant?.downloads?.[chosenVariant]?.[chosenStandard];
 const selected=downloadRecord?.url;
 download.textContent=`Download BOM · ${byteLabel(downloadRecord?.bytes)}`;
 if(Number.isSafeInteger(downloadRecord?.bytes))download.title=`${downloadRecord.bytes.toLocaleString('en-US')} bytes · ${chosenVariant}`;
 if(selected){
  const source=node('a','View source JSON');source.href=selected;source.target='_blank';source.rel='noopener';
  download.onclick=async()=>{
   download.disabled=true;message.textContent='Preparing download…';
   try{
    const url=new URL(selected);if(url.origin!=='https://raw.githubusercontent.com'||!url.pathname.startsWith('/JunHwan-Kwon/deepbom/'))throw Error('Unrecognized evidence source');
    const response=await fetch(url,{signal:AbortSignal.timeout(60000)});if(!response.ok)throw Error(`HTTP ${response.status}`);
    const blob=await response.blob(),href=URL.createObjectURL(blob),link=node('a');
    link.href=href;link.download=`${row.repository.replaceAll('/','--')}--${row.revision.slice(0,12)}--${chosenStandard}.${chosenVariant}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(href),10000);
    message.textContent='BOM download prepared. Its recorded scope is described below.';
   }catch(error){message.textContent=`Download failed (${error.message}). Retry or open View source JSON.`;}finally{download.disabled=false;}
  };
  area.append(download,source);
 }else area.append(node('p','No BOM published for this recorded inspection.'));
 copy.onclick=async()=>{const url=locationFor(row.repository,row.revision).href;try{await navigator.clipboard.writeText(url);message.textContent='Model link copied, including artifact revision and BOM selection.';}catch{message.textContent=url;}};
 area.append(copy,message);return area;
}
readLocation();window.addEventListener('popstate',()=>{readLocation();if(evidence)render();});
function render(){
 const query=search.value.trim().toLowerCase();const passing=['full_file_verified','structure_verified','selected_artifacts_verified'];
 const current=row=>inspection?.models.find(m=>m.repository===row.repository&&m.revision===row.revision);
 const currentStatus=row=>current(row)?.listed_status||row.status;
 const rows=evidence.models.filter(row=>(!requestedRevision||row.revision===requestedRevision)&&(!query||matchesModelQuery(`${row.repository} ${row.task||''}`,query))&&(!filter.value||(filter.value==='attention'?(row.installed_bundle_index_limit_exceeded||(!current(row)?.supplemental?.length&&row.graph_limits?.length)):currentStatus(row)===filter.value)));
 body.replaceChildren();
 for(const row of rows){
  const latest=current(row),payloadComplete=latest?.payload_status==='complete',displayStatus=currentStatus(row);
  const tr=node('tr'),model=node('td'),link=node('a',row.repository);link.href=modelPagePath(row.repository);model.append(link,node('small',row.task||'Task not declared'));
  const checked=node('td');checked.append(node('span',names[displayStatus]||displayStatus,`evidence-badge ${passing.includes(displayStatus)?'':'evidence-attention'}`));
  checked.append(node('small',payloadComplete?'Every selected weight file scanned':row.status==='full_file_verified'?'File identity and payload values':row.status==='structure_verified'?'Payload values not scanned':row.status==='access_restricted'?'Artifact bytes not inspected':'See recorded scope'));
  const scope=node('td',row.selected_file_count?`${row.selected_file_count} selected files`:latest?.supplemental?.length?'Selected additional artifacts':'See recorded scope');if(row.tensor_count!==null)scope.append(node('small',`${row.tensor_count.toLocaleString()} serialized tensors`));
  if(row.graph_artifacts)scope.append(node('small',`${row.graph_artifacts} additional CLI artifacts`));
  const more=node('td'),details=node('details');details.append(node('summary','Scope and limits'),node('p',`Commit: ${row.revision}`));
  if(row.formats.length)details.append(node('p',`Formats: ${row.formats.join(', ')}`));
  details.append(node('p',`Initial snapshot architecture-specific rules: ${row.architecture_status||'not assessed'}. Whole-model runtime performance: not measured.`));
  if(row.shard_index_status)details.append(node('p',`Shard index: ${row.shard_index_status.replaceAll('_',' ')}.`));
  if(row.installed_bundle_index_limit_exceeded)details.append(node('p','The inspected index exceeds the installed package’s 16 MiB bundle-index limit. Per-file structure evidence does not imply that package import succeeds.'));
  if(row.error)details.append(node('p',row.error));
  for(const limit of row.graph_limits||[])details.append(node('p',`${latest?.supplemental?.length?'Initial snapshot limitation: ':''}${limit}`));
  const variant=latest?.bom_directory?{downloads:Object.fromEntries(['standard','extended'].map(kind=>[kind,Object.fromEntries(['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'].map(standard=>[standard,{url:`https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/${latest.bom_directory}/${standard}.${kind}.json`,bytes:bomSizes?.directories?.[latest.bom_directory]?.[bomSizes.contents.indexOf(kind)]?.[bomSizes.standards.indexOf(standard)]}]))]))}:variants?.models.find(m=>m.repository===row.repository);more.append(downloadsFor(row,variant));
  const observed=latest;
  if(observed){
   details.append(node('p',`Serialized structure: ${observed.structure_status}. Quantization declarations retained: ${observed.raw_quantization_declarations}. Source-specific quantization validation: ${observed.quantization_status}.`));
   const a=node('a','Download complete structure and quantization observations (JSON.gz)');a.href=observed.observations_url;details.append(a);
   details.append(node('p',`Full payload checkpoint ${inspection.captured_at}: ${observed.completed_files}/${observed.planned_files} selected weight files completed; ${observed.verified_bytes.toLocaleString()} bytes SHA-256 verified. ${observed.payload_status==='complete'?'Every selected stored value was scanned.':'This checkpoint does not establish complete payload coverage.'}`));
   for(const f of observed.payload_files){const p=node('p'),a=node('a',`Full payload receipt: ${f.path}`);a.href=f.url;p.append(a);details.append(p);}
   for(const f of observed.supplemental){const p=node('p'),a=node('a',f.label||'Additional weight evidence');a.href=f.url;p.append(a);details.append(p);}
   if(observed.payload_status==='complete')checked.append(node('small',`New full payload check completed (${inspection.checkpoint})`));
  }
  more.append(details);[model,checked,scope,more].forEach((cell,i)=>cell.dataset.label=['Official model','Inspection','Observed scope','BOM and evidence'][i]);tr.append(model,checked,scope,more);body.append(tr);
 }
 status.textContent=`${rows.length} of ${evidence.models.length} models shown. ${evidence.publishers} official publishers. Initial snapshot ${evidence.observed_date}${inspection?`; newer payload checkpoint ${inspection.checkpoint}`:''}.`;
}
try{
 const response=await fetch('/evidence/models/2026-12-08/summary.json');if(!response.ok)throw Error(`HTTP ${response.status}`);evidence=await response.json();
 if(evidence.schema!=='deepbom.major_model_evidence_summary.v1'||!Array.isArray(evidence.models))throw Error('Unexpected evidence schema');
 try{const r=await fetch('/evidence/models/variants/catalog.json');if(r.ok)variants=await r.json();}catch{}
 try{const r=await fetch('/web/data/bom-sizes.json');if(r.ok){const data=await r.json();if(data.schema==='deepbom.bom_download_sizes.v1'&&Array.isArray(data.contents)&&Array.isArray(data.standards)&&data.directories&&typeof data.directories==='object')bomSizes=data;}}catch{}
 try{const r=await fetch('/evaluate/models/inspection-progress.json');if(r.ok){const data=await r.json();if(data.schema==='deepbom.model_inspection_index.v1'&&Array.isArray(data.models))inspection=data;}}catch{}
 const eligible=new Set(inspection?.models.map(m=>`${m.repository}@${m.revision}`));
 evidence.models=evidence.models.filter(row=>inspection?eligible.has(`${row.repository}@${row.revision}`):['full_file_verified','structure_verified','selected_artifacts_verified'].includes(row.status));
 evidence.publishers=new Set(evidence.models.map(m=>m.repository.split('/')[0])).size;
 const listedCounts={};for(const row of evidence.models){const state=inspection?.models.find(m=>m.repository===row.repository&&m.revision===row.revision)?.listed_status||row.status;listedCounts[state]=(listedCounts[state]||0)+1;}
 const counts=document.getElementById('evidenceCounts');
 for(const [label,value]of [['Named models',evidence.models.length],['Whole-file checks',listedCounts.full_file_verified||0],['Structure checks',listedCounts.structure_verified||0],['Selected artifact checks',listedCounts.selected_artifacts_verified||0]]){const card=node('div',undefined,'evidence-count');card.append(node('strong',String(value)),node('span',label));counts.append(card);}
 search.addEventListener('input',()=>{requestedRevision='';update();});for(const control of [filter,standard,variantChoice])control.addEventListener('change',update);render();
}catch(error){status.textContent=`The evidence list could not be loaded (${error.message}). Use the downloadable receipts or retry.`;}
