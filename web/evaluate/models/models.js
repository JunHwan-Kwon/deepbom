const status=document.getElementById('evidenceStatus'),body=document.getElementById('modelRows');
const search=document.getElementById('modelSearch'),filter=document.getElementById('modelFilter');
const names={full_file_verified:'Whole-file checks',structure_verified:'Structure checks',selected_artifacts_verified:'Selected artifacts',access_restricted:'Access required',no_selected_inspectable_weights:'No selected weight format',failed:'Needs investigation',input_limit:'Input limit'};
const node=(tag,text,cls)=>{const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;};
let evidence,variants,inspection;
function render(){
 const query=search.value.trim().toLowerCase();const passing=['full_file_verified','structure_verified','selected_artifacts_verified'];
 const current=row=>inspection?.models.find(m=>m.repository===row.repository&&m.revision===row.revision);
 const currentStatus=row=>current(row)?.listed_status||row.status;
 const rows=evidence.models.filter(row=>(!query||`${row.repository} ${row.task||''}`.toLowerCase().includes(query))&&(!filter.value||(filter.value==='attention'?(row.installed_bundle_index_limit_exceeded||(!current(row)?.supplemental?.length&&row.graph_limits?.length)):currentStatus(row)===filter.value)));
 body.replaceChildren();
 for(const row of rows){
  const latest=current(row),payloadComplete=latest?.payload_status==='complete',displayStatus=currentStatus(row);
  const tr=node('tr'),model=node('td'),link=node('a',row.repository);link.href=`https://huggingface.co/${row.repository}/tree/${row.revision}`;model.append(link,node('small',row.task||'Task not declared'));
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
  const variant=latest?.bom_directory?{downloads:Object.fromEntries(['standard','extended'].map(kind=>[kind,Object.fromEntries(['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'].map(standard=>[standard,{url:`https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/${latest.bom_directory}/${standard}.${kind}.json`}]))]))}:variants?.models.find(m=>m.repository===row.repository);if(variant){for(const [kind,label]of [['standard','Standard'],['extended','Extended · full analysis']]){const p=node('p');p.append(node('strong',label+' '));for(const [standard,title]of [['cyclonedx-1.7','CycloneDX 1.7'],['spdx-2.3','SPDX 2.3'],['spdx-3.0.1','SPDX 3.0.1']]){const a=node('a',title);a.href=variant.downloads[kind][standard].url;p.append(a,document.createTextNode(' · '));}details.append(p);}}
  const observed=latest;
  if(observed){
   details.append(node('p',`Serialized structure: ${observed.structure_status}. Quantization declarations retained: ${observed.raw_quantization_declarations}. Source-specific quantization validation: ${observed.quantization_status}.`));
   const a=node('a','Download complete structure and quantization observations (JSON.gz)');a.href=observed.observations_url;details.append(a);
   details.append(node('p',`Full payload checkpoint ${inspection.captured_at}: ${observed.completed_files}/${observed.planned_files} selected weight files completed; ${observed.verified_bytes.toLocaleString()} bytes SHA-256 verified. ${observed.payload_status==='complete'?'Every selected stored value was scanned.':'This checkpoint does not establish complete payload coverage.'}`));
   for(const f of observed.payload_files){const p=node('p'),a=node('a',`Full payload receipt: ${f.path}`);a.href=f.url;p.append(a);details.append(p);}
   for(const f of observed.supplemental){const p=node('p'),a=node('a',f.label||'Additional weight evidence');a.href=f.url;p.append(a);details.append(p);}
   if(observed.payload_status==='complete')checked.append(node('small',`New full payload check completed (${inspection.checkpoint})`));
  }
  more.append(details);tr.append(model,checked,scope,more);body.append(tr);
 }
 status.textContent=`${rows.length} of ${evidence.models.length} models shown. ${evidence.publishers} official publishers. Initial snapshot ${evidence.observed_date}${inspection?`; newer payload checkpoint ${inspection.checkpoint}`:''}.`;
}
try{
 const response=await fetch('/evidence/models/2026-12-08/summary.json');if(!response.ok)throw Error(`HTTP ${response.status}`);evidence=await response.json();
 if(evidence.schema!=='deepbom.major_model_evidence_summary.v1'||!Array.isArray(evidence.models))throw Error('Unexpected evidence schema');
 try{const r=await fetch('/evidence/models/variants/catalog.json');if(r.ok)variants=await r.json();}catch{}
 try{const r=await fetch('/evaluate/models/inspection-progress.json');if(r.ok){const data=await r.json();if(data.schema==='deepbom.model_inspection_index.v1'&&Array.isArray(data.models))inspection=data;}}catch{}
 const eligible=new Set(inspection?.models.map(m=>`${m.repository}@${m.revision}`));
 evidence.models=evidence.models.filter(row=>inspection?eligible.has(`${row.repository}@${row.revision}`):['full_file_verified','structure_verified','selected_artifacts_verified'].includes(row.status));
 evidence.publishers=new Set(evidence.models.map(m=>m.repository.split('/')[0])).size;
 const listedCounts={};for(const row of evidence.models){const state=inspection?.models.find(m=>m.repository===row.repository&&m.revision===row.revision)?.listed_status||row.status;listedCounts[state]=(listedCounts[state]||0)+1;}
 const counts=document.getElementById('evidenceCounts');
 for(const [label,value]of [['Named models',evidence.models.length],['Whole-file checks',listedCounts.full_file_verified||0],['Structure checks',listedCounts.structure_verified||0],['Selected artifact checks',listedCounts.selected_artifacts_verified||0]]){const card=node('div',undefined,'evidence-count');card.append(node('strong',String(value)),node('span',label));counts.append(card);}
 search.addEventListener('input',render);filter.addEventListener('change',render);render();
}catch(error){status.textContent=`The evidence list could not be loaded (${error.message}). Use the downloadable receipts or retry.`;}
