const status=document.getElementById('evidenceStatus'),body=document.getElementById('modelRows');
const search=document.getElementById('modelSearch'),filter=document.getElementById('modelFilter');
const names={full_file_verified:'Whole-file checks',structure_verified:'Structure checks',selected_artifacts_verified:'Selected artifacts',access_restricted:'Access required',no_selected_inspectable_weights:'No selected weight format',failed:'Needs investigation',input_limit:'Input limit'};
const node=(tag,text,cls)=>{const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;};
let evidence,variants;
function render(){
 const query=search.value.trim().toLowerCase();const passing=['full_file_verified','structure_verified','selected_artifacts_verified'];
 const rows=evidence.models.filter(row=>(!query||`${row.repository} ${row.task||''}`.toLowerCase().includes(query))&&(!filter.value||(filter.value==='attention'?(row.status!=='access_restricted'&&(!passing.includes(row.status)||row.installed_bundle_index_limit_exceeded||row.graph_limits?.length)):row.status===filter.value)));
 body.replaceChildren();
 for(const row of rows){
  const tr=node('tr'),model=node('td'),link=node('a',row.repository);link.href=`https://huggingface.co/${row.repository}/tree/${row.revision}`;model.append(link,node('small',row.task||'Task not declared'));
  const checked=node('td');checked.append(node('span',names[row.status]||row.status,`evidence-badge ${passing.includes(row.status)?'':'evidence-attention'}`));
  checked.append(node('small',row.status==='full_file_verified'?'File identity and payload values':row.status==='structure_verified'?'Payload values not scanned':row.status==='access_restricted'?'Artifact bytes not inspected':'See recorded scope'));
  const scope=node('td',`${row.selected_file_count} selected files`);if(row.tensor_count!==null)scope.append(node('small',`${row.tensor_count.toLocaleString()} serialized tensors`));
  if(row.graph_artifacts)scope.append(node('small',`${row.graph_artifacts} additional CLI artifacts`));
  const more=node('td'),details=node('details');details.append(node('summary','Scope and limits'),node('p',`Commit: ${row.revision}`));
  if(row.formats.length)details.append(node('p',`Formats: ${row.formats.join(', ')}`));
  details.append(node('p',`Architecture projection: ${row.architecture_status||'not assessed'}. Whole-model runtime performance: not measured.`));
  if(row.shard_index_status)details.append(node('p',`Shard index: ${row.shard_index_status.replaceAll('_',' ')}.`));
  if(row.installed_bundle_index_limit_exceeded)details.append(node('p','The inspected index exceeds the installed package’s 16 MiB bundle-index limit. Per-file structure evidence does not imply that package import succeeds.'));
  if(row.error)details.append(node('p',row.error));
  for(const limit of row.graph_limits||[])details.append(node('p',limit));
  const variant=variants?.models.find(m=>m.repository===row.repository);if(variant){for(const [kind,label]of [['standard','Standard'],['extended','Extended · full analysis']]){const p=node('p');p.append(node('strong',label+' '));for(const [standard,title]of [['cyclonedx-1.7','CycloneDX 1.7'],['spdx-2.3','SPDX 2.3'],['spdx-3.0.1','SPDX 3.0.1']]){const a=node('a',title);a.href=variant.downloads[kind][standard].url;p.append(a,document.createTextNode(' · '));}details.append(p);}}
  more.append(details);tr.append(model,checked,scope,more);body.append(tr);
 }
 status.textContent=`${rows.length} of ${evidence.models.length} models shown. ${evidence.publishers} official publishers. Snapshot ${evidence.observed_date}.`;
}
try{
 const response=await fetch('/evidence/models/2026-12-08/summary.json');if(!response.ok)throw Error(`HTTP ${response.status}`);evidence=await response.json();
 if(evidence.schema!=='deepbom.major_model_evidence_summary.v1'||!Array.isArray(evidence.models))throw Error('Unexpected evidence schema');
 const counts=document.getElementById('evidenceCounts');
 for(const [label,value]of [['Named models',evidence.models.length],['Whole-file checks',evidence.status_counts.full_file_verified||0],['Structure checks',evidence.status_counts.structure_verified||0],['Access required',evidence.status_counts.access_restricted||0]]){const card=node('div',undefined,'evidence-count');card.append(node('strong',String(value)),node('span',label));counts.append(card);}
 try{const r=await fetch('/evidence/models/variants/catalog.json');if(r.ok)variants=await r.json();}catch{}
 search.addEventListener('input',render);filter.addEventListener('change',render);render();
}catch(error){status.textContent=`The evidence list could not be loaded (${error.message}). Use the downloadable receipts or retry.`;}
