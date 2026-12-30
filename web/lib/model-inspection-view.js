// Model identity is repository + revision. Never borrow evidence from another revision.
const el=(tag,value,cls)=>{const n=document.createElement(tag);if(value!=null)n.textContent=value;if(cls)n.className=cls;return n;};
const link=(label,url)=>{const a=el('a',label);a.href=url;return a;};
const key=m=>`${m.title||m.repository}@${m.revision}`;
const raw='https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/';
const size=n=>Number.isSafeInteger(n)?`${(n/(n>=1000000?1000000:1000)).toFixed(1)} ${n>=1000000?'MB':'KB'}`:'size not recorded';
const names={full_file_verified:'Whole-file checks',structure_verified:'Structure checks',selected_artifacts_verified:'Selected artifact checks'};
export async function loadModelInspections(){
 const [records,sizes,baseline]=await Promise.all(['/evaluate/models/inspection-progress.json','/web/data/bom-sizes.json','/evidence/models/2026-12-08/summary.json'].map(async url=>{const r=await fetch(url,{credentials:'omit',signal:AbortSignal.timeout(30000)});if(!r.ok)throw Error('Inspection records unavailable');return r.json();}).map((promise,i)=>i===2?promise.catch(()=>({models:[]})):promise));
 if(records.schema!=='deepbom.model_inspection_index.v1'||sizes.schema!=='deepbom.bom_download_sizes.v1')throw Error('Unexpected inspection data');
 const byIdentity=new Map(records.models.map(m=>[key(m),m])),initial=new Map(baseline.models.map(m=>[key(m),m]));
 return {records,sizes,get:entry=>byIdentity.get(key(entry)),initial:entry=>initial.get(key(entry)),attention:entry=>{const b=initial.get(key(entry)),r=byIdentity.get(key(entry));return Boolean(b?.installed_bundle_index_limit_exceeded||(!r?.supplemental?.length&&b?.graph_limits?.length));}};
}
export function inspectionLabel(record,profile){return record?record.payload_status==='complete'?'Whole-file checks':names[record.listed_status]||'Recorded inspection':profile?'Structure profile available':'Inspection record unavailable';}
export function mountModelInspection(root,entry,store,{standard='cyclonedx-1.7',variant='standard',onChange=()=>{}}={}){
 root.replaceChildren();root.className='model-inspection';root.dataset.modelId=entry.id;
 const record=store?.get(entry),profile=Boolean(entry.structure);
 root.append(el('h3','Inspection and BOM'),el('strong',inspectionLabel(record,profile),'inspection-state'));
 if(record){
  root.append(el('p',`${record.completed_files}/${record.planned_files} selected weight files scanned · ${record.verified_bytes.toLocaleString('en-US')} bytes verified. Snapshot ${store.records.captured_at.slice(0,10)}.`));
  root.append(el('p',record.payload_status==='complete'?'All selected stored values were scanned. This does not establish model accuracy or conversion correctness.':'Payload coverage is incomplete. Structure observations do not establish uninspected weight values.','note'));
 }else root.append(el('p',profile?'A structural comparison profile is available. Full payload inspection is not established by this profile.':'No structural comparison profile is available for this recorded model.','note'));
 const downloads=el('div',null,'inspection-downloads'),message=el('p');message.setAttribute('role','status');
 const choices=el('div',null,'controls'),format=el('select'),content=el('select');format.setAttribute('aria-label','BOM standard');content.setAttribute('aria-label','BOM content');
 const directory=record?.bom_directory;
 const sizes=store?.sizes;
 const validDirectory=directory&&/^evidence\/models\/[a-zA-Z0-9_./-]+$/.test(directory)&&!directory.split('/').includes('..')&&sizes?.directories?.[directory];
 if(validDirectory){
  for(const [value,label]of [['cyclonedx-1.7','CycloneDX 1.7'],['spdx-2.3','SPDX 2.3'],['spdx-3.0.1','SPDX 3.0.1']])format.add(new Option(label,value));
  for(const [value,label]of [['standard','Standard — inventory'],['extended','Extended — inventory and evidence']])content.add(new Option(label,value));
  format.value=[...format.options].some(o=>o.value===standard)?standard:'cyclonedx-1.7';content.value=variant==='extended'?'extended':'standard';
  for(const [label,input]of [['BOM standard',format],['BOM content',content]]){const field=el('label',label);field.append(input);choices.append(field);}root.append(choices);
 }
 let selected,downloadName,downloading=false;
 const download=el('button'),source=link('View source JSON','#');download.type='button';
 function update(){
  message.textContent='';
  if(validDirectory){selected=raw+directory+'/'+format.value+'.'+content.value+'.json';const bytes=sizes.directories[directory][sizes.contents.indexOf(content.value)]?.[sizes.standards.indexOf(format.value)];download.textContent='Download BOM · '+size(bytes);download.title=Number.isSafeInteger(bytes)?bytes.toLocaleString('en-US')+' bytes · '+content.value:'Size not recorded';downloadName=format.value+'.'+content.value;}
  else {selected=entry.bom;download.textContent='Download recorded BOM';downloadName='recorded-bom';}
  source.href=selected||'#';downloads.replaceChildren();
  if(selected)downloads.append(download,source);else downloads.append(el('p','No BOM published for this artifact and revision.'));
 }
 format.onchange=content.onchange=()=>{update();onChange({standard:format.value,variant:content.value});};
 download.onclick=async()=>{
  if(downloading||!selected)return;downloading=true;download.disabled=true;message.textContent='Preparing download…';
  const url=selected,name=downloadName;
  try{
   if(!url.startsWith(raw)&&!/^\/search\/data\/boms\/[a-f0-9]{64}\.cdx\.json$/.test(url))throw Error('Unrecognized evidence source');
   const r=await fetch(url,{credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(60000)});if(!r.ok)throw Error(`HTTP ${r.status}`);
   const blob=await r.blob(),href=URL.createObjectURL(blob),a=link('Download',href);a.download=entry.title.replaceAll('/','--')+'--'+entry.revision.slice(0,12)+'--'+name+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(href),10000);message.textContent='BOM download prepared.';
  }catch{message.textContent='Could not download the BOM. Retry or open the source JSON.';}finally{downloading=false;download.disabled=false;}
 };
 update();root.append(downloads,message);
 const initial=store?.initial(entry);
 const details=el('details'),summary=el('summary','Scope, receipts and limitations');details.append(summary,el('p','Recorded revision: '+entry.revision));
 if(record){
  details.append(el('p',`Structure: ${record.structure_status}. Quantization validation: ${record.quantization_status.replaceAll('_',' ')}.`),link('Structure and quantization observations (JSON.gz)',record.observations_url));
  for(const file of record.payload_files||[]){const row=el('p');row.append(link('Payload receipt: '+file.path,file.url));details.append(row);}
  for(const file of record.supplemental||[]){const row=el('p');row.append(link(file.label||'Additional evidence',file.url));details.append(row);}
 }else if(entry.evidence&&!entry.evidence.startsWith('/evaluate/models/'))details.append(link('Recorded inspection source',entry.evidence));
 if(initial){if(initial.installed_bundle_index_limit_exceeded)details.append(el('p','This index exceeds the installed package’s 16 MiB bundle-index limit. Per-file evidence does not establish package import support.'));for(const note of initial.graph_limits||[])details.append(el('p',(record?.supplemental?.length?'Initial snapshot limitation: ':'')+note));if(initial.error)details.append(el('p',initial.error));if(initial.formats?.length)details.append(el('p','Recorded formats: '+initial.formats.join(', ')));}
 details.append(el('p','Receipts describe their recorded file scope and analyzer version. They do not establish runtime performance, task accuracy or release approval.','note'));root.append(details);
 if(!store){const warning=el('p','The inspection list could not be loaded. Published BOM links remain available; reload to retry inspection details.','note');root.append(warning);}
}
