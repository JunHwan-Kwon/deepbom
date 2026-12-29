import {entrySearchState} from './entry-search-state.js';
import {matchingTasks} from './model-task.js';
import {appendModelFacts} from './entry-model-card.js';
import {parseModelQuery,matchModelEntry,suggestModelQueries} from './model-query.js';
let mounted = null;
export function mountEntryDiscovery() {
if (mounted || typeof document === "undefined") return mounted;
const input=document.getElementById('modelNameSearch'),form=document.getElementById('modelSearchForm'),root=document.getElementById('homeSearchResults'),status=document.getElementById('homeSearchStatus');
if (!input || !form || !root || !status) return;
let entries=[],loaded=false,loading=null,declaredOnly=false,atlas=null,atlasLoading=null;
const state=entrySearchState(input,{render,setDeclared:value=>{declaredOnly=value;},getDeclared:()=>declaredOnly});
const node=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
const link=(label,url)=>{const a=node('a',label);a.href=url;return a;};
async function load(){
 if(loaded)return loading;loading??=fetch('/web/data/discovery.json',{credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(30000)}).then(async response=>{if(!response.ok)throw Error('Public catalog unavailable.');const data=await response.json();if(data.schema!=='deepbom.entry_discovery.v1')throw Error('Unsupported catalog.');entries=data.entries;loaded=true;return data;}).catch(error=>{loading=null;throw error;});return loading;
}
const inspectId=new URLSearchParams(location.search).get('inspect');
if(inspectId)void load().then(()=>{const record=entries.find(e=>e.id===inspectId&&e.kind==='model');if(!record)return;const note=node('p',`Select your local copy of ${record.title}${record.variant?' · '+record.variant:''}. The catalog file SHA-256 is ${record.artifact_sha256||'not recorded'}. Analysis checks the file you select; this link does not download or select a file.`);note.className='entry-inspection-context';note.append(link(' Return to recorded evidence',record.href));document.getElementById('artifactEntry').append(note);}).catch(()=>{status.textContent='The linked catalog record could not load. You can still select and inspect your local file.';});
async function render(){
 state.write();document.getElementById('artifactEntry').dataset.query=String(Boolean(input.value.trim()));
 const value=input.value.trim(),term=value.toLocaleLowerCase();atlas?.filter(value);root.hidden=!term;document.body.dataset.publicQuery=String(Boolean(term));status.textContent='';
 if(!term){root.replaceChildren();return;}
 status.textContent=loaded?'':'Loading the public model catalog…';
 try{await load();if(value!==input.value.trim())return;
  const intent=parseModelQuery(value),unknown=[],rows=[];
  const explicitDeclared=intent.filters.some(f=>f.key==='tasks')&&intent.filters.filter(f=>f.key==='tasks').every(f=>f.basis==='declared');
  if(declaredOnly)for(const f of intent.filters)if(f.key==='tasks'){f.basis='declared';f.label='declared task: '+f.value;}
  for(const entry of entries){const result=matchModelEntry(entry,intent);if(result==='match')rows.push(entry);else if(result==='unknown')unknown.push(entry);}
  rows.sort((a,b)=>Number(b.title.toLocaleLowerCase()===term)-Number(a.title.toLocaleLowerCase()===term)||Number(a.kind==='guide')-Number(b.kind==='guide')||a.title.localeCompare(b.title));
  const heading=node('h3',intent.kind==='identity'?`${rows.length} exact file ${rows.length===1?'identity':'identities'}`:intent.kind==='identity-prefix'?`${rows.length} hash-prefix ${rows.length===1?'candidate':'candidates'} · full hash verification required`:intent.kind==='properties'?`${rows.length} ${rows.length===1?'record satisfies':'records satisfy'} the indexed conditions`:`${rows.length} ${rows.length===1?'result':'results'}`);root.replaceChildren(heading);
  if(intent.kind==='unsupported')root.append(node('p',intent.reason));
  if(intent.filters.length)root.append(node('p','Conditions: '+intent.filters.map(f=>f.label).join(' · ')));
  if(intent.terms.length&&intent.filters.length)root.append(node('p','Name or description: '+intent.terms.join(' ')));
  const taskFilters=intent.filters.filter(f=>f.key==='tasks');
  if(taskFilters.length){
   const inferred=rows.filter(e=>taskFilters.some(f=>matchingTasks(e,f).every(t=>t.basis==='inferred'))).length;
   const taskSummary=node('p',`Task evidence: ${rows.length-inferred} declared · ${inferred} inferred from recorded input/output shapes.`);taskSummary.className='entry-task-summary';root.append(taskSummary);
   const control=node('label'),toggle=node('input');toggle.type='checkbox';toggle.checked=declaredOnly||explicitDeclared;toggle.disabled=explicitDeclared;toggle.addEventListener('change',()=>{declaredOnly=toggle.checked;render().then(()=>root.querySelector('.entry-task-control input')?.focus());});control.append(toggle,document.createTextNode(' Only declared tasks'));control.className='entry-task-control';root.append(control);
  }

  if(unknown.length)root.append(node('p',`${unknown.length} other ${unknown.length===1?'record lacks':'records lack'} evidence for one or more conditions. They are excluded from matches. Device delegation and scale granularity are not indexed; size conditions use the total size of the recorded selected files, from pinned source manifests; missing sizes never pass.`));
  if(unknown.some(e=>!e.facts))root.append(node('p',`${unknown.filter(e=>!e.facts).length} of these are inspection-only entries without a searchable property profile.`));
  if(intent.kind==='hub'){const action=node('button','Choose files from this Hugging Face repository');action.type='button';action.onclick=()=>{const field=document.getElementById('huggingFaceUrl');for(const d of document.querySelectorAll('.advanced-artifact-inputs,#huggingFacePicker'))d.open=true;field.value=intent.url;field.dispatchEvent(new Event('input',{bubbles:true}));field.focus();field.scrollIntoView({block:'center'});};root.append(action,node('p','Opening the file picker does not download model weights. Select a file and review its size before downloading.'));}
  for(const row of rows.slice(0,12)){
   const item=node('article'),title=node('h4',row.title),details=node('p',row.kind==='guide'?row.description:`${({weights:'Format not recorded',safetensors:'SafeTensors',gguf:'GGUF',onnx:'ONNX',tflite:'TFLite'})[row.format]||row.format} · revision ${row.revision.slice(0,12)}${row.variant?' · '+row.variant:''}`),actions=node('nav');actions.setAttribute('aria-label',`${row.title} actions`);
   if(row.structure){const show=node('button','Show on map');show.type='button';show.onclick=async()=>{await mounted.map();await atlas?.select(row.id);document.getElementById('atlasSection').scrollIntoView({block:'start'});};actions.append(show);}
   if(row.structure){const compare=node('button','Compare');compare.type='button';compare.onclick=()=>import('./workspace-comparison.js').then(m=>m.openCatalogComparison(row.id,null,row.facts?.operator_count==null?'tensor':'skeleton'));actions.append(compare);}
   if(row.bom){
    const bom=link('Download BOM',row.bom);let downloading=false;
    bom.onclick=async event=>{
     if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
     event.preventDefault();if(downloading)return;downloading=true;bom.textContent='Preparing BOM…';
     try{
      const response=await fetch(row.bom,{credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(30000)});
      if(!response.ok)throw Error('Download failed');const blob=await response.blob(),url=URL.createObjectURL(blob),a=link('Download',url);
      a.download=row.title.replace(/[^a-zA-Z0-9._-]/g,'-')+'.cyclonedx.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
     }catch{status.textContent='Could not download this BOM. Try again or open its inspection evidence.';}
     finally{downloading=false;bom.textContent='Download BOM';}
    };actions.append(bom);
   }
   if(row.evidence&&row.evidence!==row.structure)actions.append(link('Inspection & BOM','/search/#evidence='+encodeURIComponent(row.id)));
   if(row.href&&row.kind==='guide')actions.append(link('Read guide',row.href));
   if(row.href&&row.kind==='model')title.replaceChildren(link(row.title,row.href));
   item.append(title,details);
   if(row.kind==='model')appendModelFacts(item,row);
   item.append(actions);root.append(item);
  }
  if(!rows.length&&intent.kind==='text'){
   const suggestions=suggestModelQueries(entries,value);
   if(suggestions.length){const nearby=node('div');nearby.className='entry-suggestions';nearby.append(node('p','Nearby catalog names — versions or sizes may differ:'));
    for(const title of suggestions){const choice=node('button',title);choice.type='button';choice.onclick=()=>{input.value=title;input.focus();render();};nearby.append(choice);}root.append(nearby);
   }
  }
  status.textContent=heading.textContent+'. '+(unknown.length?`${unknown.length} ${unknown.length===1?'record remains':'records remain'} unassessed for the requested conditions.`:intent.kind==='identity'&&!rows.length?'No exact file hash is indexed. This catalog is finite; select the file to inspect its structure.':rows.length>12?'Showing the first 12 results. Refine the name to narrow the list.':rows.length?'Search runs locally; its URL can be shared. BOM links refer to the displayed revision.':'No matching public record. Try a broader name or select your local model file.');
 }catch{if(value!==input.value.trim())return;status.textContent='Could not load the public catalog. Try again, or open the model library below.';}
}
mounted={map(){
 atlasLoading??=import('./home-model-atlas.js').then(m=>m.mountHomeAtlas({load,reset:()=>{atlas=null;atlasLoading=null;mounted.map();},searchRecords:term=>{
  const intent=parseModelQuery(term);if(declaredOnly)for(const f of intent.filters)if(f.key==='tasks')f.basis='declared';
  return entries.filter(e=>e.kind==='model'&&matchModelEntry(e,intent)==='match');
 }})).then(view=>atlas=view).catch(()=>{atlasLoading=null;if(!document.querySelector('#modelAtlas button'))document.getElementById('modelAtlas').textContent='The model map could not load. Reload this page or open the full model library.';});return atlasLoading;
}};
input?.addEventListener('input',render);form?.addEventListener('submit',event=>{event.preventDefault();render().then(()=>{if(root.hidden)return;const heading=root.querySelector('h3');if(heading){heading.tabIndex=-1;heading.focus({preventScroll:true});}root.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'});});});
if(new URL(location.href).searchParams.has('q'))state.restore();else render();
return mounted;
}
