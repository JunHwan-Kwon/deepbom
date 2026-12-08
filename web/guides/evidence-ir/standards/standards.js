const $=id=>document.getElementById(id);
const pageSize=40, state={manifest:null,version:null,fields:[],verification:null,page:1,request:0};
const filters={q:$('field-search'),status:$('status-filter'),group:$('group-filter'),required:$('required-filter'),extraction:$('extraction-filter')};
let suppressedCloses=0;
function el(tag,text,className) {const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;return node;}
function link(text,href,className) {const node=el('a',text,className),url=new URL(href,location.href);if(!['https:','http:'].includes(url.protocol))throw Error('Unsupported link protocol');node.href=url.href;return node;}
function option(value,label) {const node=el('option',label);node.value=value;return node;}
function writeURL(updates) {const url=new URL(location.href);for(const [key,value]of Object.entries(updates)){if(value)url.searchParams.set(key,String(value));else url.searchParams.delete(key);}history.replaceState(null,'',url);}
async function fetchJSON(url,expectedHash) {
  const response=await fetch(url,{cache:'no-cache'});if(!response.ok)throw Error(`Unable to load data (${response.status}): ${url}`);
  const bytes=await response.arrayBuffer();
  if(expectedHash) {const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(v=>v.toString(16).padStart(2,'0')).join('');if(hash!==expectedHash)throw Error('Catalog integrity mismatch. Reload and try again.');}
  return JSON.parse(new TextDecoder().decode(bytes));
}
function error(message) {$('load-error').hidden=false;$('load-error').textContent=message;}
function requirement(field) {return `${field.required?'Required when parent exists':'Optional'}${field.conditions.length?' · conditional / branch':''}${field.normativeOverride?' · normative requirement':''}`;}
function badge(field) {const node=el('span',state.manifest.statuses[field.status].label,'badge');node.dataset.status=field.status;return node;}
function choices(standard,selected) {
  const available=state.manifest.versions.filter(v=>v.standard===standard);
  $('standard-version').replaceChildren(...available.map(v=>option(v.id,v.version)));
  $('standard-version').value=available.some(v=>v.id===selected)?selected:available[0].id;
}
function setFilterOptions() {
  $('status-filter').replaceChildren(option('','All statuses'),...Object.entries(state.manifest.statuses).map(([k,v])=>option(k,v.label)));
  $('extraction-filter').replaceChildren(option('','All'),...Object.entries(state.manifest.extractionLabels).map(([k,v])=>option(k,v)));
  $('group-filter').replaceChildren(option('','All groups'),...[...new Set(state.fields.map(f=>f.group))].sort().map(v=>option(v,v)));
  const params=new URL(location.href).searchParams;
  for(const [key,node]of Object.entries(filters)) {const value=(params.get(key)||'').slice(0,200);node.value=node.tagName==='SELECT'&&![...node.options].some(o=>o.value===value)?'':value;}
  const requested=Number(params.get('page'));state.page=Number.isSafeInteger(requested)&&requested>0?requested:1;
}
function renderSummary() {
  $('status-summary').replaceChildren(...Object.entries(state.manifest.statuses).map(([key,status])=>{
    const node=el('button',undefined,'status-card');node.type='button';node.dataset.status=key;node.title=status.description;
    node.setAttribute('aria-pressed',String(filters.status.value===key));node.append(el('b',state.version.counts[key].toLocaleString()),el('span',status.label),el('small',status.en));
    node.addEventListener('click',()=>{filters.status.value=filters.status.value===key?'':key;filterChanged();});return node;
  }));
}
function filterChanged() {if(!state.version||!state.fields.length)return;state.page=1;writeURL({...Object.fromEntries(Object.entries(filters).map(([key,node])=>[key,node.value])),page:null,field:null});render();}
function render() {
  const query=filters.q.value.trim().toLocaleLowerCase();
  const fields=state.fields.filter(field=>{
    if(filters.status.value&&field.status!==filters.status.value)return false;
    if(filters.group.value&&field.group!==filters.group.value)return false;
    if(filters.extraction.value&&field.extraction!==filters.extraction.value)return false;
    if(filters.required.value==='required'&&!field.required)return false;
    if(filters.required.value==='optional'&&(field.required||field.conditions.length))return false;
    if(filters.required.value==='conditional'&&!field.conditions.length&&!field.normativeOverride)return false;
    return !query||[field.path,field.name,field.id,field.profile||'',field.note,...field.observations.flatMap(o=>o.paths)].join(' ').toLocaleLowerCase().includes(query);
  });
  const pages=Math.max(1,Math.ceil(fields.length/pageSize));state.page=Math.min(state.page,pages);
  const start=(state.page-1)*pageSize;
  $('result-count').textContent=`${fields.length.toLocaleString()} results / total ${state.fields.length.toLocaleString()} fields${fields.length?` · ${start+1}–${Math.min(start+pageSize,fields.length)}`:''}`;
  $('support-fields').replaceChildren(...fields.slice(start,start+pageSize).map(field=>{
    const row=el('tr');row.dataset.field=field.id;
    const title=el('td'),button=el('button',field.path,'field-link');button.type='button';button.setAttribute('aria-haspopup','dialog');button.addEventListener('click',()=>openField(field));
    title.append(button,el('small',`${field.profile?`${field.profile} · `:''}${requirement(field)}`));
    const status=el('td');status.append(badge(field));
    const extraction=el('td',state.manifest.extractionLabels[field.extraction]);
    const output=el('td');
    if(field.observations.length)output.append(el('code',field.observations[0].paths[0]),el('small',`${field.observations.length} passing cases; open for all paths`));
    else if(field.preservedPath)output.append(el('code',field.preservedPath),el('small','Related source declaration preserved; no native output'));
    else output.append(el('span','No automatic field output'),el('small','No passing automatic output case'));
    const input=el('td',state.manifest.declarationInputPolicies[field.declarationInput?.status]?.label||'Inspect input constraints');row.append(title,status,extraction,input,output);return row;
  }));
  $('empty-state').hidden=fields.length>0;$('page-status').textContent=`${state.page} / ${pages}`;
  $('previous-page').disabled=state.page===1;$('next-page').disabled=state.page===pages;
  renderSummary();
}
function sourceLink(parent,file,label) {
  const source=state.manifest.sources[file];if(!source)return;
  parent.append(link(label||file,source.url,'source-link'),el('span',`SHA-256 ${source.sha256}`,'source-hash'));
}
function openField(field,update=true) {
  if(update)writeURL({field:field.id});
  $('detail-title').textContent=field.path;
  const content=$('field-detail');content.replaceChildren();
  const summary=el('div',undefined,'detail-summary');summary.append(badge(field),el('span',state.manifest.extractionLabels[field.extraction],'badge'));content.append(summary,el('p',field.note),link('Permalink to this field',location.href,'permalink'));
  content.append(el('h3','Declaration input'),el('p',state.manifest.declarationInputPolicies[field.declarationInput?.status]?.note||'See the BOM input guide.'),link('BOM input format and examples','../../reference/bom-input/'));
  content.append(el('h3','Specification and requirements'),el('p',requirement(field)));
  if(field.normative) {
    const n=field.normative;content.append(el('p',`Official class document: minCount ${n.min} / maxCount ${n.max}${field.normativeOverride?' · Normative requirements exceed the JSON schema.':''}`),link('Official field specification ↗',n.specification,'source-link'),link('Inheritance and class requirements ↗',n.classSpecification,'source-link'));
  }
  for(const rule of field.normativeRules||[])content.append(el('p',`SPDX §${rule.section} · Required: ${rule.required} · Cardinality: ${rule.cardinality}`),link('Pinned official specification ↗',rule.specification,'source-link'));
  for(const condition of field.conditions)content.append(el('p',`Condition: ${condition}`));
  for(const origin of field.origins) {
    const hash=origin.indexOf('#'),filename=origin.slice(0,hash),pointer=origin.slice(hash),source=state.version.sources.find(s=>s.file===filename);
    content.append(link(`Official schema · ${origin}`,source.url+pointer,'source-link'));
  }
  const constraints=el('details');constraints.append(el('summary','Type, allowed values and format constraints'),el('pre',JSON.stringify(field.constraints,null,2)));content.append(constraints);
  content.append(el('h3','Emitted paths and executed verification cases'));
  if(!field.observations.length&&!field.preservedPath)content.append(el('p','No passing automatic output case is linked to this field. Inventory membership alone is not implementation coverage.'));
  const observations=field.observations.length?field.observations:field.preservationCase?[{case:field.preservationCase,paths:[field.preservedPath]}]:[];
  for(const observation of observations) {
    const example=state.verification.cases.find(c=>c.id===observation.case),box=el('div',undefined,'case');
    box.append(el('strong',`${example.result==='passed'?'Passed':'Unverified'} · ${observation.case}`),el('p',`Input mode: ${example.mode}`),el('p',example.description));
    for(const path of observation.paths)box.append(el('pre',path));content.append(box);
  }
  content.append(el('p','[*] represents observed array items. An empty array does not prove support for its child fields. Cases do not establish support for every allowed value or role.'));
  if(field.className==='ai_AIPackage'||field.className==='Relationship')content.append(link('AI profile license relationship cardinalities and targets ↗','https://spdx.github.io/spdx-spec/v3.0.1/model/AI/AI/','source-link'));
  content.append(el('h3','Implementation and verification sources'));
  content.append(el('p','Source snapshots are tied to this deployment. Additional regression links are references; passing status on this page is limited to the executed cases above.'));
  for(const owner of state.version.owners)sourceLink(content,owner);
  sourceLink(content,'scripts/standard-field-probes.mjs','Executed field verification cases');
  sourceLink(content,'config/standard-field-support.mjs','Field status rules and limits');
  for(const test of state.version.tests)sourceLink(content,test);
  if(!$('field-dialog').open)$('field-dialog').showModal();
}
async function loadVersion(id) {
  const request=++state.request;state.fields=[];$('download-json').disabled=true;$('support-fields').replaceChildren();$('result-count').textContent='Loading official fields and verification cases…';$('load-error').hidden=true;
  try {
    const version=state.manifest.versions.find(v=>v.id===id);if(!version)throw Error('Unsupported standard version.');
    const chunks=await Promise.all(version.chunks.map(c=>fetchJSON(c.url,c.sha256)));
    if(request!==state.request)return;
    state.version=version;state.fields=chunks.flat();
    if(state.fields.length!==version.fieldCount)throw Error('Field count differs from the catalog.');
    $('version-title').textContent=`${version.standard} ${version.version}`;
    $('version-scope').textContent=`${version.declarationCount.toLocaleString()} official property declarations → ${version.fieldCount.toLocaleString()} displayed fields${version.normativeOverrides?` · additional normative requirements: ${version.normativeOverrides}`:''}. ${version.cases.length} output cases executed and checked.`;
    $('official-spec').href=version.specification;$('inventory-total').textContent=`${version.fieldCount.toLocaleString()} FIELDS / ${version.standard} ${version.version}`;
    const pins=$('source-pins');pins.replaceChildren();
    for(const source of version.sources){const p=el('p');p.append(link(source.file,source.url),el('span',`SHA-256 ${source.sha256}`,'source-hash'));pins.append(p);}
    pins.append(el('p',`Support catalog format ${state.manifest.catalogVersion} · ${state.verification.cases.length} output cases · ${state.verification.negativeChecks.length} rejected-input checks. AI profiles require explicit declarations.`));
    pins.append(el('p',`${state.verification.declarationCases.length} version-specific declaration import cases passed, separately from automatic field coverage.`));
    setFilterOptions();render();$('download-json').disabled=false;
    const fieldId=new URL(location.href).searchParams.get('field');
    if(fieldId) {const field=state.fields.find(f=>f.id===fieldId);if(field)openField(field,false);else error('Field not found in this version.');}
  }catch(e){if(request===state.request){error(e.message);$('result-count').textContent='Could not load fields. Reload or inspect the catalog JSON.';}}
}
function closeDetailForNavigation() {if($('field-dialog').open){suppressedCloses++;$('field-dialog').close();}}
$('close-detail').addEventListener('click',()=>$('field-dialog').close());
$('field-dialog').addEventListener('close',()=>{if(suppressedCloses){suppressedCloses--;return;}writeURL({field:null});});
$('standard').addEventListener('change',()=>{closeDetailForNavigation();choices($('standard').value);writeURL({version:$('standard-version').value,standard:$('standard').value,field:null,group:null,page:null});loadVersion($('standard-version').value);});
$('standard-version').addEventListener('change',()=>{closeDetailForNavigation();writeURL({version:$('standard-version').value,field:null,group:null,page:null});loadVersion($('standard-version').value);});
$('filters').addEventListener('submit',e=>e.preventDefault());
for(const node of Object.values(filters))node.addEventListener(node.tagName==='INPUT'?'input':'change',filterChanged);
$('reset-filters').addEventListener('click',()=>{for(const node of Object.values(filters))node.value='';filterChanged();});
for(const [id,delta]of [['previous-page',-1],['next-page',1]])$(id).addEventListener('click',()=>{state.page+=delta;writeURL({page:state.page===1?null:state.page});render();});
$('download-json').addEventListener('click',()=>{const blob=new Blob([JSON.stringify({schema:'deepbom.standard_field_support_export.v1',version:state.version,scope:state.manifest.scope,statuses:state.manifest.statuses,extractionLabels:state.manifest.extractionLabels,fields:state.fields,verification:state.verification,sources:state.manifest.sources},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob),a=el('a');a.href=url;a.download=`deepbom-${state.version.id}-field-support.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
async function route() {closeDetailForNavigation();const params=new URL(location.href).searchParams;const selected=state.manifest.versions.find(v=>v.id===params.get('version'))||state.manifest.versions.find(v=>v.standard===params.get('standard'))||state.manifest.versions[0];$('standard').value=selected.standard;choices(selected.standard,selected.id);await loadVersion(selected.id);if(params.has('version')&&!state.manifest.versions.some(v=>v.id===params.get('version')))error('The requested version is not available. Showing a supported version.');}
try {const manifest=await fetchJSON('./support.json');const verification=await fetchJSON(manifest.verification,manifest.verificationSha256);state.manifest=manifest;state.verification=verification;await route();window.addEventListener('popstate',route);}catch(e){error(e.message);$('result-count').textContent='Could not load the field inventory.';}
