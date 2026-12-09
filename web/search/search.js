const $=id=>document.getElementById(id),fmt=value=>Number(value).toLocaleString('en-US'),pct=value=>value==null?'Not assessed':`${value.toFixed(2)}%`;
const text=(tag,value,className)=>{const node=document.createElement(tag);if(value!=null)node.textContent=String(value);if(className)node.className=className;return node;};
const link=(label,url)=>{const node=text('a',label);node.href=url;return node;};
let worker,sequence=0,pending=new Map(),models=[],modelMap=new Map(),catalog,query=null,queryId=null,ranked=new Map(),comparison=null,candidateId=null,modelOffset=0,tensorOffset=0,busy=false;
function status(message,error=false){$('status').textContent=message;$('status').dataset.error=String(error);}
function createWorker(){
 worker?.terminate();for(const {reject,timer} of pending.values()){clearTimeout(timer);reject(Error('Search was restarted.'));}pending.clear();
 worker=new Worker(new URL('./search-worker.js',import.meta.url),{type:'module',name:'deepbom-model-search'});
 worker.onmessage=({data})=>{const request=pending.get(data.id);if(!request)return;if(data.type==='status'){status(data.message);return;}
  clearTimeout(request.timer);pending.delete(data.id);if(data.type==='error')request.reject(Error(data.message));else request.resolve(data.result);};
 worker.onerror=event=>{for(const {reject,timer} of pending.values()){clearTimeout(timer);reject(Error(event.message||'Search worker failed.'));}pending.clear();$('retry').hidden=false;};
}
function request(operation,payload={}){return new Promise((resolve,reject)=>{const id=++sequence;const timer=setTimeout(()=>{pending.delete(id);reject(Error('Search timed out. Retry loading to restart the worker.'));$('retry').hidden=false;},180000);pending.set(id,{resolve,reject,timer});worker.postMessage({id,operation,payload});});}
function setBusy(value){busy=value;for(const id of ['localFiles','clearQuery','exportQuery','exportComparison'])$(id).disabled=value;document.querySelectorAll('[data-model-action]').forEach(button=>button.disabled=value);$('queryPanel').setAttribute('aria-busy',String(value));}
function metrics(target,values){target.replaceChildren(...values.map(([value,label])=>{const node=text('div',null,'stat');node.append(text('strong',value),text('span',label));return node;}));}
function rankFor(model){const score=model.impact.score;return score==null?null:1+models.filter(m=>m.impact.score!=null&&m.impact.score>score+1e-10).length;}
const similarityOf=r=>r?.graph_similarity?.operator_family_graph?.rarity_weighted_similarity??r?.graph_similarity?.similarity??r?.structure?.similarity??-1;
function publicLinks(target,model){target.replaceChildren();if(!model)return;
 const root=`https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/${model.evidence.bom_directory}`;
 target.append(link('Pinned publisher source ↗',model.source_url),link(`License declaration: ${model.license} ↗`,model.license_url),link('Search evidence profile ↓',new URL(`data/${model.profile.file}`,location.href).href));
 for(const pair of model.pair_evidence||[])target.append(link(`Paired-weight receipt: ${pair.method} · ${pair.status} ↗`,`https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/${pair.path}`));
 if(model.evidence.bom_directory)target.append(link('CycloneDX 1.7 BOM ↗',`${root}/cyclonedx-1.7.extended.json`),link('SPDX 3.0.1 BOM ↗',`${root}/spdx-3.0.1.extended.json`));
}
function renderCatalog(){
 const term=$('filter').value.trim().toLowerCase(),publisher=$('publisher').value,order=$('sort').value;
 let rows=models.filter(m=>m.id!==queryId&&(!publisher||m.repository.split('/')[0]===publisher)&&`${m.repository} ${m.task||''} ${m.summary.declared_architecture.join(' ')}`.toLowerCase().includes(term));
 rows.sort((a,b)=>order==='similarity'?Number(!!ranked.get(b.id)?.graph_similarity)-Number(!!ranked.get(a.id)?.graph_similarity)||similarityOf(ranked.get(b.id))-similarityOf(ranked.get(a.id))||a.repository.localeCompare(b.repository):order==='downloads'?(b.hub.downloads??-1)-(a.hub.downloads??-1)||a.repository.localeCompare(b.repository):order==='name'?a.repository.localeCompare(b.repository):(b.impact.score??-1)-(a.impact.score??-1)||a.repository.localeCompare(b.repository));
 if(modelOffset>=rows.length)modelOffset=0;$('resultCount').textContent=`${fmt(rows.length)} matching public models${queryId?' · query model omitted':''} · ${catalog.snapshot}`;
 $('scoreHeading').textContent=order==='similarity'?'Structure similarity':order==='downloads'?'Hub downloads':'Structure spread';
 $('modelRows').replaceChildren(...rows.slice(modelOffset,modelOffset+12).map(model=>{
  const tr=text('tr'),name=text('td'),score=text('td'),inventory=text('td'),action=text('td');
  const button=text('button',model.repository,'model-name');button.type='button';button.dataset.modelAction='query';button.disabled=busy;button.onclick=()=>chooseQuery({id:model.id});
  name.append(button,text('small',`${model.revision.slice(0,12)} · ${model.license}`),text('small',model.summary.declared_architecture.join(' / ')||'Architecture name not declared'));
  if(order==='similarity'){
   const scored=ranked.get(model.id),family=Number.isFinite(scored?.graph_similarity?.operator_family_graph?.similarity)?scored.graph_similarity.operator_family_graph:null,match=family||scored?.graph_similarity||scored?.structure;score.append(text('span',pct(scored?.graph_similarity?match?.rarity_weighted_similarity??match?.similarity:match?.similarity??null),'score'),text('small',`${family?'Rarity-weighted multiscale graph':scored?.graph_similarity?'Raw graph':'Tensor templates'} · query ${pct(match?.query_coverage??null)} · candidate ${pct(match?.candidate_coverage??null)}`));
   if(match?.similarity!=null){const bar=text('div',null,'score-meter'),fill=text('span');fill.style.width=`${match.similarity}%`;bar.append(fill);score.append(bar);}
  }else if(order==='downloads')score.append(text('span',model.hub.downloads==null?'Unknown':fmt(model.hub.downloads),'score'),text('small',`Observed ${model.hub.observed_at.slice(0,10)} · not unique users`));
  else score.append(text('span',model.impact.score==null?'Unranked':model.impact.score.toFixed(2),'score'),text('small',`Rank ${rankFor(model)??'—'} · ${model.impact.structurally_related_publishers}/${model.impact.compared_publishers} other publishers`));
  inventory.append(text('span',`${fmt(model.summary.tensor_count)} tensors`),text('small',`${fmt(model.summary.payload_hash_count)} payload digests`),text('small',`${model.summary.dtypes.slice(0,4).join(', ')}${model.summary.dtypes.length>4?'…':''}`));
  const select=text('button',query?'Compare':'Use as query',query?'primary':'');select.type='button';select.disabled=busy;select.dataset.modelAction=query?'compare':'query';select.setAttribute('aria-label',`${query?'Compare with':'Use as query'} ${model.repository}`);select.onclick=()=>query?chooseCandidate(model.id):chooseQuery({id:model.id});action.append(select);tr.append(name,score,inventory,action);return tr;
 }));
 if(!rows.length){const tr=text('tr'),td=text('td','No models match these filters. Try a broader name or another publisher.');td.colSpan=4;tr.append(td);$('modelRows').append(tr);}
 $('modelPage').textContent=rows.length?`${modelOffset+1}–${Math.min(modelOffset+12,rows.length)} of ${rows.length}`:'0 results';$('previousModels').disabled=modelOffset===0;$('nextModels').disabled=modelOffset+12>=rows.length;
}
async function chooseQuery(payload){
 if(busy)return;setBusy(true);status(payload.files?'Inspecting the selected files locally…':'Loading the model profile and ranking public structures…');
 try{
  const result=await request('query',payload);query=result.query;queryId=result.queryId;ranked=new Map(result.ranked.map(r=>[r.id,r.comparison]));comparison=null;candidateId=null;
  $('queryPanel').hidden=false;$('comparisonPanel').hidden=true;$('selectedTitle').textContent=query.identity.label||query.identity.repository;
  $('queryFacts').textContent=`${fmt(query.summary.tensor_count)} named tensors · ${fmt(query.summary.elements)} serialized elements · ${fmt(query.summary.payload_hash_count)} supplied payload digests`;
  $('queryScope').textContent=`${query.scope.structure}. ${query.summary.excluded_tensor_count?`${fmt(query.summary.excluded_tensor_count)} tensors excluded for missing names or nonconcrete shapes. `:''}${query.identity.local?'Local input; no model bytes, names or search terms are sent to a server. Imported JSON assertions are not authenticated.':`Revision ${query.identity.revision}. Payload scan: ${query.scope.completed_payload_files??0}/${query.scope.planned_payload_files??0} selected files complete.`}`;
  if(query.scope.weight_lineage)$('queryScope').textContent+=' Weight-lineage receipt '+query.scope.weight_lineage.receipt_sha256+': '+query.scope.weight_lineage.status+' against reference '+query.scope.weight_lineage.baseline_sha256+'. Historical derivation not established.';
  publicLinks($('queryLinks'),modelMap.get(queryId));$('filter').value='';$('publisher').value='';$('sort').querySelector('[value=similarity]').disabled=false;$('sort').value='similarity';modelOffset=0;
  history.replaceState(null,'',`${location.pathname}${queryId?`#model=${encodeURIComponent(queryId)}`:''}`);renderRelationships();status('Comparison ready. Choose a public model below to inspect matching blocks.');
 }catch(error){status(error.message,true);}finally{setBusy(false);renderCatalog();}
}
async function chooseCandidate(id){
 if(busy||!query)return;setBusy(true);status('Checking the candidate receipt and aligning all recorded tensors…');
 try{
  comparison=await request('compare',{id});candidateId=id;$('comparisonPanel').hidden=false;
  $('comparisonTitle').textContent=`Compared with ${modelMap.get(id).repository}`;
  metrics($('comparisonStats'),[[pct(comparison.structure.similarity),'Template + shape similarity'],[pct(comparison.structure.query_coverage),'Query tensor coverage'],[pct(comparison.positions.similarity),'Same-position similarity'],[pct(comparison.storage.similarity),'Template + shape + dtype']]);
  $('comparisonScope').textContent=`${fmt(comparison.structure.matched_tensors)} template matches among ${fmt(comparison.structure.query_tensors)} query and ${fmt(comparison.structure.candidate_tensors)} candidate tensors. Candidate coverage ${pct(comparison.structure.candidate_coverage)}. Shape-only similarity ${pct(comparison.shapes.similarity)}. ${comparison.scope.query_excluded+comparison.scope.candidate_excluded} excluded tensors. Numerical weight distances require the separate paired-file comparison below.`;
  renderGraphComparison();
  const p=comparison.payload;$('payloadSummary').textContent=p.compared_tensors?`Payload evidence: ${fmt(p.equal_tensors)} equal / ${fmt(p.compared_tensors)} compared typed tensor digests (${pct(p.equality_percent)}). Coverage: ${pct(p.query_hash_coverage)} of query tensors, ${pct(p.candidate_hash_coverage)} of candidate tensors. After excluding tensors recorded as constant: ${fmt(p.not_known_constant_equal)} equal / ${fmt(p.not_known_constant_compared)} compared. Different hashes provide no numerical distance.`:'Payload evidence: not compared. Both aligned tensors need the same dtype and a recorded payload digest. A header-only input cannot establish weight equality.';
  publicLinks($('candidateLinks'),modelMap.get(id));
  $('moduleFilter').replaceChildren(new Option('All modules',''),...comparison.modules.map(m=>new Option(`${m.name} · ${pct(m.similarity)} · ${m.matched_tensors} matches`,m.name)));
  $('moduleRows').replaceChildren(...comparison.modules.map(m=>{const row=text('tr'),cell=text('td'),button=text('button',m.name);button.type='button';button.onclick=()=>{$('moduleFilter').value=m.name;tensorOffset=0;renderTensorRows();$('moduleFilter').focus();};cell.append(button);row.append(cell,...[`${m.query_tensors} / ${m.candidate_tensors}`,m.matched_tensors,pct(m.similarity),`${m.equal_payload} / ${m.compared_payload}`].map(v=>text('td',v)));return row;}));
  tensorOffset=0;$('tensorFilter').value='';await renderTensorRows();
  if(queryId)history.replaceState(null,'',`${location.pathname}#model=${encodeURIComponent(queryId)}&compare=${encodeURIComponent(id)}`);
  status('All recorded tensors were compared. The table shows 100 rows per page; the download contains every row.');$('comparisonTitle').focus({preventScroll:true});$('comparisonPanel').scrollIntoView({behavior:'smooth',block:'start'});
 }catch(error){status(error.message,true);}finally{setBusy(false);}
}
function renderGraphComparison(){
 const graph=comparison?.graph?.[$('graphView').value];$('graphComparison').hidden=!graph;
 if(!graph)return;
 const c=graph.correspondence,g=graph.similarity;
 $('graphCoverage').textContent=`Graph neighborhood similarity ${pct(g.similarity)} · width-independent ${pct(g.width_independent.similarity)} · operator-family neighborhood overlap ${pct(g.operator_family_graph?.similarity)} (radii 0–2; coarse view omits activations and constant ports, attributes, dtype and dimensions). Unique node correspondence ${c.paired_nodes}: query ${pct(c.query_coverage)}, candidate ${pct(c.candidate_coverage)}. Matching edges ${c.matched_edges} / ${c.query_edges} query / ${c.candidate_edges} candidate. Rarity-weighted raw overlap ${pct(g.rarity_weighted_similarity)} in ${g.corpus?.snapshot||'this pair only'}. Exact serialized main graph: ${c.exact_serialized_main_graph?'yes':'not established'}.`;
 $('graphBoundary').textContent=graph.boundary;
 $('graphRegions').replaceChildren(...graph.regions.map(r=>{const tr=text('tr');tr.append(text('td',`${r.query_start+1}–${r.query_end+1}`),text('td',`${r.candidate_start+1}–${r.candidate_end+1}`),text('td',r.relation.replaceAll('_',' ')));return tr;}));
}
$('graphView').onchange=renderGraphComparison;
let tensorRequest=0;
async function renderTensorRows(){
 if(!comparison)return;const generation=++tensorRequest,module=$('moduleFilter').value;
 try{const result=await request('rows',{module,term:$('tensorFilter').value,offset:tensorOffset});if(generation!==tensorRequest)return;
  const m=comparison.modules.find(m=>m.name===module);$('moduleSummary').textContent=m?`${m.name}: ${m.matched_tensors} same-position/shape matches · query ${m.query_tensors}, candidate ${m.candidate_tensors} · ${pct(m.similarity)} similarity`:'All modules. Missing and additional tensors remain visible.';
  $('tensorRows').replaceChildren(...result.rows.map(row=>{const tr=text('tr');tr.append(text('td',row.query?.name||'— Not in query'),text('td',row.candidate?.name||'— Not in candidate'));const shape=text('td');for(const [label,t] of [['Query',row.query],['Candidate',row.candidate]])if(t)shape.append(text('div',`${label}: [${t.shape.join(', ')}] ${t.dtype}`));const payload=text('td',null);payload.append(text('span',row.payload==='not_compared'?'Not compared':row.payload==='equal'?'Equal bytes':'Different bytes','badge'));tr.append(shape,payload);return tr;}));
  if(!result.rows.length){const row=text('tr'),cell=text('td','No tensors match this filter.');cell.colSpan=4;row.append(cell);$('tensorRows').append(row);}
  $('tensorPage').textContent=result.total?`${result.offset+1}–${Math.min(result.offset+100,result.total)} of ${fmt(result.total)} tensors`:'0 tensors';$('previousTensors').disabled=tensorOffset===0;$('nextTensors').disabled=tensorOffset+100>=result.total;
 }catch(error){status(error.message,true);}
}
function renderRelationships(){
 $('relationshipPanel').hidden=!query;if(!query)return;const model=modelMap.get(queryId),parents=model?.hub.base_models||[],children=model?models.filter(m=>m.hub.base_models.includes(model.repository)):[];
 const neighbors=[...ranked].filter(([,r])=>similarityOf(r)>0).slice(0,5),ns='http://www.w3.org/2000/svg';
 const svg=document.createElementNS(ns,'svg'),height=Math.max(260,neighbors.length*78+35,parents.length*78+35);svg.setAttribute('viewBox',`0 0 940 ${height}`);svg.setAttribute('role','img');
 const node=(tag,attrs={},value=null)=>{const n=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(value!=null)n.textContent=value;return n;};
 svg.append(node('title',{},'Declared base models and the five closest structural neighbors'),node('desc',{},'Solid arrows indicate publisher declarations, dashed lines indicate structural similarity without a direction of inheritance.'));
 const defs=node('defs'),marker=node('marker',{id:'declared-arrow',markerWidth:8,markerHeight:8,refX:7,refY:3,orient:'auto',markerUnits:'strokeWidth'});marker.append(node('path',{d:'M0,0 L0,6 L7,3 z',fill:'currentColor'}));defs.append(marker);svg.append(defs);
 const centerY=height/2-29;
 function box(x,y,label,kind=''){const group=node('g');group.append(node('rect',{x,y,width:250,height:56,rx:7,class:`relation-node ${kind}`}));const slash=label.indexOf('/'),owner=slash>=0?label.slice(0,slash):'',name=slash>=0?label.slice(slash+1):label;group.append(node('text',{x:x+12,y:y+20,class:'relation-label'},owner||'Local query'),node('text',{x:x+12,y:y+40,class:'relation-text'},name.length>32?name.slice(0,30)+'…':name));group.append(node('title',{},label));svg.append(group);}
 parents.forEach((parent,i)=>{const y=30+i*78;svg.append(node('path',{d:`M250,${y+28} C300,${y+28} 320,${centerY+28} 345,${centerY+28}`,class:'relation-edge','marker-end':'url(#declared-arrow)'}));box(0,y,parent);});
 neighbors.forEach(([id,r],i)=>{const y=30+i*78;svg.append(node('path',{d:`M595,${centerY+28} C630,${centerY+28} 655,${y+28} 690,${y+28}`,class:'relation-edge similar'}));box(690,y,modelMap.get(id).repository);svg.append(node('text',{x:635,y:y+20,class:'relation-label'},pct(similarityOf(r))));});
 box(345,centerY,model?.repository||query.identity.label,'center');svg.append(node('text',{x:12,y:15,class:'relation-label'},'DECLARED PARENTS →'),node('text',{x:700,y:15,class:'relation-label'},'STRUCTURAL NEIGHBORS · NO ANCESTRY CLAIM'));
 $('relationshipGraph').replaceChildren(svg);const detail=$('relationshipDetails');detail.replaceChildren();
 detail.append(text('p',model?`Structure spread ${model.impact.score?.toFixed(2)??'unranked'} / 100 · ${model.impact.structurally_related_publishers} of ${model.impact.compared_publishers} other publishers at ≥80% · ${model.impact.related.length} structurally related models in this catalog. ${model.hub.downloads==null?'Unknown':fmt(model.hub.downloads)} observed Hub downloads; ${model.hub.likes==null?'unknown':fmt(model.hub.likes)} likes.`:'Local input has no authenticated model-card lineage. The displayed neighbors describe structural similarity only.','note'));
 const list=text('ul',null,'relationship-list');
 if(parents.length)for(const parent of parents){const li=text('li');li.append(link(parent,`https://huggingface.co/${parent}`),document.createTextNode(` → ${model.repository} · declared ${model.hub.base_model_relation} · observed ${model.hub.observed_at.slice(0,10)}`));list.append(li);}else list.append(text('li','No base-model declaration recorded for this query. Absence of a declaration does not establish an original model.'));
 for(const child of children){const li=text('li');li.append(document.createTextNode(`${model.repository} → `),link(child.repository,`#model=${encodeURIComponent(child.id)}`),document.createTextNode(` · publisher-declared ${child.hub.base_model_relation}`));list.append(li);}
 for(const[id,r]of neighbors){const li=text('li'),button=text('button',`Compare ${modelMap.get(id).repository}`);button.type='button';button.dataset.modelAction='compare';button.disabled=busy;button.onclick=()=>chooseCandidate(id);li.append(button,document.createTextNode(` · ${pct(similarityOf(r))} ${r.graph_similarity?'operator-family graph similarity':'template similarity'}`));list.append(li);}
 if(model?.reach)detail.append(text('p',`Declared child repositories: ${model.reach.declared_child_repositories}. Recorded numerically consistent artifacts: ${model.reach.numerically_consistent_artifacts}. Observed deployment formats: ${model.reach.observed_deployment_formats.join(', ')||'not recorded'}. These are separate catalog observations; no inferred transitive ancestry.`,'note'));
 detail.append(list);if(model)detail.append(link('Read the pinned declaration source ↗',model.license_url));
}
async function download(kind){if(busy)return;setBusy(true);try{const blob=await request('export',{kind}),url=URL.createObjectURL(blob),anchor=link('Download',url);anchor.download=kind==='query'?'deepbom-search-profile.json':'deepbom-search-comparison.json';anchor.click();setTimeout(()=>URL.revokeObjectURL(url),60000);}catch(error){status(error.message,true);}finally{setBusy(false);}}
async function init(){
 setBusy(true);$('retry').hidden=true;status('Loading and checking the public catalog…');createWorker();
 try{const result=await request('init');catalog=result.catalog;query=null;queryId=null;comparison=null;candidateId=null;ranked.clear();$('queryPanel').hidden=true;$('comparisonPanel').hidden=true;$('relationshipPanel').hidden=true;$('sort').value='spread';$('sort').querySelector('[value=similarity]').disabled=true;models=result.models;modelMap=new Map(models.map(m=>[m.id,m]));
  metrics($('catalogStats'),[[fmt(models.length),'Indexed public models'],[fmt(catalog.scope.indexed_publishers),'Publisher namespaces'],[fmt(models.reduce((n,m)=>n+m.summary.tensor_count,0)),'Recorded tensors'],[catalog.snapshot,'Pinned catalog snapshot']]);
  $('publisher').replaceChildren(new Option('All publishers',''),...[...new Set(models.map(m=>m.repository.split('/')[0]))].sort().map(p=>new Option(p,p)));
  for(const id of ['filter','publisher','sort'])$(id).disabled=false;status('Catalog ready. Select a public model or choose your own local file.');
  setBusy(false);renderCatalog();await applyHash();
 }catch(error){status(error.message,true);$('retry').hidden=false;setBusy(false);$('localFiles').disabled=true;}
}
async function applyHash(){const params=new URLSearchParams(location.hash.slice(1)),id=params.get('model'),candidate=params.get('compare');if(id&&modelMap.has(id)){await chooseQuery({id});if(candidate&&modelMap.has(candidate))await chooseCandidate(candidate);}}
$('retry').onclick=init;
$('localFiles').onchange=event=>{const files=Array.from(event.target.files||[]);if(files.length)chooseQuery({files});event.target.value='';};
for(const id of ['filter','publisher','sort'])$(id).addEventListener(id==='filter'?'input':'change',()=>{modelOffset=0;renderCatalog();});
$('previousModels').onclick=()=>{modelOffset=Math.max(0,modelOffset-12);renderCatalog();};$('nextModels').onclick=()=>{modelOffset+=12;renderCatalog();};
$('moduleFilter').onchange=()=>{tensorOffset=0;renderTensorRows();};$('tensorFilter').oninput=()=>{tensorOffset=0;renderTensorRows();};
$('previousTensors').onclick=()=>{tensorOffset=Math.max(0,tensorOffset-100);renderTensorRows();};$('nextTensors').onclick=()=>{tensorOffset+=100;renderTensorRows();};
$('exportQuery').onclick=()=>download('query');$('exportComparison').onclick=()=>download('comparison');
$('clearQuery').onclick=async()=>{if(busy)return;await request('reset');query=null;queryId=null;comparison=null;candidateId=null;ranked.clear();$('queryPanel').hidden=true;$('comparisonPanel').hidden=true;$('relationshipPanel').hidden=true;$('sort').value='spread';$('sort').querySelector('[value=similarity]').disabled=true;history.replaceState(null,'',location.pathname);renderCatalog();for(const id of ['selectedTitle','queryFacts','queryScope','queryLinks','comparisonTitle','comparisonStats','comparisonScope','payloadSummary','candidateLinks','tensorRows','moduleRows','relationshipGraph','relationshipDetails'])$(id).replaceChildren();status('Query cleared. Select another model to compare.');};
window.addEventListener('hashchange',()=>{if(!busy)applyHash().catch(error=>status(error.message,true));});
init();

window.addEventListener('deepbom-lineage-search',event=>{if(!busy&&catalog)chooseQuery({files:[event.detail.file],lineageReceipt:event.detail.receipt});});
