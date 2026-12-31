import {scrollBehavior} from '/web/lib/motion.js';
import {mountPublicPairDownload} from '/web/lib/public-pair-download.js';
import {renderOrderedDiff} from '/web/lib/model-ordered-diff-view.js';
import {createSearchWorkerClient} from '/web/lib/search-worker-client.js';
import {loadModelInspections,inspectionLabel,mountModelInspection} from '/web/lib/model-inspection-view.js';
import {modelPagePath} from '/web/lib/model-presentation.js';
import {tasksForEntry} from '/web/lib/model-task.js';
import {renderSearchFeatures} from '/web/lib/search-feature-view.js';
import {parseModelQuery,matchModelEntry} from '/web/lib/model-query.js';
import {mountModelAtlas,atlasLocation,writeAtlasLocation} from '/web/lib/model-atlas-view.js';
import {mountRelationshipMap} from '/web/lib/model-relationships.js';
import {searchScore, pairReceipts, comparisonListState} from '/web/lib/search-presentation.js';
const $=id=>document.getElementById(id),fmt=value=>Number(value).toLocaleString('en-US'),pct=value=>value==null?'Not assessed':`${value.toFixed(2)}%`;
const text=(tag,value,className)=>{const node=document.createElement(tag);if(value!=null)node.textContent=String(value);if(className)node.className=className;return node;};
const link=(label,url)=>{const node=text('a',label);node.href=url;return node;};
const embeddedWorkspace=window.parent!==window&&new URLSearchParams(location.search).get('embed')==='workspace';
let pendingHash=null,drainingHash=false,disposePublicDownload=()=>{};
let atlasView,relationshipView,answerFacts=new Map(),scoreExamples=[],libraryModels=[],inspectionStore=null;
let client,models=[],modelMap=new Map(),catalog,query=null,queryId=null,ranked=new Map(),comparison=null,candidateId=null,modelOffset=0,tensorOffset=0,busy=false;
function status(message,error=false){$('status').textContent=message;$('status').dataset.error=String(error);if($('comparisonTransfer')?.dataset.state==='inspecting')$('transferDetail').textContent=message;}
function createWorker(){client?.close();client=createSearchWorkerClient({onStatus:status,onFailure:()=>{$('retry').hidden=false;}});}
const request=(operation,payload)=>client.request(operation,payload);
function libraryUrl(hash=location.hash,{push=false}={}){
 const url=new URL(location.href);url.hash=hash;
 for(const [key,id,fallback]of [['q','filter',''],['publisher','publisher',''],['inspection','inspectionFilter',''],['sort','sort',query?'similarity':'name']]){
  const value=$(id).value;if(value&&value!==fallback)url.searchParams.set(key,value);else url.searchParams.delete(key);
 }
 if(url.href!==location.href)history[push&&!drainingHash&&!embeddedWorkspace?'pushState':'replaceState'](null,'',url);
}
function restoreFilters(){
 const params=new URLSearchParams(location.search);
 for(const [key,id,fallback]of [['q','filter',''],['publisher','publisher',''],['inspection','inspectionFilter',''],['sort','sort',query?'similarity':'name']]){
  const control=$(id),value=params.get(key)||fallback;
  control.value=control.options&&![...control.options].some(o=>o.value===value&&!o.disabled)?fallback:value;
 }
 atlasView?.filter($('filter').value);
}
function setBusy(value){busy=value;for(const id of ['localFiles','clearQuery','exportQuery','exportComparison','filter','publisher','sort','scoreBasis','inspectionFilter'])$(id).disabled=value;document.querySelectorAll('[data-model-action]').forEach(button=>button.disabled=value);$('queryPanel').setAttribute('aria-busy',String(value));if(!value&&pendingHash!==null)queueMicrotask(drainHash);}
function metrics(target,values){target.replaceChildren(...values.map(([value,label])=>{const node=text('div',null,'stat');node.append(text('strong',value),text('span',label));return node;}));}
function rankFor(model){const score=model.impact.score;return score==null?null:1+models.filter(m=>m.impact.score!=null&&m.impact.score>score+1e-10).length;}
const currentScore=r=>searchScore(r,$('scoreBasis').value);
const similarityOf=r=>currentScore(r).value??-1;
function publicLinks(target,model){target.replaceChildren();if(!model)return;
 const root=`https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/${model.evidence.bom_directory}`;
 target.append(link('Pinned publisher source ↗',model.source_url),link(`License declaration: ${model.license&&model.license!=='NOASSERTION'?model.license:'not recorded'} ↗`,model.license_url),link('Search evidence profile ↓',new URL(`data/${model.profile.file}`,location.href).href));
 for(const pair of model.pair_evidence||[])target.append(link(`Paired-weight receipt: ${pair.method} · ${pair.status} ↗`,`https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/${pair.path}`));
 if(model.evidence.bom_directory)target.append(link('CycloneDX 1.7 BOM ↗',`${root}/cyclonedx-1.7.extended.json`),link('SPDX 3.0.1 BOM ↗',`${root}/spdx-3.0.1.extended.json`));
}
function renderCatalog(){
 const term=$('filter').value.trim().toLowerCase(),publisher=$('publisher').value,order=$('sort').value;
 const intent=parseModelQuery(term),inspection=$('inspectionFilter').value,revision=new URLSearchParams(location.search).get('revision');
 const assessments=libraryModels.filter(m=>m.id!==queryId&&(!publisher||m.repository.split('/')[0]===publisher)&&(!revision||m.revision===revision)&&(!inspection||(inspection==='profile'?modelMap.has(m.id):inspection==='bom'?Boolean(answerFacts.get(m.id)?.bom||inspectionStore?.get(m)?.bom_directory):inspection==='attention'?inspectionStore?.attention(m):inspectionStore?.get(m)?.listed_status===inspection))).map(m=>({model:m,state:matchModelEntry(answerFacts.get(m.id)||{title:m.repository,description:m.task,format:m.format,license:m.license,kind:'model',artifact_sha256:m.artifact_sha256},intent)}));
 let rows=assessments.filter(r=>r.state==='match').map(r=>r.model);
 const unknown=assessments.filter(r=>r.state==='unknown').length;
 $('searchFilterConditions').textContent=[intent.filters.length?'Conditions: '+intent.filters.map(f=>f.label).join(' · '):null,intent.filters.some(f=>f.key==='tasks'&&f.basis!=='declared')?'Task estimates are labeled separately; use declared-task: to search declarations only.':null,unknown?`${unknown} records lack evidence for these conditions.`:null].filter(Boolean).join(' ');
 $('searchFilterConditions').hidden=!$('searchFilterConditions').textContent;

 rows.sort((a,b)=>order==='similarity'?Number(currentScore(ranked.get(b.id)).comparable==='graph')-Number(currentScore(ranked.get(a.id)).comparable==='graph')||similarityOf(ranked.get(b.id))-similarityOf(ranked.get(a.id))||a.repository.localeCompare(b.repository):order==='downloads'?(b.hub.downloads??-1)-(a.hub.downloads??-1)||a.repository.localeCompare(b.repository):order==='name'?a.repository.localeCompare(b.repository):(b.impact.score??-1)-(a.impact.score??-1)||a.repository.localeCompare(b.repository));
 const listState=order==='similarity'?comparisonListState(rows.map(m=>ranked.get(m.id)),$('scoreBasis').value):null;
 const noRanking=listState&&['no_overlap','not_assessed'].includes(listState.state);
 if(modelOffset>=rows.length)modelOffset=0;$('resultCount').textContent=`${fmt(rows.length)} model records in this filter${queryId?' · query model omitted':''} · ${rows.filter(m=>modelMap.has(m.id)).length} with comparison profiles`;
 $('scoreHeading').textContent=order==='similarity'?'Structure similarity':order==='downloads'?'Hub downloads':order==='spread'?'Structure spread':'Evidence scope';
 $('modelRows').replaceChildren(...(noRanking?[]:rows.slice(modelOffset,modelOffset+12)).map(model=>{
  const tr=text('tr'),name=text('td'),score=text('td'),inventory=text('td'),action=text('td');
  const button=text('button',model.repository,'model-name');button.type='button';button.dataset.modelAction='evidence';button.disabled=busy;button.onclick=()=>openEvidence(model.id);
  name.append(button,text('small',model.evidence?.source_descriptor?.path||''),text('small',`${model.revision.slice(0,12)} · ${model.license&&model.license!=="NOASSERTION"?model.license:"License not recorded"}`));
  if(model.summary.declared_architecture.length)name.append(text('small',model.summary.declared_architecture.join(' / ')));
  for(const task of tasksForEntry(answerFacts.get(model.id)||{}).filter((t,i,a)=>a.findIndex(x=>x.task===t.task)===i))name.append(text('small',`${task.basis==='inferred'?'Inferred task':'Declared task'}: ${task.task}${task.normalization?' (normalized from '+task.declared_task+')':''}`));
  if(order==='similarity'){
   const scored=currentScore(ranked.get(model.id)),match=scored.metric;
   score.append(text('span',pct(scored.value),'score'),text('small',scored.reason),text('small',`${scored.label}${scored.weighted?' · rarity weighted':''} · query ${pct(match?.query_coverage)} · candidate ${pct(match?.candidate_coverage)}`));
   if(scored.value!=null){const bar=text('div',null,'score-meter'),fill=text('span');fill.style.width=`${scored.value}%`;bar.append(fill);score.append(bar);}
  }else if(order==='downloads')score.append(text('span',model.hub.downloads==null?'Unknown':fmt(model.hub.downloads),'score'),text('small',model.hub.observed_at?`Observed ${model.hub.observed_at.slice(0,10)} · not unique users`:'Download count not recorded'));
  else if(order==='name')score.append(text('span',model.format?.toUpperCase()||model.summary.dtypes.slice(0,2).join(' / '),'score'),text('small',`${model.pair_evidence?.length||0} paired-weight receipts`));
  else score.append(text('span',model.impact.score==null?'Unranked':model.impact.score.toFixed(2),'score'),text('small',model.impact.score==null?'No comparison profile or spread score':`Rank ${rankFor(model)} · ${model.impact.structurally_related_publishers}/${model.impact.compared_publishers} other publishers`));
  inventory.append(text('span',model.summary.tensor_count==null?'Tensor inventory not recorded':`${fmt(model.summary.tensor_count)} tensors`),text('small',inspectionLabel(inspectionStore?.get(model),modelMap.has(model.id))),text('small',`${model.summary.dtypes.slice(0,4).join(', ')}${model.summary.dtypes.length>4?'…':''}`));
  const inspect=text('button','Inspection & BOM');inspect.type='button';inspect.dataset.modelAction='evidence';inspect.disabled=busy;inspect.onclick=()=>openEvidence(model.id);action.append(inspect);
  const select=text('button',query?'Compare':'Use as query',query?'primary':'');select.type='button';select.disabled=busy;select.dataset.modelAction=query?'compare':'query';select.setAttribute('aria-label',`${query?'Compare with':'Use as query'} ${model.repository}`);select.onclick=()=>query?chooseCandidate(model.id):chooseQuery({id:model.id});if(modelMap.has(model.id))action.append(select);else action.append(text('small','Structure comparison not available'));tr.append(name,score,inventory,action);return tr;
 }));
 if(noRanking){
  const tr=text('tr'),td=text('td');td.colSpan=4;
  const strict=$('scoreBasis').value==='raw';
  td.append(text('strong',listState.state==='not_assessed'?'This metric cannot be assessed for the filtered models.':strict?'No shared strict serialized neighborhoods in the filtered catalog.':'No shared features under this metric in the filtered catalog.'));
  td.append(text('p',`${fmt(listState.assessed)} comparisons assessed; ${fmt(listState.not_assessed)} not assessed. Try a broader comparison metric or browse by name.`));
  const browse=$('scoreBasis').value==='family'||!query?.summary.graph?.node_count;
  const change=text('button',browse?'Browse models by name':'Use Format-normalized graph');change.type='button';change.onclick=()=>{if(browse)$('sort').value='name';else $('scoreBasis').value='family';$('scoreBasis').dispatchEvent(new Event('change'));};td.append(change);tr.append(td);$('modelRows').append(tr);
 }
 if(!rows.length){const tr=text('tr'),td=text('td','No models match these filters. Try a broader name or another publisher.');td.colSpan=4;tr.append(td);$('modelRows').append(tr);}
 $('modelPage').textContent=noRanking?'No ranked matches':rows.length?`${modelOffset+1}–${Math.min(modelOffset+12,rows.length)} of ${rows.length}`:'0 results';$('previousModels').disabled=!!noRanking||modelOffset===0;$('nextModels').disabled=!!noRanking||modelOffset+12>=rows.length;
}
function openEvidence(id,{navigate=true,reveal=true}={}){
 const entry=answerFacts.get(id);if(!entry||entry.kind!=='model')return;
 const panel=$('inspectionPanel');panel.hidden=false;$('inspectionTitle').textContent=entry.title;
 $('inspectionIdentity').textContent=`${entry.format.toUpperCase()} · revision ${entry.revision.slice(0,12)}`;
 const controls=$('inspectionActions');controls.replaceChildren(link('Full model evidence page',entry.href));
 if(modelMap.has(id)){const compare=text('button','Compare this model');compare.type='button';compare.className='primary';compare.onclick=()=>chooseQuery({id});controls.prepend(compare);}
 const params=new URLSearchParams(location.search);
 mountModelInspection($('inspectionDetails'),entry,inspectionStore,{standard:params.get('standard'),variant:params.get('variant'),onChange:choice=>{
  const url=new URL(location.href);for(const [key,value]of Object.entries(choice))url.searchParams.set(key,value);history.replaceState(null,'',url);
 }});
 if(navigate)libraryUrl('evidence='+encodeURIComponent(id),{push:true});
 if(reveal){$('inspectionTitle').focus({preventScroll:true});panel.scrollIntoView({block:'start',behavior: scrollBehavior()});}
}
async function chooseQuery(payload,{reveal=true,navigationHash=null}={}){
 if(busy)return;disposePublicDownload();setBusy(true);status(payload.files?'Inspecting the selected files locally…':'Loading the model profile and ranking public structures…');
 const previousHadGraph=Boolean(query?.summary.graph?.node_count);
 query=null;queryId=null;comparison=null;candidateId=null;ranked.clear();featureRequest++;tensorRequest++;
 for(const id of ['queryPanel','comparisonPanel','relationshipPanel','inspectionPanel'])$(id).hidden=true;delete $('queryPanel').dataset.queryId;
 $('searchFeatureEvidence').replaceChildren();delete $('searchFeatureEvidence').dataset.basis;delete $('searchFeatureEvidence').dataset.similarity;
 $('sort').value='name';$('sort').querySelector('[value=similarity]').disabled=true;
 try{
  const result=await request('query',payload);query=result.query;queryId=result.queryId;ranked=new Map(result.ranked.map(r=>[r.id,r.comparison]));comparison=null;candidateId=null;
  $('queryPanel').hidden=false;$('comparisonPanel').hidden=true;$('selectedTitle').textContent=query.identity.label||query.identity.repository;
  $('queryFacts').textContent=`${fmt(query.summary.tensor_count)} named tensors · ${fmt(query.summary.elements)} serialized elements · ${query.summary.dtypes.join(' / ')}${query.summary.graph?' · '+fmt(query.summary.graph.node_count)+' operators':''}`;
  $('queryScope').textContent=`${query.scope.structure}. ${query.summary.excluded_tensor_count?`${fmt(query.summary.excluded_tensor_count)} tensors excluded for missing names or nonconcrete shapes. `:''}${query.identity.local?'Local input; no model bytes, names or search terms are sent to a server. Imported JSON assertions are not authenticated.':`Revision ${query.identity.revision}. ${query.identity.artifact_sha256?'File identity is bound by SHA-256. ':''}${query.summary.payload_hash_count?'Per-tensor digests are available for '+fmt(query.summary.payload_hash_count)+' tensors.':'Graph/header inspection; weight values are checked separately below.'}`}`;
  if(query.scope.weight_lineage)$('queryScope').textContent+=' Weight-lineage receipt '+query.scope.weight_lineage.receipt_sha256+': '+query.scope.weight_lineage.status+' against reference '+query.scope.weight_lineage.baseline_sha256+'. Historical derivation not established.';
  const facts=answerFacts.get(queryId)?.facts;if(facts?.inputs?.length)$('queryFacts').textContent+=' · Input '+facts.inputs.map(t=>'['+t.shape.map(d=>d??'?').join(' × ')+']').join(', ');
  publicLinks($('queryLinks'),modelMap.get(queryId));if(answerFacts.has(queryId))openEvidence(queryId,{navigate:false,reveal:false});else $('inspectionPanel').hidden=true;if(modelMap.has(queryId)){const page=text('a','Model evidence page');page.href=modelPagePath(modelMap.get(queryId).repository);$('queryLinks').append(page);}$('filter').value='';$('publisher').value='';$('sort').querySelector('[value=similarity]').disabled=false;$('sort').value='similarity';modelOffset=0;
  $('queryPanel').dataset.queryId=queryId||'';
  if(!query.summary.graph?.node_count){$('scoreBasis').value='tensor';$('scoreBasis').onchange();}
  else if(!previousHadGraph&&$('scoreBasis').value==='tensor'){$('scoreBasis').value='family';$('scoreBasis').onchange();}
  if(navigationHash!==null)restoreFilters();else {const url=new URL(location.href);url.searchParams.delete('revision');history.replaceState(null,'',url);}
  if(pendingHash===null)libraryUrl(navigationHash??(queryId?`model=${encodeURIComponent(queryId)}`:''),{push:true});renderRelationships();status(query.summary.graph?.node_count?'Comparison ready. Choose a public model to inspect shared graph features.':'Comparison ready. Choose a public model to compare tensor names and shapes.');if(reveal&&pendingHash===null){$('selectedTitle').focus({preventScroll:true});$('queryPanel').scrollIntoView({block:'start',behavior: scrollBehavior()});}return true;
 }catch(error){status(error.message,true);return false;}finally{setBusy(false);renderCatalog();}
}
async function chooseCandidate(id,{push=true}={}){
 if(busy||!query)return false;disposePublicDownload();setBusy(true);status('Checking the candidate receipt and aligning all recorded tensors…');
 try{
  comparison=await request('compare',{id});candidateId=id;$('comparisonPanel').hidden=false;
  $('comparisonTitle').textContent=`Compared with ${modelMap.get(id).repository}`;
  renderComparisonScore();
  renderPairEvidence();
  renderOrderedDiff($("orderedDiff"),comparison.ordered_diff,comparison);
  $('tensorDetails').open=false;
  const matched=comparison.positions.matched_tensors;
  $('tensorDetailsSummary').textContent=`Tensor names and shapes: ${fmt(matched)} paired; ${fmt(comparison.positions.query_tensors-matched)} query and ${fmt(comparison.positions.candidate_tensors-matched)} candidate tensors unpaired`;
  metrics($('tensorStats'),[[pct(comparison.structure.similarity),'Name template + shape'],[pct(comparison.positions.similarity),'Same name position + shape'],[pct(comparison.storage.similarity),'Name template + shape + dtype']]);
  $('comparisonScope').textContent=`${fmt(comparison.structure.matched_tensors)} template matches among ${fmt(comparison.structure.query_tensors)} query and ${fmt(comparison.structure.candidate_tensors)} candidate tensors. Candidate coverage ${pct(comparison.structure.candidate_coverage)}. Shape-only similarity ${pct(comparison.shapes.similarity)}. ${comparison.scope.query_excluded+comparison.scope.candidate_excluded} excluded tensors. Numerical weight distances require the separate paired-file comparison below.`;
  renderGraphComparison();
  const p=comparison.payload;$('payloadSummary').textContent=p.compared_tensors?`Payload evidence: ${fmt(p.equal_tensors)} equal / ${fmt(p.compared_tensors)} compared typed tensor digests (${pct(p.equality_percent)}). Coverage: ${pct(p.query_hash_coverage)} of query tensors, ${pct(p.candidate_hash_coverage)} of candidate tensors. After excluding tensors recorded as constant: ${fmt(p.not_known_constant_equal)} equal / ${fmt(p.not_known_constant_compared)} compared. Different hashes provide no numerical distance.`:'Payload evidence: not compared. Both aligned tensors need the same dtype and a recorded payload digest. A header-only input cannot establish weight equality.';
  publicLinks($('candidateLinks'),modelMap.get(id));
  $('moduleFilter').replaceChildren(new Option('All modules',''),...comparison.modules.map(m=>new Option(`${m.name} · ${pct(m.similarity)} · ${m.matched_tensors} matches`,m.name)));
  $('moduleRows').replaceChildren(...comparison.modules.map(m=>{const row=text('tr'),cell=text('td'),button=text('button',m.name);button.type='button';button.onclick=()=>{$('tensorDetails').open=true;$('moduleFilter').value=m.name;tensorOffset=0;renderTensorRows();$('moduleFilter').focus();};cell.append(button);row.append(cell,...[`${m.query_tensors} / ${m.candidate_tensors}`,m.matched_tensors,pct(m.similarity),`${m.equal_payload} / ${m.compared_payload}`].map(v=>text('td',v)));return row;}));
  tensorOffset=0;$('tensorFilter').value='';await renderTensorRows();
  if(queryId)libraryUrl(`model=${encodeURIComponent(queryId)}&compare=${encodeURIComponent(id)}&metric=${$('scoreBasis').value}`,{push});
  status('Comparison ready. Review structure changes below, or compare the public files numerically.');$('comparisonTitle').focus({preventScroll:true});$('comparisonPanel').scrollIntoView({behavior: scrollBehavior(),block:'start'});return true;
 }catch(error){status(error.message,true);return false;}finally{setBusy(false);}
}
function renderGraphComparison(){
 const graph=comparison?.graph?.[$('graphView').value];$('graphComparison').hidden=!graph;
 if(!graph)return;
 const c=graph.correspondence;
 $('graphCoverage').textContent=`Strict node correspondence: ${c.paired_nodes} uniquely paired operators; query ${pct(c.query_coverage)}, candidate ${pct(c.candidate_coverage)}. Matching edges ${c.matched_edges} / ${c.query_edges} query / ${c.candidate_edges} candidate. Exact serialized main graph: ${c.exact_serialized_main_graph?'yes':'not established'}. The retrieval score is shown above.`;
 $('graphBoundary').textContent=graph.boundary;
 $('graphRegions').replaceChildren(...graph.regions.map(r=>{const tr=text('tr');tr.append(text('td',`${r.query_start+1}–${r.query_end+1}`),text('td',`${r.candidate_start+1}–${r.candidate_end+1}`),text('td',r.relation.replaceAll('_',' ')));return tr;}));
}
$('graphView').onchange=renderGraphComparison;
$('includeUnpairedTensors').onchange=()=>{tensorOffset=0;renderTensorRows();};
$('scoreBasis').onchange=()=>{
 $('scoreHelp').textContent={family:'Format-normalized graph compares broad operator families across formats, omitting spatial settings and activations.',skeleton:'Width-independent compute skeleton compares topology and spatial settings across ONNX and TFLite. Channel widths and storage types are omitted; real padding differences remain.',raw:'Strict serialized neighborhoods compares identical operator descriptors within two hops. Conversion and changed attributes can leave no shared neighborhoods.',tensor:'Tensor names and shapes compares normalized tensor names and exact shapes. Renamed tensors can remain unpaired.'}[$('scoreBasis').value]+' The selected metric controls the list and comparison heading; it does not compare weights.';
 modelOffset=0;renderCatalog();renderComparisonScore();renderRelationships();if(queryId&&!busy)libraryUrl('model='+encodeURIComponent(queryId)+(candidateId?'&compare='+encodeURIComponent(candidateId):'')+'&metric='+$('scoreBasis').value);};
let featureRequest=0;
async function showFeatures(){
 const generation=++featureRequest,id=candidateId,basis=$('scoreBasis').value;
 if(!comparison||!id)return;
 delete $('searchFeatureEvidence').dataset.basis;delete $('searchFeatureEvidence').dataset.similarity;
 $('searchFeatureEvidence').textContent='Locating the features used by this score…';
 try{const data=await request('features',{id,basis});if(generation===featureRequest&&id===candidateId)renderSearchFeatures($('searchFeatureEvidence'),data);}catch(e){if(generation===featureRequest)$('searchFeatureEvidence').textContent='Could not load score details. '+e.message;}
}
function renderComparisonScore(){
 if(!comparison)return;
 const score=currentScore(comparison),m=score.metric;
 metrics($('comparisonStats'),[[pct(score.value),score.label+(score.weighted?' · rarity weighted':'')],[pct(m?.query_coverage),'Query coverage in this metric'],[pct(m?.candidate_coverage),'Candidate coverage in this metric']]);
 void showFeatures();
 const context=$('scoreExamples');context.replaceChildren(text('summary','Compare with named catalog examples'));
 context.append(text('p','These use the same metric and snapshot. They are examples, not thresholds for ancestry, architecture identity or license inheritance.','note'));
 for(const example of scoreExamples){const value=currentScore(example.comparison).value;if(value!=null)context.append(text('p',`${pct(value)} · ${example.query.split('/').at(-1)} ↔ ${example.candidate}`));}
 context.hidden=$('scoreBasis').value==='tensor';
 $('comparisonMetricNote').textContent=`${score.reason} Same metric as the catalog. Structural similarity retrieves candidates; it does not establish equal weights or historical derivation.`;
}
function renderPairEvidence(){
 const root=$('pairEvidence');root.replaceChildren(text('h3','Recorded weight comparisons'));
 const pairs=pairReceipts(models,query.identity,comparison.candidate.identity);
 disposePublicDownload();disposePublicDownload=mountPublicPairDownload(root,[modelMap.get(queryId),modelMap.get(candidateId)],async(a,b)=>{const lineage=await import('./lineage.js');lineage.compareTransferredFiles(a,b,{run:false});$('lineage').scrollIntoView({behavior: scrollBehavior(),block:'start'});},text=>{$('lineageStatus').textContent=text;});
 if(!pairs.length){root.append(text('p','No paired-weight receipt binds these two exact file hashes. Compare the reference and candidate files below to create one.'));root.append(link('Compare model weights', '#lineage'));return;}
 root.append(text('p','Archived full-value comparisons for these exact file hashes. Each result applies to its stated arithmetic hypothesis; incomplete coverage stays incomplete.'));
 const button=text('button',`Inspect ${pairs.length} arithmetic hypotheses in the relationship map`);button.type='button';button.onclick=()=>{
  relationshipView?.selectPair(query.identity.artifact_sha256,comparison.candidate.identity.artifact_sha256);
  $('relationshipPanel').scrollIntoView({behavior: scrollBehavior(),block:'start'});
 };root.append(button);

}

let tensorRequest=0;
async function renderTensorRows(){
 if(!comparison)return;const generation=++tensorRequest,module=$('moduleFilter').value;
 try{const result=await request('rows',{module,term:$('tensorFilter').value,offset:tensorOffset,includeUnpaired:$('includeUnpairedTensors').checked});if(generation!==tensorRequest)return;
  const m=comparison.modules.find(m=>m.name===module);$('moduleSummary').textContent=m?`${m.name}: ${m.matched_tensors} same-position/shape matches · query ${m.query_tensors}, candidate ${m.candidate_tensors} · ${pct(m.similarity)} similarity`:'All modules. Unpaired name/shape rows are hidden unless requested; all rows remain in the download.';
  $('tensorRows').replaceChildren(...result.rows.map(row=>{const tr=text('tr');tr.append(text('td',row.query?.name||'— No name/shape match in query'),text('td',row.candidate?.name||'— No name/shape match in candidate'));const shape=text('td');for(const [label,t] of [['Query',row.query],['Candidate',row.candidate]])if(t)shape.append(text('div',`${label}: [${t.shape.join(', ')}] ${t.dtype}`));const payload=text('td',null);payload.append(text('span',row.payload==='not_compared'?'Not compared':row.payload==='equal'?'Equal bytes':'Different bytes','badge'));tr.append(shape,payload);return tr;}));
  if(!result.rows.length){const row=text('tr'),cell=text('td','No tensors match this filter.');cell.colSpan=4;row.append(cell);$('tensorRows').append(row);}
  $('tensorPage').textContent=result.total?`${result.offset+1}–${Math.min(result.offset+100,result.total)} of ${fmt(result.total)} tensors`:'0 tensors';$('previousTensors').disabled=tensorOffset===0;$('nextTensors').disabled=tensorOffset+100>=result.total;
 }catch(error){status(error.message,true);}
}
function renderRelationships(){
 if(!catalog)return;
 $('relationshipPanel').hidden=false;relationshipView?.destroy();
 relationshipView=mountRelationshipMap($('relationshipGraph'),{models,query,queryId,ranked,scoreOf:currentScore,scope:$('relationshipScope').value,onSelectModel:id=>{if(!busy)chooseQuery({id});}});
 $('relationshipScope').disabled=Boolean(query);
 $('relationshipDetails').textContent=query?'Showing this query’s recorded comparisons, publisher declarations and up to five candidates with shared structural features.':'Select an edge to inspect its evidence. Select a model to add structural neighbors.';
}
$('relationshipScope').onchange=renderRelationships;
async function download(kind){if(busy)return;setBusy(true);try{const blob=await request('export',{kind}),url=URL.createObjectURL(blob),anchor=link('Download',url);anchor.download=kind==='query'?'deepbom-search-profile.json':'deepbom-search-comparison.json';anchor.click();setTimeout(()=>URL.revokeObjectURL(url),60000);}catch(error){status(error.message,true);}finally{setBusy(false);}}
async function init(){
 setBusy(true);atlasView?.destroy();$('retry').hidden=true;status('Loading and checking the public catalog…');createWorker();
 try{const result=await request('init');catalog=result.catalog;scoreExamples=result.examples||[];const response=await fetch('/web/data/discovery.json',{credentials:'omit'});if(!response.ok)throw Error('The unified model library could not load. Retry loading.');const answers=await response.json();if(answers.schema!=='deepbom.entry_discovery.v1'||answers.search_snapshot!==catalog.snapshot)throw Error('The model library and structure snapshot differ. Reload to update both.');answerFacts=new Map(answers.entries.filter(e=>e.kind==='model').map(e=>[e.id,e]));
  try{inspectionStore=await loadModelInspections();}catch{inspectionStore=null;}
query=null;queryId=null;comparison=null;candidateId=null;ranked.clear();$('queryPanel').hidden=true;$('comparisonPanel').hidden=true;$('relationshipPanel').hidden=true;$('inspectionPanel').hidden=true;$('sort').value='name';$('sort').querySelector('[value=similarity]').disabled=true;models=result.models;modelMap=new Map(models.map(m=>[m.id,m]));
  libraryModels=[...models,...[...answerFacts.values()].filter(e=>!modelMap.has(e.id)).map(e=>({id:e.id,repository:e.title,revision:e.revision,format:e.format,license:e.license,summary:{declared_architecture:e.facts?.declared_architecture||[],tensor_count:e.facts?.tensor_count??null,dtypes:e.facts?.dtypes||[],payload_hash_count:null},hub:{downloads:null},impact:{score:null}}))];
  const params=new URLSearchParams(location.search);$('filter').value=params.get('q')||'';$('inspectionFilter').value=params.get('inspection')||'';

  metrics($('catalogStats'),[[fmt(libraryModels.length),'Model records'],[fmt(models.length),'Comparison profiles'],[fmt(catalog.scope.indexed_publishers),'Publisher namespaces'],[fmt(models.reduce((n,m)=>n+m.summary.tensor_count,0)),'Recorded tensors'],[catalog.snapshot,'Pinned catalog snapshot']]);
  $('publisher').replaceChildren(new Option('All publishers',''),...[...new Set(libraryModels.map(m=>m.repository.split('/')[0]))].sort().map(p=>new Option(p,p)));
  restoreFilters();for(const id of ['filter','publisher','sort'])$(id).disabled=false;status('Catalog ready. Select a public model or choose your own local file.');
  setBusy(false);renderCatalog();renderRelationships();
  atlasView=mountModelAtlas($('modelAtlas'),{atlas:result.atlas,request,
   onSelect:(id,state,options)=>{if(!busy){writeAtlasLocation(id,state,{...options,replace:embeddedWorkspace||options?.replace});if(!id){$('filter').value=state.term;renderCatalog();}}},onTravel:embeddedWorkspace?null:delta=>history.go(delta),
   searchRecords:term=>[...answerFacts.values()].filter(e=>matchModelEntry(e,parseModelQuery(term))==='match'),onSearch:term=>{$('filter').value=term;$('filter').dispatchEvent(new Event('input'));},
   modelPage:id=>answerFacts.get(id)?.href,onEvidence:id=>openEvidence(id),inspectionSummary:id=>inspectionLabel(inspectionStore?.get(answerFacts.get(id)||{}),true),
   onQuery:id=>openAtlasComparison(id),onCompare:(id,peer)=>openAtlasComparison(id,peer)});
  atlasView.filter($('filter').value);pendingHash=location.hash;await drainHash();if(params.has('q')&&(!location.hash||location.hash.startsWith('#catalog'))){const matches=libraryModels.filter(m=>(!params.get('revision')||m.revision===params.get('revision'))&&matchModelEntry(answerFacts.get(m.id),parseModelQuery(params.get('q')))==='match');if(matches.length===1)openEvidence(matches[0].id,{navigate:false});else $('catalog').scrollIntoView({block:'start'});}
 }catch(error){status(error.message,true);$('retry').hidden=false;setBusy(false);$('localFiles').disabled=true;}
}
async function openAtlasComparison(id,peer=null){
 if(busy)throw Error('Another comparison is still running. Please wait for it to finish.');
 if(query?.identity.local&&!peer){if(!await chooseCandidate(id))throw Error('The public comparison could not load. Your local query is retained.');return;}
 const ok=await chooseQuery({id},{reveal:!peer});if(!ok)throw Error('The comparison could not load. Try again.');
 $('scoreBasis').value=query.summary.graph?'skeleton':'tensor';$('scoreBasis').onchange();
 if(peer&&!await chooseCandidate(peer,{push:false}))throw Error('The candidate comparison could not load. Try again.');
}
async function applyHash(hash=location.hash){if(!hash||hash.startsWith('#catalog')){if(query||comparison)await clearQuery({navigate:false});$('inspectionPanel').hidden=true;restoreFilters();renderCatalog();if(hash.startsWith('#catalog'))await atlasView.restore(atlasLocation(hash));if(!hash&&!$('filter').value&&new URLSearchParams(location.search).get('mode')!=='compare'){const example=models.find(m=>m.repository==='google/tflite-mobilenet-v2-int8');if(example)await atlasView.select(example.id,{navigate:false});}return;}const params=new URLSearchParams(hash.slice(1)),id=params.get('model'),candidate=params.get('compare'),atlasId=params.get('atlas'),evidenceId=params.get('evidence');if(evidenceId&&answerFacts.has(evidenceId)){openEvidence(evidenceId,{navigate:false});return;}if(atlasId&&modelMap.has(atlasId)){if((query||comparison)&&!query?.identity.local)await clearQuery({navigate:false});$('inspectionPanel').hidden=true;await atlasView.restore(atlasLocation(hash));return;}if(!id&&candidate&&query?.identity.local&&modelMap.has(candidate)){await chooseCandidate(candidate,{push:false});return;}if(id&&modelMap.has(id)){await chooseQuery({id},{navigationHash:hash});const metric=params.get('metric');if(['family','skeleton','raw','tensor'].includes(metric)){$('scoreBasis').value=metric;$('scoreBasis').onchange();}if(pendingHash===null&&queryId===id&&candidate&&modelMap.has(candidate))await chooseCandidate(candidate);}}
async function drainHash(){
 if(busy||drainingHash)return;drainingHash=true;
 try{while(pendingHash!==null&&!busy){const hash=pendingHash;pendingHash=null;await applyHash(hash);}}
 catch(error){status(error.message,true);}finally{drainingHash=false;}
}
$('retry').onclick=init;
$('localFiles').onchange=event=>{const files=Array.from(event.target.files||[]);if(files.length)chooseQuery({files});event.target.value='';};
for(const id of ['filter','publisher','sort','inspectionFilter'])$(id).addEventListener(id==='filter'?'input':'change',()=>{
 modelOffset=0;let hash=location.hash;
 if(id==='filter'){
  const url=new URL(location.href);url.searchParams.delete('revision');history.replaceState(null,'',url);
  const selected=new URLSearchParams(hash.slice(1));if(selected.has('atlas')||selected.has('evidence')){hash='catalog';$('inspectionPanel').hidden=true;}
  atlasView?.filter($('filter').value);
 }
 libraryUrl(hash);renderCatalog();
});
$('previousModels').onclick=()=>{modelOffset=Math.max(0,modelOffset-12);renderCatalog();};$('nextModels').onclick=()=>{modelOffset+=12;renderCatalog();};
$('moduleFilter').onchange=()=>{tensorOffset=0;renderTensorRows();};$('tensorFilter').oninput=()=>{tensorOffset=0;renderTensorRows();};
$('previousTensors').onclick=()=>{tensorOffset=Math.max(0,tensorOffset-100);renderTensorRows();};$('nextTensors').onclick=()=>{tensorOffset+=100;renderTensorRows();};
$('exportQuery').onclick=()=>download('query');$('exportComparison').onclick=()=>download('comparison');
async function clearQuery({navigate=true}={}){if(busy)return;setBusy(true);featureRequest++;tensorRequest++;try{await request('reset');query=null;queryId=null;comparison=null;candidateId=null;ranked.clear();$('queryPanel').hidden=true;$('comparisonPanel').hidden=true;$('relationshipPanel').hidden=true;$('inspectionPanel').hidden=true;$('sort').value='name';$('sort').querySelector('[value=similarity]').disabled=true;if(navigate)libraryUrl('catalog',{push:true});renderCatalog();for(const id of ['selectedTitle','queryFacts','queryScope','queryLinks','comparisonTitle','comparisonStats','comparisonScope','payloadSummary','candidateLinks','tensorRows','moduleRows'])$(id).replaceChildren();renderRelationships();status('Query cleared. Select another model to compare.');}catch(error){status(error.message,true);}finally{setBusy(false);renderCatalog();}};
$('clearQuery').onclick=()=>clearQuery();
window.addEventListener('popstate',()=>{restoreFilters();if(catalog)renderCatalog();pendingHash=location.hash;void drainHash();});
window.addEventListener('hashchange',()=>{if(drainingHash)return;pendingHash=location.hash;void drainHash();});
let initialized;
const ensureCatalog=()=>initialized||=init();
if(new URLSearchParams(location.search).get('mode')!=='compare')ensureCatalog();
window.addEventListener('deepbom-lineage-search',async event=>{
 const {file,receipt}=event.detail||{};
 if(!(file instanceof File)||!receipt)return;
 delete document.documentElement.dataset.searchMode;
 history.replaceState(null,'',location.pathname+location.hash);
 await ensureCatalog();
 if(busy){status('A search is already running. Wait for it to finish, then choose Search this candidate again.',true);return;}
 if(!catalog){status('Load the public catalog before searching this candidate.',true);$('retry').hidden=false;return;}
 const ok=await chooseQuery({files:[file],lineageReceipt:receipt});
 if(ok){$('selectedTitle').focus({preventScroll:true});$('queryPanel').scrollIntoView({behavior: scrollBehavior(),block:'start'});}
});
const transferParams=new URLSearchParams(location.hash.slice(1)),transferNonce=transferParams.get('transfer'),transferPublicId=transferParams.get('public');
if(transferNonce){
 const progress=$('comparisonTransfer'),detail=$('transferDetail');progress.hidden=false;progress.dataset.state='waiting';progress.setAttribute('aria-busy','true');
 detail.textContent='Receiving your candidate from Workspace. No file upload is involved.';
 $('lineage').scrollIntoView({block:'start'});
 const transferSource=window.opener||(new URLSearchParams(location.search).get('embed')==='workspace'&&window.parent!==window?window.parent:null);
 if(!transferSource){progress.dataset.state='error';progress.setAttribute('aria-busy','false');detail.textContent='The Workspace tab is unavailable. Select your candidate file below to continue.';}
 else {
  const source=transferSource;
  const timeout=setTimeout(()=>{window.removeEventListener('message',receive);progress.dataset.state='error';progress.setAttribute('aria-busy','false');detail.textContent='No file was received. Return to Workspace and retry, or select the candidate below.';},60000);
  const receive=async event=>{
   if(event.origin!==location.origin||event.source!==source||event.data?.type!=='deepbom-comparison-file'||event.data.nonce!==transferNonce||!(event.data.file instanceof File))return;
   clearTimeout(timeout);window.removeEventListener('message',receive);history.replaceState(null,'',location.pathname+location.search+'#lineage');
   const file=event.data.file,files=new DataTransfer();files.items.add(file);$('lineageCandidate').files=files.files;
   source.postMessage({type:'deepbom-comparison-received',nonce:transferNonce},location.origin);
   $('transferTitle').textContent=`Candidate ready: ${file.name}`;
   detail.textContent='Choose your original reference model now. Public structure matching will load in the background.';
   progress.dataset.state='inspecting';
   const lineage=await import('./lineage.js');
   if(event.data.referenceFile instanceof File){
    $('transferTitle').textContent='Both model files received';detail.textContent='Inspecting each file and comparing their structure, quantization and supported weights. Review the procedure results below.';
    progress.dataset.state='ready';progress.setAttribute('aria-busy','false');lineage.compareTransferredFiles(event.data.referenceFile,file,event.data.comparisonOptions||{});return;
   }
   $('lineageCandidate').dispatchEvent(new Event('change',{bubbles:true}));
   // Background frames must not take focus from Workspace.
   const focusReference=()=>requestAnimationFrame(()=>{
    if(document.hasFocus()&&document.activeElement===document.body)$('lineageBaseline').focus({preventScroll:true});
   });
   if(document.readyState==='complete')focusReference();
   else window.addEventListener('load',focusReference,{once:true});
   await ensureCatalog();
   const ok=catalog?await chooseQuery({files:[file]},{reveal:false}):false;
   const publicReady=Boolean(ok&&transferPublicId&&modelMap.has(transferPublicId)&&await chooseCandidate(transferPublicId));
   if(publicReady)delete document.documentElement.dataset.searchMode;
   progress.dataset.state=ok&&(!transferPublicId||publicReady)?'ready':'error';progress.setAttribute('aria-busy','false');
   detail.textContent=publicReady?'Your local file is compared with the selected public structure. Weight arithmetic requires the actual reference file and a declared conversion procedure.':ok&&transferPublicId?'Your local file is ready, but the public comparison could not load. Select the public model again to retry.':ok?'Candidate prepared. Choose the reference file and a conversion hypothesis, then compare the weights.':'The candidate is selected. Structure matching could not finish; you can still choose a reference and run the separate weight comparison.';
  };
  window.addEventListener('message',receive);source.postMessage({type:'deepbom-comparison-ready',nonce:transferNonce},location.origin);
 }
}
