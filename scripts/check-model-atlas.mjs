import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {buildModelAtlas,radialAtlasLayout,modelComponents,componentPeers,inspectAtlasModel,globeSummary} from '../web/lib/model-atlas.js';
import {buildAtlasTopology,ATLAS_EVIDENCE} from '../web/lib/model-atlas-topology.js';
import {atlasRelationships,ribbonPath,minimumStrength,strongRelations,displayedStrength} from '../web/lib/model-atlas-relationships.js';
import {rankSearch} from '../web/lib/model-search.js';
import {searchScore} from '../web/lib/search-presentation.js';
import {SKELETON_METHOD} from '../web/lib/model-search-graph.js';

const root=new URL('../web/search/data/',import.meta.url);
const catalog=JSON.parse(await readFile(new URL('catalog.json',root)));
const index=JSON.parse(gunzipSync(await readFile(new URL(catalog.index.file,root))));
const atlas=buildModelAtlas(index.models,index.snapshot),layout=radialAtlasLayout(atlas);
assert.equal(atlas.nodes.length,index.models.length);
for(const repository of ['lerobot/smolvla_base','openvla/openvla-7b'])assert.equal(atlas.nodes.find(n=>n.label===repository).group,'robotics');
const smol=index.models.find(m=>m.repository==='lerobot/smolvla_base'),parent=index.models.find(m=>m.repository==='HuggingFaceTB/SmolVLM2-500M-Video-Instruct');
assert.equal(atlas.nodes.filter(n=>n.label===parent.repository).length,1,'Reuse the already indexed VLM');
assert(atlas.declarations.some(d=>d.child===smol.id&&d.parents.includes(parent.id)));
assert(!atlas.comparisons.some(c=>c.from===smol.id||c.to===smol.id),'Declared parent is not a numerical comparison');
assert.equal(buildModelAtlas([{...parent,task:'video-text-to-text'}],index.snapshot).nodes[0].group,'multimodal');

assert.equal(new Set(layout.nodes.map(n=>n.id)).size,index.models.length);
assert.equal(atlas.groups.reduce((sum,g)=>sum+g.count,0),index.models.length);
assert(layout.nodes.every(n=>Number.isFinite(n.angle)));
assert.deepEqual(radialAtlasLayout(buildModelAtlas([...index.models].reverse(),index.snapshot)),layout,'Input ordering must not change the map');
assert.equal(radialAtlasLayout(buildModelAtlas([],index.snapshot)).nodes.length,0);
for(const d of atlas.declarations){
 const child=index.models.find(m=>m.id===d.child);assert(child.hub.base_models.includes(d.parent_repository));
 assert(d.parents.every(id=>index.models.find(m=>m.id===id).repository===d.parent_repository));
}
assert(atlas.declarations.some(d=>!d.parents.length),'Unindexed parent declarations remain visible');
for(const comparison of atlas.comparisons){
 const receipt=index.models.flatMap(m=>m.pair_evidence||[]).find(p=>p.receipt_sha256===comparison.receipt_sha256);
 assert.equal(index.models.find(m=>m.id===comparison.from).artifact_sha256,receipt.parent.artifact_sha256);
 assert.equal(index.models.find(m=>m.id===comparison.to).artifact_sha256,receipt.child.artifact_sha256);
}
// Matching repository names alone must never attach numerical evidence.
const noHashes=index.models.map(m=>({...m,artifact_sha256:null}));
assert.equal(buildModelAtlas(noHashes,index.snapshot).comparisons.length,0);
assert.equal(buildModelAtlas(noHashes,index.snapshot).declarations.length,atlas.declarations.length);
const facts=JSON.parse(gunzipSync(await readFile(new URL('../atlas/'+ATLAS_EVIDENCE.file,root))));
assert.equal(facts.snapshot,index.snapshot);assert.equal(facts.index_sha256,catalog.index.sha256);
const topology=buildAtlasTopology(index.models,atlas,layout,facts.features),ev=new Map(topology.public.nodes.map(n=>[n.id,n]));
assert.deepEqual(buildAtlasTopology([...index.models].reverse(),atlas,layout,facts.features).public,topology.public,'Snapshot geometry must not depend on selection or input order');
assert.equal(topology.public.layout.length,index.models.length);
for(const n of ev.values()){assert(n.xyz.every(Number.isFinite));assert.equal(new Set(n.members.map(m=>m.id)).size,n.members.length);assert(n.members.every(m=>atlas.nodes.some(x=>x.id===m.id)));}
for(const e of topology.public.edges){const a=ev.get(e.from),b=ev.get(e.to),shared=a.members.filter(m=>b.members.some(n=>n.id===m.id)).length;assert.equal(e.shared,shared);assert.equal(e.score,100*shared/(a.members.length+b.members.length-shared));}
for(const m of index.models)for(const dtype of m.summary.dtypes)assert(ev.get('storage:'+dtype).members.some(n=>n.id===m.id));
assert.equal(buildAtlasTopology([],buildModelAtlas([],index.snapshot),{nodes:[]}).public.edges.length,0);
const context=atlasRelationships({...atlas,topology:topology.public});
assert(context.links.length>atlas.nodes.length);
for(const link of context.links){
 const n=ev.get(link.topic);assert(n);assert.equal(link.score,undefined,'Membership is not similarity');
 if(link.kind==='declared')assert(atlas.declarations.some(d=>d.child===link.to&&d.parents.includes(link.from)));
 else if(link.kind==='arithmetic')assert(atlas.comparisons.some(c=>c.from===link.from&&c.to===link.to));
 else {assert(n.members.some(m=>m.id===link.from));assert(link.to===n.id||n.members.some(m=>m.id===link.to));}
 assert(!ribbonPath([link.from,...link.via,link.to].map(id=>({x:ev.get(id)?.xyz[0]||1,y:2}))).includes('NaN'));
}
assert(atlas.nodes.every(n=>context.links.some(e=>e.from===n.id||e.to===n.id)),'Every indexed model retains contextual links');
assert.equal(atlasRelationships({topology:{nodes:[],layout:[]}}).topics.length,0);
assert.deepEqual([-1,0,50,100,101,NaN,Infinity,'junk'].map(minimumStrength),[0,0,50,100,100,0,0,0]);
assert.deepEqual(strongRelations([{score:0},{score:null},{score:49.99},{score:50},{score:100}],50),[{score:50},{score:100}]);
assert.equal(displayedStrength(25,'absolute',50),25);assert.equal(displayedStrength(25,'relative',50),50);assert.equal(displayedStrength(null,'relative',50),null);assert.equal(displayedStrength(0,'relative',0),0);
let graphProfiles=0,tensorProfiles=0,groups=0;
for(const model of index.models){
 const profile=JSON.parse(gunzipSync(await readFile(new URL(model.profile.file,root))));
 const components=modelComponents(profile,index.graph_corpus);groups+=components.groups.length;
 assert.equal(new Set(components.groups.map(g=>g.id)).size,components.groups.length);
 assert(components.groups.every(g=>g.count>0));
 if(!profile.graph){
  tensorProfiles++;
  assert(components.groups.every(g=>g.descriptor.includes(BigInt(g.elements).toLocaleString()+' stored values')));
  assert.equal(components.groups.reduce((sum,g)=>sum+g.count,0),profile.tensors.length);
  assert.equal(components.groups.reduce((sum,g)=>sum+BigInt(g.elements),0n),profile.tensors.reduce((sum,t)=>sum+BigInt(t.elements),0n));
  if(model.repository==='Qwen/Qwen3.5-0.8B'){
   assert(components.groups.some(g=>g.id==='model.language_model.layers.0'));
   assert(components.groups.some(g=>g.id==='mtp.layers.0'));
   assert(components.groups.some(g=>g.id==='model.visual.blocks.0'));
  }
 }else{
  graphProfiles++;
  assert.equal(components.composition.reduce((sum,[,n])=>sum+n,0),components.retained);
  if(model.repository==='BritishWerewolf/U-2-Netp')assert.equal(components.groups[0].family,'convolution');
  if(model.repository==='google/tflite-mobilenet-v2-int8'){assert.equal(components.groups[0].label,components.groups[1].label);assert.notEqual(components.groups[0].context,components.groups[1].context,'Identical short labels retain the differing two-hop contexts');}
  const frequencies=new Map();for(const key of model.summary.graph.width_independent)frequencies.set(key,(frequencies.get(key)||0)+1);
  for(const g of components.groups){assert.equal(frequencies.get(g.id),g.count,'Component occurrences must match indexed retrieval features');assert.equal(g.locations.length,g.count);assert.match(g.context,/Upstream: .*Downstream:/);}
 }
 if(!components.groups.length)continue;
 const first=components.groups[0],peers=componentPeers(first,components.kind,index.models,model.id);
 assert(peers.every(p=>p.id!==model.id&&p.coverage>0&&p.coverage<=100&&p.matched<=p.total));
 if(profile.graph){const changed=index.models.map(m=>({...m,summary:{...m.summary,graph:m.summary.graph?{...m.summary.graph,width_independent_method:'obsolete'}:null}}));assert.equal(componentPeers(first,'graph',changed,model.id).length,0,'Never compare fingerprints from different method versions');}
 // Map ranking must have exactly the semantics of the existing Search score.
 const detail=inspectAtlasModel(profile,model,index,components),ranked=new Map(rankSearch(profile.summary,index.models,index.graph_corpus).map(r=>[r.id,r.comparison]));
 const globe=detail.globe_summary;assert.equal(globe.selected_file_count,Array.isArray(profile.scope?.selected_files)?profile.scope.selected_files.length:null);assert.equal(globe.dtypes.reduce((n,[,c])=>n+c,0),globe.tensor_count);assert.equal(globe.logical_bytes===null,globe.unknown_size_tensors>0);
 if(model.repository==='google/tflite-mobilenet-v2-int8'){assert.equal(globe.tensor_count,107);assert.equal(globe.logical_bytes,'3543276');assert.equal(globe.basis,'serialized_constants');}
 if(model.repository==='Qwen/Qwen3.5-0.8B')assert.equal(globe.logical_bytes,'1746882752');
 assert.equal(detail.neighbors.length,[...ranked].filter(([id,c])=>id!==model.id&&searchScore(c,detail.basis).value>0).length,'No top-N cutoff');assert(detail.components.groups.every(g=>!('features'in g)));
 if(model.task)assert.equal(detail.task_evidence[0].declared_task,model.task,'Preserve the source task declaration');
 if(/^google\/tflite-(mobilenet-v2|efficientnet-lite0)-int8$/.test(model.repository)){assert.equal(detail.task_evidence[0].task,'image-classification');assert.equal(detail.task_evidence[0].basis,'inferred');assert.equal(detail.task_evidence[0].rule,'image-input-score-vector.v1');}
 for(const [type,rows]of Object.entries(detail.relations)){
  const basis=type==='structure'?'skeleton':'tensor',scores=[...ranked].filter(([id])=>id!==model.id).map(([,c])=>searchScore(c,basis).value),c=detail.coverage[basis];
  assert.equal(c.assessed+c.not_assessed,index.models.length-1);assert.equal(c.zero+rows.length,c.assessed);assert.equal(c.not_assessed,scores.filter(v=>v===null).length);
  for(const n of rows)assert.equal(n.score,searchScore(ranked.get(n.id),basis).value);
  for(const t of [0,20,50,100])assert.equal(strongRelations(rows,t).length,scores.filter(v=>v>0&&v>=t).length);
 }
 for(const n of detail.neighbors)assert.equal(n.score,searchScore(ranked.get(n.id),detail.basis).value);
}
assert.equal(graphProfiles+tensorProfiles,index.models.length);
assert.equal(SKELETON_METHOD,'deepbom.compute_neighborhoods.v5');

const inventory=tensors=>globeSummary({tensors}),packed=inventory([{shape:[],dtype:'F32'},{shape:[3],dtype:'INT4'}]);assert.equal(packed.logical_bytes,'6');
for(const t of [{shape:[0,null],dtype:'F32'},{shape:[3],dtype:'Q4_K'}])assert.equal(inventory([t]).logical_bytes,null);
const constant={tensor:'w',initializer:true,shape:[2],dtype:'F32'},g=inputs=>globeSummary({graph:{nodes:[{inputs}]}});assert.equal(g([constant,constant]).tensor_count,1);assert.equal(g([constant,{...constant,dtype:'F16'}]).logical_bytes,null);

assert.equal(inventory([]).selected_file_count,null);assert.equal(globeSummary({tensors:[],scope:{selected_files:[]}}).selected_file_count,0);

console.log(JSON.stringify({status:'passed',models:index.models.length,graphProfiles,tensorProfiles,groups,declarations:atlas.declarations.length,fileBoundComparisons:atlas.comparisons.length}));
