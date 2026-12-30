import {orderedGraphDiff} from '/web/lib/model-ordered-diff.js';
import {explainGraphSearch,compareGraphSummaries} from '/web/lib/model-search-graph.js';
import {rankSearch,compareSearchProfiles,validateSearchProfile,SEARCH_METHOD} from '/web/lib/model-search.js';
import {fetchSearchAsset,profileFromSearchFiles,profileFromSearchDocument} from '/web/lib/model-search-io.js';
import {buildModelAtlas,radialAtlasLayout,modelComponents,componentPeers,inspectAtlasModel} from '/web/lib/model-atlas.js';
import {buildAtlasTopology,ATLAS_EVIDENCE} from '/web/lib/model-atlas-topology.js';
let index=null,query=null,comparison=null,queryId=null,topology=null;
const componentCache=new Map();
async function components(id){
 if(componentCache.has(id))return componentCache.get(id);
 const value=modelComponents(await profile(id),index.graph_corpus);componentCache.set(id,value);
 while(componentCache.size>3)componentCache.delete(componentCache.keys().next().value);
 return value;
}

const cache=new Map(),base=new URL('./data/',import.meta.url);
const present=profile=>({identity:profile.identity,summary:{tensor_count:profile.summary.tensor_count,elements:profile.summary.elements,payload_hash_count:profile.summary.payload_hash_count,excluded_tensor_count:profile.summary.excluded_tensor_count,declared_architecture:profile.summary.declared_architecture,dtypes:profile.summary.dtypes,graph:profile.summary.graph?{node_count:profile.summary.graph.node_count,edge_count:profile.summary.graph.edge_count}:null},scope:profile.scope});
async function profile(id){
 if(cache.has(id)){const value=cache.get(id);cache.delete(id);cache.set(id,value);return value;}
 const model=index.models.find(m=>m.id===id);if(!model)throw Error('Model is not in this public snapshot.');
 const raw=await fetchSearchAsset(base,model.profile),value=validateSearchProfile(raw);
 if(value.identity.repository!==model.repository||value.identity.revision!==model.revision||value.summary.tensor_count!==model.summary.tensor_count)throw Error('Profile identity mismatch.');
 cache.set(id,value);while(cache.size>3)cache.delete(cache.keys().next().value);return value;
}
const publicRows=()=>index.models.map(({summary,profile,...model})=>({...model,profile,summary:{tensor_count:summary.tensor_count,elements:summary.elements,payload_hash_count:summary.payload_hash_count,declared_architecture:summary.declared_architecture,dtypes:summary.dtypes},impact:index.impact.find(r=>r.id===model.id)}));
let queue=Promise.resolve();
self.onmessage=({data})=>{queue=queue.then(async()=>{
 const {id,operation,payload={}}=data;
 const status=message=>self.postMessage({id,type:'status',message});
 try{
  let result;
  if(operation==='init'){
   const response=await fetch(new URL('catalog.json',base),{credentials:'omit',referrerPolicy:'no-referrer'});if(!response.ok)throw Error(`Catalog could not load (${response.status}).`);
   const text=await response.text();if(text.length>1024*1024)throw Error('Catalog exceeds its limit.');const catalog=JSON.parse(text);
   if(catalog.schema!=='deepbom.model_search_catalog.v1'||catalog.method!==SEARCH_METHOD)throw Error('Unsupported search catalog.');
   status('Checking the public index digest…');index=await fetchSearchAsset(base,catalog.index);
   if(index.schema!=='deepbom.model_search_index.v1'||index.method!==SEARCH_METHOD||index.snapshot!==catalog.snapshot)throw Error('Index method or snapshot mismatch.');
   const left=index.models.find(m=>m.repository==='onnxmodelzoo/mobilenetv2-12');
   const examples=left?['onnxmodelzoo/mobilenetv2-12-int8','onnxmodelzoo/resnet50-v1-12','google/tflite-mobilenet-v2-int8'].map(repository=>index.models.find(m=>m.repository===repository)).filter(Boolean).map(right=>({query:left.repository,candidate:right.repository,comparison:{graph_similarity:compareGraphSummaries(left.summary.graph,right.summary.graph,index.graph_corpus)}})):[];
   const facts=await fetchSearchAsset(new URL('../atlas/',base),ATLAS_EVIDENCE);if(facts.schema!=='deepbom.atlas_evidence.v1'||facts.snapshot!==index.snapshot||facts.index_sha256!==catalog.index.sha256)throw Error('Atlas snapshot mismatch.');
   componentCache.clear();const atlas=buildModelAtlas(index.models,index.snapshot);topology=buildAtlasTopology(index.models,atlas,radialAtlasLayout(atlas),facts.features);atlas.topology=topology.public;result={catalog,models:publicRows(),policy:index.policy,boundary:index.boundary,examples,atlas};
  }else{
   if(!index)throw Error('Load the catalog first.');
   if(operation==='atlas-model'){
    const model=index.models.find(m=>m.id===payload.id);if(!model)throw Error('Model is not in this public snapshot.');
    const parts=await components(model.id),features=new Map(parts.groups.map(g=>[g.id,g.features]));result=inspectAtlasModel(await profile(model.id),model,index,parts);
    for(const g of result.components.groups){const type=result.components.kind==='graph'?'structure':'tensor';const coords=features.get(g.id).map(([key])=>topology.position(type,key));g.xyz=[0,1,2].map(i=>coords.reduce((n,p)=>n+p[i],0)/Math.max(1,coords.length));}
   }else if(operation==='atlas-component'){
    const data=await components(payload.id),group=data.groups.find(g=>g.id===payload.component);
    if(!group)throw Error('Choose a recorded component.');
    result={id:payload.id,component:payload.component,kind:data.kind,peers:componentPeers(group,data.kind,index.models,payload.id)};
   }else if(operation==='query'){
    if(payload.analysis){
     status('Preparing the local structure for comparison…');
     const value=await profileFromSearchDocument(payload.analysis,{filename:payload.analysis.filename||'Your file'});
     value.identity.artifact_sha256=payload.analysis.model_sha256;
     value.scope={...value.scope,source:'local_workspace_inspection',structure:'Current static inspection; comparison covers its decoded structure'};
     payload.profile=value;
    }
    query=payload.profile?validateSearchProfile(payload.profile):payload.files?await profileFromSearchFiles(payload.files,status):await profile(payload.id);queryId=payload.files||payload.profile?null:payload.id;comparison=null;
    if(payload.lineageReceipt){const {validateWeightLineage}=await import('/web/lib/weight-lineage.js');const receipt=validateWeightLineage(payload.lineageReceipt);if(query.identity.artifact_sha256!==receipt.candidate.sha256)throw Error('Lineage receipt does not bind this candidate file.');query.scope.weight_lineage={status:receipt.status,receipt_sha256:receipt.receipt_sha256,baseline_sha256:receipt.baseline.sha256,origin:'local_paired_verification'};query.provenance.push({weight_lineage:receipt});}
    const ranked=rankSearch(query.summary,index.models,index.graph_corpus).filter(row=>row.id!==queryId).map(row=>({id:row.id,comparison:row.comparison}));
    result={query:present(query),queryId,ranked};
   }else if(operation==='compare'){
    if(!query)throw Error('Choose a query model first.');const candidate=await profile(payload.id);comparison=compareSearchProfiles(query,candidate,{corpus:index.graph_corpus});
    comparison.ordered_diff=orderedGraphDiff(query.graph,candidate.graph);
    result={...comparison,rows:undefined,candidate:present(candidate),row_count:comparison.rows.length};
   }else if(operation==='features'){
    if(!query||!comparison)throw Error('Choose a comparison first.');
    const candidate=await profile(payload.id);result=explainGraphSearch(query.graph,candidate.graph,{basis:payload.basis,corpus:index.graph_corpus});
    comparison.feature_explanation=result;
   }else if(operation==='rows'){
    if(!comparison)throw Error('Choose a comparison first.');const offset=Number.isSafeInteger(payload.offset)&&payload.offset>=0?payload.offset:0;
    const term=String(payload.term||'').slice(0,4096).toLowerCase(),rows=comparison.rows.filter(r=>(payload.includeUnpaired||r.query&&r.candidate)&&(!payload.module||r.module===payload.module)&&(!term||`${r.query?.name||''} ${r.candidate?.name||''}`.toLowerCase().includes(term)));
    result={total:rows.length,offset,rows:rows.slice(offset,offset+100)};
   }else if(operation==='export'){
    const value=payload.kind==='query'?query:comparison;if(!value)throw Error('Choose a model first.');
    result=new Blob([JSON.stringify({...(payload.kind==='query'?{}:{schema:'deepbom.model_search_comparison.v1',snapshot:index.snapshot}),...value},null,2)],{type:'application/json'});
   }else if(operation==='reset'){query=null;queryId=null;comparison=null;result={reset:true};}
   else throw Error('Unknown Search operation.');
  }
  self.postMessage({id,type:'result',result});
 }catch(error){self.postMessage({id,type:'error',message:error.message||'Search failed.'});}
 });};
