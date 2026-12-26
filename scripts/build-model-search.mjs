import {searchProfileBom} from './search-profile-bom.mjs';
import {assertCycloneDx17} from './cyclonedx-17-schema.mjs';
import {graphCorpusStatistics} from '../web/lib/model-search-graph.js';
import {validateWeightLineage} from '../web/lib/weight-lineage.js';
import {modelReach} from '../web/lib/lineage-declaration.js';
// Deterministic derived search index. Never downloads or redistributes weights.
import {readFile,writeFile,mkdir,readdir} from 'node:fs/promises';
import {dirname} from 'node:path';
import {gzipSync,gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {embeddedEvidence} from '../web/lib/bom-variants.js';
import {mergeSearchPayloadCatalogs} from './model-search-payload-catalogs.mjs';
import {validateSearchProfile,buildSearchProfile,scoreImpact,SEARCH_METHOD} from '../web/lib/model-search.js';
const check=process.argv.includes('--check'),sha=b=>createHash('sha256').update(b).digest('hex');
const policyPath='config/model-search.v1.json',policy=JSON.parse(await readFile(policyPath));
const published=new Set(execFileSync('git',['ls-files','-z','web/search/data'],{encoding:'utf8'}).split('\0').filter(Boolean));
const output='web/search/data',observations=JSON.parse(await readFile(policy.observations));
const payloadPaths=[policy.payloads,...(policy.payload_updates||[])];
const payloadMap=mergeSearchPayloadCatalogs(await Promise.all(payloadPaths.map(async path=>({path,catalog:JSON.parse(await readFile(path))}))));
const manifest=JSON.parse(await readFile(policy.manifest)),hub=JSON.parse(gunzipSync(await readFile(policy.hub_observations)));
const observed=new Map(observations.models.map(r=>[r.repository,r]));
const hubMap=new Map(hub.models.map(r=>[r.repository,r])),models=[],excluded={},expected=new Set(['catalog.json']);
const producer=await Promise.all([policyPath,'scripts/build-model-search.mjs','scripts/search-profile-bom.mjs','scripts/model-search-payload-catalogs.mjs','web/lib/model-search.js','web/lib/model-search-graph.js','web/lib/model-search-integer.js','web/lib/search-graph-observations.js','web/lib/quantization-math.js','web/lib/tensor-size.js','web/lib/lineage-declaration.js'].map(async path=>({path,sha256:sha(await readFile(path))})));
const sources=await Promise.all([policy.manifest,policy.observations,...payloadPaths,policy.hub_observations].map(async path=>({path,sha256:sha(await readFile(path))})));
async function emit(file,bytes){expected.add(file);if(check){if(!Buffer.from(await readFile(`${output}/${file}`)).equals(bytes))throw Error(`Stale search artifact: ${file}`);}else{if(file!=='catalog.json'&&published.has(`${output}/${file}`)&&!Buffer.from(await readFile(`${output}/${file}`)).equals(bytes))throw Error(`Published search artifact is immutable: ${file}. Choose a new snapshot/method or content-addressed profile.`);await mkdir(dirname(`${output}/${file}`),{recursive:true});await writeFile(`${output}/${file}`,bytes);}}
async function checked(path,record){const bytes=await readFile(path);if(sha(bytes)!==record.sha256)throw Error(`Receipt digest mismatch: ${path}`);const raw=gunzipSync(bytes,{maxOutputLength:512*1024*1024});if(sha(raw)!==record.decoded_sha256)throw Error(`Decoded receipt digest mismatch: ${path}`);return JSON.parse(raw);}
const excludedBy=reason=>{excluded[reason]=(excluded[reason]||0)+1;};
for(const input of manifest.models){
 const observation=hubMap.get(input.repository),h=observation?.response;
 if(observation?.status!=='observed'||h?.sha!==input.revision||h.private!==false||h.gated!==false){excludedBy('not_anonymously_public');continue;}
 if(!policy.publishers.includes(input.repository.split('/')[0])){excludedBy('outside_initial_publisher_selection');continue;}
 const license=h.cardData?.license;
 if(typeof license!=='string'||!policy.declared_licenses.includes(license.toLowerCase())){excludedBy('license_requires_separate_review');continue;}
 if(!observation.raw_response||sha(Buffer.from(observation.raw_response))!==observation.response_sha256||JSON.stringify(JSON.parse(observation.raw_response))!==JSON.stringify(h))throw Error('Hub observation does not match its retained source bytes');
 const indexRow=observed.get(input.repository);
 if(!indexRow?.tensor_count){excludedBy('no_named_tensor_inventory');continue;}
 if(indexRow.revision!==input.revision)throw Error('Observation revision mismatch');
 const observedPath=`${dirname(policy.observations)}/${indexRow.file}`,record=await checked(observedPath,indexRow);
 if(record.repository!==input.repository||record.revision!==input.revision)throw Error('Observation identity mismatch');
 const slug=input.repository.replace('/','--')+'-'+sha(Buffer.from(input.repository)).slice(0,8);
 const bomPath=`${policy.variants}/${slug}/cyclonedx-1.7.extended.json`,bomBytes=await readFile(bomPath);
 const blocks=embeddedEvidence(JSON.parse(bomBytes)).blocks,tensors=[],artifacts=[];
 for(const block of blocks){
  if(!/^artifact-\d+$/.test(block.name))continue;
  const compressed=Buffer.from(block.content,'base64'),raw=gunzipSync(compressed,{maxOutputLength:512*1024*1024});
  if(sha(compressed)!==block.compressed_sha256||sha(raw)!==block.sha256)throw Error('Embedded artifact digest mismatch');
  const value=JSON.parse(raw),bound=record.artifacts.find(a=>a.path===value.path);
  if(!bound||bound.source_block.sha256!==block.sha256)throw Error('Structure observation binding mismatch');
  for(const t of value.structure_analysis.tensors)tensors.push({...t,shard_path:value.path});
  artifacts.push({path:value.path,header_sha256:value.recorded_receipt.header_sha256,decoded_source_sha256:block.sha256});
 }
 if(tensors.length!==indexRow.tensor_count)throw Error('Tensor inventory count mismatch');
 const tensorMap=new Map(tensors.map(t=>[JSON.stringify([t.shard_path,t.name,t.dtype,t.shape]),t]));
 if(tensorMap.size!==tensors.length)throw Error('Ambiguous duplicate tensor identity in public inventory');
 const payloadSource=payloadMap.get(input.repository),payload=payloadSource?.model,hashSources=[];
 if(payload?.revision!==input.revision)throw Error('Payload revision mismatch');
 for(const file of payload.files||[]){
  const path=`${dirname(payloadSource.catalogPath)}/${file.file}`,receipt=await checked(path,file);
  if(receipt.repository!==input.repository||receipt.revision!==input.revision||receipt.path!==file.path||receipt.status!=='complete'||receipt.verified_file_sha256!==file.verified_file_sha256)throw Error('Payload identity or completion mismatch');
  const artifact=artifacts.find(a=>a.path===receipt.path);
  if(!artifact||artifact.header_sha256!==receipt.header_sha256)throw Error('Payload/header identity mismatch');
  for(const t of receipt.tensors){
   const key=JSON.stringify([receipt.path,t.name,t.dtype,t.shape]),target=tensorMap.get(key);
   if(!target)throw Error('Payload tensor has no identical shape/dtype/header record');
   target.payload_sha256=t.payload_sha256;target.numerical_statistics=t.numerical_statistics;
  }
  hashSources.push({path,sha256:file.sha256,decoded_sha256:file.decoded_sha256,artifact_path:receipt.path,verified_file_sha256:receipt.verified_file_sha256});
 }
 const config=record.configuration_documents.find(m=>m.identity.path==='config.json')?.document||{};
 const selectedConfig={};for(const key of ['model_type','architectures','text_config','vision_config','encoder','decoder']){
  if(['text_config','vision_config','encoder','decoder'].includes(key)){if(config[key])selectedConfig[key]={model_type:config[key].model_type,architectures:config[key].architectures};}
  else if(config[key]!=null)selectedConfig[key]=config[key];
 }
 const id=slug+'-'+input.revision.slice(0,8),identity={repository:input.repository,revision:input.revision,id};
 const profile=buildSearchProfile({identity,tensors,configuration:selectedConfig,
  scope:{structure:'all named tensors in the recorded selected artifact inventory',selected_files:artifacts.map(a=>a.path),payload_status:payload.status,completed_payload_files:payload.completed_files,planned_payload_files:payload.planned_files,model_execution:false,source:'published_hash_bound_receipts'},
  provenance:[{path:bomPath,sha256:sha(bomBytes)},{path:observedPath,sha256:indexRow.sha256},...hashSources]});
 if(profile.summary.excluded_tensor_count)throw Error('Public inventory contains unmeasurable tensors');
 const raw=Buffer.from(JSON.stringify(profile)),bytes=gzipSync(raw,{level:9}),file=`profiles/${id}-${sha(raw).slice(0,16)}.json.gz`;
 if(bytes.length>24*1024*1024)throw Error('Profile exceeds static asset limit');
 await emit(file,bytes);
 const {layout_features,modules,...summary}=profile.summary;
 const baseModels=Array.isArray(h.cardData?.base_model)?h.cardData.base_model:[h.cardData?.base_model];
 models.push({id,...identity,license,task:h.pipeline_tag||null,summary,
  hub:{observed_at:observation.observed_at,source_url:observation.url,source_sha256:observation.response_sha256,
   downloads:Number.isSafeInteger(h.downloads)&&h.downloads>=0?h.downloads:null,likes:Number.isSafeInteger(h.likes)&&h.likes>=0?h.likes:null,
   base_models:baseModels.filter(v=>typeof v==='string'&&/^[\w.-]+\/[\w.-]+$/.test(v)),base_model_relation:h.cardData?.base_model_relation||'base_model'},
  profile:{file,sha256:sha(bytes),decoded_sha256:sha(raw),bytes:bytes.length,decoded_bytes:raw.length},
  evidence:{bom_directory:`${policy.variants}/${slug}`,observation_path:observedPath,payload_status:payload.status,completed_payload_files:payload.completed_files,planned_payload_files:payload.planned_files},
  source_url:`https://huggingface.co/${input.repository}/tree/${input.revision}`,license_url:`https://huggingface.co/${input.repository}/blob/${input.revision}/README.md`});
}
const artifacts=new Map();
for(const path of [policy.graph_records,policy.header_records].filter(Boolean)){
 const bytes=await readFile(path),records=JSON.parse(path.endsWith('.gz')?gunzipSync(bytes):bytes);
 sources.push({path,sha256:sha(bytes)});
 for(const entry of records.models){
  const bytes=await readFile(`${records.root}/${entry.profile.file}`);
  if(bytes.length!==entry.profile.bytes||sha(bytes)!==entry.profile.sha256)throw Error('Search profile compressed identity mismatch.');
  const raw=gunzipSync(bytes,{maxOutputLength:128*1024*1024});
  if(raw.length!==entry.profile.decoded_bytes||sha(raw)!==entry.profile.decoded_sha256)throw Error('Search profile decoded identity mismatch.');
  const profile=validateSearchProfile(JSON.parse(raw));
  if(profile.identity.artifact_sha256!==entry.artifact_sha256||profile.identity.repository!==entry.repository||profile.identity.revision!==entry.revision)throw Error('Search artifact identity mismatch.');
  if(entry.artifact_sha256&&artifacts.has(entry.artifact_sha256)){artifacts.get(entry.artifact_sha256).aliases.push({repository:entry.repository,revision:entry.revision,source_url:entry.source_url});continue;}
  // Recompute summaries, but retain immutable observation bytes instead of cloning the graph.
  const derived=raw,packed=bytes,file=entry.profile.file;
  await emit(file,packed);
  const {layout_features,modules,...summary}=profile.summary;
  const row={...entry,profile:{file,sha256:sha(packed),decoded_sha256:sha(derived),bytes:packed.length,decoded_bytes:derived.length},summary,aliases:[],evidence:{...entry.evidence}};
  if(!row.evidence.bom_directory){const bom=searchProfileBom(row,profile);assertCycloneDx17(bom);const data=Buffer.from(JSON.stringify(bom)+'\n'),file='boms/'+sha(data)+'.cdx.json';await emit(file,data);row.evidence.public_bom='/search/data/'+file;}
  const observation=entry.evidence.observation_path;
  if(observation?.startsWith(records.root+'/headers/')){
   const proof=await readFile(observation),digest=sha(proof),file=`observations/${digest}.json.gz`;
   if(!profile.provenance.some(p=>p.path===observation&&p.sha256===digest))throw Error('Header evidence binding mismatch');
   await emit(file,proof);row.evidence.public_observation='/search/data/'+file;
  }
  if(entry.artifact_sha256)artifacts.set(entry.artifact_sha256,row);models.push(row);
 }
}
for(const pairIndex of [policy.conversion_pairs,...(policy.conversion_pair_updates||[])].filter(Boolean)){
 const raw=await readFile(pairIndex),pairs=JSON.parse(raw);sources.push({path:pairIndex,sha256:sha(raw)});
 for(const pair of pairs.pairs){
  const path=`${dirname(pairIndex)}/${pair.file}`,receipt=validateWeightLineage(await checked(path,pair));
  if(receipt.receipt_sha256!==pair.receipt_sha256||receipt.baseline.sha256!==pair.parent.artifact_sha256||receipt.candidate.sha256!==pair.child.artifact_sha256||receipt.status!==pair.status)throw Error('Public pair identity mismatch.');
  for(const model of models)if([pair.parent,pair.child].some(e=>e.repository===model.repository&&e.revision===model.revision&&e.artifact_sha256===model.artifact_sha256)){
   (model.pair_evidence ||= []).push({path,sha256:pair.sha256,decoded_sha256:pair.decoded_sha256,receipt_sha256:pair.receipt_sha256,method:pair.method,status:pair.status,parameter_coverage:pair.parameter_coverage,compared_values:receipt.coverage.compared_values,coverage:receipt.coverage,candidate_weight_dtypes:[...new Set(receipt.tensors.filter(t=>t.parameter_role==='weight').map(t=>t.candidate_dtype).filter(Boolean))].sort(),relation_basis:pair.relation_basis,parent:pair.parent,child:pair.child});
  }
 }
}
models.sort((a,b)=>a.repository.localeCompare(b.repository,'en'));
const reach=modelReach(models,[],policy.snapshot);for(const model of models)model.reach=reach.find(r=>r.id===model.id);
const graph_corpus=graphCorpusStatistics(models,policy.snapshot);
const impact=scoreImpact(models,{threshold:policy.spread_threshold});
const data={schema:'deepbom.model_search_index.v1',method:SEARCH_METHOD,snapshot:policy.snapshot,models,impact,graph_corpus,
 policy,producer,sources,scope:{selected_models:manifest.models.length,indexed_graph_artifacts:graph_corpus.documents,indexed_models:models.length,indexed_publishers:new Set(models.map(m=>m.repository.split('/')[0])).size,excluded_counts:excluded},
 boundary:'Structure spread within this named catalog is not training ancestry, popularity, scientific influence or quality. Public profiles contain derived observations and hashes, never model weights.'};
const raw=Buffer.from(JSON.stringify(data)),compressed=gzipSync(raw,{level:9}),file=`index-${policy.snapshot}.json.gz`;
await emit(file,compressed);
const catalog={schema:'deepbom.model_search_catalog.v1',method:SEARCH_METHOD,snapshot:policy.snapshot,index:{file,sha256:sha(compressed),decoded_sha256:sha(raw),bytes:compressed.length,decoded_bytes:raw.length},scope:data.scope,producer,sources};
await emit('catalog.json',Buffer.from(JSON.stringify(catalog,null,2)+'\n'));
for(const file of await readdir(output))if(!['profiles','observations','boms'].includes(file)&&!/^index-[\w.-]+\.json\.gz$/.test(file)&&!expected.has(file))throw Error(`Unexpected search data asset: ${file}`);
console.log(JSON.stringify({mode:check?'verified':'built',models:models.length,publishers:data.scope.indexed_publishers,index_bytes:compressed.length,decoded_index_bytes:raw.length,excluded,top:impact.slice(0,3).map(r=>({id:r.id,score:r.score}))}));
