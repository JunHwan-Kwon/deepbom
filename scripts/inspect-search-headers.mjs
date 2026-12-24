// Inspect pinned SafeTensors headers without downloading or claiming to scan weights.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {writeImmutable as immutable,writeSearchProfile} from './write-search-profile.mjs';
import {gzipSync} from 'node:zlib';
import {spawnSync} from 'node:child_process';
import {fileRecord,sourceFile,smallFile,sha256} from './major-model-evidence-lib.mjs';
import {readMetadataModelFile} from '../web/lib/metadata-model-adapters.js';
import {buildSearchProfile} from '../web/lib/model-search.js';
const [selectionPath,cache='.local-validation/search-headers']=process.argv.slice(2);
if(!selectionPath)throw Error('Supply a pinned header selection JSON.');
const selection=JSON.parse(await readFile(selectionPath)),root='evidence/search/incremental';
const producers=await Promise.all(['scripts/inspect-search-headers.mjs','scripts/write-search-profile.mjs','scripts/major-model-evidence-lib.mjs','scripts/major-model-evidence-oracle.py','web/lib/metadata-model-adapters.js','web/lib/model-search.js'].map(async path=>({path,sha256:sha256(await readFile(path))})));
assert.equal(selection.schema,'deepbom.search_header_selection.v1');assert(selection.models.length>0&&selection.models.length<=16);
for(const selected of selection.models){
 assert(/^[a-f0-9]{64}$/.test(selected.hub_sha256));
 const hubPath=`${root}/observations/${selected.hub_sha256}.json`,rawHub=await readFile(hubPath),hub=JSON.parse(rawHub);
 assert.equal(sha256(rawHub),selected.hub_sha256);assert.equal(hub.id,selected.repository);assert.equal(hub.sha,selected.revision);
 assert.equal(hub.private,false);assert.equal(hub.gated,false);
 let license=hub.cardData?.license,licensePath='README.md';
 if(!license&&selected.license_file){const f=hub.siblings.find(f=>f.rfilename===selected.license_file);assert(f);const result=await smallFile(selected,fileRecord(f),cache);assert(/^MIT License\s/.test(result.bytes.toString())&&result.bytes.toString().includes('Permission is hereby granted, free of charge'));license='mit';licensePath=selected.license_file;}
 assert(['apache-2.0','mit','bsd-2-clause','bsd-3-clause'].includes(license));
 const files=hub.siblings.map(fileRecord),metadata=[];
 for(const f of files.filter(f=>/^(config|policy_preprocessor|policy_postprocessor)\.json$|^[^/]+\.safetensors\.index\.json$/.test(f.path))){const result=await smallFile(selected,f,cache);metadata.push({...result.identity,document:JSON.parse(result.bytes)});}
 const index=metadata.find(f=>f.path.endsWith('.safetensors.index.json'))?.document.weight_map;
 if(selected.paths)assert(selected.paths.every(p=>files.some(f=>f.path===p&&p.endsWith('.safetensors'))));
 const weights=files.filter(f=>f.path.endsWith('.safetensors')&&(!selected.paths||selected.paths.includes(f.path)));
 assert(weights.length>0&&weights.length<=64);
 const tensors=[],artifacts=[];
 for(const f of weights){
  const source=sourceFile(selected,f,cache),parsed=await readMetadataModelFile(source,'safetensors',{scanMode:'structure'});
  const result=spawnSync('python3',['scripts/major-model-evidence-oracle.py'],{input:JSON.stringify([{header_hex:Buffer.from(parsed.retainedBytes).toString('hex'),file_size:f.size_bytes}]),encoding:'utf8',maxBuffer:64*1024**2});
  assert.equal(result.status,0,result.stderr);const oracle=JSON.parse(result.stdout)[0];assert.equal(oracle.tensor_count,parsed.analysis.tensors.length);
  for(const tensor of parsed.analysis.tensors){assert.equal(oracle.tensors[tensor.name].bytes,String(tensor.byte_length));tensors.push({...tensor,shard_path:f.path});}
  artifacts.push({...f,header_sha256:sha256(parsed.retainedBytes),header_base64:Buffer.from(parsed.retainedBytes).toString('base64'),ranges:[...source.reads.values()]});
 }
 if(index){const shards=new Set(Object.values(index)),named=tensors.filter(t=>shards.has(t.shard_path));assert.equal(named.length,Object.keys(index).length);assert.equal(new Set(named.map(t=>t.name)).size,named.length);for(const t of named)assert.equal(index[t.name],t.shard_path);}
 const config=metadata.find(m=>m.path==='config.json')?.document||{},configuration={...config,model_type:config.model_type??config.type};
 const id=hub.id.replace('/','--')+'-'+hub.sha.slice(0,8),scope={format:'safetensors',source:'pinned_header_ranges',structure:'All named tensors in the selected SafeTensors headers; file digests are publisher declarations. Weight values, execution and action semantics were not checked.',selected_files:weights.map(f=>f.path),payload_status:'not_scanned',completed_payload_files:0,planned_payload_files:weights.length,model_execution:false};
 const observation={repository:hub.id,revision:hub.sha,observed_at:selection.observed_at,scope,producers,hub:{path:hubPath,sha256:selected.hub_sha256},artifacts,metadata,independent_integer_oracle:'passed'};
 const obs=gzipSync(Buffer.from(JSON.stringify(observation)),{level:9}),obsPath=`${root}/headers/${sha256(obs)}.json.gz`;await immutable(obsPath,obs);
 const profile=buildSearchProfile({identity:{id,repository:hub.id,revision:hub.sha},tensors,configuration,scope,provenance:[{path:obsPath,sha256:sha256(obs)}]});
 assert.equal(profile.summary.excluded_tensor_count,0);
 const parents=hub.cardData?.base_model;
 await writeSearchProfile(profile,{format:'safetensors',license,task:hub.pipeline_tag,observed_at:selection.observed_at,source_url:`https://huggingface.co/${hub.id}/tree/${hub.sha}`,metadata_url:`https://huggingface.co/api/models/${hub.id}?blobs=true`,license_url:`https://huggingface.co/${hub.id}/blob/${hub.sha}/${licensePath}`,source_sha256:selected.hub_sha256,downloads:hub.downloads,likes:hub.likes,base_models:Array.isArray(parents)?parents:parents?[parents]:[],base_model_relation:hub.cardData?.base_model_relation},root, {observationPath:obsPath});
 console.log(JSON.stringify({repository:hub.id,id,tensors:tensors.length,files:weights.length,header_bytes:artifacts.reduce((n,f)=>n+Buffer.from(f.header_base64,'base64').length,0),payload_bytes:weights.reduce((n,f)=>n+f.size_bytes,0)}));
}
