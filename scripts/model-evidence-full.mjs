// Reconstruct complete analyzer JSON from verified cached inputs. Never fetches weights.
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir,access} from 'node:fs/promises';
import {gzipSync,gunzipSync} from 'node:zlib';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import {readMetadataModelFile,parseStrictJson} from '../web/lib/metadata-model-adapters.js';
import {buildHfSafeTensorsContract} from '../web/lib/hf-safetensors-contract.js';
import {buildSafeTensorsQuantizationContract} from '../web/lib/safetensors-quantization-contract.js';
import {sourceFile,smallFile,wholeFile,sha256} from './major-model-evidence-lib.mjs';
import {hfFileUrl} from '../web/lib/huggingface-input.js';
const args=process.argv.slice(2),option=(n,d)=>{const i=args.indexOf(n);return i<0?d:args[i+1];};
const snapshot=option('--snapshot','2026-12-08-meta-access'),work=option('--work-dir','.local-validation/major-model-evidence-20261208');
const output=option('--output','.local-validation/model-bom-extended-20261208/full'),selected=option('--repository',null);
const sourceRoot=`evidence/models/runs/${snapshot}`;
const evidence=JSON.parse(gunzipSync(await readFile(`${sourceRoot}/evidence.json.gz`)));
const manifest=JSON.parse(gunzipSync(await readFile(`${sourceRoot}/manifest.json.gz`))).models;
const caches=[work,...['access-recheck-20261208','approved-gated','header-pass'].map(p=>path.join(work,p))].map(p=>path.join(p,'cache'));
// Missing cache is a hard failure: this recovery must not silently download or change scope.
globalThis.fetch=async()=>{throw Error('Offline reconstruction: required input is not cached');};
const encode=v=>Buffer.from(JSON.stringify(v));
const exists=async p=>{try{await access(p);return true;}catch(e){if(e.code==='ENOENT')return false;throw e;}};
async function cacheFor(model,f,kind){
 const key=sha256(Buffer.from(hfFileUrl(model.repository,model.revision,f.path)));
 const relative=kind==='full'?`full/${f.upstream_sha256}`:kind==='metadata'?`metadata/${key}`:`ranges/${key}-0-8`;
 for(const cache of caches)if(await exists(path.join(cache,relative)))return cache;
 // GGUF readers begin with a bounded prefix rather than the SafeTensors 8-byte prefix.
 if(kind==='ranges')for(const cache of caches){const {readdir}=await import('node:fs/promises');try{if((await readdir(path.join(cache,'ranges'))).some(n=>n.startsWith(key+'-')))return cache;}catch(e){if(e.code!=='ENOENT')throw e;}}
 throw Error(`Missing cached ${kind}: ${model.repository}/${f.path}`);
}
const sourceFiles=['web/lib/metadata-model-adapters.js','web/lib/tensor-numerical-integrity.js','web/lib/hf-safetensors-contract.js','web/lib/safetensors-quantization-contract.js','scripts/model-evidence-full.mjs'];
const producer=await Promise.all(sourceFiles.map(async p=>({path:p,sha256:sha256(await readFile(p))})));
await mkdir(output,{recursive:true});
for(const model of manifest.models.filter(m=>!selected||m.repository===selected)){
 const receipt=evidence.rows.find(r=>r.repository===model.repository),slug=model.repository.replace('/','--')+'-'+sha256(Buffer.from(model.repository)).slice(0,8),dir=path.join(output,slug);
 await mkdir(dir,{recursive:true});const blocks=[],aggregate=[],metadata=[];
 async function block(name,value){const bytes=encode(value),compressed=gzipSync(bytes,{level:9});const file=`${name}.json.gz`;await writeFile(path.join(dir,file),compressed);blocks.push({file,sha256:sha256(bytes),bytes:bytes.length,compressed_sha256:sha256(compressed),compressed_bytes:compressed.length});}
 for(const f of receipt.metadata){
  const descriptor=model.files.find(d=>d.path===f.path);assert(descriptor);
  const result=await smallFile(model,descriptor,await cacheFor(model,descriptor,'metadata'));assert.equal(result.identity.verified_sha256,f.verified_sha256);
  metadata.push({identity:result.identity,document:parseStrictJson(result.bytes.toString('utf8'),f.path),evidence_class:'DECLARED_UNVERIFIED',interpretation:'Complete parsed source configuration; file identity verified, declaration truth not established.'});
 }
 let i=0;
 for(const f of receipt.files){
  const descriptor=model.files.find(d=>d.path===f.path);assert(descriptor);
  const complete=Boolean(f.verified_file_sha256),cache=await cacheFor(model,descriptor,complete?'full':'ranges');
  const fullPath=complete?await wholeFile(model,descriptor,cache):null,source=sourceFile(model,descriptor,cache,{fullPath});
  const first=await readMetadataModelFile(source,f.format,{scanMode:'structure'}),analysis=first.analysis;
  assert.equal(sha256(first.retainedBytes),f.header_sha256,`Header changed: ${model.repository}/${f.path}`);
  assert.equal(sha256(encode(analysis)),f.structure_analysis_sha256,`Structure replay differs: ${model.repository}/${f.path}`);
  let oracle=null;
  if(f.format==='safetensors'){
   const result=spawnSync('python3',[fileURLToPath(new URL('./major-model-evidence-oracle.py',import.meta.url))],{input:JSON.stringify([{header_hex:Buffer.from(first.retainedBytes).toString('hex'),file_size:descriptor.size_bytes}]),encoding:'utf8',maxBuffer:128*1024**2});
   assert.equal(result.status,0,result.stderr);oracle=JSON.parse(result.stdout)[0];assert.equal(oracle.tensor_count,analysis.tensors.length);
   for(const t of analysis.tensors)assert.equal(oracle.tensors[t.name]?.bytes,String(t.byte_length));
  }
  for(const t of analysis.tensors)aggregate.push({...t,shard_path:f.path});
  const payload=complete?(await readMetadataModelFile(source,f.format,{scanMode:'integrity'})).analysis:null;
  if(payload)for(const [key,value]of Object.entries(f.numerical_integrity))assert.deepEqual(payload.tensor_numerical_integrity?.[key]??null,value,`Payload receipt mismatch: ${f.path}/${key}`);
  await block(`artifact-${String(i++).padStart(4,'0')}`,{schema:'deepbom.complete_artifact_analysis.v1',repository:model.repository,revision:model.revision,path:f.path,recorded_receipt:f,structure_analysis:analysis,payload_analysis:payload,independent_integer_oracle:oracle});
 }
 aggregate.sort((a,b)=>a.shard_path.localeCompare(b.shard_path)||a.name.localeCompare(b.name));
 let architecture=null,quantization=null;const config=metadata.find(m=>m.identity.path==='config.json');
 if(receipt.architecture?.contract_sha256){assert(config);architecture=buildHfSafeTensorsContract(config.document,aggregate);assert.equal(sha256(encode(architecture)),receipt.architecture.contract_sha256);quantization=buildSafeTensorsQuantizationContract(config.document,aggregate);assert.equal(sha256(encode(quantization)),receipt.quantization.contract_sha256);}
 await block('model',{schema:'deepbom.complete_model_analysis.v1',repository:model.repository,revision:model.revision,metadata,architecture,quantization,inspection_receipt:receipt,independent_payload_numerics:evidence.independent_payload_numerics.rows.filter(r=>r.repository===model.repository)});
 for(const g of evidence.supplemental_graph_evidence.rows.filter(g=>g.repository===model.repository)){
  let analysis=null;
  if(g.status==='artifact_analyzed'){const id=sha256(Buffer.from(g.repository+'/'+g.file.path)).slice(0,16);const bytes=gunzipSync(await readFile(path.join(work,'graph-results',id+'.analysis.json.gz')));assert.equal(sha256(bytes),g.analysis_sha256);analysis=JSON.parse(bytes);}
  await block(`graph-${String(i++).padStart(4,'0')}`,{schema:'deepbom.complete_graph_analysis.v1',recorded_receipt:g,analysis});
 }
 const index={schema:'deepbom.complete_model_analysis_index.v1',snapshot_id:snapshot,repository:model.repository,revision:model.revision,producer,recorded_producer_sha256:receipt.producer_sha256,recovery:'Cached inputs replayed; structure and contract hashes match original receipts. Complete original graph JSON retained. Payload summary compared after deterministic rescan.',blocks};
 await writeFile(path.join(dir,'index.json'),JSON.stringify(index,null,2)+'\n');console.log(`${model.repository}: ${receipt.files.length} artifacts, ${blocks.length} complete blocks, ${blocks.reduce((n,b)=>n+b.compressed_bytes,0)} compressed bytes`);
}
